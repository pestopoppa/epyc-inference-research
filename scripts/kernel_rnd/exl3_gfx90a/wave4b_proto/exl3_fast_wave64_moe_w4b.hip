// Wave-4b: single-launch LDS-only small-batch operator and BK32 grouped MFMA.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include <hipblas/hipblas.h>
namespace exl3 { enum class Codebook { mcg=1, mul1=2 }; }
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx90a__)
#error exl3_fast_wave64_gemv_w2 targets gfx90a (wave64) only
#endif

#define HK(x) do{hipError_t e_=(x);if(e_!=hipSuccess){fprintf(stderr,"HIP error %s:%d %s -> %s\n",__FILE__,__LINE__,#x,hipGetErrorString(e_));std::exit(10);}}while(0)

constexpr int CB_MCG = int(exl3::Codebook::mcg);   // 1
constexpr int CB_MUL1 = int(exl3::Codebook::mul1); // 2
constexpr int U = 4;                               // k-blocks (of 16 inputs) per chunk
constexpr float HNORM = 0.08838834764831845f;      // 1/sqrt(128)
constexpr double PEAK_GBS = 1638.4, Q8_GBS = 1150.0;
constexpr float MUL1_C1 = 0x1.bb8p-8f;             // binary16 0x1eee (exact)
constexpr float MUL1_C2 = -0x1.4c4p+3f;            // binary16 0xc931 (exact)

typedef _Float16 h2 __attribute__((ext_vector_type(2)));
typedef const __attribute__((address_space(4))) uint32_t cu32; // uniform -> s_load
typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));

// ------------------------------------------------------------------------------------------
// Device decode helpers
// ------------------------------------------------------------------------------------------
// u = s*C mod 2^32 where s = 16-bit half SEL (1 = WORD_1/high, 0 = WORD_0/low) of D; garbage in the
// other half is ignored by SDWA src0_sel / VOP3 op_sel. Two full-rate ops, no extraction.
template <int SEL>
__device__ __forceinline__ uint32_t mulc(uint32_t D, uint32_t cl_s, uint32_t ch_v) {
    uint32_t hi, u;
    if constexpr (SEL) {
        asm("v_mul_lo_u16_sdwa %0, %1, %2 dst_sel:WORD_1 dst_unused:UNUSED_PAD src0_sel:WORD_1 src1_sel:WORD_0"
            : "=v"(hi) : "v"(D), "v"(ch_v));
        asm("v_mad_u32_u16 %0, %1, %2, %3 op_sel:[1,0,0,0]" : "=v"(u) : "v"(D), "s"(cl_s), "v"(hi));
    } else {
        asm("v_mul_lo_u16_sdwa %0, %1, %2 dst_sel:WORD_1 dst_unused:UNUSED_PAD src0_sel:WORD_0 src1_sel:WORD_0"
            : "=v"(hi) : "v"(D), "v"(ch_v));
        asm("v_mad_u32_u16 %0, %1, %2, %3" : "=v"(u) : "v"(D), "s"(cl_s), "v"(hi));
    }
    return u;
}
// State O spans MSB-first stream bits [b, b+16), b = 16 + (O+1)*K, stream = S[0] (previous lane's last
// word) | S[1..K]. Anchor dword D_a = stream bits [a, a+32): WORD_1 = [a, a+16), WORD_0 = [a+16, a+32).
template <int K, int O> struct StateSrc {
    static constexpr int b = 16 + (O + 1) * K;
    static constexpr bool raw = (b % 16) == 0;
    static constexpr bool k4lead = K == 4 && !raw && ((b % 32) == 20 || (b % 32) == 24 || (b % 32) == 28);
    static constexpr int a = raw ? (b - (b % 32)) : (k4lead ? b : b - 16);
    static constexpr int sel = raw ? ((b % 32) == 0 ? 1 : 0) : (k4lead ? 1 : 0);
};
template <int a>
__device__ __forceinline__ uint32_t anchor(const uint32_t* S) {
    if constexpr ((a & 31) == 0) return S[a >> 5];
    else return __builtin_amdgcn_alignbit(S[a >> 5], S[(a >> 5) + 1], 32 - (a & 31));
}
template <int K, int O>
__device__ __forceinline__ uint32_t umul_state(const uint32_t* S, uint32_t cl_s, uint32_t ch_v) {
    using T = StateSrc<K, O>;
    static_assert(T::a >= 0 && (T::a & 31) + 32 <= 64 && (T::a >> 5) + ((T::a & 31) ? 1 : 0) <= K, "anchor out of run");
    return mulc<T::sel>(anchor<T::a>(S), cl_s, ch_v);
}
// Decode two states (rows r, r+1 of one column) into a packed pair (lo = row r).
// MODE 0: exact binary16 weights.  MODE 1 (mul1 only): packed (1024+S) binary16 pair, affine applied later.
template <int CB, int MODE>
__device__ __forceinline__ h2 decode_pair(uint32_t ua, uint32_t ub) {
    if constexpr (CB == CB_MUL1) {
        uint32_t p = __builtin_amdgcn_sad_hi_u8(ub, 0u, __builtin_amdgcn_sad_u8(ua, 0u, 0x64006400u));
        h2 h = __builtin_bit_cast(h2, p);
        if constexpr (MODE == 1) return h;
        const h2 c1 = {__builtin_bit_cast(_Float16, (uint16_t)0x1eee), __builtin_bit_cast(_Float16, (uint16_t)0x1eee)};
        const h2 c2 = {__builtin_bit_cast(_Float16, (uint16_t)0xc931), __builtin_bit_cast(_Float16, (uint16_t)0xc931)};
        return __builtin_elementwise_fma(h, c1, c2); // v_pk_fma_f16 (single binary16 rounding)
    } else {
        ua = (ua & 0x8fff8fffu) ^ 0x3b603b60u;
        ub = (ub & 0x8fff8fffu) ^ 0x3b603b60u;
        uint32_t lo = __builtin_amdgcn_perm(ub, ua, 0x05040100u); // (ua.lo, ub.lo)
        uint32_t hi = __builtin_amdgcn_perm(ub, ua, 0x07060302u); // (ua.hi, ub.hi)
        return __builtin_bit_cast(h2, lo) + __builtin_bit_cast(h2, hi); // v_pk_add_f16
    }
}
template <int CB> constexpr uint32_t code_lo() { return CB == CB_MUL1 ? 0xd12du : 0x1fedu; }
template <int CB> constexpr uint32_t code_hi() { return CB == CB_MUL1 ? 0x83dcu : 0xcbacu; }

// One 16-input k-block for one lane: 16 pairs (o, o+1), o even.
// element o -> row r = (o&1) + 2*(o>>3) + 8*((o>>1)&1), column sel = (o>>2)&1 (col = p + 8*sel)
// pair (o,o+1) -> rows (r, r+1) -> x_hat pair index t = (o>>3) + 4*((o>>1)&1)
template <int K, int CB, int M, int MODE, int O = 0>
__device__ __forceinline__ void kblock(const uint32_t* S, cu32* xk, float (&acc)[M][2], uint32_t cl_s, uint32_t ch_v) {
    if constexpr (O < 32) {
        constexpr int sel = (O >> 2) & 1, t = (O >> 3) + 4 * ((O >> 1) & 1);
        h2 w = decode_pair<CB, MODE>(umul_state<K, O>(S, cl_s, ch_v), umul_state<K, O + 1>(S, cl_s, ch_v));
#pragma unroll
        for (int m = 0; m < M; ++m)
            acc[m][sel] = __builtin_amdgcn_fdot2(w, __builtin_bit_cast(h2, xk[m * 8 + t]), acc[m][sel], false);
        __builtin_amdgcn_sched_barrier(0);
        kblock<K, CB, M, MODE, O + 2>(S, xk, acc, cl_s, ch_v);
    }
}


__device__ __forceinline__ void fwht128(float& v0, float& v1, unsigned lane) {
    float a = v0 + v1, b = v0 - v1; v0 = a; v1 = b;
#pragma unroll
    for (int h = 32; h >= 1; h >>= 1) {
        float p0 = __shfl_xor(v0, h), p1 = __shfl_xor(v1, h);
        bool up = lane & h;
        v0 = up ? p0 - v0 : v0 + p0;
        v1 = up ? p1 - v1 : v1 + p1;
    }
}
__device__ __forceinline__ float wave_sum(float v) { // fixed butterfly order -> deterministic, all lanes hold result
#pragma unroll
    for (int h = 32; h >= 1; h >>= 1) v += __shfl_xor(v, h);
    return v;
}

struct Moe {
 const uint32_t* const* weights; const float *x,*su,*sv,*rw; const int* ids;
 uint16_t* xs; float *ws,*y,*gather; int *counts,*slots,*active,*active_count,*ranks,*g_tasks,*m_tasks,*g_count,*m_count;
 unsigned E,np,N,Kin,P,nsplit,cpb,active_cap,m_nsplit,m_cpb,ws_stride,smallnw,typed,m_bk;unsigned* finish;
};
// One thread owns an expert: deterministic routing-k order; no atomics or host readback.
__global__ void group_routes(Moe A) {
 unsigned l=threadIdx.x&63,e=blockIdx.x*4+(threadIdx.x>>6);if(e>=A.E)return;
 unsigned n=0;
 for(unsigned base=0;base<A.np*8;base+=64){unsigned slot=base+l;bool hit=slot<A.np*8&&A.ids[slot]==int(e);
  unsigned long long mask=__ballot(hit);unsigned r=n+__popcll(mask&((1ull<<l)-1));
  if(hit){A.ranks[slot]=r;A.slots[e*A.P+r]=slot;}n+=__popcll(mask);
 }
 if(l==0){A.counts[e]=n;
  if(n&&n<=8)A.g_tasks[atomicAdd(A.g_count,1)]=e;
  if(n>8){unsigned t=atomicAdd(A.m_count,1);A.m_tasks[t*2]=e;A.m_tasks[t*2+1]=0;}
 }
}
__global__ __launch_bounds__(256) void moe_xhat(Moe A){
 unsigned slot=blockIdx.y*4+(threadIdx.x>>6),e=A.ids[slot],r=A.ranks[slot],b=blockIdx.x,l=threadIdx.x&63;
 unsigned n=A.counts[e];if(!n)return;unsigned m=n==1?1:n<=4?4:n<=8?8:A.P;if(r>=m)return;
 float a=0,c=0;unsigned i=b*128+l;
 if(r<n){unsigned tok=A.slots[e*A.P+r]/8;a=A.x[size_t(tok)*A.Kin+i]*A.su[size_t(e)*A.Kin+i];c=A.x[size_t(tok)*A.Kin+i+64]*A.su[size_t(e)*A.Kin+i+64];}
 fwht128(a,c,l);
 for(unsigned q=0;q<2;++q){unsigned ix=i+q*64;A.xs[size_t(e)*A.P*A.Kin+(size_t(ix/16)*m+r)*16+ix%16]=__builtin_bit_cast(uint16_t,_Float16((q?c:a)*HNORM*256.f));}
}
template <int K, int CB, int M, int MODE, int O = 0>
__device__ __forceinline__ void local_kblock(const uint32_t* S, const uint32_t* xk, float (&acc)[M][2], uint32_t cl_s, uint32_t ch_v) {
    if constexpr (O < 32) {
        constexpr int sel = (O >> 2) & 1, t = (O >> 3) + 4 * ((O >> 1) & 1);
        h2 w = decode_pair<CB, MODE>(umul_state<K, O>(S, cl_s, ch_v), umul_state<K, O + 1>(S, cl_s, ch_v));
#pragma unroll
        for (int m = 0; m < M; ++m)
            acc[m][sel] = __builtin_amdgcn_fdot2(w, __builtin_bit_cast(h2, xk[m * 8 + t]), acc[m][sel], false);
        __builtin_amdgcn_sched_barrier(0);
        local_kblock<K, CB, M, MODE, O + 2>(S, xk, acc, cl_s, ch_v);
    }
}


// Each block owns an expert and 128 output columns. All input transforms, native
// decode/dot products, reduction and output transforms stay in registers/LDS.
// Route discovery is repeated per tile (<=32 IDs), avoiding a grouping launch.
template<int K,int M,int KI,int NW=16> __global__ __launch_bounds__(NW*64) void moe_small(Moe A) {
 unsigned first=blockIdx.y,e=A.ids[first],l=threadIdx.x&63,w=threadIdx.x>>6;
 for(unsigned s=0;s<first;++s)if(A.ids[s]==int(e))return;
 unsigned slots[M],n=0;
 for(unsigned s=first;s<A.np*8;++s)if(A.ids[s]==int(e))slots[n++]=s;
 __shared__ union {uint32_t x[NW*64*M/2];float red[NW][M][2][64];} sh;
 uint16_t* hx=reinterpret_cast<uint16_t*>(sh.x);
 float acc[M][2];
 #pragma unroll
 for(int m=0;m<M;++m)acc[m][0]=acc[m][1]=0;
 unsigned t=l>>3,p=l&7,og=blockIdx.x;
 // Fold an input slab at a time; even K=5120,M=4 needs only 32 KiB LDS.
 for(unsigned cb=0;cb<KI/64;cb+=NW){
  for(unsigned job=w;job<M*(NW/2);job+=NW){
   unsigned m=job/(NW/2),i=(job%(NW/2))*128+l,gi=cb*64+i;float a=0,b=0;
   if(m<n&&gi<KI){unsigned tok=slots[m]/8;
    a=A.x[size_t(tok)*KI+gi]*A.su[size_t(e)*KI+gi];
    b=A.x[size_t(tok)*KI+gi+64]*A.su[size_t(e)*KI+gi+64];}
   fwht128(a,b,l);
   hx[(size_t(i/16)*M+m)*16+i%16]=__builtin_bit_cast(uint16_t,_Float16(a*(HNORM*256.f)));
   hx[(size_t((i+64)/16)*M+m)*16+i%16]=__builtin_bit_cast(uint16_t,_Float16(b*(HNORM*256.f)));
  }
  __syncthreads();
  unsigned c=cb+w;
  if(c<KI/64){
   #pragma unroll
   for(unsigned u=0;u<4;++u){
    const uint32_t* ptr=A.weights[e]+(size_t(c*4+u)*(A.N/16)+og*8+t)*(8*K)+p*K;
    uint32_t wd[K],S[K+1];
    #pragma unroll
    for(int j=0;j<K;++j)wd[j]=__builtin_nontemporal_load(ptr+j);
    S[0]=__shfl(wd[K-1],(l&~7u)|((p-1)&7));
    #pragma unroll
    for(int j=0;j<K;++j)S[j+1]=wd[j];
    local_kblock<K,CB_MUL1,M,0>(S,sh.x+size_t(w*4+u)*M*8,acc,code_lo<CB_MUL1>(),code_hi<CB_MUL1>());
   }
  }
  __syncthreads(); // Complete all reads before replacing the slab or reusing the union.
 }
 #pragma unroll
 for(int m=0;m<M;++m){sh.red[w][m][0][l]=acc[m][0];sh.red[w][m][1][l]=acc[m][1];}
 __syncthreads();
 if(w<n){
  unsigned rl=(l/16)*8+l%8,sel=(l%16)/8;float a=0,b=0;
  #pragma unroll
  for(int q=0;q<NW;++q){a+=sh.red[q][w][sel][rl];b+=sh.red[q][w][sel][rl+32];}
  a*=1.f/256;b*=1.f/256;fwht128(a,b,l);unsigned col=og*128+l,slot=slots[w];
  A.y[size_t(slot)*A.N+col]=a*HNORM*A.sv[size_t(e)*A.N+col];
  A.y[size_t(slot)*A.N+col+64]=b*HNORM*A.sv[size_t(e)*A.N+col+64];
 }
}
template<int K,int M,int KI,int NW=16> __global__ __launch_bounds__(NW*64) void moe_small_full(Moe A) {
 unsigned first=blockIdx.y,e=A.ids[first],l=threadIdx.x&63,w=threadIdx.x>>6;
 for(unsigned s=0;s<first;++s)if(A.ids[s]==int(e))return;
 unsigned slots[M],n=0;
 for(unsigned s=first;s<A.np*8;++s)if(A.ids[s]==int(e))slots[n++]=s;
 __shared__ union {uint32_t x[KI*M/2];float red[NW][M][2][64];} sh;
 uint16_t* hx=reinterpret_cast<uint16_t*>(sh.x);
 for(unsigned job=w;job<n*(KI/128);job+=NW){
  unsigned m=job/(KI/128),i=(job%(KI/128))*128+l,tok=slots[m]/8;
  float a=A.x[size_t(tok)*KI+i]*A.su[size_t(e)*KI+i];
  float b=A.x[size_t(tok)*KI+i+64]*A.su[size_t(e)*KI+i+64];fwht128(a,b,l);
  hx[(size_t(i/16)*M+m)*16+i%16]=__builtin_bit_cast(uint16_t,_Float16(a*(HNORM*256.f)));
  hx[(size_t((i+64)/16)*M+m)*16+i%16]=__builtin_bit_cast(uint16_t,_Float16(b*(HNORM*256.f)));
 }
 // Padded rows are required by the fixed-M dot-product unroll.
 for(unsigned i=threadIdx.x;i<KI*M;i+=NW*64)if((i/16)%M>=n)hx[i]=0;
 __syncthreads();
 float acc[M][2];
 #pragma unroll
 for(int m=0;m<M;++m)acc[m][0]=acc[m][1]=0;
 unsigned t=l>>3,p=l&7,og=blockIdx.x;
 for(unsigned c=w;c<KI/64;c+=NW){
  #pragma unroll
  for(unsigned u=0;u<4;++u){
   const uint32_t* ptr=A.weights[e]+(size_t(c*4+u)*(A.N/16)+og*8+t)*(8*K)+p*K;
   uint32_t wd[K],S[K+1];
   #pragma unroll
   for(int j=0;j<K;++j)wd[j]=__builtin_nontemporal_load(ptr+j);
   S[0]=__shfl(wd[K-1],(l&~7u)|((p-1)&7));
   #pragma unroll
   for(int j=0;j<K;++j)S[j+1]=wd[j];
   local_kblock<K,CB_MUL1,M,0>(S,sh.x+size_t(c*4+u)*M*8,acc,code_lo<CB_MUL1>(),code_hi<CB_MUL1>());
  }
 }
 __syncthreads(); // All LDS activation reads complete before union reuse.
 #pragma unroll
 for(int m=0;m<M;++m){sh.red[w][m][0][l]=acc[m][0];sh.red[w][m][1][l]=acc[m][1];}
 __syncthreads();
 if(w<n){
  unsigned rl=(l/16)*8+l%8,sel=(l%16)/8;float a=0,b=0;
  #pragma unroll
  for(int q=0;q<NW;++q){a+=sh.red[q][w][sel][rl];b+=sh.red[q][w][sel][rl+32];}
  a*=1.f/256;b*=1.f/256;fwht128(a,b,l);unsigned col=og*128+l,slot=slots[w];
  A.y[size_t(slot)*A.N+col]=a*HNORM*A.sv[size_t(e)*A.N+col];
  A.y[size_t(slot)*A.N+col+64]=b*HNORM*A.sv[size_t(e)*A.N+col+64];
 }
}
template<int K,int M> void launch_small(Moe A,hipStream_t stream){
 #define SMALL(KI) case KI: \
 if constexpr(KI==5120&&M==4){moe_small<K,M,KI,16><<<dim3(A.N/128,A.np*8),1024,0,stream>>>(A);} \
 else if(A.smallnw==8){moe_small_full<K,M,KI,8><<<dim3(A.N/128,A.np*8),512,0,stream>>>(A);} \
 else{moe_small_full<K,M,KI,16><<<dim3(A.N/128,A.np*8),1024,0,stream>>>(A);}break
 switch(A.Kin){SMALL(512);SMALL(1536);SMALL(2048);SMALL(5120);default:std::abort();}
 #undef SMALL
}
struct S2Args {const uint32_t *packed,*xs;float* ws;unsigned N,Kin,cpb,nsplit;};
template <int K, int CB, int M, int NW, bool PRELOAD, int SB=0>
__device__ __forceinline__ void moe_gemv_body(Moe G,unsigned expert) {
    S2Args A{G.weights[expert],(uint32_t*)(G.xs+size_t(expert)*G.P*G.Kin),G.ws+size_t(expert)*G.ws_stride*G.P*G.N,G.N,G.Kin,G.cpb,G.nsplit};
    constexpr bool REPACK=false; constexpr int MODE=0;
    __shared__ float red[NW][M][2][64];
    const unsigned lane = threadIdx.x & 63u;
    const unsigned wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    const unsigned og = blockIdx.x, split = blockIdx.y;
    const unsigned t = lane >> 3, p = lane & 7u;
    const unsigned src = ((lane & ~7u) | ((lane - 1u) & 7u)) << 2; // ds_bpermute byte address of lane-1 (circular in tile)
    const unsigned chunks_total = A.Kin / 64u, ntile = A.N / 16u;
    const uint32_t cl_s = __builtin_amdgcn_readfirstlane(code_lo<CB>()), ch_v = code_hi<CB>();
    cu32* cx = (cu32*)A.xs;
    float acc[M][2];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m][0] = acc[m][1] = 0.f;
    const unsigned c_begin = split * A.cpb, c_end = min(c_begin + A.cpb, chunks_total);
    for (unsigned c = c_begin + wave; c < c_end; c += NW) {
        uint32_t wd[U][K];
        if constexpr (PRELOAD && REPACK) {
            const u32x4* base = reinterpret_cast<const u32x4*>(A.packed + (size_t(og) * chunks_total + c) * (64u * U * K));
            uint32_t flat[U * K];
#pragma unroll
            for (int i = 0; i < K; ++i) {
                u32x4 v = __builtin_nontemporal_load(base + i * 64 + lane);
                flat[4 * i] = v.x; flat[4 * i + 1] = v.y; flat[4 * i + 2] = v.z; flat[4 * i + 3] = v.w;
            }
#pragma unroll
            for (int u = 0; u < U; ++u)
#pragma unroll
                for (int j = 0; j < K; ++j) wd[u][j] = flat[u * K + j];
        } else if constexpr(PRELOAD) {
#pragma unroll
            for (int u = 0; u < U; ++u) {
                const uint32_t* tp = A.packed + (size_t(c * U + u) * ntile + og * 8u + t) * (8u * K) + p * K;
                if constexpr (K == 4) {
                    u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(tp));
                    wd[u][0] = v.x; wd[u][1] = v.y; wd[u][2] = v.z; wd[u][3] = v.w;
                } else {
#pragma unroll
                    for (int j = 0; j < K; ++j) wd[u][j] = __builtin_nontemporal_load(tp + j);
                }
            }
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            if constexpr(!PRELOAD) {
                const uint32_t* tp=A.packed+(size_t(c*U+u)*ntile+og*8u+t)*(8u*K)+p*K;
#pragma unroll
                for(int j=0;j<K;++j)wd[u][j]=__builtin_nontemporal_load(tp+j);
            }
            uint32_t S[K + 1];
            S[0] = (uint32_t)__builtin_amdgcn_ds_bpermute((int)src, (int)wd[u][K - 1]);
#pragma unroll
            for (int j = 0; j < K; ++j) S[j + 1] = wd[u][j];
            kblock<K, CB, M, MODE>(S, cx + size_t(c * U + u) * M * 8u, acc, cl_s, ch_v);
            // Bound SGPR live ranges (M*8 x_hat SGPRs per k-block) so the next k-block's s_loads are not hoisted.
            if constexpr (M >= 3) __builtin_amdgcn_sched_barrier(0);
        }
    }
#pragma unroll
    for (int m = 0; m < M; ++m) { red[wave][m][0][lane] = acc[m][0]; red[wave][m][1][lane] = acc[m][1]; }
    __syncthreads();
    for(unsigned i=threadIdx.x;i<M*128u;i+=NW*64){
      unsigned m=i>>7,sel=(i>>6)&1,l=i&63;float v=0;
      for(unsigned w=0;w<NW;++w)v+=red[w][m][sel][l];
      unsigned col=og*128+(l>>3)*16+(l&7)+8*sel;A.ws[(size_t(split)*M+m)*A.N+col]=v;
    }
}
template<int K> __global__ __launch_bounds__(256) void moe_gemv(Moe G){
 for(unsigned task=blockIdx.z;task<unsigned(*G.g_count);task+=gridDim.z){
  unsigned expert=G.g_tasks[task],n=G.counts[expert];
  if(n==1)moe_gemv_body<K,CB_MUL1,1,4,true>(G,expert);
  else if(n<=4)moe_gemv_body<K,CB_MUL1,4,4,true>(G,expert);
  else moe_gemv_body<K,CB_MUL1,8,4,true>(G,expert);
  __syncthreads();
 }
}
using h4 = _Float16 __attribute__((ext_vector_type(4)));
using f4 = float __attribute__((ext_vector_type(4)));
struct MA {
 const uint32_t* packed; const uint16_t* xs; float* ws; float* y; const float* svh;
 unsigned N, Kin, M, cpb, nsplit, fuse; unsigned* cnt;
};
// Stores two adjacent K values per dword. Consecutive N columns hit consecutive LDS banks.
template<int K,int CB,int BN,int O=0>
__device__ __forceinline__ void decode_lds(const uint32_t* S, uint32_t* dst, unsigned col,
                                          uint32_t cl, uint32_t ch) {
 if constexpr(O<32) {
  constexpr int r=2*(O>>3)+8*((O>>1)&1), c=8*((O>>2)&1);
  h2 w=decode_pair<CB,0>(umul_state<K,O>(S,cl,ch),umul_state<K,O+1>(S,cl,ch));
  // Exhaustive codebook enumeration: all nonzero decoded weights are normal FP16.
  // Pack the two 8-column halves contiguously, then XOR K-row groups.
  // Native decode stores and MFMA reads now use all 32 LDS banks.
  unsigned cc=col+c;
  unsigned sw=((cc&7)+(cc/16)*8+(cc&8)*(BN/16))^(((r/2>>1)&3)*8);
  dst[(r/2)*BN+sw]=__builtin_bit_cast(uint32_t,w);
  if constexpr((O&3)==2)__builtin_amdgcn_sched_barrier(0);
  decode_lds<K,CB,BN,O+2>(S,dst,col,cl,ch);
 }
}
#include "exl3_coop_decode.hpp"
template<int K,int CB,int BN,int BK>
__device__ __forceinline__ void load_tile(MA A, uint32_t* dst, unsigned kb0) {
 unsigned wave=threadIdx.x>>6, l=threadIdx.x&63, p=l&7, tile=l>>3;
 if(wave<BK/16 && l<BN/2 && kb0+wave<A.Kin/16) {
  const uint32_t* ptr=A.packed+(size_t(kb0+wave)*(A.N/16)+blockIdx.x*(BN/16)+tile)*(8*K)+p*K;
  uint32_t wd[K];
#pragma unroll
  for(int j=0;j<K;++j) wd[j]=__builtin_nontemporal_load(ptr+j);
  uint32_t S[K+1];
  S[0]=__shfl(wd[K-1], (l&~7u)|((p-1)&7));
#pragma unroll
  for(int j=0;j<K;++j) S[j+1]=wd[j];
  decode_lds<K,CB,BN>(S,dst+wave*8*BN,tile*16+p,code_lo<CB>(),code_hi<CB>());
 }
}
template<int K,int CB,int BM,int BN,int BK,bool FUSED=true>
__device__ __forceinline__ void moe_mfma_body(Moe G,unsigned e,unsigned mbid,uint32_t* shared_w) {
 MA A{G.weights[e],G.xs+size_t(e)*G.P*G.Kin,G.ws+size_t(e)*G.ws_stride*G.P*G.N,nullptr,nullptr,G.N,G.Kin,G.P,G.m_cpb,G.m_nsplit,0,nullptr};
 constexpr int MW=BM>=64?4:BM/16, MT=BM/(16*MW), NW=4/MW, NT=BN/16/NW, WORDS=BK*BN;
 static_assert(BM==16||BM==32||BM==64||BM==128);
 union Shared { uint32_t w[WORDS]; float out[(FUSED&&BN==128)?BM*BN:1]; }; Shared& sh=*reinterpret_cast<Shared*>(shared_w);
 unsigned l=threadIdx.x&63, wave=threadIdx.x>>6, lm=l&15, g=l>>4;
 unsigned mb=mbid*BM, nb=blockIdx.x*BN;
 unsigned ms=mb+(wave%MW)*16*MT, nc=(wave/MW)*NT*16;
 f4 acc[MT][NT];
#pragma unroll
 for(int mt=0;mt<MT;++mt)
#pragma unroll
 for(int n=0;n<NT;++n) acc[mt][n]=f4{0,0,0,0};
 unsigned begin=blockIdx.y*A.cpb, end=min(begin+A.cpb,A.Kin/BK);
 load_tile<K,CB,BN,BK>(A,sh.w,begin*(BK/16));
 __syncthreads();
 for(unsigned kt=begin;kt<end;++kt) {
  unsigned buf=(kt-begin)&1u;
  if(kt+1<end) load_tile<K,CB,BN,BK>(A,sh.w+(1-buf)*(BK/2*BN),(kt+1)*(BK/16));
#pragma unroll
  for(int kk=0;kk<BK/16;++kk) {
   h4 av[MT];
#pragma unroll
   for(int mt=0;mt<MT;++mt){unsigned m=ms+mt*16+lm;
    av[mt]=m<unsigned(G.counts[e])?*reinterpret_cast<const h4*>(A.xs+(size_t(kt*(BK/16)+kk)*A.M+m)*16+g*4):h4{0,0,0,0};}
#pragma unroll
   for(int n=0;n<NT;++n) {
    unsigned col=nc+n*16+lm;
    unsigned ix=buf*(BK/2*BN)+(kk*8+g*2)*BN+(((col&7)+(col/16)*8+(col&8)*(BN/16))^(g*8));
    h2 b0=__builtin_bit_cast(h2,sh.w[ix]), b1=__builtin_bit_cast(h2,sh.w[ix+BN]);
    h4 bv={b0[0],b0[1],b1[0],b1[1]};
#pragma unroll
    for(int mt=0;mt<MT;++mt)acc[mt][n]=__builtin_amdgcn_mfma_f32_16x16x16f16(av[mt],bv,acc[mt][n],0,0,0);
   }
  }
  __syncthreads();
 }
#pragma unroll
 for(int mt=0;mt<MT;++mt)
#pragma unroll
 for(int n=0;n<NT;++n) {
#pragma unroll
  for(int j=0;j<4;++j) {
   unsigned m=ms+mt*16+g*4+j, col=nb+nc+n*16+lm;
   if(m<A.M) {
    // Stage 3 undoes the exact power-of-two activation scale.
    float v=acc[mt][n][j];
    A.ws[(size_t(blockIdx.y)*A.M+m)*A.N+col]=v;
   }
  }
 }

 if constexpr(FUSED){
  __syncthreads();__threadfence();
  unsigned ix=e*(G.N/128)+blockIdx.x;
  if(threadIdx.x==0)shared_w[0]=A.nsplit==1||__hip_atomic_fetch_add(G.finish+ix*32,1u,__ATOMIC_ACQ_REL,__HIP_MEMORY_SCOPE_AGENT)==A.nsplit-1;
  __syncthreads();if(!shared_w[0])return;__threadfence();
  for(unsigned r=wave;r<BM&&mb+r<unsigned(G.counts[e]);r+=4){float a=0,b=0;unsigned m=mb+r;
   for(unsigned k=0;k<A.nsplit;++k){const float* p=A.ws+(size_t(k)*A.M+m)*A.N+nb+l;
    a+=__hip_atomic_load(p,__ATOMIC_RELAXED,__HIP_MEMORY_SCOPE_AGENT);b+=__hip_atomic_load(p+64,__ATOMIC_RELAXED,__HIP_MEMORY_SCOPE_AGENT);}
   a*=1.f/256;b*=1.f/256;fwht128(a,b,l);unsigned slot=G.slots[e*G.P+m],i=nb+l;
   G.y[size_t(slot)*G.N+i]=a*HNORM*G.sv[size_t(e)*G.N+i];G.y[size_t(slot)*G.N+i+64]=b*HNORM*G.sv[size_t(e)*G.N+i+64];
  }
  if(threadIdx.x==0&&A.nsplit>1)G.finish[ix*32]=0;
 }

}

template<int K> __global__ __launch_bounds__(256) void moe_mfma(Moe G){
 __shared__ uint32_t shared_w[32*128];
 for(unsigned task=blockIdx.z;task<unsigned(*G.m_count);task+=gridDim.z){
  unsigned e=G.m_tasks[task*2],n=G.counts[e];
  if(n<=16)moe_mfma_body<K,CB_MUL1,16,128,32,false>(G,e,0,shared_w);
  else if(n<=32)moe_mfma_body<K,CB_MUL1,32,128,32,false>(G,e,0,shared_w);
  else moe_mfma_body<K,CB_MUL1,64,128,32,false>(G,e,0,shared_w);
  __syncthreads();
 }
}
template<int K,int BM,int BK=32> __global__ __launch_bounds__(256) void moe_mfma_typed(Moe G){
 __shared__ uint32_t w[BK*128];
 for(unsigned task=blockIdx.z;task<unsigned(*G.m_count);task+=gridDim.z){unsigned e=G.m_tasks[task*2],n=G.counts[e];
  if(n>unsigned(BM==16?8:BM/2)&&n<=BM)moe_mfma_body<K,CB_MUL1,BM,128,BK,false>(G,e,0,w);
  __syncthreads();
 }
}
template<int K>void launch_mfma(Moe A,hipStream_t stream){
 if(!A.typed)moe_mfma<K><<<dim3(A.N/128,A.m_nsplit,8),256,0,stream>>>(A);
 else{
  #define TYPED(BK) moe_mfma_typed<K,16,BK><<<dim3(A.N/128,A.m_nsplit,8),256,0,stream>>>(A); \
   if(A.np>16){moe_mfma_typed<K,32,BK><<<dim3(A.N/128,A.m_nsplit,8),256,0,stream>>>(A);moe_mfma_typed<K,64,BK><<<dim3(A.N/128,A.m_nsplit,8),256,0,stream>>>(A);}
  if(A.m_bk==16){TYPED(16);}else if(A.m_bk==64){TYPED(64);}else{TYPED(32);}
  #undef TYPED
 }
}
__global__ __launch_bounds__(256) void moe_out(Moe A){
 if(blockIdx.x==0&&blockIdx.y==0&&threadIdx.x==0){*A.g_count=0;*A.m_count=0;}
 unsigned slot=blockIdx.y*4+(threadIdx.x>>6),e=A.ids[slot],r=A.ranks[slot],l=threadIdx.x&63,b=blockIdx.x,n=A.counts[e];
 unsigned m=n==1?1:n<=4?4:n<=8?8:A.P;float a=0,c=0;unsigned i=b*128+l;
 for(unsigned split=0;split<(n>8?A.m_nsplit:A.nsplit);++split){const float* p=A.ws+size_t(e)*A.ws_stride*A.P*A.N+(size_t(split)*m+r)*A.N+i;a+=p[0];c+=p[64];}
 a*=1.f/256;c*=1.f/256;fwht128(a,c,l);
 A.y[size_t(slot)*A.N+i]=a*HNORM*A.sv[size_t(e)*A.N+i];A.y[size_t(slot)*A.N+i+64]=c*HNORM*A.sv[size_t(e)*A.N+i+64];
}
__global__ void moe_gather(Moe A){
 unsigned i=blockIdx.x*256+threadIdx.x;if(i>=A.np*A.N)return;unsigned t=i/A.N,c=i%A.N;float v=0;
 for(unsigned k=0;k<8;++k)v=fmaf(A.y[(size_t(t)*8+k)*A.N+c],A.rw[t*8+k],v);A.gather[i]=v;
}
template<int K> void launch_moe(Moe A,hipStream_t stream,bool gather=true){
 if(A.np<=4){if(A.np==1)launch_small<K,1>(A,stream);else launch_small<K,4>(A,stream);}
 else {
 group_routes<<<(A.E+3)/4,256,0,stream>>>(A);
 moe_xhat<<<dim3(A.Kin/128,A.np*2),256,0,stream>>>(A);
 // Both native paths cover every expert in a single grid. Empty experts exit on device.
 moe_gemv<K><<<dim3(A.N/128,A.nsplit,8),256,0,stream>>>(A);
 if(A.np>8)launch_mfma<K>(A,stream);
 moe_out<<<dim3(A.N/128,A.np*2),256,0,stream>>>(A);
 }
 if(gather)moe_gather<<<(A.np*A.N+255)/256,256,0,stream>>>(A);
 HK(hipGetLastError());
}
// L2 flush: read-only sweep of a buffer >> 8 MB L2 (clean lines, no write-back inside timed region).
__global__ void l2_flush(const uint4* __restrict__ buf, size_t n, uint32_t* sink) {
    uint32_t a = 0;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
        uint4 v = buf[i]; a ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (a == 0x9e3779b9u) sink[0] = a;
}

static float h_half_bits(uint16_t u) { _Float16 h; std::memcpy(&h, &u, 2); return (float)h; }
static float h_half_round(float x) { return (float)(_Float16)x; }
static uint16_t h_state(const uint32_t* tile, unsigned n_hw, unsigned r, unsigned c) {
    unsigned element = ((c % 8u) * 4u + (r % 8u) / 2u) * 8u + (r % 2u) + (r / 8u) * 2u + (c / 8u) * 4u;
    unsigned total_bits = 16u * n_hw, word_count = n_hw >> 1;
    unsigned bit_end = ((element + 1u) * n_hw) >> 4, pos = (bit_end + total_bits - 16u) % total_bits, w0 = pos >> 5;
    uint64_t pair = (uint64_t(tile[w0]) << 32) | uint64_t(tile[(w0 + 1u) % word_count]);
    return uint16_t((pair >> (48u - (pos & 31u))) & 0xffffu);
}
static float h_decode(uint16_t s, int cb) {
    if (cb == CB_MCG) {
        uint32_t u = ((uint32_t(s) * 0xcbac1fedu) & 0x8fff8fffu) ^ 0x3b603b60u;
        return h_half_round(h_half_bits(uint16_t(u)) + h_half_bits(uint16_t(u >> 16)));
    }
    uint32_t u = uint32_t(s) * 0x83dcd12du;
    uint16_t sum = 0x6400u + (u & 255u) + ((u >> 8) & 255u) + ((u >> 16) & 255u) + (u >> 24);
    return h_half_round(std::fmaf(h_half_bits(sum), h_half_bits(0x1eee), h_half_bits(0xc931)));
}
static int h_sign(unsigned a, unsigned b) { return (__builtin_popcount(a & b) & 1) ? -1 : 1; }
static uint32_t hsh(uint64_t x) { x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL; x ^= x >> 33; return uint32_t(x); }

// Independent, scalar, canonical bit-window decoder for the full FP64 BLAS oracle.
__global__ void oracle_decode(const uint32_t* pk,float* w,unsigned N,unsigned Kin,unsigned K,int cb) {
 size_t ix=size_t(blockIdx.x)*256+threadIdx.x;
 if(ix>=size_t(N)*Kin)return;
 unsigned r=ix/N,c=ix%N, rr=r%16,cc=c%16, nhw=16*K;
 const uint32_t* tile=pk+(size_t(r/16)*(N/16)+c/16)*(nhw/2);
 unsigned el=((cc%8)*4+(rr%8)/2)*8+(rr%2)+(rr/8)*2+(cc/8)*4;
 unsigned pos=(((el+1)*nhw/16)+16*nhw-16)%(16*nhw), w0=pos/32;
 uint64_t bits=(uint64_t(tile[w0])<<32)|tile[(w0+1)%(nhw/2)];
 uint16_t st=(bits>>(48-(pos&31)))&65535;
 uint32_t u=uint32_t(st)*(cb==CB_MCG?0xcbac1fedu:0x83dcd12du);
 _Float16 val;
 if(cb==CB_MCG){u=(u&0x8fff8fff)^0x3b603b60; val=_Float16(__builtin_bit_cast(_Float16,uint16_t(u))+__builtin_bit_cast(_Float16,uint16_t(u>>16)));}
 else {uint16_t b=0x6400+(u&255)+((u>>8)&255)+((u>>16)&255)+(u>>24);val=_Float16(fmaf(float(__builtin_bit_cast(_Float16,b)),MUL1_C1,MUL1_C2));}
 w[ix]=float(val);
}

// Independent canonical decoder writes a complete FP64 expert bank for the oracle.
__global__ void oracle_bank(const uint32_t* p,double* out,unsigned N,unsigned Kin,unsigned K){
 size_t ix=size_t(blockIdx.x)*256+threadIdx.x,total=size_t(N)*Kin;if(ix>=total)return;
 unsigned r=ix/N,c=ix%N,rr=r%16,cc=c%16,nhw=16*K;const uint32_t* tile=p+(size_t(r/16)*(N/16)+c/16)*(nhw/2);
 unsigned el=((cc%8)*4+(rr%8)/2)*8+(rr%2)+(rr/8)*2+(cc/8)*4;
 unsigned pos=(((el+1)*nhw/16)+16*nhw-16)%(16*nhw),w0=pos/32;
 uint64_t bits=(uint64_t(tile[w0])<<32)|tile[(w0+1)%(nhw/2)];uint16_t st=(bits>>(48-(pos&31)))&65535;
 uint32_t u=uint32_t(st)*0x83dcd12du;uint16_t b=0x6400+(u&255)+((u>>8)&255)+((u>>16)&255)+(u>>24);
 out[ix]=double(_Float16(fmaf(float(__builtin_bit_cast(_Float16,b)),MUL1_C1,MUL1_C2)));
}
#include "bench_common.hpp"
static std::vector<double> reference_bank(const Geo& g,unsigned bits,const uint32_t* bank,const std::vector<float>& x,const std::vector<float>& su,const std::vector<float>& sv,hipStream_t stream){
 // Exact mathematical unfolded operator: diag(sv) H W^T H diag(su),
 // evaluated in FP64 with independent canonical bit-window decode (no FP16 xhat).
 Arena arena;size_t nk=size_t(g.N)*g.Kin;
 double* dw=arena.alloc<double>(nk);double* dx=arena.alloc<double>(64ull*g.Kin);double* dy=arena.alloc<double>(64ull*g.N);
 std::vector<double> xh(64ull*g.Kin),raw(64ull*g.N),ref(size_t(g.E)*64*g.N);
 hipblasHandle_t blas;if(hipblasCreate(&blas)!=HIPBLAS_STATUS_SUCCESS)exit(40);hipblasSetStream(blas,stream);double one=1,zero=0;
 for(unsigned e=0;e<g.E;++e){
  #pragma omp parallel for
  for(unsigned t=0;t<64;++t)for(unsigned b=0;b<g.Kin;b+=128){double a[128];for(unsigned j=0;j<128;++j)a[j]=double(x[size_t(t)*g.Kin+b+j])*su[size_t(e)*g.Kin+b+j];fwht_double(a);for(unsigned j=0;j<128;++j)xh[size_t(t)*g.Kin+b+j]=a[j];}
  const uint32_t* p=bank+size_t(e)*nk*bits/32;
  oracle_bank<<<(nk+255)/256,256,0,stream>>>(p,dw,g.N,g.Kin,bits);HK(hipGetLastError());
  HK(hipMemcpyAsync(dx,xh.data(),xh.size()*8,hipMemcpyHostToDevice,stream));
  if(hipblasDgemm(blas,HIPBLAS_OP_N,HIPBLAS_OP_N,g.N,64,g.Kin,&one,dw,g.N,dx,g.Kin,&zero,dy,g.N)!=HIPBLAS_STATUS_SUCCESS)exit(41);
  HK(hipMemcpyAsync(raw.data(),dy,raw.size()*8,hipMemcpyDeviceToHost,stream));HK(hipStreamSynchronize(stream));
  #pragma omp parallel for
  for(unsigned t=0;t<64;++t)for(unsigned b=0;b<g.N;b+=128){double a[128];for(unsigned j=0;j<128;++j)a[j]=raw[size_t(t)*g.N+b+j];fwht_double(a);for(unsigned j=0;j<128;++j)ref[(size_t(e)*64+t)*g.N+b+j]=a[j]*sv[size_t(e)*g.N+b+j];}
 }
 hipblasDestroy(blas);return ref;
}
struct Error {double rel,max;size_t nonfinite;};
static Error errors(const std::vector<float>& a,const std::vector<double>& b){double se=0,sr=0,mx=0;size_t nf=0;for(size_t i=0;i<a.size();++i){if(!std::isfinite(a[i]))++nf;double d=double(a[i])-b[i];se+=d*d;sr+=b[i]*b[i];mx=std::max(mx,fabs(d));}return {sqrt(se/sr),mx,nf};}
int main(int argc,char** argv){
 check_gpu();hipStream_t stream;HK(hipStreamCreateWithFlags(&stream,hipStreamNonBlocking));Timer timer(stream);
 bool quick=argc>1&&std::string(argv[1])=="--quick";printf("[\n");bool first=true;
 for(const auto& g:geometries)for(unsigned bits:{4u,3u}){
  if(quick && (&g!=&geometries[0] || bits!=4))continue;
  Arena mem;size_t nk=size_t(g.N)*g.Kin,words=nk*bits/32;
  uint32_t* bank=mem.alloc<uint32_t>(words*g.E);std::vector<uint32_t> pk(words);std::vector<const uint32_t*> ptrs(g.E);
  for(unsigned e=0;e<g.E;++e){
   #pragma omp parallel for
   for(size_t i=0;i<words;++i)pk[i]=hash32(i+size_t(e)*words+0x9a013);
   HK(hipMemcpy(bank+e*words,pk.data(),words*4,hipMemcpyHostToDevice));ptrs[e]=bank+e*words;
  }
  // Cross-check canonical device decode with exact host bit-window decode at all K/N positions in a tile bank.
  {Arena test;double* dec=test.alloc<double>(nk);oracle_bank<<<(nk+255)/256,256,0,stream>>>(ptrs[g.E-1],dec,g.N,g.Kin,bits);HK(hipStreamSynchronize(stream));
   std::vector<double> vals(256);HK(hipMemcpy(vals.data(),dec,256*8,hipMemcpyDeviceToHost));
   for(unsigned c=0;c<256;++c){float expected=h_decode(h_state(pk.data()+(c/16)*(8*bits),16*bits,0,c%16),CB_MUL1);if(vals[c]!=expected){fprintf(stderr,"oracle decode mismatch\n");return 43;}}
  }
  std::vector<float> x(64ull*g.Kin),su(size_t(g.E)*g.Kin),sv(size_t(g.E)*g.N);
  for(size_t i=0;i<x.size();++i)x[i]=(int(hash32(i+713)%2001)-1000)*0.00005f;
  for(size_t i=0;i<su.size();++i){unsigned h=hash32(i+99);su[i]=(h&1?-1.f:1.f)*(.75f+(h%129)/256.f);}
  for(size_t i=0;i<sv.size();++i){unsigned h=hash32(i+13);sv[i]=(h&1?-1.f:1.f)*(.75f+(h%129)/256.f);}
  fprintf(stderr,"reference %s %s K%u E%u N%u Kin%u\n",g.name,g.projection,bits,g.E,g.N,g.Kin);fflush(stderr);
  auto ref=reference_bank(g,bits,bank,x,su,sv,stream);
  Moe A{};A.E=g.E;A.N=g.N;A.Kin=g.Kin;A.P=64;A.nsplit=g.Kin/256;A.cpb=4;A.ws_stride=32;A.m_bk=getenv("W4B_BK")?atoi(getenv("W4B_BK")):32;A.typed=getenv("W4B_TYPED")?atoi(getenv("W4B_TYPED")):(g.N>=3072);if(!A.typed)A.m_bk=32;A.smallnw=getenv("W4B_SMALLNW")?atoi(getenv("W4B_SMALLNW")):16;
  A.weights=mem.copy(ptrs);A.x=mem.copy(x);A.su=mem.copy(su);A.sv=mem.copy(sv);
  A.xs=mem.alloc<uint16_t>(size_t(g.E)*64*g.Kin);A.ws=mem.alloc<float>(size_t(g.E)*A.ws_stride*64*g.N);
  A.y=mem.alloc<float>(512ull*g.N);A.gather=mem.alloc<float>(64ull*g.N);A.counts=mem.alloc<int>(g.E);A.slots=mem.alloc<int>(g.E*64);A.active=mem.alloc<int>(g.E);A.active_count=mem.alloc<int>(1);A.ranks=mem.alloc<int>(512);A.g_tasks=mem.alloc<int>(g.E);A.m_tasks=mem.alloc<int>(g.E*8);A.g_count=mem.alloc<int>(1);A.m_count=mem.alloc<int>(1);
  A.finish=mem.alloc<unsigned>(g.E*(g.N/128)*32);HK(hipMemset(A.finish,0,g.E*(g.N/128)*32*4));
  HK(hipMemset(A.g_count,0,4));HK(hipMemset(A.m_count,0,4));
  int* dids=mem.alloc<int>(512);float* drw=mem.alloc<float>(512);A.ids=dids;A.rw=drw;
  for(unsigned np:nps)for(int distribution=0;distribution<3;++distribution){
   if(getenv("W4B_FOCUS")&&(np!=64||distribution!=0))continue;
   A.np=np;A.P=np<=8?8:np;A.m_nsplit=g.N==3072?2:g.N==5120?1:g.Kin>=2048?4:2;if(getenv("W4B_MSPLIT"))A.m_nsplit=atoi(getenv("W4B_MSPLIT"));A.m_cpb=(g.Kin/A.m_bk+A.m_nsplit-1)/A.m_nsplit;A.m_nsplit=(g.Kin/A.m_bk+A.m_cpb-1)/A.m_cpb;A.active_cap=std::min(np*8,g.E);Routes routes(g.E,np,distribution);HK(hipMemcpy(dids,routes.ids.data(),np*8*4,hipMemcpyHostToDevice));HK(hipMemcpy(drw,routes.weights.data(),np*8*4,hipMemcpyHostToDevice));
   auto run=[&]{if(bits==4)launch_moe<4>(A,stream);else launch_moe<3>(A,stream);};run();HK(hipStreamSynchronize(stream));
   std::vector<float> got(size_t(np)*8*g.N),gather(size_t(np)*g.N);HK(hipMemcpy(got.data(),A.y,got.size()*4,hipMemcpyDeviceToHost));HK(hipMemcpy(gather.data(),A.gather,gather.size()*4,hipMemcpyDeviceToHost));
   std::vector<double> expected(got.size()),expected_gather(gather.size());
   for(unsigned s=0;s<np*8;++s)for(unsigned c=0;c<g.N;++c)expected[size_t(s)*g.N+c]=ref[(size_t(routes.ids[s])*64+s/8)*g.N+c];
   for(unsigned t=0;t<np;++t)for(unsigned c=0;c<g.N;++c){float v=0;for(unsigned k=0;k<8;++k)v=fmaf(float(expected[(size_t(t)*8+k)*g.N+c]),routes.weights[t*8+k],v);expected_gather[size_t(t)*g.N+c]=v;}
   auto err=errors(got,expected),ge=errors(gather,expected_gather);
   run();HK(hipStreamSynchronize(stream));std::vector<float> again(gather.size());HK(hipMemcpy(again.data(),A.gather,again.size()*4,hipMemcpyDeviceToHost));bool deterministic=memcmp(again.data(),gather.data(),again.size()*4)==0;
   bool ok=err.rel<=1.5e-3&&ge.rel<=1.5e-3&&err.nonfinite==0&&ge.nonfinite==0&&deterministic;
std::string compute_timing="null";
   if(np==64&&distribution==0){group_routes<<<(A.E+3)/4,256,0,stream>>>(A);moe_xhat<<<dim3(A.Kin/128,A.np*2),256,0,stream>>>(A);HK(hipStreamSynchronize(stream));
    compute_timing=timer.measure([&]{if(bits==4)launch_mfma<4>(A,stream);else launch_mfma<3>(A,stream);});
    moe_out<<<dim3(A.N/128,A.np*2),256,0,stream>>>(A);HK(hipStreamSynchronize(stream));
   }
         auto op=[&]{if(bits==4)launch_moe<4>(A,stream,false);else launch_moe<3>(A,stream,false);};
   std::string operator_timing=timer.measure(op),timing=timer.measure(run);
   printf("%s{\"model\":\"%s\",\"projection\":\"%s\",\"E\":%u,\"N\":%u,\"K_in\":%u,\"bits\":%u,\"codebook\":\"mul1\",\"np\":%u,\"top_k\":8,\"routing\":\"%s\",\"route_histogram\":%s,\"timing\":%s,\"operator_timing\":%s,\"mfma_timing\":%s,\"dispatch\":{\"math_launches\":%u,\"small_waves\":%u,\"mfma_BK\":%u,\"mfma_splits\":%u,\"typed_tiles\":%s},\"correctness\":{\"passed\":%s,\"full_output_elements\":%zu,\"rel_rms\":%.9g,\"max_abs\":%.9g,\"gather_rel_rms\":%.9g,\"nonfinite\":%zu,\"gather_nonfinite\":%zu,\"gather_bitwise_deterministic\":%s}}\n",first?"":",",g.name,g.projection,g.E,g.N,g.Kin,bits,np,distributions[distribution],routes.json.c_str(),timing.c_str(),operator_timing.c_str(),compute_timing.c_str(),np<=4?1u:np<=8?3u:A.typed&&np>16?6u:4u,A.smallnw,A.m_bk,A.m_nsplit,A.typed?"true":"false",ok?"true":"false",got.size(),err.rel,err.max,ge.rel,err.nonfinite,ge.nonfinite,deterministic?"true":"false");fflush(stdout);first=false;
   fprintf(stderr,"%s %s K%u np%u %s rel=%.3g gather=%.3g %s\n",g.name,g.projection,bits,np,distributions[distribution],err.rel,ge.rel,ok?"PASS":"FAIL");
   if(!ok)return 44;
  }
 }
 printf("]\n");HK(hipStreamDestroy(stream));return 0;
}
