#include "runtime.hpp"
#include <hip/hip_fp16.h>
#include <cmath>
#include <cstring>
#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx90a__)
#error EXL3 requires exact gfx90a, not a generic gfx9 or wave32 target
#endif
namespace exl3 {
using Half4 = _Float16 __attribute__((ext_vector_type(4)));
using Float4 = float __attribute__((ext_vector_type(4)));
__device__ inline float half_round(float x) { return __half2float(__float2half_rn(x)); }
__device__ inline float half_bits(uint16_t u) { return __half2float(__ushort_as_half(u)); }
// Exact 16x32->32 multiply using 2x full-rate CDNA2 v_mul_u32_u24 instead of
// quarter-rate v_mul_lo_u32 on gfx90a. Exact for all uint16_t a and uint32_t b.
// Inline AMDGCN asm prevents LLVM InstCombine from re-folding (hi<<8)+lo back
// into quarter-rate v_mul_lo_u32.
__device__ inline uint32_t mul_u16_u32_u24(uint16_t a, uint32_t b) {
    uint32_t x = uint32_t(a);
    uint32_t hi, lo;
    asm("v_mul_u32_u24 %0, %1, %2" : "=v"(hi) : "s"(b >> 8), "v"(x));
    asm("v_mul_u32_u24 %0, %1, %2" : "=v"(lo) : "s"(b & 0xFFu), "v"(x));
    return (hi << 8) + lo;
}
__device__ inline uint16_t state_at_n(const uint32_t* tile, unsigned n_hw, unsigned r, unsigned c, unsigned window = 16u) {
    unsigned element = ((c % 8u) * 4u + (r % 8u) / 2u) * 8u + (r % 2u) + (r / 8u) * 2u + (c / 8u) * 4u;
    unsigned total_bits = 16u * n_hw;
    unsigned word_count = n_hw >> 1;
    unsigned bit_end = ((element + 1u) * n_hw) >> 4;
    unsigned pos = (bit_end + total_bits - 16u) % total_bits;
    unsigned w0 = pos >> 5;
    uint64_t pair = (uint64_t(tile[w0]) << 32) | uint64_t(tile[(w0 + 1u) % word_count]);
    uint32_t win_mask = (1u << window) - 1u;
    return uint16_t((pair >> (48u - (pos & 31u))) & win_mask);
}
__device__ inline float decode(uint16_t state, Codebook cb) {
    if (cb == Codebook::mcg) {
        uint32_t u = (mul_u16_u32_u24(state, 0xcbac1fedu) & 0x8fff8fffu) ^ 0x3b603b60u;
        return half_round(half_bits(uint16_t(u)) + half_bits(uint16_t(u >> 16)));
    }
    uint32_t u = mul_u16_u32_u24(state, 0x83dcd12du);
    uint16_t sum = 0x6400u + (u & 255u) + ((u >> 8) & 255u) + ((u >> 16) & 255u) + (u >> 24);
    return half_round(fmaf(half_bits(sum), half_bits(0x1eee), half_bits(0xc931)));
}
__device__ inline float packed_value(const Matrix& m, unsigned r, unsigned c, unsigned n_hw = 0u) {
    n_hw = n_hw ? n_hw : (m.n_halfwords ? unsigned(m.n_halfwords) : unsigned(8u * m.rate_x2));
    const auto* tile = m.packed + ((size_t(r / 16u) * (m.padded_outputs / 16u) + c / 16u) * (n_hw >> 1));
    return decode(state_at_n(tile, n_hw, r % 16u, c % 16u, m.window), m.codebook);
}
__global__ void codebook_probe(const uint16_t* states, Codebook cb, unsigned count, float* values) {
    unsigned i = blockIdx.x * 64u + threadIdx.x; if (i < count) values[i] = decode(states[i], cb);
}
__global__ void state_probe(const uint32_t* tiles, unsigned n_hw, Codebook cb, unsigned window,
                            unsigned count, uint16_t* states, float* values) {
    unsigned i = blockIdx.x * 64u + threadIdx.x;
    if (i < count) {
        unsigned r = (i % 256u) / 16u, c = i % 16u;
        auto s = state_at_n(tiles + (i / 256u) * (n_hw >> 1), n_hw, r, c, window);
        states[i] = s;
        values[i] = decode(s, cb);
    }
}
__global__ void decode_weights(const Matrix* matrices,float* raw,unsigned inputs,unsigned outputs) {
    auto& m=matrices[blockIdx.y];size_t i=size_t(blockIdx.x)*64+threadIdx.x;
    if(i<size_t(inputs)*outputs)raw[size_t(blockIdx.y)*inputs*outputs+i]=packed_value(m,i/outputs,i%outputs);
}
// Canonical materialization uses normalized H products accumulated in ascending FP32
// order and binary16 RNE after each transform and scale. Padding remains part of W;
// zero-padding happens on the input, before the complete output is cropped.
__device__ inline float hsign(unsigned a,unsigned b) { return (__popc(a&b)&1)?-1.f:1.f; }
__global__ void materialize_left(const Matrix* matrices,const float* raw,float* tmp,unsigned inputs,unsigned outputs) {
    unsigned e=blockIdx.y;size_t i=size_t(blockIdx.x)*64+threadIdx.x;
    if(i>=size_t(inputs)*outputs)return;auto& m=matrices[e];size_t base=size_t(e)*inputs*outputs;
    if(m.transform==Transform::none){tmp[base+i]=raw[base+i];return;}
    unsigned r=i/outputs,c=i%outputs;float sum=0;
    for(unsigned j=0;j<128;++j)sum=fmaf(hsign(r%128,j)*0.08838834764831845f,raw[base+size_t(r/128*128+j)*outputs+c],sum);
    tmp[base+i]=half_round(half_round(sum)*m.suh[r]);
}
__global__ void materialize_right(const Matrix* matrices,const float* tmp,float* out,unsigned inputs,unsigned outputs) {
    unsigned e=blockIdx.y;size_t i=size_t(blockIdx.x)*64+threadIdx.x;
    if(i>=size_t(inputs)*outputs)return;auto& m=matrices[e];size_t base=size_t(e)*inputs*outputs;
    if(m.transform==Transform::none){out[base+i]=tmp[base+i];return;}
    unsigned r=i/outputs,c=i%outputs;float sum=0;
    for(unsigned j=0;j<128;++j)sum=fmaf(tmp[base+size_t(r)*outputs+c/128*128+j],hsign(j,c%128)*0.08838834764831845f,sum);
    out[base+i]=half_round(half_round(sum)*m.svh[c]);
}
__global__ void prepare_activations(const Matrix* matrices,const DeviceRoute* routes,const float* x,float* a,
                                    unsigned inputs,unsigned padded_inputs,unsigned route_count,OperatorMode mode) {
    unsigned route=blockIdx.y,i=blockIdx.x*64+threadIdx.x;if(route>=route_count||i>=padded_inputs)return;
    auto r=routes[route];float sum=0;
    if(r.local_expert>=0){const auto& m=matrices[r.local_expert];
        if(mode==OperatorMode::fused_activation_transform&&m.transform!=Transform::none){
            for(unsigned j=0;j<128;++j){unsigned pos=i/128*128+j;
                // Do not read poisoned activation/scale tails for logical padding.
                float v=pos<inputs?x[size_t(r.token)*inputs+pos]*m.suh[pos]:0.f;
                sum=fmaf(hsign(i%128,j)*0.08838834764831845f,v,sum);}
            sum=half_round(sum);
        }else if(i<inputs)sum=x[size_t(r.token)*inputs+i];
    } a[size_t(route)*padded_inputs+i]=sum;
}
// Native packed wave64: lanes own disjoint output columns, keep ascending input
// FP32 FMA order, and therefore require no nondeterministic cross-lane reduction.
// NHW=0 is runtime n_halfwords; compile-time NHW specializes grouped buckets.
template<unsigned NHW>
__global__ void gemv(const Matrix* matrices,const DeviceRoute* routes,const uint32_t* order,
                      unsigned first,unsigned count,int expert,const float* a,const float* weights,
                      float* out,unsigned inputs,unsigned outputs,OperatorMode mode) {
    unsigned q=blockIdx.y;if(q>=count)return;unsigned route=order?order[first+q]:first+q;
    const auto rr=routes[route];unsigned c=blockIdx.x*64+threadIdx.x;if(c>=outputs)return;
    float sum=0.f;
    if(rr.local_expert>=0&&(expert<0||rr.local_expert==expert)){
        const auto& m=matrices[rr.local_expert];const float* act=a+size_t(route)*inputs;
        for(unsigned i=0;i<inputs;++i){float w=mode==OperatorMode::fused_activation_transform?
            packed_value(m,i,c,NHW):weights[(size_t(rr.local_expert)*inputs+i)*outputs+c];
            sum=fmaf(w,act[i],sum);}
    }out[size_t(route)*outputs+c]=sum;
}
// CDNA2 16x16x16 tiled MFMA: lane l supplies row/column l%16 and reduction
// elements 4*(l/16)+j. Accumulator j maps to row 4*(l/16)+j, column l%16.
// Compile-time row window WIN (M_TILES = (WIN + 15) / 16 with #pragma unroll)
// reuses decoded packed B fragments across M_TILES row tiles and keeps all
// accumulators strictly in registers (private_segment_fixed_size == 0).
template<unsigned WIN>
__global__ void mfma_tiled(const Matrix* matrices,const DeviceRoute* routes,const uint32_t* order,
                           unsigned first,unsigned count,unsigned expert,const float* a,const float* weights,
                           float* out,unsigned inputs,unsigned outputs,OperatorMode mode) {
    static_assert(WIN >= 16u && (WIN % 16u) == 0u, "WIN must be a positive multiple of 16");
    constexpr unsigned M_TILES = (WIN + 15u) / 16u;
    unsigned lane=threadIdx.x,lane_mod=lane&15u,group=lane>>4;
    unsigned ncol=blockIdx.x*16u+lane_mod,row_base=blockIdx.y*WIN;
    Float4 acc[M_TILES];
    unsigned route_m[M_TILES];
    float scale_a[M_TILES];
    float inv_scale_a[M_TILES];
#pragma unroll
    for(unsigned mt=0;mt<M_TILES;++mt){
        acc[mt]={0.f,0.f,0.f,0.f};
        unsigned mrow=row_base+mt*16u+lane_mod;
        route_m[mt]=mrow<count?(order?order[first+mrow]:first+mrow):0u;
        // Exact power-of-2 per-row activation scaling prevents gfx90a v_mfma_f32_16x16x16f16
        // FP16 subnormal FTZ (|a| < 2^-14 on small-suh real EXL3 layers) and FP16 overflow
        // (>65504 on outlier activations) with zero mantissa rounding loss.
        float rmax=0.f;
        if(mrow<count){
            const float* arow=a+size_t(route_m[mt])*inputs;
            for(unsigned k0=0;k0<inputs;k0+=16u){
#pragma unroll
                for(unsigned j=0;j<4u;++j){
                    rmax=fmaxf(rmax,fabsf(arow[k0+group*4u+j]));
                }
            }
        }
        rmax=fmaxf(rmax,__shfl_xor(rmax,16));
        rmax=fmaxf(rmax,__shfl_xor(rmax,32));
        int shift=0;
        if(rmax>0.f){
            int e=0;
            frexpf(rmax,&e);
            if(e<0)shift=(-e<14)?-e:14;
            else if(e>8)shift=(8-e>-14)?(8-e):-14;
        }
        scale_a[mt]=ldexpf(1.f,shift);
        inv_scale_a[mt]=ldexpf(1.f,-shift);
    }
    const auto& mat=matrices[expert];
    for(unsigned k0=0;k0<inputs;k0+=16u){
        // B (weights) FP16 subnormals are flushed by v_mfma_f32_16x16x16f16 exactly like A.
        // Per-(16-K chunk, column) exact power-of-2 scaling lifts the chunk max into
        // [2^14,2^15) so every binary16-representable weight is a normal FP16 operand.
        // D column == B column == lane%16, so the inverse scale is lane-local.
        float bw[4];
        float bmax=0.f;
#pragma unroll
        for(unsigned j=0;j<4u;++j){
            unsigned ki=k0+group*4u+j;
            bw[j]=ncol<outputs?(mode==OperatorMode::fused_activation_transform?
                packed_value(mat,ki,ncol):weights[(size_t(expert)*inputs+ki)*outputs+ncol]):0.f;
            bmax=fmaxf(bmax,fabsf(bw[j]));
        }
        bmax=fmaxf(bmax,__shfl_xor(bmax,16));
        bmax=fmaxf(bmax,__shfl_xor(bmax,32));
        int bshift=0;
        if(bmax>0.f){int e=0;frexpf(bmax,&e);bshift=15-e;bshift=bshift<-14?-14:(bshift>40?40:bshift);}
        float scale_b=ldexpf(1.f,bshift),inv_scale_b=ldexpf(1.f,-bshift);
        Half4 bv;
#pragma unroll
        for(unsigned j=0;j<4u;++j)bv[j]=_Float16(bw[j]*scale_b);
#pragma unroll
        for(unsigned mt=0;mt<M_TILES;++mt){
            unsigned mrow=row_base+mt*16u+lane_mod;
            Half4 av;
#pragma unroll
            for(unsigned j=0;j<4u;++j){
                unsigned ki=k0+group*4u+j;
                av[j]=mrow<count?_Float16(a[size_t(route_m[mt])*inputs+ki]*scale_a[mt]):_Float16(0);
            }
            Float4 part=__builtin_amdgcn_mfma_f32_16x16x16f16(av,bv,Float4{0.f,0.f,0.f,0.f},0,0,0);
#pragma unroll
            for(unsigned j=0;j<4u;++j)acc[mt][j]=fmaf(part[j],inv_scale_b,acc[mt][j]);
        }
    }
#pragma unroll
    for(unsigned mt=0;mt<M_TILES;++mt){
#pragma unroll
        for(unsigned j=0;j<4u;++j){
            unsigned row=row_base+mt*16u+group*4u+j;
            float inv_s=__shfl(inv_scale_a[mt],int(group*4u+j));
            if(row<count && ncol<outputs){
                unsigned route=order?order[first+row]:first+row;
                out[size_t(route)*outputs+ncol]=acc[mt][j]*inv_s;
            }
        }
    }
}
__global__ void finish_routes(const Matrix* matrices,const DeviceRoute* routes,const float* raw,float* partial,
                               unsigned logical_outputs,unsigned padded_outputs,unsigned count,OperatorMode mode) {
    unsigned route=blockIdx.y,c=blockIdx.x*64+threadIdx.x;if(route>=count||c>=logical_outputs)return;
    auto rr=routes[route];float value=0;
    if(rr.local_expert>=0){const auto& m=matrices[rr.local_expert];
        if(mode==OperatorMode::fused_activation_transform&&m.transform!=Transform::none){
            for(unsigned j=0;j<128;++j)value=fmaf(raw[size_t(route)*padded_outputs+c/128*128+j],
                hsign(j,c%128)*0.08838834764831845f,value);
            value*=m.svh[c];
        }else{
            value=raw[size_t(route)*padded_outputs+c];
            if(mode==OperatorMode::fused_activation_transform&&m.out_scales==out_scales_svh&&m.svh)
                value*=m.svh[c];
        }
        if(m.bias)value+=m.bias[c];value*=rr.weight;
    }partial[size_t(route)*logical_outputs+c]=value;
}
// FP32 SwiGLU + down.suh fused epilogue: keeps gate, up, sigmoidf(gate),
// silu*up product, and *down_suh strictly in FP32 before any FP16 cast
// (prevents FP16 >65504 saturation when outlier gate/up channels exceed ~256).
__device__ inline float sigmoidf_f32(float g) {
    float e=expf(-fabsf(g));
    return g>=0.f?(1.f/(1.f+e)):(e/(1.f+e));
}
__global__ void finish_swiglu_down_suh(const float* gate,const float* up,const float* down_suh,
                                       float* out,unsigned rows,unsigned cols,bool cast_f16) {
    unsigned r=blockIdx.y,c=blockIdx.x*64u+threadIdx.x;
    if(r>=rows||c>=cols)return;
    size_t idx=size_t(r)*cols+c;
    float g=gate[idx];
    float u=up[idx];
    float sig=sigmoidf_f32(g);
    float silu=g*sig;
    float prod=silu*u;
    float scaled=down_suh?(prod*down_suh[c]):prod;
    out[idx]=cast_f16?half_round(scaled):scaled;
}
__global__ void gather_fixed(const float* partial,float* output,unsigned topk,unsigned outputs,unsigned tokens) {
    unsigned c=blockIdx.x*64+threadIdx.x,t=blockIdx.y;if(c>=outputs||t>=tokens)return;
    float sum=0;for(unsigned k=0;k<topk;++k)sum+=partial[(size_t(t)*topk+k)*outputs+c];
    output[size_t(t)*outputs+c]=sum;
}
__global__ void gather_atomic(const float* partial,const DeviceRoute* routes,float* output,unsigned outputs,unsigned count) {
    unsigned c=blockIdx.x*64+threadIdx.x,r=blockIdx.y;if(c<outputs&&r<count&&routes[r].local_expert>=0)
        atomicAdd(output+size_t(routes[r].token)*outputs+c,partial[size_t(r)*outputs+c]);
}
__global__ void mfma_probe(const float* a,const float* b,float* c) {
    unsigned lane=threadIdx.x;Half4 av,bv;Float4 cv={0,0,0,0};
    for(unsigned j=0;j<4;++j){av[j]=_Float16(a[(lane%16)*16+(lane/16)*4+j]);bv[j]=_Float16(b[((lane/16)*4+j)*16+lane%16]);}
    cv=__builtin_amdgcn_mfma_f32_16x16x16f16(av,bv,cv,0,0,0);
    for(unsigned j=0;j<4;++j)c[((lane/16)*4+j)*16+lane%16]=cv[j];
}
hipError_t device_contract(int device) {
    hipDeviceProp_t p{};auto err=hipGetDeviceProperties(&p,device);if(err!=hipSuccess)return err;
    // A feature suffix is legal but the architecture identity must be exact.
    if(std::strncmp(p.gcnArchName,"gfx90a",6)|| (p.gcnArchName[6]&&p.gcnArchName[6]!=':')||p.warpSize!=64||
       !std::strstr(p.gcnArchName,":sramecc+")||!std::strstr(p.gcnArchName,":xnack-"))
        return hipErrorNoBinaryForGpu;
    int runtime=0;err=hipRuntimeGetVersion(&runtime);if(err!=hipSuccess)return err;
    if(runtime/10000000!=6 || (runtime/100000)%100!=2)return hipErrorNotSupported;
    return hipSuccess;
}
static uint64_t bound_identity(const Bound& b) {
    uint64_t h=identity_hash(b.plan);auto feed=[&](uint64_t v){h^=v;h*=1099511628211ULL;};
    feed(uintptr_t(b.arena));feed(uintptr_t(b.matrices));feed(uintptr_t(b.routes));feed(uintptr_t(b.counts));feed(uintptr_t(b.order));
    feed(uintptr_t(b.raw));feed(uintptr_t(b.weights));feed(uintptr_t(b.partial));feed(uintptr_t(b.activations));feed(uintptr_t(b.output_transform));
    feed(uintptr_t(b.stream));feed(b.device);return h;
}
static hipError_t pointer_extent(const void* ptr,size_t bytes,int device) {
    if(!ptr)return hipErrorInvalidDevicePointer;
    hipPointerAttribute_t attr{};auto err=hipPointerGetAttributes(&attr,ptr);if(err!=hipSuccess)return err;
    if(attr.device!=device||attr.type!=hipMemoryTypeDevice)return hipErrorInvalidDevicePointer;
    void* base=nullptr;size_t available=0;err=hipMemGetAddressRange(&base,&available,const_cast<void*>(ptr));
    if(err!=hipSuccess)return err;
    size_t offset=uintptr_t(ptr)-uintptr_t(base);
    return offset<=available && bytes<=available-offset?hipSuccess:hipErrorInvalidDevicePointer;
}
hipError_t reconstruct(Bound& b) {
    if(!b.plan.config.materialized_reference||b.identity!=bound_identity(b))return hipErrorInvalidValue;
    hipError_t err=hipSuccess;int device=-1;
    if((err=hipGetDevice(&device))!=hipSuccess)return err;
    if(device!=b.device)return hipErrorInvalidDevice;
    if((err=pointer_extent(b.arena,b.plan.arena_bytes,device))!=hipSuccess)return err;
    const auto& c=b.plan.config;dim3 grid((size_t(c.padded_inputs)*c.padded_outputs+63)/64,c.experts);
    hipLaunchKernelGGL(decode_weights,grid,dim3(64),0,b.stream,b.matrices,b.raw,c.padded_inputs,c.padded_outputs);
    if((err=hipGetLastError())!=hipSuccess)return err;
    hipLaunchKernelGGL(materialize_left,grid,dim3(64),0,b.stream,b.matrices,b.raw,b.weights,c.padded_inputs,c.padded_outputs);
    if((err=hipGetLastError())!=hipSuccess)return err;
    hipLaunchKernelGGL(materialize_right,grid,dim3(64),0,b.stream,b.matrices,b.weights,b.raw,c.padded_inputs,c.padded_outputs);
    if((err=hipGetLastError())!=hipSuccess)return err;
    // raw now carries fully reconstructed weights; scratch names retain fixed addresses.
    return hipGetLastError();
}
hipError_t bind(const Plan& p,void* arena,size_t bytes,hipStream_t stream,Bound& out) {
    if(!arena || uintptr_t(arena)%256 || bytes<p.arena_bytes || p.identity!=identity_hash(p))return hipErrorInvalidValue;
    int device=-1;auto err=hipGetDevice(&device);if(err!=hipSuccess)return err;
    err=device_contract(device);if(err!=hipSuccess)return err;
    if((err=pointer_extent(arena,bytes,device))!=hipSuccess)return err;
    for(unsigned i=0;i<p.config.experts;++i){const auto& m=p.matrices[i];
        if((err=pointer_extent(m.packed,m.packed_bytes,device))!=hipSuccess)return err;
        if(m.suh&&(err=pointer_extent(m.suh,m.padded_inputs*sizeof(float),device))!=hipSuccess)return err;
        if(m.svh&&(err=pointer_extent(m.svh,m.padded_outputs*sizeof(float),device))!=hipSuccess)return err;
        if(m.bias&&(err=pointer_extent(m.bias,m.outputs*sizeof(float),device))!=hipSuccess)return err;
    }
    Bound b{};b.plan=p;b.arena=arena;b.stream=stream;b.device=device;
    auto* base=static_cast<uint8_t*>(arena);
    b.matrices=reinterpret_cast<Matrix*>(base+p.matrices_offset);b.routes=reinterpret_cast<DeviceRoute*>(base+p.routes_offset);
    b.counts=reinterpret_cast<uint32_t*>(base+p.counts_offset);b.order=reinterpret_cast<uint32_t*>(base+p.order_offset);
    b.raw=reinterpret_cast<float*>(base+p.raw_offset);b.weights=reinterpret_cast<float*>(base+p.transformed_offset);
    b.partial=reinterpret_cast<float*>(base+p.partial_offset);b.activations=reinterpret_cast<float*>(base+p.activations_offset);
    b.output_transform=reinterpret_cast<float*>(base+p.output_transform_offset);
    err=hipMemcpyAsync(b.matrices,p.matrices.data(),p.config.experts*sizeof(Matrix),hipMemcpyHostToDevice,stream);
    if(err!=hipSuccess)return err;
    b.identity=bound_identity(b);
    if(p.config.materialized_reference){err=reconstruct(b);if(err!=hipSuccess)return err;}
    out=b;return hipSuccess;
}
hipError_t run(Bound& b,const Schedule& s,const float* input,float* output,OperatorMode mode,Compute compute) {
    const auto& c=b.plan.config;
    int device=-1;auto err=hipGetDevice(&device);if(err!=hipSuccess)return err;
    if(device!=b.device || b.identity!=bound_identity(b) || c.topk>max_topk || s.tokens>c.tokens || s.size!=s.tokens*c.topk ||
       s.size>c.routes || !input || !output || (mode!=OperatorMode::fused_activation_transform&&mode!=OperatorMode::materialized_weight_fp32_fma_v1)||
       (compute!=Compute::wave64_gemv&&compute!=Compute::mfma_prefill)|| (compute==Compute::mfma_prefill&&s.tokens>c.prefill_rows))return hipErrorInvalidValue;
    if(mode==OperatorMode::materialized_weight_fp32_fma_v1&&!c.materialized_reference)return hipErrorInvalidValue;
    if(!s.size)return hipSuccess;
    hipStreamCaptureStatus capture{};err=hipStreamIsCapturing(b.stream,&capture);if(err!=hipSuccess)return err;
    // Pageable route uploads and host-dependent routing are not graph safe. Fail closed.
    if(capture!=hipStreamCaptureStatusNone)return hipErrorStreamCaptureUnsupported;

    size_t input_bytes=size_t(s.tokens)*c.inputs*sizeof(float),output_bytes=size_t(s.tokens)*c.outputs*sizeof(float);
    if((err=pointer_extent(input,input_bytes,device))!=hipSuccess)return err;
    if((err=pointer_extent(output,output_bytes,device))!=hipSuccess)return err;
    auto overlaps=[](const void* a,size_t an,const void* d,size_t dn){return uintptr_t(a)<uintptr_t(d)+dn&&uintptr_t(d)<uintptr_t(a)+an;};
    if(overlaps(input,input_bytes,output,output_bytes)||overlaps(input,input_bytes,b.arena,b.plan.arena_bytes)||
       overlaps(output,output_bytes,b.arena,b.plan.arena_bytes))return hipErrorInvalidValue;
    // Validate a caller-provided Schedule too: never trust a forged/stale host record.
    for(unsigned i=0;i<s.size;++i){auto r=s.routes[i];
        if(r.local_expert < -1 || r.local_expert>=int(c.experts))return hipErrorInvalidValue;
        // Nonlocal identity is intentionally absent in DeviceRoute; counts/order still checked below.
        if(r.token!=i/c.topk||r.routing_k!=i%c.topk||!std::isfinite(r.weight))return hipErrorInvalidValue;
    }
    for(unsigned e=0;e<c.experts;++e){const auto& m=b.plan.matrices[e];
        if(overlaps(output,output_bytes,m.packed,m.packed_bytes)||
           (m.suh&&overlaps(output,output_bytes,m.suh,m.padded_inputs*sizeof(float)))||
           (m.svh&&overlaps(output,output_bytes,m.svh,m.padded_outputs*sizeof(float)))||
           (m.bias&&overlaps(output,output_bytes,m.bias,m.outputs*sizeof(float))))return hipErrorInvalidValue;
    }
    unsigned total=0;std::array<bool,max_routes> seen{};
    for(unsigned e=0;e<=c.experts;++e){if(s.counts[e]>s.size-total)return hipErrorInvalidValue;
        for(unsigned j=0;j<s.counts[e];++j){unsigned ri=s.order[total+j];if(ri>=s.size||seen[ri])return hipErrorInvalidValue;
            seen[ri]=true;auto le=s.routes[ri].local_expert;
            if((le<0?c.experts:unsigned(le))!=e)return hipErrorInvalidValue;}
        total+=s.counts[e];}
    if(total!=s.size)return hipErrorInvalidValue;
    unsigned active=0;
    for(unsigned e=0;e<c.experts;++e){unsigned bucket=0;
        uint16_t e_nhw=effective_n_halfwords(b.plan.matrices[e]);
        for(unsigned j=0;j<c.experts;++j)if(s.counts[j]&&effective_n_halfwords(b.plan.matrices[j])==e_nhw&&b.plan.matrices[j].codebook==b.plan.matrices[e].codebook&&b.plan.matrices[j].window==b.plan.matrices[e].window)++bucket;
        const auto& m=b.plan.matrices[e];auto path=capability(m.rate_x2,m.codebook,m.layout,c.policy,c.features,s.tokens,s.counts[e],bucket,m.n_halfwords,m.window);
        if(path!=s.paths[e]||!executable(path))return hipErrorInvalidValue;if(s.counts[e])++active;}
    if((c.policy==Policy::grouped?active:1)>c.scheduler_slices)return hipErrorInvalidValue;
    if((err=hipMemcpyAsync(b.routes,s.routes.data(),s.size*sizeof(DeviceRoute),hipMemcpyHostToDevice,b.stream))!=hipSuccess)return err;
    if((err=hipMemcpyAsync(b.order,s.order.data(),s.size*sizeof(uint32_t),hipMemcpyHostToDevice,b.stream))!=hipSuccess)return err;
    if((err=hipMemcpyAsync(b.counts,s.counts.data(),(c.experts+1)*sizeof(uint32_t),hipMemcpyHostToDevice,b.stream))!=hipSuccess)return err;
    hipLaunchKernelGGL(prepare_activations,dim3((c.padded_inputs+63)/64,s.size),dim3(64),0,b.stream,b.matrices,b.routes,input,b.activations,c.inputs,c.padded_inputs,s.size,mode);
    if((err=hipGetLastError())!=hipSuccess)return err;
    auto launch=[&](unsigned n_hw,unsigned first,unsigned count,int expert,const uint32_t* order)->hipError_t{
        dim3 grid((c.padded_outputs+63)/64,count);
#define LAUNCH(N) hipLaunchKernelGGL(gemv<N>,grid,dim3(64),0,b.stream,b.matrices,b.routes,order,first,count,expert,b.activations,b.raw,b.output_transform,c.padded_inputs,c.padded_outputs,mode)
        switch(n_hw){
            case 16:LAUNCH(16);break; case 32:LAUNCH(32);break; case 36:LAUNCH(36);break;
            case 40:LAUNCH(40);break; case 42:LAUNCH(42);break; case 44:LAUNCH(44);break;
            case 48:LAUNCH(48);break; case 64:LAUNCH(64);break; case 80:LAUNCH(80);break;
            case 96:LAUNCH(96);break; case 112:LAUNCH(112);break; case 128:LAUNCH(128);break;
            default:LAUNCH(0);
        }
#undef LAUNCH
        return hipGetLastError();
    };
    auto launch_mfma=[&](unsigned first,unsigned count,unsigned expert)->hipError_t{
        if(count<=16u){
            hipLaunchKernelGGL(mfma_tiled<16>,dim3((c.padded_outputs+15)/16,(count+15)/16),dim3(64),0,b.stream,b.matrices,b.routes,b.order,first,count,expert,b.activations,b.raw,b.output_transform,c.padded_inputs,c.padded_outputs,mode);
        }else if(count<=32u){
            hipLaunchKernelGGL(mfma_tiled<32>,dim3((c.padded_outputs+15)/16,(count+31)/32),dim3(64),0,b.stream,b.matrices,b.routes,b.order,first,count,expert,b.activations,b.raw,b.output_transform,c.padded_inputs,c.padded_outputs,mode);
        }else{
            hipLaunchKernelGGL(mfma_tiled<64>,dim3((c.padded_outputs+15)/16,(count+63)/64),dim3(64),0,b.stream,b.matrices,b.routes,b.order,first,count,expert,b.activations,b.raw,b.output_transform,c.padded_inputs,c.padded_outputs,mode);
        }
        return hipGetLastError();
    };
    bool batch_fallback=c.policy==Policy::grouped&&(!c.features.bc||!c.features.extension);
    if(compute==Compute::wave64_gemv&&(c.policy==Policy::unified||batch_fallback)){
        if((err=launch(0,0,s.size,-1,nullptr))!=hipSuccess)return err;
        ++b.path_launches[unsigned(batch_fallback?Path::batched_fallback:Path::unified)];}
    else {unsigned first=0;
        for(unsigned e=0;e<c.experts;++e){unsigned count=s.counts[e];
            if(count){if(compute==Compute::mfma_prefill){
                if((err=launch_mfma(first,count,e))!=hipSuccess)return err;}
                else if((err=launch(s.paths[e]==Path::grouped?effective_n_halfwords(b.plan.matrices[e]):0u,first,count,e,b.order))!=hipSuccess)return err;
                ++b.path_launches[unsigned(s.paths[e])];}
            first+=count;}
        // Explicit nonlocal rows are zeroed without dereferencing matrices[E].
        if(s.counts[c.experts]&&(err=launch(0,first,s.counts[c.experts],-1,b.order))!=hipSuccess)return err;
    }
    hipLaunchKernelGGL(finish_routes,dim3((c.outputs+63)/64,s.size),dim3(64),0,b.stream,b.matrices,b.routes,b.output_transform,b.partial,c.outputs,c.padded_outputs,s.size,mode);
    if((err=hipGetLastError())!=hipSuccess)return err;
    if(c.reduction==Reduction::deterministic){
        hipLaunchKernelGGL(gather_fixed,dim3((c.outputs+63)/64,s.tokens),dim3(64),0,b.stream,b.partial,output,c.topk,c.outputs,s.tokens);
        if((err=hipGetLastError())!=hipSuccess)return err;}
    else {
        if((err=hipMemsetAsync(output,0,size_t(s.tokens)*c.outputs*sizeof(float),b.stream))!=hipSuccess)return err;
        hipLaunchKernelGGL(gather_atomic,dim3((c.outputs+63)/64,s.size),dim3(64),0,b.stream,b.partial,b.routes,output,c.outputs,s.size);
    if((err=hipGetLastError())!=hipSuccess)return err;
    }return hipGetLastError();
}
hipError_t probe_states_n(const uint32_t* t,unsigned n_hw,Codebook cb,unsigned window,unsigned n,uint16_t* s,float* v,hipStream_t stream){
    if(!valid_n_halfwords(uint16_t(n_hw))||!valid_window(uint8_t(window))||!t||!s||!v||(cb!=Codebook::mcg&&cb!=Codebook::mul1))return hipErrorInvalidValue;
    if(!n)return hipSuccess;
    hipLaunchKernelGGL(state_probe,dim3((n+63)/64),dim3(64),0,stream,t,n_hw,cb,window,n,s,v);return hipGetLastError();
}
hipError_t probe_states(const uint32_t* t,unsigned k,Codebook cb,unsigned n,uint16_t* s,float* v,hipStream_t stream){
    if(!k||k>8)return hipErrorInvalidValue;
    return probe_states_n(t,16u*k,cb,16u,n,s,v,stream);
}
hipError_t probe_codebook(const uint16_t* states,Codebook cb,unsigned count,float* values,hipStream_t stream) {
    if(!states||!values||(cb!=Codebook::mcg&&cb!=Codebook::mul1))return hipErrorInvalidValue;
    if(!count)return hipSuccess;
    hipLaunchKernelGGL(codebook_probe,dim3((count+63)/64),dim3(64),0,stream,states,cb,count,values);return hipGetLastError();
}
hipError_t probe_mfma(const float* a,const float* b,float* c,hipStream_t stream){
    if(!a||!b||!c)return hipErrorInvalidValue;
    hipLaunchKernelGGL(mfma_probe,dim3(1),dim3(64),0,stream,a,b,c);return hipGetLastError();
}
hipError_t swiglu_down_suh(const float* gate,const float* up,const float* down_suh,
                           float* out,unsigned rows,unsigned cols,bool cast_f16,hipStream_t stream){
    if(!gate||!up||!out)return hipErrorInvalidValue;
    if(!rows||!cols)return hipSuccess;
    hipLaunchKernelGGL(finish_swiglu_down_suh,dim3((cols+63u)/64u,rows),dim3(64),0,stream,gate,up,down_suh,out,rows,cols,cast_f16);
    return hipGetLastError();
}
} // namespace exl3
