// Standalone level-one prefill screen. Row-major M,N,K. No production dispatch.
#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#define CHECK(call) do { int rc = (call); if (rc) { \
    fprintf(stderr, "%s failed (%d)\n", #call, rc); exit(2); } } while (0)
using H = _Float16;
template<int W> using HalfPack = H __attribute__((ext_vector_type(W)));
template<int W> using Pack = float __attribute__((ext_vector_type(W)));

// W=1 handles even shapes whose quadrant rows aren't pair-aligned.
template<int W, bool Right>
__global__ void presums(const HalfPack<W>* x, HalfPack<W>* y, int width, int q) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= q) return;
    int j = i + (i / width) * width;
    auto l0=x[j], l1=x[j+width], l2=x[j+2*q], l3=x[j+2*q+width];
    // Require a full VMEM drain before reusing load destinations.
    if constexpr (W==2) asm volatile("s_waitcnt vmcnt(0)" : "+v"(l0), "+v"(l1), "+v"(l2), "+v"(l3));
    else asm volatile("s_waitcnt vmcnt(0)" : "+v"(l0[0]), "+v"(l1[0]), "+v"(l2[0]), "+v"(l3[0]));
    auto a = __builtin_convertvector(l0, Pack<W>);
    auto b = __builtin_convertvector(l1, Pack<W>);
    auto c = __builtin_convertvector(l2, Pack<W>);
    auto d = __builtin_convertvector(l3, Pack<W>);
    // Keep even the single-use difference in FP32 through optimization.
    if constexpr (W==2) asm volatile("" : "+v"(a), "+v"(b), "+v"(c), "+v"(d));
    else asm volatile("" : "+v"(a[0]), "+v"(b[0]), "+v"(c[0]), "+v"(d[0]));
    auto s1 = Right ? b-a : c+d;
    auto s2 = Right ? d-s1 : s1-a;
    auto s3 = Right ? d-b : a-c;
    auto s4 = Right ? s2-c : b-s2;
    y[i] = __builtin_convertvector(s1, HalfPack<W>);
    y[i+q] = __builtin_convertvector(s2, HalfPack<W>);
    y[i+2*q] = __builtin_convertvector(s3, HalfPack<W>);
    y[i+3*q] = __builtin_convertvector(s4, HalfPack<W>);
}

template<int W>
__global__ void assemble(const Pack<W>* p, Pack<W>* out, int width, int q) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= q) return;
    int j = i + (i / width) * width;
    auto u1 = p[i] + p[i+q];
    auto u2 = p[i] + p[i+5*q];
    auto u3 = u2 + p[i+6*q];
    auto u4 = u2 + p[i+4*q];
    auto u5 = u4 + p[i+2*q];
    auto u6 = u3 - p[i+3*q];
    auto u7 = u3 + p[i+4*q];
    out[j] = u1;
    out[j+width] = u5;
    out[j+2*q] = u6;
    out[j+2*q+width] = u7;
}

template<bool Right>
void sums(H* x, H* y, int w, int q) {
    if (w%2) {
        presums<1,Right><<<(q+255)/256,256>>>((HalfPack<1>*)x,(HalfPack<1>*)y,w,q);
    } else {
        presums<2,Right><<<(q+511)/512,256>>>((HalfPack<2>*)x,(HalfPack<2>*)y,w/2,q/2);
    }
    CHECK(hipGetLastError());
}

template<class T> T* alloc(size_t count) {
    T* ptr;
    CHECK(hipMalloc((void**)&ptr, count*sizeof(T)));
    return ptr;
}

int main(int argc, char** argv) {
    if (argc != 4) return 2;
    int M = atoi(argv[1]), N = atoi(argv[2]), K = atoi(argv[3]);
    if (std::min({M,N,K}) < 1 || std::max({M,N,K}) > 32768) return 2;
    bool use = M >= 128 && !((M|N|K)&1);
    int m=M/2, n=N/2, k=K/2, r=m*k, s=k*n, q=m*n;
    rocblas_handle handle;
    CHECK(rocblas_create_handle(&handle));
    std::mt19937 rng(141);
    std::uniform_real_distribution<float> dist(-0.125f,0.125f);
    auto input = [&](int count) {
        std::vector<H> host(count);
        for (auto& x : host) x = dist(rng);
        H* gpu = alloc<H>(count);
        CHECK(hipMemcpy(gpu,host.data(),count*sizeof(H),hipMemcpyHostToDevice));
        return gpu;
    };
    H *A=input(M*K), *B=input(K*N);
    float *ref=alloc<float>(M*N), *out=alloc<float>(M*N);
    H *S=use?alloc<H>(4*r):nullptr, *T=use?alloc<H>(4*s):nullptr;
    float *P=use?alloc<float>(7*q):nullptr;
    // rocBLAS sees C^T = B^T A^T. Original quadrants retain full strides.
    auto gemm = [&](H* a,int lda,H* b,int ldb,float* c,int rows,int cols,int depth) {
        float one=1, zero=0;
        CHECK(rocblas_gemm_ex(handle,rocblas_operation_none,rocblas_operation_none,
            cols,rows,depth,&one,b,rocblas_datatype_f16_r,ldb,a,rocblas_datatype_f16_r,lda,
            &zero,c,rocblas_datatype_f32_r,cols,c,rocblas_datatype_f32_r,cols,
            rocblas_datatype_f32_r,rocblas_gemm_algo_standard,0,0));
    };
    auto run = [&](bool candidate) {
        if (!candidate || !use) {
            gemm(A,K,B,N,candidate?out:ref,M,N,K);
            return;
        }
        sums<false>(A,S,k,r);
        sums<true>(B,T,n,s);
        gemm(A,K,B,N,P,m,n,k);
        gemm(A+k,K,B+2*s,N,P+q,m,n,k);
        gemm(S+3*r,k,B+2*s+n,N,P+2*q,m,n,k);
        gemm(A+2*r+k,K,T+3*s,n,P+3*q,m,n,k);
        for (int i=0;i<3;i++) gemm(S+i*r,k,T+i*s,n,P+(4+i)*q,m,n,k);
        if (n%2) {
            assemble<1><<<(q+255)/256,256>>>((Pack<1>*)P,(Pack<1>*)out,n,q);
        } else {
            assemble<2><<<(q+511)/512,256>>>((Pack<2>*)P,(Pack<2>*)out,n/2,q/2);
        }
        CHECK(hipGetLastError());
    };
    hipEvent_t start,stop;
    CHECK(hipEventCreate(&start));
    CHECK(hipEventCreate(&stop));
    run(false);
    run(true);
    double total[2]={};
    constexpr int rounds=10;
    for (int i=0;i<rounds;i++) {
        for (bool candidate : {false,true,true,false}) {
            CHECK(hipEventRecord(start));
            run(candidate);
            CHECK(hipEventRecord(stop));
            CHECK(hipEventSynchronize(stop));
            float ms;
            CHECK(hipEventElapsedTime(&ms,start,stop));
            total[candidate]+=ms;
        }
    }
    std::vector<float> a(M*N), b(M*N);
    CHECK(hipMemcpy(a.data(),ref,M*N*sizeof(float),hipMemcpyDeviceToHost));
    CHECK(hipMemcpy(b.data(),out,M*N*sizeof(float),hipMemcpyDeviceToHost));
    double err=0;
    for (int i=0;i<M*N;i++) {
        double delta=std::abs(double(a[i])-b[i]);
        if (!std::isfinite(delta)) return 3;
        err=std::max(err,delta);
    }
    printf("{\"M\":%d,\"N\":%d,\"K\":%d,\"fallback\":%s,\"abba_rounds\":%d,"
           "\"rocblas_ms\":%.12g,\"subcuber_low_fusion_ms\":%.12g,\"max_abs_err\":%.17g}\n",
           M,N,K,use?"false":"true",rounds,total[0]/(2*rounds),total[1]/(2*rounds),err);
    CHECK(hipEventDestroy(start));
    CHECK(hipEventDestroy(stop));
    CHECK(rocblas_destroy_handle(handle));
    for (H* ptr : {A,B,S,T}) if (ptr) CHECK(hipFree(ptr));
    for (float* ptr : {ref,out,P}) if (ptr) CHECK(hipFree(ptr));
    return err<=0.01 ? 0 : 1;
}
