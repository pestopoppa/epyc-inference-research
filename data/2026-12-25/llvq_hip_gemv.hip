#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <utility>
#include <cstdint>

using U64 = unsigned long long;
constexpr int G=17, D=24, W=64;
constexpr double tol=1e-5;
#define CHECK(call) do { hipError_t e=(call); if(e!=hipSuccess) throw std::runtime_error(std::string(#call)+" "+hipGetErrorString(e)); } while(0)

// One lane builds each of the 64 possible six-bit polynomial products.
__device__ __forceinline__ unsigned product(unsigned a){
    unsigned v=0;
    #pragma unroll
    for(int i=0;i<6;i++) if(a>>i&1) v ^= 0xc75u<<i;
    return v;
}

// Extract the 48-bit window from aligned words. The allocation has a guard word.
__device__ __forceinline__ U64 index48(const U64* p, unsigned block){
    unsigned off=block*6, shift=(off&7)*8;
    U64 lo=p[off/8], hi=p[off/8+1];
    return (lo>>shift) | ((hi<<16)<<(48-shift));
}

__device__ __forceinline__ void reduceWave(double a,float* y){
    #pragma unroll
    for(int i=32;i;i/=2) a+=__shfl_down(a,i,64);
    if(!threadIdx.x) y[blockIdx.x]=float(a);
}

template<bool dump>
__global__ void llvq(const U64* __restrict__ p,const __half* __restrict__ scales,
                     const float* __restrict__ x,float* out,int groups){
    __shared__ unsigned lut[64];
    unsigned lane=threadIdx.x, row=blockIdx.x;
    lut[lane]=product(lane);
    __syncthreads();
    double acc=0;
    for(unsigned b=lane;b<groups*G;b+=W){
        unsigned block=row*groups*G+b;
        U64 idx=index48(p,block);
        unsigned msg=(idx>>1)&4095, m=idx&1;
        unsigned cw=lut[msg&63] ^ (lut[msg>>6]<<6) ^ ((__popc(msg)&1)<<23);
        U64 t=(idx>>13)&0x3ffffffffULL;
        // Split into three independent seven-trit runs.
        unsigned q=t/2187, a=t-U64(q)*2187, c=q/2187, mid=q-c*2187;
        float scale=__half2float(scales[block/G]);
        int sum=0;
        #pragma unroll
        for(int i=0;i<D;i++){
            int bit=(cw>>i)&1, v=m ? 1-2*bit : 2*bit;
            if(i<21){
                unsigned &run=i<7?a:(i<14?mid:c);
                unsigned s=run%3; run/=3;
                int delta=s==0?0:(s==1?4:-4);
                v+=(bit^m)?-delta:delta;
            }
            if(i==23) v+=(4*int(m)-sum-v)&4;
            sum+=v;
            float weight=scale*float(v);
            if constexpr(dump) out[block*D+i]=weight;
            else acc+=double(weight)*x[b*D+i];
        }
    }
    if constexpr(!dump) reduceWave(acc,out);
}

__global__ void dense(const float* w,const float* x,float* y,int stride){
    double acc=0;
    for(int i=threadIdx.x;i<stride;i+=W) acc+=double(w[blockIdx.x*stride+i])*x[i];
    reduceWave(acc,y);
}

template<class T> using Vec=std::vector<T>;
template<class T> struct Buffer{
    T* ptr=nullptr;
    explicit Buffer(size_t n){CHECK(hipMalloc((void**)&ptr,n*sizeof(T)));}
    Buffer(const Buffer&)=delete;
    ~Buffer(){(void)hipFree(ptr);}
    void upload(const Vec<T>& v){CHECK(hipMemcpy(ptr,v.data(),v.size()*sizeof(T),hipMemcpyHostToDevice));}
    Vec<T> read(size_t n){
        Vec<T> v(n); CHECK(hipMemcpy(v.data(),ptr,n*sizeof(T),hipMemcpyDeviceToHost)); return v;
    }
};
template<class T> Vec<T> get(std::ifstream& f,size_t n){
    Vec<T> v(n); f.read((char*)v.data(),n*sizeof(T)); return v;
}
struct Matrix{
    int m,k,g,stride;
    size_t bytes;
    Buffer<U64> p;
    Buffer<uint16_t> s;
    Buffer<float> x,y;
    Matrix(int rows,int cols):m(rows),k(cols),g((k+407)/408),stride(g*408),
        bytes(size_t(m)*g*104),p((size_t(m)*g*102+7)/8+1),s(m*g),x(stride),y(m){}
    void load(Vec<unsigned char> packed,const Vec<uint16_t>& scales,Vec<float> input){
        packed.resize(((packed.size()+7)/8+1)*8);
        CHECK(hipMemcpy(p.ptr,packed.data(),packed.size(),hipMemcpyHostToDevice));
        input.resize(stride,0); x.upload(input); s.upload(scales);
    }
    template<bool dump=false> void launch(float* dest=nullptr){
        llvq<dump><<<m,W>>>(p.ptr,(const __half*)s.ptr,x.ptr,dump?dest:y.ptr,g);
    }
};
struct Error{
    double abs=0,rel=0;
    template<class T> Error(const Vec<float>& actual,const Vec<T>& ref){
        for(size_t i=0;i<ref.size();i++){
            double d=std::fabs(double(actual[i])-ref[i]);
            if(!std::isfinite(d)) throw std::runtime_error("nonfinite dot");
            abs=std::max(abs,d);
            rel=std::max(rel,d/std::max(1e-300,std::fabs(double(ref[i]))));
        }
    }
    bool report(const char* name,bool json){
        if(json) printf(",\"%s\":{\"max_abs_err\":%.12g,\"max_rel_err\":%.12g}",name,abs,rel);
        else printf(" %s abs %.4g rel %.4g",name,abs,rel);
        return abs<=tol && rel<=tol;
    }
};
bool verify(std::ifstream& f,int k,bool json){
    auto h=get<uint32_t>(f,2);
    if(h[0]!=256||h[1]!=k) throw std::runtime_error("fixture shape");
    Matrix a(h[0],k);
    size_t n=size_t(a.m)*a.stride;
    auto packed=get<unsigned char>(f,n/4);
    auto scales=get<uint16_t>(f,a.m*a.g);
    auto w=get<float>(f,n), x=get<float>(f,k);
    auto y64=get<double>(f,a.m);
    auto y32=get<float>(f,a.m);
    a.load(std::move(packed),scales,std::move(x));
    Buffer<float> decoded(n),ref(a.m);
    a.launch<true>(decoded.ptr); CHECK(hipGetLastError());
    auto got=decoded.read(n);
    size_t mismatches=0;
    for(size_t i=0;i<n;i++) mismatches+=memcmp(&w[i],&got[i],4)!=0;
    decoded.upload(w);
    dense<<<a.m,W>>>(decoded.ptr,a.x.ptr,ref.ptr,a.stride); CHECK(hipGetLastError());
    a.launch(); CHECK(hipGetLastError());
    auto fused=a.y.read(a.m), gpu=ref.read(a.m);
    if(json) printf("{\"M\":256,\"K\":%d,\"padded_K\":%d,\"decode_mismatches\":%zu",k,a.stride,mismatches);
    else printf("256x%d mismatches %zu",k,mismatches);
    bool ok=!mismatches;
    ok &= Error(fused,gpu).report("fused_gpu",json);
    ok &= Error(fused,y64).report("fused_cpu64",json);
    ok &= Error(fused,y32).report("fused_cpu32",json);
    ok &= Error(gpu,y64).report("gpu_cpu64",json);
    printf(json?"}":"\n");
    return ok;
}
void bench(int m,int k,bool json){
    Matrix a(m,k);
    Vec<unsigned char> p(size_t(m)*a.g*102);
    unsigned state=12345;
    auto rnd=[&](){state^=state<<13;state^=state>>17;state^=state<<5;return state;};
    for(size_t i=0;i<p.size();i+=6){
        U64 t=((U64(rnd())<<32)|rnd())%10460353203ULL;
        U64 idx=(t<<13)|(rnd()&8191);
        memcpy(p.data()+i,&idx,6);
    }
    Vec<float> x(k);
    for(auto& v:x) v=float(rnd()>>8)*0x1p-23f-1;
    Vec<uint16_t> s(m*a.g);
    for(auto& v:s) v=0x2000+(rnd()&1023);
    a.load(std::move(p),s,std::move(x));
    hipEvent_t start,stop;
    CHECK(hipEventCreate(&start)); CHECK(hipEventCreate(&stop));
    for(int i=0;i<5;i++) a.launch();
    CHECK(hipGetLastError()); CHECK(hipEventRecord(start));
    for(int i=0;i<40;i++) a.launch();
    CHECK(hipEventRecord(stop)); CHECK(hipGetLastError()); CHECK(hipEventSynchronize(stop));
    float ms; CHECK(hipEventElapsedTime(&ms,start,stop));
    CHECK(hipEventDestroy(start)); CHECK(hipEventDestroy(stop));
    if(!(ms>0)) throw std::runtime_error("invalid event time");
    double us=ms*1000./40, gb=a.bytes/(us*1000), q8=double(m)*k*34/32/(us*1000);
    printf(json?"{\"M\":%d,\"K\":%d,\"padded_K\":%d,\"bytes\":%zu,\"us\":%.6f,\"GB_s\":%.6f,\"packed_over_1638\":%.6f,\"q8_equiv_GB_s\":%.6f,\"q8_over_1638\":%.6f,\"q8_over_1280\":%.6f}":
          "%dx%d padded %d bytes %zu %.3f us %.2f GB/s %.3fx peak Q8_0 equiv %.2f GB/s %.3fx peak %.3fx empirical\n",
          m,k,a.stride,a.bytes,us,gb,gb/1638,q8,q8/1638,q8/1280);
}
int main(int argc,char** argv) try{
    bool json=false;
    std::string path=argv[0];
    path=path.substr(0,path.find_last_of('/')+1)+"llvq_golden.bin";
    for(int i=1;i<argc;i++){
        if(!strcmp(argv[i],"--json")) json=true;
        else if(!strcmp(argv[i],"--fixture")&&i+1<argc) path=argv[++i];
        else throw std::runtime_error("usage: llvq_hip_bench [--json] [--fixture file]");
    }
    std::ifstream f(path,std::ios::binary);
    f.exceptions(std::ios::badbit|std::ios::failbit);
    if(get<char>(f,8)!=Vec<char>({'L','L','V','Q','v','0','0','1'})) throw std::runtime_error("bad fixture");
    if(json) printf("{\"parity\":[");
    bool ok=verify(f,1536,json);
    if(json) printf(",");
    ok &= verify(f,2048,json);
    if(json) printf("],\"passed\":%s,\"benchmarks\":[",ok?"true":"false");
    int shapes[][2]={{2048,1536},{4096,4096},{5120,5120},{7168,2048},{14336,4096}};
    bool first=true;
    if(ok) for(auto& shape:shapes){
        if(json&&!first) printf(",");
        bench(shape[0],shape[1],json); first=false;
    }
    if(json) puts("]}");
    return ok?0:1;
}catch(const std::exception& e){fprintf(stderr,"%s\n",e.what());return 2;}
