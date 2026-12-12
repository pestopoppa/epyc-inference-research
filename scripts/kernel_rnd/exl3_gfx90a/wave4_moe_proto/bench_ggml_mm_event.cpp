#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-cuda/common.cuh"
#include <cstdlib>
#define HK(x) do { auto err=(x); if(err!=hipSuccess){fprintf(stderr,"HIP %s: %s\n",#x,hipGetErrorString(err));exit(2);} } while(0)
__global__ void flush_l2(const uint4* p, size_t n, unsigned* sink) { unsigned a=0; for(size_t i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=gridDim.x*blockDim.x){uint4 v=p[i];a^=v.x^v.y^v.z^v.w;} if(a==0x12345678) *sink=a; }
#include <hip/hip_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <vector>
int main(){
  if(!getenv("HIP_VISIBLE_DEVICES")||strcmp(getenv("HIP_VISIBLE_DEVICES"),"1"))return 30;
  int count;HK(hipGetDeviceCount(&count));if(count!=1)return 31;HK(hipSetDevice(0));
  ggml_backend_load_all();
  ggml_backend_t be = nullptr;
  for(size_t i=0;i<ggml_backend_dev_count();i++){auto d=ggml_backend_dev_get(i);
    if(strstr(ggml_backend_dev_name(d),"ROCm")||strstr(ggml_backend_dev_name(d),"HIP")){be=ggml_backend_dev_init(d,nullptr);fprintf(stderr,"dev %s\n",ggml_backend_dev_name(d));break;}}
  if(!be){fprintf(stderr,"no hip\n");return 1;}
  hipDeviceProp_t prop; HK(hipGetDeviceProperties(&prop,0)); fprintf(stderr,"GPU %s %s pci=%x:%x\n",prop.name,prop.gcnArchName,prop.pciBusID,prop.pciDeviceID);
  auto stream=static_cast<ggml_backend_cuda_context*>(be->context)->stream();
  void* fl; unsigned* sink; size_t FB=256ull<<20; HK(hipMalloc(&fl,FB)); HK(hipMalloc(&sink,4)); HK(hipMemset(fl,0xa5,FB));
  hipEvent_t start,stop;HK(hipEventCreate(&start));HK(hipEventCreate(&stop));
  ggml_type types[]={GGML_TYPE_Q8_0,GGML_TYPE_Q4_K,GGML_TYPE_IQ4_XS,GGML_TYPE_F16};
  int shapes[4][2]={{2048,2048},{5120,5120},{17408,5120},{5120,17408}};
  int Ms[]={1,2,4,8,16,32,64,128,256,512};
  printf("[\n");bool first=true;
  for(auto T:types)for(auto&s:shapes)for(int M:Ms){
    int N=s[0],K=s[1];
    ggml_init_params ip={ggml_tensor_overhead()*8+ggml_graph_overhead(),nullptr,true};
    ggml_context*c=ggml_init(ip);
    ggml_tensor*W=ggml_new_tensor_2d(c,T,K,N);
    ggml_tensor*X=ggml_new_tensor_2d(c,GGML_TYPE_F32,K,M);
    ggml_tensor*Y=ggml_mul_mat(c,W,X);
    ggml_cgraph*g=ggml_new_graph(c);ggml_build_forward_expand(g,Y);
    ggml_backend_buffer_t buf=ggml_backend_alloc_ctx_tensors(c,be);
    size_t wb=ggml_nbytes(W);
    std::vector<uint8_t> wd(wb,0); // small-magnitude pattern
    for(size_t i=0;i<wb;i++) wd[i]=(uint8_t)((i*2654435761u)>>24)&0x3f;
    if(T==GGML_TYPE_F16){for(size_t i=0;i<wb;i+=2){wd[i]=(i*7)&0xff;wd[i+1]=0x20|((i>>3)&0x7);}}
    ggml_backend_tensor_set(W,wd.data(),0,wb);
    std::vector<float> xd((size_t)K*M);for(size_t i=0;i<xd.size();i++)xd[i]=(int(i%17)-8)*0.01f;
    ggml_backend_tensor_set(X,xd.data(),0,xd.size()*4);
    for(int it=0;it<3;it++){flush_l2<<<1024,256,0,stream>>>((uint4*)fl,FB/16,sink); if(ggml_backend_graph_compute(be,g)!=GGML_STATUS_SUCCESS) return 3;}
    HK(hipStreamSynchronize(stream));
    unsigned max_sweeps=1;
    std::vector<double> t, wall; double max_ratio=0;
    for(int it=0;it<15;it++){
      unsigned sweeps=1;
      for(;;){
        for(unsigned j=0;j<sweeps;++j)flush_l2<<<1024,256,0,stream>>>((uint4*)fl,FB/16,sink);
        HK(hipGetLastError());
        auto a=std::chrono::steady_clock::now(); HK(hipEventRecord(start,stream));
        if(ggml_backend_graph_compute_async(be,g)!=GGML_STATUS_SUCCESS)return 3;
        HK(hipEventRecord(stop,stream));
        auto pending=hipEventQuery(start); // proves all commands were submitted before the GPU start timestamp
        if(pending!=hipSuccess && pending!=hipErrorNotReady)HK(pending);
        HK(hipStreamSynchronize(stream));
        auto b=std::chrono::steady_clock::now();float ms;HK(hipEventElapsedTime(&ms,start,stop));
        if(pending==hipSuccess){if((sweeps*=2)>128)return 6;continue;}
        double us=ms*1000.,wu=std::chrono::duration<double,std::micro>(b-a).count();
        if(!(us>0 && us<=wu)){fprintf(stderr,"Invalid events us=%g wall=%g\n",us,wu);return 5;}
        t.push_back(us);wall.push_back(wu);max_ratio=std::max(max_ratio,us/wu);max_sweeps=std::max(max_sweeps,sweeps);break;
      }
    }
    std::sort(wall.begin(),wall.end());
    std::sort(t.begin(),t.end());double med=t[t.size()/2];
    double xb=(double)K*M*4,yb=(double)N*M*4,by=wb+xb+yb;
    printf("%s{\"type\":\"%s\",\"N\":%d,\"K\":%d,\"M\":%d,\"median_us\":%.4f,\"wall_with_pending_flush_median_us\":%.4f,\"max_event_wall_ratio\":%.6f,\"max_flush_sweeps\":%u,\"flush_bytes_min\":268435456,\"all_stop_records_queued_before_start_execution\":true,\"warmups\":3,\"timed\":15,\"min_us\":%.2f,\"max_us\":%.2f,\"weight_bytes\":%zu,\"effective_GB_s\":%.2f,\"TFLOP_s\":%.3f}\n",
      first?"":",",ggml_type_name(T),N,K,M,med,wall[7],max_ratio,max_sweeps,t[0],t.back(),wb,by/(med*1e-6)/1e9,2.0*M*N*K/(med*1e-6)/1e12);
    fflush(stdout);first=false;
    ggml_backend_buffer_free(buf);ggml_free(c);
    ggml_backend_free(be);be=ggml_backend_cuda_init(0);stream=static_cast<ggml_backend_cuda_context*>(be->context)->stream();
  }
  printf("]\n");
}
