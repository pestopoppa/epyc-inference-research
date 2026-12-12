#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-cuda/common.cuh"
#include "bench_common.hpp"
#include <cstring>
__global__ void baseline_gather(const float* y,const float* rw,float* out,unsigned N,unsigned np){
 unsigned i=blockIdx.x*256+threadIdx.x;if(i>=np*N)return;unsigned t=i/N,c=i%N;float v=0;
 for(unsigned k=0;k<8;++k)v=fmaf(y[(size_t(t)*8+k)*N+c],rw[t*8+k],v);out[i]=v;
}
int main(){
 check_gpu();ggml_backend_load_all();printf("[\n");bool first=true;
 for(const auto& g:geometries)for(auto type:{GGML_TYPE_Q8_0,GGML_TYPE_Q4_K,GGML_TYPE_IQ4_XS}){
  ggml_backend_t be=ggml_backend_cuda_init(0);if(!be)return 50;
  auto stream=static_cast<ggml_backend_cuda_context*>(be->context)->stream();Timer timer(stream);
  ggml_init_params ip{ggml_tensor_overhead()*8+ggml_graph_overhead(),nullptr,true};
  ggml_context* wc=ggml_init(ip);auto W=ggml_new_tensor_3d(wc,type,g.Kin,g.N,g.E);auto wb=ggml_backend_alloc_ctx_tensors(wc,be);
  if(!wb)return 51;ggml_quantize_init(type);size_t expert_bytes=ggml_row_size(type,g.Kin)*g.N;
  std::vector<float> dense(size_t(g.N)*g.Kin),imatrix(g.Kin,1.f);std::vector<uint8_t> quant(expert_bytes);
  fprintf(stderr,"weights %s %s %s E%u N%u Kin%u\n",g.name,g.projection,ggml_type_name(type),g.E,g.N,g.Kin);
  // Nonzero valid quantized expert template, copied to disjoint physical expert allocations.
  // Tensor sizes, all expert memory addresses, input tokens and routing tables are real.
  #pragma omp parallel for
  for(size_t i=0;i<dense.size();++i)dense[i]=(int(hash32(i+0x9a013)%2001)-1000)*0.001f;
  size_t bytes=ggml_quantize_chunk(type,dense.data(),quant.data(),0,g.N,g.Kin,imatrix.data());if(bytes!=expert_bytes)return 52;
  for(unsigned e=0;e<g.E;++e)ggml_backend_tensor_set(W,quant.data(),size_t(e)*expert_bytes,expert_bytes);
  std::vector<ggml_context*> contexts;std::vector<ggml_backend_buffer_t> buffers;
  Arena mem;float* drw=mem.alloc<float>(512);float* dg=mem.alloc<float>(64ull*g.N);
  for(unsigned np:nps)for(int distribution=0;distribution<3;++distribution){
   Routes routes(g.E,np,distribution);auto c=ggml_init(ip);contexts.push_back(c);
   auto X=ggml_new_tensor_3d(c,GGML_TYPE_F32,g.Kin,1,np);auto I=ggml_new_tensor_2d(c,GGML_TYPE_I32,8,np);auto Y=ggml_mul_mat_id(c,W,X,I);
   auto graph=ggml_new_graph(c);ggml_build_forward_expand(graph,Y);auto buffer=ggml_backend_alloc_ctx_tensors(c,be);buffers.push_back(buffer);if(!buffer)return 53;
   std::vector<float> x(size_t(np)*g.Kin);for(size_t i=0;i<x.size();++i)x[i]=(int(hash32(i+713)%2001)-1000)*0.00005f;
   ggml_backend_tensor_set(X,x.data(),0,x.size()*4);ggml_backend_tensor_set(I,routes.ids.data(),0,np*8*4);HK(hipMemcpy(drw,routes.weights.data(),np*8*4,hipMemcpyHostToDevice));
   auto op=[&]{if(ggml_backend_graph_compute_async(be,graph)!=GGML_STATUS_SUCCESS)exit(54);};
   auto full=[&]{op();baseline_gather<<<(np*g.N+255)/256,256,0,stream>>>((float*)Y->data,drw,dg,g.N,np);HK(hipGetLastError());};
   auto op_timing=timer.measure(op);auto full_timing=timer.measure(full);
   std::vector<float> out(size_t(np)*8*g.N),gout(size_t(np)*g.N);ggml_backend_tensor_get(Y,out.data(),0,out.size()*4);HK(hipMemcpy(gout.data(),dg,gout.size()*4,hipMemcpyDeviceToHost));
   size_t nonfinite=0;for(float v:out)nonfinite+=!std::isfinite(v);for(float v:gout)nonfinite+=!std::isfinite(v);if(nonfinite)return 55;
   printf("%s{\"model\":\"%s\",\"projection\":\"%s\",\"E\":%u,\"N\":%u,\"K_in\":%u,\"type\":\"%s\",\"np\":%u,\"top_k\":8,\"routing\":\"%s\",\"route_histogram\":%s,\"mul_mat_id_timing\":%s,\"with_gather_timing\":%s,\"nonfinite\":%zu,\"weight_bytes\":%zu}\n",first?"":",",g.name,g.projection,g.E,g.N,g.Kin,ggml_type_name(type),np,distributions[distribution],routes.json.c_str(),op_timing.c_str(),full_timing.c_str(),nonfinite,ggml_nbytes(W));fflush(stdout);first=false;
   fprintf(stderr,"%s %s %s np%u %s PASS\n",g.name,g.projection,ggml_type_name(type),np,distributions[distribution]);
  }
  for(auto b:buffers)ggml_backend_buffer_free(b);for(auto c:contexts)ggml_free(c);ggml_backend_buffer_free(wb);ggml_free(wc);ggml_backend_free(be);
 }
 printf("]\n");ggml_quantize_free();return 0;
}
