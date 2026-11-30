#include "runtime.hpp"
#include <hip/hip_fp16.h>
#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>
#include <sys/file.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <cerrno>
using namespace exl3;
static unsigned assertions=0;
static std::array<uint64_t,14> total_path_launches{};
static constexpr double HAD_SCALE_F64 = 0.08838834764831845;
static constexpr float HAD_SCALE_F32 = 0.08838834764831845f;
#define HIP(call) do { auto err=(call);if(err!=hipSuccess)throw std::runtime_error(std::string(#call)+": "+hipGetErrorString(err)); } while(0)
void check(bool b,const std::string& what){++assertions;if(!b)throw std::runtime_error(what);}
float hround(float x){return float(_Float16(x));}
float hbits(uint16_t bits){_Float16 h;std::memcpy(&h,&bits,2);return float(h);}
float oracle_sigmoidf(float g){float e=std::exp(-std::fabs(g));return g>=0.f?(1.f/(1.f+e)):(e/(1.f+e));}
float oracle_cb(uint16_t state,Codebook cb){
    if(cb==Codebook::mcg){uint32_t x=uint32_t(state)*0xcbac1fedu;x=(x&0x8fff8fffu)^0x3b603b60u;
        return hround(hbits(uint16_t(x))+hbits(uint16_t(x>>16)));}
    uint32_t x=uint32_t(state)*0x83dcd12du;unsigned sum=0;
    for(unsigned i=0;i<4;++i)sum+=(x>>(8*i))&255;
    return hround(std::fma(hbits(uint16_t(0x6400+sum)),hbits(0x1eee),hbits(0xc931)));
}
uint16_t oracle_state_n(const uint32_t* words,unsigned n_hw,unsigned row,unsigned col,unsigned window=16u){
    // Invert the storage permutation by enumeration, then extract one bit at a
    // time. This does not reuse the GPU formula or its two-word extraction.
    unsigned element=0;
    for(unsigned lane=0;lane<32;++lane){unsigned r0=2*(lane%4),c0=lane/4;
        unsigned rr[8]={r0,r0+1,r0+8,r0+9,r0,r0+1,r0+8,r0+9};
        unsigned cc[8]={c0,c0,c0,c0,c0+8,c0+8,c0+8,c0+8};
        for(unsigned j=0;j<8;++j)if(rr[j]==row&&cc[j]==col)element=lane*8+j;
    }
    int total=int(16u*n_hw);
    int bit_end=int(((element+1u)*n_hw)>>4);
    int start=bit_end-16;
    uint16_t state=0;
    for(int j=0;j<16;++j){unsigned b=unsigned((start+j+total)%total);
        state=uint16_t((state<<1)|((words[b/32]>>(31-b%32))&1));}
    uint32_t win_mask=(1u<<window)-1u;
    return uint16_t(state&win_mask);
}
uint16_t oracle_state(const uint32_t* words,unsigned k,unsigned row,unsigned col){
    return oracle_state_n(words,16u*k,row,col,16u);
}

// Summand-relative MFMA/GEMM parity contract (ddalcu/sushi Exl3GemmParity).
// A trellis dot product cancels orders below sum|w_i x_i|; bars are measured
// strictly as a fraction of sum|w_i x_i|, never against the cancelled result.
struct Exl3GemmParity {
    static constexpr double U_F16 = 1.0 / 2048.0;       // 2^-11
    static constexpr double U_F32 = 1.0 / 16777216.0;   // 2^-24
    static constexpr double RMS_FACTOR = 3.0;
    static constexpr unsigned PARITY_SEEDS = 4;
    static double elem_ceiling(size_t depth) {
        return U_F16 + double(depth) * U_F32;
    }
};
enum class Exl3Mutation : uint8_t { none = 0, window = 1, codeword = 2 };
enum class Exl3GemmParityFail : uint8_t { none = 0, nonfinite = 1, gross_element = 2, systematic = 3 };
inline const char* parity_fail_name(Exl3GemmParityFail f) {
    switch(f){
        case Exl3GemmParityFail::none: return "none";
        case Exl3GemmParityFail::nonfinite: return "nonfinite";
        case Exl3GemmParityFail::gross_element: return "gross_element";
        case Exl3GemmParityFail::systematic: return "systematic";
    }
    return "invalid";
}
inline unsigned mutated_window(unsigned window) { return window == 16u ? 15u : 16u; }
struct Exl3GemmParityStats {
    size_t n = 0;
    bool finite = true;
    double kern_max = 0.0;
    double comp_max = 0.0;
    double rms_kern = 0.0;
    double rms_comp = 0.0;
    double ceiling = 0.0;
    Exl3GemmParityFail verdict() const {
        if(!finite) return Exl3GemmParityFail::nonfinite;
        if(kern_max > ceiling) return Exl3GemmParityFail::gross_element;
        if(rms_kern > Exl3GemmParity::RMS_FACTOR * rms_comp) return Exl3GemmParityFail::systematic;
        return Exl3GemmParityFail::none;
    }
};
void assert_parity_pass(const Exl3GemmParityStats& st,const std::string& label){
    auto v=st.verdict();
    if(v!=Exl3GemmParityFail::none){
        std::ostringstream msg;
        msg<<label<<" Exl3GemmParity FAIL ("<<parity_fail_name(v)<<"): n="<<st.n
           <<" kern_max="<<st.kern_max<<" ceiling="<<st.ceiling
           <<" rms_kern="<<st.rms_kern<<" rms_comp="<<st.rms_comp
           <<" rms_factor="<<Exl3GemmParity::RMS_FACTOR;
        throw std::runtime_error(msg.str());
    }
    ++assertions;
}
void parity_verdict_unit_tests(){
    double ceil128=Exl3GemmParity::elem_ceiling(128);
    Exl3GemmParityStats ok{1024,true,2.19e-4,2.65e-4,2.65e-5,2.65e-5,ceil128};
    check(ok.verdict()==Exl3GemmParityFail::none,"Exl3GemmParity clean pass");
    Exl3GemmParityStats nf=ok;nf.finite=false;
    check(nf.verdict()==Exl3GemmParityFail::nonfinite,"Exl3GemmParity nonfinite reject");
    Exl3GemmParityStats ge=ok;ge.kern_max=8.0e-3;
    check(ge.verdict()==Exl3GemmParityFail::gross_element,"Exl3GemmParity gross element reject");
    Exl3GemmParityStats sy=ok;sy.rms_kern=1.0e-4;
    check(sy.verdict()==Exl3GemmParityFail::systematic,"Exl3GemmParity systematic rms reject");
}

template<class T> struct Device {
    T* ptr=nullptr;size_t count=0;
    explicit Device(size_t n):count(n){HIP(hipMalloc(&ptr,n*sizeof(T)));}
    explicit Device(const std::vector<T>& v):Device(v.size()){put(v);}
    void put(const std::vector<T>& v){check(v.size()<=count,"device capacity");HIP(hipMemcpy(ptr,v.data(),v.size()*sizeof(T),hipMemcpyHostToDevice));}
    std::vector<T> get(){std::vector<T> v(count);HIP(hipMemcpy(v.data(),ptr,count*sizeof(T),hipMemcpyDeviceToHost));return v;}
    ~Device(){if(ptr){auto err=hipFree(ptr);if(err!=hipSuccess){std::cerr<<"hipFree failed: "<<hipGetErrorString(err)<<"\n";std::terminate();}}}
    Device(const Device&)=delete;Device& operator=(const Device&)=delete;
};
Identity identity(){Identity i;for(auto* d:{&i.model,&i.source,&i.tensor}){d->fill('a');(*d)[64]=0;}std::memcpy(i.role.data(),"gate",5);return i;}
void compare(const std::vector<float>& got,const std::vector<float>& want,float abs,float rel,const std::string& label){
    check(got.size()==want.size(),label+" shape");float max_error=0;
    for(size_t i=0;i<got.size();++i){float err=std::fabs(got[i]-want[i]);max_error=std::max(max_error,err);
        if(!std::isfinite(got[i])||!std::isfinite(want[i])||err>abs+rel*std::fabs(want[i])){
            std::ostringstream msg;msg<<label<<" index="<<i<<" actual="<<got[i]<<" expected="<<want[i]<<" error="<<err;throw std::runtime_error(msg.str());}}
    ++assertions;
}
void probe_tests(){
    std::vector<uint16_t> states(65536);for(unsigned i=0;i<65536;++i)states[i]=i;
    Device<uint16_t> ds(states);Device<float> dv(states.size());
    for(auto cb:{Codebook::mcg,Codebook::mul1}){HIP(probe_codebook(ds.ptr,cb,states.size(),dv.ptr,nullptr));
        auto values=dv.get();for(unsigned i=0;i<65536;++i)check(values[i]==oracle_cb(i,cb),"exhaustive procedural binary16 decode");}
    std::mt19937 random(1729);
    for(unsigned k=1;k<=8;++k){std::vector<uint32_t> words(8*k*17);for(auto& w:words)w=random();Device<uint32_t> dt(words);
        Device<uint16_t> ss(256*17);Device<float> vv(256*17);
        for(auto cb:{Codebook::mcg,Codebook::mul1}){HIP(probe_states(dt.ptr,k,cb,256*17,ss.ptr,vv.ptr,nullptr));auto st=ss.get();auto va=vv.get();
            for(unsigned i=0;i<256*17;++i){auto expected=oracle_state(words.data()+i/256*8*k,k,(i%256)/16,i%16);
                check(st[i]==expected,"wave64 lane map/state");check(va[i]==oracle_cb(expected,cb),"wave64 decoded lane");}}}
    // Fractional n_halfwords and narrowed codeword windows w8..w16.
    for(unsigned n_hw:{32u,34u,36u,40u,42u,44u,48u,56u,62u,64u}){
        std::vector<uint32_t> words((n_hw/2)*5);for(auto& w:words)w=random();
        Device<uint32_t> dt(words);Device<uint16_t> ss(256*5);Device<float> vv(256*5);
        for(unsigned win:{8u,10u,12u,14u,15u,16u}){
            for(auto cb:{Codebook::mcg,Codebook::mul1}){
                HIP(probe_states_n(dt.ptr,n_hw,cb,win,256*5,ss.ptr,vv.ptr,nullptr));
                auto st=ss.get();auto va=vv.get();
                for(unsigned i=0;i<256*5;++i){
                    auto expected=oracle_state_n(words.data()+(i/256)*(n_hw/2),n_hw,(i%256)/16,i%16,win);
                    check(st[i]==expected,"fractional n_hw/window state_at_n");
                    check(va[i]==oracle_cb(expected,cb),"fractional n_hw/window decode");
                }
            }
        }
    }
    for(unsigned pattern=0;pattern<4;++pattern){std::vector<float> a(256),b(256),wanted(256);
        for(unsigned r=0;r<16;++r)for(unsigned c=0;c<16;++c){
            a[r*16+c]=pattern==0?float(r*16+c+1):pattern==1?float(r==c):float(int(random()%31)-15)/8;
            b[r*16+c]=pattern==0?float(r==c):pattern==1?float((r+3)%16==c):float(int(random()%31)-15)/8;}
        for(unsigned r=0;r<16;++r)for(unsigned c=0;c<16;++c)for(unsigned k=0;k<16;++k)wanted[r*16+c]=std::fma(a[r*16+k],b[k*16+c],wanted[r*16+c]);
        Device<float> da(a),db(b),dc(256);HIP(probe_mfma(da.ptr,db.ptr,dc.ptr,nullptr));compare(dc.get(),wanted,0,0,"MFMA 256-cell map");}
    // FP32 SwiGLU + down.suh fused epilogue: prove outlier gate=400, up=400 (product=1.6e5 > FP16 max 65504)
    // stays finite in FP32 through * down_suh before any FP16 cast.
    {
        unsigned rows=4, cols=128;
        std::vector<float> g(rows*cols), u(rows*cols), dsuh(cols), want_f32(rows*cols), want_f16(rows*cols);
        for(unsigned c=0;c<cols;++c)dsuh[c]=(c%2?1.f:-1.f)*0.05f;
        for(unsigned r=0;r<rows;++r)for(unsigned c=0;c<cols;++c){
            size_t idx=size_t(r)*cols+c;
            if(c==0){g[idx]=400.f;u[idx]=400.f;}
            else if(c==1){g[idx]=-400.f;u[idx]=400.f;}
            else if(c==2){g[idx]=512.f;u[idx]=-300.f;}
            else{g[idx]=float(int(random()%63)-31)/4.f;u[idx]=float(int(random()%63)-31)/4.f;}
            float prod=(g[idx]*oracle_sigmoidf(g[idx]))*u[idx];
            want_f32[idx]=prod*dsuh[c];
            want_f16[idx]=hround(want_f32[idx]);
        }
        Device<float> dg(g),du(u),ds_suh(dsuh),dout(rows*cols);
        HIP(swiglu_down_suh(dg.ptr,du.ptr,ds_suh.ptr,dout.ptr,rows,cols,false,nullptr));
        auto got_f32=dout.get();
        compare(got_f32,want_f32,1e-5f,1e-6f,"finish_swiglu_down_suh fp32");
        check(std::isfinite(got_f32[0]) && std::fabs(got_f32[0]-(-8000.f))<1e-3f,"swiglu outlier fp32 finite");
        HIP(swiglu_down_suh(dg.ptr,du.ptr,ds_suh.ptr,dout.ptr,rows,cols,true,nullptr));
        auto got_f16=dout.get();
        compare(got_f16,want_f16,0.f,1e-3f,"finish_swiglu_down_suh cast_f16");
        check(std::isfinite(got_f16[0]) && got_f16[0]==-8000.f,"swiglu outlier post-down_suh fp16 finite");
    }
    std::cout<<"{\"proposition\":\"procedural_fp16_u24_and_wave64_lane_map\",\"status\":\"pass\",\"state_cases\":131072,\"packed_cases\":69632,\"mfma_cells\":1024,\"swiglu_outlier_fp32\":\"pass\"}\n";
}
struct HostMatrix {std::vector<uint32_t> words;std::vector<float> suh,svh,bias,weights;};
float sign(unsigned i,unsigned j){return __builtin_parity(i&j)?-1.f:1.f;}
void materialize(HostMatrix& h,const Matrix& m,unsigned win_override=0,const uint32_t* words_override=nullptr){
    unsigned I=m.padded_inputs,O=m.padded_outputs,n_hw=effective_n_halfwords(m);
    unsigned win=win_override?win_override:m.window;
    const uint32_t* wptr=words_override?words_override:h.words.data();
    h.weights.resize(size_t(I)*O);
    for(unsigned i=0;i<I;++i)for(unsigned o=0;o<O;++o){const uint32_t* t=wptr+(size_t(i/16)*(O/16)+o/16)*(n_hw/2);
        h.weights[size_t(i)*O+o]=oracle_cb(oracle_state_n(t,n_hw,i%16,o%16,win),m.codebook);}
    if(m.transform==Transform::none)return;
    std::vector<float> tmp(h.weights.size());
    for(unsigned i=0;i<I;++i)for(unsigned o=0;o<O;++o){float sum=0;
        for(unsigned j=0;j<128;++j)sum=std::fma(sign(i%128,j)*HAD_SCALE_F32,h.weights[size_t(i/128*128+j)*O+o],sum);
        tmp[size_t(i)*O+o]=hround(hround(sum)*h.suh[i]);}
    for(unsigned i=0;i<I;++i)for(unsigned o=0;o<O;++o){float sum=0;
        for(unsigned j=0;j<128;++j)sum=std::fma(tmp[size_t(i)*O+o/128*128+j],sign(j,o%128)*HAD_SCALE_F32,sum);
        h.weights[size_t(i)*O+o]=hround(hround(sum)*h.svh[o]);}
}
std::vector<float> reference(const Config& c,const std::vector<Matrix>& matrices,const std::vector<HostMatrix>& host,
                             const std::vector<Route>& routes,const std::vector<float>& x,OperatorMode mode){
    std::vector<float> y(size_t(c.tokens)*c.outputs,0);
    for(const auto& route:routes){if(route.global_expert<c.local_begin||route.global_expert>=c.local_begin+c.experts)continue;
        unsigned e=route.global_expert-c.local_begin;auto& m=matrices[e];auto& hm=host[e];
        unsigned n_hw=effective_n_halfwords(m);
        std::vector<float> a(c.padded_inputs,0),raw(c.padded_outputs,0);
        for(unsigned i=0;i<c.inputs;++i)a[i]=x[size_t(route.token)*c.inputs+i];
        if(mode==OperatorMode::fused_activation_transform&&m.transform!=Transform::none){auto before=a;
            for(unsigned i=0;i<c.padded_inputs;++i){float sum=0;
                for(unsigned j=0;j<128;++j){unsigned pos=i/128*128+j;float v=pos<c.inputs?before[pos]*hm.suh[pos]:0.f;
                    sum=std::fma(sign(i%128,j)*HAD_SCALE_F32,v,sum);}a[i]=hround(sum);}}
        for(unsigned o=0;o<c.padded_outputs;++o)for(unsigned i=0;i<c.padded_inputs;++i){
            float w=hm.weights[size_t(i)*c.padded_outputs+o];
            if(mode==OperatorMode::fused_activation_transform){auto* tile=hm.words.data()+(size_t(i/16)*(c.padded_outputs/16)+o/16)*(n_hw/2);
                w=oracle_cb(oracle_state_n(tile,n_hw,i%16,o%16,m.window),m.codebook);}
            raw[o]=std::fma(w,a[i],raw[o]);}
        for(unsigned o=0;o<c.outputs;++o){float value=raw[o];
            if(mode==OperatorMode::fused_activation_transform&&m.transform!=Transform::none){value=0;
                for(unsigned j=0;j<128;++j)value=std::fma(raw[o/128*128+j],sign(j,o%128)*HAD_SCALE_F32,value);
                value*=hm.svh[o];}
            else if(mode==OperatorMode::fused_activation_transform&&m.out_scales==out_scales_svh&&!hm.svh.empty()){
                value*=hm.svh[o];}
            if(!hm.bias.empty())value+=hm.bias[o];y[size_t(route.token)*c.outputs+o]+=value*route.weight;
        }
    }return y;
}
Exl3GemmParityStats evaluate_operator_parity(
    const Config& c,const std::vector<Matrix>& matrices,const std::vector<HostMatrix>& host,
    const std::vector<Route>& routes,const std::vector<float>& x,OperatorMode mode,
    const std::vector<float>& got,Exl3Mutation mutation=Exl3Mutation::none,unsigned forced_window=0){
    size_t out_n=size_t(c.tokens)*c.outputs;
    check(got.size()==out_n,"parity output shape");
    std::vector<double> truth(out_n,0.0), amag(out_n,0.0), comp(out_n,0.0);
    bool any_h128=false;
    for(const auto& route:routes){
        if(route.global_expert<c.local_begin||route.global_expert>=c.local_begin+c.experts)continue;
        unsigned e=route.global_expert-c.local_begin;
        const auto& m=matrices[e];
        const auto& hm=host[e];
        unsigned n_hw=effective_n_halfwords(m);
        unsigned win=forced_window?forced_window:(mutation==Exl3Mutation::window?mutated_window(m.window):m.window);
        std::vector<uint32_t> mut_words;
        const uint32_t* wptr=hm.words.data();
        if(mutation==Exl3Mutation::codeword){
            mut_words=hm.words;
            if(!mut_words.empty())mut_words[0]^=0x40u;
            wptr=mut_words.data();
        }
        HostMatrix mut_hm;
        const std::vector<float>* mat_weights=&hm.weights;
        if(mode==OperatorMode::materialized_weight_fp32_fma_v1 && (mutation!=Exl3Mutation::none || forced_window)){
            mut_hm.suh=hm.suh;mut_hm.svh=hm.svh;
            materialize(mut_hm,m,win,wptr);
            mat_weights=&mut_hm.weights;
        }
        std::vector<float> a(c.padded_inputs,0.f);
        for(unsigned i=0;i<c.inputs;++i)a[i]=x[size_t(route.token)*c.inputs+i];
        if(mode==OperatorMode::fused_activation_transform && m.transform!=Transform::none){
            any_h128=true;
            auto before=a;
            for(unsigned i=0;i<c.padded_inputs;++i){
                float sum=0.f;
                for(unsigned j=0;j<128;++j){
                    unsigned pos=i/128*128+j;
                    float v=pos<c.inputs?before[pos]*hm.suh[pos]:0.f;
                    sum=std::fma(sign(i%128,j)*HAD_SCALE_F32,v,sum);
                }
                a[i]=hround(sum);
            }
        }
        std::vector<double> truth_raw(c.padded_outputs,0.0), amag_raw(c.padded_outputs,0.0);
        std::vector<float> comp_raw(c.padded_outputs,0.f);
        for(unsigned o=0;o<c.padded_outputs;++o){
            double tr=0.0, am=0.0;
            float ca=0.f;
            for(unsigned i=0;i<c.padded_inputs;++i){
                float w=(*mat_weights)[size_t(i)*c.padded_outputs+o];
                if(mode==OperatorMode::fused_activation_transform){
                    const uint32_t* tile=wptr+(size_t(i/16)*(c.padded_outputs/16)+o/16)*(n_hw/2);
                    w=oracle_cb(oracle_state_n(tile,n_hw,i%16,o%16,win),m.codebook);
                }
                double p=double(w)*double(a[i]);
                tr+=p;
                am+=std::fabs(p);
                ca=std::fma(hround(w),hround(a[i]),ca);
            }
            truth_raw[o]=tr;
            amag_raw[o]=am;
            // Composite models standard FP16-matmul rounding (matching ddalcu/sushi
            // composite scale); keep FP32 if magnitude exceeds binary16 range during outlier tests.
            comp_raw[o]=(std::fabs(ca)<=65504.f)?hround(ca):ca;
        }
        for(unsigned o=0;o<c.outputs;++o){
            double tv=truth_raw[o], av=amag_raw[o];
            float cv=comp_raw[o];
            if(mode==OperatorMode::fused_activation_transform && m.transform!=Transform::none){
                tv=0.0;av=0.0;cv=0.f;
                for(unsigned j=0;j<128;++j){
                    double hs=double(sign(j,o%128))*HAD_SCALE_F64;
                    tv+=truth_raw[o/128*128+j]*hs;
                    av+=amag_raw[o/128*128+j]*HAD_SCALE_F64;
                    cv=std::fma(comp_raw[o/128*128+j],sign(j,o%128)*HAD_SCALE_F32,cv);
                }
                tv*=double(hm.svh[o]);
                av*=std::fabs(double(hm.svh[o]));
                cv*=hm.svh[o];
            }else if(mode==OperatorMode::fused_activation_transform && m.out_scales==out_scales_svh && !hm.svh.empty()){
                tv*=double(hm.svh[o]);
                av*=std::fabs(double(hm.svh[o]));
                cv*=hm.svh[o];
            }
            if(!hm.bias.empty()){
                tv+=double(hm.bias[o]);
                av+=std::fabs(double(hm.bias[o]));
                cv+=hm.bias[o];
            }
            size_t idx=size_t(route.token)*c.outputs+o;
            truth[idx]+=tv*double(route.weight);
            amag[idx]+=av*std::fabs(double(route.weight));
            comp[idx]+=double(cv)*double(route.weight);
        }
    }
    size_t depth=c.padded_inputs+(any_h128?128u:0u);
    Exl3GemmParityStats st{};
    st.n=out_n;
    st.ceiling=Exl3GemmParity::elem_ceiling(depth);
    double se_k=0.0, se_c=0.0;
    for(size_t i=0;i<out_n;++i){
        double g=double(got[i]), cp=comp[i], tr=truth[i];
        if(!std::isfinite(g)||!std::isfinite(cp)||!std::isfinite(tr)){st.finite=false;return st;}
        double denom=amag[i]>0.0?amag[i]:1.0;
        double ek=std::fabs(g-tr)/denom;
        double ec=std::fabs(cp-tr)/denom;
        st.kern_max=std::max(st.kern_max,ek);
        st.comp_max=std::max(st.comp_max,ec);
        se_k+=ek*ek;
        se_c+=ec*ec;
    }
    st.rms_kern=std::sqrt(se_k/double(out_n?out_n:1));
    st.rms_comp=std::sqrt(se_c/double(out_n?out_n:1));
    return st;
}
void operator_case(unsigned tokens,unsigned topk,unsigned experts,unsigned inputs,unsigned outputs,bool transformed,
                    Policy policy,Features features,Reduction reduction,unsigned routing,bool use_mfma,bool benchmark=false,bool enable_reference=true){
    Config c{};c.tokens=tokens;c.topk=topk;c.routes=tokens*topk;c.experts=experts;c.global_experts=experts+2;c.local_begin=1;
    c.inputs=inputs;c.outputs=outputs;unsigned tile=transformed?128:16;
    c.padded_inputs=(inputs+tile-1)/tile*tile;c.padded_outputs=(outputs+tile-1)/tile*tile;
    c.prefill_rows=tokens;c.scheduler_slices=experts;c.policy=policy;c.features=features;c.reduction=reduction;c.materialized_reference=enable_reference;
    std::mt19937 random(101+inputs+outputs);std::vector<Matrix> matrices(experts);std::vector<HostMatrix> host(experts);
    std::vector<std::unique_ptr<Device<uint32_t>>> packed;std::vector<std::unique_ptr<Device<float>>> scales;
    for(unsigned e=0;e<experts;++e){auto& m=matrices[e];auto& h=host[e];unsigned k=3+e%2;
        m.inputs=inputs;m.outputs=outputs;m.padded_inputs=c.padded_inputs;m.padded_outputs=c.padded_outputs;
        m.rate_x2=2*k;m.n_halfwords=16*k;m.window=16;m.out_scales=transformed?out_scales_svh:out_scales_none;
        m.codebook=e%2?Codebook::mul1:Codebook::mcg;m.identity=identity();m.global_expert=e+c.local_begin;
        m.transform=transformed?Transform::canonical_weight_h128_v1:Transform::none;
        h.words.resize(size_t(c.padded_inputs/16)*(c.padded_outputs/16)*8*k);for(auto& w:h.words)w=random();
        packed.emplace_back(new Device<uint32_t>(h.words));m.packed=packed.back()->ptr;m.packed_bytes=h.words.size()*4;
        h.suh.resize(c.padded_inputs);h.svh.resize(c.padded_outputs);
        for(unsigned i=0;i<c.padded_inputs;++i)h.suh[i]=i%3?1.f:-1.f;
        for(unsigned i=0;i<c.padded_outputs;++i)h.svh[i]=i%3?0.5f:-0.5f;
        scales.emplace_back(new Device<float>(h.suh));m.suh=scales.back()->ptr;
        scales.emplace_back(new Device<float>(h.svh));m.svh=scales.back()->ptr;
        if(e%2){h.bias.resize(outputs);for(unsigned i=0;i<outputs;++i)h.bias[i]=float(int(i%7)-3)/32;
            scales.emplace_back(new Device<float>(h.bias));m.bias=scales.back()->ptr;}
        materialize(h,m);
    }
    std::vector<Route> routes(c.routes);std::vector<unsigned> histogram(c.global_experts,0);
    for(unsigned i=0;i<c.routes;++i){unsigned expert=routing==0?1:routing==1?1+i%experts:
        routing==2?1+random()%experts:routing==3?0:routing==4?(i%2?0:1+i%experts):1;
        routes[i]={i/topk,i%topk,expert,1.f/topk};++histogram[expert];}
    std::vector<float> x(size_t(tokens)*inputs);for(auto& a:x)a=float(int(random()%31)-15)/16;
    auto p=plan(c,matrices.data());auto s=schedule(p,routes.data(),tokens,topk,experts);
    Device<uint8_t> arena(p.arena_bytes);Device<float> dx(x),dy(size_t(tokens)*outputs+32);Bound b{};
    HIP(bind(p,arena.ptr,arena.count,nullptr,b));HIP(hipDeviceSynchronize());
    for(auto mode:{OperatorMode::materialized_weight_fp32_fma_v1,OperatorMode::fused_activation_transform}){
        if(mode==OperatorMode::materialized_weight_fp32_fma_v1&&!enable_reference)continue;
        std::vector<float> poisoned(dy.count,std::numeric_limits<float>::quiet_NaN());dy.put(poisoned);
        HIP(run(b,s,dx.ptr,dy.ptr,mode,use_mfma?Compute::mfma_prefill:Compute::wave64_gemv));
        auto got=dy.get();for(size_t i=size_t(tokens)*outputs;i<got.size();++i)check(std::isnan(got[i]),"output tail guard");
        got.resize(size_t(tokens)*outputs);
        if(!use_mfma){
            auto expected=reference(c,matrices,host,routes,x,mode);
            // Keep Compute::wave64_gemv exact (abs=0, rel=0) under deterministic reduction.
            compare(got,expected,reduction==Reduction::deterministic?0.f:0.0001f,reduction==Reduction::deterministic?0.f:0.00001f,"wave64_gemv full operator");
        }else{
            auto st=evaluate_operator_parity(c,matrices,host,routes,x,mode,got);
            assert_parity_pass(st,"mfma_prefill full operator");
        }
        // Deterministic mode must repeat bit-for-bit, independent of route distribution.
        HIP(run(b,s,dx.ptr,dy.ptr,mode,use_mfma?Compute::mfma_prefill:Compute::wave64_gemv));auto again=dy.get();again.resize(got.size());
        if(reduction==Reduction::deterministic)check(std::memcmp(got.data(),again.data(),got.size()*4)==0,"fixed-order repeated output");
    }
    for(unsigned e=0;e<experts;++e)if(s.counts[e])check(b.path_launches[unsigned(s.paths[e])]>0,"named dispatch path executed");
    for(unsigned i=0;i<b.path_launches.size();++i)total_path_launches[i]+=b.path_launches[i];
    // API rejection before any output write: changed identity, capacity, bad mapping,
    // input/output aliases, undersized pointer extent and actual capture-time refusal.
    std::vector<float> guards(dy.count,123456.f);
    auto refusal=[&](Bound& binding,const Schedule& routing,const float* in,float* out){
        dy.put(guards);
        check(run(binding,routing,in,out,OperatorMode::fused_activation_transform,Compute::wave64_gemv)!=hipSuccess,"preflight refusal");
        check(dy.get()==guards,"refusal preserves every output guard");
    };
    auto bad=b;bad.plan.matrices[0].packed_bytes++;refusal(bad,s,dx.ptr,dy.ptr);
    bad=b;bad.plan.matrices[0].window=14;refusal(bad,s,dx.ptr,dy.ptr);
    bad=b;bad.partial++;refusal(bad,s,dx.ptr,dy.ptr);
    auto ss=s;ss.routes[0].local_expert=experts;refusal(b,ss,dx.ptr,dy.ptr);
    refusal(b,s,dy.ptr,dy.ptr);
    refusal(b,s,dx.ptr,dy.ptr+dy.count-1);
    ss=s;ss.tokens++;refusal(b,ss,dx.ptr,dy.ptr);
    // The real HIP capture state must refuse, regardless of Features.capture.
    hipStream_t capture_stream;HIP(hipStreamCreate(&capture_stream));Bound capture_bound{};
    HIP(bind(p,arena.ptr,arena.count,capture_stream,capture_bound));HIP(hipStreamSynchronize(capture_stream));
    dy.put(guards);HIP(hipStreamBeginCapture(capture_stream,hipStreamCaptureModeThreadLocal));
    auto captured=run(capture_bound,s,dx.ptr,dy.ptr,OperatorMode::fused_activation_transform,Compute::wave64_gemv);
    check(captured==hipErrorStreamCaptureUnsupported,"actual capture refusal");
    hipGraph_t graph=nullptr;HIP(hipStreamEndCapture(capture_stream,&graph));if(graph)HIP(hipGraphDestroy(graph));
    HIP(hipStreamDestroy(capture_stream));check(dy.get()==guards,"capture refusal preserves guards");
    if(benchmark){
        hipEvent_t start,stop;HIP(hipEventCreate(&start));HIP(hipEventCreate(&stop));
        std::vector<float> elapsed;
        for(unsigned rep=0;rep<7;++rep){HIP(hipEventRecord(start));
            for(unsigned i=0;i<20;++i)HIP(run(b,s,dx.ptr,dy.ptr,OperatorMode::fused_activation_transform,use_mfma?Compute::mfma_prefill:Compute::wave64_gemv));
            HIP(hipEventRecord(stop));HIP(hipEventSynchronize(stop));float ms=0;HIP(hipEventElapsedTime(&ms,start,stop));elapsed.push_back(ms/20);}
        HIP(hipEventDestroy(start));HIP(hipEventDestroy(stop));
        std::cout<<"{\"proposition\":\"routing_microbenchmark\",\"category\":\"operator_latency_observation\",\"units\":\"ms\",\"direction\":\"lower\",\"routing\":\""<<(routing==0?"concentrated":routing==1?"spread":"random")<<"\",\"policy\":\""<<(policy==Policy::unified?"unified":"grouped")<<"\",\"reduction\":\""<<(reduction==Reduction::deterministic?"deterministic":"atomic")<<"\",\"compute\":\""<<(use_mfma?"mfma":"gemv")<<"\",\"tokens\":"<<tokens<<",\"topk\":"<<topk<<",\"inputs\":"<<inputs<<",\"outputs\":"<<outputs<<",\"scratch_bytes\":"<<p.arena_bytes<<",\"route_histogram\":[";
        for(unsigned i=0;i<histogram.size();++i)std::cout<<(i?",":"")<<histogram[i];std::cout<<"],\"raw_vector\":[";
        for(unsigned i=0;i<elapsed.size();++i)std::cout<<(i?",":"")<<elapsed[i];std::cout<<"]}\n";
    }
}
void sushi_parity_suite(){
    // Multi-seed (PARITY_SEEDS >= 4) fractional-rate, w12/w14/w16, WIN=16/32/64 MFMA parity,
    // outlier finiteness check, and mandatory Exl3Mutation::{window,codeword} negative controls.
    struct Case { unsigned n_hw; Codebook cb; unsigned win; unsigned tokens; };
    std::vector<Case> cases={
        {40, Codebook::mcg, 12, 32},
        {42, Codebook::mcg, 14, 48},
        {44, Codebook::mul1, 16, 16},
        {48, Codebook::mcg, 14, 32},
    };
    for(const auto& tc:cases){
        for(unsigned seed_i=0;seed_i<Exl3GemmParity::PARITY_SEEDS;++seed_i){
            std::mt19937 rng(4000+tc.n_hw*31+tc.win*7+seed_i*17);
            Config c{};c.tokens=tc.tokens;c.topk=1;c.routes=tc.tokens;c.experts=1;c.global_experts=1;
            c.inputs=128;c.outputs=128;c.padded_inputs=128;c.padded_outputs=128;
            c.prefill_rows=tc.tokens;c.scheduler_slices=1;c.policy=Policy::grouped;
            Matrix m{};m.inputs=128;m.outputs=128;m.padded_inputs=128;m.padded_outputs=128;
            m.rate_x2=0;m.n_halfwords=uint16_t(tc.n_hw);m.window=uint8_t(tc.win);m.out_scales=out_scales_none;
            m.codebook=tc.cb;m.transform=Transform::none;m.identity=identity();m.global_expert=0;
            HostMatrix hm{};
            hm.words.resize(size_t(8)*8*(tc.n_hw/2));
            for(auto& w:hm.words)w=rng();
            Device<uint32_t> dwords(hm.words);
            m.packed=dwords.ptr;m.packed_bytes=hm.words.size()*4;
            materialize(hm,m);
            std::vector<Matrix> mats{m};std::vector<HostMatrix> hosts{hm};
            std::vector<Route> routes(tc.tokens);for(unsigned t=0;t<tc.tokens;++t)routes[t]={t,0,0,1.f};
            std::vector<float> x(size_t(tc.tokens)*128);
            for(auto& v:x)v=hround(float(int(rng()%2001)-1000)/1000.f);
            auto p=plan(c,&m);auto s=schedule(p,routes.data(),tc.tokens,1,1);
            Device<uint8_t> arena(p.arena_bytes);Device<float> dx(x),dy(size_t(tc.tokens)*128);Bound b{};
            HIP(bind(p,arena.ptr,arena.count,nullptr,b));
            // Wave64 GEMV exact
            HIP(run(b,s,dx.ptr,dy.ptr,OperatorMode::fused_activation_transform,Compute::wave64_gemv));
            compare(dy.get(),reference(c,mats,hosts,routes,x,OperatorMode::fused_activation_transform),0.f,0.f,"sushi synthetic wave64_gemv exact");
            // MFMA prefill Exl3GemmParity
            HIP(run(b,s,dx.ptr,dy.ptr,OperatorMode::fused_activation_transform,Compute::mfma_prefill));
            auto mfma_got=dy.get();
            auto st=evaluate_operator_parity(c,mats,hosts,routes,x,OperatorMode::fused_activation_transform,mfma_got);
            assert_parity_pass(st,"sushi synthetic mfma_prefill");
            if(seed_i==0){
                // Negative control 1: Exl3Mutation::window (16->15, or non-16->16 incl. w12 vs w16).
                auto st_win=evaluate_operator_parity(c,mats,hosts,routes,x,OperatorMode::fused_activation_transform,mfma_got,Exl3Mutation::window);
                check(st_win.verdict()!=Exl3GemmParityFail::none,"Exl3Mutation::window must fail parity");
                if(tc.win==16u){
                    auto st_w12=evaluate_operator_parity(c,mats,hosts,routes,x,OperatorMode::fused_activation_transform,mfma_got,Exl3Mutation::window,12u);
                    check(st_w12.verdict()!=Exl3GemmParityFail::none,"Exl3Mutation::window w12 vs w16 must fail parity");
                }
                // Negative control 2: Exl3Mutation::codeword (words[0] ^= 0x40u).
                auto st_cw=evaluate_operator_parity(c,mats,hosts,routes,x,OperatorMode::fused_activation_transform,mfma_got,Exl3Mutation::codeword);
                check(st_cw.verdict()!=Exl3GemmParityFail::none,"Exl3Mutation::codeword must fail parity");
                // Outlier finiteness check (products in 1e4..1e5 summand range).
                std::vector<float> x_out=x;
                for(auto& v:x_out)v=hround(v*256.f);
                dx.put(x_out);
                HIP(run(b,s,dx.ptr,dy.ptr,OperatorMode::fused_activation_transform,Compute::mfma_prefill));
                auto out_got=dy.get();
                auto st_out=evaluate_operator_parity(c,mats,hosts,routes,x_out,OperatorMode::fused_activation_transform,out_got);
                check(st_out.finite,"mfma outlier finiteness");
                assert_parity_pass(st_out,"mfma outlier Exl3GemmParity");
            }
        }
    }
    std::cout<<"{\"proposition\":\"sushi_multiseed_parity_and_mutations\",\"seeds\":"<<Exl3GemmParity::PARITY_SEEDS<<",\"rms_factor\":"<<Exl3GemmParity::RMS_FACTOR<<",\"mutations\":[\"window\",\"codeword\"],\"outlier_finite\":true,\"status\":\"pass\"}\n";
}

// Minimal strict JSON/safetensors reader for standalone 128x128 MIT fixtures.
struct SfTensor {
    std::string dtype;
    std::vector<size_t> shape;
    size_t start=0, end=0;
};
struct SfFixture {
    std::map<std::string,std::string> metadata;
    std::map<std::string,SfTensor> tensors;
    std::vector<uint8_t> data;
};
namespace sf_json {
struct Parser {
    const std::string& s; size_t p=0;
    void ws(){while(p<s.size()&&std::isspace(static_cast<unsigned char>(s[p])))++p;}
    char peek(){ws();if(p>=s.size())throw std::runtime_error("unexpected JSON EOF");return s[p];}
    void expect(char ch){if(peek()!=ch)throw std::runtime_error(std::string("expected JSON '")+ch+"'");++p;}
    std::string str(){
        expect('"');std::string out;
        while(p<s.size()&&s[p]!='"'){
            if(s[p]=='\\'){++p;if(p>=s.size())throw std::runtime_error("bad JSON escape");out.push_back(s[p++]);}
            else out.push_back(s[p++]);
        }
        expect('"');return out;
    }
    size_t uint_val(){
        ws();size_t start=p;
        while(p<s.size()&&std::isdigit(static_cast<unsigned char>(s[p])))++p;
        if(p==start)throw std::runtime_error("expected JSON unsigned integer");
        return std::stoull(s.substr(start,p-start));
    }
    void skip_value(){
        char c=peek();
        if(c=='"'){str();}
        else if(c=='{'){
            expect('{');if(peek()!='}'){for(;;){str();expect(':');skip_value();if(peek()==','){expect(',');continue;}break;}}expect('}');
        }else if(c=='['){
            expect('[');if(peek()!=']'){for(;;){skip_value();if(peek()==','){expect(',');continue;}break;}}expect(']');
        }else{
            while(p<s.size()&&s[p]!=','&&s[p]!='}'&&s[p]!=']'&&!std::isspace(static_cast<unsigned char>(s[p])))++p;
        }
    }
};
} // namespace sf_json

SfFixture load_safetensors(const std::string& path){
    std::ifstream in(path,std::ios::binary);
    if(!in)throw std::runtime_error("cannot open safetensors fixture: "+path);
    std::vector<uint8_t> raw((std::istreambuf_iterator<char>(in)),std::istreambuf_iterator<char>());
    check(raw.size()>=8,"safetensors file too short");
    uint64_t hlen=0;std::memcpy(&hlen,raw.data(),8);
    check(hlen>0 && 8+hlen<=raw.size(),"safetensors header length out of bounds");
    std::string header(reinterpret_cast<const char*>(raw.data()+8),size_t(hlen));
    SfFixture fx{};
    fx.data.assign(raw.begin()+8+size_t(hlen),raw.end());
    sf_json::Parser jp{header,0};
    jp.expect('{');
    if(jp.peek()!='}'){
        for(;;){
            std::string key=jp.str();jp.expect(':');
            if(key=="__metadata__"){
                jp.expect('{');
                if(jp.peek()!='}'){
                    for(;;){
                        std::string mk=jp.str();jp.expect(':');
                        std::string mv=jp.str();
                        fx.metadata[mk]=mv;
                        if(jp.peek()==','){jp.expect(',');continue;}
                        break;
                    }
                }
                jp.expect('}');
            }else{
                SfTensor t{};
                jp.expect('{');
                if(jp.peek()!='}'){
                    for(;;){
                        std::string fk=jp.str();jp.expect(':');
                        if(fk=="dtype")t.dtype=jp.str();
                        else if(fk=="shape"){
                            jp.expect('[');
                            if(jp.peek()!=']'){for(;;){t.shape.push_back(jp.uint_val());if(jp.peek()==','){jp.expect(',');continue;}break;}}
                            jp.expect(']');
                        }else if(fk=="data_offsets"){
                            jp.expect('[');t.start=jp.uint_val();jp.expect(',');t.end=jp.uint_val();jp.expect(']');
                        }else jp.skip_value();
                        if(jp.peek()==','){jp.expect(',');continue;}
                        break;
                    }
                }
                jp.expect('}');
                check(t.start<=t.end && t.end<=fx.data.size(),"safetensors tensor slice in bounds");
                fx.tensors[key]=t;
            }
            if(jp.peek()==','){jp.expect(',');continue;}
            break;
        }
    }
    jp.expect('}');
    return fx;
}
Codebook parse_codebook_arg(const std::string& s){
    if(s=="mcg"||s=="1")return Codebook::mcg;
    if(s=="mul1"||s=="2")return Codebook::mul1;
    throw std::runtime_error("unsupported codebook arg: "+s);
}
void safetensors_fixture_case(const std::string& path,unsigned n_hw,const std::string& cb_arg,unsigned win,bool host_only=false){
    parity_verdict_unit_tests();
    check(valid_n_halfwords(uint16_t(n_hw)),"safetensors N_HW admitted");
    check(valid_window(uint8_t(win)),"safetensors WIN admitted");
    Codebook cb=parse_codebook_arg(cb_arg);
    const char* cb_name=(cb==Codebook::mcg)?"mcg":"mul1";
    auto fx=load_safetensors(path);
    // Fail-closed shard stamp check when __metadata__ is present.
    if(fx.metadata.count("codebook"))check(fx.metadata["codebook"]==cb_name,"safetensors __metadata__.codebook stamp match");
    if(fx.metadata.count("window"))check(unsigned(std::stoul(fx.metadata["window"]))==win,"safetensors __metadata__.window stamp match");
    auto require_tensor=[&](const std::string& name,const std::string& dtype,const std::vector<size_t>& shape)->const SfTensor&{
        auto it=fx.tensors.find(name);check(it!=fx.tensors.end(),"missing tensor "+name);
        check(it->second.dtype==dtype,"tensor dtype "+name);
        check(it->second.shape==shape,"tensor shape "+name);
        return it->second;
    };
    const auto& t_trellis=require_tensor("trellis","U16",{8,8,n_hw});
    const auto& t_suh=require_tensor("suh","F16",{128});
    const auto& t_svh=require_tensor("svh","F16",{128});
    const auto& t_inner=require_tensor("inner","F16",{128,128});
    const auto& t_public=require_tensor("public","F16",{128,128});
    auto read_f16=[&](const SfTensor& t)->std::vector<float>{
        size_t cnt=(t.end-t.start)/2;std::vector<float> v(cnt);
        for(size_t i=0;i<cnt;++i){uint16_t u=0;std::memcpy(&u,fx.data.data()+t.start+i*2,2);v[i]=hbits(u);check(std::isfinite(v[i]),"fixture finite f16");}
        return v;
    };
    HostMatrix hm{};
    size_t n_words=(t_trellis.end-t_trellis.start)/4;
    check(n_words==size_t(64)*(n_hw/2),"trellis word count");
    hm.words.resize(n_words);
    std::memcpy(hm.words.data(),fx.data.data()+t_trellis.start,n_words*4);
    hm.suh=read_f16(t_suh);
    hm.svh=read_f16(t_svh);
    auto fixture_inner=read_f16(t_inner);
    auto fixture_public=read_f16(t_public);
    // Host inner decode must match fixture inner bit-for-bit exact.
    std::vector<float> host_inner(128*128), mut_win_inner(128*128);
    unsigned mwin=mutated_window(win);
    for(unsigned i=0;i<128;++i)for(unsigned o=0;o<128;++o){
        const uint32_t* tile=hm.words.data()+(size_t(i/16)*8+o/16)*(n_hw/2);
        host_inner[i*128+o]=oracle_cb(oracle_state_n(tile,n_hw,i%16,o%16,win),cb);
        mut_win_inner[i*128+o]=oracle_cb(oracle_state_n(tile,n_hw,i%16,o%16,mwin),cb);
    }
    compare(host_inner,fixture_inner,0.f,0.f,"host oracle inner vs safetensors fixture inner");
    check(mut_win_inner!=fixture_inner,"mutated window decodes different inner matrix");
    // Host public reconstruction (Sushi FP32 H128->suh->H128->svh->F16) must match fixture public exact.
    std::vector<float> tmp_pub(128*128), host_public(128*128);
    for(unsigned r=0;r<128;++r)for(unsigned c=0;c<128;++c){
        float sum=0.f;for(unsigned j=0;j<128;++j)sum+=sign(r,j)*HAD_SCALE_F32*host_inner[j*128+c];
        tmp_pub[r*128+c]=sum*hm.suh[r];
    }
    for(unsigned r=0;r<128;++r)for(unsigned c=0;c<128;++c){
        float sum=0.f;for(unsigned j=0;j<128;++j)sum+=tmp_pub[r*128+j]*sign(j,c)*HAD_SCALE_F32;
        host_public[r*128+c]=hround(sum*hm.svh[c]);
    }
    compare(host_public,fixture_public,0.f,0.f,"host public reconstruction vs safetensors fixture public");
    if(host_only){
        std::cout<<"{\"proposition\":\"host_safetensors_fixture\",\"path\":\""<<path<<"\",\"n_hw\":"<<n_hw
                 <<",\"codebook\":\""<<cb_name<<"\",\"window\":"<<win<<",\"inner_exact\":true,\"public_exact\":true,\"window_mutation_distinct\":true,\"gpu_executed\":false,\"status\":\"pass\"}\n";
        return;
    }
    // GPU verification: exact tile decode, multi-seed exact wave64_gemv, Exl3GemmParity MFMA,
    // outlier finiteness, and mandatory Exl3Mutation::{window,codeword} negative controls.
    Device<uint32_t> dwords(hm.words);
    Device<float> dsuh(hm.suh), dsvh(hm.svh);
    // 1. Direct GPU state_at_n + decode check across all 64 tiles (16,384 weights).
    {
        Device<uint16_t> dst(128*128);Device<float> dval(128*128);
        HIP(probe_states_n(dwords.ptr,n_hw,cb,win,128*128,dst.ptr,dval.ptr,nullptr));
        auto gv=dval.get();
        std::vector<float> gpu_inner(128*128);
        for(unsigned tile_idx=0;tile_idx<64;++tile_idx){
            unsigned tk=tile_idx/8, tn=tile_idx%8;
            for(unsigned r=0;r<16;++r)for(unsigned c=0;c<16;++c)
                gpu_inner[(tk*16+r)*128+(tn*16+c)]=gv[tile_idx*256+r*16+c];
        }
        compare(gpu_inner,fixture_inner,0.f,0.f,"GPU state_at_n + u24 decode vs safetensors inner");
    }
    unsigned T=32; // exercises mfma_tiled<32>
    Config c{};c.tokens=T;c.topk=1;c.routes=T;c.experts=1;c.global_experts=1;
    c.inputs=128;c.outputs=128;c.padded_inputs=128;c.padded_outputs=128;
    c.prefill_rows=T;c.scheduler_slices=1;c.policy=Policy::grouped;
    std::vector<Route> routes(T);for(unsigned t=0;t<T;++t)routes[t]={t,0,0,1.f};
    double worst_kmax=0.0, worst_rms_ratio=0.0;
    for(bool transformed:{false,true}){
        Matrix m{};m.inputs=128;m.outputs=128;m.padded_inputs=128;m.padded_outputs=128;
        m.rate_x2=0;m.n_halfwords=uint16_t(n_hw);m.window=uint8_t(win);
        m.out_scales=transformed?out_scales_svh:out_scales_none;
        m.codebook=cb;m.transform=transformed?Transform::canonical_weight_h128_v1:Transform::none;
        m.packed=dwords.ptr;m.packed_bytes=hm.words.size()*4;
        m.suh=dsuh.ptr;m.svh=dsvh.ptr;m.identity=identity();m.global_expert=0;
        materialize(hm,m);
        std::vector<Matrix> mats{m};std::vector<HostMatrix> hosts{hm};
        auto p=plan(c,&m);auto sched=schedule(p,routes.data(),T,1,1);
        Device<uint8_t> arena(p.arena_bytes);Device<float> dx(size_t(T)*128),dy(size_t(T)*128);Bound b{};
        HIP(bind(p,arena.ptr,arena.count,nullptr,b));
        for(unsigned seed_i=0;seed_i<Exl3GemmParity::PARITY_SEEDS;++seed_i){
            std::mt19937 rng(7000+n_hw*13+win*5+seed_i*31+(transformed?997:0));
            std::vector<float> x(size_t(T)*128);
            for(auto& v:x)v=hround(float(int(rng()%2001)-1000)/1000.f);
            dx.put(x);
            HIP(run(b,sched,dx.ptr,dy.ptr,OperatorMode::fused_activation_transform,Compute::wave64_gemv));
            compare(dy.get(),reference(c,mats,hosts,routes,x,OperatorMode::fused_activation_transform),0.f,0.f,"safetensors wave64_gemv exact");
            HIP(run(b,sched,dx.ptr,dy.ptr,OperatorMode::fused_activation_transform,Compute::mfma_prefill));
            auto mfma_got=dy.get();
            auto st=evaluate_operator_parity(c,mats,hosts,routes,x,OperatorMode::fused_activation_transform,mfma_got);
            assert_parity_pass(st,"safetensors mfma_prefill");
            worst_kmax=std::max(worst_kmax,st.kern_max);
            if(st.rms_comp>0.0)worst_rms_ratio=std::max(worst_rms_ratio,st.rms_kern/st.rms_comp);
            if(!transformed && seed_i==0){
                // Negative mutation 1: window (16->15, or non-16->16 incl. w12 vs w16).
                auto st_win=evaluate_operator_parity(c,mats,hosts,routes,x,OperatorMode::fused_activation_transform,mfma_got,Exl3Mutation::window);
                check(st_win.verdict()!=Exl3GemmParityFail::none,"safetensors Exl3Mutation::window must fail parity");
                if(win==16u){
                    auto st_w12=evaluate_operator_parity(c,mats,hosts,routes,x,OperatorMode::fused_activation_transform,mfma_got,Exl3Mutation::window,12u);
                    check(st_w12.verdict()!=Exl3GemmParityFail::none,"safetensors w12 vs w16 must fail parity");
                }
                // Negative mutation 2: codeword (words[0] ^= 0x40u).
                auto st_cw=evaluate_operator_parity(c,mats,hosts,routes,x,OperatorMode::fused_activation_transform,mfma_got,Exl3Mutation::codeword);
                check(st_cw.verdict()!=Exl3GemmParityFail::none,"safetensors Exl3Mutation::codeword must fail parity");
                // Outlier finiteness check on MFMA.
                std::vector<float> x_out=x;
                for(auto& v:x_out)v=hround(v*256.f);
                dx.put(x_out);
                HIP(run(b,sched,dx.ptr,dy.ptr,OperatorMode::fused_activation_transform,Compute::mfma_prefill));
                auto out_got=dy.get();
                auto st_out=evaluate_operator_parity(c,mats,hosts,routes,x_out,OperatorMode::fused_activation_transform,out_got);
                check(st_out.finite,"safetensors mfma outlier finiteness");
                assert_parity_pass(st_out,"safetensors mfma outlier parity");
            }
        }
    }
    std::cout<<"{\"proposition\":\"safetensors_fixture_parity\",\"path\":\""<<path<<"\",\"n_hw\":"<<n_hw
             <<",\"codebook\":\""<<cb_name<<"\",\"window\":"<<win<<",\"seeds\":"<<Exl3GemmParity::PARITY_SEEDS
             <<",\"inner_exact\":true,\"gemv_exact\":true,\"mfma_worst_kern_max\":"<<worst_kmax
             <<",\"mfma_worst_rms_ratio\":"<<worst_rms_ratio
             <<",\"mutation_window_rejected\":true,\"mutation_codeword_rejected\":true,\"outlier_finite\":true,\"status\":\"pass\"}\n";
}

void fixture_case(const std::string& path,const std::string& expected_digest,const std::string& output_path,bool host_only=false){
    std::ifstream stream(path,std::ios::binary);if(!stream)throw std::runtime_error("missing derived canonical fixture");
    char magic[8],digest[65]{};Identity ids{};uint32_t header[9];stream.read(magic,8);stream.read(digest,64);
    stream.read(ids.model.data(),64);stream.read(ids.source.data(),64);stream.read(ids.role.data(),48);
    std::memcpy(ids.tensor.data(),digest,64);
    check(digest_valid(ids.model)&&digest_valid(ids.source)&&digest_valid(ids.tensor)&&role_valid(ids.role),"fixture source/model/role identity");
    stream.read(reinterpret_cast<char*>(header),sizeof(header));
    check(std::string(magic,8)=="EXL3GPU1"&&std::string(digest)==expected_digest,"canonical fixture digest binding");
    unsigned I=header[0],O=header[1],PI=header[2],PO=header[3],K=header[4],CB=header[5],T=header[6],bias=header[7],words=header[8];
    check(I&&O&&I<=PI&&O<=PO&&PI%128==0&&PO%128==0&&size_t(PI)*PO<=1048576&&K>=1&&K<=8&&(CB==1||CB==2)&&T>0&&T<=64&&bias<=1&&words==size_t(PI)*PO*K/32,"fixture header capacity");
    auto read=[&](auto& v){stream.read(reinterpret_cast<char*>(v.data()),v.size()*sizeof(v[0]));if(!stream)throw std::runtime_error("truncated fixture");};
    HostMatrix h;h.words.resize(words);h.suh.resize(PI);h.svh.resize(PO);if(bias)h.bias.resize(O);
    read(h.words);read(h.suh);read(h.svh);read(h.bias);std::vector<float>x(size_t(T)*I),golden(size_t(T)*O);read(x);read(golden);
    check(stream.peek()==std::char_traits<char>::eof(),"fixture trailing data refusal");
    for(const auto* values:{&h.suh,&h.svh,&h.bias,&x,&golden})for(float value:*values)check(std::isfinite(value),"fixture finite values");
    Matrix m;
    m.inputs=I;m.outputs=O;m.padded_inputs=PI;m.padded_outputs=PO;m.rate_x2=2*K;m.n_halfwords=16*K;m.window=16;m.out_scales=out_scales_svh;
    m.codebook=Codebook(CB);m.transform=Transform::canonical_weight_h128_v1;m.packed_bytes=words*4;m.identity=ids;
    std::copy(expected_digest.begin(),expected_digest.end(),m.identity.tensor.begin());
    Config c;c.tokens=T;c.topk=1;c.routes=T;c.experts=1;c.global_experts=1;c.inputs=I;c.outputs=O;c.padded_inputs=PI;c.padded_outputs=PO;
    c.prefill_rows=T;c.scheduler_slices=1;c.materialized_reference=true;
    materialize(h,m);std::vector<Matrix> matrices{m};std::vector<HostMatrix> hosts{h};
    std::vector<Route> routes(T);for(unsigned t=0;t<T;++t)routes[t]={t,0,0,1.f};
    auto cpu=reference(c,matrices,hosts,routes,x,OperatorMode::materialized_weight_fp32_fma_v1);
    compare(cpu,golden,0,0,"independent C++ vs canonical full operator fixture");
    if(host_only){std::cout<<"{\"proposition\":\"host_canonical_fixture_materialized_weight_fp32_fma_v1\",\"artifact_sha256\":\""<<digest<<"\",\"status\":\"pass\",\"gpu_executed\":false}\n";return;}
    Device<uint32_t> packed(h.words);Device<float> suh(h.suh),svh(h.svh);std::unique_ptr<Device<float>> dbias;
    m.packed=packed.ptr;m.suh=suh.ptr;m.svh=svh.ptr;if(bias){dbias.reset(new Device<float>(h.bias));m.bias=dbias->ptr;}
    auto p=plan(c,&m);auto sched=schedule(p,routes.data(),T,1,1);Device<uint8_t> arena(p.arena_bytes);Device<float> dx(x),dy(size_t(T)*O);Bound b;
    HIP(bind(p,arena.ptr,arena.count,nullptr,b));
    for(auto compute:{Compute::wave64_gemv,Compute::mfma_prefill}){
        HIP(run(b,sched,dx.ptr,dy.ptr,OperatorMode::materialized_weight_fp32_fma_v1,compute));auto got=dy.get();
        auto name=compute==Compute::wave64_gemv?"gemv":"mfma";
        if(compute==Compute::wave64_gemv){
            compare(got,golden,0.f,0.f,"canonical GPU wave64_gemv fixture exact");
            std::cout<<"{\"proposition\":\"materialized_weight_fp32_fma_v1\",\"fixture_sha256\":\""<<digest<<"\",\"codebook\":"<<CB<<",\"K\":"<<K<<",\"compute\":\""<<name<<"\",\"exact\":true,\"status\":\"pass\"}\n";
        }else{
            auto st=evaluate_operator_parity(c,matrices,hosts,routes,x,OperatorMode::materialized_weight_fp32_fma_v1,got);
            assert_parity_pass(st,"canonical GPU mfma_prefill fixture");
            auto st_win=evaluate_operator_parity(c,matrices,hosts,routes,x,OperatorMode::materialized_weight_fp32_fma_v1,got,Exl3Mutation::window);
            check(st_win.verdict()!=Exl3GemmParityFail::none,"canonical fixture Exl3Mutation::window must fail parity");
            auto st_cw=evaluate_operator_parity(c,matrices,hosts,routes,x,OperatorMode::materialized_weight_fp32_fma_v1,got,Exl3Mutation::codeword);
            check(st_cw.verdict()!=Exl3GemmParityFail::none,"canonical fixture Exl3Mutation::codeword must fail parity");
            std::cout<<"{\"proposition\":\"materialized_weight_fp32_fma_v1\",\"fixture_sha256\":\""<<digest<<"\",\"codebook\":"<<CB<<",\"K\":"<<K<<",\"compute\":\""<<name<<"\",\"kern_max\":"<<st.kern_max<<",\"ceiling\":"<<st.ceiling<<",\"rms_kern\":"<<st.rms_kern<<",\"rms_comp\":"<<st.rms_comp<<",\"mutations_rejected\":true,\"status\":\"pass\"}\n";
        }
        std::ofstream out(output_path+"."+name+".f32",std::ios::binary);out.write(reinterpret_cast<char*>(got.data()),got.size()*4);if(!out)throw std::runtime_error("cannot persist full output");
    }
    HIP(run(b,sched,dx.ptr,dy.ptr,OperatorMode::fused_activation_transform,Compute::wave64_gemv));auto fused=dy.get();
    auto cpu_fused=reference(c,matrices,hosts,routes,x,OperatorMode::fused_activation_transform);compare(fused,cpu_fused,0,0,"native packed fused full operator");
    HIP(run(b,sched,dx.ptr,dy.ptr,OperatorMode::fused_activation_transform,Compute::mfma_prefill));auto fused_mfma=dy.get();
    auto st_fused=evaluate_operator_parity(c,matrices,hosts,routes,x,OperatorMode::fused_activation_transform,fused_mfma);
    assert_parity_pass(st_fused,"canonical GPU fused mfma_prefill fixture");
    float error=0;for(unsigned i=0;i<fused.size();++i)error=std::max(error,std::fabs(fused[i]-golden[i]));
    std::ofstream out(output_path+".fused.f32",std::ios::binary);out.write(reinterpret_cast<char*>(fused.data()),fused.size()*4);if(!out)throw std::runtime_error("cannot persist fused output");
    std::cout<<"{\"proposition\":\"fused_activation_transform\",\"fixture_sha256\":\""<<digest<<"\",\"status\":\"pass_against_fused_reference\",\"materialized_max_abs_difference\":"<<error<<",\"mfma_fused_kern_max\":"<<st_fused.kern_max<<"}\n";
}
void require_claim(){
    const char* fd_text=std::getenv("EXL3_PHYSICAL_CLAIM_FD");
    if(!fd_text)throw std::runtime_error("launch through claimed_run.py; no inherited physical claim");
    int fd=std::stoi(fd_text);struct stat inherited{},canonical{};
    const char* root=std::getenv("ORCHESTRATOR_TMP_DIR");
    if(!root)root=std::getenv("ORCHESTRATOR_PATHS_TMP_DIR");
    std::string path=std::string(root?root:"/mnt/raid0/llm/tmp")+"/gpu_device.mi210_0.lock";
    int other=open(path.c_str(),O_RDWR|O_CLOEXEC);
    if(other<0||fstat(fd,&inherited)||fstat(other,&canonical)||inherited.st_dev!=canonical.st_dev||inherited.st_ino!=canonical.st_ino)
        throw std::runtime_error("claim descriptor does not identify provider lock");
    int result=flock(other,LOCK_EX|LOCK_NB);int error=errno;
    if(result==0){flock(other,LOCK_UN);close(other);throw std::runtime_error("physical claim is not held");}
    close(other);if(error!=EWOULDBLOCK&&error!=EAGAIN)throw std::runtime_error("cannot verify claim exclusion");
}
int main(int argc,char** argv){try{
    if(argc==4&&std::string(argv[1])=="--host-fixture"){fixture_case(argv[2],argv[3],"",true);return 0;}
    if(argc==6&&std::string(argv[1])=="--host-safetensors-fixture"){
        safetensors_fixture_case(argv[2],unsigned(std::stoul(argv[3])),argv[4],unsigned(std::stoul(argv[5])),true);
        return 0;
    }
    require_claim();
    int device=0;HIP(hipGetDevice(&device));HIP(device_contract(device));
    hipDeviceProp_t prop{};HIP(hipGetDeviceProperties(&prop,device));
    std::cout<<"{\"device\":\""<<prop.gcnArchName<<"\",\"wavefront\":"<<prop.warpSize<<"}\n";
    if(argc>1 && std::string(argv[1])=="--fixture"){
        if(argc!=5)throw std::runtime_error("--fixture TRANSPORT CANONICAL_DIGEST OUTPUT_PREFIX");
        fixture_case(argv[2],argv[3],argv[4]);
    }else if(argc>1 && std::string(argv[1])=="--safetensors-fixture"){
        if(argc!=6)throw std::runtime_error("--safetensors-fixture PATH N_HW CB WIN");
        safetensors_fixture_case(argv[2],unsigned(std::stoul(argv[3])),argv[4],unsigned(std::stoul(argv[5])),false);
    }else if(argc>1 && std::string(argv[1])=="--microbench"){
        for(auto policy:{Policy::unified,Policy::grouped})for(unsigned routing=0;routing<3;++routing)
            for(bool mfma:{false,true})operator_case(16,4,8,128,128,false,policy,{},Reduction::deterministic,routing,mfma,true,false);
    }else{
        parity_verdict_unit_tests();
        probe_tests();
        sushi_parity_suite();
        for(auto policy:{Policy::unified,Policy::grouped})for(unsigned tokens:{1u,3u,4u,15u,16u,17u})
            for(unsigned routing=0;routing<5;++routing)operator_case(tokens,2,4,31,33,false,policy,{},Reduction::deterministic,routing,false);
        for(bool bc:{false,true})for(bool ext:{false,true})operator_case(4,2,4,15,17,false,Policy::grouped,{bc,ext,false},Reduction::deterministic,1,false);
        for(unsigned experts:{1u,3u,4u,8u,256u})operator_case(4,1,experts,16,16,false,Policy::grouped,{},Reduction::deterministic,1,false);
        for(bool mfma:{false,true})for(unsigned tokens:{1u,15u,16u,17u})
            operator_case(tokens,2,4,127,129,true,Policy::grouped,{},Reduction::deterministic,2,mfma);
        operator_case(16,4,8,32,48,false,Policy::unified,{},Reduction::atomic,2,false);
        operator_case(32,2,8,32,48,false,Policy::grouped,{},Reduction::deterministic,1,false,false,false);
        for(unsigned p=0;p<5;++p)check(total_path_launches[p]>0,"every named policy/fallback launched");
        std::cout<<"{\"proposition\":\"dispatch_named_path_coverage\",\"launch_counts\":{";
        for(unsigned p=0;p<5;++p)std::cout<<(p?",":"")<<"\""<<path_name(Path(p))<<"\":"<<total_path_launches[p];std::cout<<"}}\n";
    }
    HIP(hipDeviceSynchronize());HIP(hipDeviceReset());
    const char* parity_label=(argc>1&&(std::string(argv[1])=="--fixture"||std::string(argv[1])=="--safetensors-fixture"))?"single_fixture_pass":"not_run";
    std::cout<<"{\"proposition\":\"standalone_gfx90a_synthetic_operators\",\"status\":\"pass\",\"assertions\":"<<assertions<<",\"real_fixture_parity\":\""<<parity_label<<"\",\"full_model_inference\":false}\n";
    return 0;
}catch(const std::exception& e){std::cerr<<"FAIL: "<<e.what()<<"\n";return 1;}}
