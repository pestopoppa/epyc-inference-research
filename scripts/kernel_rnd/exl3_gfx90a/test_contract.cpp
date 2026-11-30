#include "contract.hpp"
#include <cassert>
#include <iostream>
#include <vector>
#include <string>
using namespace exl3;
unsigned checks=0;
void check(bool b){++checks;if(!b)throw std::runtime_error("contract assertion "+std::to_string(checks));}
template<class F> void refuses(F f){bool refused=false;try{f();}catch(const std::invalid_argument&){refused=true;}check(refused);}
template<class F> void refuses_with(F f,const char* needle){
    bool matched=false;
    try{f();}catch(const std::invalid_argument& e){matched=std::string(e.what()).find(needle)!=std::string::npos;}
    check(matched);
}
Matrix matrix(unsigned e,unsigned rate=8){Matrix m{};m.packed=reinterpret_cast<const uint32_t*>(uintptr_t(4096+e*4096));
    m.inputs=15;m.outputs=17;m.padded_inputs=16;m.padded_outputs=32;m.rate_x2=rate;
    m.packed_bytes=32*rate;m.global_expert=e;
    for(auto* d:{&m.identity.model,&m.identity.source,&m.identity.tensor}){d->fill('a');(*d)[64]=0;}
    std::memcpy(m.identity.role.data(),"gate",5);return m;}
Matrix matrix_n(unsigned e,uint16_t n_hw,uint8_t win=16,Codebook cb=Codebook::mcg,
                const char* role="gate",unsigned in_dim=128,unsigned out_dim=128,
                Transform tf=Transform::none,uint8_t out_scales=out_scales_none){
    Matrix m{};
    m.packed=reinterpret_cast<const uint32_t*>(uintptr_t(0x10000+e*0x10000));
    m.inputs=in_dim;m.outputs=out_dim;m.padded_inputs=in_dim;m.padded_outputs=out_dim;
    m.rate_x2=0;m.n_halfwords=n_hw;m.window=win;m.out_scales=out_scales;
    m.codebook=cb;m.transform=tf;m.global_expert=e;
    m.packed_bytes=size_t(in_dim/16)*(out_dim/16)*2*n_hw;
    if(tf==Transform::canonical_weight_h128_v1 || out_scales==out_scales_svh){
        m.suh=reinterpret_cast<const float*>(uintptr_t(0x200000+e*4096));
        m.svh=reinterpret_cast<const float*>(uintptr_t(0x400000+e*4096));
    }
    for(auto* d:{&m.identity.model,&m.identity.source,&m.identity.tensor}){d->fill('a');(*d)[64]=0;}
    m.identity.role.fill(0);
    std::memcpy(m.identity.role.data(),role,std::strlen(role)+1);
    return m;
}
Config config(unsigned e=4,unsigned t=16){Config c{};c.tokens=t;c.topk=1;c.routes=t;c.experts=e;c.global_experts=e+2;
    c.inputs=15;c.outputs=17;c.padded_inputs=16;c.padded_outputs=32;c.prefill_rows=t;c.scheduler_slices=e;return c;}
int main(){
    unsigned cells=0;
    for(auto policy:{Policy::unified,Policy::grouped})for(bool bc:{false,true})for(bool ext:{false,true})
    for(bool capture:{false,true})for(unsigned tokens:{0u,1u,3u,4u,5u,15u,16u,17u})
    for(unsigned rows:{0u,1u,3u,4u,5u,15u,16u,17u})for(unsigned bucket:{0u,1u,3u,4u,5u}){
        Path want=!rows?Path::empty:policy==Policy::unified?Path::unified:
            !bc||!ext?Path::batched_fallback:tokens<4||rows<4?Path::small_row_fallback:
            bucket<4?Path::single_expert_fallback:Path::grouped;
        if(capture && want!=Path::empty&&want!=Path::unified&&want!=Path::grouped)want=Path::capture_fallback_refused;
        check(capability(8,Codebook::mcg,Layout::native_input_major_v1,policy,{bc,ext,capture},tokens,rows,bucket)==want);++cells;
    }
    // Legacy rate_x2 check (n_halfwords==0): even 2..16 admitted, odd/out-of-range refused.
    for(unsigned rate=0;rate<=18;++rate){auto p=capability(rate,Codebook::mul1,Layout::native_input_major_v1,Policy::unified,{},4,4,4);
        check((p==Path::unsupported_rate)==(rate<2||rate>16||(rate&1)));}
    check(capability(8,Codebook(9),Layout::native_input_major_v1,Policy::unified,{},4,4,4)==Path::unsupported_codebook);
    check(capability(8,Codebook::mcg,Layout(9),Policy::unified,{},4,4,4)==Path::unsupported_layout);

    // Fractional & legacy n_halfwords contract: even in [32, 64] or legacy 16*k (k in 1..8).
    for(uint16_t n_hw=0;n_hw<=144;++n_hw){
        bool want_ok=(n_hw>=32&&n_hw<=64&&(n_hw%2==0))||(n_hw>=16&&n_hw<=128&&(n_hw%16==0));
        auto p=capability(0,Codebook::mcg,Layout::native_input_major_v1,Policy::unified,{},4,4,4,n_hw,16);
        check((p==Path::unified)==want_ok);
        check((p==Path::unsupported_rate)==!want_ok);
    }
    // Consistent vs conflicting (rate_x2, n_halfwords).
    check(capability(6,Codebook::mcg,Layout::native_input_major_v1,Policy::unified,{},4,4,4,48,14)==Path::unified);
    check(capability(5,Codebook::mcg,Layout::native_input_major_v1,Policy::unified,{},4,4,4,40,12)==Path::unified);
    check(capability(8,Codebook::mcg,Layout::native_input_major_v1,Policy::unified,{},4,4,4,48,16)==Path::unsupported_rate);

    // Codeword window contract: [8, 16] admitted, outside rejected with Path::unsupported_window.
    check(std::strcmp(path_name(Path::unsupported_window),"unsupported_window")==0);
    check(!executable(Path::unsupported_window));
    for(unsigned w=0;w<=24;++w){
        auto p=capability(0,Codebook::mcg,Layout::native_input_major_v1,Policy::unified,{},4,4,4,48,uint8_t(w));
        check((p==Path::unsupported_window)==(w<8||w>16));
        check((p==Path::unified)==(w>=8&&w<=16));
    }

    // Existing 256-expert dispatch boundary assertions.
    std::array<Matrix,max_experts> matrices{};for(unsigned i=0;i<max_experts;++i)matrices[i]=matrix(i,2+2*(i%8));
    auto c=config(256,17);c.policy=Policy::grouped;auto p=plan(c,matrices.data());
    std::vector<Route> routes(17);for(unsigned i=0;i<17;++i)routes[i]={i,0,i<16?i:257,1.f};
    auto s=schedule(p,routes.data(),17,1,256);check(s.counts[256]==1);check(s.routes[16].local_expert==-1);
    check(s.counts[255]==0);check(s.paths.size()==256);check(s.counts.size()==257);
    // All-local, all-nonlocal and mixed; routing order remains immutable.
    for(unsigned kind=0;kind<3;++kind){for(unsigned i=0;i<17;++i)routes[i].global_expert=kind==0?i:kind==1?257:(i%2?257:i);
        auto q=schedule(p,routes.data(),17,1,256);check(q.counts[256]==(kind==0?0u:kind==1?17u:8u));}
    refuses([&]{schedule(p,routes.data(),18,1,256);});refuses([&]{schedule(p,routes.data(),17,2,256);});
    refuses([&]{schedule(p,routes.data(),17,1,0);});refuses([&]{schedule(p,routes.data(),17,1,257);});
    routes[0].routing_k=1;refuses([&]{schedule(p,routes.data(),17,1,256);});routes[0].routing_k=0;
    routes[0].global_expert=258;refuses([&]{schedule(p,routes.data(),17,1,256);});routes[0].global_expert=0;
    routes[0].weight=std::numeric_limits<float>::quiet_NaN();refuses([&]{schedule(p,routes.data(),17,1,256);});routes[0].weight=1;
    c.max_arena_bytes=1;refuses([&]{plan(c,matrices.data());});c=config();
    matrices[0].rate_x2=7;refuses([&]{plan(c,matrices.data());});matrices[0]=matrix(0);
    matrices[0].codebook=Codebook(3);refuses([&]{plan(c,matrices.data());});matrices[0]=matrix(0);
    matrices[0].identity.source[0]='?';refuses([&]{plan(c,matrices.data());});matrices[0]=matrix(0);
    matrices[0].global_expert=1;refuses([&]{plan(c,matrices.data());});matrices[0]=matrix(0);
    matrices[0].packed_bytes--;refuses([&]{plan(c,matrices.data());});matrices[0]=matrix(0);
    matrices[0].window=7;refuses_with([&]{plan(c,matrices.data());},"unsupported_window");matrices[0]=matrix(0);
    matrices[0].window=17;refuses_with([&]{plan(c,matrices.data());},"unsupported_window");matrices[0]=matrix(0);
    matrices[0].out_scales=2;refuses_with([&]{plan(c,matrices.data());},"unsupported_out_scales");matrices[0]=matrix(0);
    matrices[0].out_scales=out_scales_svh;matrices[0].svh=nullptr;refuses([&]{plan(c,matrices.data());});matrices[0]=matrix(0);

    // identity_hash sensitivity across all legacy + new fields.
    p=plan(c,matrices.data());auto initial=p.identity;
    p.matrices[0].packed=reinterpret_cast<const uint32_t*>(1234);check(identity_hash(p)!=initial);p=plan(c,matrices.data());
    p.matrices[0].packed_bytes++;check(identity_hash(p)!=initial);p=plan(c,matrices.data());
    p.matrices[0].inputs++;check(identity_hash(p)!=initial);p=plan(c,matrices.data());
    p.matrices[0].bias=reinterpret_cast<const float*>(1234);check(identity_hash(p)!=initial);p=plan(c,matrices.data());
    p.matrices[0].n_halfwords=64;check(identity_hash(p)!=initial);p=plan(c,matrices.data());
    p.matrices[0].window=14;check(identity_hash(p)!=initial);p=plan(c,matrices.data());
    p.matrices[0].out_scales=out_scales_svh;check(identity_hash(p)!=initial);p=plan(c,matrices.data());
    p.partial_offset++;check(identity_hash(p)!=initial);p=plan(c,matrices.data());
    p.config.materialized_reference=true;check(identity_hash(p)!=initial);
    p.config.experts=max_experts+1;check(identity_hash(p)==0);

    // topk <= 32 boundary (Exl3TopKExceedsReduceBank).
    {
        auto ct=config(36,4);ct.topk=32;ct.routes=128;ct.global_experts=36;
        std::vector<Matrix> tm(36);for(unsigned i=0;i<36;++i)tm[i]=matrix(i,8);
        auto pt=plan(ct,tm.data());check(pt.config.topk==32);
        ct.topk=33;ct.routes=132;
        refuses_with([&]{plan(ct,tm.data());},"Exl3TopKExceedsReduceBank");
    }

    // Gate/up rate match (Exl3GateUpRateMismatch): equal gate/up admitted, mismatched refused, down may differ.
    {
        Config cg{};cg.tokens=4;cg.topk=2;cg.routes=8;cg.experts=4;cg.global_experts=4;
        cg.inputs=128;cg.outputs=128;cg.padded_inputs=128;cg.padded_outputs=128;
        cg.prefill_rows=4;cg.scheduler_slices=4;cg.policy=Policy::grouped;
        std::vector<Matrix> mg(4),mu(4),mu_bad(4),md(4),mixed_plan(4);
        for(unsigned e=0;e<4;++e){
            mg[e]=matrix_n(e,48,14,Codebook::mcg,"gate",128,128,Transform::canonical_weight_h128_v1,out_scales_svh);
            mu[e]=matrix_n(e,48,14,Codebook::mcg,"up",128,128,Transform::canonical_weight_h128_v1,out_scales_svh);
            mu_bad[e]=matrix_n(e,40,14,Codebook::mcg,"up",128,128,Transform::canonical_weight_h128_v1,out_scales_svh);
            md[e]=matrix_n(e,42,14,Codebook::mcg,"down",128,128,Transform::canonical_weight_h128_v1,out_scales_svh);
            mixed_plan[e]=matrix_n(e,e<2?48:40,14,Codebook::mcg,e<2?"gate":"up",128,128,Transform::none,out_scales_none);
        }
        auto pg=plan(cg,mg.data()), pu=plan(cg,mu.data()), pu_bad=plan(cg,mu_bad.data()), pd=plan(cg,md.data());
        validate_gate_up_plans(pg,pu,&pd);++checks;
        refuses_with([&]{validate_gate_up_plans(pg,pu_bad,&pd);},"Exl3GateUpRateMismatch");
        refuses_with([&]{validate_gate_up_rate(mg[0],mu_bad[0]);},"Exl3GateUpRateMismatch");
        refuses_with([&]{plan(cg,mixed_plan.data());},"Exl3GateUpRateMismatch");
        // Matching gate/up inside one plan succeeds.
        for(unsigned e=0;e<4;++e)mixed_plan[e]=matrix_n(e,48,14,Codebook::mcg,e<2?"gate":"up",128,128);
        auto pm_ok=plan(cg,mixed_plan.data());check(pm_ok.identity!=0);
    }

    // Grouped dispatch bucketing separates distinct fractional n_halfwords and codeword windows.
    {
        Config cb{};cb.tokens=16;cb.topk=1;cb.routes=16;cb.experts=4;cb.global_experts=4;
        cb.inputs=128;cb.outputs=128;cb.padded_inputs=128;cb.padded_outputs=128;
        cb.prefill_rows=16;cb.scheduler_slices=4;cb.policy=Policy::grouped;
        std::vector<Route> rr(16);for(unsigned i=0;i<16;++i)rr[i]={i,0,i%4,1.f};
        // Same (n_hw=42, mcg, w14) -> all 4 experts share bucket -> Path::grouped.
        std::vector<Matrix> m_same(4);
        for(unsigned e=0;e<4;++e)m_same[e]=matrix_n(e,42,14,Codebook::mcg,"gate",128,128);
        auto ps=schedule(plan(cb,m_same.data()),rr.data(),16,1,4);
        for(unsigned e=0;e<4;++e)check(ps.paths[e]==Path::grouped);
        // Split window (w14 vs w16) -> bucket size 2 < 4 -> single_expert_fallback.
        m_same[2].window=16;m_same[3].window=16;
        auto pw=schedule(plan(cb,m_same.data()),rr.data(),16,1,4);
        for(unsigned e=0;e<4;++e)check(pw.paths[e]==Path::single_expert_fallback);
        // Split fractional n_halfwords (40 vs 44, both rate_x2==0) -> bucket size 2 < 4 -> single_expert_fallback.
        std::vector<Matrix> m_rate(4);
        for(unsigned e=0;e<4;++e)m_rate[e]=matrix_n(e,e<2?40:44,12,Codebook::mcg,"gate",128,128);
        auto pr=schedule(plan(cb,m_rate.data()),rr.data(),16,1,4);
        for(unsigned e=0;e<4;++e)check(pr.paths[e]==Path::single_expert_fallback);
    }

    // Live beamster/Qwen3.8-Flash-Next-Sushi-3bpw contract profile (HF sha ee3d8044ff3e):
    // expert_quant = {format: "exl3", k: 3 (n_halfwords=48), codebook: "mcg", window: 14, out_scales: "svh"}
    // Governance / license gate: Qwen Community License 1.0 (qwen-community-1.0) —
    // permitted for EPYC internal research use only under Clause 2's internal-use carve-out;
    // external/commercial MaaS or AI Work Assistant deployment requires a separate Qwen license,
    // and QUANT-LOOPCHK-AND-GATE-1 remains mandatory before any promotion.
    {
        Config cs{};cs.tokens=8;cs.topk=8;cs.routes=64;cs.experts=8;cs.global_experts=512;
        cs.local_begin=0;cs.inputs=2560;cs.outputs=640;cs.padded_inputs=2560;cs.padded_outputs=640;
        cs.prefill_rows=8;cs.scheduler_slices=8;cs.policy=Policy::grouped;
        std::vector<Matrix> s_gate(8), s_up(8), s_down(8);
        Config cd=cs;cd.inputs=640;cd.outputs=2560;cd.padded_inputs=640;cd.padded_outputs=2560;
        for(unsigned e=0;e<8;++e){
            s_gate[e]=matrix_n(e,48,14,Codebook::mcg,"gate",2560,640,Transform::canonical_weight_h128_v1,out_scales_svh);
            s_up[e]=matrix_n(e,48,14,Codebook::mcg,"up",2560,640,Transform::canonical_weight_h128_v1,out_scales_svh);
            s_down[e]=matrix_n(e,48,14,Codebook::mcg,"down",640,2560,Transform::canonical_weight_h128_v1,out_scales_svh);
        }
        auto pg=plan(cs,s_gate.data()), pu=plan(cs,s_up.data()), pd=plan(cd,s_down.data());
        validate_gate_up_plans(pg,pu,&pd);++checks;
        check(effective_n_halfwords(pg.matrices[0])==48 && pg.matrices[0].window==14 && pg.matrices[0].out_scales==out_scales_svh);
        std::vector<Route> sr(64);
        for(unsigned t=0;t<8;++t)for(unsigned k=0;k<8;++k)sr[t*8+k]={t,k,k,0.125f};
        auto ss=schedule(pg,sr.data(),8,8,8);
        for(unsigned e=0;e<8;++e)check(ss.paths[e]==Path::grouped);
    }

    for(unsigned t:{1u,3u,4u,15u,16u,17u})for(unsigned k:{1u,2u,4u}){
        auto a=config(4,t);a.topk=k;a.routes=t*k;a.policy=Policy::grouped;
        auto pp=plan(a,matrices.data());std::vector<Route> rr(t*k);
        for(unsigned i=0;i<t*k;++i)rr[i]={i/k,i%k,(i/k)%4,0.25f};
        auto qq=schedule(pp,rr.data(),t,k,4);check(qq.size==t*k);
        for(unsigned i=0;i<t*k;++i)check(qq.routes[i].routing_k==i%k);
    }
    std::cout<<"{\"checks\":"<<checks<<",\"truth_table_cells\":"<<cells<<",\"max_experts\":256,\"max_topk\":32,\"sushi_3bpw_w14_profile\":\"pass\",\"status\":\"pass\"}\n";
}
