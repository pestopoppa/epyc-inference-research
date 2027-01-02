from pathlib import Path
import subprocess as sp, re, struct, hashlib, json, collections
root=Path('/mnt/raid0/llm')
lib=root/'kernels/builds/gpu-20270102-1c709ef77b-v15.1/bin/libggml-hip.so.0.16.0'
llvm='/opt/rocm/llvm/bin/llvm-'
out=Path('objects')
out.mkdir(exist_ok=True)
def extract():
    data=lib.read_bytes()
    fat=out/'fatbin'
    sp.run([llvm+'objcopy','--dump-section=.hip_fatbin='+str(fat),lib,'/dev/null'],check=True)
    b=fat.read_bytes()
    end=0
    for i,m in enumerate(re.finditer(b'__CLANG_OFFLOAD_BUNDLE__',b)):
        base=m.start()
        assert base>=end and not any(b[end:base])
        pos=m.end()
        n,=struct.unpack_from('<Q',b,pos)
        pos+=8
        for j in range(n):
            off,size,l=struct.unpack_from('<QQQ',b,pos)
            pos+=24
            target=b[pos:pos+l].decode()
            pos+=l
            end=max(end,base+off+size)
            if not size: continue
            assert 'gfx90a' in target
            obj=b[base+off:base+off+size]
            assert obj.startswith(b'\x7fELF') and len(obj)==size
            p=out/f'{i:03}-{j}'
            if not p.exists() or p.read_bytes()!=obj:
                p.write_bytes(obj)
                for ext in ['.isa','.notes']: p.with_suffix(ext).unlink(missing_ok=True)
            for ext,args in [('.isa',['objdump','-d','--mcpu=gfx90a']),('.notes',['readelf','-n'])]:
                dest=p.with_suffix(ext)
                if not dest.exists():
                    tmp=p.with_suffix('.tmp')
                    with tmp.open('wb') as f: sp.run([llvm+args[0],*args[1:],p],stdout=f,check=True)
                    tmp.rename(dest)
            yield p,base+off
    assert end==len(b) and data.count(b'__CLANG_OFFLOAD_BUNDLE__')==i+1

dot=re.compile(r'^v_dot2c?_f32_f16(?:_\w+)?$')
vg=re.compile(r'\bv(?:(\d+)\b|\[(\d+):(\d+)\])')
def has(s,r):
    return any(int(a)==r if a else int(b)<=r<=int(c) for a,b,c in vg.findall(s))

def operands(op,args,r,producer):
    first,_,rest=args.partition(',')
    dst=op.startswith('v_') or '_load' in op or op.startswith(('ds_read','ds_bpermute','ds_permute','ds_swizzle'))
    writes=dst and has(first,r)
    reads=has(rest if dst else args,r)
    if op==producer:
        # Only src2 (including dot2c's implicit tied accumulator) bypasses.
        reads=has(','.join(rest.split(',')[:2]),r)
    elif writes and op.startswith(('v_dot2c','v_mac_','v_fmac_','v_writelane')):
        reads=True
    return reads,writes

def analyze(body):
    lines=[x for x in body.splitlines() if '//' in x]
    pc={int(x.split('//')[1].split(':')[0],16):i for i,x in enumerate(lines)} if 'branch' in body else {}
    hits=[]
    counts=collections.Counter()
    for i,line in enumerate(lines):
        if 'v_dot2' not in line: continue
        prod,arg=line.strip().split(None,1)
        if not dot.fullmatch(prod): continue
        counts[prod]+=1
        r=int(arg.split(',')[0][1:])
        stack=[(i+1,0,[line.strip()])]
        while stack:
            j,gap,path=stack.pop()
            if gap>=3: continue
            x=lines[j]
            inst,enc=x.split('//',1)
            op,_,args=inst.strip().partition(' ')
            if op.startswith('s_endpgm'): continue
            assert op not in ('s_setpc_b64','s_swappc_b64','s_call_b64','.long','<unknown>'),x
            path=path+[x.strip()]
            read,kill=operands(op,args,r,prod)
            if read:
                kind='DPP' if '_dpp' in op else 'LDS' if op.startswith('ds_') else 'VALU' if op.startswith('v_') else 'VMEM'
                hits.append(dict(vgpr=r,consumer=op,kind=kind,wait_states=gap,snippet=path))
            if kill: continue
            gap+=1+(int(args,0) if op=='s_nop' else 0)
            if gap>=3: continue
            if 'branch' in op:
                addr=int(enc.split(':')[0],16)
                offset=int.from_bytes(bytes.fromhex(enc.split()[1][-4:]),'big',signed=True)
                stack.append((pc[addr+4+4*offset],gap,path))
                if op=='s_branch': continue
            stack.append((j+1,gap,path))
    return counts,hits

def scan():
    kernels=[]
    objects=[]
    for p,offset in extract():
        md={}
        for part in p.with_suffix('.notes').read_text().split('  - .agpr_count:')[1:]:
            m=dict(re.findall(r'^    \.(name|symbol|private_segment_fixed_size|sgpr_count|vgpr_count):\s+(\S+)',part,re.M))
            md[m['name']]=dict(symbol=m['name'],descriptor=m['symbol'],agpr=int(part.split()[0]),sgpr=int(m['sgpr_count']),vgpr=int(m['vgpr_count']),scratch_bytes=int(m['private_segment_fixed_size']))
        isa=p.with_suffix('.isa').read_text()
        assert '<unknown>' not in isa and '.long ' not in isa
        parts=re.split(r'^[0-9a-fA-F]+ <([^>]+)>:\n',isa,flags=re.M)
        missing=set(md)-set(parts[1::2])
        assert not missing,(p,len(missing),next(iter(missing)))
        assert len(md)==p.with_suffix('.notes').read_text().count('    .name:')
        n=0
        for sym,body in zip(parts[1::2],parts[2::2]):
            if 'v_dot2' not in body: continue
            counts,hits=analyze(body)
            if not counts: continue
            n+=sum(counts.values())
            kernels.append(dict(object=p.name,**md[sym],instructions=counts,hazards=hits))
        assert n==isa.count('v_dot2_f32_f16')+isa.count('v_dot2c_f32_f16')
        objects.append(dict(object=p.name,fatbin_offset=offset,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),kernels=len(md),dots=n))
    return objects,kernels

def source_scan():
    roots=sorted(str(p.resolve()) for p in Path('/workspace/repos').iterdir() if p.is_dir())
    pattern=r'v_dot[248]|\bdlops?\b|fdot2|dot2_f32_f16'
    cmd=['rg','--hidden','--no-ignore','-in','--max-columns','500','-g','*.{py,hip,hip.cpp,cpp,h,cu,cuh,hpp,cc,j2,rs,sh,s,S,tmpl,in,jinja,jinja2,cl,c,inc,tpl,hipcc,hiph,asm}']
    for skip in ['.git','.venv*','node_modules','candidate-sandbox']:
        cmd.extend(['-g','!**/'+skip,'-g','!**/'+skip+'/**'])
    res=sp.run(cmd+[pattern,*roots],capture_output=True,text=True)
    assert res.returncode in (0,1),res.stderr
    return dict(roots=roots,command=cmd+[pattern,*roots],matches=res.stdout.splitlines(),
                excluded='Dependencies, .git and candidate-sandbox (inaccessible data sandbox)',
                autokernel_inline_fdot2=0,
                review='gfx90a_asm_surface.py:1400 emits standalone reference .s, v5 overwritten before use. GPU signals fixture and analysis matchers are not HIP generators. llama.cpp common.cuh contains inline asm outside AutoKernel.')

def verify_llvm():
    # Address constants refer only to this ROCm 6.2.0-66 ELF.
    clang=Path('/opt/rocm/llvm/bin/clang-18')
    data=clang.read_bytes()
    def string(addr): return data[addr:data.index(b'\0',addr)].decode()
    feature,_,bit=struct.unpack_from('<QQQ',data,0x7f159e0)
    cpu,_,mask=struct.unpack_from('<QQQ',data,0x7f13540)
    assert string(feature)=='gfx90a-insts' and bit==79 and string(cpu)=='gfx90a' and mask&(1<<15)
    flags={}
    for i in [7721,7733,34935,34961,8262]:
        name=string(0x6cfb660+struct.unpack_from('<I',data,0x6cd5f60+i*4)[0])
        loc=0x6e04560+(0x256f8//4-1-i)*32
        assert struct.unpack_from('<H',data,loc)[0]==i
        bits=struct.unpack_from('<Q',data,loc+24)[0]
        assert bool(bits&(1<<55))==name.startswith('V_DOT')
        flags[name]=hex(bits)
    for addr,b in [(0x10c7508,'f6401e80'),(0x10cb5c0,'b803000000'),(0x10cb2f1,'b803000000'),(0x10cc28d,'b802000000')]:
        assert data[addr:addr+len(b)//2]==bytes.fromhex(b)
    return dict(file=str(clang),sha256=hashlib.sha256(data).hexdigest(),version=Path('/opt/rocm/.info/version').read_text().strip(),
        descriptor_flags=flags,reference='recognizer.txt (host compiler disassembly)',
        evidence=['gfx90a-insts bit 79 -> subtarget +0x294 at 0xcfee7a. PreEmitNoopsCommon 0x10cf626-63f gates checkMAIVALUHazards.',
        '0x10c7508 tests dot flag 55, 0x10c7555 checks register overlap. VALU 0x10cb73b-76c/0x10cb5c0 and memory 0x10cb2e9-31b subtract elapsed states from 3 except same opcode src2.',
        'Generic checkDPPHazards 0x10cc28d uses 2 for VGPR, superseded by 3 for dot to DPP. SMEM cannot directly source a VGPR.'],
        wait_states=dict(DPP=3,VALU=3,v_mov=3,VMEM=3,LDS=3,SMEM=None,same_opcode_accumulator=0),
        method='Each intervening instruction counts one, s_nop N counts N+1. Follow direct branches and fallthrough, stop on definition or 3 states. Static RAW screen only.')

def report(objs,k):
    src=source_scan()
    rules=verify_llvm()
    names=sp.check_output(['c++filt'],input=''.join(x['symbol']+'\n' for x in k),text=True).splitlines()
    for x,name in zip(k,names,strict=True): x['demangled']=name
    hits=[h for x in k for h in x['hazards']]
    summary=dict(code_objects=len(objs),kernel_entries=sum(x['kernels'] for x in objs),
        dot_entries=len(k),distinct_dot_symbols=len(set(x['symbol'] for x in k)),
        instruction_counts=dict(sum((collections.Counter(x['instructions']) for x in k),collections.Counter())),
        dependency_count=len(hits),consumer_counts=collections.Counter(h['consumer'] for h in hits),
        distinct_consumer_sites=len({(x['object'],h['snippet'][-1]) for x in k for h in x['hazards']}),
        gaps=collections.Counter(h['wait_states'] for h in hits))
    for label in ('DPP','non_DPP'):
        summary[label+'_symbols']=sorted({x['symbol'] for x in k for h in x['hazards'] if (h['kind']=='DPP')==(label=='DPP')})
        summary[label+'_count']=len(summary[label+'_symbols'])
    print({a:b for a,b in summary.items() if not a.endswith('_symbols')})
    result=dict(library=str(lib),sha256=hashlib.sha256(lib.read_bytes()).hexdigest(),summary=summary,
                rules=rules,source_scan=src,objects=objs,kernels=k)
    Path('live_v15p1_isa_hazard_scan.json').write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__':
    report(*scan())
