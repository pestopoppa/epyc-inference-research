import sys,re,numpy as np
sys.path.insert(0,'/mnt/raid0/llm/llama.cpp/gguf-py')
import gguf
from safetensors import safe_open
D='/mnt/raid0/llm/tmp/solospec_27b/'
# ---- LoRA
w=gguf.GGUFWriter(D+'solospec_lora.gguf','qwen35')
w.add_string('general.type','adapter'); w.add_string('adapter.type','lora')
w.add_float32('adapter.lora.alpha',256.0)
s=safe_open(D+'adapter_model.safetensors','np'); n=0
for k in s.keys():
    m=re.match(r'base_model\.model\.model\.layers\.(\d+)\.(self_attn\.o_proj|linear_attn\.out_proj)\.lora_([AB])\.weight',k)
    il,mod,ab=int(m[1]),m[2],m[3].lower()
    base='attn_output' if mod.startswith('self_attn') else 'ssm_out'
    assert (il%4==3)==(base=='attn_output')
    w.add_tensor(f'blk.{il}.{base}.weight.lora_{ab}',s.get_tensor(k).astype(np.float16)); n+=1
w.write_header_to_file();w.write_kv_data_to_file();w.write_tensors_to_file();w.close();print('lora tensors',n)
# ---- LiteTree head (raw F32, original names, arch 'solospec-litetree')
w=gguf.GGUFWriter(D+'litetree_head.gguf','solospec-litetree')
import json;c=json.load(open(D+'litetree/config.json'))
for kk,v in c.items(): w.add_float32(f'solospec-litetree.{kk}',float(v)) if isinstance(v,float) else w.add_uint32(f'solospec-litetree.{kk}',v)
s=safe_open(D+'litetree/head.safetensors','np')
for k in s.keys(): w.add_tensor(k,s.get_tensor(k))
w.write_header_to_file();w.write_kv_data_to_file();w.write_tensors_to_file();w.close();print('head tensors',len(list(s.keys())))
