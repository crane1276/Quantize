import os, time, json
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer
from mixquant import AutoForCausalLM
from mixquant.Cache import MixLibCache
from mixquant.quantize.fp8_quant import quantize_model_fp8
from mixquant.models.fp8_llama_fuser import fuse_fp8_llama_model
from mixquant.modules.fp8_linear import FP8Linear
from mixquant.utils.module import get_named_linears, set_op_by_name

model_path=os.environ['MODEL_PATH']
run_root=os.environ['RUN_ROOT']
int8_out=os.environ['INT8_OUT']
fp8_out=os.environ['FP8_OUT']
act_scales_path=os.environ['ACT_SCALES']
os.makedirs(int8_out, exist_ok=True)
os.makedirs(fp8_out, exist_ok=True)
torch.manual_seed(0)

def collect_act_scales(model, num_samples=48, seq_len=256):
    act_scales={}
    def stat(name, x):
        h=x.shape[-1]
        x=x.view(-1,h).abs().detach()
        m=torch.max(x,dim=0)[0].float().cpu()
        act_scales[name]=torch.max(act_scales[name],m) if name in act_scales else m
    hooks=[]
    for n,m in model.named_modules():
        if isinstance(m, nn.Linear):
            def hook(mod, inp, out, name=n):
                xx=inp[0] if isinstance(inp,tuple) else inp
                stat(name,xx)
            hooks.append(m.register_forward_hook(hook))
    vocab_size=int(getattr(model.config,'vocab_size',32000))
    for _ in range(num_samples):
        ids=torch.randint(0,vocab_size,(1,seq_len),device='cuda')
        with torch.inference_mode():
            _=model(ids)
    for h in hooks: h.remove()
    return act_scales

def apply_fp8_from_map(model, fp_index_map):
    layers = model.model.layers
    for idx, layer in enumerate(layers):
        for name, linear in get_named_linears(layer).items():
            key=f"{idx}.{name}"
            lst=fp_index_map.get(key,[])
            fp_idx=torch.tensor(lst, device=linear.weight.device, dtype=torch.long) if lst else None
            set_op_by_name(layer,name,FP8Linear.from_linear(linear, fp_indices=fp_idx, use_scaled_mm=True))

def _get_vocab_size(model):
    cfg = getattr(model, "config", None)
    if cfg is None and hasattr(model, "model"):
        cfg = getattr(model.model, "config", None)
    return int(getattr(cfg, "vocab_size", 32000))

def bench_decode(model, cache, batch_size=8, seq_len=64, warm=8):
    model.eval(); dev=next(model.parameters()).device
    vocab=_get_vocab_size(model)
    tokens=torch.randint(0,vocab,(1,batch_size*(seq_len+warm+2)),device=dev)
    with torch.inference_mode():
        cache.is_prefill=False
        for i in range(warm):
            b=i*batch_size
            _=model(tokens[:,b:b+batch_size].reshape((batch_size,1)),use_cache=True)
        t=[]
        for i in range(seq_len):
            b=(i+warm)*batch_size
            inp=tokens[:,b:b+batch_size].reshape((batch_size,1))
            torch.cuda.synchronize(); st=time.time()
            _=model(inp,use_cache=True)
            torch.cuda.synchronize(); t.append(time.time()-st)
    med=float(torch.tensor(t).median().item())
    return float(1.0/med*batch_size), med

print('[step] collect act_scales')
tok=AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
base=AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.float16, low_cpu_mem_usage=True, device_map='cuda').eval()
act_scales=collect_act_scales(base)
torch.save(act_scales, act_scales_path)
del base; torch.cuda.empty_cache()
print('[ok] act_scales', act_scales_path, len(act_scales))

print('[step] int8 quant')
mix_model=AutoForCausalLM.from_pretrained(model_path, mix=True, safetensors=True, low_cpu_mem_usage=True, device_map='cpu')
mix_model.quantize_mix(tok, quant_config={'w_bit':8,'version':'MIX'})
mix_model.save_quantized(int8_out)
tok.save_pretrained(int8_out)
print('[ok] int8', int8_out)

print('[step] fp8 quant')
fp_model=AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.float16, low_cpu_mem_usage=True, device_map='cpu')
qcfg, fp_index_map = quantize_model_fp8(fp_model, act_scales_path=act_scales_path, fp_features=256, use_scaled_mm=True)
torch.save(fp_model.state_dict(), os.path.join(fp8_out,'fp8_model.pt'))
fp_model.config.save_pretrained(fp8_out)
tok.save_pretrained(fp8_out)
qcfg['fp_index_map']=fp_index_map
with open(os.path.join(fp8_out,'quant_config_fp8.json'),'w',encoding='utf-8') as f: json.dump(qcfg,f,indent=2)
print('[ok] fp8', fp8_out)

torch.cuda.empty_cache()
print('[step] int8 bench')
cache_i8=MixLibCache(bit=8)
model_i8=AutoForCausalLM.from_quantized(model_path, int8_out, fuse_layers=True, max_new_tokens=64, batch_size=8, safetensors=False, mix=True, cache=cache_i8)
tps_i8, lat_i8 = bench_decode(model_i8, cache_i8)
print('[res] int8', tps_i8, lat_i8)

del model_i8; torch.cuda.empty_cache()
print('[step] fp8 bench')
model_fp8=AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.float16, low_cpu_mem_usage=True, device_map='cpu')
with open(os.path.join(fp8_out,'quant_config_fp8.json'),'r',encoding='utf-8') as f: cfg=json.load(f)
apply_fp8_from_map(model_fp8, cfg.get('fp_index_map',{}))
sd=torch.load(os.path.join(fp8_out,'fp8_model.pt'), map_location='cpu', weights_only=False)
for k in list(sd.keys()):
    if k.endswith('.weight_main_cache'): sd.pop(k,None)
model_fp8.load_state_dict(sd, strict=False)
model_fp8=model_fp8.to('cuda').eval()
cache_fp8=MixLibCache(bit=8)
fuse_fp8_llama_model(model_fp8, cache=cache_fp8, streamlined_rmsnorm=True, ft_mixlib_norm=False)
tps_fp8, lat_fp8 = bench_decode(model_fp8, cache_fp8)
print('[res] fp8', tps_fp8, lat_fp8)

summary={
 'model_path':model_path,'batch_size':8,'seq_len':64,
 'int8_tps':tps_i8,'fp8_tps':tps_fp8,
 'int8_median_s':lat_i8,'fp8_median_s':lat_fp8,
 'int8_vs_fp8_speedup': (tps_i8/tps_fp8 if tps_fp8>0 else None),
 'run_root':run_root
}
with open(os.path.join(run_root,'summary_int8_vs_fp8.json'),'w',encoding='utf-8') as f: json.dump(summary,f,indent=2)
print('[summary]', json.dumps(summary, ensure_ascii=False))
