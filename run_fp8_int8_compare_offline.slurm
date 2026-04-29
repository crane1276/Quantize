#!/usr/bin/env bash
#SBATCH -J mixq_i8_fp8_off
#SBATCH -p long
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH -o /home/liht/Quantize/slurm-%j.out
#SBATCH -e /home/liht/Quantize/slurm-%j.err

set -euo pipefail
source /home/liht/.venvs/mixq/bin/activate
export PYTHONNOUSERSITE=1
export PYTHONPATH=/home/liht/Quantize/MIXQ
export TOKENIZERS_PARALLELISM=false
export LD_LIBRARY_PATH="/home/liht/.venvs/mixq/lib/python3.10/site-packages/torch/lib:${LD_LIBRARY_PATH:-}"

cd /home/liht/Quantize/MIXQ
MODEL_PATH=/data/nfs3/Llama-2-7b-hf
RUN_ROOT=/home/liht/Quantize/runs/fp8_int8_offline_${SLURM_JOB_ID}
INT8_OUT=${RUN_ROOT}/mix_int8
FP8_OUT=${RUN_ROOT}/mix_fp8
ACT_SCALES=${RUN_ROOT}/act_scales.pt
mkdir -p "${RUN_ROOT}"

echo "[info] host=$(hostname)"
echo "[info] run_root=${RUN_ROOT}"

python - <<'PY'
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

# 1) Build offline act_scales via random token probing
print('[step] collect offline act_scales')
tok=AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
base=AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.float16, low_cpu_mem_usage=True, device_map='cuda')
base.eval()
act_scales={}

def stat(name, x):
    h=x.shape[-1]
    x=x.view(-1,h).abs().detach()
    m=torch.max(x,dim=0)[0].float().cpu()
    if name in act_scales:
        act_scales[name]=torch.max(act_scales[name],m)
    else:
        act_scales[name]=m

hooks=[]
for n,m in base.named_modules():
    if isinstance(m, nn.Linear):
        hooks.append(m.register_forward_hook(lambda mod, inp, out, name=n: stat(name, inp[0] if isinstance(inp,tuple) else inp)))

vocab_size=int(getattr(base.config,'vocab_size',32000))
for _ in range(64):
    ids=torch.randint(0,vocab_size,(1,256),device='cuda')
    with torch.inference_mode():
        _=base(ids)
for h in hooks:
    h.remove()
torch.save(act_scales, act_scales_path)
print('[ok] act_scales saved', act_scales_path, 'n=',len(act_scales))

# 2) INT8 quantize
print('[step] INT8 quantize')
mix_model=AutoForCausalLM.from_pretrained(model_path, mix=True, safetensors=True, low_cpu_mem_usage=True, device_map='cpu')
mix_model.quantize_mix(tok, quant_config={'w_bit':8,'version':'MIX'})
mix_model.save_quantized(int8_out)
tok.save_pretrained(int8_out)
print('[ok] int8 saved', int8_out)

# 3) FP8 quantize
print('[step] FP8 quantize')
fp_model=AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.float16, low_cpu_mem_usage=True, device_map='cpu')
qcfg, fp_index_map = quantize_model_fp8(fp_model, act_scales_path=act_scales_path, fp_features=256, use_scaled_mm=True)
torch.save(fp_model.state_dict(), os.path.join(fp8_out,'fp8_model.pt'))
fp_model.config.save_pretrained(fp8_out)
tok.save_pretrained(fp8_out)
qcfg['fp_index_map']=fp_index_map
with open(os.path.join(fp8_out,'quant_config_fp8.json'),'w',encoding='utf-8') as f:
    json.dump(qcfg,f,indent=2)
print('[ok] fp8 saved', fp8_out)

# helpers

def apply_fp8_from_map(model, fp_index_map):
    layers = model.model.layers if hasattr(model.model, 'layers') else None
    for idx, layer in enumerate(layers):
        named = get_named_linears(layer)
        for name, linear in named.items():
            key=f"{idx}.{name}"
            fp_idx_list=fp_index_map.get(key,[])
            fp_idx=torch.tensor(fp_idx_list, device=linear.weight.device, dtype=torch.long) if fp_idx_list else None
            set_op_by_name(layer,name,FP8Linear.from_linear(linear, fp_indices=fp_idx, use_scaled_mm=True))


def bench_decode(model, cache, batch_size=8, seq_len=64, warm=8):
    model.eval()
    dev=next(model.parameters()).device
    vocab_size=int(getattr(model.config,'vocab_size',32000))
    tokens=torch.randint(0,vocab_size,(1,batch_size*(seq_len+warm+2)),device=dev)
    with torch.inference_mode():
        cache.is_prefill=False
        for i in range(warm):
            b=i*batch_size
            inp=tokens[:,b:b+batch_size].reshape((batch_size,1))
            _=model(inp,use_cache=True)
        times=[]
        for i in range(seq_len):
            b=(i+warm)*batch_size
            inp=tokens[:,b:b+batch_size].reshape((batch_size,1))
            torch.cuda.synchronize(); t0=time.time()
            _=model(inp,use_cache=True)
            torch.cuda.synchronize(); times.append(time.time()-t0)
    tps = 1.0 / torch.tensor(times).median().item() * batch_size
    return float(tps), float(torch.tensor(times).median().item())

# 4) INT8 benchmark
print('[step] INT8 bench')
cache_i8=MixLibCache(bit=8)
model_i8=AutoForCausalLM.from_quantized(model_path, int8_out, fuse_layers=True, max_new_tokens=64, batch_size=8, safetensors=False, mix=True, cache=cache_i8)
for _ in range(3):
    try:
        tps_i8, lat_i8 = bench_decode(model_i8, cache_i8, batch_size=8, seq_len=64, warm=8)
        break
    except RuntimeError:
        torch.cuda.empty_cache()
print('[res] int8_tps', tps_i8, 'int8_med_s', lat_i8)

# 5) FP8 benchmark
print('[step] FP8 bench')
model_fp8=AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.float16, low_cpu_mem_usage=True, device_map='cpu')
with open(os.path.join(fp8_out,'quant_config_fp8.json'),'r',encoding='utf-8') as f:
    cfg=json.load(f)
apply_fp8_from_map(model_fp8, cfg.get('fp_index_map',{}))
sd=torch.load(os.path.join(fp8_out,'fp8_model.pt'), map_location='cpu', weights_only=False)
for k in list(sd.keys()):
    if k.endswith('.weight_main_cache'):
        sd.pop(k,None)
model_fp8.load_state_dict(sd, strict=False)
model_fp8=model_fp8.to('cuda').eval()
cache_fp8=MixLibCache(bit=8)
fuse_fp8_llama_model(model_fp8, cache=cache_fp8, streamlined_rmsnorm=True, ft_mixlib_norm=False)
tps_fp8, lat_fp8 = bench_decode(model_fp8, cache_fp8, batch_size=8, seq_len=64, warm=8)
print('[res] fp8_tps', tps_fp8, 'fp8_med_s', lat_fp8)

speedup = tps_i8 / tps_fp8 if tps_fp8 > 0 else float('nan')
summary={
    'model_path': model_path,
    'batch_size': 8,
    'seq_len': 64,
    'int8_tps': tps_i8,
    'fp8_tps': tps_fp8,
    'int8_median_s': lat_i8,
    'fp8_median_s': lat_fp8,
    'int8_vs_fp8_speedup': speedup,
    'run_root': run_root,
}
with open(os.path.join(run_root,'summary_int8_vs_fp8.json'),'w',encoding='utf-8') as f:
    json.dump(summary,f,indent=2)
print('[summary]', json.dumps(summary, ensure_ascii=False))
PY

