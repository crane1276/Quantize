import os, json, time
import torch
from transformers import AutoModelForCausalLM

from mixquant.Cache import MixLibCache
from mixquant.models.fp8_llama_fuser import fuse_fp8_llama_model
from mixquant.modules.fp8_fused_norm import apply_torch_compile_fp8_blocks
from mixquant.modules.fp8_linear import FP8Linear
from mixquant.utils.module import get_named_linears, set_op_by_name
from mixquant import AutoForCausalLM

MODEL_PATH = os.environ['MODEL_PATH']
INT8_PATH = os.environ['INT8_PATH']
FP8_PATH = os.environ['FP8_PATH']
OUT_JSON = os.environ['OUT_JSON']

os.environ['MIXQ_FP8_STATS'] = '1'
os.environ['MIXLIB_FP8_PROFILE'] = '1'
torch.manual_seed(0)

def apply_fp8_from_map(model, fp_index_map, use_scaled_mm: bool):
    layers = model.model.layers
    for idx, layer in enumerate(layers):
        for name, linear in get_named_linears(layer).items():
            key = f"{idx}.{name}"
            lst = fp_index_map.get(key, [])
            fp_idx = torch.tensor(lst, device=linear.weight.device, dtype=torch.long) if lst else None
            set_op_by_name(layer, name, FP8Linear.from_linear(linear, fp_indices=fp_idx, use_scaled_mm=use_scaled_mm))

def get_vocab_size(model):
    cfg = getattr(model, 'config', None)
    if cfg is None and hasattr(model, 'model'):
        cfg = getattr(model.model, 'config', None)
    return int(getattr(cfg, 'vocab_size', 32000))

def bench_decode(model, cache, batch_size=8, seq_len=64, warm=12):
    model.eval()
    dev = next(model.parameters()).device
    vocab = get_vocab_size(model)
    tokens = torch.randint(0, vocab, (1, batch_size * (seq_len + warm + 4)), device=dev)
    with torch.inference_mode():
        cache.is_prefill = False
        for i in range(warm):
            b = i * batch_size
            _ = model(tokens[:, b:b+batch_size].reshape((batch_size, 1)), use_cache=True)
        times = []
        for i in range(seq_len):
            b = (i + warm) * batch_size
            inp = tokens[:, b:b+batch_size].reshape((batch_size, 1))
            torch.cuda.synchronize(); st = time.time()
            _ = model(inp, use_cache=True)
            torch.cuda.synchronize(); times.append(time.time() - st)
    med = float(torch.tensor(times).median().item())
    return float(1.0 / med * batch_size), med

def collect_fp8_stats(model):
    scaled = mixlib = fallback = layers = 0
    for m in model.modules():
        if isinstance(m, FP8Linear):
            layers += 1
            scaled += int(m.scaled_mm_hits.item())
            mixlib += int(m.mixlib_fp8_gemm_hits.item())
            fallback += int(m.fallback_hits.item())
    return {
        'fp8_layers': layers,
        'scaled_mm_hits': scaled,
        'mixlib_fp8_gemm_hits': mixlib,
        'fallback_hits': fallback,
    }

# INT8 baseline once
res = {}
cache_i8 = MixLibCache(bit=8)
model_i8 = AutoForCausalLM.from_quantized(MODEL_PATH, INT8_PATH, fuse_layers=True, max_new_tokens=64, batch_size=8, safetensors=False, mix=True, cache=cache_i8)
tps_i8, med_i8 = bench_decode(model_i8, cache_i8)
res['int8_baseline'] = {'tps': tps_i8, 'median_s': med_i8}
del model_i8; torch.cuda.empty_cache()

with open(os.path.join(FP8_PATH, 'quant_config_fp8.json'), 'r', encoding='utf-8') as f:
    qcfg = json.load(f)
fp_index_map = qcfg.get('fp_index_map', {})

modes = [
    {'name': 'fp8_scaled', 'use_scaled_mm': True, 'ft_mixlib_norm': False, 'compile_layers': False, 'compile_mode': 'reduce-overhead'},
    {'name': 'fp8_scaled_ftnorm', 'use_scaled_mm': True, 'ft_mixlib_norm': True, 'compile_layers': False, 'compile_mode': 'reduce-overhead'},
    {'name': 'fp8_scaled_compile', 'use_scaled_mm': True, 'ft_mixlib_norm': False, 'compile_layers': True, 'compile_mode': 'reduce-overhead'},
    {'name': 'fp8_scaled_ftnorm_compile', 'use_scaled_mm': True, 'ft_mixlib_norm': True, 'compile_layers': True, 'compile_mode': 'reduce-overhead'},
]

for mode in modes:
    name = mode['name']
    model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, torch_dtype=torch.float16, low_cpu_mem_usage=True, device_map='cpu')
    apply_fp8_from_map(model, fp_index_map, use_scaled_mm=mode['use_scaled_mm'])
    sd = torch.load(os.path.join(FP8_PATH, 'fp8_model.pt'), map_location='cpu', weights_only=False)
    for k in list(sd.keys()):
        if k.endswith('.weight_main_cache'):
            sd.pop(k, None)
    model.load_state_dict(sd, strict=False)
    model = model.to('cuda').eval()
    cache = MixLibCache(bit=8)
    fuse_fp8_llama_model(model, cache=cache, streamlined_rmsnorm=not mode['ft_mixlib_norm'], ft_mixlib_norm=mode['ft_mixlib_norm'])
    if mode['compile_layers']:
        apply_torch_compile_fp8_blocks(model, mode=mode['compile_mode'])
    tps, med = bench_decode(model, cache)
    st = collect_fp8_stats(model)
    res[name] = {
        'tps': tps,
        'median_s': med,
        **st,
        'int8_ratio': (tps_i8 / tps) if tps > 0 else None,
    }
    del model
    torch.cuda.empty_cache()

with open(OUT_JSON, 'w', encoding='utf-8') as f:
    json.dump(res, f, indent=2)
print(json.dumps(res, indent=2))
