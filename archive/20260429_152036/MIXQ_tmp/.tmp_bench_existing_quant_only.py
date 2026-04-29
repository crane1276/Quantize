import os, json, time
import torch
from transformers import AutoModelForCausalLM
from mixquant import AutoForCausalLM
from mixquant.Cache import MixLibCache
from mixquant.models.fp8_llama_fuser import fuse_fp8_llama_model
from mixquant.modules.fp8_linear import FP8Linear
from mixquant.utils.module import get_named_linears, set_op_by_name

MODEL_PATH = os.environ['MODEL_PATH']
INT8_PATH = os.environ['INT8_PATH']
FP8_PATH = os.environ['FP8_PATH']
OUT_JSON = os.environ['OUT_JSON']
BATCH = int(os.environ.get('BATCH', '8'))
SEQ = int(os.environ.get('SEQ', '64'))
WARM = int(os.environ.get('WARM', '12'))

def apply_fp8_from_map(model, fp_index_map, use_scaled_mm=True):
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

def bench_decode(model, cache):
    model.eval()
    dev = next(model.parameters()).device
    vocab = get_vocab_size(model)
    tokens = torch.randint(0, vocab, (1, BATCH * (SEQ + WARM + 4)), device=dev)
    with torch.inference_mode():
        cache.is_prefill = False
        for i in range(WARM):
            b = i * BATCH
            _ = model(tokens[:, b:b+BATCH].reshape((BATCH, 1)), use_cache=True)
        ts = []
        for i in range(SEQ):
            b = (i + WARM) * BATCH
            inp = tokens[:, b:b+BATCH].reshape((BATCH, 1))
            torch.cuda.synchronize(); t0 = time.time()
            _ = model(inp, use_cache=True)
            torch.cuda.synchronize(); ts.append(time.time() - t0)
    med = float(torch.tensor(ts).median().item())
    return float(1.0 / med * BATCH), med

res = {
    'model_path': MODEL_PATH,
    'int8_path': INT8_PATH,
    'fp8_path': FP8_PATH,
    'batch_size': BATCH,
    'seq_len': SEQ,
    'backend': os.getenv('MIXQ_FP8_BACKEND', 'mixlib')
}

cache_i8 = MixLibCache(bit=8)
model_i8 = AutoForCausalLM.from_quantized(MODEL_PATH, INT8_PATH, fuse_layers=True, max_new_tokens=SEQ, batch_size=BATCH, safetensors=False, mix=True, cache=cache_i8)
tps_i8, med_i8 = bench_decode(model_i8, cache_i8)
res['int8_tps'] = tps_i8
res['int8_median_s'] = med_i8
del model_i8
torch.cuda.empty_cache()

model_fp8 = AutoModelForCausalLM.from_pretrained(MODEL_PATH, torch_dtype=torch.float16, low_cpu_mem_usage=True, device_map='cpu')
with open(os.path.join(FP8_PATH, 'quant_config_fp8.json'), 'r', encoding='utf-8') as f:
    cfg = json.load(f)
apply_fp8_from_map(model_fp8, cfg.get('fp_index_map', {}), use_scaled_mm=True)
sd = torch.load(os.path.join(FP8_PATH, 'fp8_model.pt'), map_location='cpu', weights_only=False)
for k in list(sd.keys()):
    if k.endswith('.weight_main_cache'):
        sd.pop(k, None)
model_fp8.load_state_dict(sd, strict=False)
model_fp8 = model_fp8.to('cuda').eval()
cache_fp8 = MixLibCache(bit=8)
fuse_fp8_llama_model(model_fp8, cache=cache_fp8, streamlined_rmsnorm=True, ft_mixlib_norm=False)
tps_fp8, med_fp8 = bench_decode(model_fp8, cache_fp8)
res['fp8_tps'] = tps_fp8
res['fp8_median_s'] = med_fp8
res['int8_vs_fp8_speedup'] = (tps_i8 / tps_fp8) if tps_fp8 > 0 else None

with open(OUT_JSON, 'w', encoding='utf-8') as f:
    json.dump(res, f, indent=2)
print(json.dumps(res, ensure_ascii=False))
