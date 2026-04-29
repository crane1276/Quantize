import os, json, time
import torch
from transformers import AutoModelForCausalLM

from mixquant.Cache import MixLibCache
from mixquant.models.fp8_llama_fuser import fuse_fp8_llama_model
from mixquant.modules.fp8_linear import FP8Linear
from mixquant.utils.module import get_named_linears, set_op_by_name

MODEL_PATH = os.environ['MODEL_PATH']
FP8_PATH = os.environ['FP8_PATH']
BATCH = int(os.environ.get('BATCH', '8'))
SEQ = int(os.environ.get('SEQ', '64'))
WARM = int(os.environ.get('WARM', '12'))

def apply_fp8_from_map(model, fp_index_map):
    layers = model.model.layers
    for idx, layer in enumerate(layers):
        for name, linear in get_named_linears(layer).items():
            key = f"{idx}.{name}"
            lst = fp_index_map.get(key, [])
            fp_idx = torch.tensor(lst, device=linear.weight.device, dtype=torch.long) if lst else None
            set_op_by_name(layer, name, FP8Linear.from_linear(linear, fp_indices=fp_idx, use_scaled_mm=True))

def get_vocab_size(model):
    cfg = getattr(model, 'config', None)
    if cfg is None and hasattr(model, 'model'):
        cfg = getattr(model.model, 'config', None)
    return int(getattr(cfg, 'vocab_size', 32000))

model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, torch_dtype=torch.float16, low_cpu_mem_usage=True, device_map='cpu')
with open(os.path.join(FP8_PATH, 'quant_config_fp8.json'), 'r', encoding='utf-8') as f:
    qcfg = json.load(f)
apply_fp8_from_map(model, qcfg.get('fp_index_map', {}))
sd = torch.load(os.path.join(FP8_PATH, 'fp8_model.pt'), map_location='cpu', weights_only=False)
for k in list(sd.keys()):
    if k.endswith('.weight_main_cache'):
        sd.pop(k, None)
model.load_state_dict(sd, strict=False)
model = model.to('cuda').eval()

cache = MixLibCache(bit=8)
fuse_fp8_llama_model(model, cache=cache, streamlined_rmsnorm=True, ft_mixlib_norm=False)

vocab = get_vocab_size(model)
tokens = torch.randint(0, vocab, (1, BATCH * (SEQ + WARM + 4)), device='cuda')

with torch.inference_mode():
    cache.is_prefill = False
    for i in range(WARM):
        b = i * BATCH
        _ = model(tokens[:, b:b+BATCH].reshape((BATCH, 1)), use_cache=True)

    torch.cuda.synchronize()
    t0 = time.time()
    for i in range(SEQ):
        b = (i + WARM) * BATCH
        _ = model(tokens[:, b:b+BATCH].reshape((BATCH, 1)), use_cache=True)
    torch.cuda.synchronize()
    t1 = time.time()

print(f"[profile] fp8 decode done, batch={BATCH}, seq={SEQ}, elapsed={t1-t0:.6f}s")
