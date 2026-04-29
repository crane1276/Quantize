import json
import os
import time

import torch
from transformers import AutoModelForCausalLM

from mixquant.Cache import MixLibCache
from mixquant.models.fp8_llama_fuser import fuse_fp8_llama_model
from mixquant.modules.fp8_linear import FP8Linear
from mixquant.utils.module import get_named_linears, set_op_by_name

MODEL_PATH = os.environ['MODEL_PATH']
FP8_PATH = os.environ['FP8_PATH']
OUT_JSON = os.environ['OUT_JSON']
BATCH = int(os.environ.get('BATCH', '8'))
SEQ = int(os.environ.get('SEQ', '96'))
WARM = int(os.environ.get('WARM', '16'))
GRAPH_WARM = int(os.environ.get('GRAPH_WARM', '8'))


def apply_fp8_from_map(model, fp_index_map, use_scaled_mm=True):
    for idx, layer in enumerate(model.model.layers):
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


def build_fp8_model():
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
        device_map='cpu',
    )
    with open(os.path.join(FP8_PATH, 'quant_config_fp8.json'), 'r', encoding='utf-8') as f:
        cfg = json.load(f)
    apply_fp8_from_map(model, cfg.get('fp_index_map', {}), use_scaled_mm=True)

    sd = torch.load(os.path.join(FP8_PATH, 'fp8_model.pt'), map_location='cpu', weights_only=False)
    for k in list(sd.keys()):
        if k.endswith('.weight_main_cache'):
            sd.pop(k, None)
    model.load_state_dict(sd, strict=False)

    model = model.to('cuda').eval()
    cache = MixLibCache(bit=8)
    fuse_fp8_llama_model(model, cache=cache, streamlined_rmsnorm=True, ft_mixlib_norm=False)
    return model, cache


def bench_decode_eager(model, cache, tokens):
    dev = next(model.parameters()).device
    with torch.inference_mode():
        cache.is_prefill = False
        for i in range(WARM):
            b = i * BATCH
            _ = model(tokens[:, b:b+BATCH].reshape((BATCH, 1)), use_cache=True)
        torch.cuda.synchronize(dev)

        ts = []
        torch.cuda.nvtx.range_push('decode_eager')
        for i in range(SEQ):
            b = (i + WARM) * BATCH
            inp = tokens[:, b:b+BATCH].reshape((BATCH, 1))
            torch.cuda.synchronize(dev)
            t0 = time.time()
            _ = model(inp, use_cache=True)
            torch.cuda.synchronize(dev)
            ts.append(time.time() - t0)
        torch.cuda.nvtx.range_pop()

    med = float(torch.tensor(ts).median().item())
    return float(1.0 / med * BATCH), med


def bench_decode_graph(model, cache, tokens):
    dev = next(model.parameters()).device
    static_inp = torch.zeros((BATCH, 1), device=dev, dtype=torch.long)

    with torch.inference_mode():
        cache.is_prefill = False
        for i in range(WARM):
            b = i * BATCH
            _ = model(tokens[:, b:b+BATCH].reshape((BATCH, 1)), use_cache=True)

        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for i in range(GRAPH_WARM):
                b = (WARM + i) * BATCH
                static_inp.copy_(tokens[:, b:b+BATCH].reshape((BATCH, 1)))
                _ = model(static_inp, use_cache=True)
        torch.cuda.current_stream().wait_stream(s)

        g = torch.cuda.CUDAGraph()
        static_out = None
        try:
            with torch.cuda.graph(g):
                static_out = model(static_inp, use_cache=True)
        except Exception as e:
            return None, None, f'capture_failed: {type(e).__name__}: {e}'

        torch.cuda.synchronize(dev)
        ts = []
        torch.cuda.nvtx.range_push('decode_graph')
        for i in range(SEQ):
            b = (WARM + GRAPH_WARM + i) * BATCH
            static_inp.copy_(tokens[:, b:b+BATCH].reshape((BATCH, 1)))
            torch.cuda.synchronize(dev)
            t0 = time.time()
            g.replay()
            torch.cuda.synchronize(dev)
            ts.append(time.time() - t0)
        torch.cuda.nvtx.range_pop()
        _ = static_out

    med = float(torch.tensor(ts).median().item())
    return float(1.0 / med * BATCH), med, None


def main():
    torch.backends.cuda.matmul.allow_tf32 = True
    model, cache = build_fp8_model()
    vocab = get_vocab_size(model)
    total = BATCH * (WARM + GRAPH_WARM + SEQ + 8)
    tokens = torch.randint(0, vocab, (1, total), device='cuda')

    result = {
        'model_path': MODEL_PATH,
        'fp8_path': FP8_PATH,
        'batch_size': BATCH,
        'seq_len': SEQ,
        'backend': os.getenv('MIXQ_FP8_BACKEND', 'mixlib'),
    }

    eager_tps, eager_med = bench_decode_eager(model, cache, tokens)
    result['fp8_eager_tps'] = eager_tps
    result['fp8_eager_median_s'] = eager_med

    # Rebuild model/cache to isolate graph run from eager-side KV/cache state.
    del model
    torch.cuda.empty_cache()
    model, cache = build_fp8_model()

    graph_tps, graph_med, err = bench_decode_graph(model, cache, tokens)
    result['fp8_graph_tps'] = graph_tps
    result['fp8_graph_median_s'] = graph_med
    result['graph_error'] = err
    if graph_tps is not None and eager_tps > 0:
        result['graph_vs_eager_speedup'] = graph_tps / eager_tps
    else:
        result['graph_vs_eager_speedup'] = None

    with open(OUT_JSON, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
