import json, os
import torch
from transformers import AutoModelForCausalLM
from mixquant import AutoForCausalLM
from mixquant.Cache import MixLibCache
from mixquant.models.fp8_llama_fuser import fuse_fp8_llama_model
from mixquant.modules.fp8_linear import FP8Linear
from mixquant.utils.module import get_named_linears, set_op_by_name

MODEL_PATH=os.environ['MODEL_PATH']
INT8_PATH=os.environ['INT8_PATH']
FP8_PATH=os.environ['FP8_PATH']
OUT_JSON=os.environ['OUT_JSON']
BATCH=int(os.environ.get('BATCH','8'))
WARM=int(os.environ.get('WARM','16'))
SEQ=int(os.environ.get('SEQ','32'))
GRAPH_WARM=int(os.environ.get('GRAPH_WARM','8'))


def apply_fp8_from_map(model, fp_index_map, use_scaled_mm=True):
    for idx, layer in enumerate(model.model.layers):
        for name, linear in get_named_linears(layer).items():
            key=f"{idx}.{name}"
            lst=fp_index_map.get(key,[])
            fp_idx=torch.tensor(lst, device=linear.weight.device, dtype=torch.long) if lst else None
            set_op_by_name(layer, name, FP8Linear.from_linear(linear, fp_indices=fp_idx, use_scaled_mm=use_scaled_mm))

def get_vocab_size(model):
    cfg=getattr(model,'config',None)
    if cfg is None and hasattr(model,'model'):
        cfg=getattr(model.model,'config',None)
    return int(getattr(cfg,'vocab_size',32000))

def build_int8():
    cache=MixLibCache(bit=8)
    model=AutoForCausalLM.from_quantized(MODEL_PATH, INT8_PATH, fuse_layers=True, max_new_tokens=SEQ, batch_size=BATCH, safetensors=False, mix=True, cache=cache)
    return model.eval(), cache

def build_fp8():
    model=AutoModelForCausalLM.from_pretrained(MODEL_PATH, torch_dtype=torch.float16, low_cpu_mem_usage=True, device_map='cpu')
    cfg=json.load(open(os.path.join(FP8_PATH,'quant_config_fp8.json')))
    apply_fp8_from_map(model, cfg.get('fp_index_map',{}), use_scaled_mm=True)
    sd=torch.load(os.path.join(FP8_PATH,'fp8_model.pt'), map_location='cpu', weights_only=False)
    for k in list(sd.keys()):
        if k.endswith('.weight_main_cache'):
            sd.pop(k,None)
    model.load_state_dict(sd, strict=False)
    model=model.to('cuda').eval()
    cache=MixLibCache(bit=8)
    fuse_fp8_llama_model(model, cache=cache, streamlined_rmsnorm=True, ft_mixlib_norm=False)
    return model, cache

def run_pair(builder, name):
    model, cache = builder()
    vocab=get_vocab_size(model)
    total=BATCH*(WARM+GRAPH_WARM+SEQ+8)
    tokens=torch.randint(0,vocab,(1,total),device='cuda')

    # eager path capture logits
    eager_logits=[]
    with torch.inference_mode():
        cache.is_prefill=False
        for i in range(WARM):
            b=i*BATCH
            _=model(tokens[:,b:b+BATCH].reshape((BATCH,1)), use_cache=True)
        for i in range(SEQ):
            b=(i+WARM)*BATCH
            out=model(tokens[:,b:b+BATCH].reshape((BATCH,1)), use_cache=True)
            eager_logits.append(out.logits[:, -1, :].float().detach().cpu())

    del model
    torch.cuda.empty_cache()

    model, cache = builder()
    # graph path capture logits
    static_inp=torch.zeros((BATCH,1), device='cuda', dtype=torch.long)
    graph_logits=[]
    with torch.inference_mode():
        cache.is_prefill=False
        for i in range(WARM):
            b=i*BATCH
            _=model(tokens[:,b:b+BATCH].reshape((BATCH,1)), use_cache=True)
        s=torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for i in range(GRAPH_WARM):
                b=(WARM+i)*BATCH
                static_inp.copy_(tokens[:,b:b+BATCH].reshape((BATCH,1)))
                _=model(static_inp, use_cache=True)
        torch.cuda.current_stream().wait_stream(s)
        g=torch.cuda.CUDAGraph()
        static_out=None
        with torch.cuda.graph(g):
            static_out=model(static_inp, use_cache=True)
        for i in range(SEQ):
            b=(WARM+GRAPH_WARM+i)*BATCH
            static_inp.copy_(tokens[:,b:b+BATCH].reshape((BATCH,1)))
            g.replay()
            graph_logits.append(static_out.logits[:, -1, :].float().detach().cpu().clone())

    # compare eager token i with graph token i under shifted prefill state differences are avoided by same warm strategy
    diffs=[]
    for e,g in zip(eager_logits, graph_logits):
        d=(e-g).abs()
        diffs.append((float(d.max().item()), float(d.mean().item())))
    max_abs=max(x[0] for x in diffs)
    mean_abs=sum(x[1] for x in diffs)/len(diffs)
    p95_abs=sorted(x[0] for x in diffs)[int(0.95*len(diffs))-1]
    return {
        'name': name,
        'max_abs': max_abs,
        'mean_abs': mean_abs,
        'p95_token_max_abs': p95_abs,
        'num_tokens': len(diffs)
    }

res={
    'fp8_backend': os.getenv('MIXQ_FP8_BACKEND','mixlib'),
    'batch': BATCH,
    'seq': SEQ,
}
res['int8']=run_pair(build_int8,'int8')
res['fp8']=run_pair(build_fp8,'fp8')
with open(OUT_JSON,'w') as f:
    json.dump(res,f,indent=2)
print(json.dumps(res,ensure_ascii=False))
