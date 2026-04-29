import json, os, torch
from mixquant import AutoForCausalLM
from mixquant.Cache import MixLibCache
MODEL_PATH=os.environ['MODEL_PATH']; INT8_PATH=os.environ['INT8_PATH']; OUT_JSON=os.environ['OUT_JSON']
BATCH=int(os.environ.get('BATCH','8')); WARM=int(os.environ.get('WARM','16')); SEQ=int(os.environ.get('SEQ','32')); GRAPH_WARM=int(os.environ.get('GRAPH_WARM','8'))
os.environ['BATCH_SIZE']=str(BATCH)

def get_vocab_size(model):
    cfg=getattr(model,'config',None)
    if cfg is None and hasattr(model,'model'): cfg=getattr(model.model,'config',None)
    return int(getattr(cfg,'vocab_size',32000))

def build():
    c=MixLibCache(bit=8)
    m=AutoForCausalLM.from_quantized(MODEL_PATH, INT8_PATH, fuse_layers=True, max_new_tokens=SEQ, batch_size=BATCH, safetensors=False, mix=True, cache=c).eval()
    return m,c

m,c=build(); vocab=get_vocab_size(m)
tokens=torch.randint(0,vocab,(1,BATCH*(WARM+GRAPH_WARM+SEQ+8)),device='cuda')

e=[]
with torch.inference_mode():
    c.is_prefill=False
    for i in range(WARM):
        b=i*BATCH; _=m(tokens[:,b:b+BATCH].reshape(BATCH,1),use_cache=True)
    for i in range(SEQ):
        b=(i+WARM)*BATCH
        e.append(m(tokens[:,b:b+BATCH].reshape(BATCH,1),use_cache=True).logits[:,-1,:].float().cpu())

del m; torch.cuda.empty_cache(); m2,c2=build()
static_inp=torch.zeros((BATCH,1),device='cuda',dtype=torch.long)
g=[]
with torch.inference_mode():
    c2.is_prefill=False
    for i in range(WARM):
        b=i*BATCH; _=m2(tokens[:,b:b+BATCH].reshape(BATCH,1),use_cache=True)
    s=torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for i in range(GRAPH_WARM):
            b=(WARM+i)*BATCH; static_inp.copy_(tokens[:,b:b+BATCH].reshape(BATCH,1)); _=m2(static_inp,use_cache=True)
    torch.cuda.current_stream().wait_stream(s)
    cg=torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg):
        static_out=m2(static_inp,use_cache=True)
    for i in range(SEQ):
        b=(WARM+GRAPH_WARM+i)*BATCH; static_inp.copy_(tokens[:,b:b+BATCH].reshape(BATCH,1)); cg.replay(); g.append(static_out.logits[:,-1,:].float().cpu().clone())

same_nan_mask=True
all_finite_equal=True
max_abs=0.0
mean_abs_acc=0.0
count=0
nan_tokens=0
for a,b in zip(e,g):
    na=torch.isnan(a); nb=torch.isnan(b)
    if not torch.equal(na,nb):
        same_nan_mask=False
    if na.any() or nb.any():
        nan_tokens+=1
    msk=~na & ~nb
    if msk.any():
        d=(a[msk]-b[msk]).abs()
        mx=float(d.max().item()); md=float(d.mean().item())
        max_abs=max(max_abs,mx); mean_abs_acc+=md; count+=1
        if mx!=0.0:
            all_finite_equal=False

res={
    'seq':SEQ,
    'nan_tokens':nan_tokens,
    'same_nan_mask':same_nan_mask,
    'finite_max_abs':max_abs,
    'finite_mean_abs':(mean_abs_acc/count if count else None),
    'all_finite_equal':all_finite_equal,
}
json.dump(res,open(OUT_JSON,'w'),indent=2)
print(json.dumps(res))
