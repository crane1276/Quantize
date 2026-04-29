import time
import torch
import deep_gemm
from deep_gemm.utils import per_token_cast_to_fp8, per_block_cast_to_fp8

torch.manual_seed(0)
torch.set_grad_enabled(False)

m, n, k = 8, 4096, 4096
# a:[m,k], b:[n,k] for NT gemm
x = torch.randn((m, k), device='cuda', dtype=torch.bfloat16)
w = torch.randn((n, k), device='cuda', dtype=torch.bfloat16)

# SM90: use_ue8m0=False (FP32 scales)
a = per_token_cast_to_fp8(x, use_ue8m0=False, gran_k=128)
b = per_block_cast_to_fp8(w, use_ue8m0=False, gran_k=128)
d = torch.empty((m, n), device='cuda', dtype=torch.bfloat16)

def run_once():
    deep_gemm.fp8_gemm_nt(a, b, d, c=None, disable_ue8m0_cast=True)

for _ in range(10):
    run_once()
torch.cuda.synchronize()

compiled = torch.compile(run_once, mode='reduce-overhead', fullgraph=False)
for _ in range(10):
    compiled()
torch.cuda.synchronize()

t0 = time.time()
for _ in range(200):
    run_once()
torch.cuda.synchronize()
eager_t = time.time() - t0

g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g):
    compiled()

t0 = time.time()
for _ in range(200):
    g.replay()
torch.cuda.synchronize()
graph_t = time.time() - t0

print(f"[probe] eager_200={eager_t:.6f}s graph_200={graph_t:.6f}s speedup={eager_t/graph_t:.4f}x")
