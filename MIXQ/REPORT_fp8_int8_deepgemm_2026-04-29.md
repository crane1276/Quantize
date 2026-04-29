# MIXQ FP8 vs INT8（DeepGEMM 路线）实验报告

日期：2026-04-29  
环境：Slurm `debug` 队列，单卡 GPU，模型 `/data/nfs3/Llama-2-7b-hf`，默认 `BATCH=8`，`SEQ=96`（部分早期实验 `SEQ=64`）

## 1. 目标与方法

目标：
1. 跑通 MIXQ 的 INT8/FP8 对比流程。
2. 分析 decode 阶段 INT8 为何快于 FP8。
3. 在 FP8 路径上尝试 `DeepGEMM + torch.compile + CUDA Graph`，评估是否缩小差距。
4. 评估 `torch.compile` 与手工 CUDA Graph 叠加可行性。

方法：
- 全部使用离线已量化权重目录，避免重复量化和保存大文件。
- 使用 `nsys` 并通过 NVTX 分段，严格只分析 decode 段。
- 做两类对比：
  - 直接对比：INT8 eager vs FP8 eager（混入init了，这个不准，后面可以不看）
  - 公平对比：INT8 graph vs FP8 graph（两边都抓图）

## 2. 代码改动汇总

### 2.1 FP8 后端切换与 DeepGEMM 接入
文件：[fp8_linear.py](/home/liht/Quantize/MIXQ/mixquant/modules/fp8_linear.py)

关键改动：
- 增加 `MIXQ_FP8_BACKEND` 开关（`mixlib` / `deepgemm`）。
- 在 `from_linear` 预计算并缓存 DeepGEMM FP8 权重与 scale（`per_block_cast_to_fp8`）。
- 在 forward 中增加 `deepgemm` 主路径（`fp8_gemm_nt`）。

### 2.2 二阶段改动思路（本次保留）
1. 第一次改动：替换 FP8 主 GEMM 到 DeepGEMM  
- 根据 profiling，FP8 主 GEMM 慢于 INT8 对应 GEMM。  
- 同时 INT8 路径有更多融合算子，FP8 前后处理更碎。  
- 因此先替换为更快的 GEMM 主体（DeepGEMM），优先打掉主算子瓶颈。

2. 第二次改动：不重写融合算子，直接用 `torch.compile` + CUDA Graph  
- 针对“算子碎”的问题，先不重设计新融合核。  
- 直接用 `torch.compile` 融合可融合部分，再叠加 CUDA Graph 降低调度开销。  
- 该路线实现成本更低、验证更快。

### 2.3 基准/分析脚本
- 公平对比（INT8/FP8 eager+graph）：
  [ .tmp_int8_fp8_graph_fair_compare.py ](/home/liht/Quantize/MIXQ/.tmp_int8_fp8_graph_fair_compare.py)
- FP8 decode-only graph 验证：
  [ .tmp_fp8_decode_graph_profile.py ](/home/liht/Quantize/MIXQ/.tmp_fp8_decode_graph_profile.py)

### 2.4 Slurm 任务脚本
- 公平对比：
  [run_nsys_int8_fp8_graph_fair_debug.slurm](/home/liht/Quantize/run_nsys_int8_fp8_graph_fair_debug.slurm)
- compile+graph：
  [run_nsys_int8_fp8_graph_compile_debug.slurm](/home/liht/Quantize/run_nsys_int8_fp8_graph_compile_debug.slurm)

## 3. 实验结果摘要

## 3.1 DeepGEMM 接入后整体对比（早期）
结果文件：[summary_int8_vs_fp8.json](/home/liht/Quantize/runs/fp8_int8_deepgemm_140189/summary_int8_vs_fp8.json)

- `int8_tps = 366.66`
- `fp8_tps = 186.94`
- `int8_vs_fp8_speedup = 1.96x`

说明：相较更早的非 DeepGEMM 路径（同样为mixlib，2.7x加速比），FP8 有改善，但仍慢于 INT8。

## 3.2 FP8 decode-only：CUDA Graph 是否生效
任务：`140219`  
结果：[fp8_decode_graph.json](/home/liht/Quantize/runs/nsys_fp8_decode_graph_140219/fp8_decode_graph.json)

- `fp8_eager_tps = 124.34`
- `fp8_graph_tps = 573.36`
- `graph_vs_eager_speedup = 4.61x`

API 证据：
- `cudaGraphInstantiateWithFlags` 出现
- `cudaGraphLaunch` 出现 96 次

结论：FP8 路径可成功捕捉并复用 CUDA 图，decode 显著加速。

## 3.3 最终结果（双方都开 compile + graph）
任务：`140329`  
结果：[int8_fp8_graph_compile_both.json](/home/liht/Quantize/runs/nsys_int8_fp8_graph_compile_both_140329/int8_fp8_graph_compile_both.json)

- 配置：`COMPILE_INT8=1, COMPILE_FP8=1, COMPILE_MODE=max-autotune-no-cudagraphs, TORCHINDUCTOR_CUDAGRAPHS=0`
- graph 吞吐：
  - INT8 `921.47 tps`
  - FP8 `1138.02 tps`
  - `FP8 / INT8 = 1.235x`（约 `1.25x` 增益）

结论：在“双方 compile + graph”同口径下，FP8 观察到约 `1.25x` 增益。

## 4. decode 阶段根因分析（为何 INT8 更快）

基于 `140258` 的 decode NVTX 分段分析：

1. FP8 eager 调度更碎
- FP8 kernel 调用数约为 INT8 的 2.5x。
- FP8 runtime API 调用数显著更多。

2. graph 后差距缩小但未消失
- 两边都图复用成功；INT8 与 FP8 都有 96 次 replay。
- FP8 每次 graph replay 平均耗时仍更高，说明图本体更“重”。

结论：当前瓶颈主要在 
1. FP8 周边链路（gather/cast/copy/elementwise）
2. 主 GEMM 本体。


## 6. 结论

1. DeepGEMM 替换后，FP8 主算子性能问题得到缓解，约1.3x增益。    
2. 在双方都开 compile+graph 的最终实验中，FP8 观察到约1.25x增益。  



## 8. 关键产物路径索引

- 基准公平对比：
  [/home/liht/Quantize/runs/nsys_int8_fp8_graph_fair_140258](/home/liht/Quantize/runs/nsys_int8_fp8_graph_fair_140258)
- 最终实验（双方 compile + graph）：
  [/home/liht/Quantize/runs/nsys_int8_fp8_graph_compile_both_140329](/home/liht/Quantize/runs/nsys_int8_fp8_graph_compile_both_140329)
- FP8 decode-only graph 验证：
  [/home/liht/Quantize/runs/nsys_fp8_decode_graph_140219](/home/liht/Quantize/runs/nsys_fp8_decode_graph_140219)

## 9. 详细测试流程与参数（可复现）

### 9.1 通用环境

1. 登录并激活环境
```bash
cd /home/liht/Quantize
source /home/liht/.venvs/mixq/bin/activate
```
2. 通用环境变量
```bash
export PYTHONPATH=/home/liht/Quantize/MIXQ:/home/liht/Quantize/QComplier/quantkernel:${PYTHONPATH:-}
export LD_LIBRARY_PATH=/home/liht/.venvs/mixq/lib/python3.10/site-packages/torch/lib:/home/liht/.venvs/mixq/lib/python3.10/site-packages/nvidia/cuda_nvrtc/lib:${LD_LIBRARY_PATH:-}
export CUDA_MODULE_LOADING=EAGER
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
```
3. 固定模型与量化目录
```bash
export MODEL_PATH=/data/nfs3/Llama-2-7b-hf
export INT8_PATH=/home/liht/Quantize/runs/fp8_int8_deepgemm_140189/mix_int8
export FP8_PATH=/home/liht/Quantize/runs/fp8_int8_deepgemm_140189/mix_fp8
export MIXQ_FP8_BACKEND=deepgemm
export BATCH_SIZE=8
```

### 9.2 核心任务与参数

1. 公平对比（INT8/FP8 都做 eager + graph）
- 脚本：[run_nsys_int8_fp8_graph_fair_debug.slurm](/home/liht/Quantize/run_nsys_int8_fp8_graph_fair_debug.slurm)
- 参数：`BATCH=8, WARM=16, GRAPH_WARM=8, SEQ=96`
- 命令：
```bash
sbatch /home/liht/Quantize/run_nsys_int8_fp8_graph_fair_debug.slurm
```

2. compile + 手工 graph（仅 FP8 compile）
- 脚本：[run_nsys_int8_fp8_graph_compile_debug.slurm](/home/liht/Quantize/run_nsys_int8_fp8_graph_compile_debug.slurm)
- 参数：`COMPILE_FP8=1, COMPILE_INT8=0, COMPILE_MODE=max-autotune-no-cudagraphs, TORCHINDUCTOR_CUDAGRAPHS=0`
- 其余：`BATCH=8, WARM=16, GRAPH_WARM=8, SEQ=96`
- 命令：
```bash
sbatch /home/liht/Quantize/run_nsys_int8_fp8_graph_compile_debug.slurm
```

3. compile + 手工 graph（INT8/FP8 双边 compile）
- 脚本：[run_nsys_int8_fp8_graph_compile_both_debug.slurm](/home/liht/Quantize/run_nsys_int8_fp8_graph_compile_both_debug.slurm)
- 参数：`COMPILE_FP8=1, COMPILE_INT8=1, COMPILE_MODE=max-autotune-no-cudagraphs, TORCHINDUCTOR_CUDAGRAPHS=0`
- 其余：`BATCH=8, WARM=16, GRAPH_WARM=8, SEQ=96`
- 命令：
```bash
sbatch /home/liht/Quantize/run_nsys_int8_fp8_graph_compile_both_debug.slurm
```

4. 数值一致性检查（graph vs eager）
- FP8/INT8 总检查脚本：[.tmp_check_graph_numeric.py](/home/liht/Quantize/MIXQ/.tmp_check_graph_numeric.py)
- INT8 NaN一致性脚本：[.tmp_check_int8_nan_consistency.py](/home/liht/Quantize/MIXQ/.tmp_check_int8_nan_consistency.py)
- 参数：`BATCH=8, WARM=16, GRAPH_WARM=8, SEQ=32`

### 9.3 当前统一配置摘要

1. 双方测试 `bs`：`8`
2. 双方测试 `decode length`：`96`（数值检查任务为 `32`）
3. FP8 离群通道数：每层每线性层固定 `256`
