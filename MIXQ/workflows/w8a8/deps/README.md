# W8A8 依赖文件

本目录只做依赖索引，真实依赖文件保持在原始代码位置（避免破坏构建与导入路径）。

## 运行脚本
- `MIXQ/benchflops.py`
- `MIXQ/benchflops_w4a8_int_vs_fp8_compare.py`
- `MIXQ/basic_quant_mix.py`
- `MIXQ/basic_quant_fp8.py`

## 关键依赖
- `MIXQ/mixquant/modules/fp8_linear.py`
- `MIXQ/mixquant/modules/fp8_fused_linear.py`
- `MIXQ/mixquant/modules/fp8_fused_norm.py`
- `MIXQ/mixquant/modules/fused/attn.py`
- `MIXQ/mixquant/modules/fused/norm_fp8_ft.py`
- `MIXQ/mixquant/models/fp8_llama_fuser.py`
- `MIXQ/mixquant/quantize/fp8_quant.py`

## 外部依赖目录（保留）
- `QComplier/`（含 quantkernel/mixlib 构建链路）
- `QUIK/`
