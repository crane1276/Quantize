# W4A4 / W4A8 依赖索引

本目录只做依赖索引，真实依赖文件保持在原始代码位置。

## 运行脚本
- `MIXQ/basic_quant_w4a8_fp4.py`（W4A8-FP4 量化入口）
- `MIXQ/basic_quant_w4a8_float.py`（兼容转发至 FP4）
- `MIXQ/benchflops_w4a8_vs_w8a8_int_compare.py`

## 关键依赖（W4A8-FP4）
- `MIXQ/mixquant/modules/w4a8_fp4_linear.py`
- `MIXQ/mixquant/modules/w4a8_fp4_fused_linear.py`
- `MIXQ/mixquant/models/w4a8_fp4_llama_fuser.py`
- `MIXQ/mixquant/quantize/w4a8_fp4_quant.py`

## 外部依赖目录（保留）
- `QComplier/`
- `QUIK/`
