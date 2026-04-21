#!/usr/bin/env python3
"""
W4A8 INT（mixquant, w_bit=4）与 W8A8 INT（mixquant, w_bit=8）decode 吞吐对比。

两次独立子进程调用 ``benchflops.py --model_type mix``，口径与各自单跑一致。
量化目录须与 ``--bit`` 一致（勿混用不同 w_bit 产物）。

示例：
  export PYTHONPATH=/path/to/MIXQ
  python benchflops_w4a8_vs_w8a8_int_compare.py \\
    --model_path /data/llama-2-7b \\
    --w4_quant_file /path/to/quant4_mix \\
    --w8_quant_file /path/to/quant8_mix \\
    --batch_size 512 --seq_length 128
"""

from __future__ import annotations

import argparse
import gc
import os
import re
import subprocess
import sys

import torch


def _mixq_root() -> str:
    return os.path.dirname(os.path.abspath(__file__))


def _parse_decode_tps(text: str) -> float | None:
    m = re.search(r"\*\* Speed \(Decode\):\s*([0-9.]+)\s*tokens/second", text)
    if m:
        return float(m.group(1))
    m = re.search(r"Decode tokens/s\s*\|\s*([0-9.]+)\s*", text)
    if m:
        return float(m.group(1))
    return None


def _parse_vram_gb(text: str) -> float | None:
    m = re.search(r"\*\* Max Memory \(VRAM\):\s*([0-9.]+)\s*GB", text)
    if m:
        return float(m.group(1))
    return None


def _run_benchflops(argv: list[str], env: dict[str, str]) -> tuple[int, str]:
    cmd = [sys.executable, os.path.join(_mixq_root(), "benchflops.py")] + argv
    p = subprocess.run(cmd, cwd=_mixq_root(), env=env, capture_output=True, text=True)
    out = (p.stdout or "") + (p.stderr or "")
    return p.returncode, out


def _int_argv(
    *,
    model_path: str,
    quant_file: str,
    batch_size: int,
    seq_length: int,
    dataset_path: str,
    bit: int,
    safetensors: bool,
) -> list[str]:
    a = [
        "--model_path",
        model_path,
        "--quant_file",
        quant_file,
        "--model_type",
        "mix",
        "--batch_size",
        str(batch_size),
        "--seq_length",
        str(seq_length),
        "--dataset_path",
        dataset_path,
        "--bit",
        str(bit),
    ]
    if safetensors:
        a.append("--safetensors")
    return a


def main() -> None:
    p = argparse.ArgumentParser(description="W4A8 INT vs W8A8 INT（benchflops mix 同口径）")
    p.add_argument("--model_path", type=str, required=True)
    p.add_argument("--w4_quant_file", type=str, required=True, help="MIX 量化目录，w_bit=4")
    p.add_argument("--w8_quant_file", type=str, required=True, help="MIX 量化目录，w_bit=8")
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--seq_length", type=int, default=128)
    p.add_argument("--dataset_path", type=str, default="wikitext")
    p.add_argument("--safetensors", action="store_true")
    p.add_argument(
        "--cuda_alloc_expandable",
        action="store_true",
        help="设置 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
    )
    p.add_argument(
        "--order",
        type=str,
        choices=("w4_first", "w8_first"),
        default="w4_first",
        help="子进程顺序（显存紧张时可改为 w8_first）",
    )
    args = p.parse_args()

    env = os.environ.copy()
    env["BATCH_SIZE"] = str(args.batch_size)
    env["WORLD_SIZE"] = "1"
    if args.cuda_alloc_expandable:
        env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    results: dict[str, tuple[float | None, float | None, int]] = {}

    def run_one(label: str, bit: int, quant: str) -> None:
        print(f"============= {label} (benchflops.py --bit {bit}) =============")
        rc, out = _run_benchflops(
            _int_argv(
                model_path=args.model_path,
                quant_file=quant,
                batch_size=args.batch_size,
                seq_length=args.seq_length,
                dataset_path=args.dataset_path,
                bit=bit,
                safetensors=args.safetensors,
            ),
            env,
        )
        print(out)
        key = "INT_W4A8_mix" if bit == 4 else "INT_W8A8_mix"
        results[key] = (_parse_decode_tps(out), _parse_vram_gb(out), rc)
        if rc != 0:
            print(f"[compare] {label} 子进程退出码 {rc}", file=sys.stderr)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    order = [("W4A8", 4, args.w4_quant_file), ("W8A8", 8, args.w8_quant_file)]
    if args.order == "w8_first":
        order.reverse()
    for label, bit, qf in order:
        run_one(label, bit, qf)

    print("\n============= 汇总 =============")
    print(
        f"model_path={args.model_path}\n"
        f"batch_size={args.batch_size} seq_length={args.seq_length} dataset={args.dataset_path}\n"
        f"w4_quant_file={args.w4_quant_file}\n"
        f"w8_quant_file={args.w8_quant_file}"
    )
    for name in ("INT_W4A8_mix", "INT_W8A8_mix"):
        if name not in results:
            continue
        tps, vram, rc = results[name]
        tps_s = f"{tps:.2f}" if tps is not None else "N/A"
        vram_s = f"{vram:.2f}" if vram is not None else "N/A"
        print(f"  [{name}] decode_tok/s={tps_s}  peak_VRAM_GB={vram_s}  exit={rc}")

    w4 = results.get("INT_W4A8_mix")
    w8 = results.get("INT_W8A8_mix")
    if w4 and w8 and w4[2] == 0 and w8[2] == 0:
        t4, v4, _ = w4
        t8, v8, _ = w8
        if t4 and t8 and t8 > 0:
            print(f"  [比值] W4A8/W8A8 decode 吞吐 = {t4 / t8:.4f}x")
        if v4 is not None and v8 is not None:
            print(f"  [差值] W4A8 - W8A8 峰值显存 = {v4 - v8:+.2f} GB")


if __name__ == "__main__":
    main()
