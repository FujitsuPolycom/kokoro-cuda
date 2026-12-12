#!/usr/bin/env python3
"""Offline weight, voice, and vocabulary packer for kokoro-cuda.

Converts `hexgrad/Kokoro-82M` checkpoints (`kokoro-v1_0.pth`, `config.json`,
and `voices/*.pt` or a flat FP32 `voices.bin`) into the three runtime assets
consumed by `libkokoro_cuda.so`:
  - `kokoro_fp16.bin`  256-byte-aligned mixed FP16/FP32 weight pack (447 tensors)
  - `voices_fp16.bin`  mmap-friendly FP16 voice embedding pack (54 x 510 x 256)
  - `tokens.txt`       Kokoro phoneme vocabulary (`<symbol> <id>`)

SPDX-License-Identifier: Apache-2.0
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import struct
import sys
from typing import Any

import numpy as np

# Allow importing VOICE_NAMES when run as a standalone script
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from kokoro_cuda import VOICE_NAMES  # noqa: E402

MAGIC_WEIGHTS = b"KOKORO87"
MAGIC_VOICES = b"KVOIC87\0"
FORMAT_VERSION = 1
DTYPE_F32 = 0
DTYPE_F16 = 1

WEIGHT_HEADER_FMT = "<8sII48s"
WEIGHT_ENTRY_FMT = "<80sii4iQQ"
VOICES_HEADER_FMT = "<8sIII44s"

VOICES_MAX_LEN = 510
VOICES_STYLE_DIM = 256

F32_SUBSTRINGS = (
    "bias",
    "LayerNorm",
    "gamma",
    "beta",
    "alpha",
    "m_source",
    "F0_proj",
    "N_proj",
    "F0_conv",
    "N_conv",
    ".pool.",
)


def fold_weight_norm(sd: dict[str, Any]) -> dict[str, Any]:
    """Fold PyTorch `weight_norm` (`weight_g`, `weight_v`) pairs offline."""
    import torch

    out: dict[str, Any] = {}
    used: set[str] = set()
    for k, v in sd.items():
        if k.endswith(".weight_g"):
            base = k[:-9]
            vk = base + ".weight_v"
            g = v.float()
            wv = sd[vk].float()
            dims = tuple(range(1, wv.ndim))
            norm = torch.linalg.vector_norm(wv, dim=dims, keepdim=True).clamp(min=1e-12)
            out[base + ".weight"] = g * (wv / norm)
            used.add(k)
            used.add(vk)
    for k, v in sd.items():
        if k not in used:
            out[k] = v.float()
    return out


def pack_weights(pth_path: str | Path, out_path: str | Path) -> dict[str, int]:
    """Pack `kokoro-v1_0.pth` into 256-byte-aligned `kokoro_fp16.bin`."""
    import torch

    raw = torch.load(str(pth_path), map_location="cpu", weights_only=True)
    tensors: dict[str, tuple[np.ndarray, int]] = {}

    for top, sub in raw.items():
        clean = {k[7:] if k.startswith("module.") else k: v for k, v in sub.items()}
        folded = fold_weight_norm(clean)

        # Pre-sum LSTM bias_ih + bias_hh -> bias_sum
        consumed: set[str] = set()
        for k in list(folded.keys()):
            if "bias_ih_l0" in k:
                k_hh = k.replace("bias_ih_l0", "bias_hh_l0")
                k_sum = k.replace("bias_ih_l0", "bias_sum_l0")
                if k_hh in folded:
                    arr = (folded[k] + folded[k_hh]).numpy().astype(np.float32)
                    tensors[f"{top}.{k_sum}"] = (np.ascontiguousarray(arr), DTYPE_F32)
                    consumed.add(k)
                    consumed.add(k_hh)

        for k, v in folded.items():
            if k in consumed:
                continue
            full_name = f"{top}.{k}"
            arr = v.detach().cpu().numpy().astype(np.float32)

            # Transpose ConvTranspose1d weights (ups.0, ups.1): [C_in, C_out, K] -> [C_out*K, C_in]
            if full_name in ("decoder.generator.ups.0.weight", "decoder.generator.ups.1.weight"):
                c_in, c_out, ksz = arr.shape
                arr = np.ascontiguousarray(arr.transpose(1, 2, 0).reshape(c_out * ksz, c_in))

            # Depthwise ConvTranspose1d pool weights: [C, 1, 3] -> [C, 3] FP32
            if ".pool.weight" in full_name:
                arr = np.ascontiguousarray(arr.reshape(arr.shape[0], arr.shape[2]))

            # Keep Snake1d alpha as 1D [C] FP32
            if "alpha" in full_name:
                arr = np.ascontiguousarray(arr.reshape(-1))

            keep_f32 = (arr.ndim == 1) or any(s in full_name for s in F32_SUBSTRINGS)
            if keep_f32:
                tensors[full_name] = (np.ascontiguousarray(arr.astype(np.float32)), DTYPE_F32)
            else:
                tensors[full_name] = (np.ascontiguousarray(arr.astype(np.float16)), DTYPE_F16)

    names = sorted(tensors.keys())
    header_sz = struct.calcsize(WEIGHT_HEADER_FMT)
    entry_sz = struct.calcsize(WEIGHT_ENTRY_FMT)
    data_start = ((header_sz + len(names) * entry_sz + 255) // 256) * 256

    cur_off = data_start
    entries = []
    f32_total = 0
    f16_total = 0
    for name in names:
        arr, dtype = tensors[name]
        raw_bytes = arr.tobytes()
        nbytes = len(raw_bytes)
        if dtype == DTYPE_F32:
            f32_total += nbytes
        else:
            f16_total += nbytes
        nb = name.encode("utf-8")
        if len(nb) >= 80:
            raise ValueError(f"Tensor name exceeds 79 bytes: {name}")
        shp = list(arr.shape) + [0] * (4 - arr.ndim)
        entries.append((nb, dtype, arr.ndim, shp[0], shp[1], shp[2], shp[3], cur_off, nbytes, raw_bytes))
        cur_off = ((cur_off + nbytes + 255) // 256) * 256

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(struct.pack(WEIGHT_HEADER_FMT, MAGIC_WEIGHTS, FORMAT_VERSION, len(names), b"\x00" * 48))
        for nb, dtype, ndim, s0, s1, s2, s3, off, nbytes, _ in entries:
            f.write(struct.pack(WEIGHT_ENTRY_FMT, nb, dtype, ndim, s0, s1, s2, s3, off, nbytes))
        pad = data_start - f.tell()
        if pad > 0:
            f.write(b"\x00" * pad)
        for _, _, _, _, _, _, _, off, nbytes, raw_bytes in entries:
            if f.tell() != off:
                raise RuntimeError(f"Offset mismatch: expected {off}, got {f.tell()}")
            f.write(raw_bytes)
            rem = (256 - (nbytes % 256)) % 256
            if rem:
                f.write(b"\x00" * rem)

    total_sz = out_path.stat().st_size
    print(
        f"Wrote {out_path}: {len(names)} tensors, {total_sz / 1024 / 1024:.2f} MiB "
        f"(FP16={f16_total / 1024 / 1024:.2f} MiB, FP32={f32_total / 1024 / 1024:.2f} MiB)"
    )
    return {"num_tensors": len(names), "total_bytes": total_sz, "fp16_bytes": f16_total, "fp32_bytes": f32_total}


def pack_voices_from_bin(voices_bin_path: str | Path, out_path: str | Path) -> dict[str, int]:
    """Pack a flat FP32 `voices.bin` (`[num_speakers, 510, 256]`) into `voices_fp16.bin`."""
    raw = np.fromfile(str(voices_bin_path), dtype=np.float32)
    stride = VOICES_MAX_LEN * VOICES_STYLE_DIM
    if raw.size == 0 or raw.size % stride != 0:
        raise ValueError(f"Expected float32 count divisible by {stride}, got {raw.size}")
    num_speakers = raw.size // stride
    arr = np.ascontiguousarray(raw.reshape(num_speakers, VOICES_MAX_LEN, VOICES_STYLE_DIM).astype(np.float16))
    return _write_voices_fp16(arr, out_path)


def pack_voices_from_pt_dir(voices_dir: str | Path, out_path: str | Path) -> dict[str, int]:
    """Pack `hexgrad/Kokoro-82M` `voices/*.pt` tensors into `voices_fp16.bin`."""
    import torch

    vdir = Path(voices_dir)
    stacked = np.zeros((len(VOICE_NAMES), VOICES_MAX_LEN, VOICES_STYLE_DIM), dtype=np.float16)
    missing: list[str] = []
    for idx, name in enumerate(VOICE_NAMES):
        pt_file = vdir / f"{name}.pt"
        if not pt_file.is_file():
            missing.append(name)
            continue
        t = torch.load(str(pt_file), map_location="cpu", weights_only=True)
        arr = t.detach().cpu().numpy().astype(np.float32)
        if arr.ndim == 3 and arr.shape[1] == 1:
            arr = arr[:, 0, :]
        if arr.shape != (VOICES_MAX_LEN, VOICES_STYLE_DIM):
            raise ValueError(f"Unexpected shape for {pt_file}: {arr.shape}")
        stacked[idx] = arr.astype(np.float16)

    if missing:
        raise FileNotFoundError(
            f"Missing {len(missing)} voice .pt files in {vdir} (first 5: {missing[:5]})"
        )
    return _write_voices_fp16(stacked, out_path)


def _write_voices_fp16(arr: np.ndarray, out_path: str | Path) -> dict[str, int]:
    num_speakers, max_len, style_dim = arr.shape
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(struct.pack(VOICES_HEADER_FMT, MAGIC_VOICES, num_speakers, max_len, style_dim, b"\x00" * 44))
        f.write(np.ascontiguousarray(arr, dtype=np.float16).tobytes())
    total_sz = out_path.stat().st_size
    print(f"Wrote {out_path}: {num_speakers} voices x {max_len} x {style_dim} FP16 = {total_sz / 1024 / 1024:.2f} MiB")
    return {"num_speakers": int(num_speakers), "total_bytes": int(total_sz)}


def pack_tokens(config_json_path: str | Path, out_path: str | Path) -> dict[str, int]:
    """Extract `tokens.txt` (`<symbol> <id>`) from `hexgrad/Kokoro-82M`'s `config.json`."""
    with open(config_json_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    vocab = cfg.get("vocab")
    if not isinstance(vocab, dict) or not vocab:
        raise ValueError(f"No valid 'vocab' dictionary found in {config_json_path}")

    items = sorted(((str(k), int(v)) for k, v in vocab.items()), key=lambda kv: kv[1])
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"{sym} {tid}" for sym, tid in items]
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {out_path}: {len(items)} tokens ({out_path.stat().st_size} B)")
    return {"num_tokens": len(items), "total_bytes": out_path.stat().st_size}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Pack hexgrad/Kokoro-82M weights, voices, and vocabulary for kokoro-cuda."
    )
    ap.add_argument(
        "--model-dir",
        type=Path,
        default=None,
        help="Directory containing kokoro-v1_0.pth, config.json, and voices/ (or voices.bin)",
    )
    ap.add_argument("--pth", type=Path, default=None, help="Explicit path to kokoro-v1_0.pth")
    ap.add_argument("--config", type=Path, default=None, help="Explicit path to config.json")
    ap.add_argument("--voices-dir", type=Path, default=None, help="Explicit path to voices/ directory of .pt files")
    ap.add_argument("--voices-bin", type=Path, default=None, help="Explicit path to flat FP32 voices.bin")
    ap.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Output directory for kokoro_fp16.bin, voices_fp16.bin, and tokens.txt",
    )
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

    model_dir: Path | None = args.model_dir
    pth = args.pth or (model_dir / "kokoro-v1_0.pth" if model_dir else None)
    cfg = args.config or (model_dir / "config.json" if model_dir else None)
    voices_dir = args.voices_dir or (model_dir / "voices" if model_dir else None)
    voices_bin = args.voices_bin or (model_dir / "voices.bin" if model_dir else None)

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    did_work = False
    if pth is not None:
        if not pth.is_file():
            raise FileNotFoundError(f"Weights checkpoint not found: {pth}")
        pack_weights(pth, out_dir / "kokoro_fp16.bin")
        did_work = True

    if voices_bin is not None and voices_bin.is_file():
        pack_voices_from_bin(voices_bin, out_dir / "voices_fp16.bin")
        did_work = True
    elif voices_dir is not None and voices_dir.is_dir():
        pack_voices_from_pt_dir(voices_dir, out_dir / "voices_fp16.bin")
        did_work = True
    elif args.voices_dir is not None or args.voices_bin is not None:
        raise FileNotFoundError("Specified voices input path does not exist")

    if cfg is not None and cfg.is_file():
        pack_tokens(cfg, out_dir / "tokens.txt")
        did_work = True
    elif args.config is not None:
        raise FileNotFoundError(f"Config JSON not found: {cfg}")

    if not did_work:
        raise SystemExit("Nothing to pack. Provide --model-dir or at least one of --pth/--voices-*/--config.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
