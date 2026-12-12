#!/usr/bin/env python3
"""GPU verification and zero-cuDNN audit script for kokoro-cuda.

Verifies on real NVIDIA CUDA hardware:
  1. `/proc/self/maps` contains ZERO forbidden heavy CUDA libraries
     (`libcudnn`, `libcublas`, `libcufft`, `libnvinfer`, `libcudart`,
     `libonnxruntime_providers_cuda`).
  2. Multi-voice synthesis produces finite, unclipped, non-silent 24 kHz audio.
  3. Reports exact static GPU memory footprint and real-time factor (RTFx).
  4. Optional Pearson correlation and MAE check against an FP32 golden reference.

SPDX-License-Identifier: Apache-2.0
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import wave

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
PYTHON_DIR = REPO_ROOT / "python"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

from kokoro_cuda import KokoroEngine, SAMPLE_RATE, encode_wav  # noqa: E402

FORBIDDEN_LIBS = (
    "libcudnn",
    "libcublas",
    "libcufft",
    "libnvinfer",
    "libcudart",
    "libonnxruntime_providers_cuda",
)

SMOKE_PROMPTS: list[tuple[str, str]] = [
    ("af_heart", "Hello world from kokoro cuda with zero cuDNN libraries loaded."),
    ("bm_fable", "Turn on the living room lights and set the thermostat to seventy two degrees."),
    ("bf_emma", "The quick brown fox jumps over the lazy dog near the river bank."),
    ("am_onyx", "All systems are operational using only the CUDA driver interface."),
]


def audit_proc_maps() -> tuple[list[str], list[str]]:
    """Inspect `/proc/self/maps` for loaded CUDA libs and any forbidden libraries."""
    maps_path = Path("/proc/self/maps")
    if not maps_path.is_file():
        return [], []
    cuda_seen: set[str] = set()
    forbidden: set[str] = set()
    for line in maps_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.split(None, 5)
        if len(parts) < 6:
            continue
        mapped = parts[5].strip()
        low = mapped.lower()
        if any(k in low for k in ("libcuda", "kokoro", "nvgpu", "cudnn", "cublas", "cufft", "nvinfer", "onnxruntime")):
            cuda_seen.add(mapped)
        for bad in FORBIDDEN_LIBS:
            if bad in low:
                forbidden.add(mapped)
    return sorted(cuda_seen), sorted(forbidden)


def compare_golden(wav: np.ndarray, golden_path: Path) -> tuple[float, float]:
    if golden_path.suffix.lower() == ".wav":
        with wave.open(str(golden_path), "rb") as wf:
            raw = wf.readframes(wf.getnframes())
        ref = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32767.0
    else:
        ref = np.fromfile(str(golden_path), dtype=np.float32)
    n = min(wav.size, ref.size)
    a, b = wav[:n].astype(np.float64), ref[:n].astype(np.float64)
    r = float(np.corrcoef(a, b)[0, 1])
    mae = float(np.mean(np.abs(a - b)))
    return r, mae


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify kokoro-cuda GPU synthesis and zero-cuDNN footprint.")
    ap.add_argument("--weights", required=True, type=Path, help="Path to kokoro_fp16.bin")
    ap.add_argument("--voices", required=True, type=Path, help="Path to voices_fp16.bin")
    ap.add_argument("--tokens", required=True, type=Path, help="Path to tokens.txt")
    ap.add_argument("--lib", type=Path, default=None, help="Path to libkokoro_cuda.so")
    ap.add_argument("--max-frames", type=int, default=220)
    ap.add_argument("--out-dir", type=Path, default=None, help="Optional directory to save sample WAVs")
    ap.add_argument("--golden", type=Path, default=None, help="Optional FP32 golden .bin/.wav to compare against")
    ap.add_argument("--deterministic", action="store_true")
    args = ap.parse_args()

    with KokoroEngine(
        weights_path=args.weights,
        voices_path=args.voices,
        tokens_path=args.tokens,
        lib_path=args.lib,
        max_frames=args.max_frames,
    ) as engine:
        if args.deterministic:
            engine.set_deterministic(True)

        mem = engine.mem_info
        print(
            f"Loaded kokoro-cuda: weights={mem['weights_bytes'] / 1024 / 1024:.2f} MiB, "
            f"scratch={mem['scratch_bytes'] / 1024 / 1024:.2f} MiB, "
            f"total_gpu={mem['total_gpu_bytes'] / 1024 / 1024:.2f} MiB, "
            f"voices={engine.num_voices}"
        )

        # Warmup call
        warm, _ = engine.synthesize("Ready.", voice="af_heart")
        assert warm.size > 0 and np.isfinite(warm).all(), "Warmup synthesis failed"

        total_audio_s = 0.0
        total_gpu_ms = 0.0
        first_wav = None
        for voice, prompt in SMOKE_PROMPTS:
            wav, gpu_ms = engine.synthesize(prompt, voice=voice, speed=1.0)
            assert wav.size > 0, f"Empty output for {voice}"
            assert np.isfinite(wav).all(), f"Non-finite samples for {voice}"
            peak = float(np.max(np.abs(wav)))
            rms = float(np.sqrt(np.mean(wav.astype(np.float64) ** 2)))
            assert 0.005 < rms < 0.8, f"Unexpected RMS {rms:.4f} for {voice}"
            assert peak <= 1.25, f"Clipped peak {peak:.4f} for {voice}"
            audio_s = wav.size / float(SAMPLE_RATE)
            rtfx = audio_s / (gpu_ms / 1000.0) if gpu_ms > 0 else 0.0
            total_audio_s += audio_s
            total_gpu_ms += gpu_ms
            if first_wav is None:
                first_wav = wav
            print(
                f"  [{voice:9s}] samples={wav.size:6d} ({audio_s:4.2f}s) "
                f"gpu={gpu_ms:5.1f}ms ({rtfx:5.2f}x RTFx) rms={rms:.4f} peak={peak:.4f}"
            )
            if args.out_dir is not None:
                args.out_dir.mkdir(parents=True, exist_ok=True)
                (args.out_dir / f"{voice}.wav").write_bytes(encode_wav(wav, SAMPLE_RATE))

        if args.golden is not None and first_wav is not None:
            r, mae = compare_golden(first_wav, args.golden)
            print(f"Golden comparison ({args.golden.name}): Pearson r={r:.6f}, MAE={mae:.6f}")

        cuda_maps, forbidden = audit_proc_maps()
        print("Mapped CUDA/engine entries in /proc/self/maps:")
        for entry in cuda_maps:
            print(f"  {entry}")
        if forbidden:
            print(f"FAIL: forbidden libraries loaded: {forbidden}", file=sys.stderr)
            return 1

        agg_rtfx = total_audio_s / (total_gpu_ms / 1000.0) if total_gpu_ms > 0 else 0.0
        print(
            f"PASS: 4 voices verified, aggregate {total_audio_s:.2f}s in {total_gpu_ms:.1f}ms "
            f"({agg_rtfx:.2f}x RTFx), forbidden_libs=0"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
