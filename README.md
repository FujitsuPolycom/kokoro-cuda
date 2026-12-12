# kokoro-cuda

**Pure-CUDA inference engine for [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) (`266 KiB` single-arch `sm_87` / `1.04 MiB` multi-arch `sm_80`–`sm_120`).**

Zero `cuDNN`, `cuBLAS`, `cuFFT`, `TensorRT`, `onnxruntime-gpu` or `libcudart`.

`libkokoro_cuda.so` opens only the NVIDIA driver (`dlopen("libcuda.so.1")`) and runs the full Kokoro-82M pipeline (12-layer ALBERT, BiLSTM prosody predictor, AdaIN decoder, harmonic source, 20-pt STFT/iSTFT, Snake1d vocoder) with custom SM80+ WMMA Tensor-Core kernels inside a single static GPU scratchpad.

## Why

Running Kokoro-82M via `onnxruntime-gpu` or `PyTorch` pulls in `1.3–3.5 GiB` of `cuDNN`/`cuBLAS`/runtime overhead before generating a single word. `kokoro-cuda` cuts the entire runtime to **`~227 MiB` GPU RAM** (`156.1 MiB` weights + `70.7 MiB` static scratchpad) and **`10.4×` RTFx** on an 8 GiB Jetson Orin Nano—small enough to co-reside alongside other LLMs in memory constrained devices.

| Runtime | GPU Dependencies | Warm GPU / Lib Overhead | 8 GiB Orin Nano Co-Resident w/ 6 GiB LLM |
| --- | --- | --- | --- |
| **`kokoro-cuda`** | **`libcuda.so.1` only (`dlopen`)** | **`226.8 MiB`** (`156.1` weights + `70.7` scratch) | **Yes** (`10.4×` RTFx, `54` voices) |
| `onnxruntime-gpu` + `cuDNN 9` | `libcudnn9`, `libcublas`, `libcudart`, ORT CUDA | `~1.8–3.4 GiB` (`~1.35 GiB` cuDNN alone) | No (OOM) |
| `PyTorch` (`kokoro`) | `torch`, `cuDNN`, `cuBLAS`, `cuFFT`, `libcudart` | `~2.0–3.5 GiB` | No (OOM) |
| `GGML` / `audio.cpp` | CPU or GGML CUDA (`cuBLAS`/`libcudart`) | `~250–600 MiB` (CPU) | CPU-bound or cuBLAS-linked |

## Verified Results (`Jetson Orin Nano 8 GiB`, `sm_87`)

- **Binary:** `266.4 KiB` `libkokoro_cuda.so` (`readelf -d` `NEEDED`: `libstdc++`, `libm`, `libgcc_s`, `libc` only) + `76.8 KiB` zero-Python `kokoro-cli` (adds only `libkokoro_cuda.so`).
- **Memory:** `156.1 MiB` FP16/FP32 weights + `70.7 MiB` static scratchpad + `13.45 MiB` `mmap` 54-voice table (`0` dynamic GPU allocs per utterance).
- **Speed:** `383.7 ms` median for `4.00 s` of 24 kHz audio (**`10.4×` RTFx**; `11.1×` deterministic).
- **Accuracy:** **`0.9999+`** layer parity and **`0.9922`** waveform correlation vs. PyTorch FP32 golden.
- **Platform Scope:** Linux (`dlopen` / `mmap`). `aarch64 sm_87` is verified live on Jetson Orin Nano silicon; `x86_64` multi-arch (`sm_80`–`sm_120` + PTX, `1.04 MiB` `.so` + `46.6 KiB` CLI) is compile- and binary-verified (`cuobjdump` / `readelf -d`) and not yet benchmarked on desktop GPUs.

<details>
<summary>Layer-by-layer parity &amp; <code>/proc/pid/maps</code> audit</summary>

| Stage (`af_heart`, 4.00 s / 96,000 samples) | Pearson `r` | MAE | Max Abs Err |
| --- | ---: | ---: | ---: |
| `bert_dur` (12-layer ALBERT) | `0.999999` | `0.000643` | `0.0061` |
| `d` (3× BiLSTM + AdaLayerNorm) | `0.999999` | `0.000189` | `0.0118` |
| `F0_pred` / `N_pred` | `1.000000` | `0.010705` / `0.000534` | `0.2746` / `0.0140` |
| `t_en` / `asr` | `1.000000` | `0.000024` / `0.000023` | `0.0006` |
| `dec_x` (`encode` + 4× `AdainResBlk1d`) | `1.000000` | `0.000757` | `0.0411` |
| `conv_post` (pre-iSTFT) | `0.999935` | `0.039325` | `0.9911` |
| **Final 24 kHz PCM waveform** | **`0.992227`** | **`0.003042`** | **`0.1115`** |

Live `/proc/<pid>/maps` GPU entries (zero `libcudnn`, `libcublas`, `libcufft`, `libcudart`, `libnvinfer`, or ORT CUDA):
```text
/dev/nvgpu/igpu0/ctrl
/opt/nvidia/l4t-gpu-libs/nvgpu/libcuda.so.1.1
.../libkokoro_cuda.so
```
</details>

## Quickstart

### 1. Build (`Linux`, `sm_80`–`sm_120`)
Requires `nvcc` (SM80+), `g++` (C++17), and `python3` (build-time cubin embedding only):

```bash
make                                         # Multi-arch fatbin (sm_80..sm_120 + PTX, CUDA 12.8+)
make ARCHS="80 86 89 90"                     # Custom multi-arch set (for CUDA < 12.8)
make ARCH=sm_87                              # Single-arch Jetson Orin (~266 KiB .so)
make ARCH=sm_87 CXX=aarch64-linux-gnu-g++    # Cross-compile for Jetson Orin on x86_64
```

### 2. Pack Weights from `hexgrad/Kokoro-82M`
Download `kokoro-v1_0.pth`, `config.json`, and `voices/*.pt` from [hexgrad/Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M), then pack once offline on CPU (requires `torch` and `numpy`):

```bash
python3 python/pack_kokoro.py --model-dir ./Kokoro-82M --out-dir ./weights
```

Produces `kokoro_fp16.bin` (`156.1 MiB`), `voices_fp16.bin` (`13.45 MiB`, 54 voices), and `tokens.txt`.

### 3. Run (CLI, Python, or OpenAI Server)

```bash
# Zero-Python C++ CLI (uses system libespeak-ng1, or pass --phonemes for zero espeak-ng)
./build/kokoro-cli --weights weights/kokoro_fp16.bin --voices weights/voices_fp16.bin \
  --tokens weights/tokens.txt --voice af_heart --out hello.wav "Hello from kokoro-cuda."

# OpenAI-compatible HTTP server (/v1/audio/speech, /v1/audio/voices)
# Python wrapper/server requires numpy (zero web-framework deps; optional PyAV for mp3/opus/flac/aac)
python3 python/openai_tts_server.py --weights weights/kokoro_fp16.bin \
  --voices weights/voices_fp16.bin --tokens weights/tokens.txt --port 8080
```

```python
from pathlib import Path
from python.kokoro_cuda import KokoroEngine, encode_wav

with KokoroEngine("weights/kokoro_fp16.bin", "weights/voices_fp16.bin", "weights/tokens.txt") as tts:
    pcm, gpu_ms = tts.synthesize("Zero cuDNN libraries loaded.", voice="af_heart")
    Path("out.wav").write_bytes(encode_wav(pcm))
```

## Tests

```bash
python3 -m unittest discover -s tests -p "test_*.py" -v
python3 tests/verify_gpu_parity.py --weights weights/kokoro_fp16.bin \
  --voices weights/voices_fp16.bin --tokens weights/tokens.txt
```

## License

- **Code:** [Apache License 2.0](LICENSE).
- **Weights / Architecture:** [hexgrad/Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) (Apache 2.0).
- **Optional Phonemizer:** Dynamically loads system `libespeak-ng.so.1` (GPLv3) at runtime via `dlopen`/`ctypes` and does not link or redistribute it; pass `--phonemes` / `phonemes=` to run without `espeak-ng`.
