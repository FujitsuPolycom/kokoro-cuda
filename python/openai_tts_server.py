#!/usr/bin/env python3
"""Standalone OpenAI-compatible HTTP TTS server backed by kokoro-cuda.

Zero external web framework dependencies (uses Python stdlib ThreadingHTTPServer).
Supports `wav` and `pcm` natively via stdlib, plus optional `mp3`, `opus`, `flac`,
and `aac` encoding when PyAV (`av`) is installed.

Endpoints:
  GET  /health
  GET  /v1/models
  GET  /v1/audio/voices
  POST /v1/audio/speech

SPDX-License-Identifier: Apache-2.0
"""

from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import sys
import time
from typing import Any
from urllib.parse import urlparse

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from kokoro_cuda import (  # noqa: E402
    DEFAULT_MAX_FRAMES,
    DEFAULT_MAX_TOKENS,
    KokoroEngine,
    OPENAI_VOICE_ALIASES,
    SAMPLE_RATE,
    VOICE_NAMES,
    describe_voice,
    encode_pcm16,
    encode_wav,
    resolve_voice,
)

MAX_INPUT_CHARS = 20_000
MAX_REQUEST_BYTES = 1 * 1024 * 1024

TTS_MODELS = ("kokoro-82m", "tts-1", "tts-1-hd")

CONTENT_TYPE_MAP: dict[str, str] = {
    "wav": "audio/wav",
    "pcm": "audio/pcm",
    "mp3": "audio/mpeg",
    "opus": "audio/ogg; codecs=opus",
    "flac": "audio/flac",
    "aac": "audio/aac",
}


def _read_rss_mib() -> float:
    try:
        with open("/proc/self/statm", "r", encoding="utf-8") as f:
            parts = f.read().split()
        if len(parts) >= 2:
            return (int(parts[1]) * os.sysconf("SC_PAGE_SIZE")) / (1024.0 * 1024.0)
    except OSError:
        pass
    return 0.0


def encode_response_audio(samples: Any, sample_rate: int, response_format: str) -> bytes:
    """Encode audio into the requested OpenAI response_format."""
    fmt = response_format.lower().strip()
    if fmt == "wav":
        return encode_wav(samples, sample_rate=sample_rate)
    if fmt == "pcm":
        return encode_pcm16(samples)
    if fmt in ("mp3", "opus", "flac", "aac"):
        try:
            import av
            import numpy as np
        except ImportError as exc:
            raise ValueError(
                f"response_format='{fmt}' requires PyAV (`pip install av`). "
                "Use 'wav' or 'pcm' for zero-dependency output."
            ) from exc

        arr = np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0)
        buf = io.BytesIO()
        if fmt == "mp3":
            container_fmt, codec_name, out_rate, bit_rate = "mp3", "libmp3lame", sample_rate, 128_000
        elif fmt == "opus":
            container_fmt, codec_name, out_rate, bit_rate = "ogg", "libopus", 48_000, 64_000
        elif fmt == "flac":
            container_fmt, codec_name, out_rate, bit_rate = "flac", "flac", sample_rate, 0
        else:
            container_fmt, codec_name, out_rate, bit_rate = "adts", "aac", sample_rate, 128_000

        with av.open(buf, mode="w", format=container_fmt) as out_container:
            stream = out_container.add_stream(codec_name, rate=out_rate, layout="mono")
            if bit_rate > 0:
                stream.bit_rate = bit_rate
            target_fmt = stream.codec_context.format.name if stream.codec_context.format else "fltp"
            resampler = av.AudioResampler(format=target_fmt, layout="mono", rate=out_rate)
            block = max(1024, sample_rate // 2)
            pts = 0
            for start in range(0, arr.size, block):
                chunk = np.ascontiguousarray(arr[start : start + block], dtype=np.float32)
                frame = av.AudioFrame.from_ndarray(chunk.reshape(1, -1), format="flt", layout="mono")
                frame.sample_rate = sample_rate
                for rframe in resampler.resample(frame):
                    rframe.pts = pts
                    pts += rframe.samples
                    for packet in stream.encode(rframe):
                        out_container.mux(packet)
            for rframe in resampler.resample(None):
                rframe.pts = pts
                pts += rframe.samples
                for packet in stream.encode(rframe):
                    out_container.mux(packet)
            for packet in stream.encode(None):
                out_container.mux(packet)
        return buf.getvalue()

    raise ValueError(f"Unsupported response_format '{response_format}'. Supported: {sorted(CONTENT_TYPE_MAP)}")


class KokoroHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True

    def __init__(self, server_address: tuple[str, int], engine: Any) -> None:
        self.engine = engine
        self.started_at = time.time()
        super().__init__(server_address, KokoroRequestHandler)


class KokoroRequestHandler(BaseHTTPRequestHandler):
    server: KokoroHTTPServer  # type: ignore[assignment]

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        sys.stderr.write(f"[kokoro-tts] {self.address_string()} - {format % args}\n")

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_error_json(self, status: int, message: str, error_type: str = "invalid_request_error") -> None:
        self._send_json(status, {"error": {"message": message, "type": error_type}})

    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path == "/health":
            mem = getattr(self.server.engine, "mem_info", {})
            self._send_json(
                HTTPStatus.OK,
                {
                    "status": "ok",
                    "engine": "kokoro-cuda",
                    "sample_rate": getattr(self.server.engine, "sample_rate", SAMPLE_RATE),
                    "voices": len(VOICE_NAMES),
                    "gpu_weights_mib": round(mem.get("weights_bytes", 0) / (1024 * 1024), 2),
                    "gpu_scratch_mib": round(mem.get("scratch_bytes", 0) / (1024 * 1024), 2),
                    "rss_mib": round(_read_rss_mib(), 2),
                    "uptime_s": round(time.time() - self.server.started_at, 1),
                },
            )
            return

        if path == "/v1/models":
            now = int(self.server.started_at)
            self._send_json(
                HTTPStatus.OK,
                {
                    "object": "list",
                    "data": [
                        {"id": m, "object": "model", "created": now, "owned_by": "kokoro-cuda"}
                        for m in TTS_MODELS
                    ],
                },
            )
            return

        if path == "/v1/audio/voices":
            self._send_json(
                HTTPStatus.OK,
                {
                    "object": "list",
                    "voices": [describe_voice(i, name) for i, name in enumerate(VOICE_NAMES)],
                    "openai_aliases": dict(OPENAI_VOICE_ALIASES),
                },
            )
            return

        self._send_error_json(HTTPStatus.NOT_FOUND, f"Unknown endpoint: {path}", "not_found")

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path != "/v1/audio/speech":
            self._send_error_json(HTTPStatus.NOT_FOUND, f"Unknown endpoint: {path}", "not_found")
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_error_json(HTTPStatus.BAD_REQUEST, "Invalid Content-Length header")
            return
        if length <= 0 or length > MAX_REQUEST_BYTES:
            self._send_error_json(HTTPStatus.BAD_REQUEST, f"Request body size {length} out of bounds")
            return

        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
        except Exception as exc:
            self._send_error_json(HTTPStatus.BAD_REQUEST, f"Malformed JSON payload: {exc}")
            return

        if not isinstance(payload, dict):
            self._send_error_json(HTTPStatus.BAD_REQUEST, "JSON body must be an object")
            return

        text = payload.get("input", "")
        if not isinstance(text, str) or not text.strip():
            self._send_error_json(HTTPStatus.BAD_REQUEST, "'input' must be a non-empty string")
            return
        if len(text) > MAX_INPUT_CHARS:
            self._send_error_json(HTTPStatus.BAD_REQUEST, f"'input' exceeds {MAX_INPUT_CHARS} characters")
            return

        voice = payload.get("voice", "alloy")
        try:
            _, canonical_voice = resolve_voice(voice)
        except ValueError as exc:
            self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
            return

        try:
            speed = float(payload.get("speed", 1.0))
        except (TypeError, ValueError):
            self._send_error_json(HTTPStatus.BAD_REQUEST, "'speed' must be a number")
            return
        if not (0.25 <= speed <= 4.0):
            self._send_error_json(HTTPStatus.BAD_REQUEST, "'speed' must be in [0.25, 4.0]")
            return

        fmt = str(payload.get("response_format", "wav")).lower().strip()
        if fmt not in CONTENT_TYPE_MAP:
            self._send_error_json(
                HTTPStatus.BAD_REQUEST,
                f"Unsupported response_format '{fmt}'. Choose from {sorted(CONTENT_TYPE_MAP)}",
            )
            return

        phonemes = payload.get("phonemes")
        if phonemes is not None and not isinstance(phonemes, str):
            self._send_error_json(HTTPStatus.BAD_REQUEST, "'phonemes' must be a string when provided")
            return

        try:
            t0 = time.perf_counter()
            samples, gpu_ms = self.server.engine.synthesize(
                text=text, voice=canonical_voice, speed=speed, phonemes=phonemes
            )
            audio_bytes = encode_response_audio(
                samples,
                sample_rate=getattr(self.server.engine, "sample_rate", SAMPLE_RATE),
                response_format=fmt,
            )
            wall_ms = (time.perf_counter() - t0) * 1000.0
        except ValueError as exc:
            self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
            return
        except Exception as exc:
            self._send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, str(exc), "server_error")
            return

        audio_s = len(samples) / float(getattr(self.server.engine, "sample_rate", SAMPLE_RATE))
        rtfx = (audio_s / (gpu_ms / 1000.0)) if gpu_ms > 0.0 else 0.0
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", CONTENT_TYPE_MAP[fmt])
        self.send_header("Content-Length", str(len(audio_bytes)))
        self.send_header("X-Kokoro-Voice", canonical_voice)
        self.send_header("X-Kokoro-Synth-Ms", f"{gpu_ms:.1f}")
        self.send_header("X-Kokoro-Wall-Ms", f"{wall_ms:.1f}")
        self.send_header("X-Kokoro-Audio-Sec", f"{audio_s:.3f}")
        self.send_header("X-Kokoro-RTFx", f"{rtfx:.2f}")
        self.end_headers()
        self.wfile.write(audio_bytes)


def create_server(engine: Any, host: str = "127.0.0.1", port: int = 8080) -> KokoroHTTPServer:
    """Create a configured OpenAI-compatible HTTP server around `engine`."""
    return KokoroHTTPServer((host, int(port)), engine)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Standalone OpenAI-compatible Kokoro-82M CUDA TTS server.")
    ap.add_argument("--weights", required=True, type=Path, help="Path to kokoro_fp16.bin")
    ap.add_argument("--voices", required=True, type=Path, help="Path to voices_fp16.bin")
    ap.add_argument("--tokens", required=True, type=Path, help="Path to tokens.txt")
    ap.add_argument("--lib", type=Path, default=None, help="Path to libkokoro_cuda.so (default: build/libkokoro_cuda.so)")
    ap.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    ap.add_argument("--port", type=int, default=8080, help="Listen port (default: 8080)")
    ap.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    ap.add_argument("--max-frames", type=int, default=DEFAULT_MAX_FRAMES)
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    engine = KokoroEngine(
        weights_path=args.weights,
        voices_path=args.voices,
        tokens_path=args.tokens,
        lib_path=args.lib,
        max_tokens=args.max_tokens,
        max_frames=args.max_frames,
    )
    server = create_server(engine, host=args.host, port=args.port)
    mem = engine.mem_info
    print(
        f"kokoro-cuda OpenAI TTS server listening on http://{args.host}:{args.port} "
        f"(weights={mem['weights_bytes'] / 1024 / 1024:.1f} MiB, "
        f"scratch={mem['scratch_bytes'] / 1024 / 1024:.1f} MiB, voices={engine.num_voices})"
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        engine.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
