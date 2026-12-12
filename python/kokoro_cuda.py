"""Python ctypes wrapper for kokoro-cuda (pure libcuda.so.1 Kokoro-82M engine).

Zero cuDNN, zero cuBLAS, zero cuFFT, zero TensorRT, zero ONNX Runtime.
Optional text-to-phoneme conversion dynamically opens the system's
`libespeak-ng.so.1` via ctypes at runtime.

SPDX-License-Identifier: Apache-2.0
"""

from __future__ import annotations

import array
import ctypes
import io
import os
from pathlib import Path
import re
import threading
from typing import Any, Sequence
import wave

try:
    import numpy as np
except ImportError:  # pragma: no cover - optional for pure-stdlib helpers
    np = None  # type: ignore[assignment]

SAMPLE_RATE = 24_000
DEFAULT_MAX_TOKENS = 512
DEFAULT_MAX_FRAMES = 220
DEFAULT_MAX_CHARS = 115
DEFAULT_MAX_PHONEMES = 135
SPACE_TOKEN_ID = 16

VOICE_NAMES: list[str] = [
    "af_alloy", "af_aoede", "af_bella", "af_heart", "af_jessica", "af_kore",
    "af_nicole", "af_nova", "af_river", "af_sarah", "af_sky", "am_adam",
    "am_echo", "am_eric", "am_fenrir", "am_liam", "am_michael", "am_onyx",
    "am_puck", "am_santa", "bf_alice", "bf_emma", "bf_isabella", "bf_lily",
    "bm_daniel", "bm_fable", "bm_george", "bm_lewis", "ef_dora", "em_alex",
    "ff_siwis", "hf_alpha", "hf_beta", "hm_omega", "hm_psi", "if_sara",
    "im_nicola", "jf_alpha", "jf_gongitsune", "jf_nezumi", "jf_tebukuro",
    "jm_kumo", "pf_dora", "pm_alex", "pm_santa", "zf_xiaobei", "zf_xiaoni",
    "zf_xiaoxiao", "zf_xiaoyi", "zm_yunjian", "zm_yunxi", "zm_yunxia",
    "zm_yunyang", "em_santa",
]

OPENAI_VOICE_ALIASES: dict[str, str] = {
    "alloy": "af_alloy",
    "echo": "am_echo",
    "fable": "bm_fable",
    "onyx": "am_onyx",
    "nova": "af_nova",
    "shimmer": "af_heart",
}

LANG_PREFIX_MAP: dict[str, tuple[str, str]] = {
    "a": ("en-US", "American English"),
    "b": ("en-GB", "British English"),
    "e": ("es", "Spanish"),
    "f": ("fr", "French"),
    "h": ("hi", "Hindi"),
    "i": ("it", "Italian"),
    "j": ("ja", "Japanese"),
    "p": ("pt-BR", "Brazilian Portuguese"),
    "z": ("zh", "Mandarin Chinese"),
}

ESPEAK_VOICE_MAP: dict[str, str] = {
    "a": "en-us",
    "b": "en-GB-x-rp",
    "e": "es",
    "f": "fr",
    "h": "hi",
    "i": "it",
    "j": "ja",
    "p": "pt-BR",
    "z": "cmn",
}

_VOICE_INDEX: dict[str, int] = {name: idx for idx, name in enumerate(VOICE_NAMES)}


def resolve_voice(voice: str | int) -> tuple[int, str]:
    """Resolve a Kokoro voice name, OpenAI alias, or numeric ID to `(sid, canonical_name)`."""
    if isinstance(voice, bool):
        raise ValueError(f"Invalid voice identifier: {voice!r}")
    if isinstance(voice, int):
        if 0 <= voice < len(VOICE_NAMES):
            return voice, VOICE_NAMES[voice]
        raise ValueError(f"Voice ID {voice} out of range [0, {len(VOICE_NAMES) - 1}]")

    raw = str(voice).strip()
    if raw.isdigit():
        return resolve_voice(int(raw))
    key = raw.lower()
    canonical = OPENAI_VOICE_ALIASES.get(key, key)
    if canonical in _VOICE_INDEX:
        return _VOICE_INDEX[canonical], canonical
    raise ValueError(f"Unknown voice '{voice}'. Use one of {len(VOICE_NAMES)} Kokoro voices or OpenAI aliases.")


def describe_voice(sid: int, name: str) -> dict[str, Any]:
    """Return structured metadata for a Kokoro voice."""
    lang_code, accent = LANG_PREFIX_MAP.get(name[0] if name else "", ("und", "Unknown"))
    gender = (
        "female" if len(name) > 1 and name[1] == "f"
        else ("male" if len(name) > 1 and name[1] == "m" else "unknown")
    )
    return {
        "sid": sid,
        "id": name,
        "name": name,
        "language": lang_code,
        "accent": accent,
        "gender": gender,
    }


def max_phonemes_for_frames(max_frames: int) -> int:
    """Scale safe phoneme chunk length to the engine's static `max_frames` scratchpad."""
    if max_frames >= 220:
        return DEFAULT_MAX_PHONEMES
    return max(72, min(DEFAULT_MAX_PHONEMES, int(max_frames * 0.58)))


def split_text_chunks(text: str, max_chars: int = DEFAULT_MAX_CHARS) -> list[str]:
    """Split text along sentence and clause boundaries so each chunk stays below frame clamping."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]

    sentences = re.split(r"(?<=[.!?。！？])\s+", cleaned)
    chunks: list[str] = []
    cur = ""
    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue
        if len(sent) > max_chars:
            if cur:
                chunks.append(cur)
                cur = ""
            clauses = re.split(r"(?<=[,;—:])\s+", sent)
            buf = ""
            for cl in clauses:
                if len(cl) > max_chars:
                    if buf:
                        chunks.append(buf)
                        buf = ""
                    for word in cl.split(" "):
                        if len(buf) + len(word) + (1 if buf else 0) <= max_chars:
                            buf = f"{buf} {word}".strip()
                        else:
                            if buf:
                                chunks.append(buf)
                            while len(word) > max_chars:
                                chunks.append(word[:max_chars])
                                word = word[max_chars:]
                            buf = word
                elif len(buf) + len(cl) + (1 if buf else 0) <= max_chars:
                    buf = f"{buf} {cl}".strip()
                else:
                    if buf:
                        chunks.append(buf)
                    buf = cl
            if buf:
                cur = buf
        elif not cur:
            cur = sent
        elif len(cur) + 1 + len(sent) <= max_chars:
            cur = f"{cur} {sent}"
        else:
            chunks.append(cur)
            cur = sent
    if cur:
        chunks.append(cur)
    return chunks or [cleaned]


def encode_pcm16(samples: Sequence[float] | Any) -> bytes:
    """Convert FP32 audio samples in [-1, 1] to little-endian 16-bit signed PCM bytes."""
    if np is not None and isinstance(samples, np.ndarray):
        arr = np.nan_to_num(samples.astype(np.float32, copy=False), nan=0.0, posinf=1.0, neginf=-1.0)
        arr = np.clip(arr, -1.0, 1.0)
        return np.round(arr * 32767.0).astype("<i2").tobytes()

    pcm = array.array("h")
    for s in samples:
        v = float(s)
        if v != v:  # NaN
            v = 0.0
        elif v > 1.0:
            v = 1.0
        elif v < -1.0:
            v = -1.0
        pcm.append(int(round(v * 32767.0)))
    if os.sys.byteorder != "little":
        pcm.byteswap()
    return pcm.tobytes()


def encode_wav(samples: Sequence[float] | Any, sample_rate: int = SAMPLE_RATE) -> bytes:
    """Encode mono FP32 samples as a standard 16-bit PCM RIFF/WAVE byte string."""
    pcm_bytes = encode_pcm16(samples)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


class EspeakNgPhonemizer:
    """Thread-safe IPA phonemizer dynamically backed by system `libespeak-ng.so.1`."""

    _PUNCT_RE = re.compile(r'([,.;:!?—…"\(\)“”]+)')
    _LANG_TAG_RE = re.compile(r"\([a-zA-Z0-9_-]+\)")

    def __init__(self, tokens_path: str | Path, eager_load: bool = False) -> None:
        self._lock = threading.Lock()
        self._current_lang: str = ""
        self._lib: ctypes.CDLL | None = None
        self.vocab: dict[str, int] = {}

        with open(tokens_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.rstrip("\r\n")
                if not line:
                    continue
                parts = line.rsplit(" ", 1)
                if len(parts) == 2:
                    self.vocab[parts[0]] = int(parts[1])
        if not self.vocab:
            raise ValueError(f"Empty Kokoro token vocabulary in {tokens_path}")

        if eager_load:
            self._ensure_espeak()

    def _ensure_espeak(self) -> ctypes.CDLL:
        if self._lib is not None:
            return self._lib
        try:
            lib = ctypes.CDLL("libespeak-ng.so.1")
        except OSError as exc:
            raise RuntimeError(
                "libespeak-ng.so.1 not found. Install espeak-ng (e.g. `sudo apt install libespeak-ng1`) "
                "or pass pre-phonemized IPA strings via `phonemes=`."
            ) from exc

        lib.espeak_Initialize.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
        lib.espeak_Initialize.restype = ctypes.c_int
        lib.espeak_SetVoiceByName.argtypes = [ctypes.c_char_p]
        lib.espeak_SetVoiceByName.restype = ctypes.c_int
        lib.espeak_TextToPhonemes.argtypes = [ctypes.POINTER(ctypes.c_char_p), ctypes.c_int, ctypes.c_int]
        lib.espeak_TextToPhonemes.restype = ctypes.c_char_p

        rc = lib.espeak_Initialize(2, 0, None, 0)
        if rc < 0:
            raise RuntimeError(f"espeak_Initialize failed with code {rc}")
        self._lib = lib
        self._set_voice("en-us")
        return lib

    def _set_voice(self, lang: str) -> None:
        assert self._lib is not None
        if lang == self._current_lang:
            return
        rc = self._lib.espeak_SetVoiceByName(lang.encode("utf-8"))
        if rc != 0:
            self._lib.espeak_SetVoiceByName(b"en-us")
            self._current_lang = "en-us"
        else:
            self._current_lang = lang

    def text_to_phonemes(self, text: str, lang: str = "en-us") -> str:
        """Convert plain text to Kokoro-compatible IPA preserving punctuation."""
        norm = (
            text.replace("\u2019", "'")
            .replace("\u2018", "'")
            .replace("\u2013", "—")
            .replace("...", "…")
        )
        parts = self._PUNCT_RE.split(norm)
        out_parts: list[str] = []

        with self._lock:
            lib = self._ensure_espeak()
            self._set_voice(lang)
            for part in parts:
                if not part:
                    continue
                if self._PUNCT_RE.fullmatch(part):
                    out_parts.append(part)
                    continue
                if not part.strip():
                    out_parts.append(" ")
                    continue
                ptr = ctypes.c_char_p(part.encode("utf-8"))
                segs: list[str] = []
                while ptr.value:
                    res = lib.espeak_TextToPhonemes(ctypes.byref(ptr), 1, 2)
                    if res:
                        segs.append(res.decode("utf-8", errors="ignore"))
                cleaned_seg = self._LANG_TAG_RE.sub("", " ".join(segs)).strip()
                lead = " " if part[0].isspace() else ""
                trail = " " if part[-1].isspace() else ""
                if cleaned_seg:
                    out_parts.append(lead + cleaned_seg + trail)

        return re.sub(r"\s+", " ", "".join(out_parts)).strip()

    def phonemes_to_token_id_chunks(
        self, phonemes: str, max_phonemes: int | None = None
    ) -> list[list[int]]:
        """Map an IPA phoneme string into token-ID chunks respecting space boundaries."""
        limit = int(max_phonemes) if (max_phonemes is not None and max_phonemes > 0) else DEFAULT_MAX_PHONEMES
        ids = [self.vocab[ch] for ch in phonemes if ch in self.vocab]
        if not ids:
            return []
        if len(ids) <= limit:
            return [ids]

        chunks: list[list[int]] = []
        start = 0
        n = len(ids)
        while start < n:
            end = min(start + limit, n)
            if end < n:
                split_at = -1
                for idx in range(end, start, -1):
                    if ids[idx - 1] == SPACE_TOKEN_ID:
                        split_at = idx
                        break
                if split_at > start:
                    end = split_at
            sub = ids[start:end]
            while sub and sub[0] == SPACE_TOKEN_ID:
                sub = sub[1:]
            while sub and sub[-1] == SPACE_TOKEN_ID:
                sub = sub[:-1]
            if sub:
                chunks.append(sub)
            start = end
        return chunks

    def text_to_token_id_chunks(
        self, text: str, lang: str = "en-us", max_phonemes: int | None = None
    ) -> list[list[int]]:
        """Phonemize text via system `libespeak-ng.so.1` and return token-ID chunks."""
        phonemes = self.text_to_phonemes(text, lang=lang)
        return self.phonemes_to_token_id_chunks(phonemes, max_phonemes=max_phonemes)


class KokoroEngine:
    """ctypes wrapper around `libkokoro_cuda.so` (pure `libcuda.so.1` Kokoro-82M engine)."""

    def __init__(
        self,
        weights_path: str | Path,
        voices_path: str | Path,
        tokens_path: str | Path,
        lib_path: str | Path | None = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        max_frames: int = DEFAULT_MAX_FRAMES,
        eager_espeak: bool = False,
    ) -> None:
        if np is None:
            raise RuntimeError("numpy is required to run KokoroEngine")

        self.sample_rate = SAMPLE_RATE
        self.max_tokens = int(max_tokens)
        self.max_frames = int(max_frames)
        self.max_phonemes = max_phonemes_for_frames(self.max_frames)
        self.phonemizer = EspeakNgPhonemizer(tokens_path, eager_load=eager_espeak)
        self._lock = threading.Lock()

        resolved_lib = (
            Path(lib_path)
            if lib_path is not None
            else Path(__file__).resolve().parent.parent / "build" / "libkokoro_cuda.so"
        )
        self._lib = ctypes.CDLL(str(resolved_lib))
        self._bind_abi()

        self._handle = self._lib.kokoro_create(
            str(weights_path).encode("utf-8"),
            str(voices_path).encode("utf-8"),
            int(self.max_tokens),
            int(self.max_frames),
        )
        if not self._handle:
            err = self._last_error() or f"kokoro_create failed for {weights_path}"
            raise RuntimeError(err)

        wb, sb = ctypes.c_size_t(0), ctypes.c_size_t(0)
        self._lib.kokoro_get_mem_info(self._handle, ctypes.byref(wb), ctypes.byref(sb))
        self.weights_bytes = int(wb.value)
        self.scratch_bytes = int(sb.value)
        self.num_voices = int(self._lib.kokoro_get_num_voices(self._handle))
        self.max_samples = int(self._lib.kokoro_get_max_samples(self._handle)) or (self.max_frames * 600)
        self._out_buf = np.zeros(self.max_samples, dtype=np.float32)

    def _bind_abi(self) -> None:
        lib = self._lib
        lib.kokoro_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
        lib.kokoro_create.restype = ctypes.c_void_p
        lib.kokoro_synthesize.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
        ]
        lib.kokoro_synthesize.restype = ctypes.c_int
        lib.kokoro_get_mem_info.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_size_t),
        ]
        lib.kokoro_get_mem_info.restype = None
        lib.kokoro_get_num_voices.argtypes = [ctypes.c_void_p]
        lib.kokoro_get_num_voices.restype = ctypes.c_int
        lib.kokoro_get_max_samples.argtypes = [ctypes.c_void_p]
        lib.kokoro_get_max_samples.restype = ctypes.c_int
        lib.kokoro_set_deterministic.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.kokoro_set_deterministic.restype = None
        lib.kokoro_set_debug_dump_dir.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        lib.kokoro_set_debug_dump_dir.restype = None
        lib.kokoro_destroy.argtypes = [ctypes.c_void_p]
        lib.kokoro_destroy.restype = None
        lib.kokoro_last_error.argtypes = []
        lib.kokoro_last_error.restype = ctypes.c_char_p

    def _last_error(self) -> str:
        raw = self._lib.kokoro_last_error()
        return raw.decode("utf-8", errors="replace") if raw else ""

    @property
    def mem_info(self) -> dict[str, int]:
        return {
            "weights_bytes": self.weights_bytes,
            "scratch_bytes": self.scratch_bytes,
            "total_gpu_bytes": self.weights_bytes + self.scratch_bytes,
        }

    def set_deterministic(self, enabled: bool) -> None:
        if self._handle:
            self._lib.kokoro_set_deterministic(self._handle, 1 if enabled else 0)

    def set_debug_dump_dir(self, path: str | Path | None) -> None:
        if self._handle:
            encoded = str(path).encode("utf-8") if path else None
            self._lib.kokoro_set_debug_dump_dir(self._handle, encoded)

    def synthesize_tokens(
        self, token_ids: Sequence[int], voice_idx: int = 3, speed: float = 1.0
    ) -> tuple[Any, float]:
        """Synthesize a single chunk of raw phoneme token IDs. Returns `(wav_f32, gpu_ms)`."""
        if not self._handle:
            raise RuntimeError("KokoroEngine has been closed")
        toks = np.ascontiguousarray(token_ids, dtype=np.int32)
        gpu_ms = ctypes.c_double(0.0)
        with self._lock:
            ns = self._lib.kokoro_synthesize(
                self._handle,
                toks.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                int(toks.size),
                int(voice_idx),
                float(speed),
                self._out_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                int(self.max_samples),
                ctypes.byref(gpu_ms),
            )
            if ns <= 0:
                err = self._last_error() or f"kokoro_synthesize returned {ns}"
                raise RuntimeError(err)
            wav = self._out_buf[:ns].copy()
        if not np.isfinite(wav).all():
            raise RuntimeError("Non-finite audio samples returned by libkokoro_cuda.so")
        return wav, float(gpu_ms.value)

    def synthesize(
        self,
        text: str = "",
        voice: str | int = "af_heart",
        speed: float = 1.0,
        phonemes: str | None = None,
        max_chars: int = DEFAULT_MAX_CHARS,
    ) -> tuple[Any, float]:
        """Synthesize plain text (or pre-phonemized IPA) to `(wav_f32, total_gpu_ms)`."""
        sid, voice_name = resolve_voice(voice)
        if phonemes is not None:
            id_chunks = self.phonemizer.phonemes_to_token_id_chunks(
                phonemes, max_phonemes=self.max_phonemes
            )
        else:
            lang = ESPEAK_VOICE_MAP.get(voice_name[0].lower(), "en-us")
            id_chunks = []
            for text_chunk in split_text_chunks(text, max_chars=max_chars):
                id_chunks.extend(
                    self.phonemizer.text_to_token_id_chunks(
                        text_chunk, lang=lang, max_phonemes=self.max_phonemes
                    )
                )

        if not id_chunks:
            return np.zeros(int(self.sample_rate * 0.1), dtype=np.float32), 0.0

        waves = []
        total_ms = 0.0
        for sub_ids in id_chunks:
            wav, ms = self.synthesize_tokens(sub_ids, voice_idx=sid, speed=speed)
            waves.append(wav)
            total_ms += ms
        out = np.concatenate(waves) if len(waves) > 1 else waves[0]
        return out, total_ms

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.kokoro_destroy(self._handle)
            self._handle = None

    def __enter__(self) -> KokoroEngine:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
