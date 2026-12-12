"""CPU-only unit test suite for kokoro-cuda (runs anywhere without a GPU).

Covers:
  - Public C ABI header declarations & macros
  - Sentence/clause text chunking and scaled phoneme clamping
  - 54-voice table, OpenAI voice aliases, numeric ID resolution, metadata
  - Vocabulary parsing and phoneme-to-token-ID chunking (no espeak-ng required)
  - 24 kHz 16-bit mono WAV & PCM encoding
  - Standalone OpenAI HTTP server endpoints with a mock engine
  - `pack_kokoro.py` syntax, binary header constants, tokens & voices packing

SPDX-License-Identifier: Apache-2.0
"""

from __future__ import annotations

import io
import json
import math
from pathlib import Path
import py_compile
import struct
import sys
import tempfile
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen
import wave

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

REPO_ROOT = Path(__file__).resolve().parent.parent
PYTHON_DIR = REPO_ROOT / "python"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

import kokoro_cuda as kc  # noqa: E402
import openai_tts_server as srv  # noqa: E402
try:
    import pack_kokoro as pk  # noqa: E402
except ImportError:
    pk = None  # type: ignore[assignment]


class MockKokoroEngine:
    sample_rate = kc.SAMPLE_RATE
    mem_info = {
        "weights_bytes": 163_600_000,
        "scratch_bytes": 74_160_000,
        "total_gpu_bytes": 237_760_000,
    }

    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def synthesize(
        self,
        text: str = "",
        voice: str | int = "af_heart",
        speed: float = 1.0,
        phonemes: str | None = None,
        max_chars: int = kc.DEFAULT_MAX_CHARS,
    ) -> tuple[object, float]:
        self.calls.append({"text": text, "voice": voice, "speed": speed, "phonemes": phonemes})
        n = int(self.sample_rate * 0.25)
        if np is not None:
            t = np.arange(n, dtype=np.float32) / float(self.sample_rate)
            wav: object = 0.25 * np.sin(2.0 * math.pi * 440.0 * t).astype(np.float32)
        else:
            wav = [0.25 * math.sin(2.0 * math.pi * 440.0 * i / float(self.sample_rate)) for i in range(n)]
        return wav, 24.0


class TestHeaderAndPackaging(unittest.TestCase):
    def test_c_header_exports_expected_abi(self) -> None:
        header = (REPO_ROOT / "include" / "kokoro_cuda.h").read_text(encoding="utf-8")
        for symbol in (
            "KOKORO_CUDA_VERSION_MAJOR",
            "KOKORO_CUDA_VERSION_STR",
            "KOKORO_CUDA_SAMPLE_RATE",
            "kokoro_create(",
            "kokoro_synthesize(",
            "kokoro_get_mem_info(",
            "kokoro_destroy(",
            "kokoro_last_error(",
        ):
            self.assertIn(symbol, header, f"Missing '{symbol}' in include/kokoro_cuda.h")

    def test_python_modules_compile_cleanly(self) -> None:
        for py_file in (
            PYTHON_DIR / "kokoro_cuda.py",
            PYTHON_DIR / "pack_kokoro.py",
            PYTHON_DIR / "openai_tts_server.py",
            REPO_ROOT / "tests" / "verify_gpu_parity.py",
        ):
            py_compile.compile(str(py_file), doraise=True)

    def test_pack_kokoro_schema_and_helpers(self) -> None:
        if pk is None:
            self.skipTest("numpy not installed; skipping pack_kokoro runtime helper check")
        self.assertEqual(pk.MAGIC_WEIGHTS, b"KOKORO87")
        self.assertEqual(pk.MAGIC_VOICES, b"KVOIC87\0")
        self.assertEqual(struct.calcsize(pk.WEIGHT_HEADER_FMT), 64)
        self.assertEqual(struct.calcsize(pk.WEIGHT_ENTRY_FMT), 120)
        self.assertEqual(struct.calcsize(pk.VOICES_HEADER_FMT), 64)

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            cfg_path = td_path / "config.json"
            cfg_path.write_text(
                json.dumps({"vocab": {" ": 16, "a": 43, "b": 44, "ə": 83, ".": 4}}),
                encoding="utf-8",
            )
            tok_out = td_path / "tokens.txt"
            res = pk.pack_tokens(cfg_path, tok_out)
            self.assertEqual(res["num_tokens"], 5)
            lines = tok_out.read_text(encoding="utf-8").splitlines()
            self.assertEqual(lines, [". 4", "  16", "a 43", "b 44", "ə 83"])

            # Verify EspeakNgPhonemizer reads our packed tokens.txt cleanly without espeak-ng
            ph = kc.EspeakNgPhonemizer(tok_out, eager_load=False)
            self.assertEqual(ph.vocab[" "], 16)
            self.assertEqual(ph.vocab["ə"], 83)

            # Pack mock 2-speaker flat FP32 voices.bin -> voices_fp16.bin
            raw_voices = np.linspace(-1.0, 1.0, 2 * pk.VOICES_MAX_LEN * pk.VOICES_STYLE_DIM, dtype=np.float32)
            v_in = td_path / "voices.bin"
            raw_voices.tofile(v_in)
            v_out = td_path / "voices_fp16.bin"
            vres = pk.pack_voices_from_bin(v_in, v_out)
            self.assertEqual(vres["num_speakers"], 2)
            blob = v_out.read_bytes()
            magic, n_spk, max_len, style_dim, _ = struct.unpack(pk.VOICES_HEADER_FMT, blob[:64])
            self.assertEqual(magic, pk.MAGIC_VOICES)
            self.assertEqual((n_spk, max_len, style_dim), (2, 510, 256))
            self.assertEqual(len(blob), 64 + 2 * 510 * 256 * 2)


class TestVoicesAndChunking(unittest.TestCase):
    def test_54_voices_and_openai_aliases(self) -> None:
        self.assertEqual(len(kc.VOICE_NAMES), 54)
        self.assertEqual(len(set(kc.VOICE_NAMES)), 54)
        self.assertEqual(kc.resolve_voice("af_heart"), (3, "af_heart"))
        self.assertEqual(kc.resolve_voice("shimmer"), (3, "af_heart"))
        self.assertEqual(kc.resolve_voice("alloy"), (0, "af_alloy"))
        self.assertEqual(kc.resolve_voice("fable"), (25, "bm_fable"))
        self.assertEqual(kc.resolve_voice(3), (3, "af_heart"))
        self.assertEqual(kc.resolve_voice("25"), (25, "bm_fable"))

        meta = kc.describe_voice(25, "bm_fable")
        self.assertEqual(meta["language"], "en-GB")
        self.assertEqual(meta["gender"], "male")

        with self.assertRaises(ValueError):
            kc.resolve_voice("nonexistent_voice")
        with self.assertRaises(ValueError):
            kc.resolve_voice(999)
        with self.assertRaises(ValueError):
            kc.resolve_voice(True)

    def test_sentence_and_clause_chunking(self) -> None:
        self.assertEqual(kc.split_text_chunks("   "), [])
        self.assertEqual(kc.split_text_chunks("Hello   world."), ["Hello world."])

        long_para = (
            "This is the first sentence of a longer paragraph. "
            "Here is a second sentence, with a comma clause, that pushes well beyond the one hundred fifteen character budget for a single chunk! "
            "And finally a short closing sentence."
        )
        chunks = kc.split_text_chunks(long_para, max_chars=115)
        self.assertGreaterEqual(len(chunks), 3)
        for ch in chunks:
            self.assertLessEqual(len(ch), 115)

        unbreakable = "a" * 250
        hard_chunks = kc.split_text_chunks(unbreakable, max_chars=115)
        self.assertEqual([len(c) for c in hard_chunks], [115, 115, 20])

    def test_scaled_phoneme_clamping_and_space_splitting(self) -> None:
        self.assertEqual(kc.max_phonemes_for_frames(220), 135)
        self.assertEqual(kc.max_phonemes_for_frames(300), 135)
        self.assertEqual(kc.max_phonemes_for_frames(160), int(160 * 0.58))
        self.assertEqual(kc.max_phonemes_for_frames(64), 72)

        with tempfile.TemporaryDirectory() as td:
            tok_file = Path(td) / "tokens.txt"
            tok_file.write_text("  16\na 43\nb 44\n", encoding="utf-8")
            ph = kc.EspeakNgPhonemizer(tok_file, eager_load=False)
            # 12 words of "aaaa" separated by spaces -> 59 chars, split at max_phonemes=20 on space boundaries
            ipa = " ".join(["aaaa"] * 12)
            chunks = ph.phonemes_to_token_id_chunks(ipa, max_phonemes=20)
            self.assertGreaterEqual(len(chunks), 3)
            for c in chunks:
                self.assertLessEqual(len(c), 20)
                self.assertNotEqual(c[0], kc.SPACE_TOKEN_ID)
                self.assertNotEqual(c[-1], kc.SPACE_TOKEN_ID)


class TestWavEncoding(unittest.TestCase):
    def test_encode_wav_and_pcm16(self) -> None:
        raw_samples = [-1.5, -1.0, 0.0, 0.5, 1.0, 2.0, float("nan")]
        samples = np.array(raw_samples, dtype=np.float32) if np is not None else raw_samples
        wav_bytes = kc.encode_wav(samples, sample_rate=24_000)
        self.assertEqual(wav_bytes[:4], b"RIFF")
        self.assertEqual(wav_bytes[8:12], b"WAVE")

        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            self.assertEqual(wf.getnchannels(), 1)
            self.assertEqual(wf.getsampwidth(), 2)
            self.assertEqual(wf.getframerate(), 24_000)
            self.assertEqual(wf.getnframes(), len(raw_samples))
            frames = wf.readframes(len(raw_samples))

        pcm = list(struct.unpack(f"<{len(raw_samples)}h", frames))
        self.assertEqual(pcm, [-32767, -32767, 0, 16384, 32767, 32767, 0])

        # Also check pure-Python list fallback matches
        self.assertEqual(kc.encode_pcm16([-1.0, 0.0, 1.0]), struct.pack("<hhh", -32767, 0, 32767))


class TestOpenAIServerContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.engine = MockKokoroEngine()
        cls.server = srv.create_server(cls.engine, host="127.0.0.1", port=0)
        cls.port = cls.server.server_address[1]
        cls.base_url = f"http://127.0.0.1:{cls.port}"
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=2.0)

    def _get_json(self, path: str) -> dict[str, object]:
        with urlopen(f"{self.base_url}{path}", timeout=5) as resp:
            self.assertEqual(resp.status, 200)
            return json.loads(resp.read().decode("utf-8"))

    def test_health_models_and_voices(self) -> None:
        health = self._get_json("/health")
        self.assertEqual(health["status"], "ok")
        self.assertEqual(health["engine"], "kokoro-cuda")
        self.assertEqual(health["voices"], 54)
        self.assertEqual(health["sample_rate"], 24_000)

        models = self._get_json("/v1/models")
        ids = [m["id"] for m in models["data"]]  # type: ignore[index]
        self.assertIn("kokoro-82m", ids)
        self.assertIn("tts-1", ids)

        voices = self._get_json("/v1/audio/voices")
        self.assertEqual(len(voices["voices"]), 54)  # type: ignore[arg-type]
        self.assertEqual(voices["openai_aliases"]["shimmer"], "af_heart")  # type: ignore[index]

    def test_speech_wav_and_pcm(self) -> None:
        req = Request(
            f"{self.base_url}/v1/audio/speech",
            data=json.dumps({
                "model": "kokoro-82m",
                "input": "Hello world.",
                "voice": "shimmer",
                "response_format": "wav",
                "speed": 1.1,
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req, timeout=5) as resp:
            self.assertEqual(resp.status, 200)
            self.assertEqual(resp.headers["Content-Type"], "audio/wav")
            self.assertEqual(resp.headers["X-Kokoro-Voice"], "af_heart")
            body = resp.read()
        self.assertEqual(body[:4], b"RIFF")

        req_pcm = Request(
            f"{self.base_url}/v1/audio/speech",
            data=json.dumps({
                "input": "Raw PCM test.",
                "voice": "fable",
                "response_format": "pcm",
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req_pcm, timeout=5) as resp:
            self.assertEqual(resp.status, 200)
            self.assertEqual(resp.headers["Content-Type"], "audio/pcm")
            self.assertEqual(resp.headers["X-Kokoro-Voice"], "bm_fable")
            pcm_body = resp.read()
        self.assertEqual(len(pcm_body), int(24_000 * 0.25) * 2)

    def test_speech_validation_errors(self) -> None:
        bad_payloads = [
            {"input": "", "voice": "alloy", "response_format": "wav"},
            {"input": "Hi", "voice": "unknown_voice", "response_format": "wav"},
            {"input": "Hi", "voice": "alloy", "response_format": "ogg_invalid"},
            {"input": "Hi", "voice": "alloy", "speed": 9.0, "response_format": "wav"},
        ]
        for payload in bad_payloads:
            req = Request(
                f"{self.base_url}/v1/audio/speech",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(HTTPError) as ctx:
                urlopen(req, timeout=5)
            self.assertEqual(ctx.exception.code, 400)


if __name__ == "__main__":
    unittest.main()
