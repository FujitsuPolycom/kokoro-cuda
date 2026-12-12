// kokoro_cli.cpp - Zero-Python Standalone CLI for kokoro-cuda
//
// Synthesizes 24 kHz 16-bit mono PCM WAV directly via libkokoro_cuda.so.
// Dynamically loads system libespeak-ng.so.1 via dlopen() for text-to-phoneme
// conversion, or accepts pre-phonemized IPA strings via --phonemes.
//
// SPDX-License-Identifier: Apache-2.0

#include "kokoro_cuda.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

static const char* const kVoiceNames[KOKORO_CUDA_NUM_VOICES] = {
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
};

const char* resolve_alias(const std::string& name) {
    if (name == "alloy") return "af_alloy";
    if (name == "echo") return "am_echo";
    if (name == "fable") return "bm_fable";
    if (name == "onyx") return "am_onyx";
    if (name == "nova") return "af_nova";
    if (name == "shimmer") return "af_heart";
    return name.c_str();
}

int find_voice_id(const std::string& raw_name, std::string& resolved_name) {
    std::string lower;
    lower.reserve(raw_name.size());
    for (unsigned char ch : raw_name) lower.push_back((char)std::tolower(ch));
    std::string target = resolve_alias(lower);
    for (int i = 0; i < KOKORO_CUDA_NUM_VOICES; ++i) {
        if (target == kVoiceNames[i]) {
            resolved_name = kVoiceNames[i];
            return i;
        }
    }
    return -1;
}

const char* espeak_lang_for_voice(const std::string& voice_name) {
    if (voice_name.empty()) return "en-us";
    switch (std::tolower((unsigned char)voice_name[0])) {
        case 'a': return "en-us";
        case 'b': return "en-GB-x-rp";
        case 'e': return "es";
        case 'f': return "fr";
        case 'h': return "hi";
        case 'i': return "it";
        case 'j': return "ja";
        case 'p': return "pt-BR";
        case 'z': return "cmn";
        default:  return "en-us";
    }
}

// Decode next UTF-8 codepoint sequence as a substring [pos, next_pos)
size_t utf8_char_len(unsigned char c) {
    if ((c & 0x80u) == 0) return 1;
    if ((c & 0xE0u) == 0xC0u) return 2;
    if ((c & 0xF0u) == 0xE0u) return 3;
    if ((c & 0xF8u) == 0xF0u) return 4;
    return 1;
}

bool load_tokens(const std::string& path, std::unordered_map<std::string, int32_t>& vocab) {
    std::ifstream f(path);
    if (!f) {
        fprintf(stderr, "Error: cannot open tokens file: %s\n", path.c_str());
        return false;
    }
    std::string line;
    while (std::getline(f, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        size_t pos = line.rfind(' ');
        if (pos == std::string::npos || pos == 0) continue;
        std::string tok = line.substr(0, pos);
        int32_t id = (int32_t)std::strtol(line.substr(pos + 1).c_str(), nullptr, 10);
        vocab[tok] = id;
    }
    if (vocab.empty()) {
        fprintf(stderr, "Error: empty token vocabulary in %s\n", path.c_str());
        return false;
    }
    return true;
}

void replace_all(std::string& s, const std::string& from, const std::string& to) {
    size_t pos = 0;
    while ((pos = s.find(from, pos)) != std::string::npos) {
        s.replace(pos, from.size(), to);
        pos += to.size();
    }
}

bool is_kokoro_punct(const std::string& ch) {
    return ch == "," || ch == "." || ch == ";" || ch == ":" || ch == "!" || ch == "?" ||
           ch == "\"" || ch == "(" || ch == ")" ||
           ch == "\xE2\x80\x94" || // —
           ch == "\xE2\x80\xA6" || // …
           ch == "\xE2\x80\x9C" || // “
           ch == "\xE2\x80\x9D";   // ”
}

std::string strip_lang_tags(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    size_t i = 0;
    while (i < s.size()) {
        if (s[i] == '(') {
            size_t j = i + 1;
            bool ok = (j < s.size());
            while (j < s.size() && s[j] != ')') {
                unsigned char c = (unsigned char)s[j];
                if (!(std::isalnum(c) || c == '_' || c == '-')) {
                    ok = false;
                    break;
                }
                ++j;
            }
            if (ok && j < s.size() && s[j] == ')' && j > i + 1) {
                i = j + 1;
                continue;
            }
        }
        out.push_back(s[i++]);
    }
    return out;
}

std::string collapse_spaces(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    bool in_ws = true;
    for (unsigned char c : s) {
        if (std::isspace(c)) {
            if (!in_ws) {
                out.push_back(' ');
                in_ws = true;
            }
        } else {
            out.push_back((char)c);
            in_ws = false;
        }
    }
    if (!out.empty() && out.back() == ' ') out.pop_back();
    return out;
}

struct EspeakApi {
    void* lib = nullptr;
    int (*espeak_Initialize)(int, int, const char*, int) = nullptr;
    int (*espeak_SetVoiceByName)(const char*) = nullptr;
    const char* (*espeak_TextToPhonemes)(const void**, int, int) = nullptr;

    bool load(const char* voice_lang) {
        lib = dlopen("libespeak-ng.so.1", RTLD_LAZY);
        if (!lib) return false;
        espeak_Initialize = (decltype(espeak_Initialize))dlsym(lib, "espeak_Initialize");
        espeak_SetVoiceByName = (decltype(espeak_SetVoiceByName))dlsym(lib, "espeak_SetVoiceByName");
        espeak_TextToPhonemes = (decltype(espeak_TextToPhonemes))dlsym(lib, "espeak_TextToPhonemes");
        if (!espeak_Initialize || !espeak_SetVoiceByName || !espeak_TextToPhonemes) {
            dlclose(lib);
            lib = nullptr;
            return false;
        }
        if (espeak_Initialize(2 /* AUDIO_OUTPUT_SYNCHRONOUS */, 0, nullptr, 0) < 0) {
            dlclose(lib);
            lib = nullptr;
            return false;
        }
        if (espeak_SetVoiceByName(voice_lang) != 0) {
            espeak_SetVoiceByName("en-us");
        }
        return true;
    }

    std::string phonemize(const std::string& text) const {
        std::string norm = text;
        replace_all(norm, "\xE2\x80\x99", "'");         // ’ -> '
        replace_all(norm, "\xE2\x80\x98", "'");         // ‘ -> '
        replace_all(norm, "\xE2\x80\x93", "\xE2\x80\x94"); // – -> —
        replace_all(norm, "...", "\xE2\x80\xA6");       // ... -> …

        // Split into alternating non-punctuation and punctuation runs
        std::vector<std::pair<std::string, bool>> parts;
        size_t i = 0;
        while (i < norm.size()) {
            size_t len = utf8_char_len((unsigned char)norm[i]);
            if (i + len > norm.size()) len = norm.size() - i;
            std::string ch = norm.substr(i, len);
            bool p = is_kokoro_punct(ch);
            if (!parts.empty() && parts.back().second == p) {
                parts.back().first += ch;
            } else {
                parts.emplace_back(ch, p);
            }
            i += len;
        }

        std::string out;
        for (const auto& kv : parts) {
            const std::string& part = kv.first;
            if (part.empty()) continue;
            if (kv.second) {
                out += part;
                continue;
            }
            bool all_ws = true;
            for (unsigned char c : part) {
                if (!std::isspace(c)) { all_ws = false; break; }
            }
            if (all_ws) {
                out += " ";
                continue;
            }
            const void* ptr = part.c_str();
            std::string segs;
            while (ptr && *(const char*)ptr != '\0') {
                const char* res = espeak_TextToPhonemes(&ptr, 1 /* UTF8 */, 2 /* IPA */);
                if (res && res[0] != '\0') {
                    if (!segs.empty()) segs.push_back(' ');
                    segs += res;
                }
            }
            std::string cleaned = collapse_spaces(strip_lang_tags(segs));
            if (!cleaned.empty()) {
                if (std::isspace((unsigned char)part.front())) out.push_back(' ');
                out += cleaned;
                if (std::isspace((unsigned char)part.back())) out.push_back(' ');
            }
        }
        return collapse_spaces(out);
    }

    ~EspeakApi() {
        if (lib) dlclose(lib);
    }
};

std::vector<std::vector<int32_t>> phonemes_to_chunks(
    const std::string& phonemes,
    const std::unordered_map<std::string, int32_t>& vocab,
    int max_phonemes)
{
    std::vector<int32_t> ids;
    size_t i = 0;
    while (i < phonemes.size()) {
        size_t len = utf8_char_len((unsigned char)phonemes[i]);
        if (i + len > phonemes.size()) len = phonemes.size() - i;
        std::string ch = phonemes.substr(i, len);
        auto it = vocab.find(ch);
        if (it != vocab.end()) {
            ids.push_back(it->second);
        }
        i += len;
    }

    std::vector<std::vector<int32_t>> chunks;
    if (ids.empty()) return chunks;
    if ((int)ids.size() <= max_phonemes) {
        chunks.push_back(std::move(ids));
        return chunks;
    }

    const int32_t kSpaceId = 16;
    size_t start = 0;
    size_t n = ids.size();
    while (start < n) {
        size_t end = std::min(start + (size_t)max_phonemes, n);
        if (end < n) {
            size_t split_at = start;
            for (size_t idx = end; idx > start; --idx) {
                if (ids[idx - 1] == kSpaceId) {
                    split_at = idx;
                    break;
                }
            }
            if (split_at > start) end = split_at;
        }
        size_t s = start, e = end;
        while (s < e && ids[s] == kSpaceId) ++s;
        while (e > s && ids[e - 1] == kSpaceId) --e;
        if (s < e) {
            chunks.emplace_back(ids.begin() + s, ids.begin() + e);
        }
        start = end;
    }
    return chunks;
}

bool write_wav_pcm16(const std::string& path, const std::vector<float>& samples, uint32_t sample_rate) {
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) {
        fprintf(stderr, "Error: cannot open output WAV for writing: %s\n", path.c_str());
        return false;
    }
    const uint16_t num_channels = 1;
    const uint16_t bits_per_sample = 16;
    const uint32_t data_bytes = (uint32_t)(samples.size() * sizeof(int16_t));
    const uint32_t riff_size = 36u + data_bytes;
    const uint32_t fmt_size = 16u;
    const uint16_t audio_format = 1u;
    const uint32_t byte_rate = sample_rate * num_channels * (bits_per_sample / 8u);
    const uint16_t block_align = num_channels * (bits_per_sample / 8u);

    fwrite("RIFF", 1, 4, f);
    fwrite(&riff_size, 4, 1, f);
    fwrite("WAVE", 1, 4, f);
    fwrite("fmt ", 1, 4, f);
    fwrite(&fmt_size, 4, 1, f);
    fwrite(&audio_format, 2, 1, f);
    fwrite(&num_channels, 2, 1, f);
    fwrite(&sample_rate, 4, 1, f);
    fwrite(&byte_rate, 4, 1, f);
    fwrite(&block_align, 2, 1, f);
    fwrite(&bits_per_sample, 2, 1, f);
    fwrite("data", 1, 4, f);
    fwrite(&data_bytes, 4, 1, f);

    std::vector<int16_t> pcm(samples.size());
    for (size_t i = 0; i < samples.size(); ++i) {
        float v = samples[i];
        if (!std::isfinite(v)) v = 0.0f;
        if (v > 1.0f) v = 1.0f;
        if (v < -1.0f) v = -1.0f;
        pcm[i] = (int16_t)lrintf(v * 32767.0f);
    }
    fwrite(pcm.data(), sizeof(int16_t), pcm.size(), f);
    fclose(f);
    return true;
}

void print_usage(const char* prog) {
    printf("kokoro-cli v%s - Zero-Python Kokoro-82M CUDA TTS (libcuda.so.1 only)\n\n", KOKORO_CUDA_VERSION_STR);
    printf("Usage:\n");
    printf("  %s --weights <kokoro_fp16.bin> --voices <voices_fp16.bin> --tokens <tokens.txt> [options] \"Text to speak\"\n\n", prog);
    printf("Options:\n");
    printf("  --weights <path>    Packed FP16/FP32 Kokoro-82M weights binary\n");
    printf("  --voices <path>     Packed FP16 voices binary\n");
    printf("  --tokens <path>     Kokoro phoneme token vocabulary (tokens.txt)\n");
    printf("  --voice <name>      Voice name or OpenAI alias (default: af_heart)\n");
    printf("  --voice-id <int>    Numeric voice ID in [0, 53] (overrides --voice)\n");
    printf("  --speed <float>     Speaking rate multiplier (default: 1.0)\n");
    printf("  --max-frames <int>  Static GPU scratchpad frame capacity [64..600] (default: 220)\n");
    printf("  --out <path>        Output 24 kHz 16-bit mono WAV path (default: out.wav)\n");
    printf("  --phonemes <ipa>    Pre-phonemized IPA string (bypasses libespeak-ng.so.1)\n");
    printf("  --deterministic     Disable stochastic noise in harmonic source module\n");
    printf("  --list-voices       List all 54 built-in Kokoro voices and exit\n");
    printf("  -h, --help          Show this help message\n");
}

} // namespace

int main(int argc, char** argv) {
    std::string weights_path;
    std::string voices_path;
    std::string tokens_path;
    std::string voice_name = "af_heart";
    int voice_id = -1;
    float speed = 1.0f;
    int max_frames = KOKORO_CUDA_DEFAULT_FRAMES;
    std::string out_path = "out.wav";
    std::string phonemes_arg;
    bool deterministic = false;
    std::string text;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char* opt) -> const char* {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: %s requires a value\n", opt);
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "-h" || a == "--help") {
            print_usage(argv[0]);
            return 0;
        } else if (a == "--list-voices") {
            for (int v = 0; v < KOKORO_CUDA_NUM_VOICES; ++v) {
                printf("%2d  %s\n", v, kVoiceNames[v]);
            }
            return 0;
        } else if (a == "--weights") {
            weights_path = need("--weights");
        } else if (a == "--voices") {
            voices_path = need("--voices");
        } else if (a == "--tokens") {
            tokens_path = need("--tokens");
        } else if (a == "--voice") {
            voice_name = need("--voice");
        } else if (a == "--voice-id") {
            voice_id = (int)std::strtol(need("--voice-id"), nullptr, 10);
        } else if (a == "--speed") {
            speed = std::strtof(need("--speed"), nullptr);
        } else if (a == "--max-frames") {
            max_frames = (int)std::strtol(need("--max-frames"), nullptr, 10);
        } else if (a == "--out") {
            out_path = need("--out");
        } else if (a == "--phonemes") {
            phonemes_arg = need("--phonemes");
        } else if (a == "--deterministic") {
            deterministic = true;
        } else if (!a.empty() && a[0] == '-') {
            fprintf(stderr, "Error: unknown option '%s'\n", a.c_str());
            return 2;
        } else {
            if (!text.empty()) text.push_back(' ');
            text += a;
        }
    }

    if (weights_path.empty() || voices_path.empty() || tokens_path.empty()) {
        fprintf(stderr, "Error: --weights, --voices, and --tokens are required.\n\n");
        print_usage(argv[0]);
        return 2;
    }
    if (phonemes_arg.empty() && text.empty()) {
        fprintf(stderr, "Error: provide input text or --phonemes.\n");
        return 2;
    }

    std::string resolved_voice;
    if (voice_id >= 0) {
        if (voice_id >= KOKORO_CUDA_NUM_VOICES) {
            fprintf(stderr, "Error: --voice-id %d out of range [0, %d]\n", voice_id, KOKORO_CUDA_NUM_VOICES - 1);
            return 2;
        }
        resolved_voice = kVoiceNames[voice_id];
    } else {
        voice_id = find_voice_id(voice_name, resolved_voice);
        if (voice_id < 0) {
            fprintf(stderr, "Error: unknown voice '%s' (run --list-voices)\n", voice_name.c_str());
            return 2;
        }
    }

    std::unordered_map<std::string, int32_t> vocab;
    if (!load_tokens(tokens_path, vocab)) return 1;

    std::string phonemes = phonemes_arg;
    if (phonemes.empty()) {
        EspeakApi espeak;
        const char* lang = espeak_lang_for_voice(resolved_voice);
        if (!espeak.load(lang)) {
            fprintf(stderr, "Error: libespeak-ng.so.1 not available for text phonemization.\n"
                            "Install espeak-ng (e.g. `sudo apt install libespeak-ng1`) or pass `--phonemes \"...\"`.\n");
            return 1;
        }
        phonemes = espeak.phonemize(text);
    }

    int max_phonemes = (max_frames >= 220)
        ? 135
        : std::max(72, std::min(135, (int)(max_frames * 0.58)));
    auto chunks = phonemes_to_chunks(phonemes, vocab, max_phonemes);
    if (chunks.empty()) {
        fprintf(stderr, "Error: input produced zero valid Kokoro phoneme tokens.\n");
        return 1;
    }

    kokoro_engine_t* engine = kokoro_create(
        weights_path.c_str(), voices_path.c_str(), KOKORO_CUDA_MAX_TOKENS, max_frames);
    if (!engine) {
        fprintf(stderr, "Error: kokoro_create failed: %s\n", kokoro_last_error());
        return 1;
    }
    if (deterministic) kokoro_set_deterministic(engine, 1);

    size_t weights_bytes = 0, scratch_bytes = 0;
    kokoro_get_mem_info(engine, &weights_bytes, &scratch_bytes);
    int max_samples = kokoro_get_max_samples(engine);
    std::vector<float> chunk_buf((size_t)max_samples);
    std::vector<float> all_samples;

    double total_ms = 0.0;
    for (size_t ci = 0; ci < chunks.size(); ++ci) {
        double chunk_ms = 0.0;
        int ns = kokoro_synthesize(
            engine,
            chunks[ci].data(),
            (int)chunks[ci].size(),
            voice_id,
            speed,
            chunk_buf.data(),
            max_samples,
            &chunk_ms);
        if (ns <= 0) {
            fprintf(stderr, "Error: kokoro_synthesize failed on chunk %zu: %s\n", ci, kokoro_last_error());
            kokoro_destroy(engine);
            return 1;
        }
        total_ms += chunk_ms;
        all_samples.insert(all_samples.end(), chunk_buf.begin(), chunk_buf.begin() + ns);
    }

    bool ok = write_wav_pcm16(out_path, all_samples, KOKORO_CUDA_SAMPLE_RATE);
    kokoro_destroy(engine);
    if (!ok) return 1;

    double audio_s = (double)all_samples.size() / (double)KOKORO_CUDA_SAMPLE_RATE;
    double rtfx = (total_ms > 0.0) ? (audio_s / (total_ms / 1000.0)) : 0.0;
    printf("kokoro-cli: voice=%s (id=%d) chunks=%zu samples=%zu (%.2fs @ %dHz) "
           "synth=%.1fms (%.2fx RTFx) gpu_mem=%.1f+%.1f MiB -> %s\n",
           resolved_voice.c_str(), voice_id, chunks.size(), all_samples.size(),
           audio_s, KOKORO_CUDA_SAMPLE_RATE, total_ms, rtfx,
           (double)weights_bytes / (1024.0 * 1024.0),
           (double)scratch_bytes / (1024.0 * 1024.0),
           out_path.c_str());
    return 0;
}
