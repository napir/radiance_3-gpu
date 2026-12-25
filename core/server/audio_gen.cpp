/* audio_gen.cpp -- POST /v1/audio/speech over an audio generator (core/gen/audio_driver.h): music
 * from a description and lyrics, or speech from text and a description of the voice.
 *
 * The request is OpenAI's speech request: `input` is the text the audio carries (a song's lyrics,
 * as SGLang-Omni reads it for a music model, or the words to speak) and `instructions` describes
 * it (the piece, or the voice). A model with a template for requests without instructions takes
 * them as optional. `voice` is a name the plugin turns into its own text for the template's
 * `{voice}`, and is ignored by a template without that slot (the instructions say who sings or
 * speaks); `language`, for a template with `{language}`, is written into its text there and is
 * refused by any other. `speed` must be 1. The length is `max_new_tokens`, in the model's frames as SGLang-Omni counts
 * it, or `duration` in seconds; without either the audio may run to the model's longest, and the
 * model usually ends it before that. Also read: `seed` (-1 or absent picks one),
 * `guidance_scale` (the model's guidance: the denoiser's for a music model, the frame model's for
 * a speech one) and, for a model with a denoiser, `num_inference_steps`.
 *
 * References, for a model that clones a voice (RadAudioGenDecl::tmpl_ref): `references` is an
 * array of {"audio", "text"}, a clip of the voice (a data: URL or the base64 of an audio file,
 * decoded to mono at the model's rate and padded to whole frames) and what it says; at most the
 * model's count of them and seconds together. The prompt is then the references' template, each
 * reference rendered from the model's item, its transcript and a row a frame of its clip; or, for
 * a template with `{ref_text}` and `{ref_audio}`, the transcripts at the one and the clips' frames
 * at the other.
 *
 * The voice library (--voice-dir), audio.cpp's layout: a `voice` naming one of its `<name>.wav`
 * clips, on a model that clones a voice and a request without references of its own, is that clip
 * and the transcript its `<name>|<transcript>` line of `prompt_text` gives, the request's one
 * reference; the model's own voice of that name is not asked for. GET /v1/audio/voices lists the
 * library's voices that have both, and the model's own apart.
 *
 * Pieces: a model that reads a passage best a few clauses at a time (RadAudioGenDecl::split_words)
 * has its input cut at its clauses, packed into pieces of at most that many words, each piece its
 * own generation, one after the other, the audio one response; `split_granularity` "none",
 * "sentence" or "clause" chooses for the request (any model; packed only where the model packs).
 * The length (`max_new_tokens`, `duration`) is each piece's, and piece i's seed the response's
 * plus i. A voice the instructions describe is held across the pieces of a model with directed
 * references: each after the first takes the first piece and its text as its reference, as Ming's
 * own frontend does.
 *
 * Prompt: the plugin's template with its slots filled, each text first rewritten by the plugin
 * into the form the model was trained on (rad_arch_text_prepare). The template is tokenised with
 * its special tokens and the texts without, so a caller cannot write the model's control tokens
 * into a lyric; a model that declares `input_special` has its input tokenised with them too (its
 * speaker tags), its prepare() refusing the control tokens. A model that declares the
 * unconditional branch's own template gets that one rendered from the same texts.
 *
 * Response: the whole piece, once it is finished, as `response_format` wav (16-bit PCM, the
 * model's rate and channels) or pcm (the same samples raw, little-endian). Streamed as the
 * vocoder plays each window, in two forms (vLLM-Omni's reading of OpenAI's `stream_format`):
 * `stream_format` "audio" sends the bytes themselves as they are made (a wav's header then states
 * no length, as a stream's cannot), and `stream` true or `stream_format` "sse" sends Server-Sent
 * Events, `speech.audio.delta` with a chunk of base64 PCM and `speech.audio.done` with the usage,
 * or `speech.audio.error`.
 */
#include "server.h"
#include "media_req.h"
#include "oai.h"
#include "text_split.h"
#include "front.h"
#include "speech_align.h"

#include "gen/audio.h"
#include "mm/media.h"
#include "rad_internal.h"

#include "util/json.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <random>

namespace rad {
namespace server {

namespace {

/* The `response_format` values a response may take. */
const std::vector<std::string> kSpeechFormats = { "wav", "pcm" };

void put_le(std::string* s, uint32_t v, int bytes) {
    for (int i = 0; i < bytes; ++i) s->push_back((char)((v >> (8 * i)) & 0xff));
}

/* A voice of the library is a file's own name there, never a path out of it. */
bool library_name(const std::string& n) {
    return !n.empty() && n != "." && n != ".." &&
           n.find_first_of(std::string("/\\\0", 3)) == std::string::npos;
}

/* The library's transcripts: `prompt_text`'s `<name>|<transcript>` lines, a name's trailing
 * blanks and a line's CR dropped (audio.cpp reads the same file). */
std::map<std::string, std::string> library_texts(const std::string& dir) {
    std::map<std::string, std::string> out;
    std::ifstream f(std::filesystem::path(dir) / "prompt_text");
    std::string line;
    while (std::getline(f, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        const size_t bar = line.find('|');
        if (bar == std::string::npos) continue;
        std::string name = line.substr(0, bar);
        while (!name.empty() && std::isspace((unsigned char)name.back())) name.pop_back();
        out.emplace(name, line.substr(bar + 1));
    }
    return out;
}

}  /* namespace */

/* Samples in [-1, 1] as 16-bit PCM, as libsndfile writes float data to PCM_16 (scaled by 32767,
 * rounded, clipped). */
void append_pcm16(const std::vector<float>& x, std::string* out) {
    const size_t at = out->size();
    out->resize(at + 2 * x.size());
    char* p = &(*out)[at];
    for (size_t i = 0; i < x.size(); ++i) {
        const float v = std::min(1.0f, std::max(-1.0f, x[i]));
        const int16_t q = (int16_t)std::lrint(v * 32767.0f);
        std::memcpy(p + 2 * i, &q, 2);
    }
}

/* A RIFF/WAVE header for `bytes` of 16-bit PCM; -1 states no length, as a stream's header must,
 * with both sizes at their largest (how ffmpeg and libsndfile read a WAV of unknown length). */
std::string wav_header(int64_t bytes, int64_t rate, int64_t channels) {
    std::string h;
    h += "RIFF";
    put_le(&h, bytes < 0 ? 0xffffffffu : (uint32_t)(36 + bytes), 4);
    h += "WAVEfmt ";
    put_le(&h, 16, 4);
    put_le(&h, 1, 2);                                     /* PCM */
    put_le(&h, (uint32_t)channels, 2);
    put_le(&h, (uint32_t)rate, 4);
    put_le(&h, (uint32_t)(rate * channels * 2), 4);       /* byte rate */
    put_le(&h, (uint32_t)(channels * 2), 2);              /* block align */
    put_le(&h, 16, 2);                                    /* bits a sample */
    h += "data";
    put_le(&h, bytes < 0 ? 0xffffffffu : (uint32_t)bytes, 4);
    return h;
}

/* The request's description of the audio, `text` its input: the instructions, the tempo, the
 * length, the denoiser's steps, the guidance and the seed, and the prompt rendered from the
 * model's templates. */
int Server::speech_request(const json& body, const std::string& text,
                           std::unique_ptr<gen::AudioRequest>* out, ApiError* err,
                           const SpeechRef* held) {
    const AudioGenInfo& info = deps_.audio->info();
    auto fail = [&](ApiError e) {
        *err = std::move(e);
        return -1;
    };
    auto str = [&](const char* k, std::string* v) -> int {
        if (!body.contains(k) || body[k].is_null()) return 0;
        if (!body[k].is_string()) return -1;
        *v = body[k].get<std::string>();
        return 1;
    };
    auto blank = [](const std::string& t) {
        return t.find_first_not_of(" \t\r\n") == std::string::npos;
    };
    std::string inst;
    const int has_inst = str("instructions", &inst);
    if (has_inst < 0) return fail(err_bad("instructions", "expected a string"));
    if (has_inst > 0 && blank(inst)) inst.clear();
    if (inst.empty() && info.tmpl_plain.empty())
        return fail(err_bad("instructions", "this model needs instructions, as a non-empty "
                                            "string: for a song its genre, mood, vocals and "
                                            "instruments"));
    if (!inst.empty() && info.tmpl.empty())
        return fail(err_unsupported("instructions", "this model takes no instructions; its "
                                                    "direction is written in the input"));
    if (body.contains("speed") && !body["speed"].is_null() &&
        !(body["speed"].is_number() && body["speed"].get<double>() == 1.0))
        return fail(err_unsupported("speed", "this model keeps its own tempo; the instructions "
                                             "set it"));

    auto r = std::make_unique<gen::AudioRequest>();
    /* The length: frames, or seconds, or the model's longest. */
    const bool has_frames = body.contains("max_new_tokens") && !body["max_new_tokens"].is_null();
    const bool has_dur = body.contains("duration") && !body["duration"].is_null();
    if (has_frames && has_dur)
        return fail(err_bad("duration", "give max_new_tokens or duration, not both"));
    r->max_frames = info.max_frames;
    if (has_frames) {
        if (!body["max_new_tokens"].is_number_integer() ||
            body["max_new_tokens"].get<int64_t>() < 1 ||
            body["max_new_tokens"].get<int64_t>() > info.max_frames)
            return fail(err_bad("max_new_tokens", "expected an integer in 1.." +
                                    std::to_string(info.max_frames) + " (frames, " +
                                    rad::fmt("%g", (double)info.frame_rate_num /
                                                       (double)info.frame_rate_den) +
                                    " a second)"));
        r->max_frames = body["max_new_tokens"].get<int64_t>();
    }
    if (has_dur) {
        const double max_s = (double)info.max_frames * info.frame_rate_den / info.frame_rate_num;
        if (!body["duration"].is_number() || !(body["duration"].get<double>() > 0) ||
            body["duration"].get<double>() > max_s)
            return fail(err_bad("duration", "expected seconds in (0, " +
                                    std::to_string((int64_t)max_s) + "]"));
        r->max_frames = std::max<int64_t>(
            1, std::min<int64_t>(info.max_frames,
                                 (int64_t)std::ceil(body["duration"].get<double>() *
                                                    info.frame_rate_num / info.frame_rate_den)));
    }
    if (body.contains("num_inference_steps") && !body["num_inference_steps"].is_null()) {
        if (info.default_steps <= 0)
            return fail(err_unsupported("num_inference_steps", "this model has no denoiser"));
        if (!body["num_inference_steps"].is_number_integer() ||
            body["num_inference_steps"].get<int64_t>() < 1 ||
            body["num_inference_steps"].get<int64_t>() > 1000)
            return fail(err_bad("num_inference_steps", "expected an integer in 1..1000"));
        r->steps = (int32_t)body["num_inference_steps"].get<int64_t>();
    }
    if (body.contains("guidance_scale") && !body["guidance_scale"].is_null()) {
        if (!body["guidance_scale"].is_number() || !(body["guidance_scale"].get<double>() >= 1.0) ||
            body["guidance_scale"].get<double>() > 30.0)
            return fail(err_bad("guidance_scale", "expected a number in [1, 30]"));
        if (info.branches == 1 && info.default_cfg == 1.0 &&
            body["guidance_scale"].get<double>() != 1.0)
            return fail(err_unsupported("guidance_scale", "this model runs without guidance"));
        r->cfg = (float)body["guidance_scale"].get<double>();
    }
    bool seed_given = false;
    if (body.contains("seed") && !body["seed"].is_null()) {
        if (!body["seed"].is_number_integer()) return fail(err_bad("seed", "expected an integer"));
        r->seed = (uint64_t)body["seed"].get<int64_t>();
        seed_given = body["seed"].is_number_unsigned() || body["seed"].get<int64_t>() != -1;
    }
    if (!seed_given) {
        /* 53 bits, as the images endpoints choose one: JavaScript reads a number as a double. */
        std::random_device rd;
        r->seed = (((uint64_t)rd() << 32) ^ rd()) & (((uint64_t)1 << 53) - 1);
    }

    /* ---- the references: a clip of a voice and what it says, each */
    struct Ref { std::string text; int64_t frames = 0; };
    std::vector<Ref> refs;
    const int64_t hop = std::max<int64_t>(1, info.ref_hop);
    /* A clip, mono at the model's rate, and its transcript: padded to whole frames within what is
     * left of the budget. */
    auto add_ref = [&](const std::string& at, std::vector<float> pcm, const std::string& said) {
        const int64_t left = info.ref_max_samples - (int64_t)r->ref_audio.size();
        if (pcm.empty()) return fail(err_bad(at + ".audio", "the clip holds no audio"));
        const int64_t padded = ((int64_t)pcm.size() + hop - 1) / hop * hop;
        if (padded > left)
            return fail(err_bad(at + ".audio", "the references hold more than " +
                                                   rad::fmt("%g", (double)info.ref_max_samples /
                                                                      (double)info.ref_rate) +
                                                   " seconds together; this model takes no "
                                                   "more"));
        r->ref_len.push_back((int32_t)pcm.size());
        if (info.ref_pad_left) pcm.insert(pcm.begin(), (size_t)padded - pcm.size(), 0.0f);
        else pcm.resize((size_t)padded, 0.0f);
        r->ref_audio.insert(r->ref_audio.end(), pcm.begin(), pcm.end());
        r->ref_cu.push_back((int32_t)r->ref_audio.size());
        Ref ref;
        std::string why;
        if (deps_.audio->prepare(RAD_TEXT_REFERENCE, said, &ref.text, &why) < 0)
            return fail(err_bad(at + ".text", why));
        ref.frames = padded / hop;
        refs.push_back(std::move(ref));
        return 0;
    };
    if (body.contains("references") && !body["references"].is_null()) {
        const json& rs = body["references"];
        if (!rs.is_array())
            return fail(err_bad("references", "expected an array of {\"audio\", \"text\"}"));
        if (!rs.empty() && info.tmpl_ref.empty())
            return fail(err_unsupported("references", "this model takes no reference audio; its "
                                                      "voice is described in the input"));
        if ((int64_t)rs.size() > info.ref_max)
            return fail(err_bad("references", "at most " + std::to_string(info.ref_max) +
                                                  " references a request"));
        r->ref_cu.assign(1, 0);
        for (size_t i = 0; i < rs.size(); ++i) {
            const std::string at = "references[" + std::to_string(i) + "]";
            const json& e = rs[i];
            if (!e.is_object())
                return fail(err_bad(at, "expected an object {\"audio\", \"text\"}"));
            for (auto it = e.begin(); it != e.end(); ++it)
                if (it.key() != "audio" && it.key() != "text")
                    return fail(err_bad(at + "." + it.key(), "a reference is its audio and its "
                                                             "text"));
            if (!e.contains("audio") || !e["audio"].is_string())
                return fail(err_bad(at + ".audio", "the clip is required, as a data: URL or "
                                                   "base64 of an audio file"));
            if (!e.contains("text") || !e["text"].is_string() || blank(e["text"].get<std::string>()))
                return fail(err_bad(at + ".text", "the clip's transcript is required, as a "
                                                  "non-empty string"));
            /* The file: a data: URL, or its base64 alone (as fish-speech's server takes it). */
            const std::string& a = e["audio"].get_ref<const std::string&>();
            std::vector<uint8_t> bytes;
            ApiError ue;
            if (decode_base64_or_data_url(a, at + ".audio", &bytes, &ue) < 0) return fail(ue);
            /* Mono at the model's rate; one sample past what is left of the budget is decoded,
             * so a clip too long is refused rather than cut. */
            const int64_t left = info.ref_max_samples - (int64_t)r->ref_audio.size();
            std::vector<float> pcm;
            std::string dwhy;
            if (left < hop)
                return fail(err_bad(at + ".audio", "the references are longer than this model "
                                                   "takes"));
            if (mm::decode_audio(bytes.data(), bytes.size(), (int32_t)info.ref_rate, left + 1,
                                 &pcm, &dwhy) < 0)
                return fail(err_bad(at + ".audio", "the clip could not be used: " + dwhy));
            if (add_ref(at, std::move(pcm), e["text"].get<std::string>()) < 0) return -1;
        }
        if (refs.empty()) r->ref_cu.clear(), r->ref_len.clear();
    }
    /* A voice of the library: its clip and its transcript, the request's one reference.
     * When `held` already carries the decoded library clip (multi-piece speech), reuse it so
     * every piece clones the exact same audio without re-reading disk. */
    const std::string lib = library_voice(body);
    if (!lib.empty() && !held) {
        const std::string name = body["voice"].get<std::string>();
        const auto texts = library_texts(opt_.voice_dir);
        const auto said = texts.find(name);
        if (said == texts.end() || blank(said->second))
            return fail(err_bad("voice", "the voice library has no transcript for '" + name +
                                             "': prompt_text needs a line '" + name +
                                             "|<what the clip says>'"));
        constexpr uintmax_t kMaxVoiceFileBytes = 64ull << 20;
        std::error_code fsec;
        const uintmax_t fsz = std::filesystem::file_size(lib, fsec);
        if (fsec || fsz > kMaxVoiceFileBytes)
            return fail(err_bad("voice", "the voice library's clip for '" + name +
                                             "' is unreadable or exceeds 64 MiB"));
        std::ifstream f(lib, std::ios::binary);
        std::vector<uint8_t> bytes((size_t)fsz);
        if (fsz > 0 && !f.read((char*)bytes.data(), (std::streamsize)fsz))
            return fail(err_bad("voice", "the voice library's clip for '" + name +
                                             "' could not be read"));
        std::vector<float> pcm;
        std::string dwhy;
        if (mm::decode_audio(bytes.data(), bytes.size(), (int32_t)info.ref_rate,
                             info.ref_max_samples + 1, &pcm, &dwhy) < 0)
            return fail(err_bad("voice", "the voice library's clip for '" + name +
                                             "' could not be used: " + dwhy));
        r->ref_cu.assign(1, 0);
        if (add_ref("voice", std::move(pcm), said->second) < 0) return -1;
    }
    /* A clip handed over whole (a long input's first piece, holding its voice for the rest). */
    if (held && refs.empty()) {
        if (info.tmpl_ref.empty())
            return fail(err_unsupported("references", "this model takes no reference audio"));
        r->ref_cu.assign(1, 0);
        if (add_ref("references[0]", held->samples, held->text) < 0) return -1;
    }
    const bool ref_direction = !refs.empty() && !inst.empty();
    if (ref_direction && info.tmpl_ref_instruct.empty())
        return fail(err_unsupported("instructions", "a request with references takes no "
                                                    "instructions; the clips set the voice"));
    /* A model whose negative template omits the reference has not declared reference CFG.
     * In particular Breeze's ref_clone_tata is an unguided continuation, not voice design. */
    if (!refs.empty() && info.branches != 1 && r->cfg > 1.0f &&
        (!ref_direction || info.neg_tmpl_ref.empty()))
        return fail(err_unsupported("guidance_scale", "voice cloning requires guidance_scale 1; "
                                                     "this model has no guided reference template"));

    /* ---- the prompt */
    const std::string& tmpl = ref_direction ? info.tmpl_ref_instruct
                              : !refs.empty() ? info.tmpl_ref
                              : inst.empty()  ? info.tmpl_plain
                                              : info.tmpl;
    std::string i2, t2, v2, l2, why;
    if (!inst.empty() && deps_.audio->prepare(RAD_TEXT_INSTRUCTIONS, inst, &i2, &why) < 0)
        return fail(err_bad("instructions", why));
    if (deps_.audio->prepare(RAD_TEXT_INPUT, text, &t2, &why) < 0)
        return fail(err_bad("input", why));
    /* The voice fills a template's {voice} with the plugin's text for it (empty: its default);
     * a template without the slot plays its own voice whatever is asked, as OpenAI's clients
     * always send one. */
    if (lib.empty() && tmpl.find("{voice}") != std::string::npos && body.contains("voice") &&
        !body["voice"].is_null()) {
        if (!body["voice"].is_string()) return fail(err_bad("voice", "expected a string"));
        if (deps_.audio->prepare(RAD_TEXT_VOICE, body["voice"].get<std::string>(), &v2, &why) < 0)
            return fail(err_bad("voice", why));
    }
    /* The language is written into the template's text at {language}: the model tokenises it
     * with the words around it. */
    std::string lang;
    const int has_lang = str("language", &lang);
    if (has_lang < 0) return fail(err_bad("language", "expected a string"));
    if (has_lang > 0 && !blank(lang)) {
        if (tmpl.find("{language}") == std::string::npos)
            return fail(err_unsupported("language", "this model takes no language; it speaks "
                                                    "the input's own"));
        if (deps_.audio->prepare(RAD_TEXT_LANGUAGE, lang, &l2, &why) < 0)
            return fail(err_bad("language", why));
    }
    auto encode = [&](const std::string& t, bool special, std::vector<int32_t>* ids_out) {
        if (t.empty()) return;
        const auto ids = deps_.tok->encode(t, false, /*parse_special=*/special);
        ids_out->insert(ids_out->end(), ids.begin(), ids.end());
    };
    auto subst = [](std::string t, const std::string& key, const std::string& v) {
        for (size_t p = t.find(key); p != std::string::npos; p = t.find(key, p + v.size()))
            t.replace(p, key.size(), v);
        return t;
    };
    /* One reference (ref_item): its header, the transcript in it, tokenised as one segment with
     * its special tokens (the speaker tags prepare() allows), a row a frame of its clip, and what
     * follows the clip as another segment. */
    auto render_ref = [&](size_t i, std::vector<int32_t>* ids_out,
                          std::vector<int32_t>* frame_map, int64_t& frame0) {
        static const std::string kAudio = "{audio}";
        const std::string idx = std::to_string(i + 1);
        const size_t a = info.ref_item.find(kAudio);
        encode(subst(subst(info.ref_item.substr(0, a), "{index}", idx), "{text}", refs[i].text),
               true, ids_out);
        frame_map->resize(ids_out->size(), -1);
        for (int64_t f = 0; f < refs[i].frames; ++f) {
            ids_out->push_back(0);
            frame_map->push_back((int32_t)(frame0 + f));
        }
        frame0 += refs[i].frames;
        encode(subst(info.ref_item.substr(a + kAudio.size()), "{index}", idx), true, ids_out);
    };
    /* A template a segment at a time: its own text with special tokens, each slot without. */
    auto render = [&](const std::string& t0, std::vector<int32_t>* ids_out,
                      std::vector<int32_t>* frame_map) {
        enum { kInst, kInput, kRefs, kVoice, kRefText, kRefAudio, kN };
        static const std::string kSlot[kN] = { "{instructions}", "{input}", "{references}",
                                               "{voice}", "{ref_text}", "{ref_audio}" };
        const std::string t = subst(t0, "{language}", l2);
        size_t at = 0;
        int64_t frame0 = 0;
        while (at <= t.size()) {
            size_t p = std::string::npos;
            int k = -1;
            for (int s = 0; s < kN; ++s)
                if (const size_t q = t.find(kSlot[s], at); q < p) {
                    p = q;
                    k = s;
                }
            encode(t.substr(at, p == std::string::npos ? std::string::npos : p - at), true,
                   ids_out);
            if (p == std::string::npos) break;
            at = p + kSlot[k].size();
            switch (k) {
            case kRefs:
                for (size_t i = 0; i < refs.size(); ++i) render_ref(i, ids_out, frame_map, frame0);
                break;
            /* A transcript apart from its clip: its own segment, keeping special tokens only when
             * input_special allows them (matching {input}); the clips' frames sit at {ref_audio}. */
            case kRefText:
                for (const Ref& ref : refs) encode(ref.text, info.input_special, ids_out);
                break;
            case kRefAudio:
                if (!frame_map) break;
                frame_map->resize(ids_out->size(), -1);
                for (const Ref& ref : refs)
                    for (int64_t f = 0; f < ref.frames; ++f) {
                        ids_out->push_back(0);
                        frame_map->push_back((int32_t)frame0++);
                    }
                break;
            /* The plugin's own text for the voice, with its special tokens. */
            case kVoice: encode(v2, true, ids_out); break;
            /* The input keeps its special tokens only for a model that asks (its speaker tags);
             * the plugin's prepare() has refused the ones a caller may not write. */
            case kInst: encode(i2, false, ids_out); break;
            default: encode(t2, info.input_special, ids_out); break;
            }
        }
        if (frame_map) frame_map->resize(ids_out->size(), -1);
    };
    render(tmpl, &r->tokens, refs.empty() ? nullptr : &r->ref_frame);
    if (ref_direction && !info.neg_tmpl_ref.empty())
        render(info.neg_tmpl_ref, &r->neg_tokens, &r->neg_ref_frame);
    else if (!info.neg_tmpl.empty()) render(info.neg_tmpl, &r->neg_tokens, nullptr);
    const size_t n_prompt = std::max(r->tokens.size(), r->neg_tokens.size());
    if ((int64_t)n_prompt > info.max_prompt)
        return fail(err_bad("input", "the prompt is " + std::to_string(n_prompt) +
                                         " tokens; this model takes at most " +
                                         std::to_string(info.max_prompt)));
    *out = std::move(r);
    return 0;
}

/* A speech response's pieces, each its own generation: the requests built at admission (a piece's
 * taken when it is submitted), and, when the response holds a described voice, the first piece's
 * samples as it plays and the reference they make for the rest. */
struct SpeechPlan {
    std::vector<std::string> pieces;
    std::vector<json> bodies;
    std::vector<std::unique_ptr<gen::AudioRequest>> reqs;
    size_t next = 0;
    int64_t n_tok = 0;
    bool hold = false;
    /* timestamp_granularities: the piece playing's samples, kept until it is aligned, and where
     * it starts in the whole response, in seconds (the samples of the pieces before it). */
    bool words = false;
    std::vector<float> cur;
    double offset = 0;
    std::vector<float> first;
    std::unique_ptr<SpeechRef> ref;
};

std::string Server::library_voice(const json& body) const {
    if (opt_.voice_dir.empty() || !deps_.audio || deps_.audio->info().tmpl_ref.empty())
        return std::string();
    if (body.contains("references") && body["references"].is_array() &&
        !body["references"].empty())
        return std::string();
    if (!body.contains("voice") || !body["voice"].is_string()) return std::string();
    const std::string& name = body["voice"].get_ref<const std::string&>();
    if (!library_name(name)) return std::string();
    const std::filesystem::path wav = std::filesystem::path(opt_.voice_dir) / (name + ".wav");
    std::error_code ec;
    return std::filesystem::is_regular_file(wav, ec) ? wav.string() : std::string();
}

/* An audio model's capabilities on /v1/models and /server_info: what it makes, the longest audio a
 * request (each piece of a cut input) may ask for, whether instructions are taken or required, the
 * voices a `voice` may name (the model's own, which it lists or takes by any name, or the
 * library's that GET /v1/audio/voices lists),
 * the references it clones a voice from and the formats a response comes in. Without `duration`
 * the model ends the piece itself, at most the longest. */
void Server::audio_caps(json& caps) const {
    const AudioGenInfo& info = deps_.audio->info();
    if (!info.kind.empty()) caps["audio_kind"] = info.kind;
    caps["audio_max_seconds"] =
        (double)info.max_frames * (double)info.frame_rate_den / (double)info.frame_rate_num;
    caps["audio_instructions"] = !info.tmpl.empty();
    caps["audio_instructions_required"] = info.tmpl_plain.empty();
    bool voice = false;
    for (const std::string* t : { &info.tmpl, &info.tmpl_plain, &info.tmpl_ref,
                                  &info.tmpl_ref_instruct })
        voice = voice || t->find("{voice}") != std::string::npos;
    caps["audio_voice"] = voice;
    caps["audio_voices"] = info.voices;
    caps["audio_voice_free"] = info.voice_free;
    caps["audio_voice_library"] = !opt_.voice_dir.empty() && !info.tmpl_ref.empty();
    caps["audio_max_references"] = info.tmpl_ref.empty() ? 0 : info.ref_max;
    caps["audio_response_formats"] = kSpeechFormats;
}

/* The library's voices, as audio.cpp lists its own: `{"voices": [names]}`, each a `<name>.wav`
 * with a transcript, sorted; a model that clones no voice takes none from the library. Beside
 * them, `"builtin"`: the model's own voices as it declares them (rad_audio_voices). */
HttpResponse Server::handle_voices(const HttpRequest& req) {
    if (!deps_.audio)
        return error_response(err_not_implemented(
            std::string("/v1/audio/voices requires an audio generation model; this one ") +
            (opt_.image_model ? "makes images" : "generates text")), req.peer);
    std::vector<std::string> names;
    if (!opt_.voice_dir.empty() && !deps_.audio->info().tmpl_ref.empty()) {
        const auto texts = library_texts(opt_.voice_dir);
        std::error_code ec;
        for (auto it = std::filesystem::directory_iterator(opt_.voice_dir, ec);
             !ec && it != std::filesystem::directory_iterator(); it.increment(ec)) {
            std::error_code fe;
            const std::filesystem::path& p = it->path();
            if (p.extension() != ".wav" || !it->is_regular_file(fe)) continue;
            const std::string name = p.stem().string();
            const auto t = texts.find(name);
            if (library_name(name) && t != texts.end() &&
                t->second.find_first_not_of(" \t\r\n") != std::string::npos)
                names.push_back(name);
        }
        std::sort(names.begin(), names.end());
    }
    return HttpResponse::json_body(
        200, json{ { "voices", names }, { "builtin", deps_.audio->info().voices } }.dump());
}

HttpResponse Server::handle_speech(const HttpRequest& req) {
    if (!deps_.audio || !deps_.tok)
        return error_response(err_not_implemented(
            opt_.image_model ? "/v1/audio/speech requires an audio generation model; this one "
                               "makes images"
                             : "/v1/audio/speech requires an audio generation model; this one "
                               "generates text"), req.peer);
    const AudioGenInfo& info = deps_.audio->info();

    json body = json::object();
    {
        ApiError err;
        if (parse_request_object(req.body, lim_, &body, &err) < 0)
            return error_response(err, req.peer);
    }
    if (ApiError verr; !vet_known_fields(body, {
            "model", "input", "instructions", "voice", "language", "response_format", "speed",
            "stream", "stream_format", "seed", "max_new_tokens", "duration",
            "num_inference_steps", "guidance_scale", "user", "references",
            "split_granularity", "timestamp_granularities" }, "/v1/audio/speech", &verr))
        return error_response(verr, req.peer);
    auto str = [&](const char* k, std::string* out) -> int { return opt_media_str(body, k, out); };
    std::string text, fmt;
    if (str("input", &text) <= 0 || text.find_first_not_of(" \t\r\n") == std::string::npos)
        return error_response(err_bad("input", "the text is required, as a non-empty string"),
                              req.peer);
    /* How the audio comes back: whole, as raw bytes while it is made, or as events. */
    bool stream = false;
    if (body.contains("stream") && !body["stream"].is_null()) {
        if (!body["stream"].is_boolean())
            return error_response(err_bad("stream", "expected a boolean"), req.peer);
        stream = body["stream"].get<bool>();
    }
    std::string sfmt;
    if (str("stream_format", &sfmt) < 0 || (!sfmt.empty() && sfmt != "sse" && sfmt != "audio")) {
        ApiError e = err_unsupported("stream_format", "a stream is sent as sse or audio");
        e.supported = { "sse", "audio" };
        return error_response(e, req.peer);
    }
    if (stream && sfmt == "audio")
        return error_response(err_bad("stream", "stream sends Server-Sent Events and "
                                                "stream_format audio sends the bytes themselves; "
                                                "give one"), req.peer);
    const bool sse = stream || sfmt == "sse", raw = sfmt == "audio";
    if (str("response_format", &fmt) < 0) fmt = "?";
    if (fmt.empty()) fmt = sse ? "pcm" : "wav";
    if (std::find(kSpeechFormats.begin(), kSpeechFormats.end(), fmt) == kSpeechFormats.end()) {
        ApiError e = err_unsupported("response_format", "this server writes wav or pcm");
        e.supported = kSpeechFormats;
        return error_response(e, req.peer);
    }
    if (sse && fmt != "pcm")
        return error_response(err_unsupported("response_format", "an event carries raw PCM; set "
                                                                 "response_format pcm"), req.peer);
    /* Word times: asked of the model the fleet names as this one's aligner, piece by piece. */
    bool words = false;
    if (body.contains("timestamp_granularities") && !body["timestamp_granularities"].is_null()) {
        const json& g = body["timestamp_granularities"];
        if (!g.is_array())
            return error_response(err_bad("timestamp_granularities", "expected an array"),
                                  req.peer);
        for (const json& x : g) {
            if (!x.is_string() || x.get<std::string>() != "word") {
                ApiError e = err_unsupported("timestamp_granularities",
                                             "speech is timed by the word");
                e.supported = { "word" };
                return error_response(e, req.peer);
            }
            words = true;
        }
    }
    if (words && (opt_.aligner.empty() || !deps_.front))
        return error_response(err_unsupported("timestamp_granularities",
                                              "this model has no aligner: its fleet entry names "
                                              "none (aligner:); POST /v1/audio/align times "
                                              "audio against its text"), req.peer);
    if (words && raw)
        return error_response(err_bad("timestamp_granularities",
                                      "stream_format audio sends the audio bytes alone; word "
                                      "times come as events (stream_format sse) or with the "
                                      "whole response"), req.peer);
    /* ---- the pieces: the input whole, or cut where the model or the request asks */
    TextSplit split = info.split_words > 0 ? TextSplit::Clause : TextSplit::None;
    {
        std::string g;
        if (str("split_granularity", &g) < 0 ||
            (!g.empty() && g != "none" && g != "sentence" && g != "clause")) {
            ApiError e = err_bad("split_granularity", "none, sentence or clause");
            e.supported = { "none", "sentence", "clause" };
            return error_response(e, req.peer);
        }
        if (g == "none") split = TextSplit::None;
        if (g == "sentence") split = TextSplit::Sentence;
        if (g == "clause") split = TextSplit::Clause;
    }
    auto plan = std::make_shared<SpeechPlan>();
    plan->words = words;
    if (split != TextSplit::None) {
        std::string pending = text;
        plan->pieces = pack_text_units(take_text_units(&pending, split, true), info.split_words);
    }
    if (plan->pieces.size() <= 1) plan->pieces.assign(1, text);
    const bool pieces = plan->pieces.size() > 1;
    /* Decode a library voice once across all pieces so multi-piece speech cannot re-read
     * changing disk files mid-request. */
    SpeechRef lib_held;
    bool have_lib_held = false;
    if (pieces) {
        const std::string lib = library_voice(body);
        if (!lib.empty()) {
            const std::string name = body["voice"].get<std::string>();
            const auto texts = library_texts(opt_.voice_dir);
            const auto said = texts.find(name);
            if (said == texts.end() ||
                said->second.find_first_not_of(" \t\r\n") == std::string::npos)
                return error_response(err_bad("voice", "the voice library has no transcript for '" +
                                                           name + "': prompt_text needs a line '" +
                                                           name + "|<what the clip says>'"),
                                      req.peer);
            constexpr uintmax_t kMaxVoiceFileBytes = 64ull << 20;
            std::error_code fsec;
            const uintmax_t fsz = std::filesystem::file_size(lib, fsec);
            if (fsec || fsz > kMaxVoiceFileBytes)
                return error_response(err_bad("voice", "the voice library's clip for '" + name +
                                                           "' is unreadable or exceeds 64 MiB"),
                                      req.peer);
            std::ifstream f(lib, std::ios::binary);
            std::vector<uint8_t> bytes((size_t)fsz);
            if (fsz > 0 && !f.read((char*)bytes.data(), (std::streamsize)fsz))
                return error_response(err_bad("voice", "the voice library's clip for '" + name +
                                                           "' could not be read"), req.peer);
            std::string dwhy;
            if (mm::decode_audio(bytes.data(), bytes.size(), (int32_t)info.ref_rate,
                                 info.ref_max_samples + 1, &lib_held.samples, &dwhy) < 0)
                return error_response(err_bad("voice", "the voice library's clip for '" + name +
                                                           "' could not be used: " + dwhy),
                                      req.peer);
            lib_held.text = said->second;
            have_lib_held = true;
        }
    }
    /* One seed for the response, each piece its own from it (the first's the response's). */
    uint64_t base_seed = 0;
    for (size_t i = 0; i < plan->pieces.size(); ++i) {
        json bi = body;
        std::unique_ptr<gen::AudioRequest> r;
        ApiError err;
        if (speech_request(bi, plan->pieces[i], &r, &err, have_lib_held ? &lib_held : nullptr) < 0)
            return error_response(err, req.peer);
        if (i == 0) base_seed = r->seed;
        else r->seed = base_seed + (uint64_t)i;
        if (pieces) bi["seed"] = (uint64_t)r->seed;
        plan->bodies.push_back(std::move(bi));
        plan->reqs.push_back(std::move(r));
    }
    /* A voice the instructions describe is drawn afresh by each generation; a model that cuts its
     * input and takes directed references keeps the first piece's voice for the rest. */
    {
        std::string inst;
        plan->hold = pieces && info.split_words > 0 && !info.tmpl_ref_instruct.empty() &&
                     info.ref_rate == info.sample_rate && info.channels == 1 &&
                     str("instructions", &inst) > 0 &&
                     inst.find_first_not_of(" \t\r\n") != std::string::npos &&
                     (!body.contains("references") || body["references"].is_null() ||
                      body["references"].empty()) &&
                     library_voice(body).empty();
    }
    const uint64_t seed = plan->reqs[0]->seed;
    const int64_t frames_max = plan->reqs[0]->max_frames;

    /* ---- admitted and queued: one slot for the whole response, its pieces one at a time */
    if (auto no = admit(1, req.peer)) return *no;
    std::shared_ptr<gen::AudioTicket> ticket;
    {
        std::string w;
        const int s = speech_next(*plan, &ticket, &w);
        if (s < 0) {
            release(1);
            ApiError e = err_bad("", w.empty() ? std::string(rad_strerror(s)) : w);
            if (s != RAD_E_INVAL) { e.status = 503; e.type = "server_error"; }
            return error_response(e, req.peer);
        }
    }
    RAD_INFO("audio: %lld prompt tokens, up to %lld frames, seed=%llu%s", (long long)plan->n_tok,
             (long long)frames_max, (unsigned long long)seed,
             pieces ? rad::fmt(", the first of %zu pieces%s", plan->pieces.size(),
                               plan->hold ? " holding its voice" : "").c_str()
                    : "");

    if (sse || raw) return stream_speech(plan, ticket, info, seed, sse, fmt == "wav");

    /* ---- each piece's windows as they are played, in order, the pieces end to end */
    std::string pcm;
    json word_times = json::array();
    int64_t frames = 0, windows = 0;
    bool model_ended = true;
    const int64_t t0 = ticket->t_submit_ns;
    int64_t t_first = 0, t_done = 0;
    for (size_t piece = 0; ticket; ++piece) {
        std::vector<gen::AudioChunk> chunks;
        for (;;) {
            gen::AudioChunk c;
            bool to = false;
            if (ticket->next(&c, 200, &to)) {
                chunks.push_back(std::move(c));
                continue;
            }
            if (!to) break;
            if (req.peer_gone()) {
                ticket->cancel.store(true);
                release(1);
                return client_closed();
            }
            if (stopping_.load()) {
                ticket->cancel.store(true);
                release(1);
                return error_response(err_overloaded("the server is shutting down"), req.peer);
            }
        }
        if (ticket->status() < 0 || chunks.empty()) {
            release(1);
            /* RAD_E_INVAL is the driver's refusal of this request (or the model ending the piece
             * before it began), so a 400; anything else failed while running. */
            ApiError e;
            const bool client = ticket->status() == RAD_E_INVAL;
            e.status = client ? 400 : 500;
            e.type = client ? "invalid_request_error" : "server_error";
            e.message = ticket->why().empty() ? "the audio generator failed" : ticket->why();
            if (pieces) e.message += rad::fmt(" (piece %zu of %zu)", piece + 1, plan->pieces.size());
            return error_response(e, req.peer);
        }
        std::sort(chunks.begin(), chunks.end(),
                  [](const gen::AudioChunk& a, const gen::AudioChunk& b) { return a.window < b.window; });
        for (const gen::AudioChunk& c : chunks) {
            append_pcm16(c.samples, &pcm);
            if (plan->hold && piece == 0)
                plan->first.insert(plan->first.end(), c.samples.begin(), c.samples.end());
            if (plan->words) plan->cur.insert(plan->cur.end(), c.samples.begin(), c.samples.end());
        }
        frames += ticket->frames;
        windows += ticket->windows;
        model_ended = model_ended && ticket->model_ended;
        if (!t_first) t_first = ticket->t_first_audio_ns;
        t_done = ticket->t_done_ns;
        std::string w;
        const int s = speech_next(*plan, &ticket, &w);
        if (s < 0) {
            release(1);
            ApiError e = err_bad("", (w.empty() ? std::string(rad_strerror(s)) : w) +
                                         rad::fmt(" (piece %zu of %zu)", piece + 2,
                                                  plan->pieces.size()));
            if (s != RAD_E_INVAL) { e.status = 503; e.type = "server_error"; }
            return error_response(e, req.peer);
        }
        if (s == 0) ticket.reset();
        /* The piece just played, aligned while the next one is made. */
        if (plan->words) {
            std::string aw;
            const int a = speech_words(*plan, piece, info.sample_rate, info.channels, req.closed,
                                       &word_times, &aw);
            if (a < 0) {
                if (ticket) ticket->cancel.store(true);
                release(1);
                ApiError e = err_bad("timestamp_granularities", aw);
                if (a != RAD_E_INVAL) { e.status = 503; e.type = "server_error"; }
                return error_response(e, req.peer);
            }
        }
    }
    release(1);
    const double secs = (double)pcm.size() / 2.0 / (double)(info.channels * info.sample_rate);
    auto sec = [](int64_t a, int64_t b) { return a > 0 && b >= a ? (double)(b - a) * 1e-9 : 0.0; };
    RAD_INFO("audio: %.1f s from %lld frames in %lld windows%s, %.1f s: first audio %.1f s%s",
             secs, (long long)frames, (long long)windows,
             pieces ? rad::fmt(" and %zu pieces", plan->pieces.size()).c_str() : "",
             sec(t0, t_done), sec(t0, t_first),
             model_ended ? "" : " (the request's length)");
    HttpResponse res;
    res.status = 200;
    if (fmt == "wav") {
        res.content_type = "audio/wav";
        res.body = wav_header((int64_t)pcm.size(), info.sample_rate, info.channels) + pcm;
    } else {
        res.content_type = "audio/pcm";
        res.body = std::move(pcm);
    }
    if (plan->words) {
        /* The audio cannot carry its words: both come in one JSON object. */
        json out;
        out["audio"] = encode_b64_output(res.body);
        out["response_format"] = fmt;
        out["sample_rate"] = info.sample_rate;
        out["channels"] = info.channels;
        out["words"] = std::move(word_times);
        res.content_type = "application/json";
        res.body = out.dump();
    }
    res.set_header("X-Audio-Sample-Rate", std::to_string(info.sample_rate));
    res.set_header("X-Audio-Channels", std::to_string(info.channels));
    res.set_header("X-Seed", std::to_string(seed));
    metrics_.observe_http(200);
    return res;
}

/* The next piece: its request as built at admission, or, when the plan holds the voice and the
 * first piece has played, rebuilt to take that piece as its reference (as built at admission
 * when that cannot be, the first piece too long a clip, say). */
int Server::speech_next(SpeechPlan& p, std::shared_ptr<gen::AudioTicket>* t, std::string* why) {
    if (p.next >= p.pieces.size()) return 0;
    const size_t i = p.next++;
    std::unique_ptr<gen::AudioRequest> r = std::move(p.reqs[i]);
    if (p.hold && i > 0 && !p.first.empty()) {
        if (!p.ref) p.ref = std::make_unique<SpeechRef>(SpeechRef{ p.first, p.pieces[0] });
        std::unique_ptr<gen::AudioRequest> h;
        ApiError e;
        if (speech_request(p.bodies[i], p.pieces[i], &h, &e, p.ref.get()) == 0) {
            h->seed = r->seed;
            r = std::move(h);
        } else {
            RAD_INFO("audio: piece %zu draws its own voice: %s", i + 1, e.message.c_str());
        }
    }
    r->ticket = std::make_shared<gen::AudioTicket>();
    *t = r->ticket;
    p.n_tok += (int64_t)r->tokens.size();
    const int s = deps_.audio->submit(std::move(r), why);
    return s < 0 ? s : 1;
}

/* timestamp_granularities: the words of the plan's piece `piece`, whose samples are p.cur, timed
 * by the fleet's model opt_.aligner (its /v1/audio/align) and placed after the pieces before it.
 * The samples are taken and the offset moves on whatever the outcome. A piece with no words to
 * time (punctuation alone) asks nothing. 0, or < 0 with *why: RAD_E_INVAL when the aligner
 * refused the piece (too long a clip, say), else the aligner could not be reached. */
int Server::speech_words(SpeechPlan& p, size_t piece, int64_t rate, int64_t channels,
                         const std::function<bool()>& closed, json* out, std::string* why) {
    std::vector<float> samples = std::move(p.cur);
    p.cur.clear();
    const double at = p.offset;
    p.offset += (double)(samples.size() / (size_t)std::max<int64_t>(channels, 1)) / (double)rate;
    const std::string& text = p.pieces[piece];
    if (align_words(text).empty()) return 0;
    std::string pcm;
    append_pcm16(samples, &pcm);
    HttpRequest q;
    q.method = "POST";
    q.path = "/v1/audio/align";
    q.closed = closed;
    q.form.push_back(FormPart{ "model", "", "", opt_.aligner });
    q.form.push_back(FormPart{ "text", "", "", text });
    q.form.push_back(FormPart{ "file", "speech.wav", "audio/wav",
                               wav_header((int64_t)pcm.size(), rate, channels) + pcm });
    HttpResponse r = deps_.front->forward(std::move(q));
    std::string body = std::move(r.body);
    if (r.next)
        for (std::string c; r.next(c); c.clear()) body += c;
    if (r.on_close) r.on_close(true);
    const json j = json::parse(body, nullptr, false);
    const std::string pieces = p.pieces.size() > 1
        ? rad::fmt(" (piece %zu of %zu)", piece + 1, p.pieces.size()) : std::string();
    if (r.status != 200 || !j.is_object() || !j.contains("words") || !j["words"].is_array()) {
        std::string m = rad::fmt("status %d", r.status);
        if (j.is_object() && j.contains("error") && j["error"].is_object() &&
            j["error"].contains("message") && j["error"]["message"].is_string())
            m = j["error"]["message"].get<std::string>();
        *why = "the aligner '" + opt_.aligner + "': " + m + pieces;
        return r.status == 400 ? RAD_E_INVAL : RAD_E_STATE;
    }
    auto ms = [](double s) { return std::round(s * 1000.0) / 1000.0; };
    for (const json& w : j["words"]) {
        if (!w.is_object() || !w.contains("start") || !w.contains("end")) continue;
        out->push_back(json{ { "word", w.value("word", std::string()) },
                             { "start", ms(at + w["start"].get<double>()) },
                             { "end", ms(at + w["end"].get<double>()) } });
    }
    return 0;
}

/* The pieces as they are played: each window's samples once every earlier window has gone (the
 * driver may finish them out of order), a piece's after the one before it, as bytes or as
 * `speech.audio.delta` events. */
HttpResponse Server::stream_speech(std::shared_ptr<SpeechPlan> plan,
                                   std::shared_ptr<gen::AudioTicket> ticket,
                                   const AudioGenInfo& info, uint64_t seed, bool sse, bool wav) {
    HttpResponse res;
    if (sse) {
        init_sse_response(&res);
    } else {
        res.status = 200;
        res.content_type = wav ? "audio/wav" : "audio/pcm";
    }
    res.set_header("X-Audio-Sample-Rate", std::to_string(info.sample_rate));
    res.set_header("X-Audio-Channels", std::to_string(info.channels));
    res.set_header("X-Seed", std::to_string(seed));
    struct State {
        std::shared_ptr<gen::AudioTicket> ticket;     /* the piece playing */
        std::map<int32_t, std::vector<float>> held;   /* windows ahead of the next one */
        int32_t next = 0;
        size_t piece = 0;
        int64_t frames = 0;
        bool header = false, finished = false, released = false;
    };
    auto st = std::make_shared<State>();
    st->ticket = std::move(ticket);
    st->header = !wav || sse;
    const int64_t rate = info.sample_rate, channels = info.channels;
    res.next = [this, plan, st, sse, rate, channels](std::string& chunk) -> bool {
        if (st->finished) return false;
        chunk.clear();
        if (!st->header) {
            chunk = wav_header(-1, rate, channels);
            st->header = true;
        }
        gen::AudioChunk c;
        bool to = false;
        if (st->ticket->next(&c, 100, &to)) {
            st->held[c.window] = std::move(c.samples);
            std::string pcm;
            for (auto it = st->held.find(st->next); it != st->held.end();
                 it = st->held.find(st->next)) {
                append_pcm16(it->second, &pcm);
                if (plan->hold && st->piece == 0)
                    plan->first.insert(plan->first.end(), it->second.begin(), it->second.end());
                if (plan->words)
                    plan->cur.insert(plan->cur.end(), it->second.begin(), it->second.end());
                st->held.erase(it);
                ++st->next;
            }
            if (pcm.empty()) return true;
            if (!sse) {
                chunk += pcm;
                return true;
            }
            json ev;
            ev["type"] = "speech.audio.delta";
            ev["audio"] = encode_b64_output(pcm);
            ev["response_format"] = "pcm";
            ev["sample_rate"] = rate;
            ev["channels"] = channels;
            chunk += sse_named_event("speech.audio.delta", ev);
            return true;
        }
        if (to) {
            if (!stopping_.load()) return true;
            st->ticket->cancel.store(true);
            st->finished = true;
            if (!st->released) { st->released = true; release(1); }
            if (!sse) return !chunk.empty();
            chunk += sse_error_event("speech.audio.error", RAD_E_STATE,
                                     "the server is shutting down", "the audio generator failed");
            return true;
        }
        /* The piece has ended: the next one, unless it failed or was the last. */
        int status = st->ticket->status();
        std::string why = st->ticket->why();
        const bool played = st->next > 0;
        st->frames += st->ticket->frames;
        if (status >= 0 && played) {
            std::string w;
            const int s = speech_next(*plan, &st->ticket, &w);
            /* The piece that ended, aligned while the next one is made: its words as one event,
             * their times in the whole response. */
            if (s >= 0 && plan->words && sse) {
                json words = json::array();
                std::string aw;
                const int a = speech_words(*plan, st->piece, rate, channels, nullptr, &words, &aw);
                if (a < 0) {
                    if (s > 0) st->ticket->cancel.store(true);
                    st->finished = true;
                    if (!st->released) { st->released = true; release(1); }
                    chunk += sse_error_event("speech.audio.error", a, aw,
                                             "the aligner failed");
                    return true;
                }
                json ev;
                ev["type"] = "speech.audio.words";
                ev["piece"] = st->piece;
                ev["words"] = std::move(words);
                chunk += sse_named_event("speech.audio.words", ev);
            }
            if (s > 0) {
                ++st->piece;
                st->next = 0;
                st->held.clear();
                return true;
            }
            if (s < 0) { status = s; why = w; }
        }
        st->finished = true;
        if (!st->released) { st->released = true; release(1); }
        if (status < 0 || !played) {
            if (plan->pieces.size() > 1)
                RAD_WARN("audio: a streamed response ended at piece %zu of %zu: %s",
                         st->piece + 1, plan->pieces.size(), why.c_str());
            if (!sse) return !chunk.empty();
            chunk += sse_error_event("speech.audio.error", status < 0 ? status : RAD_E_INVAL, why,
                                     "the audio generator failed");
            return true;
        }
        if (!sse) return !chunk.empty();
        json ev;
        ev["type"] = "speech.audio.done";
        ev["usage"] = json{ { "input_tokens", plan->n_tok }, { "output_tokens", st->frames },
                            { "total_tokens", plan->n_tok + st->frames } };
        chunk += sse_typed_event(ev);
        return true;
    };
    res.on_close = [this, st](bool ok) {
        if (!ok || !st->finished) st->ticket->cancel.store(true);
        if (!st->released) { st->released = true; release(1); }
    };
    metrics_.observe_http(200);
    return res;
}

}  /* namespace server */
}  /* namespace rad */
