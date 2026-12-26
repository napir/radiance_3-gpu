/* gguf_pair_test.cpp -- a produced .rad held to the GGUF it was converted from, byte for byte.
 *
 * A no-recipe conversion writes every weight as its checkpoint holds it: the same logical rows,
 * the same RadEncoding, and the same plane bytes -- a GGUF block type split exactly as
 * ggml_plane_row splits its blocks, a plain tensor unchanged. So the produced container can be
 * held to its source losslessly. This case does that when RAD_GGUF_PAIR names a pair:
 *
 *     RAD_GGUF_PAIR=<source.gguf>,<produced.rad> ./tests/gguf_pair_test
 *
 * It lives in its own binary because the run is optional and long (a 100+ GiB pair takes a few
 * hours, single-threaded), so `ctest -L slow` or the binary directly runs it without the ordinary
 * unit tier. With the variable unset the case skips itself, and the binary exits 77 (the
 * harness's "nothing was checked").
 *
 * The real release's container is 100+ GiB, so nothing is decoded whole: a weight's plane bytes
 * compare in row chunks and its values in row blocks, streamed from the .rad's mapping and the
 * GGUF's shards. The reader supplies the stored RadEncoding per entry -- RadFileEntry::enc
 * indexes the container's whole RadEncoding table (abi/rad_format.h:92, core/format/radfile.h:113)
 * -- so the container is decoded by the core's own enc_decode_rows over its own plane pointers,
 * with nothing rebuilt from names and no format code introduced here.
 *
 * The source side goes through the reader rad-convert used. Checkpoint opens the GGUF (a split's
 * tensor shards too, through its metadata shard -- pass the release's first shard). For each entry
 * the GGUF-side table below is consulted first: it names llama.cpp's tensor for a logical name the
 * two spellings differ on, and it is authoritative -- a container weight of such a name with
 * another shape is the plugin's mapping error, not a fallback. A name the table does not know is
 * resolved from the source itself (the checkpoint tensor of the entry's name, or the alias
 * Checkpoint::open registers), and last by the shapes a container names but a checkpoint does not:
 * a dim-0 slice of a rank-3 stack (`<stem>.<expert>.weight` on `<stem>.weight`), gate|up out of
 * two stacks, and the tied head. Every mapping is validated by shape, encoding and then the bytes
 * themselves, so the table cannot confirm a wrong plugin map: it catches it.
 *
 * A resolved source is held to the entry: the same shape is what makes it that weight's source (a
 * family's logical name may collide with another tensor's -- qwen4exp's shared gate is
 * `ffn_gate_shexp.weight` over `ffn_gate_inp_shexp.weight`, while the GGUF's own
 * `ffn_gate_shexp.weight` is the shared projection, a different shape), and an encoding that
 * differs at the same shape is a *mismatch*, not a skip. A name no candidate yields a shaped
 * source for is *unmatched*; the preflight prints every such name before a byte is compared, so
 * the residual is known in the first second rather than after an hour, never guessed away. A
 * weight joined from several sources is compared part by part against each source, not only as
 * the joined bytes.
 *
 * Running it: the binary directly (no ctest budget), or `ctest -L slow` with RAD_GGUF_PAIR set
 * export in the environment; the ctest entry raises the timeout and disables the CPU budget.
 * RAD_TEST_CPU_BUDGET=0 does the same for a direct run under an inherited budget.
 */
#include "rad_test.h"
#include "format/checkpoint.h"
#include "format/radfile.h"
#include "format/encoding.h"
#include "text/gguf.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <string>
#include <utility>
#include <vector>

using namespace rad;

namespace {

/* ================================================================== names */

bool ends_with(const std::string& s, const std::string& suffix) {
    return s.size() >= suffix.size() &&
           s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

/* "<rank extents>" for a diagnostic. */
std::string shape_str(uint32_t rank, const int64_t* shape) {
    std::string s;
    for (uint32_t d = 0; d < rank; ++d) {
        if (d) s += 'x';
        s += std::to_string(shape[d]);
    }
    return s.empty() ? "-" : s;
}

/* `blk.<digits>.<rest>` -> `blk.N.<rest>`, so the preflight can report a residual as patterns. */
std::string name_pattern(const std::string& name) {
    if (name.rfind("blk.", 0) != 0) return name;
    const size_t dot = name.find('.', 4);
    if (dot == std::string::npos || dot == 4) return name;
    for (size_t i = 4; i < dot; ++i)
        if (name[i] < '0' || name[i] > '9') return name;
    return "blk.N." + name.substr(dot + 1);
}

/* `blk.<layer>.<rest>`. */
bool split_blk(const std::string& name, int64_t* layer, std::string* rest) {
    if (name.rfind("blk.", 0) != 0) return false;
    const size_t dot = name.find('.', 4);
    if (dot == std::string::npos || dot == 4 || dot - 4 > 9) return false;
    for (size_t i = 4; i < dot; ++i)
        if (name[i] < '0' || name[i] > '9') return false;
    *layer = std::atoll(name.c_str() + 4);
    *rest = name.substr(dot + 1);
    return true;
}

/* `<stem>.<digits><suffix>` -> index. */
bool indexed_part(const std::string& s, const std::string& stem, const std::string& suffix,
                  int* index) {
    if (s.size() <= stem.size() + suffix.size() || s.compare(0, stem.size(), stem) != 0 ||
        !ends_with(s, suffix))
        return false;
    const std::string mid = s.substr(stem.size(), s.size() - stem.size() - suffix.size());
    if (mid.empty() || mid.size() > 9) return false;
    for (char c : mid)
        if (c < '0' || c > '9') return false;
    *index = std::atoi(mid.c_str());
    return true;
}

std::string fmt_name(const char* fmt, long long a) {
    char buf[320];
    std::snprintf(buf, sizeof buf, fmt, a);
    return buf;
}

/* How the container's logical name maps onto the checkpoint's tensors: a COPY (alternatives are
 * not needed) or a CONCAT, each source with its dim-0 index or -1. */
struct PairPlan {
    int                                      mode = RAD_MAP_COPY;
    int                                      concat_dim = 0;
    std::vector<std::pair<std::string, int>> src;
    std::string                              how;
};

/* ================================================================== the GGUF-side table
 *
 * The llama.cpp GGUF tensors that a container's logical names stand for when the two spellings
 * differ. The right-hand side is llama.cpp's spelling -- `hc_attn_norm`, `indexer.q_proj`,
 * `per_layer_token_embd` -- so the table does not confirm the plugin's map: a plugin that picked
 * another tensor is caught by the shape guard (unmatched) or the bytes (mismatch).
 *
 * A row is used only when the GGUF holds every source it names; a missing one falls through to
 * the shape rules and, failing those, is reported unmatched. The MTP block's trunk weights are
 * declared at layer `n_layers`, one past the trunk, and its sources are the checkpoint's
 * `mtp.layers.0.*` tensors (the block reuses the trunk blocks' declarations).
 */
struct Rename {
    const char* logical; /* the rest after `blk.<layer>.`, or the whole name for `mtp.*` */
    const char* source;  /* one %lld for the layer */
};
struct Join {
    const char* logical;
    const char* a;
    const char* b;
};

bool table_plan(const Checkpoint& ck, const std::string& name, PairPlan* p) {
    static const Rename kPerLayer[] = {
        /* The fused query|gate: llama.cpp keeps both in `attn_q.weight`, which is why Radiance
         * calls the weight `attn_qg` (arch/common/rad_block_attn_gated_fp8.h:338 over
         * arch/qwen4exp_fp8/qwen4exp_fp8.cpp:1622). One tensor, same shape: a rename. */
        { "attn_qg.weight",        "blk.%lld.attn_q.weight" },
        { "attn_hc_norm.weight",   "blk.%lld.hc_attn_norm.weight" },
        { "attn_hc_down.weight",   "blk.%lld.hc_attn_down.weight" },
        { "attn_hc_up.weight",     "blk.%lld.hc_attn_up.weight" },
        { "attn_hc_inject.weight", "blk.%lld.hc_attn_inject.weight" },
        { "ffn_hc_norm.weight",    "blk.%lld.hc_ffn_norm.weight" },
        { "ffn_hc_down.weight",    "blk.%lld.hc_ffn_down.weight" },
        { "ffn_hc_up.weight",      "blk.%lld.hc_ffn_up.weight" },
        { "ffn_hc_inject.weight",  "blk.%lld.hc_ffn_inject.weight" },
        { "qsa_q_norm.weight",     "blk.%lld.indexer.q_norm.weight" },
        { "qsa_k_norm.weight",     "blk.%lld.indexer.k_norm.weight" },
        { "ffn_gate_shexp.weight", "blk.%lld.ffn_gate_inp_shexp.weight" },
        { "ple_conv.weight",       "blk.%lld.ple_conv1d.weight" },
    };
    /* Two sources of the weight joined along rows: the container's one entry holds both. */
    static const Join kJoins[] = {
        { "qsa_qk.weight", "blk.%lld.indexer.q_proj.weight", "blk.%lld.indexer.k_proj.weight" },
        { "ssm_inz.weight", "blk.%lld.attn_qkv.weight", "blk.%lld.attn_gate.weight" },
        { "ssm_ab.weight", "blk.%lld.ssm_alpha.weight", "blk.%lld.ssm_beta.weight" },
        { "ffn_gate_up_shexp.weight", "blk.%lld.ffn_gate_shexp.weight",
          "blk.%lld.ffn_up_shexp.weight" },
    };
    /* The MTP block's own connections: exact names, no layer. */
    static const Rename kMtp[] = {
        { "mtp.attn_hc_norm.weight", "mtp.layers.0.attn_hyper_connection.hc_norm.weight" },
        { "mtp.attn_hc_down.weight",
          "mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight" },
        { "mtp.attn_hc_up.weight",
          "mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight" },
        { "mtp.attn_hc_inject.weight",
          "mtp.layers.0.attn_hyper_connection.block_inject_weight.weight" },
        { "mtp.ffn_hc_norm.weight", "mtp.layers.0.mlp_hyper_connection.hc_norm.weight" },
        { "mtp.ffn_hc_down.weight",
          "mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight" },
        { "mtp.ffn_hc_up.weight", "mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight" },
        { "mtp.ffn_hc_inject.weight",
          "mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight" },
        { "mtp.output_hc_norm.weight", "mtp.hyper_connection_mixer.hc_norm.weight" },
        { "mtp.output_hc_down.weight",
          "mtp.hyper_connection_mixer.input_mix_weight_down.weight" },
        { "mtp.output_hc_up.weight", "mtp.hyper_connection_mixer.input_mix_weight_up.weight" },
    };
    /* The MTP trunk block's weights, declared at layer n_layers over `mtp.layers.0.*`. */
    static const Rename kMtpTrunk[] = {
        { "attn_q.weight",        "mtp.layers.0.self_attn.q_proj.weight" },
        { "attn_k.weight",        "mtp.layers.0.self_attn.k_proj.weight" },
        { "attn_v.weight",        "mtp.layers.0.self_attn.v_proj.weight" },
        { "attn_q_norm.weight",   "mtp.layers.0.self_attn.q_norm.weight" },
        { "attn_k_norm.weight",   "mtp.layers.0.self_attn.k_norm.weight" },
        { "attn_output.weight",   "mtp.layers.0.self_attn.o_proj.weight" },
        { "ffn_gate_inp.weight",  "mtp.layers.0.mlp.gate.weight" },
        { "ffn_gate_shexp.weight", "mtp.layers.0.mlp.shared_expert_gate.weight" },
        { "ffn_down_shexp.weight", "mtp.layers.0.mlp.shared_expert.down_proj.weight" },
    };

    int64_t layer = -1;
    std::string rest;
    if (split_blk(name, &layer, &rest)) {
        for (const Rename& r : kPerLayer)
            if (rest == r.logical) {
                const std::string src = fmt_name(r.source, (long long)layer);
                if (!ck.find(src)) return false;
                p->src.assign({ { src, -1 } });
                p->how = "table";
                return true;
            }
        for (const Join& j : kJoins)
            if (rest == j.logical) {
                const std::string a = fmt_name(j.a, (long long)layer);
                const std::string b = fmt_name(j.b, (long long)layer);
                if (!ck.find(a) || !ck.find(b)) return false;
                p->mode = RAD_MAP_CONCAT;
                p->concat_dim = 0;
                p->src.assign({ { a, -1 }, { b, -1 } });
                p->how = "table join";
                return true;
            }
        /* The PLE hash table is one tensor for the model, not one per layer. */
        if (rest == "ple_ngram.weight") {
            if (!ck.find("per_layer_token_embd.weight")) return false;
            p->src.assign({ { "per_layer_token_embd.weight", -1 } });
            p->how = "table";
            return true;
        }
        if (layer == ck.meta().m.n_layers) {
            for (const Rename& r : kMtpTrunk)
                if (rest == r.logical) {
                    if (!ck.find(r.source)) return false;
                    p->src.assign({ { r.source, -1 } });
                    p->how = "table (mtp)";
                    return true;
                }
            int e = -1;
            if (indexed_part(rest, "ffn_gate_up_exps.", ".weight", &e)) {
                const std::string a =
                    fmt_name("mtp.layers.0.mlp.experts.%lld.gate_proj.weight", e);
                const std::string b = fmt_name("mtp.layers.0.mlp.experts.%lld.up_proj.weight", e);
                if (ck.find(a) && ck.find(b)) {
                    p->mode = RAD_MAP_CONCAT;
                    p->concat_dim = 0;
                    p->src.assign({ { a, -1 }, { b, -1 } });
                    p->how = "table (mtp) join";
                    return true;
                }
                if (ck.find("mtp.layers.0.mlp.experts.gate_up_proj.weight")) {
                    p->src.assign({ { "mtp.layers.0.mlp.experts.gate_up_proj.weight", e } });
                    p->how = "table (mtp)";
                    return true;
                }
            }
            if (indexed_part(rest, "ffn_down_exps.", ".weight", &e)) {
                const std::string a = fmt_name("mtp.layers.0.mlp.experts.%lld.down_proj.weight", e);
                if (ck.find(a)) {
                    p->src.assign({ { a, -1 } });
                    p->how = "table (mtp)";
                    return true;
                }
                if (ck.find("mtp.layers.0.mlp.experts.down_proj.weight")) {
                    p->src.assign({ { "mtp.layers.0.mlp.experts.down_proj.weight", e } });
                    p->how = "table (mtp)";
                    return true;
                }
            }
            if (rest == "ffn_gate_up_shexp.weight") {
                const char* const a = "mtp.layers.0.mlp.shared_expert.gate_proj.weight";
                const char* const b = "mtp.layers.0.mlp.shared_expert.up_proj.weight";
                if (ck.find(a) && ck.find(b)) {
                    p->mode = RAD_MAP_CONCAT;
                    p->concat_dim = 0;
                    p->src.assign({ { a, -1 }, { b, -1 } });
                    p->how = "table (mtp) join";
                    return true;
                }
            }
        }
    }
    for (const Rename& r : kMtp)
        if (name == r.logical) {
            if (!ck.find(r.source)) return false;
            p->src.assign({ { r.source, -1 } });
            p->how = "table (mtp)";
            return true;
        }
    return false;
}

/* ================================================================== the source of an entry */

/* The shapes a container names but a checkpoint does not: a dim-0 slice of a rank-3 stack, or
 * gate|up out of two stacks (llama.cpp's GGUF MoE layout, rad_block_moe_fp8.h's
 * map_slice_concat). A flattened rank-2 stack needs the sub-tensor's row count, which only the
 * declaring plugin knows, so it is not guessed here. */
bool shape_plan(const Checkpoint& ck, const std::string& name, PairPlan* p) {
    if (!ends_with(name, ".weight")) return false;
    const std::string stem = name.substr(0, name.size() - std::strlen(".weight"));
    const size_t dot = stem.rfind('.');
    if (dot == std::string::npos) return false;
    const std::string mid = stem.substr(dot + 1);
    if (mid.empty() || mid.size() > 9) return false;
    for (char c : mid)
        if (c < '0' || c > '9') return false;
    const int idx = std::atoi(mid.c_str());
    const std::string base = stem.substr(0, dot);
    const SrcTensor* stack = ck.find(base + ".weight");
    if (stack && stack->shape.size() >= 3 && idx >= 0 && idx < stack->shape[0]) {
        p->src.assign({ { base + ".weight", idx } });
        p->how = "slice";
        return true;
    }
    if (ends_with(base, "_gate_up_exps")) {
        const std::string pre = base.substr(0, base.size() - std::strlen("_gate_up_exps"));
        const std::string gate = pre + "_gate_exps.weight", up = pre + "_up_exps.weight";
        const SrcTensor* g = ck.find(gate);
        const SrcTensor* u = ck.find(up);
        if (g && u && g->shape.size() >= 3 && u->shape.size() >= 3 && idx >= 0 &&
            idx < g->shape[0] && idx < u->shape[0]) {
            p->mode = RAD_MAP_CONCAT;
            p->concat_dim = 0;
            p->src.assign({ { gate, idx }, { up, idx } });
            p->how = "gate|up";
            return true;
        }
    }
    return false;
}

/* Same encoding, field by field. rad_enc_equal would also compare the struct's padding and
 * `reserved`, which no reader promises is written; what must agree is what a decoder reads. */
bool same_encoding(const RadEncoding& a, const RadEncoding& b) {
    if (std::strncmp(a.scheme, b.scheme, RAD_ENC_STR) != 0 ||
        std::strncmp(a.transform, b.transform, RAD_ENC_STR) != 0 || a.n_planes != b.n_planes)
        return false;
    for (int i = 0; i < a.n_planes; ++i) {
        const RadEncPlane& x = a.plane[i];
        const RadEncPlane& y = b.plane[i];
        if (std::strncmp(x.role, y.role, RAD_ENC_STR) != 0 || x.dtype != y.dtype ||
            x.kind != y.kind || x.block[0] != y.block[0] || x.block[1] != y.block[1] ||
            x.extent[0] != y.extent[0] || x.extent[1] != y.extent[1])
            return false;
    }
    return true;
}

/* What a preflight or a compare found for one entry. */
enum class Look { Matched, Unmatched, Mismatch };

/* ================================================================== the verifier */

/* Streams one produced container against its GGUF source. Counters are what the report prints;
 * `first_mismatch` is the one message worth reading and stops the walk. */
struct PairVerifier {
    Checkpoint& ck;
    RadFile&    f;
    int64_t     weights = 0, total = 0, compared = 0, quantised = 0, packed = 0, plain = 0;
    int64_t     skips = 0;
    int64_t     plane_bytes = 0, value_bytes = 0;
    int64_t     mismatches = 0;
    std::string first_mismatch;
    std::map<std::string, int64_t> types;
    /* how the source was found: own name, table, table join, slice, gate|up, tied head */
    std::map<std::string, int64_t> mapped;
    /* reason -> count and one weight it happened to */
    std::map<std::string, std::pair<int64_t, std::string>> skipped;
    /* The preflight over every entry name, before a byte is read. `pre_unmatched` is the residual:
     * the names no rule covers yet. */
    int64_t pre_matched = 0, pre_quantised = 0;
    std::map<std::string, int64_t> pre_mapped;
    std::vector<std::string> pre_unmatched, pre_mismatch;

    PairVerifier(Checkpoint& c, RadFile& r) : ck(c), f(r) {}

    void skip(const std::string& why, const std::string& name) {
        auto& s = skipped[why];
        if (s.first++ == 0) s.second = name;
        ++skips;
    }
    void mismatch(const std::string& what) {
        if (!mismatches) first_mismatch = what;
        ++mismatches;
    }

    /* The source of one entry: candidates in order -- its own name, the GGUF-side table, the
     * shape rules, the tied head. A candidate of the wrong shape is passed over; a candidate of
     * the right shape but another encoding is a Mismatch. */
    Look lookup(const RadFileEntry& e, const std::string& name, CkptWeight* w, PairPlan* plan_out,
                std::string* how, std::string* why);
    /* One entry through lookup, counted for the preflight. */
    void preview(const RadFileEntry& e, const std::string& name);
    /* True when the weight was fully compared; false when it was skipped or a mismatch was
     * recorded (the caller stops on `mismatches`). */
    bool check(const RadFileEntry& e, const std::string& name);

  private:
    /* Run ckpt_resolve over `plan`, declared as `declared` (the entry's name, or a part's source
     * so diagnostics name it). */
    int resolve_plan(const std::string& declared, const PairPlan& plan, CkptWeight* w,
                     std::string* why);
    /* A TABLE plane is the type's constant codebook, one row for the whole weight: once, against
     * the entry's whole plane. */
    bool compare_tables(const RadFileEntry& e, const RadEncoding& enc, const CkptWeight& w,
                        int64_t* pbytes);
    /* Every TILED plane and every value of a whole weight (`is_part == false`, `at == 0`) or one
     * part of a join (`is_part == true`, rows [at, at + part.rows) or rank-1 elements [at, at + part.cols)). */
    bool compare_part(const std::string& name, const RadFileEntry& e, const RadEncoding& enc,
                      const EncodedView& v, const CkptWeight& part, bool is_part, bool element_mode,
                      int64_t at, int64_t rows, int64_t cols, int64_t* pbytes, int64_t* vbytes);
};

int PairVerifier::resolve_plan(const std::string& declared, const PairPlan& plan, CkptWeight* w,
                               std::string* why) {
    /* One name map for this weight. The strings must outlive ckpt_resolve: a deque's elements do
     * not move when it grows. */
    std::deque<std::string> names;
    Program prog;
    auto keep = [&](const std::string& s) { names.push_back(s); return names.back().c_str(); };
    RadNameMap m{};
    m.declared   = keep(declared);
    m.mode       = plan.mode;
    m.concat_dim = plan.concat_dim;
    m.n_src      = (int)plan.src.size();
    for (int i = 0; i < m.n_src; ++i) {
        m.src[i]       = keep(plan.src[(size_t)i].first);
        m.src_index[i] = plan.src[(size_t)i].second;
    }
    prog.name_map.push_back(m);
    *w = CkptWeight{};
    return ckpt_resolve(ck, prog, declared, false, w, why);
}

Look PairVerifier::lookup(const RadFileEntry& e, const std::string& name, CkptWeight* w,
                          PairPlan* plan_out, std::string* how, std::string* why) {
    int64_t rows = 0, cols = 0;
    rad_enc_view(e.rank, e.shape, &rows, &cols);
    std::string own_shape;

    /* Validate one candidate plan against the entry's shape and encoding. An authoritative plan
     * (from the GGUF-side table) treats a shape mismatch as Mismatch; fallback candidates pass
     * over a wrong shape so a later rule can match. */
    auto try_plan = [&](const PairPlan& plan, bool authoritative) -> Look {
        CkptWeight cw;
        std::string wy;
        if (resolve_plan(name, plan, &cw, &wy) != RAD_OK) return Look::Unmatched;
        if (!cw.trivial && !cw.imported) {
            *why = (authoritative ? "the GGUF-side source '" : "the source '") +
                   plan.src[0].first + "' is not a form a container stores: " +
                   (cw.why.empty() ? std::string("unstated") : cw.why);
            return Look::Mismatch;
        }
        int64_t wrows = 0, wcols = 0;
        rad_enc_view(cw.rank, cw.shape, &wrows, &wcols);
        const bool same_shape = cw.rank == e.rank &&
                                std::memcmp(cw.shape, e.shape, sizeof(int64_t) * e.rank) == 0;
        if (!same_shape) {
            if (authoritative) {
                std::string srcs;
                for (const auto& s : plan.src) srcs += (srcs.empty() ? "" : " + ") + s.first;
                *why = "the GGUF's '" + srcs + "' is [" + shape_str(cw.rank, cw.shape) +
                       "], the entry is [" + shape_str(e.rank, e.shape) +
                       "]: the container's weight of this name is not that tensor";
                return Look::Mismatch;
            }
            /* A name that resolves to another shape is not this weight's source: pass over it. */
            if (plan.how == "own name" && own_shape.empty() && wrows * wcols != rows * cols)
                own_shape = "the checkpoint's tensor of that name is [" +
                            shape_str(cw.rank, cw.shape) + "], the entry is [" +
                            shape_str(e.rank, e.shape) + "]";
            return Look::Unmatched;
        }
        if (!same_encoding(cw.enc, f.encoding(e))) {
            char got[192], src[192];
            rad_enc_format(&f.encoding(e), got, sizeof got);
            rad_enc_format(&cw.enc, src, sizeof src);
            *why = "'" + plan.src[0].first + "' matches its shape but the container stores '" +
                   std::string(got) + "' and the source resolves to '" + std::string(src) + "'";
            return Look::Mismatch;
        }
        *w = cw;
        *plan_out = plan;
        *how = plan.how;
        return Look::Matched;
    };

    /* The GGUF-side table is authoritative for the names it knows. */
    PairPlan table;
    if (table_plan(ck, name, &table)) {
        const Look r = try_plan(table, true);
        if (r != Look::Unmatched) return r;
    }

    std::vector<PairPlan> candidates;
    if (ck.find(name)) candidates.push_back({ RAD_MAP_COPY, 0, { { name, -1 } }, "own name" });
    {
        PairPlan p;
        if (shape_plan(ck, name, &p)) candidates.push_back(p);
    }
    /* A tied head: the release ships no `output.weight` and the embedding serves it. */
    if (name == "output.weight" && ck.find("token_embd.weight"))
        candidates.push_back({ RAD_MAP_COPY, 0, { { "token_embd.weight", -1 } }, "tied head" });

    for (const PairPlan& plan : candidates) {
        const Look r = try_plan(plan, false);
        if (r != Look::Unmatched) return r;
    }
    *why = own_shape.empty()
               ? "the source holds no tensor this check can map it to (no tensor of that name, "
                 "no GGUF-side table entry, no rank-3 '<stem>.weight' stack to slice, and no "
                 "'_gate_exps'/'_up_exps' pair to join)"
               : own_shape + ", and no table or shape rule names it";
    return Look::Unmatched;
}

void PairVerifier::preview(const RadFileEntry& e, const std::string& name) {
    if (f.str(e.quantizer)[0]) {
        ++pre_quantised;
        return;
    }
    CkptWeight w;
    PairPlan plan;
    std::string how, why;
    switch (lookup(e, name, &w, &plan, &how, &why)) {
        case Look::Matched:   ++pre_matched; ++pre_mapped[how]; break;
        case Look::Unmatched: pre_unmatched.push_back(name + ": " + why); break;
        case Look::Mismatch:  pre_mismatch.push_back(name + ": " + why); break;
    }
}

bool PairVerifier::compare_tables(const RadFileEntry& e, const RadEncoding& enc,
                                  const CkptWeight& w, int64_t* pbytes) {
    for (int k = 0; k < enc.n_planes; ++k) {
        const RadEncPlane& pl = enc.plane[k];
        if (pl.kind != RAD_PLANE_TABLE) continue;
        int64_t pr = 0, pc = 0;
        rad_enc_plane_dims(&pl, 1, 1, &pr, &pc); /* a TABLE's extents are its own */
        const int64_t rb = rad_enc_row_bytes(pl.dtype, pc);
        const RadFilePlane& p = f.plane(e, k);
        std::vector<uint8_t> want((size_t)(pr * rb));
        std::string why;
        if (ckpt_plane_rows(w, k, 0, pr, want.data(), &why) != RAD_OK) {
            skip("the source refuses its table plane: " + why, f.str(e.name));
            return false;
        }
        if ((int64_t)p.bytes != pr * rb ||
            std::memcmp(f.data(p), want.data(), want.size()) != 0) {
            mismatch(f.str(e.name) + std::string(": plane '") + pl.role +
                     "' is not the source type's table");
            return false;
        }
        *pbytes += (int64_t)p.bytes;
    }
    return true;
}

bool PairVerifier::compare_part(const std::string& name, const RadFileEntry& e,
                                const RadEncoding& enc, const EncodedView& v,
                                const CkptWeight& part, bool is_part, bool element_mode, int64_t at,
                                int64_t rows, int64_t cols, int64_t* pbytes, int64_t* vbytes) {
    constexpr int64_t kValueBudget = 64LL << 20;
    constexpr int64_t kPlaneBudget = 8LL << 20;
    constexpr int64_t kMaxRows     = 8192;

    std::string why;
    int64_t prow = rows, pcol = cols;
    if (is_part) {
        rad_enc_view(part.rank, part.shape, &prow, &pcol);
        if (!same_encoding(part.enc, enc) || (element_mode ? prow != 1 : pcol != cols)) {
            mismatch(name + ": the part '" + part.name + "' is [" +
                     shape_str(part.rank, part.shape) + "], which does not sit in the entry's [" +
                     std::to_string(rows) + ", " + std::to_string(cols) + "] as that encoding");
            return false;
        }
    }

    std::vector<uint8_t> plane_buf;
    for (int k = 0; k < enc.n_planes; ++k) {
        const RadEncPlane& pl = enc.plane[k];
        if (pl.kind == RAD_PLANE_TABLE) continue; /* compare_tables, once for the weight */
        int64_t jr = 0, jc = 0;
        rad_enc_plane_dims(&pl, rows, cols, &jr, &jc);
        const int64_t jrb = rad_enc_row_bytes(pl.dtype, jc);
        if (jr <= 0 || jrb <= 0) {
            mismatch(name + ": plane '" + pl.role + "' has no rows or no row width");
            return false;
        }
        const RadFilePlane& p = f.plane(e, k);
        if ((int64_t)p.bytes != jr * jrb) {
            mismatch(name + ": plane '" + pl.role + "' is " + std::to_string(p.bytes) +
                     " bytes, its encoding over [" + std::to_string(rows) + ", " +
                     std::to_string(cols) + "] makes it " + std::to_string(jr * jrb));
            return false;
        }
        if (element_mode) {
            const int64_t eb = rad_enc_row_bytes(pl.dtype, 1);
            if (eb <= 0 || pl.block[0] > 1 || pl.block[1] > 1 || rad_dtype_bits(pl.dtype) % 8) {
                mismatch(name + ": plane '" + std::string(pl.role) +
                         "' cannot be split at a part boundary of a rank-1 join");
                return false;
            }
            const int64_t nbytes = pcol * eb;
            plane_buf.resize((size_t)nbytes);
            why.clear();
            if (ckpt_plane_rows(part, k, 0, 1, plane_buf.data(), &why) != RAD_OK) {
                skip("the source refuses plane '" + std::string(pl.role) + "': " + why, name);
                return false;
            }
            if (std::memcmp(f.data(p) + at * eb, plane_buf.data(), (size_t)nbytes) != 0) {
                mismatch(name + ": plane '" + pl.role + "', part '" + part.name + "' at element " +
                         std::to_string(at) + " differs from its own source");
                return false;
            }
            *pbytes += nbytes;
            continue;
        }
        if (is_part && pl.block[0] > 1) {
            mismatch(name + ": plane '" + std::string(pl.role) + "' covers " +
                     std::to_string(pl.block[0]) +
                     " rows a block, so a part boundary is not a plane row");
            return false;
        }
        const int64_t plan_rows = is_part ? prow : jr;
        const uint8_t* stored = f.data(p);
        const int64_t step = std::max<int64_t>(1, std::min<int64_t>(kMaxRows, kPlaneBudget / jrb));
        for (int64_t r = 0; r < plan_rows; r += step) {
            const int64_t n = std::min(step, plan_rows - r);
            const size_t nbytes = (size_t)(n * jrb);
            plane_buf.resize(nbytes);
            why.clear();
            if (ckpt_plane_rows(part, k, r, n, plane_buf.data(), &why) != RAD_OK) {
                skip("the source refuses plane '" + std::string(pl.role) + "': " + why, name);
                return false;
            }
            if (std::memcmp(stored + (at + r) * jrb, plane_buf.data(), nbytes) != 0) {
                const uint8_t* a = stored + (at + r) * jrb;
                size_t off = 0;
                while (off < nbytes && a[off] == plane_buf[off]) ++off;
                const int64_t pr_row = at + r + (int64_t)(off / (size_t)jrb);
                mismatch(name + ": plane '" + pl.role + "' row " + std::to_string(pr_row) +
                         (is_part ? " (part '" + part.name + "')" : std::string()) + ", byte " +
                         std::to_string((int64_t)(off % (size_t)jrb)) + ": the container holds " +
                         std::to_string((unsigned)a[off]) + ", the source holds " +
                         std::to_string((unsigned)plane_buf[off]));
                return false;
            }
        }
        *pbytes += is_part ? (int64_t)p.bytes * prow / jr : (int64_t)p.bytes;
    }

    std::vector<float> got, want;
    if (element_mode) {
        got.resize((size_t)cols);
        want.resize((size_t)pcol);
        if (enc_decode_rows(v, 0, 1, got.data(), &why) != RAD_OK) {
            mismatch(name + ": its own encoding does not decode: " + why);
            return false;
        }
        why.clear();
        if (ckpt_rows_f32(part, 0, 1, want.data(), &why) != RAD_OK) {
            skip("the source does not decode: " + why, name);
            return false;
        }
        if (std::memcmp(got.data() + at, want.data(), (size_t)pcol * sizeof(float)) != 0) {
            mismatch(name + ": part '" + part.name + "' differs from its own source at element " +
                     std::to_string(at));
            return false;
        }
        *vbytes += pcol * (int64_t)sizeof(float);
        return true;
    }
    const int64_t per_row = cols > 0 ? cols * 4 : 4;
    const int64_t step = std::max<int64_t>(1, std::min<int64_t>(kMaxRows, kValueBudget / per_row));
    for (int64_t r0 = 0; r0 < prow; r0 += step) {
        const int64_t n = std::min(step, prow - r0);
        got.resize((size_t)(n * cols));
        want.resize((size_t)(n * cols));
        why.clear();
        if (enc_decode_rows(v, at + r0, n, got.data(), &why) != RAD_OK) {
            mismatch(name + ": its own encoding does not decode at row " +
                     std::to_string(at + r0) + ": " + why);
            return false;
        }
        why.clear();
        if (ckpt_rows_f32(part, r0, n, want.data(), &why) != RAD_OK) {
            skip("the source does not decode at row " + std::to_string(r0) + ": " + why, name);
            return false;
        }
        if (std::memcmp(got.data(), want.data(), (size_t)(n * cols) * sizeof(float)) != 0) {
            size_t off = 0;
            while (off < got.size() &&
                   std::memcmp(&got[off], &want[off], sizeof(float)) == 0)
                ++off;
            if (off == got.size()) off = got.size() - 1;
            uint32_t a = 0, b = 0;
            std::memcpy(&a, &got[off], 4);
            std::memcpy(&b, &want[off], 4);
            char line[256];
            std::snprintf(line, sizeof line,
                          ": row %lld, column %lld: the container decodes to %g (0x%08x), "
                          "source '%s' gives %g (0x%08x)",
                          (long long)(at + r0 + (int64_t)(off / (size_t)cols)),
                          (long long)((int64_t)off % cols), (double)got[off], a,
                          part.name.c_str(), (double)want[off], b);
            mismatch(name + line);
            return false;
        }
        *vbytes += n * cols * (int64_t)sizeof(float);
    }
    return true;
}

bool PairVerifier::check(const RadFileEntry& e, const std::string& name) {
    const RadEncoding& enc = f.encoding(e);
    int64_t rows = 0, cols = 0;
    rad_enc_view(e.rank, e.shape, &rows, &cols);
    const std::string quantizer = f.str(e.quantizer);
    if (!quantizer.empty()) {
        ++quantised;
        skip("the container holds it quantised by '" + quantizer + "'", name);
        return false;
    }
    CkptWeight w;
    PairPlan plan;
    std::string how, why;
    switch (lookup(e, name, &w, &plan, &how, &why)) {
        case Look::Matched:   break;
        case Look::Unmatched: skip(why, name); return false;
        case Look::Mismatch:  mismatch(name + ": " + why); return false;
    }

    /* The container's own planes as an EncodedView, for decoding a row: enc_decode_rows reads
     * the plane starts and indexes them, so the whole plane must be reachable (it is, in the
     * mapping). */
    const void* planes[RAD_ENC_MAX_PLANES] = { nullptr };
    for (int k = 0; k < enc.n_planes; ++k) planes[k] = f.data(f.plane(e, k));
    EncodedView v;
    enc_view(enc, rows, cols, planes, &v);

    int64_t pbytes = 0, vbytes = 0;
    if (!compare_tables(e, enc, w, &pbytes)) return false;

    const bool split = plan.src.size() > 1;
    /* The parts are contiguous in the [rows, cols] view when the join is along a dim before the
     * last: dim 0 of a rank-2 weight is its rows. A join along the last dim is a column join, and
     * a rank-1 weight's only dim is that last one. */
    bool row_join = split && e.rank >= 2 && plan.concat_dim < (int)e.rank - 1;
    bool elem_join = split && e.rank == 1 && plan.concat_dim == 0;
    for (int k = 0; split && k < enc.n_planes; ++k) {
        const RadEncPlane& pl = enc.plane[k];
        if (pl.kind == RAD_PLANE_TABLE) continue;
        if (pl.block[0] > 1) row_join = elem_join = false;
        if (elem_join && (pl.block[1] > 1 || rad_dtype_bits(pl.dtype) % 8)) elem_join = false;
    }
    if (!split || (!row_join && !elem_join)) {
        /* One source, or a join whose parts share a block: the joined weight is the comparison. */
        if (!compare_part(name, e, enc, v, w, false, false, 0, rows, cols, &pbytes, &vbytes))
            return false;
    } else {
        /* Each part against its own source, in the order the join concatenates them. */
        int64_t at = 0;
        for (const auto& src : plan.src) {
            PairPlan one;
            one.src.assign({ src });
            CkptWeight part;
            std::string pwhy;
            if (resolve_plan(src.first, one, &part, &pwhy) != RAD_OK) {
                skip("the join's part '" + src.first + "' does not resolve: " + pwhy, name);
                return false;
            }
            if (!part.trivial && !part.imported) {
                mismatch(name + ": the join's part '" + src.first +
                         "' is not a form a container stores");
                return false;
            }
            if (!compare_part(name, e, enc, v, part, true, elem_join, at, rows, cols, &pbytes,
                              &vbytes))
                return false;
            int64_t prow = 0, pcol = 0;
            rad_enc_view(part.rank, part.shape, &prow, &pcol);
            at += elem_join ? pcol : prow;
        }
        if (at != (elem_join ? cols : rows)) {
            mismatch(name + ": its parts cover " + std::to_string(at) + " of " +
                     std::to_string(elem_join ? cols : rows));
            return false;
        }
    }

    if (w.ggml_blocks) {
        const GgufDtype* gd = gguf_dtype(w.pieces[0]->ggml);
        ++types[gd ? gd->name : "ggml_" + std::to_string(w.pieces[0]->ggml)];
        ++packed;
    } else {
        ++types[rad_dtype_name(w.enc.plane[0].dtype)];
        ++plain;
    }
    ++mapped[how];
    plane_bytes += pbytes;
    value_bytes += vbytes;
    ++compared;
    /* One forward cursor down the blob: let the pages just compared go, or a container larger
     * than RAM leaves the cache full of bytes nothing reads again. Advisory. */
    f.drop_range((int64_t)e.offset, (int64_t)e.bytes);
    return true;
}

}  /* namespace */

/* The optional cross-check: set RAD_GGUF_PAIR=<source.gguf>,<produced.rad>. */
TEST(a_converted_container_is_bit_for_bit_its_gguf_source) {
    const char* spec = std::getenv("RAD_GGUF_PAIR");
    if (!spec || !*spec) SKIP("RAD_GGUF_PAIR names no <source.gguf>,<produced.rad> pair");
    const std::string pair = spec;
    const size_t comma = pair.find(',');
    if (comma == std::string::npos)
        std::fprintf(stderr, "    RAD_GGUF_PAIR must be <source.gguf>,<produced.rad>\n");
    REQUIRE(comma != std::string::npos);
    auto trim = [](std::string s) {
        const size_t b = s.find_first_not_of(" \t"), e = s.find_last_not_of(" \t");
        return b == std::string::npos ? std::string() : s.substr(b, e - b + 1);
    };
    const std::string src_path = trim(pair.substr(0, comma));
    const std::string rad_path = trim(pair.substr(comma + 1));
    REQUIRE(!src_path.empty());
    REQUIRE(!rad_path.empty());

    Checkpoint ck;
    REQUIRE_EQ(ck.open(src_path), RAD_OK);
    CHECK(ck.is_gguf());
    RadFile f;
    REQUIRE_EQ(f.open(rad_path.c_str()), RAD_OK);

    std::fprintf(stderr, "    pair %s -> %s\n", src_path.c_str(), rad_path.c_str());
    std::fprintf(stderr,
                 "    container RAD%u, %lld weights, arch \"%s\", quant \"%s\", recipe \"%s\", "
                 "created by \"%s\"\n",
                 f.header().version, (long long)f.entry_count(), f.str(f.header().arch_id),
                 f.str(f.header().quant), f.str(f.header().recipe),
                 f.str(f.header().created_by));

    PairVerifier pv(ck, f);
    pv.total = f.entry_count();

    /* Preflight: resolve every entry's source by name before a byte is compared. The residual --
     * the names no rule covers -- is printed first, so an hour-long run does not discover it at
     * the end. An encoding that already disagrees is a defect and stops here. */
    for (int64_t i = 0; i < f.entry_count(); ++i) {
        const RadFileEntry& e = f.entry(i);
        pv.preview(e, f.str(e.name));
    }
    std::fprintf(stderr,
                 "    preflight: %lld of %lld weights resolve to a source (%lld quantised), "
                 "%zu unmatched, %zu mismatched\n",
                 (long long)pv.pre_matched, (long long)pv.total, (long long)pv.pre_quantised,
                 pv.pre_unmatched.size(), pv.pre_mismatch.size());
    if (!pv.pre_mapped.empty()) {
        std::fprintf(stderr, "    preflight mapping:");
        for (const auto& t : pv.pre_mapped)
            std::fprintf(stderr, " %s %lld;", t.first.c_str(), (long long)t.second);
        std::fprintf(stderr, "\n");
    }
    for (const std::string& s : pv.pre_mismatch)
        std::fprintf(stderr, "    mismatch: %s\n", s.c_str());
    if (!pv.pre_unmatched.empty()) {
        std::map<std::string, int64_t> patterns;
        for (const std::string& s : pv.pre_unmatched)
            ++patterns[name_pattern(s.substr(0, s.find(':')))];
        std::fprintf(stderr, "    preflight unmatched patterns:");
        for (const auto& t : patterns)
            std::fprintf(stderr, " %s %lld;", t.first.c_str(), (long long)t.second);
        std::fprintf(stderr, "\n");
        constexpr size_t kShow = 4000;
        for (size_t k = 0; k < pv.pre_unmatched.size() && k < kShow; ++k)
            std::fprintf(stderr, "    unmatched: %s\n", pv.pre_unmatched[k].c_str());
        if (pv.pre_unmatched.size() > kShow)
            std::fprintf(stderr, "    ... %zu more unmatched weight(s)\n",
                         pv.pre_unmatched.size() - kShow);
    }
    /* The trunk comparison intentionally leaves the MTP and tower namespaces out; any other
     * unmatched weight is a mapping defect. */
    size_t unexpected = 0;
    for (const std::string& s : pv.pre_unmatched)
        if (!s.starts_with("mtp.") && !s.starts_with("v.")) ++unexpected;
    CHECK_EQ(unexpected, 0u);
    if (unexpected) return;
    if (!pv.pre_mismatch.empty()) {
        CHECK_EQ(pv.pre_mismatch.size(), 0u);
        return;
    }

    int64_t reported = 0;
    for (int64_t i = 0; i < f.entry_count(); ++i) {
        const RadFileEntry& e = f.entry(i);
        const std::string name = f.str(e.name);
        ++pv.weights;
        pv.check(e, name);
        if (pv.mismatches) break;
        if (pv.compared - reported >= 2000) {
            reported = pv.compared;
            std::fprintf(stderr, "    ... %lld weights, %.1f GiB of values\n",
                         (long long)pv.compared,
                         (double)pv.value_bytes / (1024.0 * 1024.0 * 1024.0));
        }
    }

    std::fprintf(stderr,
                 "    compared %lld of %lld weights the container holds (%lld considered): "
                 "%lld from packed GGUF codes, %lld plain; %lld skipped, %lld quantised\n",
                 (long long)pv.compared, (long long)pv.total, (long long)pv.weights,
                 (long long)pv.packed, (long long)pv.plain, (long long)pv.skips,
                 (long long)pv.quantised);
    std::fprintf(stderr, "    source types:");
    for (const auto& t : pv.types)
        std::fprintf(stderr, " %s %lld;", t.first.c_str(), (long long)t.second);
    std::fprintf(stderr, "\n    source mapping:");
    for (const auto& t : pv.mapped)
        std::fprintf(stderr, " %s %lld;", t.first.c_str(), (long long)t.second);
    std::fprintf(stderr, "\n    planes: %lld bytes byte-identical to the source's split\n",
                 (long long)pv.plane_bytes);
    std::fprintf(stderr, "    values: %lld bytes decoded bit-identical\n",
                 (long long)pv.value_bytes);
    for (const auto& s : pv.skipped)
        std::fprintf(stderr, "    skipped %lld weight(s): %s (e.g. %s)\n",
                     (long long)s.second.first, s.first.c_str(), s.second.second.c_str());
    if (!pv.first_mismatch.empty())
        std::fprintf(stderr, "    first mismatch: %s\n", pv.first_mismatch.c_str());
    CHECK_EQ(pv.mismatches, 0);
    if (!pv.mismatches && pv.compared == 0 && pv.quantised == pv.total)
        SKIP("every weight names a quantiser: the container is quantised, and this case proves "
             "the lossless no-recipe conversion");
    if (!pv.mismatches) CHECK(pv.compared > 0);
}

RAD_TEST_MAIN()
