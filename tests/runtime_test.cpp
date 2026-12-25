/* runtime_test.cpp -- the run phase, against a hand-built Program and a kernel plugin that
 * records its calls.
 *
 * Building the Program by hand keeps each failure attributable: through a real builder, a bucket
 * table indexed off by one and a declare phase that built wrong boundaries look the same.
 *
 * The device layer is the real one, on the host backend: device memory is host memory and each
 * stream is a worker thread, so ordering bugs show as races. "A pending weight causes a stream
 * wait, not a host sync" is checked through Ctx::stream_waits() and the device layer's count of
 * host blocks (rad_dev_host_blocks).
 */
#include "rad_test.h"
#include "host_kargs_main.h"
#include "rad_prefill_split.h"

#include "device/device.h"
#include "runtime/arena.h"
#include "plugin/registry.h"
#include "runtime/ctx.h"
#include "runtime/kvbind.h"
#include "mem/kv.h"
#include "kvstream/bind.h"
#include "kvstream/plan.h"
#include "kvstream/stage.h"
#include "runtime/rank_barrier.h"
#include "runtime/residency.h"
#include "runtime/rowprefetch.h"
#include "runtime/wtab.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <thread>

using rad::Ctx;
using rad::CtxDesc;
using rad::Program;

/* ================================================================== the fake kernel plugin */
/* Records what it was called with. Its push_back allocates, which is fine: the rule is that the
 * runtime does not allocate on the step path, and this stands in for a kernel launch. */
struct Rec {
    const char* kernel = nullptr;
    long long   sk = 0;   /* a tuned axis, read the way a real kernel reads one */
    RadStream   stream = nullptr;
    int         n_t = 0;
    RadTensor   t[8]{};
    long long   M = -1;
    int         rank = 0, world = 0;
    int32_t     kv_used_max_h = -1;
    void*       scratch = nullptr;
    int64_t     scratch_bytes = 0;
    void*       instance = nullptr;
};

static std::vector<Rec> g_rec;

static int record(const char* name, const RadArgs* a, RadStream s) {
    Rec r;
    r.kernel = name;
    rad_args_geti(a, "sk", &r.sk);
    r.stream = s;
    r.n_t = a->n_t;
    for (int i = 0; i < a->n_t && i < 8; ++i) r.t[i] = a->t[i];
    rad_args_geti(a, "M", &r.M);
    r.rank = a->rank;
    r.world = a->world_size;
    r.kv_used_max_h = a->kv_used_max_h;
    r.scratch = a->scratch;
    r.scratch_bytes = a->scratch_bytes;
    r.instance = a->instance;
    g_rec.push_back(r);
    return RAD_OK;
}

static int k_m16 (const RadArgs* a, RadStream s) { return record("m16",  a, s); }
static int k_m64 (const RadArgs* a, RadStream s) { return record("m64",  a, s); }
static int k_pre (const RadArgs* a, RadStream s) { return record("prefill", a, s); }
static int k_bad (const RadArgs* a, RadStream s) { record("bad", a, s); return RAD_E_SHAPE; }
static int k_null(const RadArgs*,   RadStream)            { return RAD_OK; }   /* for the cost probe */

/* ================================================================== the fake residency table */
/* A slot per weight handle below slot.size(); none beyond. */
struct TableResidency : rad::ResidencyTable {
    std::vector<rad::WeightSlot> slot;
    mutable int                  lookups = 0;
    uint64_t                     ep = 1;

    std::vector<rad_weight>      changed;

    const rad::WeightSlot* lookup(rad_weight w) const override {
        ++lookups;
        return (size_t)w < slot.size() ? &slot[(size_t)w] : nullptr;
    }
    uint64_t epoch() const override { return ep; }
    const std::vector<rad_weight>& changes() const override { return changed; }
    void clear_changes() override { changed.clear(); }
    /* What the mover does: a new pointer, a new generation, and the weight named as changed. */
    void move(rad_weight w, void* p) {
        slot[(size_t)w].ptr = p;
        ++slot[(size_t)w].generation;
        ++ep;
        changed.push_back(w);
    }
};

/* ================================================================== the fixture */
static std::function<void(Ctx&)> g_body;
static void arch_step_trampoline(RadCtx* c, const RadBatch*) {
    if (g_body) g_body(*static_cast<Ctx*>(c));
}

/* The gemm_nt schema, three positional operands. Static so the pointer outlives the Program. */
static const RadParamSpec   g_gemm_params[] = {
    { "M", RAD_P_INT, RAD_REQUIRED }, { "N", RAD_P_INT, RAD_REQUIRED },
    { "K", RAD_P_INT, RAD_REQUIRED }, { "dtype", RAD_P_STR, RAD_REQUIRED },
};
static const RadOperandSpec g_gemm_opds[] = {
    { "a", RAD_OPD_IN, 0 }, { "b", RAD_OPD_WEIGHT, 0 }, { "y", RAD_OPD_OUT, 0 },
};
static const RadOpSchema g_gemm_schema = {
    "gemm_nt", g_gemm_params, 4, g_gemm_opds, 3, "A[M,K] x B[N,K]^T -> Y[M,N]"
};

/* The same GEMM over a table of experts' weights. */
static const RadOperandSpec g_moe_opds[] = {
    { "a", RAD_OPD_IN, 0 }, { "b", RAD_OPD_WTAB, 0 }, { "y", RAD_OPD_OUT, 0 },
};
static const RadOpSchema g_moe_schema = {
    "moe_gemm", g_gemm_params, 4, g_moe_opds, 3, "A[M,K] x B[e][N,K]^T -> Y[M,N]"
};

/* A grouped GEMM over two tables, as a routed layer's classes of experts are. */
static const RadOperandSpec g_moe2_opds[] = {
    { "a", RAD_OPD_IN, 0 }, { "b", RAD_OPD_WTAB, 0 }, { "c", RAD_OPD_WTAB, 0 },
    { "y", RAD_OPD_OUT, 0 },
};
static const RadOpSchema g_moe2_schema = {
    "moe_gemm2", g_gemm_params, 4, g_moe2_opds, 4, "A[M,K] x {B, C}[e][N,K]^T -> Y[M,N]"
};

static uint16_t g_weight_bytes[64];   /* somewhere for WeightInfo::ptr to point */
static uint16_t g_moved_bytes[64];    /* where a "relocated" weight lives */

struct Fixture {
    Program                    P;
    std::deque<RadKernelInfo>  infos;
    std::deque<rad::KernelRow> rows;
    std::vector<rad::KVPoolBinding> kv;      /* CtxDesc::kv */
    rad::Registry*             registry = nullptr;
    Ctx                        ctx;
    RadBatch                   batch{};

    Fixture() {
        P.meta.n_layers = 2;
        P.meta.n_expert = 4;
        P.arena_bytes   = 8192;
        P.scratch_bytes = 256;
        P.weights.resize(1);   /* handles are 1-based; index 0 is the sentinel */
        P.buffers.resize(1);
        P.ops.resize(1);
    }

    rad_weight add_weight(const char* name, uint32_t dt, int64_t d0, int64_t d1, void* ptr) {
        rad::WeightInfo w;
        w.name = name;
        w.decl.dtype = dt;
        w.decl.rank = 2;
        w.decl.shape[0] = d0;
        w.decl.shape[1] = d1;
        w.ptr = ptr;
        P.weights.push_back(w);
        return (rad_weight)(P.weights.size() - 1);
    }

    rad_buf add_buffer(const char* name, uint32_t dt, int64_t d0, int64_t d1, int64_t off) {
        rad::BufferInfo b;
        b.name = name;
        b.decl.dtype = dt;
        b.decl.rank = 2;
        b.decl.shape[0] = d0;
        b.decl.shape[1] = d1;
        b.decl.domain = RAD_DOMAIN_DEVICE;
        b.bytes = rad_dtype_bytes(dt, d0 * d1);
        b.arena_offset = off;
        P.buffers.push_back(b);
        return (rad_buf)(P.buffers.size() - 1);
    }

    /* One op, one band per (hi, launch, kernel name). A null launch leaves that band unresolved,
     * like a hole in the bucket table. */
    rad_op add_op(const char* op, const char* ranged_key,
                  const std::vector<int64_t>& hi,
                  const std::vector<RadLaunchFn>& launch,
                  const std::vector<const char*>& kname,
                  const RadOpSchema* schema,
                  const std::vector<rad_weight>& weights) {
        rad::OpInfo o;
        o.op = op;
        o.index = (int32_t)P.ops.size();
        o.ranged_key = ranged_key;
        o.range_lo = 1;
        o.range_hi = hi.empty() ? 0 : hi.back();
        o.schema = schema;
        o.weights = weights;
        o.base.set_i("N", 8);
        o.base.set_i("K", 4);
        o.base.set_s("dtype", "bf16");

        for (size_t i = 0; i < hi.size(); ++i) {
            rad::Band b;
            b.hi = hi[i];
            b.miss[RAD_DOMAIN_HOST] = "the fake plugin has no host kernels";
            if (launch[i]) {
                infos.push_back(RadKernelInfo{});
                RadKernelInfo& ki = infos.back();
                ki.name   = kname[i];
                ki.op     = op;
                ki.family = "test";
                ki.domain = RAD_DOMAIN_DEVICE;
                ki.launch = launch[i];

                rows.push_back(rad::KernelRow{});
                rad::KernelRow& kr = rows.back();
                kr.info = &ki;
                kr.plugin = "fake";
                kr.index = (int)i;

                rad::Resolved& r = b.dom[RAD_DOMAIN_DEVICE];
                r.row = &kr;
                r.scratch_bytes = 128;
                r.tune_source = "axis defaults";
                r.geom.set_i(ranged_key, hi[i]);
                r.geom.set_i("N", 8);
                r.geom.set_i("K", 4);
                r.geom.set_s("dtype", "bf16");
            } else {
                b.miss[RAD_DOMAIN_DEVICE] = "no kernel serves this band";
            }
            o.bands.push_back(b);
        }
        P.ops.push_back(o);
        return (rad_op)(P.ops.size() - 1);
    }

    bool row_prefetch = true;   /* CtxDesc::row_prefetch */

    int start(rad::ResidencyTable* res = nullptr, bool profile = false, bool record = false,
              uint64_t (*pass_key)(RadCtx*, const RadBatch*, const int32_t*) = nullptr) {        CtxDesc d;
        d.program     = &P;
        d.rank        = 1;
        d.world_size  = 2;
        d.arch_step   = arch_step_trampoline;
        d.arch_pass_key = pass_key;
        d.residency   = res;
        d.profile_ops = profile;
        d.row_prefetch = row_prefetch;
        d.kv          = kv;
        d.registry    = registry;
        /* The arch bodies here issue whatever a case asks, which the batch does not describe, so
         * no pass may be recorded and replayed under the batch's key (a card records passes; the
         * host backend cannot). A case about the recording decision itself asks for it. */
        d.record_passes = record;
        return ctx.init(d);
    }

    int step(int n_tok, int step_no, const std::function<void(Ctx&)>& body) {
        batch.phase = n_tok > 1 ? RAD_PHASE_PREFILL : RAD_PHASE_DECODE;
        batch.step  = step_no;
        batch.n_tok = n_tok;
        batch.n_seq = 1;
        g_body = body;
        int s = ctx.run_step(&batch);
        g_body = nullptr;
        return s;
    }

    struct XYW { rad_weight w; rad_buf x, y; };
    XYW add_xyw(const char* wname = "blk.0.w", void* wptr = g_weight_bytes) {
        return {
            add_weight(wname, RAD_BF16, 8, 4, wptr),
            add_buffer("x", RAD_BF16, 64, 4, 0),
            add_buffer("y", RAD_BF16, 64, 8, 1024),
        };
    }

    rad_op add_gemm(rad_weight w, RadLaunchFn fn = k_pre, const char* kname = "prefill",
                    const RadOpSchema* schema = &g_gemm_schema) {
        return add_op("gemm_nt", "M", { 8192 }, { fn }, { kname }, schema, { w });
    }

    int run_op(int n_tok, int step_no, rad_op op, rad_buf x, rad_weight w, rad_buf y,
               int64_t n = RAD_N_BATCH) {
        return step(n_tok, step_no, [&](Ctx& c) {
            RadOperand opd[3] = { RAD_B(x), RAD_W(w), RAD_B(y) };
            CHECK_OK(c.issue(op, opd, 3, n));
        });
    }
};

/* ================================================================== tests */

/* Bucket boundaries are the constraint values and a band is inclusive at its upper bound (spec
 * §2.2). Off by one here means a prefill kernel running at M=1, a loss invisible in the output. */
TEST(bucket_table_indexes_at_band_boundaries) {
    Fixture f;
    auto [w, x, y] = f.add_xyw();
    rad_op op = f.add_op("gemm_nt", "M", { 16, 64, 8192 },
                         { k_m16, k_m64, k_pre }, { "m16", "m64", "prefill" },
                         &g_gemm_schema, { w });
    CHECK_OK(f.start());

    const int64_t probes[] = { 1, 15, 16, 17, 63, 64, 65, 8191, 8192 };
    const char*   want[]   = { "m16", "m16", "m16", "m64", "m64", "m64",
                               "prefill", "prefill", "prefill" };

    g_rec.clear();
    CHECK_OK(f.step(1, 0, [&](Ctx& c) {
        for (int64_t n : probes) {
            RadOperand opd[3] = { RAD_B(x), RAD_W(w), RAD_B(y) };
            CHECK_OK(c.issue(op, opd, 3, n));
        }
    }));

    REQUIRE_EQ(g_rec.size(), sizeof(probes) / sizeof(probes[0]));
    for (size_t i = 0; i < g_rec.size() && i < sizeof(want) / sizeof(want[0]); ++i) {
        CHECK_EQ(std::string(g_rec[i].kernel), std::string(want[i]));
        /* The geometry the kernel sees is the band's, collapsed to its upper bound. */
        CHECK_EQ(g_rec[i].M, (long long)(i < 3 ? 16 : i < 6 ? 64 : 8192));
    }

    /* RAD_N_BATCH means the batch's token count, which almost every op wants. */
    g_rec.clear();
    CHECK_OK(f.run_op(40, 1, op, x, w, y));
    REQUIRE_EQ(g_rec.size(), (size_t)1);
    CHECK_EQ(std::string(g_rec[0].kernel), std::string("m64"));

    /* The rank's identity reaches the kernel, since collectives need it (spec §9). */
    CHECK_EQ(g_rec[0].rank, 1);
    CHECK_EQ(g_rec[0].world, 2);
    CHECK_EQ(g_rec[0].scratch_bytes, (int64_t)128);
    CHECK(g_rec[0].scratch == f.ctx.scratch());
    CHECK(g_rec[0].stream == f.ctx.stream());
}

/* rad_buf_ptr is arena_base + BufferInfo::arena_offset, and an operand offset is element
 * arithmetic on top of it; nothing is allocated and no table is walked. */
TEST(arena_offsets_and_operand_offsets) {
    Fixture f;
    auto [w, x, y] = f.add_xyw();
    rad_op op = f.add_gemm(w);
    CHECK_OK(f.start());

    char* base = (char*)f.ctx.arena_base();
    CHECK(base != nullptr);
    CHECK((char*)f.ctx.buf_ptr(x) == base + 0);
    CHECK((char*)f.ctx.buf_ptr(y) == base + 1024);
    CHECK(f.ctx.weight_ptr(w) == (void*)g_weight_bytes);

    /* The scratch region is at the tail, past the plan, page-aligned. */
    CHECK((char*)f.ctx.scratch() >= base + 8192);
    CHECK(((uintptr_t)f.ctx.scratch() & (RAD_ALIGN_UNIT - 1)) == 0);

    g_rec.clear();
    CHECK_OK(f.step(4, 0, [&](Ctx& c) {
        /* y offset by 8 bf16 elements = 16 bytes, one row of the [64, 8] plane. The row count
         * must come down to 63 with it: an offset does not shrink the extents, so
         * `RAD_B_AT(y, 8)` alone describes 64 rows starting one row in, reaching eight elements
         * past the buffer, which the runtime refuses by name (core/runtime/issue.cpp). */
        RadOperand opd[3] = { RAD_B(x), RAD_W(w), RAD_B_N(y, 8, 63) };
        CHECK_OK(c.issue(op, opd, 3, RAD_N_BATCH));
    }));
    REQUIRE_EQ(g_rec.size(), (size_t)1);
    CHECK_EQ(g_rec[0].n_t, 3);
    CHECK(g_rec[0].t[0].data == base + 0);
    CHECK(g_rec[0].t[1].data == (void*)g_weight_bytes);
    CHECK(g_rec[0].t[2].data == base + 1024 + 16);

    /* Shapes and strides come off the declaration; dtype off the weight's stored layout. */
    CHECK_EQ(g_rec[0].t[0].shape[0], (int64_t)64);
    CHECK_EQ(g_rec[0].t[0].shape[1], (int64_t)4);
    CHECK_EQ(g_rec[0].t[0].stride[0], (int64_t)4);
    CHECK_EQ(g_rec[0].t[0].stride[1], (int64_t)1);
    CHECK_EQ(g_rec[0].t[1].shape[0], (int64_t)8);
    CHECK_EQ(g_rec[0].t[1].shape[1], (int64_t)4);
    CHECK_EQ((int)g_rec[0].t[1].dtype, (int)RAD_BF16);
}


/* Check the operand delivered to a kernel, rather than only its replacement descriptor. */
TEST(generator_replacement_slots_bind_without_changing_the_base_weight) {
    Fixture f;
    uint16_t base[4] = {0x3f80,0x4000,0x4040,0x4080}; // BF16 1,2,3,4.
    const uint16_t slot_values[8] = {0x4120,0x4130,0x4140,0x4150,
                                     0x41a0,0x41a8,0x41b0,0x41b8};
    const rad_weight w = f.add_weight("projector.weight", RAD_BF16, 1, 4, base);
    const rad_buf x = f.add_buffer("x", RAD_BF16, 1, 4, 0);
    const rad_buf y = f.add_buffer("y", RAD_BF16, 1, 1, 128);
    const rad_buf slots = f.add_buffer("replacement.slots", RAD_BF16, 2, 4, 256);
    auto& replacement = f.P.lora_replacements[w];
    replacement.slots = slots; replacement.rows = 4; replacement.row_mixer = true;
    const rad_op op = f.add_op("gemm_nt", "M", {16}, {k_m16}, {"replacement"},
                               &g_gemm_schema, {w});
    f.P.ops[op].base.set_i("N", 1);
    f.P.ops[op].bands[0].dom[RAD_DOMAIN_DEVICE].geom.set_i("N", 1);
    REQUIRE_EQ(f.start(), RAD_OK);
    auto* packed = static_cast<uint16_t*>(f.ctx.buf_ptr(slots));
    REQUIRE(packed);
    std::memcpy(packed, slot_values, sizeof(slot_values));
    f.batch.gen = 1;
    int tick = 0;
    for (const int slot : {-1,0,1,-1}) {
        f.ctx.set_gen_lora_slot(slot);
        g_rec.clear();
        CHECK_OK(f.step(1, tick++, [&](Ctx& ctx) {
            RadOperand operands[3] = {RAD_B(x), RAD_W(w), RAD_B(y)};
            CHECK_OK(ctx.issue(op, operands, 3, RAD_N_BATCH));
        }));
        REQUIRE_EQ(g_rec.size(), size_t(1));
        const uint16_t* expected = slot < 0 ? base : slot_values + 4 * slot;
        REQUIRE(g_rec[0].t[1].data == (slot < 0 ? base : packed + 4 * slot));
        CHECK_EQ(g_rec[0].t[1].dtype, uint32_t(RAD_BF16));
        auto* actual = static_cast<const uint16_t*>(g_rec[0].t[1].data);
        for (int i = 0; i < 4; ++i) CHECK_EQ(actual[i], expected[i]);
        CHECK(f.ctx.weight_ptr(w) == base);
        CHECK_EQ(base[0], uint16_t(0x3f80));
    }
    f.ctx.set_gen_lora_slot(2);
    CHECK_EQ(f.step(1, tick, [&](Ctx& ctx) {
        RadOperand operands[3] = {RAD_B(x), RAD_W(w), RAD_B(y)};
        ctx.issue(op, operands, 3, RAD_N_BATCH);
    }), RAD_E_STATE);
    f.ctx.set_gen_lora_slot(-1);
}

/* rows > 0 narrows dim 0 and leaves every stride alone. That is how a prefill chunk of `rows`
 * tokens issues against a buffer sized at max_tok; it is only sound on the outermost dimension,
 * which is why the ABI narrows dim 0 and nothing else. */
TEST(rows_narrows_dim0_and_keeps_strides) {
    Fixture f;
    auto [w, x, y] = f.add_xyw();
    rad_op op = f.add_gemm(w);
    CHECK_OK(f.start());

    g_rec.clear();
    CHECK_OK(f.step(7, 0, [&](Ctx& c) {
        RadOperand opd[3] = { RAD_B_N(x, 0, 7), RAD_W(w), RAD_B_N(y, 0, 7) };
        CHECK_OK(c.issue(op, opd, 3, RAD_N_BATCH));
    }));
    REQUIRE_EQ(g_rec.size(), (size_t)1);
    CHECK_EQ(g_rec[0].t[0].shape[0], (int64_t)7);
    CHECK_EQ(g_rec[0].t[0].shape[1], (int64_t)4);
    CHECK_EQ(g_rec[0].t[0].stride[0], (int64_t)4);   /* unchanged: it is a product of dims 1.. */
    CHECK_EQ(g_rec[0].t[0].stride[1], (int64_t)1);
    CHECK_EQ(g_rec[0].t[2].shape[0], (int64_t)7);
    CHECK_EQ(g_rec[0].t[2].shape[1], (int64_t)8);
    CHECK_EQ(g_rec[0].t[2].stride[0], (int64_t)8);
    /* The buffer itself is still the full max_tok extent; only this view is narrow. */
    CHECK_EQ(f.P.buffers[x].decl.shape[0], (int64_t)64);
}

/* A kernel returning negative at issue is a selection bug, not a runtime condition: the step
 * aborts, its requests fail, the kernel and geometry are named, and nothing falls back silently
 * (spec §17). */
TEST(negative_launch_aborts_the_step_by_name) {
    Fixture f;
    auto [w, x, y] = f.add_xyw();
    rad_op good = f.add_gemm(w);
    rad_op bad  = f.add_op("gemm_nt", "M", { 8192 }, { k_bad }, { "wrongshape" }, &g_gemm_schema, { w });
    CHECK_OK(f.start());

    g_rec.clear();
    int second = RAD_OK;
    int s = f.step(4, 0, [&](Ctx& c) {
        RadOperand opd[3] = { RAD_B(x), RAD_W(w), RAD_B(y) };
        c.issue(bad, opd, 3, RAD_N_BATCH);
        /* rad_arch_step is void and cannot know the step is lost, so it keeps going. The rest of
         * the step must not launch: the output is already wrong, and the first error would be
         * buried under many more. */
        second = c.issue(good, opd, 3, RAD_N_BATCH);
    });

    CHECK_EQ(s, RAD_E_SHAPE);
    CHECK_EQ(second, RAD_E_SHAPE);
    REQUIRE_EQ(g_rec.size(), (size_t)1);              /* only the failing kernel ever ran */
    CHECK_EQ(std::string(g_rec[0].kernel), std::string("bad"));

    const char* msg = f.ctx.step_error();
    CHECK(std::strstr(msg, "wrongshape") != nullptr);          /* the kernel, by name */
    CHECK(std::strstr(msg, "fake") != nullptr);                /* and the plugin it came from */
    CHECK(std::strstr(msg, "gemm_nt") != nullptr);             /* the op */
    CHECK(std::strstr(msg, "N=8") != nullptr);                 /* the geometry */
    CHECK(std::strstr(msg, "K=4") != nullptr);
    CHECK(std::strstr(msg, "M=8192") != nullptr);

    /* The next step starts clean: the failure is per step, not per Ctx. */
    g_rec.clear();
    CHECK_OK(f.run_op(4, 1, good, x, w, y));
    CHECK_EQ(g_rec.size(), (size_t)1);
}

/* A weight the mover has in flight is waited on with a stream wait, once per generation, and the
 * host never blocks. This lets placement be dynamic without serialising the step (spec §5.4). */
TEST(pending_weight_waits_on_the_stream_not_the_host) {
    Fixture f;
    auto [w, x, y] = f.add_xyw("blk.0.expert3.w");
    rad_op op = f.add_gemm(w);

    TableResidency res;
    res.slot.assign(f.P.weights.size(), rad::WeightSlot{});
    rad::WeightSlot& slot = res.slot[(size_t)w];
    RadEvent moving = nullptr;
    CHECK_OK(rad_event_create(&moving));
    slot.ptr        = g_moved_bytes;        /* the mover relocated it out from under WeightInfo */
    slot.ready      = moving;               /* and the transfer is still in flight */
    slot.generation = 1;

    CHECK_OK(f.start(&res));

    const int64_t blocks0 = rad::rad_dev_host_blocks();

    g_rec.clear();
    CHECK_OK(f.step(4, 0, [&](Ctx& c) {
        RadOperand opd[3] = { RAD_B(x), RAD_W(w), RAD_B(y) };
        CHECK_OK(c.issue(op, opd, 3, RAD_N_BATCH));
        CHECK_OK(c.issue(op, opd, 3, RAD_N_BATCH));   /* same generation, second time */
    }));

    /* One wait, not two: a stream wait orders everything issued after it, so repeating it per
     * issue would add thousands of runtime calls per step for nothing. */
    CHECK_EQ(f.ctx.stream_waits(), (int64_t)1);
    /* No host synchronisation of any kind: none the runtime counts (Ctx::host_syncs), and none
     * that reached the device layer by a route the runtime does not count. */
    CHECK_EQ(f.ctx.host_syncs(), (int64_t)0);
    CHECK_EQ(rad::rad_dev_host_blocks() - blocks0, (int64_t)0);
    /* The residency table, not WeightInfo, decided where the bytes are. */
    REQUIRE_EQ(g_rec.size(), (size_t)2);
    CHECK(g_rec[0].t[1].data == (void*)g_moved_bytes);
    CHECK(g_rec[0].t[1].data != (void*)g_weight_bytes);

    /* A new transfer into the slot bumps the generation, which re-arms the wait. */
    slot.generation = 2;
    CHECK_OK(f.run_op(4, 1, op, x, w, y));
    CHECK_EQ(f.ctx.stream_waits(), (int64_t)2);

    /* A settled weight (no event) costs no wait, the common case even under expert offload since
     * a hot expert stays put for many steps. */
    slot.ready = nullptr;
    slot.generation = 3;
    CHECK_OK(f.run_op(4, 2, op, x, w, y));
    CHECK_EQ(f.ctx.stream_waits(), (int64_t)2);

    f.ctx.shutdown();
    rad_event_destroy(moving);
}

/* A stream wait orders only the stream it is put on, so each lane that reads a weight in flight
 * waits for it once: lane 0 reading a weight lane 1 already waited on must not run ahead of the
 * copy. */
TEST(a_pending_weight_is_waited_on_by_each_lane_that_reads_it) {
    Fixture f;
    auto [w, x, y] = f.add_xyw("blk.0.dense.w");
    rad_op op = f.add_gemm(w);

    TableResidency res;
    res.slot.assign(f.P.weights.size(), rad::WeightSlot{});
    rad::WeightSlot& slot = res.slot[(size_t)w];
    RadEvent moving = nullptr;
    CHECK_OK(rad_event_create(&moving));
    slot.ptr        = g_moved_bytes;
    slot.ready      = moving;
    slot.generation = 1;

    CHECK_OK(f.start(&res));
    CHECK_OK(f.step(4, 0, [&](Ctx& c) {
        RadOperand opd[3] = { RAD_B(x), RAD_W(w), RAD_B(y) };
        CHECK_OK(c.set_lane(1));
        CHECK_OK(c.issue(op, opd, 3, RAD_N_BATCH));
        CHECK_OK(c.set_lane(0));
        CHECK_OK(c.issue(op, opd, 3, RAD_N_BATCH));
        CHECK_OK(c.issue(op, opd, 3, RAD_N_BATCH));   /* lane 0 again: already ordered */
    }));
    CHECK_EQ(f.ctx.stream_waits(), (int64_t)2);

    /* A new transfer re-arms the wait on both lanes. */
    slot.generation = 2;
    CHECK_OK(f.step(4, 1, [&](Ctx& c) {
        RadOperand opd[3] = { RAD_B(x), RAD_W(w), RAD_B(y) };
        CHECK_OK(c.issue(op, opd, 3, RAD_N_BATCH));
        CHECK_OK(c.set_lane(1));
        CHECK_OK(c.issue(op, opd, 3, RAD_N_BATCH));
        CHECK_OK(c.set_lane(0));
    }));
    CHECK_EQ(f.ctx.stream_waits(), (int64_t)4);

    f.ctx.shutdown();
    rad_event_destroy(moving);
}

/* With no residency table (all in VRAM: everything on tier 0, the mover never runs) the lookup
 * collapses to WeightInfo::ptr and there is nothing to wait on. The common case must not pay for
 * the dynamic one. */
TEST(all_in_vram_collapses_to_weightinfo_ptr) {
    Fixture f;
    auto [w, x, y] = f.add_xyw();
    rad_op op = f.add_gemm(w);
    CHECK_OK(f.start(nullptr));

    g_rec.clear();
    CHECK_OK(f.run_op(4, 0, op, x, w, y));
    CHECK_EQ(f.ctx.stream_waits(), (int64_t)0);
    CHECK(g_rec[0].t[1].data == (void*)g_weight_bytes);
}

/* A weight table resolves only the entries that moved. A routed layer's table is its whole expert
 * set and the mover changes a few experts per step, so a full re-resolve would be tens of
 * thousands of lookups. The table resolves the entries the residency table names and patches the
 * device array. */
TEST(a_weight_table_resolves_only_the_entries_that_moved) {
    static uint16_t expert_bytes[4][32], moved_expert[32];
    Fixture f;
    std::vector<rad_weight> w;
    for (int e = 0; e < 4; ++e)
        w.push_back(f.add_weight(("blk.0.e" + std::to_string(e)).c_str(), RAD_BF16, 8, 4,
                                 expert_bytes[e]));
    rad_buf x = f.add_buffer("x", RAD_BF16, 64, 4, 0);
    rad_buf y = f.add_buffer("y", RAD_BF16, 64, 8, 1024);
    rad_op  op = f.add_op("moe_gemm", "M", { 8192 }, { k_pre }, { "prefill" }, &g_moe_schema, w);

    TableResidency res;
    res.slot.assign(f.P.weights.size(), rad::WeightSlot{});
    for (int e = 0; e < 4; ++e) res.slot[(size_t)w[(size_t)e]].ptr = expert_bytes[e];
    CHECK_OK(f.start(&res));

    auto issue_twice = [&](int step_no) {
        g_rec.clear();
        CHECK_OK(f.step(4, step_no, [&](Ctx& c) {
            RadOperand opd[3] = { RAD_B(x), RAD_WTAB(w[0], 4), RAD_B(y) };
            CHECK_OK(c.issue(op, opd, 3, RAD_N_BATCH));
            CHECK_OK(c.issue(op, opd, 3, RAD_N_BATCH));
        }));
    };
    /* What the kernel would read: the device table, copied back through the step's stream so the
     * check holds on the fakes and on a real backend. */
    auto entries = [&]() {
        std::vector<void*> v(4, nullptr);
        CHECK_OK(rad_memcpy_async(v.data(), g_rec[0].t[1].data, 4 * sizeof(void*), f.ctx.stream()));
        CHECK_OK(rad_stream_sync(f.ctx.stream()));
        return v;
    };

    issue_twice(0);
    CHECK_EQ(res.lookups, 4);                      /* the first issue walked, the second did not */
    std::vector<void*> v = entries();
    for (int e = 0; e < 4; ++e) CHECK(v[(size_t)e] == (void*)expert_bytes[e]);

    issue_twice(1);                                /* nothing moved: no walk */
    CHECK_EQ(res.lookups, 4);

    /* The mover relocates expert 2 and says so: one entry is resolved, not four. */
    res.move(w[2], moved_expert);
    issue_twice(2);
    CHECK_EQ(res.lookups, 5);
    v = entries();
    CHECK(v[2] == (void*)moved_expert);
    CHECK(v[1] == (void*)expert_bytes[1]);
    CHECK(v[3] == (void*)expert_bytes[3]);

    /* Moved and moved back before the next issue: resolved once more, and the device array ends
     * where the residency table says. */
    res.move(w[1], moved_expert);
    res.move(w[1], expert_bytes[1]);
    issue_twice(3);
    v = entries();
    CHECK(v[1] == (void*)expert_bytes[1]);
    CHECK(v[2] == (void*)moved_expert);
}

/* An op's tables are patched together. A routed GEMM names a table a class of experts, and a pass
 * the stager armed for moves a few entries of each at every issue: the entries that moved go out
 * in one dispatch for the op, not one a table, as long as they fit a patch block; a second block
 * is dispatched when they do not, and every entry lands either way. */
TEST(an_ops_weight_tables_are_patched_in_one_dispatch) {
    constexpr int kE = 32;                       /* experts a table */
    static uint16_t home[2 * kE][8], away[2 * kE][8];
    Fixture f;
    std::vector<rad_weight> w;
    for (int e = 0; e < 2 * kE; ++e)
        w.push_back(f.add_weight(("blk.0.e" + std::to_string(e)).c_str(), RAD_BF16, 8, 4, home[e]));
    rad_buf x = f.add_buffer("x", RAD_BF16, 64, 4, 0);
    rad_buf y = f.add_buffer("y", RAD_BF16, 64, 8, 1024);
    rad_op  op = f.add_op("moe_gemm2", "M", { 8192 }, { k_pre }, { "prefill" }, &g_moe2_schema, w);
    f.P.ops[op].weight_opd.assign((size_t)kE, 1);
    f.P.ops[op].weight_opd.insert(f.P.ops[op].weight_opd.end(), (size_t)kE, 2);

    TableResidency res;
    res.slot.assign(f.P.weights.size(), rad::WeightSlot{});
    for (int e = 0; e < 2 * kE; ++e) res.slot[(size_t)w[(size_t)e]].ptr = home[e];
    CHECK_OK(f.start(&res));

    auto issue = [&](int step_no) {
        g_rec.clear();
        CHECK_OK(f.step(4, step_no, [&](Ctx& c) {
            RadOperand opd[4] = { RAD_B(x), RAD_WTAB(w[0], kE), RAD_WTAB(w[(size_t)kE], kE),
                                  RAD_B(y) };
            CHECK_OK(c.issue(op, opd, 4, RAD_N_BATCH));
        }));
        REQUIRE_EQ(g_rec.size(), (size_t)1);
    };
    /* The two device tables as the kernel would read them, behind the step's stream. */
    auto entries = [&]() {
        std::vector<void*> v((size_t)(2 * kE), nullptr);
        for (int t = 0; t < 2; ++t)
            CHECK_OK(rad_memcpy_async(v.data() + t * kE, g_rec[0].t[1 + t].data,
                                      kE * sizeof(void*), f.ctx.stream()));
        CHECK_OK(rad_stream_sync(f.ctx.stream()));
        return v;
    };
    auto where = [&](const std::vector<void*>& v, int e) { return v[(size_t)e]; };

    /* The first issue uploads both tables whole: no patch. */
    issue(0);
    CHECK_EQ(f.ctx.wtab_patches(), (int64_t)0);
    std::vector<void*> v = entries();
    for (int e = 0; e < 2 * kE; ++e) CHECK(where(v, e) == (void*)home[e]);

    /* Three entries of the first table and two of the second move: one dispatch carries all. */
    for (int e : { 1, 7, 30, kE + 0, kE + 31 }) res.move(w[(size_t)e], away[e]);
    issue(1);
    CHECK_EQ(f.ctx.wtab_patches(), (int64_t)1);
    v = entries();
    for (int e = 0; e < 2 * kE; ++e) {
        const bool moved = e == 1 || e == 7 || e == 30 || e == kE || e == kE + 31;
        CHECK(where(v, e) == (moved ? (void*)away[e] : (void*)home[e]));
    }

    /* Nothing moved: nothing is dispatched. */
    issue(2);
    CHECK_EQ(f.ctx.wtab_patches(), (int64_t)1);

    /* More than a block's worth across the two tables (every entry back or away): the first full
     * block goes out while the tables are walked, the rest before the launch. */
    for (int e = 0; e < 2 * kE; ++e) {
        const bool at_home = !(e == 1 || e == 7 || e == 30 || e == kE || e == kE + 31);
        res.move(w[(size_t)e], at_home ? (void*)away[e] : (void*)home[e]);
    }
    issue(3);
    const int64_t blocks = (2 * kE + rad::kWtabPatch - 1) / rad::kWtabPatch;
    CHECK_EQ(f.ctx.wtab_patches(), (int64_t)1 + blocks);
    v = entries();
    for (int e = 0; e < 2 * kE; ++e) {
        const bool at_home = e == 1 || e == 7 || e == 30 || e == kE || e == kE + 31;
        CHECK(where(v, e) == (at_home ? (void*)home[e] : (void*)away[e]));
    }
}

/* A table's run is fixed by the declaration. The weights declared at a table position (OpInfo::
 * weight_opd) are bound as one table before the first step. A declared run with a gap is refused
 * there (the kernel strides from one base, so a gap reads the wrong expert), and an issue naming
 * any other run is refused at issue, by name. */
TEST(a_weight_table_issued_against_its_declaration_is_refused) {
    static uint16_t expert_bytes[4][32];
    auto experts = [](Fixture& f) {
        std::vector<rad_weight> w;
        for (int e = 0; e < 4; ++e)
            w.push_back(f.add_weight(("blk.0.e" + std::to_string(e)).c_str(), RAD_BF16, 8, 4,
                                     expert_bytes[e]));
        return w;
    };

    {
        /* Experts 0, 1 and 3 at the table, 2 missing from the run: refused when the tables are
         * bound, so the Ctx never runs a step. */
        Fixture f;
        const std::vector<rad_weight> w = experts(f);
        f.add_buffer("x", RAD_BF16, 64, 4, 0);
        f.add_buffer("y", RAD_BF16, 64, 8, 1024);
        rad_op op = f.add_op("moe_gemm", "M", { 8192 }, { k_pre }, { "prefill" }, &g_moe_schema,
                             { w[0], w[1], w[3] });
        f.P.ops[op].weight_opd = { 1, 1, 1 };
        CHECK_EQ(f.start(), RAD_E_INVAL);
    }

    Fixture f;
    const std::vector<rad_weight> w = experts(f);
    rad_buf x = f.add_buffer("x", RAD_BF16, 64, 4, 0);
    rad_buf y = f.add_buffer("y", RAD_BF16, 64, 8, 1024);
    rad_op op = f.add_op("moe_gemm", "M", { 8192 }, { k_pre }, { "prefill" }, &g_moe_schema, w);
    f.P.ops[op].weight_opd = { 1, 1, 1, 1 };
    CHECK_OK(f.start());

    /* The declared run is served. */
    g_rec.clear();
    CHECK_OK(f.step(4, 0, [&](Ctx& c) {
        RadOperand opd[3] = { RAD_B(x), RAD_WTAB(w[0], 4), RAD_B(y) };
        CHECK_OK(c.issue(op, opd, 3, RAD_N_BATCH));
    }));
    CHECK_EQ(g_rec.size(), (size_t)1);

    /* One entry short, and the same length one expert along: both name experts the declaration
     * did not put at this table, and neither reaches the kernel. */
    int step_no = 1;
    for (const RadOperand tab : { RAD_WTAB(w[0], 3), RAD_WTAB(w[1], 3) }) {
        g_rec.clear();
        const int s = f.step(4, step_no++, [&](Ctx& c) {
            RadOperand opd[3] = { RAD_B(x), tab, RAD_B(y) };
            c.issue(op, opd, 3, RAD_N_BATCH);
        });
        CHECK_EQ(s, RAD_E_INVAL);
        CHECK_EQ(g_rec.size(), (size_t)0);
        CHECK(std::strstr(f.ctx.step_error(), "A table's run is fixed by the declaration") !=
              nullptr);
    }
}

/* Routing never blocks the compute stream: the histogram is copied back asynchronously and the
 * heat engine drains it on a later step (spec §5.5). */
TEST(route_report_is_asynchronous_and_drains_oldest_first) {
    Fixture f;
    f.add_buffer("x", RAD_BF16, 64, 4, 0);
    CHECK_OK(f.start());

    int32_t counts_a[4] = { 7, 0, 3, 1 };
    int32_t counts_b[4] = { 1, 1, 1, 9 };
    RadRouting r{};
    r.n_expert = 4;
    r.top_k = 2;

    const int64_t blocks0 = rad::rad_dev_host_blocks();

    /* Nothing reported, so the drain says there is nothing rather than handing back a bank of the
     * zeros it was allocated with. */
    CHECK_EQ(f.ctx.next_histogram(0, -1, 0), -1);

    r.expert_count = counts_a;
    CHECK_OK(f.step(4, 0, [&](Ctx& c) { CHECK_OK(c.route_report(0, &r)); }));
    r.expert_count = counts_b;
    CHECK_OK(f.step(4, 1, [&](Ctx& c) { CHECK_OK(c.route_report(0, &r)); }));

    /* Both steps survive a consumer that did not look between them, oldest first: the consumer
     * runs at the host's pace and histograms arrive at the card's. A bank is identified by its
     * step, not its index, since the ring's depth is hidden. Spin on the drain: a bank becomes
     * readable when its event completes, not when run_step returns. */
    int b0 = -1;
    while ((b0 = f.ctx.next_histogram(0, -1, 2)) < 0) std::this_thread::yield();
    CHECK_EQ(f.ctx.last_histogram_step(0, b0), 0);
    const int32_t* h0 = f.ctx.last_histogram(0, b0);
    CHECK(h0 != nullptr);
    if (h0) { CHECK_EQ(h0[0], 7); CHECK_EQ(h0[2], 3); }

    int b1 = -1;
    while ((b1 = f.ctx.next_histogram(0, 0, 2)) < 0) std::this_thread::yield();
    CHECK(b1 != b0);
    CHECK_EQ(f.ctx.last_histogram_step(0, b1), 1);
    const int32_t* h1 = f.ctx.last_histogram(0, b1);
    CHECK(h1 != nullptr);
    if (h1) CHECK_EQ(h1[3], 9);

    /* Past the newest there is nothing, which is what ends a caller's drain loop. */
    CHECK_EQ(f.ctx.next_histogram(0, 1, 2), -1);

    /* No host synchronisation anywhere in that. */
    CHECK_EQ(f.ctx.host_syncs(), (int64_t)0);
    CHECK_EQ(rad::rad_dev_host_blocks() - blocks0, (int64_t)0);

    /* The routing buffers themselves are recorded for the mover, not read. */
    const RadRouting* rec = f.ctx.last_routing(0);
    CHECK(rec != nullptr);
    if (rec) CHECK_EQ(rec->n_expert, (int64_t)4);

    /* A layer the model does not have is refused rather than corrupting a neighbour's bank. */
    CHECK_EQ(f.ctx.route_report(99, &r), RAD_E_INVAL);
}

/* The file stager reads a layer's counts through the address the layer's last report named, at
 * the layer's next trigger. That holds for a buffer in the arena's fixed region or outside the
 * arena. A transient buffer is at another offset at another arena level, and a later transient
 * may share its bytes since no declared op reads the counts, so the source declines it and the
 * stager reads that layer whole. */
TEST(the_counts_source_declines_a_transient_buffer) {
    Fixture f;
    f.P.arena_fixed_bytes = 4096;
    f.add_buffer("x", RAD_BF16, 64, 4, 0);
    CHECK_OK(f.start());
    char* const base = (char*)f.ctx.arena_base();
    REQUIRE(base != nullptr);
    int64_t n = -1;
    CHECK(f.ctx.route_counts_device(0, &n) == nullptr);      /* nothing reported yet */
    CHECK_EQ(n, (int64_t)0);

    RadRouting r{};
    r.n_expert = 4;
    r.top_k = 2;
    r.expert_count = (const int32_t*)(base + 256);            /* the fixed region */
    CHECK_OK(f.step(1, 0, [&](Ctx& c) { CHECK_OK(c.route_report(0, &r)); }));
    CHECK(f.ctx.route_counts_device(0, &n) == r.expert_count);
    CHECK_EQ(n, (int64_t)4);

    r.expert_count = (const int32_t*)(base + 4096 + 512);     /* a transient */
    CHECK_OK(f.step(1, 1, [&](Ctx& c) { CHECK_OK(c.route_report(1, &r)); }));
    CHECK(f.ctx.route_counts_device(1, &n) == nullptr);
    CHECK_EQ(n, (int64_t)0);

    static const int32_t outside[4] = { 1, 2, 3, 4 };         /* not the arena's */
    r.expert_count = outside;
    CHECK_OK(f.step(1, 2, [&](Ctx& c) { CHECK_OK(c.route_report(1, &r)); }));
    CHECK(f.ctx.route_counts_device(1, &n) == outside);
    CHECK_OK(rad_stream_sync(f.ctx.stream()));
}

/* A step that drafts reports the same layer once per pass, all into the step's one bank. The drain
 * runs before every pass, so it must not take that bank until the step is over; taken early, it
 * would cover only the passes so far and miss the rest. */
TEST(a_bank_is_credited_once_for_every_pass_of_its_step) {
    Fixture f;
    f.add_buffer("x", RAD_BF16, 64, 4, 0);
    CHECK_OK(f.start());

    int32_t counts[4] = { 2, 0, 5, 1 };
    RadRouting r{};
    r.n_expert = 4;
    r.top_k = 2;
    r.expert_count = counts;

    const auto report = [&](Ctx& c) { CHECK_OK(c.route_report(1, &r)); };
    const auto landed = [&](int after, int before) {
        /* The copy is asynchronous; wait for it the way the drain would see it land. */
        CHECK_OK(rad_stream_sync(f.ctx.stream()));
        return f.ctx.next_histogram(1, after, before);
    };

    CHECK_OK(f.step(4, 7, report));
    CHECK_EQ(landed(-1, 7), -1);           /* step 7 is still being issued */
    CHECK_OK(f.step(1, 7, report));
    CHECK_EQ(landed(-1, 7), -1);
    CHECK_OK(f.step(1, 7, report));

    const int b = landed(-1, 8);           /* the next step's dispatch */
    CHECK(b >= 0);
    CHECK_EQ(f.ctx.last_histogram_step(1, b), 7);
    CHECK_EQ(f.ctx.last_histogram_reports(1, b), 3);
    f.ctx.mark_credited(1, b);
    CHECK_EQ(landed(7, 8), -1);

    /* Three passes of one step are not two losses. A bank recycled for a later step before anyone
     * read it is one. */
    CHECK_EQ(f.ctx.route_dropped(), (uint64_t)0);
    CHECK_OK(f.step(1, 9, report));
    CHECK_OK(f.step(1, 9 + rad::kRouteBanks, report));
    CHECK_EQ(f.ctx.route_dropped(), (uint64_t)1);
}

/* A plugin's routing table (rad_route_table) is the card-side rows: a layer's row is the table's,
 * a report naming it is read from there at the end of the pass, and a report naming another
 * buffer is copied into it. A table short of a row per reporting layer is refused at bind. */
TEST(a_routing_table_holds_the_card_side_rows) {
    Fixture f;
    f.add_buffer("x", RAD_BF16, 64, 4, 0);
    const rad_buf tab = f.add_buffer("ecnt", RAD_I32, 2, 4, 1024);
    f.P.route_table = tab;
    CHECK_OK(f.start());
    int32_t* const rows = (int32_t*)f.ctx.buf_ptr(tab);
    REQUIRE(rows != nullptr);
    CHECK(f.ctx.route_counts(0, 4) == rows);
    CHECK(f.ctx.route_counts(1, 4) == rows + 4);

    const int32_t in_place[4] = { 5, 0, 2, 1 };
    std::memcpy(rows + 4, in_place, sizeof in_place);
    RadRouting r{};
    r.n_expert = 4;
    r.top_k = 2;
    r.expert_count = rows + 4;
    CHECK_OK(f.step(1, 0, [&](Ctx& c) { CHECK_OK(c.route_report(1, &r)); }));
    int b = -1;
    while ((b = f.ctx.next_histogram(1, -1, 1)) < 0) std::this_thread::yield();
    const int32_t* h = f.ctx.last_histogram(1, b);
    CHECK(h != nullptr);
    if (h) { CHECK_EQ(h[0], 5); CHECK_EQ(h[2], 2); CHECK_EQ(h[3], 1); }

    static const int32_t elsewhere[4] = { 9, 8, 7, 6 };
    r.expert_count = elsewhere;
    CHECK_OK(f.step(1, 1, [&](Ctx& c) { CHECK_OK(c.route_report(0, &r)); }));
    CHECK_OK(rad_stream_sync(f.ctx.stream()));
    CHECK_EQ(rows[0], 9);
    CHECK_EQ(rows[3], 6);
    CHECK_EQ(rows[4], 5);                    /* the other layer's row is untouched */

    Fixture g;
    g.add_buffer("x", RAD_BF16, 64, 4, 0);
    g.P.route_table = g.add_buffer("ecnt", RAD_I32, 1, 4, 1024);
    CHECK_EQ(g.start(), RAD_E_SHAPE);
}

/* Every event the context creates at bind is one Ctx::shutdown destroys: the routing ring holds
 * one per bank, not two. */
TEST(shutdown_destroys_every_event_the_context_created) {
    const int64_t before = rad::rad_dev_live_events();
    {
        Fixture f;
        f.add_buffer("x", RAD_BF16, 64, 4, 0);
        CHECK_OK(f.start());
        CHECK(rad::rad_dev_live_events() >= before + rad::kRouteBanks);
    }
    CHECK_EQ(rad::rad_dev_live_events(), before);
}

/* A weight operand is held to the same fit as a buffer one: a slice may name fewer rows than the
 * declaration, or start further in, and never reach past its end. */
TEST(a_weight_slice_that_reaches_past_the_weight_is_refused) {
    Fixture f;
    auto [w, x, y] = f.add_xyw();
    rad_op op = f.add_gemm(w);
    CHECK_OK(f.start());

    RadOperand half = RAD_W(w);
    half.offset = 4 * 4;               /* rows 4..7 */
    half.rows   = 4;
    CHECK_OK(f.step(4, 0, [&](Ctx& c) {
        RadOperand opd[3] = { RAD_B(x), half, RAD_B(y) };
        CHECK_OK(c.issue(op, opd, 3, RAD_N_BATCH));
    }));

    RadOperand past = half;
    past.offset = 5 * 4;               /* rows 5..8: one row past the declaration */
    const int s = f.step(4, 1, [&](Ctx& c) {
        RadOperand opd[3] = { RAD_B(x), past, RAD_B(y) };
        c.issue(op, opd, 3, RAD_N_BATCH);
    });
    CHECK_EQ(s, RAD_E_SHAPE);
    CHECK(std::strstr(f.ctx.step_error(), "reaches past weight 'blk.0.w'") != nullptr);
}

/* Two kernels using the shared scratch region, one on each lane, with no join between them: the
 * second is ordered behind the first. Each launch below queues its work on the stream it is
 * given, so an unordered pair really overlaps and an early reader would see the poison. */
static const int64_t kScrBytes = 4 << 20;
static uint8_t* g_scr_src = nullptr;
static uint8_t* g_scr_dst = nullptr;

static int k_scr_write(const RadArgs* a, RadStream s) {
    rad_memset_async(a->scratch, 0xEE, kScrBytes, s);
    for (int i = 0; i < 8; ++i) rad_memcpy_async(a->scratch, g_scr_src, kScrBytes, s);
    return record("scr_write", a, s);
}
static int k_scr_read(const RadArgs* a, RadStream s) {
    rad_memcpy_async(g_scr_dst, a->scratch, kScrBytes, s);
    return record("scr_read", a, s);
}

TEST(scratch_users_on_two_lanes_are_ordered_one_behind_the_other) {
    Fixture f;
    f.P.scratch_bytes = kScrBytes;
    rad_buf x = f.add_buffer("x", RAD_BF16, 64, 4, 0);
    rad_op wr = f.add_op("gemm_nt", "M", { 8192 }, { k_scr_write }, { "scr_write" }, nullptr, {});
    rad_op rd = f.add_op("gemm_nt", "M", { 8192 }, { k_scr_read }, { "scr_read" }, nullptr, {});
    f.P.ops[wr].bands[0].dom[RAD_DOMAIN_DEVICE].scratch_bytes = kScrBytes;
    f.P.ops[rd].bands[0].dom[RAD_DOMAIN_DEVICE].scratch_bytes = kScrBytes;
    CHECK_OK(f.start());

    g_scr_src = (uint8_t*)rad_dev_alloc(kScrBytes, RAD_MEM_DEVICE);
    g_scr_dst = (uint8_t*)rad_dev_alloc(kScrBytes, RAD_MEM_DEVICE);
    REQUIRE(g_scr_src && g_scr_dst);

    for (int round = 0; round < 4; ++round) {
        const int first = round & 1;   /* which lane writes; the other reads */
        for (int64_t i = 0; i < kScrBytes; ++i) g_scr_src[i] = (uint8_t)(i * 7 + round);
        std::memset(g_scr_dst, 0, (size_t)kScrBytes);
        CHECK_OK(f.step(4, round, [&](Ctx& c) {
            RadOperand opd[1] = { RAD_B(x) };
            CHECK_OK(c.set_lane(first));
            CHECK_OK(c.issue(wr, opd, 1, RAD_N_BATCH));
            CHECK_OK(c.set_lane(first ^ 1));
            CHECK_OK(c.issue(rd, opd, 1, RAD_N_BATCH));
            CHECK_OK(c.set_lane(0));
        }));
        /* run_step ends by joining lane 1 into lane 0, so lane 0 drained is both drained. */
        CHECK_OK(rad_stream_sync(f.ctx.stream()));
        CHECK_EQ(std::memcmp(g_scr_dst, g_scr_src, (size_t)kScrBytes), 0);
    }

    rad_dev_free(g_scr_src, RAD_MEM_DEVICE);
    rad_dev_free(g_scr_dst, RAD_MEM_DEVICE);
    g_scr_src = g_scr_dst = nullptr;
}

/* A program that declares a second lane gets a scratch region per lane, so scratch users on two
 * lanes get disjoint bytes and neither waits for the other. The pointer each launch saw is the
 * check: a shared region would put both at the same address. */
static void* g_scr_seen[2] = { nullptr, nullptr };
static int k_scr_seen0(const RadArgs* a, RadStream s) { g_scr_seen[0] = a->scratch; return record("s0", a, s); }
static int k_scr_seen1(const RadArgs* a, RadStream s) { g_scr_seen[1] = a->scratch; return record("s1", a, s); }

TEST(a_declared_second_lane_has_its_own_scratch_region) {
    Fixture f;
    f.P.scratch_bytes   = kScrBytes;
    f.P.scratch_regions = 2;
    rad_buf x = f.add_buffer("x", RAD_BF16, 64, 4, 0);
    rad_op a0 = f.add_op("gemm_nt", "M", { 8192 }, { k_scr_seen0 }, { "s0" }, nullptr, {});
    rad_op a1 = f.add_op("gemm_nt", "M", { 8192 }, { k_scr_seen1 }, { "s1" }, nullptr, {});
    f.P.ops[a0].bands[0].dom[RAD_DOMAIN_DEVICE].scratch_bytes = kScrBytes;
    f.P.ops[a1].bands[0].dom[RAD_DOMAIN_DEVICE].scratch_bytes = kScrBytes;
    CHECK_OK(f.start());

    for (int first = 0; first < 2; ++first) {
        g_scr_seen[0] = g_scr_seen[1] = nullptr;
        CHECK_OK(f.step(4, first, [&](Ctx& c) {
            RadOperand opd[1] = { RAD_B(x) };
            CHECK_OK(c.set_lane(first));
            CHECK_OK(c.issue(a0, opd, 1, RAD_N_BATCH));
            CHECK_OK(c.set_lane(first ^ 1));
            CHECK_OK(c.issue(a1, opd, 1, RAD_N_BATCH));
            CHECK_OK(c.set_lane(0));
        }));
        CHECK_OK(rad_stream_sync(f.ctx.stream()));
        REQUIRE(g_scr_seen[0] && g_scr_seen[1]);
        const int64_t gap = (const char*)g_scr_seen[1] - (const char*)g_scr_seen[0];
        CHECK((gap < 0 ? -gap : gap) >= kScrBytes);
        /* The same plan entry, issued from the other lane, follows the lane and not the entry. */
        CHECK_EQ((const char*)g_scr_seen[first] == (const char*)f.ctx.scratch(), true);
    }
}

/* A request on the second lane larger than its region (an op whose buffers are not all
 * rad_buf_concurrent, breaking Ctx::lane1_ rule 3) is refused by name; on lane 0 the same op runs. */
TEST(a_second_lane_scratch_request_past_its_region_is_refused_by_name) {
    Fixture f;
    f.P.scratch_bytes       = kScrBytes;
    f.P.scratch_bytes_lane1 = kScrBytes / 4;
    f.P.scratch_regions     = 2;
    rad_buf x = f.add_buffer("x", RAD_BF16, 64, 4, 0);
    rad_op a0 = f.add_op("gemm_nt", "M", { 8192 }, { k_scr_seen0 }, { "s0" }, nullptr, {});
    f.P.ops[a0].bands[0].dom[RAD_DOMAIN_DEVICE].scratch_bytes = kScrBytes;
    CHECK_OK(f.start());

    CHECK_OK(f.step(4, 0, [&](Ctx& c) {
        RadOperand opd[1] = { RAD_B(x) };
        CHECK_OK(c.issue(a0, opd, 1, RAD_N_BATCH));
    }));
    const int s = f.step(4, 1, [&](Ctx& c) {
        RadOperand opd[1] = { RAD_B(x) };
        CHECK_OK(c.set_lane(1));
        c.issue(a0, opd, 1, RAD_N_BATCH);
        CHECK_OK(c.set_lane(0));
    });
    CHECK_EQ(s, RAD_E_SCRATCH);
    CHECK(std::strstr(f.ctx.step_error(), "rad_buf_concurrent") != nullptr);
}

/* The second lane's window holds at issue: an op on lane 1 outside it fails the step by name; inside
 * it runs. */
TEST(an_op_on_the_second_lane_outside_its_window_is_refused_by_name) {
    Fixture f;
    f.P.scratch_regions = 2;
    rad_buf x = f.add_buffer("x", RAD_BF16, 64, 4, 0);
    rad_op a0 = f.add_op("gemm_nt", "M", { 8192 }, { k_scr_seen0 }, { "s0" }, nullptr, {});
    rad_op a1 = f.add_op("gemm_nt", "M", { 8192 }, { k_scr_seen1 }, { "s1" }, nullptr, {});
    f.P.lane1_w0 = f.P.lane1_w1 = (int32_t)a0;
    CHECK_OK(f.start());

    CHECK_OK(f.step(4, 0, [&](Ctx& c) {
        RadOperand opd[1] = { RAD_B(x) };
        CHECK_OK(c.set_lane(1));
        CHECK_OK(c.issue(a0, opd, 1, RAD_N_BATCH));
        CHECK_OK(c.set_lane(0));
        CHECK_OK(c.issue(a1, opd, 1, RAD_N_BATCH));   /* past the window: joins lane 1 first */
    }));
    const int s = f.step(4, 1, [&](Ctx& c) {
        RadOperand opd[1] = { RAD_B(x) };
        CHECK_OK(c.set_lane(1));
        c.issue(a1, opd, 1, RAD_N_BATCH);
        CHECK_OK(c.set_lane(0));
    });
    CHECK_EQ(s, RAD_E_STATE);
    CHECK(std::strstr(f.ctx.step_error(), "outside its declared window") != nullptr);
}

/* Lane 0 joins pending lane-1 work before an op outside the window on either side: a transient of an
 * op declared before the window may share bytes with a concurrent buffer as much as one declared
 * after it. Inside the window lane 0 runs beside lane 1. */
TEST(an_op_outside_the_window_on_lane_0_joins_the_second_lane_first) {
    Fixture f;
    f.P.scratch_regions = 2;
    rad_buf x = f.add_buffer("x", RAD_BF16, 64, 4, 0);
    rad_op a0 = f.add_op("gemm_nt", "M", { 8192 }, { k_scr_seen0 }, { "s0" }, nullptr, {});
    rad_op a1 = f.add_op("gemm_nt", "M", { 8192 }, { k_scr_seen1 }, { "s1" }, nullptr, {});
    rad_op a2 = f.add_op("gemm_nt", "M", { 8192 }, { k_scr_seen0 }, { "s0" }, nullptr, {});
    f.P.lane1_w0 = f.P.lane1_w1 = (int32_t)a1;
    CHECK_OK(f.start());

    CHECK_OK(f.step(4, 0, [&](Ctx& c) {
        RadOperand opd[1] = { RAD_B(x) };
        for (rad_op before_or_after : { a0, a2 }) {
            CHECK_OK(c.set_lane(1));
            CHECK_OK(c.issue(a1, opd, 1, RAD_N_BATCH));
            CHECK_OK(c.set_lane(0));
            CHECK(c.lane1_pending());
            CHECK_OK(c.issue(a1, opd, 1, RAD_N_BATCH));        /* inside: no join */
            CHECK(c.lane1_pending());
            CHECK_OK(c.issue(before_or_after, opd, 1, RAD_N_BATCH));
            CHECK(!c.lane1_pending());
        }
    }));
}

/* An op that names no buffer -- a weight read into the cache (prefetch_beside) -- touches nothing the
 * window keeps live, so on lane 1 it runs outside the window too (a drafter's reads beside its
 * all-reduces come after the trunk's window). */
TEST(an_op_naming_no_buffer_runs_on_the_second_lane_outside_its_window) {
    Fixture f;
    f.P.scratch_regions = 2;
    rad_weight w = f.add_weight("blk.0.w", RAD_BF16, 8, 4, g_weight_bytes);
    rad_op a0 = f.add_op("gemm_nt", "M", { 8192 }, { k_scr_seen0 }, { "s0" }, nullptr, {});
    rad_op a1 = f.add_op("gemm_nt", "M", { 8192 }, { k_scr_seen1 }, { "s1" }, nullptr, { w });
    f.P.lane1_w0 = f.P.lane1_w1 = (int32_t)a0;
    CHECK_OK(f.start());

    CHECK_OK(f.step(4, 0, [&](Ctx& c) {
        RadOperand opd[1] = { RAD_W(w) };
        CHECK_OK(c.set_lane(1));
        CHECK_OK(c.issue(a1, opd, 1, RAD_N_BATCH));
        CHECK_OK(c.set_lane(0));
    }));
}

/* Operands are positional (spec §2.3), so a miscount is silent numerical garbage at the kernel,
 * not a diagnosable failure. The runtime checks the given arity against the schema. */
TEST(operand_arity_is_checked_against_the_schema) {
    Fixture f;
    rad_weight w = f.add_weight("blk.0.w", RAD_BF16, 8, 4, g_weight_bytes);
    rad_buf    x = f.add_buffer("x", RAD_BF16, 64, 4, 0);
    rad_op op = f.add_gemm(w);
    CHECK_OK(f.start());

    g_rec.clear();
    int s = f.step(4, 0, [&](Ctx& c) {
        RadOperand opd[2] = { RAD_B(x), RAD_W(w) };
        c.issue(op, opd, 2, RAD_N_BATCH);
    });
    CHECK_EQ(s, RAD_E_SCHEMA);
    CHECK_EQ(g_rec.size(), (size_t)0);
    CHECK(std::strstr(f.ctx.step_error(), "schema declares 3") != nullptr);
}

/* A raw operand is a pointer the core did not allocate (a RadBatch field). It has no BufferInfo,
 * hence no dtype and no element size, so an offset on one is refused by name. */
TEST(raw_operand_carries_the_pointer_and_refuses_an_offset) {
    Fixture f;
    rad_buf x = f.add_buffer("x", RAD_BF16, 64, 4, 0);
    rad_op op = f.add_op("rope", "M", { 8192 }, { k_pre }, { "prefill" }, nullptr, {});
    CHECK_OK(f.start());

    int32_t positions[4] = { 0, 1, 2, 3 };

    g_rec.clear();
    CHECK_OK(f.step(4, 0, [&](Ctx& c) {
        RadOperand opd[2] = { RAD_B(x), RAD_P(positions) };
        opd[1].rows = 4;
        CHECK_OK(c.issue(op, opd, 2, RAD_N_BATCH));
    }));
    REQUIRE_EQ(g_rec.size(), (size_t)1);
    CHECK(g_rec[0].t[1].data == (void*)positions);
    CHECK_EQ(g_rec[0].t[1].shape[0], (int64_t)4);

    g_rec.clear();
    int s = f.step(4, 1, [&](Ctx& c) {
        RadOperand opd[2] = { RAD_B(x), RAD_P(positions) };
        opd[1].offset = 2;
        c.issue(op, opd, 2, RAD_N_BATCH);
    });
    CHECK_EQ(s, RAD_E_INVAL);
    CHECK(std::strstr(f.ctx.step_error(), "no dtype") != nullptr);
}

/* Runtime LoRA's issue chain (Ctx::issue_lora): a gemm that is a LoRA site is followed by
 * lora_shrink and lora_expand over its own activation, output and rows, but only on a step that
 * has an adapter row (RadBatch::lora_slot non-null). A step without one, or a draft pass, issues
 * the gemm alone, the pass an engine without adapters runs; an encoder pass reaching a site is
 * refused by name; a generator pass runs its one slot in every row. */
static int k_gemm  (const RadArgs* a, RadStream s) { return record("gemm",   a, s); }
static int k_shrink(const RadArgs* a, RadStream s) { return record("shrink", a, s); }
static int k_expand(const RadArgs* a, RadStream s) { return record("expand", a, s); }

TEST(adapter_ops_follow_a_lora_site_only_on_a_step_with_an_adapter_row) {
    Fixture f;
    const rad_weight w = f.add_weight("blk.0.w", RAD_BF16, 8, 4, g_weight_bytes);
    const rad_buf x  = f.add_buffer("x", RAD_BF16, 16, 4, 0);
    const rad_buf y  = f.add_buffer("y", RAD_BF16, 16, 8, 256);
    const rad_buf pa = f.add_buffer("lora.a", RAD_BF16, 2, 16, 1024);    /* [S, R * K] */
    const rad_buf pb = f.add_buffer("lora.b", RAD_BF16, 2, 32, 1280);    /* [S, N * R] */
    const rad_buf ps = f.add_buffer("lora.scale", RAD_F32, 2, 8, 1536);
    const rad_buf t0 = f.add_buffer("lora.t0", RAD_F32, 16, 4, 2048);
    const rad_buf t1 = f.add_buffer("lora.t1", RAD_F32, 16, 4, 2304);
    const rad_buf rows = f.add_buffer("lora.rows", RAD_I32, 32, 1, 2560);   /* [S * 16] */
    const rad_op g  = f.add_op("gemm_nt", "M", { 64 }, { k_gemm }, { "gemm" }, &g_gemm_schema, { w });
    const rad_op sh = f.add_op("lora_shrink", "M", { 64 }, { k_shrink }, { "shrink" }, nullptr, {});
    const rad_op ex = f.add_op("lora_expand", "M", { 64 }, { k_expand }, { "expand" }, nullptr, {});
    f.P.ops[g].lora_site = 0;
    f.P.ops[sh].anchor = (int32_t)g;
    f.P.ops[ex].anchor = (int32_t)g;
    rad::LoraIssueSite site;
    site.gemm = g; site.shrink = sh; site.expand = ex;
    site.opd_a = 0; site.opd_y = 2;
    site.a_dtype = RAD_BF16; site.y_dtype = RAD_BF16;
    site.pool = 0; site.t = 0;
    site.R = 4; site.K = 4; site.N = 8;
    f.P.lora_sites.push_back(site);
    rad::LoraPool pool;
    pool.weight = "blk.0.w";
    pool.a = pa; pool.b = pb; pool.scale = ps;
    pool.R = 4; pool.K = 4; pool.N = 8; pool.S = 2;
    f.P.lora_pools.push_back(pool);
    rad::LoraScratch scr;
    scr.R = 4;
    scr.lane[0] = t0; scr.lane[1] = t1;
    f.P.lora_t.push_back(scr);
    f.P.lora_rows = rows;
    f.P.lora_rows_n = 16;
    CHECK_OK(f.start());

    auto body = [&](Ctx& c) {
        RadOperand opd[3] = { RAD_B(x), RAD_W(w), RAD_B(y) };
        CHECK_OK(c.issue(g, opd, 3, RAD_N_BATCH));
    };
    auto names = [] {
        std::string s;
        for (const Rec& r : g_rec) s += std::string(s.empty() ? "" : " ") + r.kernel;
        return s;
    };

    /* No adapter row: the gemm alone. */
    f.batch.lora_slot = nullptr;
    g_rec.clear();
    CHECK_OK(f.step(4, 0, body));
    CHECK_EQ(names(), std::string("gemm"));

    /* An adapter row: the pair behind the gemm, over its activation and its output, each row's
     * slot read from the step batch. */
    int32_t slots[4] = { 1, -1, 0, -1 };
    f.batch.lora_slot = slots;
    g_rec.clear();
    CHECK_OK(f.step(4, 1, body));
    REQUIRE_EQ(names(), std::string("gemm shrink expand"));
    CHECK(g_rec[1].t[0].data == g_rec[0].t[0].data);     /* shrink reads the gemm's x */
    CHECK(g_rec[1].t[2].data == (void*)slots);
    CHECK_EQ(g_rec[1].t[2].shape[0], (int64_t)4);
    CHECK(g_rec[2].t[4].data == g_rec[0].t[2].data);     /* expand adds into the gemm's y */
    CHECK(g_rec[2].t[0].data == g_rec[1].t[4].data);     /* over shrink's t */
    CHECK_EQ(g_rec[1].t[4].shape[0], (int64_t)4);        /* t holds the step's rows */

    /* A draft pass runs the base weights: the gemm alone. */
    f.batch.draft_pass = 1;
    g_rec.clear();
    CHECK_OK(f.step(4, 2, body));
    CHECK_EQ(names(), std::string("gemm"));
    f.batch.draft_pass = 0;

    /* An encoder pass never reaches a site; one that does is refused, not run without its delta. */
    f.batch.enc = 1;
    g_rec.clear();
    const int s = f.step(4, 3, [&](Ctx& c) {
        RadOperand opd[3] = { RAD_B(x), RAD_W(w), RAD_B(y) };
        c.issue(g, opd, 3, RAD_N_BATCH);
    });
    CHECK_EQ(s, RAD_E_UNSUPPORTED);
    CHECK(std::strstr(f.ctx.step_error(), "encoder pass") != nullptr);
    CHECK_EQ(names(), std::string("gemm"));

    /* A generator pass runs one slot in every row, whatever the gemm's rows are: its slot operand
     * is that slot's run of the slot-row table; with no slot, the gemm alone. */
    f.batch.enc = 0;
    f.batch.gen = RAD_GEN_PASS_DENOISE;
    f.batch.lora_slot = nullptr;
    f.ctx.set_gen_lora_slot(-1);
    g_rec.clear();
    CHECK_OK(f.step(4, 4, body));
    CHECK_EQ(names(), std::string("gemm"));
    f.ctx.set_gen_lora_slot(1);
    g_rec.clear();
    CHECK_OK(f.step(4, 5, body));
    REQUIRE_EQ(names(), std::string("gemm shrink expand"));
    CHECK(g_rec[1].t[2].data == (void*)((char*)f.ctx.buf_ptr(rows) + 1 * 16 * 4));
    CHECK_EQ(g_rec[1].t[2].shape[0], (int64_t)4);
    CHECK(g_rec[2].t[1].data == g_rec[1].t[2].data);
    /* Rows past the slot table's run are issued in chunks of it, each over its own rows. */
    f.P.lora_rows_n = 3;
    g_rec.clear();
    CHECK_OK(f.step(4, 6, body));
    REQUIRE_EQ(names(), std::string("gemm shrink expand shrink expand"));
    CHECK_EQ(g_rec[1].t[0].shape[0], (int64_t)3);
    CHECK_EQ(g_rec[3].t[0].shape[0], (int64_t)1);
    CHECK(g_rec[3].t[0].data == (void*)((char*)g_rec[1].t[0].data + 3 * 4 * 2));   /* x row 3 */
    CHECK(g_rec[4].t[4].data == (void*)((char*)g_rec[2].t[4].data + 3 * 8 * 2));   /* y row 3 */
    CHECK(g_rec[3].t[2].data == (void*)((char*)f.ctx.buf_ptr(rows) + 1 * 3 * 4));
    f.P.lora_rows_n = 16;
    f.ctx.set_gen_lora_slot(-1);
    f.batch.gen = 0;
}

/* Site is a property of the weights (spec §5.1). A domain with no kernel in some band is refused,
 * naming the op and band: the planner was told at declare which sites are unavailable, so asking
 * anyway is a planner bug. */
TEST(execution_site_refuses_a_domain_with_no_kernel) {
    Fixture f;
    rad_weight w = f.add_weight("blk.0.w", RAD_BF16, 8, 4, g_weight_bytes);
    f.add_buffer("x", RAD_BF16, 64, 4, 0);
    rad_op op = f.add_op("gemm_nt", "M", { 8192 }, { k_pre }, { "prefill" }, nullptr, { w });
    CHECK_OK(f.start());

    CHECK_EQ(f.ctx.op_domain(op), RAD_DOMAIN_DEVICE);
    CHECK_EQ(f.ctx.set_op_domain(op, RAD_DOMAIN_HOST), RAD_E_NOKERNEL);
    CHECK_EQ(f.ctx.op_domain(op), RAD_DOMAIN_DEVICE);   /* and it did not move */
    CHECK_EQ(f.ctx.set_op_domain(op, RAD_DOMAIN_DEVICE), RAD_OK);
}

/* A hole in an op's bucket table is a declare-time failure that surfaces here only if the plugin
 * issues into it. Bands that do resolve still work, which makes the fusion-probe pattern (spec
 * §2.3) safe. */
TEST(a_band_with_a_hole_does_not_poison_its_neighbours) {
    Fixture f;
    rad_buf x = f.add_buffer("x", RAD_BF16, 64, 4, 0);
    rad_op op = f.add_op("rmsnorm", "M", { 16, 8192 }, { nullptr, k_pre },
                         { nullptr, "prefill" }, nullptr, {});
    CHECK_OK(f.start());

    g_rec.clear();
    CHECK_OK(f.step(64, 0, [&](Ctx& c) {
        RadOperand opd[1] = { RAD_B(x) };
        CHECK_OK(c.issue(op, opd, 1, 64));   /* the resolved band */
    }));
    CHECK_EQ(g_rec.size(), (size_t)1);
}

/* Per-op timing is opt-in and adds synchronisations that change the mover's slot supply, so
 * profiled runs are not comparable with unprofiled ones (spec §16). An unprofiled step never
 * blocks the host; a profiled one blocks once, at the step boundary on the compute stream, however
 * many ops it timed (one host-wait event per op would exhaust interrupt signals on a large
 * prefill). */
TEST(profiling_is_opt_in_and_costs_a_synchronisation) {
    Fixture f;
    auto [w, x, y] = f.add_xyw();
    rad_op op = f.add_gemm(w);
    CHECK_OK(f.start(nullptr, /*profile=*/true));

    CHECK_EQ(f.ctx.host_syncs(), (int64_t)0);   /* nothing yet: the cost lands at the step boundary */
    g_rec.clear();
    CHECK_OK(f.step(4, 0, [&](Ctx& c) {
        RadOperand opd[3] = { RAD_B(x), RAD_W(w), RAD_B(y) };
        for (int i = 0; i < 3; ++i) CHECK_OK(c.issue(op, opd, 3, RAD_N_BATCH));
    }));
    CHECK_EQ(g_rec.size(), (size_t)3);
    /* Three timed launches, one host block at the end of the step: the cost that changes the
     * mover's slot supply, and why cross-build comparisons run without profiling. Every other test
     * here has host_syncs() == 0. */
    CHECK_EQ(f.ctx.host_syncs(), (int64_t)1);
    f.ctx.dump_profile();
}

/* The barrier is a condvar over threads in one process, not IPC: ranks share an address space and
 * the batch is shared by pointer (spec §1). It only has to order the release. */
TEST(rank_barrier_releases_all_ranks) {
    const int n = 4;
    rad::RankBarrier b(n);
    std::atomic<int> before{0}, after{0};
    std::vector<std::thread> th;
    for (int i = 0; i < n; ++i)
        th.emplace_back([&] {
            before.fetch_add(1);
            b.arrive_and_wait();
            /* Everybody arrived before anybody left: the whole contract. */
            if (before.load() == n) after.fetch_add(1);
            b.arrive_and_wait();
        });
    for (auto& t : th) t.join();
    CHECK_EQ(after.load(), n);
}

/* A decode step's launches would cost 1-2 ms of driver time through hipLaunchKernel (spec §3.2),
 * so the core's own share must stay far below that. Measured here: everything the runtime does per
 * issue (band scan, tensor materialisation, RadArgs patch, indirect call) against a launch hook
 * that returns immediately.
 */
TEST(per_issue_cost) {
    Fixture f;
    auto [w, x, y] = f.add_xyw();
    rad_op op = f.add_op("gemm_nt", "M", { 16, 64, 8192 },
                         { k_null, k_null, k_null }, { "a", "b", "c" }, &g_gemm_schema, { w });
    CHECK_OK(f.start());

    const int reps = 200000;
    double    ns   = 0.0;
    CHECK_OK(f.step(1, 0, [&](Ctx& c) {
        RadOperand opd[3] = { RAD_B(x), RAD_W(w), RAD_B(y) };
        /* Warm. */
        for (int i = 0; i < 10000; ++i) c.issue(op, opd, 3, RAD_N_BATCH);
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < reps; ++i) c.issue(op, opd, 3, RAD_N_BATCH);
        auto t1 = std::chrono::steady_clock::now();
        ns = std::chrono::duration<double, std::nano>(t1 - t0).count() / reps;
    }));

    fprintf(stderr,
            "       rad_issue: %.1f ns per call (3 operands, one weight, no residency table)\n"
            "       -> ~%.0f us of core time for a 1280-issue decode step (64 layers x 20 ops),\n"
            "          against the 1-2 ms the same launches cost through hipLaunchKernel\n"
            "          (spec 3.2), which the device backend avoids with AQL packets.\n",
            ns, ns * 1280 / 1000.0);

    /* Loose on purpose: a regression tripwire, not a benchmark. A hundredfold miss means an
     * allocation or a map lookup is on the hot path. */
    CHECK(ns < 2000.0);
}

/* ================================================================== the arena's size
 *
 * Ctx::bind_arena allocates the arena at the end of startup; the VRAM budget resolver subtracts it
 * from the card before the pools are allocated. Both use arena_plan_bytes, so the property is that
 * the resolver's number is exactly what Arena::init allocates.
 */

TEST(the_predicted_arena_size_is_the_one_the_arena_allocates) {
    Fixture f;
    f.add_buffer("x", RAD_BF16, 16, 16, 0);        /* 512 B at offset 0 */
    f.add_buffer("y", RAD_BF16, 16, 16, 512);      /* 512 B after it */
    f.P.arena_bytes   = 1024;
    f.P.scratch_bytes = 256;

    int64_t dev = 0, total = 0;
    const int64_t got = rad::arena_plan_bytes(f.P, &dev, &total);
    CHECK_EQ(got, total);

    rad::Arena a;
    CHECK_OK(a.init(dev, f.P.scratch_bytes, RAD_MEM_DEVICE));
    CHECK(a.live());
    /* The prediction is exact, not an upper bound: a resolver told "at least this much" cannot
     * hand the remainder to a pool. */
    CHECK_EQ(a.bytes(), total);
    CHECK_EQ(a.scratch_bytes(), 256ll);
    /* Scratch starts on a unit boundary past the plan, so a kernel wanting an aligned workspace
     * gets one and the buffers below are not overlapped. */
    CHECK_EQ((char*)a.scratch() - a.base(), rad::align_up(dev, RAD_ALIGN_UNIT));
    a.release();
    CHECK(!a.live());
    CHECK(a.base() == nullptr);
}

/* The arena prediction counts every scratch region, so the budget resolver charges the card for
 * what Arena::init allocates. */
TEST(the_predicted_arena_counts_every_scratch_region) {
    Fixture f;
    f.add_buffer("x", RAD_BF16, 16, 16, 0);
    f.P.arena_bytes     = 512;
    f.P.scratch_bytes   = 300;
    f.P.scratch_regions = 2;
    int64_t dev = 0, total = 0;
    rad::arena_plan_bytes(f.P, &dev, &total);
    rad::Arena a;
    CHECK_OK(a.init(dev, f.P.scratch_bytes, RAD_MEM_DEVICE, f.P.scratch_regions));
    CHECK_EQ(a.bytes(), total);
    CHECK_EQ(a.scratch_regions(), 2);
    CHECK_EQ((char*)a.scratch(1) - (char*)a.scratch(0), rad::align_up(300, RAD_ALIGN_UNIT));
    CHECK((char*)a.scratch(1) + 300 <= a.base() + a.bytes());
    a.release();
}

/* Region 1 sized apart (Program::scratch_bytes_lane1): the prediction and the allocation agree,
 * region 1 starts right after region 0 and ends inside the arena. */
TEST(the_second_lanes_scratch_region_takes_its_own_size) {
    Fixture f;
    f.add_buffer("x", RAD_BF16, 16, 16, 0);
    f.P.arena_bytes         = 512;
    f.P.scratch_bytes       = 3 * RAD_ALIGN_UNIT;
    f.P.scratch_bytes_lane1 = 300;
    f.P.scratch_regions     = 2;
    int64_t dev = 0, total = 0;
    rad::arena_plan_bytes(f.P, &dev, &total);
    CHECK_EQ(total, rad::align_up(dev, RAD_ALIGN_UNIT) + 3 * RAD_ALIGN_UNIT +
                        rad::align_up(300, RAD_ALIGN_UNIT));
    rad::Arena a;
    CHECK_OK(a.init(dev, f.P.scratch_bytes, RAD_MEM_DEVICE, f.P.scratch_regions,
                    f.P.scratch_bytes_lane1));
    CHECK_EQ(a.bytes(), total);
    CHECK_EQ(a.scratch_bytes(0), 3 * RAD_ALIGN_UNIT);
    CHECK_EQ(a.scratch_bytes(1), 300);
    CHECK_EQ((char*)a.scratch(1) - (char*)a.scratch(0), 3 * RAD_ALIGN_UNIT);
    CHECK((char*)a.scratch(1) + 300 <= a.base() + a.bytes());
    a.release();
}

/* The high-water mark is over offset + size, not a sum of sizes. The buffer plan reuses offsets
 * for buffers whose lifetimes do not overlap, so summing would reserve several times the needed
 * arena, which comes out of the weight slab. */
TEST(overlapping_buffer_lifetimes_do_not_each_buy_their_own_bytes) {
    Fixture f;
    f.add_buffer("a", RAD_BF16, 64, 64, 0);        /* 8 KiB */
    f.add_buffer("b", RAD_BF16, 64, 64, 0);        /* the same 8 KiB, reused */
    f.add_buffer("c", RAD_BF16, 64, 64, 8192);     /* live alongside them */
    f.P.arena_bytes   = 16384;
    f.P.scratch_bytes = 0;

    int64_t dev = 0, total = 0;
    rad::arena_plan_bytes(f.P, &dev, &total);
    CHECK_EQ(dev, 16384ll);                        /* not 24576 */
    CHECK_EQ(total, rad::align_up(16384ll, RAD_ALIGN_UNIT));
}

/* A buffer the plan never placed is not charged for. bind_arena refuses such a program by name;
 * until then, a negative offset must not be folded into a size. */
TEST(an_unplaced_buffer_is_skipped_rather_than_counted) {
    Fixture f;
    f.add_buffer("placed", RAD_BF16, 16, 16, 0);
    rad::BufferInfo unplaced;
    unplaced.name = "unplaced";
    unplaced.decl.dtype = RAD_BF16;
    unplaced.decl.rank = 2;
    unplaced.decl.shape[0] = 1024;
    unplaced.decl.shape[1] = 1024;
    unplaced.bytes = rad_dtype_bytes(RAD_BF16, 1024 * 1024);
    unplaced.arena_offset = -1;
    f.P.buffers.push_back(unplaced);
    f.P.arena_bytes   = 512;
    f.P.scratch_bytes = 0;

    int64_t dev = 0, total = 0;
    rad::arena_plan_bytes(f.P, &dev, &total);
    CHECK_EQ(dev, 512ll);
    CHECK(total < 1024 * 1024);
}

/* A host-domain buffer lives in the other arena, so it must not raise the device one: the
 * resolver subtracts the device figure from the card, and charging host bytes against VRAM takes
 * memory from the weights for nothing. */
TEST(a_host_domain_buffer_does_not_raise_the_device_arena) {
    Fixture f;
    f.add_buffer("dev", RAD_BF16, 16, 16, 0);      /* 512 B */
    rad::BufferInfo h;
    h.name = "host";
    h.decl.dtype = RAD_BF16;
    h.decl.rank = 2;
    h.decl.shape[0] = 256;
    h.decl.shape[1] = 256;
    h.decl.domain = RAD_DOMAIN_HOST;
    h.bytes = rad_dtype_bytes(RAD_BF16, 256 * 256);
    h.arena_offset = 0;
    f.P.buffers.push_back(h);
    f.P.arena_bytes   = 99999;                     /* the plan's own total covers both domains */
    f.P.scratch_bytes = 0;

    int64_t dev = 0, total = 0;
    rad::arena_plan_bytes(f.P, &dev, &total);
    /* With a host buffer present, the device figure is the device high-water mark, not the plan's
       combined total; that is why the two are tracked apart. */
    CHECK_EQ(dev, 512ll);
    CHECK_EQ(total, rad::align_up(512ll, RAD_ALIGN_UNIT));
}

/* A zero-byte arena would hand every buffer a null base and turn a plan bug into an anonymous
 * segfault. One page instead, so a stray offset lands somewhere reportable; the prediction must
 * include that floor. */
TEST(an_empty_program_still_buys_one_page) {
    Fixture f;
    f.P.arena_bytes   = 0;
    f.P.scratch_bytes = 0;

    int64_t dev = 0, total = 0;
    rad::arena_plan_bytes(f.P, &dev, &total);
    CHECK_EQ(dev, 0ll);
    CHECK_EQ(total, (int64_t)RAD_ALIGN_UNIT);

    rad::Arena a;
    CHECK_OK(a.init(0, 0, RAD_MEM_DEVICE));
    CHECK(a.base() != nullptr);
    CHECK_EQ(a.bytes(), (int64_t)RAD_ALIGN_UNIT);
    CHECK_EQ(a.scratch_bytes(), 0ll);
}

TEST(the_arena_refuses_a_negative_request_rather_than_allocating_one) {
    rad::Arena a;
    CHECK_EQ(a.init(-1, 0, RAD_MEM_DEVICE), RAD_E_INVAL);
    CHECK(!a.live());
    CHECK_EQ(a.init(0, -1, RAD_MEM_DEVICE), RAD_E_INVAL);
    CHECK(!a.live());
}

/* Scratch is padded on its own because it starts on a unit boundary: summing plan and scratch
 * before rounding would under-reserve by up to one unit, and the kernel reading past it is the
 * largest in the program. */
TEST(scratch_is_rounded_separately_from_the_plan) {
    Fixture f;
    f.add_buffer("x", RAD_BF16, 1, 1, 0);
    f.P.arena_bytes   = 1;                         /* both deliberately unaligned */
    f.P.scratch_bytes = 1;

    int64_t dev = 0, total = 0;
    rad::arena_plan_bytes(f.P, &dev, &total);
    CHECK_EQ(total, 2 * (int64_t)RAD_ALIGN_UNIT);
    CHECK(total > rad::align_up(2ll, RAD_ALIGN_UNIT));

    rad::Arena a;
    CHECK_OK(a.init(dev, f.P.scratch_bytes, RAD_MEM_DEVICE));
    CHECK_EQ(a.bytes(), total);
}

/* The out parameters are optional, and the return is the total either way. */
TEST(arena_plan_bytes_returns_the_total_with_or_without_its_out_parameters) {
    Fixture f;
    f.add_buffer("x", RAD_BF16, 8, 8, 0);
    f.P.arena_bytes   = 128;
    f.P.scratch_bytes = 64;
    int64_t dev = 0, total = 0;
    const int64_t a = rad::arena_plan_bytes(f.P, &dev, &total);
    const int64_t b = rad::arena_plan_bytes(f.P, nullptr, nullptr);
    CHECK_EQ(a, b);
    CHECK_EQ(a, total);
}

/* A weight-table patch lands at its place in stream order: work issued before it reads the old
 * entry, work after it the new one. On the host backend the patch is a host write, which without
 * draining the stream could reach the table before a queued reader issued ahead of it. A chain of
 * copies holds that reader back long enough for a queue-jumping write to show. */
TEST(a_weight_table_patch_lands_in_stream_order) {
    const int64_t big = 4 << 20;
    const int     chain = 16;
    RadStream s = nullptr;
    REQUIRE(rad_stream_create(&s, 0) >= 0);
    auto* blob_src = (uint8_t*)rad_dev_alloc(big, RAD_MEM_HOST_PINNED);
    auto* blob_dst = (uint8_t*)rad_dev_alloc(big, RAD_MEM_DEVICE);
    auto* tab   = (void**)rad_dev_alloc(64, RAD_MEM_DEVICE);
    auto* stage = (void**)rad_dev_alloc(64, RAD_MEM_HOST_PINNED);
    REQUIRE(blob_src && blob_dst && tab && stage);
    std::memset(blob_src, 0x5A, (size_t)big);
    for (int round = 0; round < 3; ++round) {
        void* const before = (void*)(uintptr_t)(0x1000 + round);
        void* const after  = (void*)(uintptr_t)(0x2000 + round);
        stage[0] = before;
        stage[1] = stage[2] = nullptr;
        REQUIRE(rad_memcpy_async(tab, stage, sizeof(void*), s) >= 0);
        REQUIRE(rad_stream_sync(s) >= 0);

        for (int i = 0; i < chain; ++i) REQUIRE(rad_memcpy_async(blob_dst, blob_src, big, s) >= 0);
        REQUIRE(rad_memcpy_async(stage + 1, tab, sizeof(void*), s) >= 0);
        rad::WtabPatch p;
        p.n = 1;
        p.dst[0] = tab;
        p.val[0] = after;
        CHECK_OK(rad::wtab_patch(p, s));
        REQUIRE(rad_memcpy_async(stage + 2, tab, sizeof(void*), s) >= 0);
        REQUIRE(rad_stream_sync(s) >= 0);
        CHECK(stage[1] == before);
        CHECK(stage[2] == after);
    }
    rad_dev_free(stage, RAD_MEM_HOST_PINNED);
    rad_dev_free(tab, RAD_MEM_DEVICE);
    rad_dev_free(blob_dst, RAD_MEM_DEVICE);
    rad_dev_free(blob_src, RAD_MEM_HOST_PINNED);
    rad_stream_destroy(s);
}

/* ================================================================== issue-path refusals
 *
 * Each refusal returns its status, names what it refused in step_error(), launches nothing, and
 * leaves the next step clean. A guard that loosens reopens silent arena aliasing or a read of the
 * wrong bytes; one that refuses wrongly stops a serving engine. */
namespace {
int issue_once(Fixture& f, int step_no, rad_op op, std::vector<RadOperand> opd) {
    g_rec.clear();
    return f.step(4, step_no, [&](Ctx& c) {
        c.issue(op, opd.data(), (int)opd.size(), RAD_N_BATCH);
    });
}

void refused(Fixture& f, int st, int want, const char* named) {
    CHECK_EQ(st, want);
    CHECK(g_rec.empty());
    const bool says = std::strstr(f.ctx.step_error(), named) != nullptr;
    CHECK(says);
    if (!says) std::fprintf(stderr, "    step_error: %s\n", f.ctx.step_error());
}

/* The step after a refusal runs: the failure is per step, not per Ctx. */
void next_step_clean(Fixture& f, int step_no, rad_op op, std::vector<RadOperand> opd) {
    CHECK_OK(issue_once(f, step_no, op, opd));
    CHECK_EQ(g_rec.size(), (size_t)1);
}

/* An op with no schema, so any operand count and kind is accepted by arity. */
rad_op loose_op(Fixture& f, const char* name = "rope") {
    return f.add_op(name, "M", { 8192 }, { k_pre }, { "prefill" }, nullptr, {});
}
}  /* namespace */

/* A buffer operand may name fewer rows than its declaration, or a column slice inside it, and
 * never reach past its end: the bytes there belong to whatever buffer the plan packed next. */
TEST(a_buffer_operand_reaching_past_its_declaration_is_refused_by_name) {
    Fixture f;
    rad_buf y = f.add_buffer("y", RAD_BF16, 64, 8, 1024);
    rad_op op = loose_op(f);
    CHECK_OK(f.start());
    /* The last four columns of every row: inside, though it starts four elements in. */
    CHECK_OK(issue_once(f, 0, op, { RAD_B_COL(y, 4, 4) }));
    REQUIRE_EQ(g_rec.size(), (size_t)1);
    CHECK_EQ(g_rec[0].t[0].shape[1], (int64_t)4);
    CHECK_EQ(g_rec[0].t[0].stride[0], (int64_t)8);
    int step = 1;
    for (const RadOperand o : { RAD_B_COL(y, 5, 4),        /* one column past the last row's end */
                                RAD_B_N(y, 8, 64),         /* a row in, all 64 rows */
                                RAD_B_N(y, 0, 65) }) {     /* one row more than declared */
        refused(f, issue_once(f, step++, op, { o }), RAD_E_SHAPE, "reaches past buffer 'y'");
        next_step_clean(f, step++, op, { RAD_B(y) });
    }
}

/* A negative offset reaches before the buffer: refused like an overrun. */
TEST(a_negative_operand_offset_is_refused) {
    Fixture f;
    rad_buf y = f.add_buffer("y", RAD_BF16, 64, 8, 1024);
    rad_op op = loose_op(f);
    CHECK_OK(f.start());
    refused(f, issue_once(f, 0, op, { RAD_B_N(y, -8, 4) }), RAD_E_SHAPE, "reaches past buffer 'y'");
    next_step_clean(f, 1, op, { RAD_B(y) });
}

/* An op may touch a buffer only inside the lifetime the plan gave it: outside it, the arena may
 * have handed the bytes to another buffer. */
TEST(an_operand_outside_its_buffers_planned_lifetime_is_refused) {
    Fixture f;
    rad_buf x = f.add_buffer("x", RAD_BF16, 64, 4, 0);
    rad_op first = loose_op(f, "rope");
    rad_op later = loose_op(f, "rope");
    f.P.buffers[x].first_def = (int32_t)first;
    f.P.buffers[x].last_use  = (int32_t)first;
    CHECK_OK(f.start());
    next_step_clean(f, 0, first, { RAD_B(x) });
    refused(f, issue_once(f, 1, later, { RAD_B(x) }), RAD_E_STATE, "names buffer 'x', which this op never declared");
    next_step_clean(f, 2, first, { RAD_B(x) });
}

/* An element offset into packed 4-bit data that is not a whole byte cannot be expressed as a
 * pointer; it is refused for a buffer and a weight alike, and a whole-byte one is taken. */
TEST(a_sub_byte_offset_into_packed_data_is_refused) {
    static uint8_t packed[64];
    Fixture f;
    rad_buf q = f.add_buffer("q4", RAD_I4, 64, 8, 0);
    rad_weight w = f.add_weight("w4", RAD_I4, 8, 8, packed);
    rad_op op = loose_op(f);
    CHECK_OK(f.start());
    CHECK_OK(issue_once(f, 0, op, { RAD_B_N(q, 2, 4) }));
    CHECK(g_rec.size() == 1 && (char*)g_rec[0].t[0].data == (char*)f.ctx.buf_ptr(q) + 1);
    refused(f, issue_once(f, 1, op, { RAD_B_N(q, 1, 4) }), RAD_E_ALIGN, "buffer 'q4'");
    RadOperand wo = RAD_W(w);
    wo.offset = 3;
    wo.rows = 1;
    refused(f, issue_once(f, 2, op, { wo }), RAD_E_ALIGN, "weight 'w4'");
    next_step_clean(f, 3, op, { RAD_B(q) });
}

/* A weight with no pointer and no residency table claiming it has nowhere to be read from. */
TEST(a_weight_with_no_pointer_is_refused_at_issue) {
    Fixture f;
    rad_weight w = f.add_weight("blk.0.w", RAD_BF16, 8, 4, nullptr);
    rad_weight ok = f.add_weight("blk.1.w", RAD_BF16, 8, 4, g_weight_bytes);
    rad_op op = loose_op(f);
    CHECK_OK(f.start());
    refused(f, issue_once(f, 0, op, { RAD_W(w) }), RAD_E_STATE, "weight 'blk.0.w' has no pointer");
    next_step_clean(f, 1, op, { RAD_W(ok) });
}

/* A weight table is a run of whole weights: an offset or column slice has no meaning for it, and
 * a run past the last declared weight names weights that do not exist. */
TEST(a_weight_table_with_an_offset_a_slice_or_too_many_entries_is_refused) {
    static uint16_t expert_bytes[4][32];
    Fixture f;
    std::vector<rad_weight> w;
    for (int e = 0; e < 4; ++e)
        w.push_back(f.add_weight(("blk.0.e" + std::to_string(e)).c_str(), RAD_BF16, 8, 4,
                                 expert_bytes[e]));
    rad_op op = loose_op(f, "moe_gemm");
    CHECK_OK(f.start());
    RadOperand off = RAD_WTAB(w[0], 4); off.offset = 2;
    RadOperand col = RAD_WTAB(w[0], 4); col.cols = 2;
    refused(f, issue_once(f, 0, op, { off }), RAD_E_INVAL, "is a weight table and carries an offset");
    refused(f, issue_once(f, 1, op, { col }), RAD_E_INVAL, "is a weight table and carries an offset");
    refused(f, issue_once(f, 2, op, { RAD_WTAB(w[0], 5) }), RAD_E_INVAL,
            "names a weight table of 5 entries");
    next_step_clean(f, 3, op, { RAD_WTAB(w[0], 4) });
}

/* Operands past the runtime's fixed per-issue array, and handles declare never returned, are
 * refused rather than read out of bounds. */
TEST(too_many_operands_or_an_unknown_handle_is_refused) {
    Fixture f;
    rad_buf x = f.add_buffer("x", RAD_BF16, 64, 4, 0);
    rad_op op = loose_op(f);
    CHECK_OK(f.start());
    std::vector<RadOperand> many((size_t)rad::MAX_OPERANDS + 1, RAD_B(x));
    refused(f, issue_once(f, 0, op, many), RAD_E_INVAL, "the runtime carries at most 32");
    refused(f, issue_once(f, 1, op, { RAD_B(999) }), RAD_E_INVAL, "buffer handle 999");
    refused(f, issue_once(f, 2, op, { RAD_W(999) }), RAD_E_INVAL, "weight handle 999");
    next_step_clean(f, 3, op, { RAD_B(x) });
}

/* ================================================================== KV operands */
namespace {
alignas(64) uint16_t g_kv_pool[4 * 2048];
/* One layer of a 13-layer group's context: [8 blocks, 2 heads, 4 tokens, 2*4] fp8 = 512 B. A
 * prefill pool for a streamed group is this deep, not 13 of these. */
alignas(64) uint8_t g_alias_pool[8 * 2 * 4 * 2 * 4];

/* Group 1: full attention over layers 3, 7 and 11, rank 4. Group 2: a conv state, rank 3, over
 * layer 0. Group 0 is the sentinel every handle table carries, with no pool. */
void bind_kv(Fixture& f) {
    f.kv.assign(3, rad::KVPoolBinding{});
    rad::KVPoolBinding& a = f.kv[1];
    a.base = g_kv_pool;
    a.layer_stride = 4 * 2 * 16 * 8 * 2;              /* [4 blocks, 2 heads, 16, 2*4] bf16 */
    a.bytes = 3 * a.layer_stride;
    a.dtype = RAD_BF16;
    a.layer_slot = { -1, -1, -1, 0, -1, -1, -1, 1, -1, -1, -1, 2 };
    a.rank = 4;
    a.shape[0] = 4; a.shape[1] = 2; a.shape[2] = 16; a.shape[3] = 8;
    rad::KVPoolBinding& c = f.kv[2];
    c.base = (char*)g_kv_pool + a.bytes;
    c.layer_stride = 6 * 32 * 5 * 2;
    c.bytes = c.layer_stride;
    c.dtype = RAD_BF16;
    c.layer_slot = { 0 };
    c.rank = 3;
    c.shape[0] = 6; c.shape[1] = 32; c.shape[2] = 5;
}
}  /* namespace */

/* A KV operand resolves its absolute layer through the group's binding: layer 7 of a group over
 * layers {3, 7, 11} is the group's second cache, at one layer stride, with the group's shape and
 * packed strides. A wrong slot makes a layer attend to another layer's cache, silently. A layer
 * the group does not hold and a group with no pool are refused. */
TEST(a_kv_operand_resolves_through_the_groups_layer_binding) {
    Fixture f;
    bind_kv(f);
    rad_op op = loose_op(f, "attn_paged");
    CHECK_OK(f.start());
    CHECK_OK(issue_once(f, 0, op, { RAD_KV(1, 7), RAD_KV(1, 11), RAD_KV(2, 0) }));
    REQUIRE_EQ(g_rec.size(), (size_t)1);
    const RadTensor& t = g_rec[0].t[0];
    CHECK(t.data == (char*)g_kv_pool + f.kv[1].layer_stride);
    CHECK(g_rec[0].t[1].data == (char*)g_kv_pool + 2 * f.kv[1].layer_stride);
    CHECK_EQ((int)t.rank, 4);
    CHECK_EQ((int)t.dtype, (int)RAD_BF16);
    const int64_t shape[4] = { 4, 2, 16, 8 }, stride[4] = { 256, 128, 8, 1 };
    for (int d = 0; d < 4; ++d) { CHECK_EQ(t.shape[d], shape[d]); CHECK_EQ(t.stride[d], stride[d]); }
    const RadTensor& c = g_rec[0].t[2];
    CHECK_EQ((int)c.rank, 3);
    CHECK_EQ(c.shape[2], (int64_t)5);
    CHECK_EQ(c.stride[0], (int64_t)160);

    refused(f, issue_once(f, 1, op, { RAD_KV(1, 5) }), RAD_E_INVAL, "asks KV group 1 for layer 5");
    refused(f, issue_once(f, 2, op, { RAD_KV(1, 12) }), RAD_E_INVAL, "asks KV group 1 for layer 12");
    refused(f, issue_once(f, 3, op, { RAD_KV(0, 3) }), RAD_E_STATE, "names KV group 0");
    refused(f, issue_once(f, 4, op, { RAD_KV(3, 3) }), RAD_E_STATE, "names KV group 3");
    next_step_clean(f, 5, op, { RAD_KV(1, 3) });
}

/* The binding the engine builds from the block manager's plans: each bound layer at its position
 * in the group, the pool and stride from the plan, and the shape libref's layouts define from the
 * declaration and the manager's sizes. */
TEST(kv_pools_bind_each_layer_to_its_place_in_the_group) {
    Program P;
    P.kv_groups.resize(4);
    rad::KVGroupInfo& full = P.kv_groups[1];
    full.decl.kind = RAD_KV_FULL; full.decl.dtype = RAD_BF16;
    full.decl.n_head_kv = 2; full.decl.head_dim = 64;
    full.layers = { 3, 7, 11 };
    rad::KVGroupInfo& lin = P.kv_groups[2];
    lin.decl.kind = RAD_KV_LINEAR; lin.decl.dtype = RAD_F32;
    lin.decl.n_head_kv = 4; lin.decl.state_dim[0] = 32; lin.decl.state_dim[1] = 16;
    lin.layers = { 0, 1, 2 };
    rad::KVGroupInfo& conv = P.kv_groups[3];
    conv.decl.kind = RAD_KV_CONV; conv.decl.dtype = RAD_BF16;
    conv.decl.n_head_kv = 4; conv.decl.head_dim = 8;
    conv.layers = { 2 };

    std::vector<rad::KVGroupPlan> plans(4);
    plans[1].kind = RAD_KV_FULL; plans[1].n_layers = 3; plans[1].block_size = 16;
    plans[1].n_blocks = 10; plans[1].bytes_per_block = 3 * 2 * 16 * 128 * 2;
    plans[1].base = g_kv_pool; plans[1].pool_bytes = 10 * plans[1].bytes_per_block;
    plans[2].kind = RAD_KV_LINEAR; plans[2].n_layers = 3; plans[2].n_states = 5;
    plans[2].bytes_per_state = 3 * 4 * 32 * 16 * 4;
    plans[3].kind = RAD_KV_CONV; plans[3].n_layers = 1; plans[3].n_states = 5; plans[3].conv_slots = 7;
    std::vector<rad::KVPoolBinding> b;
    rad::bind_kv_pools(P, [&](int32_t g) -> const rad::KVGroupPlan* {
        return g == 0 ? nullptr : &plans[(size_t)g];
    }, &b);
    REQUIRE_EQ(b.size(), (size_t)4);
    CHECK(b[0].base == nullptr);
    REQUIRE_EQ(b[1].layer_slot.size(), (size_t)12);
    CHECK_EQ(b[1].layer_slot[3], 0);
    CHECK_EQ(b[1].layer_slot[7], 1);
    CHECK_EQ(b[1].layer_slot[11], 2);
    CHECK_EQ(b[1].layer_slot[5], -1);
    CHECK_EQ(b[1].layer_stride, plans[1].layer_stride());
    CHECK_EQ(b[1].layer_stride, (int64_t)10 * 2 * 16 * 128 * 2);
    CHECK_EQ((int)b[1].rank, 4);
    CHECK_EQ(b[1].shape[0], (int64_t)10); CHECK_EQ(b[1].shape[1], (int64_t)2);
    CHECK_EQ(b[1].shape[2], (int64_t)16); CHECK_EQ(b[1].shape[3], (int64_t)128);
    CHECK_EQ((int)b[2].rank, 4);
    CHECK_EQ(b[2].shape[0], (int64_t)5); CHECK_EQ(b[2].shape[2], (int64_t)32);
    CHECK_EQ(b[2].shape[3], (int64_t)16);
    CHECK_EQ((int)b[2].dtype, (int)RAD_F32);
    CHECK_EQ((int)b[3].rank, 3);
    CHECK_EQ(b[3].shape[0], (int64_t)5); CHECK_EQ(b[3].shape[1], (int64_t)32);
    CHECK_EQ(b[3].shape[2], (int64_t)7);
    CHECK_EQ(b[3].layer_slot[2], 0);
}

/* A staged pass copies the ranges its own tables occupy (kvstream/stage.h, "Volume"). Every id a
 * table names must lie in a range, or the attention reads another layer's bytes there; the ranges
 * are sorted, disjoint and at most kStageMaxRuns. Over random tables, a range never starts or ends
 * on a block more than kStageGapBlocks from a named one unless the cap forced the join. */
TEST(the_stage_ranges_cover_every_block_a_table_names) {
    const int64_t bb = 1024;
    auto covered = [&](const std::vector<rad::KVStageRun>& r, int64_t id) {
        for (const rad::KVStageRun& x : r)
            if (id * bb >= x.off && id * bb + bb <= x.off + x.bytes) return true;
        return false;
    };
    auto well_formed = [&](const std::vector<rad::KVStageRun>& r) {
        bool ok = (int64_t)r.size() <= rad::kStageMaxRuns;
        for (size_t i = 0; i < r.size(); ++i) {
            ok = ok && r[i].bytes > 0 && r[i].off % bb == 0 && r[i].bytes % bb == 0;
            if (i) ok = ok && r[i].off > r[i - 1].off + r[i - 1].bytes;
        }
        return ok;
    };

    /* Two tables, one gap within the join distance, one past it, a duplicate and an unused -1. */
    const std::vector<int32_t> a = { 0, 1, 2, 3, 40, 41 }, b = { 3, 4, 5, 10, -1, 41, 42 };
    std::vector<rad::KVStageRun> r;
    rad::kvstream_runs({ &a, &b }, bb, &r);
    REQUIRE_EQ((int)r.size(), 2);
    CHECK_EQ(r[0].off, (int64_t)0);
    CHECK_EQ(r[0].bytes, 11 * bb);        /* 0..5 and 10, the gap of 4 copied through */
    CHECK_EQ(r[1].off, 40 * bb);
    CHECK_EQ(r[1].bytes, 3 * bb);
    std::vector<rad::KVStageRun> e = { rad::KVStageRun{ 7, 7 } };
    rad::kvstream_runs({}, bb, &e);
    CHECK(e.empty());
    const std::vector<int32_t> none = { -1, -1 };
    rad::kvstream_runs({ &none }, bb, &e);
    CHECK(e.empty());

    uint32_t rng = 0x5eed;
    auto next = [&] { rng = rng * 1664525u + 1013904223u; return rng >> 8; };
    for (int round = 0; round < 200; ++round) {
        std::vector<std::vector<int32_t>> ts((size_t)(1 + next() % 8));
        const bool sparse = round % 4 == 3;    /* isolated ids: the cap has to join */
        for (auto& t : ts) {
            int32_t id = (int32_t)(next() % 50000);
            const int n = 1 + (int)(next() % 3000);
            for (int k = 0; k < n; ++k) {
                t.push_back(id);
                id += sparse ? 1 + (int32_t)(next() % 400) : (next() % 64 ? 1 : 1 + (int32_t)(next() % 100));
            }
            std::reverse(t.begin() + (ptrdiff_t)(t.size() / 3), t.end());   /* not ascending */
        }
        std::vector<const std::vector<int32_t>*> tp;
        for (const auto& t : ts) tp.push_back(&t);
        std::vector<rad::KVStageRun> got;
        rad::kvstream_runs(tp, bb, &got);
        CHECK(well_formed(got));
        int64_t missed = 0;
        for (const auto& t : ts)
            for (const int32_t id : t) missed += !covered(got, id);
        CHECK_EQ(missed, 0ll);
        if ((int64_t)got.size() < rad::kStageMaxRuns) {
            /* No forced join: each range's ends are named blocks. */
            std::vector<int32_t> all;
            for (const auto& t : ts) all.insert(all.end(), t.begin(), t.end());
            std::sort(all.begin(), all.end());
            for (const rad::KVStageRun& x : got) {
                CHECK(std::binary_search(all.begin(), all.end(), (int32_t)(x.off / bb)));
                CHECK(std::binary_search(all.begin(), all.end(), (int32_t)((x.off + x.bytes) / bb - 1)));
            }
        }
    }
}

/* Blocks no table of the step names are not copied, however low their ids: a prefix cache that
 * retains a long conversation in blocks 0..29999 leaves a new 2K-token prompt in the ids above,
 * and the prompt's pass copies its own 500 blocks, not the 30 500 below its highest id. */
TEST(the_stage_ranges_leave_out_blocks_no_table_of_the_step_names) {
    const int64_t bb = 1024;
    std::vector<int32_t> fresh;
    for (int32_t id = 30000; id < 30500; ++id) fresh.push_back(id);
    std::vector<rad::KVStageRun> r;
    rad::kvstream_runs({ &fresh }, bb, &r);
    REQUIRE_EQ((int)r.size(), 1);
    CHECK_EQ(r[0].off, 30000 * bb);
    CHECK_EQ(r[0].bytes, 500 * bb);
    /* A prefix hit names the retained blocks it resumes from, and those are copied. */
    std::vector<int32_t> hit;
    for (int32_t id = 0; id < 4000; ++id) hit.push_back(id);
    for (int32_t id = 30500; id < 30600; ++id) hit.push_back(id);
    std::vector<rad::KVStageRun> h;
    rad::kvstream_runs({ &fresh, &hit }, bb, &h);
    REQUIRE_EQ((int)h.size(), 2);
    CHECK_EQ(h[0].off, (int64_t)0);
    CHECK_EQ(h[0].bytes, 4000 * bb);
    CHECK_EQ(h[1].off, 30000 * bb);
    CHECK_EQ(h[1].bytes, 600 * bb);
}

/* When the run count exceeds kStageMaxRuns with tied gap lengths at the threshold, only the exact
 * number of tied gaps needed to reach kStageMaxRuns are closed rather than collapsing all ties. */
TEST(kvstream_runs_tie_cut_closes_only_needed_gaps) {
    const int64_t bb = 1024;
    const int n = rad::kStageMaxRuns + 1;   /* 257 isolated blocks, 256 equal gaps of 17 */
    std::vector<int32_t> ids;
    ids.reserve((size_t)n);
    for (int i = 0; i < n; ++i) ids.push_back(i * (int)(rad::kStageGapBlocks + 2));
    std::vector<rad::KVStageRun> r;
    rad::kvstream_runs({ &ids }, bb, &r);
    REQUIRE_EQ((int)r.size(), rad::kStageMaxRuns);
    int64_t total_blocks = 0;
    for (const auto& x : r) total_blocks += x.bytes / bb;
    CHECK_EQ(total_blocks, (int64_t)(n + rad::kStageGapBlocks + 1));
}

/* A streamed group's prefill pool is ONE layer deep and every layer of the group addresses it.
 *
 * Above `qsa_exact_to` one prefill launch selects 70-100% of the live history (docs/KV-STREAMING.md
 * §3.5), so a decode-sized ring overflows and the prefill path stages one layer's history into an
 * identity-layout buffer instead. Layer L is staged into that buffer, read, and then overwritten by
 * layer L+1, so the buffer is one layer deep rather than `n_layers` deep: 128 MiB at 262K fp8 on
 * two ranks, against 1.66 GiB.
 *
 * The operand resolution accepts it, and the depth is the whole arithmetic: `layer_slot` is a
 * lookup and the only bound is `off + layer_stride <= bytes` (runtime/issue.cpp:781-789), which a
 * one-layer-deep pool satisfies at `off == 0` for every layer. This case pins that, pins that an
 * identity table over the same pool is refused (so the depth is not silently tolerated), and pins
 * the two facts that make aliasing a *binding* change rather than a hand-built layer table: the
 * same table is the host mirror's row (`rad_kv_layer_index`, arch/common/rad_arch.h:1028-1032), so
 * mapping every layer to 0 collapses the mirror; and bind_kv_pools derives the table from each
 * layer's position in the group, so an aliased table cannot come from it. */
TEST(a_streamed_groups_layers_may_all_alias_one_pool_slot) {
    const int64_t n_blocks = 8, heads = 2, block = 4, hd = 4;
    const int64_t lbpb = heads * block * 2 * hd;   /* one block of ONE layer */
    const int64_t stride = n_blocks * lbpb;        /* one whole layer: the stage's depth */
    const int64_t shape[4] = { n_blocks, heads, block, 2 * hd };
    const int64_t st[4] = { heads * block * 2 * hd, block * 2 * hd, 2 * hd, 1 };

    Fixture f;
    f.kv.assign(2, rad::KVPoolBinding{});
    rad::KVPoolBinding& alias = f.kv[1];
    alias.base = g_alias_pool;
    alias.layer_stride = stride;
    alias.bytes = stride;                 /* 13 layers share these bytes */
    alias.depth = 1;                      /* every layer resolves to offset 0 */
    alias.dtype = RAD_F8E4M3;
    alias.layer_slot.assign(13, 0);
    for (int l = 0; l < 13; ++l) alias.layer_slot[(size_t)l] = l;   /* the MIRROR row */
    alias.rank = 4;
    for (int d = 0; d < 4; ++d) alias.shape[d] = shape[d];
    rad_op op = loose_op(f, "attn_paged");
    CHECK_OK(f.start());

    /* The recorder keeps eight operands, so the 13 layers go in two issues. Every layer reads the
     * same pool base because `depth` is 1, and the operand's shape follows the stage view. */
    for (int first = 0; first < 13; first += 8) {
        const int last = first + 8 < 13 ? first + 8 : 13;
        std::vector<RadOperand> some;
        for (int l = first; l < last; ++l) some.push_back(RAD_KV(1, l));
        CHECK_OK(issue_once(f, first, op, some));
        REQUIRE_EQ(g_rec.size(), (size_t)1);
        REQUIRE_EQ(g_rec[0].n_t, last - first);
        for (int l = first; l < last; ++l) {
            const RadTensor& t = g_rec[0].t[l - first];
            CHECK(t.data == (void*)g_alias_pool);
            CHECK_EQ((int)t.rank, 4);
            CHECK_EQ((int)t.dtype, (int)RAD_F8E4M3);
            for (int d = 0; d < 4; ++d) {
                CHECK_EQ(t.shape[d], shape[d]);
                CHECK_EQ(t.stride[d], st[d]);
            }
        }
    }

    /* The mirror's row comes from the same lookup, which is why aliasing has to be a depth of the
     * binding and not a rewritten layer_slot: with depth 1 every layer would read layer 0's mirror
     * row. The lookup itself is untouched and still positional. */
    for (int l = 0; l < 13; ++l) CHECK_EQ(f.ctx.kv_layer_index(1, l), (int64_t)l);

    /* The same one-layer-deep pool with depth 0 is a positional table, and `bytes` is the only
     * bound: it serves exactly layer 0 and refuses the rest. This is what makes the aliasing a
     * deliberate depth rather than something issue.cpp silently tolerates. */
    Fixture g;
    g.kv.assign(2, rad::KVPoolBinding{});
    g.kv[1] = alias;
    g.kv[1].depth = 0;
    for (int l = 0; l < 13; ++l) g.kv[1].layer_slot[(size_t)l] = l;
    rad_op op_g = loose_op(g, "attn_paged");
    CHECK_OK(g.start());
    refused(g, issue_once(g, 0, op_g, { RAD_KV(1, 1) }), RAD_E_INVAL, "outside the");
    next_step_clean(g, 1, op_g, { RAD_KV(1, 0) });

    /* The plan's arithmetic: the ring is n_slots blocks of every layer, the stage is the context
     * one layer deep, and the carve is their maximum, never their sum. */
    rad::KVGroupPlan p;
    p.kind = RAD_KV_FULL;
    p.n_layers = 13;
    p.n_blocks = n_blocks;
    p.n_slots = 2;                        /* a decode-sized ring, smaller than the context */
    p.depth = 1;
    p.block_size = block;
    p.bytes_per_block = 13 * lbpb;
    CHECK_EQ(p.layer_stride(), 2 * lbpb);
    CHECK_EQ(p.streamed(), true);
    CHECK_EQ(p.n_blocks * p.layer_bytes_per_block(), stride);  /* one layer, not 13 */
    CHECK_EQ(rad::kv_ring_bytes(p, 2), 2 * 13 * lbpb);
    CHECK_EQ(rad::kv_pool_bytes(p), 2 * 13 * lbpb);           /* ring wins here */
    CHECK_EQ(rad::kv_ceiling_bytes(p, 200, 2), 200 * lbpb);   /* stage wins at context */

    /* The engine's own builder places each bound layer at its position in the group and keeps the
     * pool alias a view, so both views are fixed from bring-up and the ring is active first. */
    Program P;
    P.kv_groups.resize(2);
    P.kv_groups[1].decl.kind = RAD_KV_FULL;
    P.kv_groups[1].decl.n_head_kv = heads;
    P.kv_groups[1].decl.head_dim = hd;
    for (int l = 0; l < 13; ++l) P.kv_groups[1].layers.push_back(l);
    std::vector<rad::KVGroupPlan> plans(2);
    plans[1] = p;
    plans[1].base = g_alias_pool;
    plans[1].pool_bytes = rad::kv_pool_bytes(p);
    std::vector<rad::KVPoolBinding> b;
    rad::bind_kv_pools(P, [&](int32_t x) -> const rad::KVGroupPlan* {
        return x == 0 ? nullptr : &plans[(size_t)x];
    }, &b);
    REQUIRE_EQ(b.size(), (size_t)2);
    REQUIRE_EQ(b[1].layer_slot.size(), (size_t)13);
    for (int l = 0; l < 13; ++l) CHECK_EQ(b[1].layer_slot[(size_t)l], l);
    REQUIRE(b[1].has_stage);
    CHECK_EQ(b[1].depth, 0);                       /* the ring is the active view */
    CHECK_EQ(b[1].layer_stride, 2 * lbpb);
    CHECK_EQ(b[1].shape[0], 2);
    CHECK_EQ(b[1].stage.layer_stride, stride);
    CHECK_EQ(b[1].stage.shape0, n_blocks);
    rad::kv_binding_enter(b[1], rad::KVView::Stage);
    CHECK_EQ(b[1].depth, 1);
    CHECK_EQ(b[1].layer_stride, stride);
    CHECK_EQ(b[1].shape[0], n_blocks);
    for (int l = 0; l < 13; ++l) CHECK_EQ(rad::kv_binding_offset(b[1], l), 0);
}

/* ================================================================== arena levels */
/* A level packs the transient buffers for smaller steps at new offsets with smaller shapes; the
 * active level decides every buffer's address and the extent an operand is checked against, so a
 * step larger than its level is refused rather than written into memory lent to the expert slab.
 * A level that moves a fixed buffer or reaches outside the transient region is refused when it
 * is added. */
TEST(arena_levels_move_transient_buffers_and_bound_their_operands) {
    Fixture f;
    f.P.arena_bytes = 8192;
    f.P.arena_fixed_bytes = 1024;
    rad_buf keep = f.add_buffer("keep", RAD_BF16, 16, 16, 0);
    f.P.buffers[keep].decl.kind = RAD_BUF_PERSIST;
    rad_buf x = f.add_buffer("x", RAD_BF16, 64, 4, 1024);
    rad_buf y = f.add_buffer("y", RAD_BF16, 64, 8, 2048);
    rad_op op = loose_op(f);
    CHECK_OK(f.start());

    std::vector<int64_t> off = { 0, 0, 4096, 4096 + 128 };
    std::vector<RadBufDecl> decl(4);
    for (size_t i = 1; i < 4; ++i) decl[i] = f.P.buffers[i].decl;
    decl[2].shape[0] = 16;
    decl[3].shape[0] = 16;
    const int lv = f.ctx.add_level(16, off, decl);
    REQUIRE_EQ(lv, 1);

    char* base = (char*)f.ctx.arena_base();
    CHECK_OK(f.ctx.set_level(1));
    CHECK_EQ(f.ctx.level(), 1);
    CHECK((char*)f.ctx.buf_ptr(x) == base + 4096);
    CHECK((char*)f.ctx.buf_ptr(y) == base + 4096 + 128);
    CHECK((char*)f.ctx.buf_ptr(keep) == base);
    CHECK_OK(issue_once(f, 0, op, { RAD_B(x) }));
    CHECK(g_rec.size() == 1 && g_rec[0].t[0].shape[0] == 16 && g_rec[0].t[0].data == base + 4096);
    refused(f, issue_once(f, 1, op, { RAD_B_N(x, 0, 32) }), RAD_E_SHAPE, "reaches past buffer 'x'");

    CHECK_OK(f.ctx.set_level(0));
    CHECK((char*)f.ctx.buf_ptr(x) == base + 1024);
    CHECK_OK(issue_once(f, 2, op, { RAD_B_N(x, 0, 32) }));
    CHECK(g_rec.size() == 1 && g_rec[0].t[0].shape[0] == 32);

    CHECK_EQ(f.ctx.set_level(2), RAD_E_INVAL);
    CHECK_EQ(f.ctx.set_level(-1), RAD_E_INVAL);
    std::vector<int64_t> moved = off;
    moved[1] = 512;                                   /* the fixed buffer moved */
    CHECK_EQ(f.ctx.add_level(16, moved, decl), RAD_E_STATE);
    std::vector<int64_t> low = off;
    low[2] = 512;                                     /* into the fixed region */
    CHECK_EQ(f.ctx.add_level(16, low, decl), RAD_E_STATE);
    std::vector<int64_t> high = off;
    high[3] = (int64_t)1 << 30;                       /* past the arena */
    CHECK_EQ(f.ctx.add_level(16, high, decl), RAD_E_STATE);
    CHECK_EQ(f.ctx.add_level(16, std::vector<int64_t>(2, 0), decl), RAD_E_INVAL);
}

/* The engine runs a step at the smallest level that holds it, and at the full plan (level 0) when
 * none does; a level too small writes a step's activations into lent memory. */
TEST(a_step_runs_at_the_smallest_arena_level_that_holds_it) {
    const std::vector<int64_t> rows = { 8192, 16, 256, 64 };
    CHECK_EQ(rad::arena_level_for(rows, 1), 1);
    CHECK_EQ(rad::arena_level_for(rows, 16), 1);
    CHECK_EQ(rad::arena_level_for(rows, 17), 3);
    CHECK_EQ(rad::arena_level_for(rows, 64), 3);
    CHECK_EQ(rad::arena_level_for(rows, 65), 2);
    CHECK_EQ(rad::arena_level_for(rows, 256), 2);
    CHECK_EQ(rad::arena_level_for(rows, 257), 0);
    CHECK_EQ(rad::arena_level_for({ 8192 }, 1), 0);
    CHECK_EQ(rad::arena_level_for({}, 1), 0);
}

/* ================================================================== the rank barrier */
/* abort() releases ranks parked on the barrier and every later arrival returns at once, so a
 * fault on one rank cannot leave the others parked and the engine can exit. */
TEST(an_aborted_rank_barrier_releases_its_waiters_and_every_later_arrival) {
    rad::RankBarrier b(4);
    std::atomic<int> entered{0}, left{0};
    std::vector<std::thread> th;
    for (int i = 0; i < 3; ++i)
        th.emplace_back([&] { entered.fetch_add(1); b.arrive_and_wait(); left.fetch_add(1); });
    while (entered.load() < 3) std::this_thread::yield();
    b.abort();
    for (auto& t : th) t.join();
    CHECK_EQ(left.load(), 3);
    for (int i = 0; i < 5; ++i) b.arrive_and_wait();   /* alone, four short: returns anyway */
    CHECK(true);
}

/* No rank leaves round r before every rank has arrived at it, and none reaches round r + 2 while
 * another is still in r: a fast rank re-entering at once waits on the next generation. */
TEST(no_rank_passes_a_barrier_round_before_every_rank_reached_it) {
    const int n = 4, rounds = 2000;
    rad::RankBarrier b(n);
    std::atomic<int> arrived[4];
    for (auto& a : arrived) a.store(0);
    std::atomic<int> bad{0};
    std::vector<std::thread> th;
    for (int t = 0; t < n; ++t)
        th.emplace_back([&, t] {
            for (int r = 0; r < rounds; ++r) {
                arrived[t].store(r + 1, std::memory_order_release);
                b.arrive_and_wait();
                for (int j = 0; j < n; ++j) {
                    const int a = arrived[j].load(std::memory_order_acquire);
                    if (a < r + 1 || a > r + 2) bad.fetch_add(1);
                }
            }
        });
    for (auto& t : th) t.join();
    CHECK_EQ(bad.load(), 0);
}

/* ================================================================== host-site ops and new lanes
 *
 * On the host backend each stream is a worker thread and device memory is host memory, so an
 * unordered reader really runs ahead: a chain of large copies holds the writer back long enough
 * for an early read to see the poison. */
namespace {
const int64_t kOrdBytes = 4 << 20;
uint8_t* g_ord_src = nullptr;      /* the chain's input, then the value to write */
uint8_t* g_ord_big = nullptr;      /* where the chain writes */
/* Pinned host memory, which a card's copies read and write as the host backend's do. */
int32_t* g_ord_value = nullptr;    /* what the late write writes */
int32_t* g_ord_raw = nullptr;      /* [4] memory the arena does not track */
int32_t* g_ord_stage = nullptr;    /* [4] staging for device-arena reads and writes */
int32_t  g_ord_seen = -1;

/* A device op: a chain of copies, then the value into its output operand, all on its stream. */
int k_late_write(const RadArgs* a, RadStream s) {
    for (int i = 0; i < 16; ++i) rad_memcpy_async(g_ord_big, g_ord_src, kOrdBytes, s);
    rad_memcpy_async(a->t[0].data, g_ord_value, sizeof *g_ord_value, s);
    return record("late_write", a, s);
}
/* A host op: reads its operand at launch, on the issuing thread. */
int k_host_read(const RadArgs* a, RadStream s) {
    std::memcpy(&g_ord_seen, a->t[0].data, sizeof g_ord_seen);
    return record("host_read", a, s);
}
/* A device op on whichever lane it is issued: copies operand 0 to operand 1 on its stream. */
int k_copy(const RadArgs* a, RadStream s) {
    rad_memcpy_async(a->t[1].data, a->t[0].data, sizeof(int32_t), s);
    return record("copy", a, s);
}

/* A host row for every band of `op`, from a library that is not the reference. */
void attach_host_row(Fixture& f, rad_op op, RadLaunchFn fn, const char* name,
                     uint64_t capabilities = 0) {
    for (rad::Band& band : f.P.ops[op].bands) {
        f.infos.push_back(RadKernelInfo{});
        RadKernelInfo& ki = f.infos.back();
        ki.name = name; ki.op = "rope"; ki.family = "test"; ki.domain = RAD_DOMAIN_HOST;
        ki.launch = fn;
        ki.capabilities = capabilities;
        f.rows.push_back(rad::KernelRow{});
        rad::KernelRow& kr = f.rows.back();
        kr.info = &ki;
        kr.plugin = "fake";
        band.dom[RAD_DOMAIN_HOST].row = &kr;
        band.dom[RAD_DOMAIN_HOST].geom.set_i("M", band.hi);
        band.miss[RAD_DOMAIN_HOST].clear();
    }
}

/* An op with a host row only, which the host backend runs on the host. */
rad_op host_op(Fixture& f, RadLaunchFn fn, const char* name) {
    rad_op op = f.add_op("rope", "M", { 8192 }, { nullptr }, { nullptr }, nullptr, {});
    attach_host_row(f, op, fn, name);
    return op;
}

void ord_setup() {
    if (!g_ord_src) {
        g_ord_src = (uint8_t*)rad_dev_alloc(kOrdBytes, RAD_MEM_HOST_PINNED);
        g_ord_big = (uint8_t*)rad_dev_alloc(kOrdBytes, RAD_MEM_DEVICE);
        g_ord_value = (int32_t*)rad_dev_alloc(sizeof(int32_t), RAD_MEM_HOST_PINNED);
        g_ord_raw = (int32_t*)rad_dev_alloc(4 * sizeof(int32_t), RAD_MEM_HOST_PINNED);
        g_ord_stage = (int32_t*)rad_dev_alloc(4 * sizeof(int32_t), RAD_MEM_HOST_PINNED);
        std::memset(g_ord_src, 0x5A, (size_t)kOrdBytes);
    }
}

/* One int32 of device memory written or read through the stream, so the access is valid on a
 * card's device arena as on the host backend's. */
void dev_put(Fixture& f, void* dst, int32_t v) {
    *g_ord_stage = v;
    CHECK_OK(rad_memcpy_async(dst, g_ord_stage, sizeof v, f.ctx.stream()));
    CHECK_OK(rad_stream_sync(f.ctx.stream()));
}
int32_t dev_get(Fixture& f, const void* src) {
    *g_ord_stage = 0;
    CHECK_OK(rad_memcpy_async(g_ord_stage, src, sizeof(int32_t), f.ctx.stream()));
    CHECK_OK(rad_stream_sync(f.ctx.stream()));
    return *g_ord_stage;
}
}  /* namespace */

/* A host-site op reads what device ops issued before it wrote into the host arena: it waits on
 * the last device op that touched the host arena, without draining the stream. Unordered, a host
 * gather reads row ids a device op has not written yet: valid ids, wrong rows. */
TEST(a_host_op_reads_what_an_earlier_device_op_wrote_to_the_host_arena) {
    ord_setup();
    Fixture f;
    rad_buf hb = f.add_buffer("ids", RAD_I32, 4, 1, 0);
    f.P.buffers[hb].decl.domain = RAD_DOMAIN_HOST;
    rad_op dev = f.add_op("rope", "M", { 8192 }, { k_late_write }, { "late_write" }, nullptr, {});
    rad_op hst = host_op(f, k_host_read, "host_read");
    CHECK_OK(f.start());
    /* The host backend runs an op with no device row on the host already; a card needs asking. */
    REQUIRE(f.ctx.set_op_domain(hst, RAD_DOMAIN_HOST) == RAD_OK);
    for (int round = 0; round < 3; ++round) {
        *g_ord_value = 1000 + round;
        *(int32_t*)f.ctx.buf_ptr(hb) = -7;            /* the poison */
        g_ord_seen = -1;
        CHECK_OK(f.step(4, round, [&](Ctx& c) {
            const RadOperand o[1] = { RAD_B(hb) };
            CHECK_OK(c.issue(dev, o, 1, RAD_N_BATCH));
            CHECK_OK(c.issue(hst, o, 1, RAD_N_BATCH));
        }));
        CHECK_EQ(g_ord_seen, 1000 + round);
        CHECK_OK(rad_stream_sync(f.ctx.stream()));
    }
    /* A wait on the device op's event, once per host op: a host block the runtime counts. */
    CHECK_EQ(f.ctx.host_syncs(), (int64_t)3);
}

/* The same in a recorded pass, at every play: the host op waits for the device op the play just
 * submitted, whatever the pass was entered with. This pass leaves no host-arena touch pending
 * (its host op joined the only one), so every pass after the first is entered with none; a play
 * that went by the mark at entry ran the host op at once, on the poison. The host backend records
 * no tape and runs every round live. */
TEST(a_played_pass_joins_its_host_op_to_the_device_op_it_replays) {
    ord_setup();
    Fixture f;
    rad_buf hb = f.add_buffer("ids", RAD_I32, 4, 1, 0);
    f.P.buffers[hb].decl.domain = RAD_DOMAIN_HOST;
    rad_op dev = f.add_op("rope", "M", { 8192 }, { k_late_write }, { "late_write" }, nullptr, {});
    rad_op hst = host_op(f, k_host_read, "host_read");
    CHECK_OK(f.start(nullptr, false, /*record=*/true));
    REQUIRE(f.ctx.set_op_domain(hst, RAD_DOMAIN_HOST) == RAD_OK);
    f.batch.phase = RAD_PHASE_DECODE;
    for (int round = 0; round < 8; ++round) {
        *g_ord_value = 2000 + round;
        *(int32_t*)f.ctx.buf_ptr(hb) = -7;            /* the poison */
        g_ord_seen = -1;
        CHECK_OK(f.step(1, round, [&](Ctx& c) {
            const RadOperand o[1] = { RAD_B(hb) };
            CHECK_OK(c.issue(dev, o, 1, RAD_N_BATCH));
            CHECK_OK(c.issue(hst, o, 1, RAD_N_BATCH));
        }));
        CHECK_EQ(g_ord_seen, 2000 + round);
        CHECK_OK(rad_stream_sync(f.ctx.stream()));
    }
    if (f.ctx.records_passes()) CHECK(f.ctx.pass_counts().played > 0);
}

/* What lets an architecture overlap a host gather with the device (deepseek41 issues every Engram
 * layer's ngram_ids before the first block, rad_block_ple.h its ids() at the top of the step): a
 * host op whose operands are host-arena buffers joins the last device op that touched the host
 * arena, so device work on device buffers issued after that producer is not waited for. One
 * device-domain operand makes the join drain the stream instead. */
TEST(a_host_op_on_host_buffers_joins_its_producer_without_draining) {
    ord_setup();
    Fixture f;
    rad_buf hb = f.add_buffer("ids", RAD_I32, 4, 1, 0);
    f.P.buffers[hb].decl.domain = RAD_DOMAIN_HOST;
    rad_buf da = f.add_buffer("act_a", RAD_I32, 4, 1, 0);
    rad_buf db = f.add_buffer("act_b", RAD_I32, 4, 1, 0);
    rad_op prod = f.add_op("rope", "M", { 8192 }, { k_late_write }, { "late_write" }, nullptr, {});
    rad_op work = f.add_op("rope", "M", { 8192 }, { k_copy }, { "copy" }, nullptr, {});
    rad_op hst = host_op(f, k_host_read, "host_read");
    CHECK_OK(f.start());
    REQUIRE(f.ctx.set_op_domain(hst, RAD_DOMAIN_HOST) == RAD_OK);
    for (int round = 0; round < 3; ++round) {
        *g_ord_value = 3000 + round;
        *(int32_t*)f.ctx.buf_ptr(hb) = -7;            /* the poison */
        g_ord_seen = -1;
        CHECK_OK(f.step(4, round, [&](Ctx& c) {
            const RadOperand ids[1] = { RAD_B(hb) };
            const RadOperand cp[2] = { RAD_B(da), RAD_B(db) };
            CHECK_OK(c.issue(prod, ids, 1, RAD_N_BATCH));
            for (int i = 0; i < 4; ++i) CHECK_OK(c.issue(work, cp, 2, RAD_N_BATCH));
            CHECK_OK(c.issue(hst, ids, 1, RAD_N_BATCH));
        }));
        CHECK_EQ(g_ord_seen, 3000 + round);
        CHECK_OK(rad_stream_sync(f.ctx.stream()));
    }
    CHECK_EQ(f.ctx.host_syncs(), (int64_t)3);
    CHECK_EQ(f.ctx.host_drains(), (int64_t)0);

    /* The same read with a device-domain operand beside the ids: the join drains. */
    CHECK_OK(f.step(4, 3, [&](Ctx& c) {
        const RadOperand ids[1] = { RAD_B(hb) };
        const RadOperand both[2] = { RAD_B(hb), RAD_B(da) };
        CHECK_OK(c.issue(prod, ids, 1, RAD_N_BATCH));
        CHECK_OK(c.issue(hst, both, 2, RAD_N_BATCH));
    }));
    CHECK_OK(rad_stream_sync(f.ctx.stream()));
    CHECK_EQ(f.ctx.host_drains(), (int64_t)1);
}

/* A host op naming memory the arena does not track (a raw pointer) cannot know which device op
 * wrote it, so it drains the stream first and still reads the written value. */
TEST(a_host_op_on_untracked_memory_drains_the_stream_first) {
    ord_setup();
    Fixture f;
    rad_op dev = f.add_op("rope", "M", { 8192 }, { k_late_write }, { "late_write" }, nullptr, {});
    rad_op hst = host_op(f, k_host_read, "host_read");
    CHECK_OK(f.start());
    REQUIRE(f.ctx.set_op_domain(hst, RAD_DOMAIN_HOST) == RAD_OK);
    for (int round = 0; round < 3; ++round) {
        *g_ord_value = 2000 + round;
        g_ord_raw[0] = -7;
        g_ord_seen = -1;
        CHECK_OK(f.step(4, round, [&](Ctx& c) {
            const RadOperand o[1] = { RAD_P_T(g_ord_raw, RAD_I32) };
            CHECK_OK(c.issue(dev, o, 1, RAD_N_BATCH));
            CHECK_OK(c.issue(hst, o, 1, RAD_N_BATCH));
        }));
        CHECK_EQ(g_ord_seen, 2000 + round);
    }
}

/* A second lane built mid-step starts behind everything lane 0 issued, even though the join that
 * asked for it ran before the lane existed. Unordered, the first picture after startup came out
 * different from every later one. */
TEST(a_lane_built_mid_step_starts_behind_lane_zero) {
    ord_setup();
    Fixture f;
    rad_buf x = f.add_buffer("x", RAD_I32, 4, 1, 0);
    rad_buf y = f.add_buffer("y", RAD_I32, 4, 1, 256);
    rad_op wr = f.add_op("rope", "M", { 8192 }, { k_late_write }, { "late_write" }, nullptr, {});
    rad_op cp = f.add_op("rope", "M", { 8192 }, { k_copy }, { "copy" }, nullptr, {});
    /* No scratch: two scratch users on two lanes are ordered by the scratch rule instead. */
    f.P.ops[wr].bands[0].dom[RAD_DOMAIN_DEVICE].scratch_bytes = 0;
    f.P.ops[cp].bands[0].dom[RAD_DOMAIN_DEVICE].scratch_bytes = 0;
    CHECK_OK(f.start());
    *g_ord_value = 4242;
    dev_put(f, f.ctx.buf_ptr(x), -7);
    dev_put(f, f.ctx.buf_ptr(y), -8);
    CHECK_OK(f.step(4, 0, [&](Ctx& c) {
        const RadOperand w[1] = { RAD_B(x) };
        CHECK_OK(c.issue(wr, w, 1, RAD_N_BATCH));
        CHECK_OK(c.lane_join(0, 1));                  /* no lane 1 yet: nothing to order */
        CHECK_OK(c.set_lane(1));                      /* built here, on first use */
        const RadOperand o[2] = { RAD_B(x), RAD_B(y) };
        CHECK_OK(c.issue(cp, o, 2, RAD_N_BATCH));
        CHECK_OK(c.set_lane(0));
    }));
    CHECK_EQ(dev_get(f, f.ctx.buf_ptr(y)), 4242);
}

/* A calibration tap's gram_accum sums across passes while its plugin counts the summed rows in
 * step; a played pass reissues the sum without calling step. A program holding one records
 * no passes; one without records them wherever the backend can. */
TEST(a_program_with_a_calibration_tap_records_no_passes) {
    {
        Fixture f;
        f.add_buffer("x", RAD_BF16, 64, 4, 0);
        loose_op(f);
        CHECK_OK(f.start(nullptr, false, /*record=*/true));
        CHECK_EQ(f.ctx.records_passes(), rad::tape_supported());
    }
    Fixture f;
    f.add_buffer("x", RAD_BF16, 64, 4, 0);
    loose_op(f);
    loose_op(f, "gram_accum");
    CHECK_OK(f.start(nullptr, false, /*record=*/true));
    CHECK(!f.ctx.records_passes());
}

/* ================================================================== the pass key */
/* A recorded pass is replayed while its key holds, so the key must change with every batch field
 * and runtime state a pass's shape or arguments read, and must not change with the step number
 * alone. A field missing from the key replays stale arguments until the next audit. A pass that
 * cannot be recorded (encoder, generator, encoder rows) keys to 0. */
static uint64_t test_prefill_geometry_key(RadCtx* c, const RadBatch* b, const int32_t* used) {
    if (!c || !b || !used) return 0;
    const int bq = 192, tile = 48, kv_heads = 4, threads = 768;
    const int wgps = rad_ctx_wgp_count(c);
    constexpr int declared_max_ctx = 65536;
    const int splits = rad_prefill_splits_for_live(bq, tile, (int)b->max_q_len,
                                                    (int)b->n_tok, (int)b->n_seq, kv_heads,
                                                    declared_max_ctx, used[0], wgps);
    return rad_prefill_grid_key((int)b->max_q_len, bq, splits, kv_heads, (int)b->n_seq, threads);
}

TEST(legacy_prefill_keying_only_fails_closed_for_dynamic_split_rows) {
    {
        Fixture f;
        f.add_buffer("x", RAD_BF16, 64, 4, 0);
        rad_op op = loose_op(f);
        attach_host_row(f, op, k_host_read, "unaffected_prefill");
        CHECK_OK(f.start());

        RadBatch b{};
        b.phase = RAD_PHASE_PREFILL;
        b.n_tok = 128; b.n_seq = 1; b.max_q_len = 128;
        CHECK(f.ctx.pass_key(&b) != 0);  // Unaffected legacy prefill retains reuse.
    }
    {
        Fixture f;
        f.add_buffer("x", RAD_BF16, 64, 4, 0);
        rad_op op = loose_op(f);
        attach_host_row(f, op, k_host_read, "live_split_prefill",
                        RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT);
        CHECK_OK(f.start());

        RadBatch b{};
        b.phase = RAD_PHASE_PREFILL;
        b.n_tok = 128; b.n_seq = 1; b.max_q_len = 128;
        CHECK_EQ(f.ctx.pass_key(&b), (uint64_t)0);
        b.phase = RAD_PHASE_MIXED;
        CHECK_EQ(f.ctx.pass_key(&b), (uint64_t)0);
        /* Decode, verify and draft passes stay recordable: their launches read the keyed
         * context bound, not the live maximum (issue_passes_only_proven_kv_host_summaries). */
        b.phase = RAD_PHASE_DECODE; b.n_spec = 1;
        CHECK(f.ctx.pass_key(&b) != 0);
        b.n_spec = 0; b.draft_pass = -1;
        CHECK(f.ctx.pass_key(&b) != 0);
        b.draft_pass = 0;
        CHECK(f.ctx.pass_key(&b) != 0);
    }
}

TEST(issue_passes_only_proven_kv_host_summaries) {
    Fixture f;
    rad_op op = f.add_op("rope", "M", { 8192 }, { k_pre }, { "prefill" }, nullptr, {});
    CHECK_OK(f.start());

    int32_t used_device[2] = { 896, 1152 }, used_host[2] = { 896, 1152 };
    int32_t positions_device[128]{}, positions_host[128]{};
    for (int i = 0; i < 128; ++i) positions_host[i] = 2048 + i;
    RadKVGroupBatch kv{};
    kv.group = 1;
    kv.seqused = used_device;
    kv.seqused_h = used_host;
    int32_t used_max[1] = { 1152 };
    f.batch.n_kv_groups = 1;
    f.batch.kv = &kv;
    f.batch.kv_used_max_h = used_max;
    f.batch.positions = positions_device;
    f.batch.positions_h = positions_host;

    auto issue = [&](const int32_t* ptr, int rows, int batch_seqs, int phase, int n_spec) -> int32_t {
        f.batch.phase = phase;
        f.batch.n_tok = 128;
        f.batch.n_seq = batch_seqs;
        f.batch.n_spec = n_spec;
        g_rec.clear();
        g_body = [&](Ctx& c) {
            const RadOperand arg[1] = { RAD_P_T2(ptr, RAD_I32, rows, 1) };
            (void)c.issue(op, arg, 1, RAD_N_BATCH);
        };
        const int status = f.ctx.run_step(&f.batch);
        g_body = nullptr;
        if (status < 0 || g_rec.size() != 1) return -999;
        return g_rec[0].kv_used_max_h;
    };

    CHECK_EQ(issue(used_device, 2, 2, RAD_PHASE_PREFILL, 0), 1152); // full group maximum
    CHECK_EQ(issue(used_device + 1, 1, 2, RAD_PHASE_PREFILL, 0), 1152); // exact sequence slice
    CHECK_EQ(issue(used_device, 1, 2, RAD_PHASE_PREFILL, 0), 896); // first sequence only
    CHECK_EQ(issue(used_device, 3, 2, RAD_PHASE_PREFILL, 0), -1); // out-of-range span
    CHECK_EQ(issue(used_device + 1, 1, 2, RAD_PHASE_MIXED, 0), 1152); // mixed prefill slice
    CHECK_EQ(issue(used_device, 2, 2, RAD_PHASE_PREFILL, 1), 1152); // exact speculative operand
    CHECK_EQ(issue(positions_device + 64, 1, 1, RAD_PHASE_PREFILL, 0), positions_host[64]);
    CHECK_EQ(issue(positions_device + 128, 1, 1, RAD_PHASE_PREFILL, 0), -1); // past step end
    CHECK_EQ(issue(positions_device + 64, 1, 1, RAD_PHASE_MIXED, 0), -1);
    CHECK_EQ(issue(positions_device + 64, 1, 1, RAD_PHASE_PREFILL, 1), -1);
    /* A plugin with no pass-key callback records its decode passes, so a launch there reads the
     * step's context bound plus its longest query, which the key holds, never the live maximum. */
    f.batch.max_ctx_len = 2048;
    f.batch.max_q_len = 2;
    CHECK_EQ(issue(used_device, 2, 2, RAD_PHASE_DECODE, 1), 2050);
    CHECK_EQ(issue(used_device + 1, 1, 2, RAD_PHASE_DECODE, 0), 2050);
    CHECK_EQ(issue(used_device, 3, 2, RAD_PHASE_DECODE, 1), -1);   // still nothing to bound
    CHECK_EQ(issue(used_device, 2, 2, RAD_PHASE_PREFILL, 0), 1152); // prefill keeps the exact one
}

/* Under an architecture's pass-key callback as without one, a decode, verify or draft launch reads
 * the step's keyed context bound, so those passes record; a prefill launch keeps the exact
 * maximum that the callback keys. */
TEST(an_arch_keyed_program_issues_decode_passes_at_the_keyed_bound) {
    Fixture f;
    rad_op op = f.add_op("rope", "M", { 8192 }, { k_pre }, { "prefill" }, nullptr, {});
    CHECK_OK(f.start(nullptr, false, false, test_prefill_geometry_key));

    int32_t used_device[2] = { 896, 1152 }, used_host[2] = { 896, 1152 };
    RadKVGroupBatch kv{};
    kv.group = 1;
    kv.seqused = used_device;
    kv.seqused_h = used_host;
    int32_t used_max[1] = { 1152 };
    f.batch.n_kv_groups = 1;
    f.batch.kv = &kv;
    f.batch.kv_used_max_h = used_max;
    f.batch.max_ctx_len = 2048;
    f.batch.max_q_len = 2;

    auto issue = [&](int phase, int n_spec, int draft_pass) -> int32_t {
        f.batch.phase = phase;
        f.batch.n_tok = 4;
        f.batch.n_seq = 2;
        f.batch.n_spec = n_spec;
        f.batch.draft_pass = draft_pass;
        g_rec.clear();
        g_body = [&](Ctx& c) {
            const RadOperand arg[1] = { RAD_P_T2(used_device, RAD_I32, 2, 1) };
            (void)c.issue(op, arg, 1, RAD_N_BATCH);
        };
        const int status = f.ctx.run_step(&f.batch);
        g_body = nullptr;
        if (status < 0 || g_rec.size() != 1) return -999;
        return g_rec[0].kv_used_max_h;
    };
    CHECK_EQ(issue(RAD_PHASE_DECODE, 0, 0), 2050);
    CHECK_EQ(issue(RAD_PHASE_DECODE, 1, 0), 2050);
    CHECK_EQ(issue(RAD_PHASE_DECODE, 0, 1), 2050);
    CHECK_EQ(issue(RAD_PHASE_PREFILL, 0, 0), 1152);
    CHECK_EQ(issue(RAD_PHASE_MIXED, 0, 0), 1152);
}

TEST(the_prefill_geometry_key_reuses_equal_grids_and_separates_changed_grids) {
    Fixture f;
    f.add_buffer("x", RAD_BF16, 64, 4, 0);
    rad_op op = loose_op(f);
    attach_host_row(f, op, k_host_read, "host_read");
    CHECK_OK(f.start(nullptr, false, false, test_prefill_geometry_key));
    /* The pass key follows the context's own WGP count (32 on the host backend and RDNA4, fewer
     * on a smaller card), so the expected splits are worked out for that count. */
    const int wgps = rad_ctx_wgp_count((RadCtx*)&f.ctx);
    auto split = [&](int used_ctx) {
        return rad_prefill_splits_law(192, 48, 128, 128, 1, 4, used_ctx, wgps);
    };

    RadKVGroupBatch kv{};
    kv.group = 3;
    RadBatch b{};
    b.phase = RAD_PHASE_PREFILL; b.n_tok = 128; b.n_seq = 1;
    b.max_q_len = 128; b.max_ctx_len = 4096; b.n_kv_groups = 1; b.kv = &kv;
    int32_t used[1] = {2304};
    b.kv_used_max_h = used;
    const int split_a = split(used[0]);
    const uint64_t ka = f.ctx.pass_key(&b);
    /* 2304 and 2305 are 48 and 49 tiles: one cap of 6, so the same split at any count. */
    used[0] = 2305;
    CHECK_EQ(split(used[0]), split_a);
    CHECK_EQ(f.ctx.pass_key(&b), ka);

    /* A depth whose split differs. The cap binds only below the count's own bound, so on a small
     * card that depth is shallower than 2304, not deeper; a card too small to split this grid at
     * all has none, and its key rightly ignores the depth. */
    int other = 0;
    for (int u = 48; u <= 4096 && !other; u += 48)
        if (split(u) != split_a) other = u;
    if (!other) SKIP("no depth changes this grid's split at this WGP count");
    used[0] = other;
    CHECK(f.ctx.pass_key(&b) != ka);

    /* The law's own values on the host backend's 32 WGPs. */
    if (wgps == 32) {
        CHECK_EQ(split_a, 6);
        CHECK_EQ(split(3072), 8);
        CHECK_EQ(((128 + 192 - 1) / 192) * split_a * 768, 4608);
        CHECK_EQ(((128 + 192 - 1) / 192) * split(3072) * 768, 6144);
    }
}

TEST(the_pass_key_changes_with_every_field_a_pass_depends_on) {
    Fixture f;
    f.add_buffer("x", RAD_BF16, 64, 4, 0);
    rad_op op = loose_op(f);
    attach_host_row(f, op, k_host_read, "host_read");
    f.P.scratch_bytes = 256;
    CHECK_OK(f.start());

    static int32_t arr[16][8];
    RadKVGroupBatch kv[2]{};
    RadBatch b{};
    auto fill = [&]() {
        std::memset(&b, 0, sizeof b);
        std::memset(kv, 0, sizeof kv);
        b.phase = RAD_PHASE_DECODE; b.step = 5; b.n_tok = 4; b.n_seq = 2; b.n_out = 2;
        b.max_q_len = 2; b.max_ctx_len = 1024;
        b.n_kv_groups = 2; b.kv = kv; b.n_spec = 1;
        b.n_seq_decode = 2; b.n_tok_decode = 4; b.max_q_len_decode = 2;
        int k = 0;
        b.token_ids = arr[k++]; b.positions = arr[k++]; b.cu_seqlens = arr[k++];
        b.seq_ids = arr[k++]; b.out_ids = arr[k++]; b.q_lens = arr[k++]; b.ctx_lens = arr[k++];
        b.num_accepted = arr[k++];
        for (int g = 0; g < 2; ++g) {
            kv[g].group = g; kv[g].slot_mapping = arr[k++]; kv[g].block_table = arr[k++];
            kv[g].block_table_pitch = 64; kv[g].seqused = arr[k++]; kv[g].state_index = arr[k++];
            kv[g].state_index_pitch = 1; kv[g].block_size = 16; kv[g].max_blocks = 64;
        }
    };
    fill();
    const uint64_t k0 = f.ctx.pass_key(&b);
    CHECK(k0 != 0);
    b.step = 6;
    CHECK_EQ(f.ctx.pass_key(&b), k0);                 /* the step number alone is not a dependency */

    int changed = 0, total = 0;
    auto expect_change = [&](const char* what, const std::function<void()>& mutate) {
        fill();
        mutate();
        ++total;
        const bool moved = f.ctx.pass_key(&b) != k0;
        changed += moved;
        if (!moved) std::fprintf(stderr, "    the pass key ignores %s\n", what);
    };
    static const int32_t other[4] = {};
    expect_change("phase", [&] { b.phase = RAD_PHASE_PREFILL; });
    expect_change("n_tok", [&] { b.n_tok = 5; });
    expect_change("n_seq", [&] { b.n_seq = 3; });
    expect_change("n_out", [&] { b.n_out = 3; });
    expect_change("max_q_len", [&] { b.max_q_len = 3; });
    expect_change("max_ctx_len", [&] { b.max_ctx_len = 2048; });
    expect_change("n_kv_groups", [&] { b.n_kv_groups = 1; });
    expect_change("n_spec", [&] { b.n_spec = 2; });
    expect_change("draft_pass", [&] { b.draft_pass = -1; });
    expect_change("n_checkpoints", [&] { b.n_checkpoints = 1; });
    expect_change("n_seq_decode", [&] { b.n_seq_decode = 1; });
    expect_change("n_tok_decode", [&] { b.n_tok_decode = 3; });
    expect_change("max_q_len_decode", [&] { b.max_q_len_decode = 3; });
    expect_change("max_q_len_prefill", [&] { b.max_q_len_prefill = 7; });
    expect_change("n_draft_out", [&] { b.n_draft_out = 1; });
    expect_change("n_ahead", [&] { b.n_ahead = 9; });
    expect_change("rope_mixed", [&] { b.rope_mixed = 1; });
    expect_change("rope_pos", [&] { b.rope_pos = other; });
    expect_change("token_ids", [&] { b.token_ids = other; });
    expect_change("positions", [&] { b.positions = other; });
    expect_change("cu_seqlens", [&] { b.cu_seqlens = other; });
    expect_change("seq_ids", [&] { b.seq_ids = other; });
    expect_change("out_ids", [&] { b.out_ids = other; });
    expect_change("q_lens", [&] { b.q_lens = other; });
    expect_change("ctx_lens", [&] { b.ctx_lens = other; });
    expect_change("num_accepted", [&] { b.num_accepted = other; });
    expect_change("spec_parent", [&] { b.spec_parent = other; });
    expect_change("checkpoint_tok", [&] { b.checkpoint_tok = other; });
    expect_change("checkpoint_slot", [&] { b.checkpoint_slot = other; });
    expect_change("draft_out_ids", [&] { b.draft_out_ids = other; });
    for (int g = 0; g < 2; ++g) {
        expect_change("kv.group", [&] { kv[g].group = 7; });
        expect_change("kv.slot_mapping", [&] { kv[g].slot_mapping = (int32_t*)other; });
        expect_change("kv.block_table", [&] { kv[g].block_table = (int32_t*)other; });
        expect_change("kv.block_table_pitch", [&] { kv[g].block_table_pitch = 128; });
        expect_change("kv.seqused", [&] { kv[g].seqused = (int32_t*)other; });
        expect_change("kv.state_index", [&] { kv[g].state_index = (int32_t*)other; });
        expect_change("kv.state_index_pitch", [&] { kv[g].state_index_pitch = 2; });
        expect_change("kv.block_size", [&] { kv[g].block_size = 32; });
        expect_change("kv.max_blocks", [&] { kv[g].max_blocks = 65; });
    }
    CHECK_EQ(changed, total);

    /* Runtime state the issue path reads: the op domains and a second lane. */
    fill();
    CHECK_OK(f.ctx.set_op_domain(op, RAD_DOMAIN_HOST));
    CHECK(f.ctx.pass_key(&b) != k0);
    const uint64_t k1 = f.ctx.pass_key(&b);
    CHECK_OK(f.ctx.lane_init());
    CHECK(f.ctx.pass_key(&b) != k1);

    /* Never recorded. */
    fill(); b.enc = 1;        CHECK_EQ(f.ctx.pass_key(&b), (uint64_t)0);
    fill(); b.gen = 1;        CHECK_EQ(f.ctx.pass_key(&b), (uint64_t)0);
    fill(); b.n_mm_rows = 3;  CHECK_EQ(f.ctx.pass_key(&b), (uint64_t)0);
}

/* The arena level is part of the key: a pass recorded at one level carries its buffers' addresses
 * and must not replay at another. */
TEST(the_pass_key_changes_with_the_arena_level) {
    Fixture f;
    f.P.arena_bytes = 8192;
    f.add_buffer("x", RAD_BF16, 64, 4, 0);
    CHECK_OK(f.start());
    std::vector<int64_t> off = { 0, 4096 };
    std::vector<RadBufDecl> decl(2);
    decl[1] = f.P.buffers[1].decl;
    decl[1].shape[0] = 16;
    REQUIRE_EQ(f.ctx.add_level(16, off, decl), 1);
    RadBatch b{};
    b.n_tok = 1; b.n_seq = 1;
    const uint64_t k0 = f.ctx.pass_key(&b);
    CHECK_OK(f.ctx.set_level(1));
    CHECK(f.ctx.pass_key(&b) != k0);
    CHECK_OK(f.ctx.set_level(0));
    CHECK_EQ(f.ctx.pass_key(&b), k0);
}

/* A streamed pass's key names the memory its view reads, not the address of the struct that
 * carries it, which rotates through the builder's Out slots: keyed on that, no streamed decode pass
 * would ever replay. Two views with the same bytes must agree, a view that hands a kernel different
 * memory must not, and on a card the same streamed pass twice must play. The host backend records
 * no tape, so only the key is checked there. */
TEST(a_streamed_pass_is_keyed_by_its_view_and_replays) {
    Fixture f;
    rad_buf x = f.add_buffer("x", RAD_BF16, 64, 4, 0);
    rad_op op = loose_op(f);
    CHECK_OK(f.start(nullptr, false, /*record=*/true));

    std::vector<int32_t> res(64, -1), sblk(64, -1), sst(128, 0), ctl(16, 0);
    std::vector<uint8_t> host(1024, 0);
    RadKVStream view{};
    view.host = host.data(); view.res = res.data(); view.slot_block = sblk.data();
    view.slot_state = sst.data(); view.ctl = ctl.data();
    view.block_bytes = 16; view.host_layer_stride = 1024; view.slots = 64;
    view.host_bytes = 2048;

    RadKVGroupBatch kg[1]{};
    f.batch.kv = kg;
    f.batch.n_kv_groups = 1;
    f.batch.phase = RAD_PHASE_DECODE;
    f.batch.n_tok = 1; f.batch.n_seq = 1;

    kg[0].stream = &view;
    const uint64_t k0 = f.ctx.pass_key(&f.batch);
    CHECK(k0 != 0);
    /* The Out slot moves; the bytes a kernel reads do not. */
    RadKVStream copy = view;
    kg[0].stream = &copy;
    CHECK_EQ(f.ctx.pass_key(&f.batch), k0);
    /* A different ring or a different map is a different pass. */
    copy.slots = view.slots + 1;
    CHECK(f.ctx.pass_key(&f.batch) != k0);
    copy = view;
    copy.res = res.data() + 1;
    CHECK(f.ctx.pass_key(&f.batch) != k0);

    kg[0].stream = &view;
    const auto body = [&](Ctx& c) {
        const RadOperand o[1] = { RAD_B(x) };
        CHECK_OK(c.issue(op, o, 1, RAD_N_BATCH));
    };
    /* First sighting records, the second is the audit every recording gets before its first play,
     * the third is the play. A key that moved each step would never get past the first. */
    /* The first pass settles the runtime state the key also names (the host-touch and scratch
     * flags a pass leaves behind), then: one sighting records, the next is the audit every
     * recording gets before its first play, the third is the play. A key that moved with the view
     * slot would never get past the first. */
    for (int i = 0; i < 4; ++i) CHECK_OK(f.step(1, i, body));
    if (f.ctx.records_passes()) {
        const Ctx::PassCounts pc = f.ctx.pass_counts();
        CHECK(pc.recorded > 0);
        CHECK(pc.audited > 0);
        CHECK(pc.played > 0);              /* the streamed pass replayed, not reissued */
    }
}

/* ================================================================== the op oracle */
namespace {
std::string radiance_home() {
    const char* h = std::getenv("RADIANCE_HOME");
    return h ? h : "";
}

/* y = a + b, and the same plus one: a right kernel and a wrong one, f32 [M, 8]. */
template <int Bias>
int k_add_f32(const RadArgs* a, RadStream s) {
    const float* x = (const float*)a->t[0].data;
    const float* y = (const float*)a->t[1].data;
    float* o = (float*)a->t[2].data;
    for (int64_t i = 0; i < a->t[2].shape[0] * 8; ++i) o[i] = x[i] + y[i] + (float)Bias;
    return record(Bias ? "add_wrong" : "add_right", a, s);
}
/* Right, but leaves its result on the lane's stream behind a chain of copies. */
int k_add_late(const RadArgs* a, RadStream s) {
    static float* tmp = (float*)rad_dev_alloc(64 * sizeof(float), RAD_MEM_HOST_PINNED);
    const float* x = (const float*)a->t[0].data;
    const float* y = (const float*)a->t[1].data;
    for (int64_t i = 0; i < a->t[2].shape[0] * 8; ++i) tmp[i] = x[i] + y[i];
    for (int i = 0; i < 16; ++i) rad_memcpy_async(g_ord_big, g_ord_src, kOrdBytes, s);
    rad_memcpy_async(a->t[2].data, tmp, a->t[2].shape[0] * 8 * (int64_t)sizeof(float), s);
    return record("add_late", a, s);
}
/* Not a function of its inputs: adds how many times it has run. */
int k_add_counter(const RadArgs* a, RadStream s) {
    static int calls = 0;
    ++calls;
    const float* x = (const float*)a->t[0].data;
    const float* y = (const float*)a->t[1].data;
    float* o = (float*)a->t[2].data;
    for (int64_t i = 0; i < a->t[2].shape[0] * 8; ++i) o[i] = x[i] + y[i] + (float)calls;
    return record("add_counter", a, s);
}

struct OracleRun {
    std::string log;
    int status = RAD_OK;
};

/* One issue of `add` over f32 [4, 8] with the oracle (or repeat mode) armed through `env`, the
 * device row `dev` (null for none) and a host row `host` from a library that is not the
 * reference. `lane` issues it on that lane. */
OracleRun oracle_run(rad::Registry* reg, const char* env, RadLaunchFn dev, RadLaunchFn host,
                     int lane = 0, const char* name = "add", bool cvec_slots = false) {
    OracleRun out;
    Fixture f;
    f.registry = reg;
    f.P.cvec_slots = cvec_slots;
    rad_buf a = f.add_buffer("a", RAD_F32, 4, 8, 0);
    rad_buf b = f.add_buffer("b", RAD_F32, 4, 8, 256);
    rad_buf y = f.add_buffer("y", RAD_F32, 4, 8, 512);
    f.P.arena_bytes = 1024;
    rad_op op = f.add_op(name, "M", { 8192 }, { dev }, { "add_device" }, nullptr, {});
    rad::OpInfo& oi = f.P.ops[op];
    oi.base = rad::Geometry();
    oi.base.set_i("n", 8);
    oi.base.set_s("dtype", "f32");
    if (reg) oi.schema = reg->schema(name);
    if (dev) {
        rad::Resolved& r = oi.bands[0].dom[RAD_DOMAIN_DEVICE];
        r.geom = oi.base;
        r.geom.set_i("M", 8192);
    }
    if (host) {
        f.infos.push_back(RadKernelInfo{});
        RadKernelInfo& ki = f.infos.back();
        ki.name = "add_host_wrong"; ki.op = "add"; ki.family = "test";
        ki.domain = RAD_DOMAIN_HOST; ki.launch = host;
        f.rows.push_back(rad::KernelRow{});
        rad::KernelRow& kr = f.rows.back();
        kr.info = &ki;
        kr.plugin = "hostlib";                          /* not a reference library */
        rad::Resolved& r = oi.bands[0].dom[RAD_DOMAIN_HOST];
        r.row = &kr;
        r.geom = oi.base;
        r.geom.set_i("M", 8192);
        oi.bands[0].miss[RAD_DOMAIN_HOST].clear();
    }
    const char* var = std::strchr(env, '=');
    const std::string key(env, (size_t)(var - env));
    setenv(key.c_str(), var + 1, 1);
    out.log = stderr_of([&] {
        out.status = f.start();
        if (out.status < 0) return;
        float* pa = (float*)f.ctx.buf_ptr(a);
        float* pb = (float*)f.ctx.buf_ptr(b);
        /* The output starts at a value no kernel here writes: the arena is fresh heap memory, and
         * leftover bytes that equal the first launch's result (a freed arena of an earlier run
         * holds exactly that) make repeat mode see an output that never changed. */
        float* py = (float*)f.ctx.buf_ptr(y);
        for (int i = 0; i < 32; ++i) { pa[i] = (float)i; pb[i] = 0.5f * (float)i; py[i] = -1.0f; }
        out.status = f.step(4, 0, [&](Ctx& c) {
            CHECK_OK(c.set_lane(lane));
            const RadOperand o[3] = { RAD_B(a), RAD_B(b), RAD_B(y) };
            CHECK_OK(c.issue(op, o, 3, RAD_N_BATCH));
            CHECK_OK(c.set_lane(0));
        });
        CHECK_OK(rad_stream_sync(f.ctx.stream()));
        f.ctx.shutdown();
    });
    unsetenv(key.c_str());
    return out;
}

/* The fake kernels below compute on the host, reading and writing the arena in place, which only
 * the host backend allows. The oracle's comparison does not depend on the backend. */
const char* const kOracleHostOnly =
    "the fake kernels compute on the host over the arena, which a card's arena is not";

struct RefLib {
    rad::Registry reg;
    bool ok = false;
    RefLib() { ok = !radiance_home().empty() &&
                    reg.load_plugin(radiance_home() + "/kernels/libref.so", 0) >= 0 &&
                    reg.schema("add") != nullptr; }
};
}  /* namespace */

/* The oracle checks a kernel against the reference library, not against whichever host library
 * won the band. Here the only host row is another library's and wrong (it adds one); the oracle
 * must report it, where comparing the issued row with the band's host row compares it with
 * itself and agrees. */
TEST(the_op_oracle_checks_against_the_reference_library_not_the_bands_host_row) {
    RefLib ref;
    if (!rad::device_is_host()) SKIP("%s", kOracleHostOnly);
    if (!ref.ok) ARTIFACT_MISSING(radiance_home() + "/kernels/libref.so");
    const OracleRun r = oracle_run(&ref.reg, "RADIANCE_OP_ORACLE=add", nullptr, k_add_f32<1>);
    CHECK_OK(r.status);
    CHECK(has(r.log, "oracle #"));
    CHECK(has(r.log, "op 'add' MISMATCH"));
    CHECK(has(r.log, "opd2"));
    CHECK(has(r.log, "host ref_add"));
    if (!has(r.log, "MISMATCH")) std::fprintf(stderr, "%s", r.log.c_str());
}

/* A device kernel that agrees with the reference is reported as agreeing, one that does not as a
 * mismatch naming the op and the operand; an oracle that cannot tell them apart reports
 * "agrees" for everything. */
TEST(the_op_oracle_tells_a_right_device_kernel_from_a_wrong_one) {
    RefLib ref;
    if (!rad::device_is_host()) SKIP("%s", kOracleHostOnly);
    if (!ref.ok) ARTIFACT_MISSING(radiance_home() + "/kernels/libref.so");
    const OracleRun good = oracle_run(&ref.reg, "RADIANCE_OP_ORACLE=add", k_add_f32<0>, nullptr);
    CHECK_OK(good.status);
    CHECK(has(good.log, "op 'add' agrees"));
    CHECK(!has(good.log, "MISMATCH"));
    const OracleRun bad = oracle_run(&ref.reg, "RADIANCE_OP_ORACLE=add", k_add_f32<1>, nullptr);
    CHECK(has(bad.log, "op 'add' MISMATCH"));
    CHECK(has(bad.log, "opd2"));
    /* Not armed for this op: nothing is checked. */
    const OracleRun off = oracle_run(&ref.reg, "RADIANCE_OP_ORACLE=mul", k_add_f32<1>, nullptr);
    CHECK(!has(off.log, "oracle #"));
}

/* A kernel issued on the second lane is read back after it has run: the snapshot drains that
 * lane, so a right kernel whose write is still queued is not reported as wrong. */
TEST(the_op_oracle_reads_a_second_lanes_output_after_its_kernel) {
    RefLib ref;
    if (!rad::device_is_host()) SKIP("%s", kOracleHostOnly);
    if (!ref.ok) ARTIFACT_MISSING(radiance_home() + "/kernels/libref.so");
    ord_setup();
    const OracleRun r = oracle_run(&ref.reg, "RADIANCE_OP_ORACLE=add", k_add_late, nullptr, 1);
    CHECK_OK(r.status);
    CHECK(has(r.log, "op 'add' agrees"));
}

/* Repeat mode runs the device kernel twice on the same bytes and flags one whose output depends
 * on anything but its inputs; a kernel that is a function of its inputs passes. */
TEST(repeat_mode_flags_a_kernel_that_is_not_a_function_of_its_inputs) {
    if (!rad::device_is_host()) SKIP("%s", kOracleHostOnly);
    const OracleRun bad = oracle_run(nullptr, "RADIANCE_OP_REPEAT=add", k_add_counter, nullptr);
    CHECK_OK(bad.status);
    CHECK(has(bad.log, "op 'add' (kernel add_device) is not a function of its inputs"));
    CHECK(has(bad.log, "opd2"));
    const OracleRun good = oracle_run(nullptr, "RADIANCE_OP_REPEAT=add", k_add_f32<0>, nullptr);
    CHECK_OK(good.status);
    CHECK(!has(good.log, "repeat #"));
    CHECK(has(good.log, "1 issue(s) run twice, 0 of them answered differently"));
}

/* With control-vector slots hc_project's switch reaches past its `v` operand, so the oracle,
 * which hands the reference kernel a copy of the declared operands, leaves the op alone. Other
 * ops, a deployment without slots, and repeat mode are as before. */
TEST(the_op_oracle_leaves_hc_project_alone_with_control_vector_slots) {
    if (!rad::device_is_host()) SKIP("%s", kOracleHostOnly);
    const char* kSkip = "NOT CHECKED with --control-vector-slots";
    const char* kEnv = "RADIANCE_OP_ORACLE=hc_project";
    const OracleRun slots = oracle_run(nullptr, kEnv, k_add_f32<0>, nullptr, 0, "hc_project", true);
    CHECK_OK(slots.status);
    CHECK(has(slots.log, kSkip));
    CHECK(!has(slots.log, "oracle #"));
    const OracleRun plain = oracle_run(nullptr, kEnv, k_add_f32<0>, nullptr, 0, "hc_project");
    CHECK_OK(plain.status);
    CHECK(!has(plain.log, kSkip));
    const OracleRun other = oracle_run(nullptr, "RADIANCE_OP_ORACLE=add", k_add_f32<0>, nullptr, 0,
                                       "add", true);
    CHECK(!has(other.log, kSkip));
    const OracleRun twice = oracle_run(nullptr, "RADIANCE_OP_REPEAT=hc_project", k_add_f32<0>,
                                       nullptr, 0, "hc_project", true);
    CHECK_OK(twice.status);
    CHECK(has(twice.log, "1 issue(s) run twice"));
}

/* ================================================================== row read-ahead
 * A host gather from a table on the mapped tier (--ngram-placement disk) has every page its rows
 * cover asked for before its kernel runs (runtime/rowprefetch.h), so the kernel's faults wait on
 * reads in flight together instead of issuing them one at a time. */
namespace {

/* The pages a set of emitted runs covers, as page indices from `base`. */
std::vector<int64_t> run_pages(const std::vector<rad::PageRun>& runs, uintptr_t base, int64_t pg) {
    std::vector<int64_t> v;
    for (const rad::PageRun& r : runs)
        for (uintptr_t a = r.first; a < r.second; a += (uintptr_t)pg) v.push_back((int64_t)((a - base) / pg));
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
    return v;
}

}  /* namespace */

/* The arithmetic alone: each row's pages in every table, ids outside [0, rows) after the offset
 * skipped, duplicates and neighbours merged into one sorted run, strided ids read through their
 * strides, and an id dtype it cannot read refused rather than guessed. */
TEST(row_read_ahead_covers_each_rows_pages_and_nothing_else) {
    const int64_t pg = 4096;
    alignas(4096) static uint8_t tabs[12 * 4096];
    uint8_t* const a_tab = tabs;              /* 8 pages */
    uint8_t* const b_tab = tabs + 10 * 4096;  /* after it, so the runs sort A then B */
    RadTensor t[3]{};
    t[1].data = a_tab;
    t[2].data = b_tab;
    rad::RowPrefetch rp;
    rp.n = 2;
    rp.opd[0] = 1; rp.row_bytes[0] = 1000;   /* rows straddle pages */
    rp.opd[1] = 2; rp.row_bytes[1] = 16;
    rp.rows = 30;
    rp.voff = 10;
    /* ids - 10: 0, 1, 3, -1 (skipped), 30 (skipped), 4, 0 again, 27 */
    int32_t ids[8] = { 10, 11, 13, 9, 40, 14, 10, 37 };
    RadTensor it{};
    it.data = ids; it.dtype = RAD_I32; it.rank = 1; it.shape[0] = 8; it.stride[0] = 1;
    rad::RowPrefetchScratch s;
    s.reserve(64);
    std::vector<rad::PageRun> got;
    const int64_t pages = rad::row_page_runs(rp, it, 8, t, pg, &s,
                                             [&](const rad::PageRun& r) { got.push_back(r); });
    /* table A: rows 0,1,3 in page 0, row 4 [4000, 5000) pages 0-1, row 27 [27000, 28000) page 6;
     * table B: rows 0..27 at 16 B, all page 0. */
    CHECK_EQ(pages, (int64_t)4);
    REQUIRE_EQ(got.size(), (size_t)3);
    CHECK(got[0].first == (uintptr_t)a_tab && got[0].second == (uintptr_t)a_tab + 2 * pg);
    CHECK(got[1].first == (uintptr_t)a_tab + 6 * pg && got[1].second == (uintptr_t)a_tab + 7 * pg);
    CHECK(got[2].first == (uintptr_t)b_tab && got[2].second == (uintptr_t)b_tab + pg);
    for (size_t i = 1; i < got.size(); ++i) CHECK(got[i - 1].second < got[i].first);

    /* A scratch of two flushes as it fills; the pages covered are the same. */
    rad::RowPrefetchScratch small;
    small.reserve(2);
    std::vector<rad::PageRun> got2;
    CHECK(rad::row_page_runs(rp, it, 8, t, pg, &small,
                             [&](const rad::PageRun& r) { got2.push_back(r); }) >= 4);
    CHECK(run_pages(got2, (uintptr_t)a_tab, pg) == run_pages(got, (uintptr_t)a_tab, pg));

    /* [2, 3] ids at a row pitch of 4 (padded), as int64: rows 0,1,3 and 4,0,27. */
    int64_t ids2[8] = { 10, 11, 13, -99, 14, 10, 37, -99 };
    RadTensor i2{};
    i2.data = ids2; i2.dtype = RAD_I64; i2.rank = 2;
    i2.shape[0] = 2; i2.shape[1] = 3; i2.stride[0] = 4; i2.stride[1] = 1;
    std::vector<rad::PageRun> got3;
    CHECK_EQ(rad::row_page_runs(rp, i2, 6, t, pg, &s, [&](const rad::PageRun& r) { got3.push_back(r); }),
             (int64_t)4);
    CHECK(got3 == got);

    /* Fewer ids than the tensor holds: only the first m count. */
    std::vector<rad::PageRun> got4;
    CHECK_EQ(rad::row_page_runs(rp, it, 3, t, pg, &s, [&](const rad::PageRun& r) { got4.push_back(r); }),
             (int64_t)2);

    /* Float ids: refused, nothing emitted. */
    float fids[2] = { 10.f, 11.f };
    RadTensor ft{};
    ft.data = fids; ft.dtype = RAD_F32; ft.rank = 1; ft.shape[0] = 2; ft.stride[0] = 1;
    int emitted = 0;
    CHECK_EQ(rad::row_page_runs(rp, ft, 2, t, pg, &s, [&](const rad::PageRun&) { ++emitted; }), (int64_t)-1);
    CHECK_EQ(emitted, 0);
    CHECK(rad::row_gather_op("embed_lookup_planes") && rad::row_gather_op("embed_lookup_q") &&
          rad::row_gather_op("embed_lookup") && rad::row_gather_op("embed_lookup_ggml"));
    CHECK(!rad::row_gather_op("gemm_nt") && !rad::row_gather_op("gather_rows"));
}

/* A synchronous Engram gather may see a frequent n-gram again long after its page
 * runs have been flushed. Remembering its id must neither drop a different row on a
 * collision nor suppress any hints on the next call. */
TEST(row_read_ahead_deduplicates_ids_across_flushes_within_one_gather) {
    constexpr int64_t pg = 4096;
    alignas(4096) static uint8_t tabs[192 * pg];
    RadTensor t[2]{};
    t[0].data = tabs;
    t[1].data = tabs + 128 * pg;
    rad::RowPrefetch rp;
    rp.n = 2;
    rp.opd[0] = 0; rp.row_bytes[0] = 16;
    rp.opd[1] = 1; rp.row_bytes[1] = 8;
    rp.rows = 32768;
    rp.voff = 7;
    rad::RowPrefetchScratch plain, recent;
    plain.reserve(4);
    recent.reserve(4, true);
    auto walk = [&](rad::RowPrefetchScratch& s, std::vector<int32_t>& ids, int64_t* pages) {
        RadTensor it{};
        it.data = ids.data(); it.dtype = RAD_I32; it.rank = 1;
        it.shape[0] = (int64_t)ids.size(); it.stride[0] = 1;
        std::vector<rad::PageRun> runs;
        *pages = rad::row_page_runs(rp, it, it.shape[0], t, pg, &s,
                                    [&](const rad::PageRun& r) { runs.push_back(r); });
        return run_pages(runs, (uintptr_t)tabs, pg);
    };
    std::vector<int32_t> repeated;
    for (int i = 0; i < 3; ++i)
        for (int id : { 7, 1031, 2055, 3079, 6, 32775 }) repeated.push_back(id);
    int64_t pages = 0;
    const auto wanted = walk(plain, repeated, &pages);
    CHECK_EQ(pages, (int64_t)24);
    for (int pass = 0; pass < 2; ++pass) {
        CHECK(walk(recent, repeated, &pages) == wanted);
        CHECK_EQ(pages, (int64_t)8);
    }
    /* Rows 0 and 10946 hash to the same slot. Their pages on both planes are distinct. */
    std::vector<int32_t> collisions = { 7, 10953, 7, 10953 };
    const auto both = walk(plain, collisions, &pages);
    REQUIRE_EQ(both.size(), (size_t)4);
    CHECK(walk(recent, collisions, &pages) == both);

    /* More distinct rows than slots, scattered over both table planes. */
    std::vector<int32_t> shuffled;
    for (int i = 0; i < 32768; ++i) shuffled.push_back(7 + ((i * 3571) % 32768));
    CHECK_EQ(walk(recent, shuffled, &pages).size(), (size_t)192);
}

namespace {

/* A table file whose pages are out of the page cache, mapped read-only like the container. */
struct ColdTable {
    int      fd = -1;
    uint8_t* base = nullptr;
    int64_t  bytes = 0;
    bool     cold = false;
    ColdTable(const std::string& path, int64_t n) : bytes(n) {
        fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
        if (fd < 0) return;
        /* Incompressible bytes: a compressing filesystem (btrfs) fills the page cache with a
         * whole compressed extent's pages when it reads one, which is not a read ahead. */
        std::vector<uint8_t> buf((size_t)n);
        uint64_t x = 0x9E3779B97F4A7C15ull;
        for (int64_t i = 0; i < n; ++i) {
            x ^= x << 13; x ^= x >> 7; x ^= x << 17;
            buf[(size_t)i] = (uint8_t)(x >> 24);
        }
        if (::write(fd, buf.data(), (size_t)n) != (ssize_t)n) return;
        ::fsync(fd);
        ::posix_fadvise(fd, 0, n, POSIX_FADV_DONTNEED);
        void* m = ::mmap(nullptr, (size_t)n, PROT_READ, MAP_PRIVATE, fd, 0);
        if (m == MAP_FAILED) return;
        base = (uint8_t*)m;
        ::posix_madvise(base, (size_t)n, POSIX_MADV_RANDOM);
        cold = resident_pages(0, n) == 0;
    }
    ~ColdTable() {
        if (base) ::munmap(base, (size_t)bytes);
        if (fd >= 0) ::close(fd);
    }
    int64_t resident_pages(int64_t off, int64_t len) const {
        const int64_t pg = rad::row_prefetch_page();
        const int64_t a = off / pg * pg, n = (off + len + pg - 1) / pg - off / pg;
        std::vector<unsigned char> v((size_t)n);
        if (::mincore(base + a, (size_t)(n * pg), v.data()) != 0) return -1;
        int64_t r = 0;
        for (unsigned char c : v) r += c & 1;
        return r;
    }
};

const ColdTable* g_cold = nullptr;
int64_t g_cold_rb = 0, g_cold_rows = 0;
int64_t g_cold_n = 4;            /* ids the probe kernel reads */
double  g_cold_wait_ms = 0;      /* how long the probe kernel waits for its rows */
bool    g_cold_rows_in = false;  /* every row it was asked for came in */
int64_t g_cold_other = -1;       /* resident pages of a row nobody asked for */
int64_t g_cold_other_row = 900;

/* A gather that reads nothing itself: it waits, up to g_cold_wait_ms, for the pages of the rows
 * its ids name to arrive in the page cache. Only a read ahead can bring them. */
int k_cold_gather(const RadArgs* a, RadStream) {
    const int32_t* ids = (const int32_t*)a->t[0].data;
    const auto t0 = std::chrono::steady_clock::now();
    const int64_t pg = rad::row_prefetch_page();
    const int64_t np = (g_cold_rows * g_cold_rb + pg - 1) / pg;
    std::vector<unsigned char> v((size_t)np);
    g_cold_rows_in = false;
    for (;;) {
        /* One mincore over the table, then the named rows' pages from it. */
        bool all = ::mincore(g_cold->base, (size_t)(np * pg), v.data()) == 0;
        for (int64_t i = 0; all && i < g_cold_n; ++i) {
            if (ids[i] < 0 || ids[i] >= g_cold_rows) continue;
            const int64_t a0 = ids[i] * g_cold_rb / pg, a1 = (ids[i] * g_cold_rb + g_cold_rb - 1) / pg;
            for (int64_t p = a0; p <= a1; ++p)
                if (!(v[(size_t)p] & 1)) all = false;
        }
        if (all) { g_cold_rows_in = true; break; }
        if (std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() >
            g_cold_wait_ms)
            break;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    g_cold_other = g_cold->resident_pages(g_cold_other_row * g_cold_rb, g_cold_rb);
    return RAD_OK;
}

/* One step issuing an embed_lookup_q over a mapped table of `rows` x `rb` from `ct`, with the
 * ids `ids` (n of them). Returns the Ctx's read-ahead counters. */
struct ColdRun { int status = RAD_OK; int64_t calls = 0, pages = 0, beside = 0; bool busy_after = false; };
ColdRun cold_run(const ColdTable& ct, int64_t rows, int64_t rb, const int32_t* ids, int64_t n,
                 double wait_ms, bool fetches_rows = false, bool row_prefetch = true) {
    ColdRun out;
    g_cold = &ct;
    g_cold_rb = rb;
    g_cold_rows = rows;
    g_cold_n = n;
    g_cold_wait_ms = wait_ms;
    Fixture f;
    rad_buf ib = f.add_buffer("ids", RAD_I32, n, 1, 0);
    f.P.buffers[ib].decl.domain = RAD_DOMAIN_HOST;
    rad_buf xb = f.add_buffer("x", RAD_BF16, n, 8, 256);
    rad_weight w = f.add_weight("ngram.weight", RAD_U8, rows, rb, ct.base);
    rad::WeightInfo& wi = f.P.weights[w];
    wi.tier = rad::Tier::Mapped;
    wi.site = rad::Site::Host;
    wi.logical_bytes = wi.stored_bytes = rows * rb;
    wi.stored_dtype = RAD_U8;
    wi.stored_rank = 2;
    wi.stored_shape[0] = rows;
    wi.stored_shape[1] = rb;
    rad_op op = f.add_op("embed_lookup_q", "M", { 8192 }, { nullptr }, { nullptr }, nullptr, { w });
    f.P.ops[op].base.set_i("n_vocab", rows);
    attach_host_row(f, op, k_cold_gather, "cold_gather");
    f.rows.back().fetches_rows = fetches_rows;   /* rad_kernel_fetches_rows */
    for (rad::Band& band : f.P.ops[op].bands) band.dom[RAD_DOMAIN_HOST].geom.set_i("n_vocab", rows);
    f.row_prefetch = row_prefetch;
    out.status = f.start();
    if (out.status < 0) return out;
    if (f.ctx.set_op_domain(op, RAD_DOMAIN_HOST) != RAD_OK) { out.status = RAD_E_STATE; return out; }
    std::memcpy(f.ctx.buf_ptr(ib), ids, (size_t)n * sizeof(int32_t));
    out.status = f.step(n, 0, [&](Ctx& c) {
        const RadOperand o[3] = { RAD_B(ib), RAD_W(w), RAD_B(xb) };
        CHECK_OK(c.issue(op, o, 3, RAD_N_BATCH));
    });
    out.busy_after = f.ctx.row_prefetch_busy();
    out.calls = f.ctx.row_prefetch_calls();
    out.pages = f.ctx.row_prefetch_pages();
    out.beside = f.ctx.row_prefetch_beside_calls();
    rad_stream_sync(f.ctx.stream());
    f.ctx.shutdown();
    return out;
}

}  /* namespace */

/* Through the issue path: a host gather (embed_lookup_q) over a weight on the mapped tier has its
 * rows' pages asked for before its kernel, so they arrive without the kernel touching them; a row
 * it does not name stays out, and an id past the table is skipped. --row-prefetch off
 * (CtxDesc::row_prefetch) turns it off. */
TEST(a_host_gather_from_the_mapped_tier_reads_its_rows_ahead_of_its_kernel) {
    if (!rad::device_is_host()) SKIP("the probe kernel runs on the host backend's host domain");
    const int64_t rows = 1024, rb = 1000;   /* 250 pages; rows straddle pages */
    const int32_t ids[4] = { 3, 200, 201, 4000 };   /* 4000: past the table, skipped */
    g_cold_other_row = 900;
    {
        ColdTable ct(radtest::tmp_path("rowpf-a.bin"), rows * rb);
        if (!ct.base) SKIP("could not write and map a table under %s", radtest::tmpdir().c_str());
        if (!ct.cold) SKIP("this filesystem keeps a file's pages cached after POSIX_FADV_DONTNEED "
                           "(tmpfs?), so a read ahead cannot be told from none");
        const ColdRun r = cold_run(ct, rows, rb, ids, 4, 3000.0);
        CHECK_OK(r.status);
        CHECK_EQ(r.calls, (int64_t)1);
        CHECK_EQ(r.beside, (int64_t)0);   /* 4 ids: in front of the kernel */
        /* row 3: [3000, 4000) page 0; rows 200-201: [200000, 202000) pages 48-49 */
        CHECK_EQ(r.pages, (int64_t)3);
        CHECK(g_cold_rows_in);
        CHECK_EQ(g_cold_other, (int64_t)0);   /* row 900, page 219: nobody asked */
    }
    {
        ColdTable ct(radtest::tmp_path("rowpf-b.bin"), rows * rb);
        if (!ct.base) SKIP("could not write and map a table under %s", radtest::tmpdir().c_str());
        if (!ct.cold) SKIP("this filesystem keeps a file's pages cached after POSIX_FADV_DONTNEED "
                           "(tmpfs?), so a read ahead cannot be told from none");
        const ColdRun r = cold_run(ct, rows, rb, ids, 4, 50.0, false, false);
        CHECK_OK(r.status);
        CHECK_EQ(r.calls, (int64_t)0);
        CHECK(!g_cold_rows_in);
    }
    {
        /* A kernel that fetches its rows itself (rad_kernel_fetches_rows) is left alone. */
        ColdTable ct(radtest::tmp_path("rowpf-c.bin"), rows * rb);
        if (!ct.base) SKIP("could not write and map a table under %s", radtest::tmpdir().c_str());
        if (!ct.cold) SKIP("this filesystem keeps a file's pages cached after POSIX_FADV_DONTNEED "
                           "(tmpfs?), so a read ahead cannot be told from none");
        const ColdRun r = cold_run(ct, rows, rb, ids, 4, 50.0, true);
        CHECK_OK(r.status);
        CHECK_EQ(r.calls, (int64_t)0);
        CHECK(!g_cold_rows_in);
    }
}

/* A read-ahead longer than kRowAheadInline (a prefill chunk's gather) samples its rows' residency:
 * cold, it runs in front of the kernel as a short one does (the rows arrive without the kernel
 * touching them, a row nobody named stays out); warm, it runs beside the kernel, and when the
 * kernel returns before the helper is through, the helper has stopped by the time the issue
 * returns (it reads the ids, which the next step rewrites). One sampled page out sends it in front
 * again. */
TEST(a_long_host_gather_reads_its_rows_ahead_beside_its_kernel_when_they_are_resident) {
    if (!rad::device_is_host()) SKIP("the probe kernel runs on the host backend's host domain");
    const int64_t rows = 8192, rb = 4096;   /* a page a row, 32 MiB */
    std::vector<int32_t> ids(6000);         /* the op's band ends at 8192 rows */
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = (int32_t)(i * 4 % 8000 + i * 4 / 8000);
    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    const int64_t n = (int64_t)ids.size();
    REQUIRE(n > rad::kRowAheadInline);
    g_cold_other_row = 8100;   /* past every named row (ids < 8000 + 3) */
    auto warm = [&](const ColdTable& ct) {
        volatile uint8_t s = 0;
        for (int64_t p = 0; p < rows * rb; p += 4096) s = s + ct.base[p];
        (void)s;
    };
    {
        ColdTable ct(radtest::tmp_path("rowpf-d.bin"), rows * rb);
        if (!ct.base) SKIP("could not write and map a table under %s", radtest::tmpdir().c_str());
        if (!ct.cold) SKIP("this filesystem keeps a file's pages cached after POSIX_FADV_DONTNEED "
                           "(tmpfs?), so a read ahead cannot be told from none");
        const ColdRun r = cold_run(ct, rows, rb, ids.data(), n, 20000.0);
        CHECK_OK(r.status);
        CHECK_EQ(r.calls, (int64_t)1);
        CHECK_EQ(r.beside, (int64_t)0);   /* cold: in front */
        CHECK(g_cold_rows_in);
        CHECK_EQ(r.pages, n);
        CHECK_EQ(g_cold_other, (int64_t)0);
    }
    {
        /* Warm, and the kernel returns at once: beside, and stopped and idle at the return. The
         * cold-file prerequisite is the filesystem's, not the read ahead's: a filesystem that keeps
         * a just-written file cached (a container build's overlay, tmpfs) cannot tell warm from
         * cold, so this case skips there as the one above it does. */
        ColdTable ct(radtest::tmp_path("rowpf-e.bin"), rows * rb);
        if (!ct.base) SKIP("could not write and map a table under %s", radtest::tmpdir().c_str());
        if (!ct.cold) SKIP("this filesystem keeps a file's pages cached after POSIX_FADV_DONTNEED "
                           "(tmpfs?), so a read ahead cannot be told from none");
        warm(ct);
        const ColdRun r = cold_run(ct, rows, rb, ids.data(), n, 0.0);
        CHECK_OK(r.status);
        CHECK_EQ(r.calls, (int64_t)1);
        CHECK_EQ(r.beside, (int64_t)1);
        CHECK(g_cold_rows_in);
        CHECK(!r.busy_after);
        CHECK(r.pages <= n);
    }
    {
        /* The sample itself: every sampled row in -> true; the first sampled row's page out
         * -> false; a cold table -> false. */
        ColdTable ct(radtest::tmp_path("rowpf-f.bin"), rows * rb);
        if (!ct.base) SKIP("could not write and map a table under %s", radtest::tmpdir().c_str());
        if (!ct.cold) SKIP("this filesystem keeps a file's pages cached after POSIX_FADV_DONTNEED "
                           "(tmpfs?), so a read ahead cannot be told from none");
        RadTensor t[2]{};
        t[0].data = ids.data(); t[0].dtype = RAD_I32; t[0].rank = 1; t[0].shape[0] = n; t[0].stride[0] = 1;
        t[1].data = ct.base;
        rad::RowPrefetch rp;
        rp.n = 1; rp.opd[0] = 1; rp.row_bytes[0] = rb; rp.rows = rows;
        CHECK(!rad::row_pages_resident(rp, t[0], n, t));
        warm(ct);
        CHECK(rad::row_pages_resident(rp, t[0], n, t));
        const int64_t first = ids[(size_t)(n / (2 * rad::kRowAheadSample))];
        ::madvise(ct.base + first * rb, 4096, MADV_DONTNEED);
        ::posix_fadvise(ct.fd, first * rb, 4096, POSIX_FADV_DONTNEED);
        CHECK(!rad::row_pages_resident(rp, t[0], n, t));
    }
}

/* libavx's embed_lookup_q reads a file-backed table itself (direct reads, its own row cache) and
 * says so; its plain embed_lookup reads through the mapping and does not. */
TEST(the_loader_reads_which_kernels_fetch_their_own_rows) {
    rad::Registry reg;
    const std::string lib = radiance_home() + "/kernels/libavx.so";
    if (radiance_home().empty() || reg.load_plugin(lib, 0) < 0) ARTIFACT_MISSING(lib);
    int q = 0, plain = 0;
    for (const rad::KernelRow& r : reg.rows()) {
        if (r.plugin != "libavx" && r.plugin.find("avx") == std::string::npos) continue;
        if (std::string(r.info->op) == "embed_lookup_q") { ++q; CHECK(r.fetches_rows); }
        if (std::string(r.info->op) == "embed_lookup") { ++plain; CHECK(!r.fetches_rows); }
    }
    CHECK(q > 0);
    CHECK(plain > 0);
}

TEST(raw_operand_applies_element_offset_and_rejects_unaligned_subbyte_offset) {
    Fixture f;
    rad_op op = f.add_op("rope", "M", { 8192 }, { k_pre }, { "pre" }, nullptr, {});
    CHECK_OK(f.start());

    uint16_t raw_buf[16] = {};
    g_rec.clear();
    CHECK_OK(f.step(4, 0, [&](Ctx& c) {
        const RadOperand o[1] = { { RAD_OPK_RAW, RAD_BF16, 0, raw_buf, /*offset=*/4, 8, 4 } };
        CHECK_OK(c.issue(op, o, 1, RAD_N_BATCH));
    }));
    REQUIRE_EQ(g_rec.size(), 1u);
    CHECK_EQ(g_rec[0].t[0].data, (void*)((char*)raw_buf + 8));

    /* A 4-bit raw operand with an odd element offset is not byte-aligned and aborts with RAD_E_ALIGN. */
    uint8_t packed[16] = {};
    int rc = RAD_OK;
    (void)f.step(4, 1, [&](Ctx& c) {
        const RadOperand o[1] = { { RAD_OPK_RAW, RAD_I4, 0, packed, /*offset=*/1, 8, 4 } };
        rc = c.issue(op, o, 1, RAD_N_BATCH);
    });
    CHECK_EQ(rc, RAD_E_ALIGN);
    CHECK(std::string(f.ctx.step_error()).find("offset") != std::string::npos);
}

TEST(host_join_wait_drain_syncs_lane1_before_host_op_reads_device_buffer) {
    ord_setup();
    Fixture f;
    f.P.scratch_regions = 2;
    rad_buf db = f.add_buffer("dev_val", RAD_I32, 4, 1, 0);
    rad_op wr = f.add_op("rope", "M", { 8192 }, { k_late_write }, { "late_write" }, nullptr, {});
    rad_op hst = host_op(f, k_host_read, "host_read");
    f.P.ops[wr].bands[0].dom[RAD_DOMAIN_DEVICE].scratch_bytes = 0;
    CHECK_OK(f.start());
    REQUIRE_EQ(f.ctx.set_op_domain(hst, RAD_DOMAIN_HOST), RAD_OK);

    for (int round = 0; round < 3; ++round) {
        *g_ord_value = 5000 + round;
        dev_put(f, f.ctx.buf_ptr(db), -7);
        g_ord_seen = -1;
        CHECK_OK(f.step(4, round, [&](Ctx& c) {
            const RadOperand o[1] = { RAD_B(db) };
            CHECK_OK(c.set_lane(1));
            CHECK_OK(c.issue(wr, o, 1, RAD_N_BATCH));
            CHECK_OK(c.set_lane(0));
            CHECK_OK(c.issue(hst, o, 1, RAD_N_BATCH));
        }));
        CHECK_EQ(g_ord_seen, 5000 + round);
        CHECK_OK(rad_stream_sync(f.ctx.stream()));
    }
}

TEST(recorded_pass_coalesces_clean_table_refreshes_and_replays_routing) {
    static uint16_t home[4][8], moved[8];
    Fixture f;
    std::vector<rad_weight> w;
    for (int e = 0; e < 4; ++e)
        w.push_back(f.add_weight(("blk.0.e" + std::to_string(e)).c_str(), RAD_BF16, 8, 4, home[e]));
    rad_buf x = f.add_buffer("x", RAD_BF16, 64, 4, 0);
    rad_buf y = f.add_buffer("y", RAD_BF16, 64, 8, 1024);
    rad_buf ecnt = f.add_buffer("ecnt", RAD_I32, 4, 1, 2048);
    rad_op op = f.add_op("moe_gemm", "M", { 8192 }, { k_pre }, { "decode" }, &g_moe_schema, w);
    f.P.ops[op].weight_opd.assign(4, 1);

    TableResidency res;
    res.slot.assign(f.P.weights.size(), rad::WeightSlot{});
    for (int e = 0; e < 4; ++e) res.slot[(size_t)w[(size_t)e]].ptr = home[e];
    CHECK_OK(f.start(&res, /*profile=*/false, /*record=*/true));

    int32_t init_counts[4] = { 3, 1, 4, 2 };
    int32_t* dev_counts = (int32_t*)f.ctx.buf_ptr(ecnt);
    REQUIRE(dev_counts != nullptr);
    CHECK_OK(rad_memcpy_async(dev_counts, init_counts, sizeof init_counts, f.ctx.stream()));
    CHECK_OK(rad_stream_sync(f.ctx.stream()));

    RadRouting r{};
    r.n_expert = 4;
    r.top_k = 2;
    r.expert_count = dev_counts;

    void* dev_tab = nullptr;
    auto run_round = [&](int step_no) {
        g_rec.clear();
        CHECK_OK(f.step(1, step_no, [&](Ctx& c) {
            RadOperand opd[3] = { RAD_B(x), RAD_WTAB(w[0], 4), RAD_B(y) };
            CHECK_OK(c.issue(op, opd, 3, RAD_N_BATCH));
            CHECK_OK(c.route_report(0, &r));
            CHECK_OK(c.issue(op, opd, 3, RAD_N_BATCH));
            CHECK_OK(c.route_report(1, &r));
        }));
        if (!dev_tab && !g_rec.empty()) dev_tab = g_rec[0].t[1].data;
    };

    /* Step 0 settles runtime key flags, step 1 records, step 2 audits, steps 3..5 replay
     * (step 4 after updating counts, step 5 after a mover relocation that must patch the device
     * table before the second kernel). */
    run_round(0);
    run_round(1);
    run_round(2);
    run_round(3);
    init_counts[0] = 7;
    CHECK_OK(rad_memcpy_async(dev_counts, init_counts, sizeof init_counts, f.ctx.stream()));
    CHECK_OK(rad_stream_sync(f.ctx.stream()));
    run_round(4);
    res.move(w[2], moved);
    run_round(5);

    if (dev_tab) {
        void* got[4] = {};
        CHECK_OK(rad_memcpy_async(got, dev_tab, sizeof got, f.ctx.stream()));
        CHECK_OK(rad_stream_sync(f.ctx.stream()));
        CHECK(got[0] == (void*)home[0]);
        CHECK(got[2] == (void*)moved);
    }
    int b4 = -1;
    while ((b4 = f.ctx.next_histogram(1, 3, 6)) < 0) std::this_thread::yield();
    const int32_t* h = f.ctx.last_histogram(1, b4);
    REQUIRE(h != nullptr);
    CHECK_EQ(h[0], 7);
    if (f.ctx.records_passes()) CHECK(f.ctx.pass_counts().played >= 2);
}

RAD_TEST_MAIN_HOST_KARGS()
