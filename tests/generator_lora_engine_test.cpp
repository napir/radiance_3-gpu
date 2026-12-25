/* Public Engine API over a tiny synthetic generator on the host backend. No GPU or downloads. */
#include "rad_test.h"
#include "tiny_model.h"
#include "engine.h"
#include "fleet/broker.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <sys/stat.h>
#include <thread>
#include <utility>

namespace {

// The plugin registry is process-wide. Both tests use one isolated home, kept alive until exit,
// so unrelated stale plugins are excluded without changing the registry's identity between cases.
const std::string& generator_test_home() {
    static tiny::TempDir directory("generator-lora-home");
    static const std::string home = [&]() -> std::string {
        if (!directory.ok()) return {};
        const std::string path = directory / "home";
        std::error_code error;
        for (const char* sub : {"kernels", "architectures", "quantizers"}) {
            std::filesystem::create_directories(path + "/" + sub, error);
            if (error) return {};
        }
        for (const char* file : {"kernels/libref.so", "architectures/qwenimage21.so", "quantizers/libquant.so"}) {
            if (!std::filesystem::copy_file(std::string(RAD_E2E_HOME) + "/" + file,
                                            path + "/" + file, error) || error) return {};
        }
        return path;
    }();
    return home;
}

} // namespace

TEST(discovered_replacements_and_explicit_reload_keep_in_flight_combinations) {
    tiny::TempDir dir("generator-lora-engine");
    REQUIRE(dir.ok());
    const std::string pipeline = dir / "pipeline", library = dir / "loras";
    REQUIRE_EQ(::mkdir(pipeline.c_str(), 0700), 0);
    REQUIRE_EQ(::mkdir(library.c_str(), 0700), 0);
    const std::string home = generator_test_home();
    REQUIRE(!home.empty());
    tiny::QwenImage shape;
    shape.te_hidden = 128;
    shape.te_head_dim = 32;
    shape.te_ffn = 256;
    REQUIRE(tiny::write_qwen_image(pipeline, shape));
    const std::string model = dir / "tiny.rad";
    std::string conversion_log;
    const int conversion_status = tiny::run({RAD_E2E_CONVERT, pipeline, "-o", model, "--kernels", "libref"},
        {std::string("RADIANCE_HOME=") + home, "ROCR_VISIBLE_DEVICES=99"},
        &conversion_log, 60);
    if (conversion_status != 0) std::fprintf(stderr, "conversion failed (%d):\n%s\n", conversion_status, conversion_log.c_str());
    REQUIRE_EQ(conversion_status, 0);
    const std::string path = library + "/local.safetensors", replacement = library + "/replacement";
    auto write_adapter = [&](const std::string& to, float gain) {
        tiny::Rng random(1);
        const std::string key = "transformer.transformer_blocks.0.attn.to_q";
        return tiny::write_safetensors(to, {
            tiny::noise(key + ".lora_A.weight", {1, 128}, random, 0, gain, "F32"),
            tiny::noise(key + ".lora_B.weight", {128, 1}, random, 0, 1, "F32")});
    };
    REQUIRE(write_adapter(path, 1));
    rad::Config config;
    config.model = model;
    config.radiance_home = home;
    config.kernel_hierarchy = {"libref"};
    config.accept_reference_kernels = true;
    config.max_seqs = 2;
    config.max_ctx = 2048;
    config.image_gen_max_pixels = 64 * 64;
    config.prefix_cache = false;
    config.lora.dir = library;
    config.lora.max_rank = 2;
    config.lora.max_loras = 3; // Each held revision remains live; no synthetic epoch advance.
    rad::Engine engine(std::move(config));
    REQUIRE_EQ(engine.start(), RAD_OK);
    CHECK(engine.gen_loras().count("local"));
    CHECK(engine.lora_names().empty());
    int32_t first_slot = -1, second_slot = -1, reloaded_slot = -1;
    std::shared_ptr<void> first_hold, second_hold, reloaded_hold;
    std::string note, why;
    const std::vector<rad::Engine::LoraUse> uses = {{"local", 1.0}};
    REQUIRE_EQ(engine.gen_lora_acquire(uses, &first_slot, &first_hold, &note, &why), RAD_OK);
    REQUIRE(first_slot >= 0);
    REQUIRE(first_hold.use_count() > 0);
    CHECK(engine.lora_names().empty());
    REQUIRE(write_adapter(replacement, 2));
    REQUIRE_EQ(::rename(replacement.c_str(), path.c_str()), 0);
    REQUIRE_EQ(engine.gen_lora_acquire(uses, &second_slot, &second_hold, &note, &why), RAD_OK);
    CHECK(second_slot != first_slot);
    CHECK(first_hold.use_count() > 0);
    int held = 0;
    REQUIRE_EQ(engine.lora_unload("local", &why, &held), RAD_OK);
    CHECK_EQ(held, 2);
    CHECK(!engine.gen_loras().count("local"));
    std::shared_ptr<void> rejected;
    int32_t rejected_slot = -1;
    CHECK_EQ(engine.gen_lora_acquire(uses, &rejected_slot, &rejected, &note, &why), RAD_E_NOTFOUND);
    REQUIRE_EQ(engine.lora_load("local", path, &why), RAD_OK);
    REQUIRE_EQ(engine.gen_lora_acquire(uses, &reloaded_slot, &reloaded_hold, &note, &why), RAD_OK);
    CHECK(reloaded_slot != first_slot);
    CHECK(reloaded_slot != second_slot);
    CHECK(engine.gen_loras().count("local"));
    CHECK(first_hold.use_count() > 0);
    CHECK(second_hold.use_count() > 0);
}

TEST(validation_keeps_the_only_held_slot_and_rejects_present_incompatible_files) {
    tiny::TempDir dir("generator-lora-engine");
    REQUIRE(dir.ok());
    const std::string pipeline = dir / "pipeline", library = dir / "loras";
    REQUIRE_EQ(::mkdir(pipeline.c_str(), 0700), 0);
    REQUIRE_EQ(::mkdir(library.c_str(), 0700), 0);
    const std::string home = generator_test_home();
    REQUIRE(!home.empty());
    tiny::QwenImage shape;
    shape.te_hidden = 128;
    shape.te_head_dim = 32;
    shape.te_ffn = 256;
    REQUIRE(tiny::write_qwen_image(pipeline, shape));
    const std::string model = dir / "tiny.rad";
    std::string conversion_log;
    const int conversion_status = tiny::run({RAD_E2E_CONVERT, pipeline, "-o", model, "--kernels", "libref"},
        {std::string("RADIANCE_HOME=") + home, "ROCR_VISIBLE_DEVICES=99"},
        &conversion_log, 60);
    if (conversion_status != 0) std::fprintf(stderr, "conversion failed (%d):\n%s\n", conversion_status, conversion_log.c_str());
    REQUIRE_EQ(conversion_status, 0);
    const std::string path = library + "/local.safetensors", replacement = library + "/replacement";
    auto write_adapter = [&](const std::string& to, float gain) {
        tiny::Rng random(1);
        const std::string key = "transformer.transformer_blocks.0.attn.to_q";
        return tiny::write_safetensors(to, {
            tiny::noise(key + ".lora_A.weight", {1, 128}, random, 0, gain, "F32"),
            tiny::noise(key + ".lora_B.weight", {128, 1}, random, 0, 1, "F32")});
    };
    REQUIRE(write_adapter(path, 1));
    rad::Config config;
    config.model = model;
    config.radiance_home = home;
    config.kernel_hierarchy = {"libref"};
    config.accept_reference_kernels = true;
    config.max_seqs = 2;
    config.max_ctx = 2048;
    config.image_gen_max_pixels = 64 * 64;
    config.prefix_cache = false;
    config.lora.dir = library;
    config.lora.max_rank = 2;
    config.lora.max_loras = 1;
    rad::Engine engine(std::move(config));
    REQUIRE_EQ(engine.start(), RAD_OK);
    const std::string other = library + "/other.safetensors";
    REQUIRE(write_adapter(other, 2));
    const std::string incompatible = library + "/bias.safetensors";
    tiny::Rng bias_random(9);
    REQUIRE(tiny::write_safetensors(incompatible, {
        tiny::noise("transformer.not_a_module.diff_b", {1}, bias_random, 0, 1, "F32")}));
    int32_t first_slot = -1;
    std::shared_ptr<void> first_hold;
    std::string note, why;
    const std::vector<rad::Engine::LoraUse> first = {{"local", 1.0}};
    REQUIRE_EQ(engine.gen_lora_acquire(first, &first_slot, &first_hold, &note, &why), RAD_OK);
    REQUIRE(first_slot >= 0);
    REQUIRE(first_hold.use_count() > 0);
    CHECK_EQ(engine.gen_lora_validate({{"other", 1.0}}, &why), RAD_OK);
    CHECK(first_hold.use_count() > 0);
    CHECK_EQ(engine.gen_lora_validate({{"bias", 1.0}}, &why), RAD_E_INVAL);
    CHECK(why.find("unsupported bias target") != std::string::npos);
    CHECK_EQ(engine.gen_lora_validate({{"missing", 1.0}}, &why), RAD_E_NOTFOUND);
    std::shared_ptr<void> reacquired, rejected;
    int32_t same_slot = -1, rejected_slot = -1;
    REQUIRE_EQ(engine.gen_lora_acquire(first, &same_slot, &reacquired, &note, &why), RAD_OK);
    CHECK_EQ(same_slot, first_slot);
    CHECK_EQ(engine.gen_lora_acquire({{"other", 1.0}}, &rejected_slot, &rejected, &note, &why), RAD_E_FULL);
    CHECK(!rejected);
    CHECK(first_hold.use_count() > 0);
}

TEST(superset_in_place_r_scale_update_and_unload_of_zeroed_adapter) {
    tiny::TempDir dir("generator-lora-rscale-superset");
    REQUIRE(dir.ok());
    const std::string pipeline = dir / "pipeline", library = dir / "loras";
    REQUIRE_EQ(::mkdir(pipeline.c_str(), 0700), 0);
    REQUIRE_EQ(::mkdir(library.c_str(), 0700), 0);
    const std::string home = generator_test_home();
    REQUIRE(!home.empty());
    tiny::QwenImage shape;
    shape.te_hidden = 128;
    shape.te_head_dim = 32;
    shape.te_ffn = 256;
    REQUIRE(tiny::write_qwen_image(pipeline, shape));
    const std::string model = dir / "tiny.rad";
    std::string conversion_log;
    const int conversion_status = tiny::run({RAD_E2E_CONVERT, pipeline, "-o", model, "--kernels", "libref"},
        {std::string("RADIANCE_HOME=") + home, "ROCR_VISIBLE_DEVICES=99"},
        &conversion_log, 60);
    if (conversion_status != 0) std::fprintf(stderr, "conversion failed (%d):\n%s\n", conversion_status, conversion_log.c_str());
    REQUIRE_EQ(conversion_status, 0);

    auto write_adapter = [&](const std::string& to, uint32_t seed) {
        tiny::Rng random(seed);
        const std::string key = "transformer.transformer_blocks.0.attn.to_q";
        return tiny::write_safetensors(to, {
            tiny::noise(key + ".lora_A.weight", {1, 128}, random, 0, 1, "F32"),
            tiny::noise(key + ".lora_B.weight", {128, 1}, random, 0, 1, "F32")});
    };
    REQUIRE(write_adapter(library + "/a.safetensors", 1));
    REQUIRE(write_adapter(library + "/b.safetensors", 2));

    rad::Config config;
    config.model = model;
    config.radiance_home = home;
    config.kernel_hierarchy = {"libref"};
    config.accept_reference_kernels = true;
    config.max_seqs = 2;
    config.max_ctx = 2048;
    config.image_gen_max_pixels = 64 * 64;
    config.prefix_cache = false;
    config.lora.dir = library;
    config.lora.max_rank = 4;
    config.lora.max_loras = 1;  /* Single VRAM slot: forces in-place r_scale reuse. */
    rad::Engine engine(std::move(config));
    REQUIRE_EQ(engine.start(), RAD_OK);

    int32_t slot = -1;
    std::shared_ptr<void> hold;
    std::string note, why;
    /* 1. Cold load {a:1.0, b:0.8} into slot 0. */
    REQUIRE_EQ(engine.gen_lora_acquire({{"a", 1.0}, {"b", 0.8}}, &slot, &hold, &note, &why), RAD_OK);
    REQUIRE_EQ(slot, 0);
    hold.reset();

    std::atomic<bool> stop_ticker{false};
    std::thread ticker([&] {
        while (!stop_ticker.load(std::memory_order_relaxed)) {
            engine.test_advance_lora_epoch(1);
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    });

    /* 2. Superset in-place r_scale update: {a:0.6} (b zeroed/omitted) reuses slot 0. */
    REQUIRE_EQ(engine.gen_lora_acquire({{"a", 0.6}}, &slot, &hold, &note, &why), RAD_OK);
    CHECK_EQ(slot, 0);
    hold.reset();

    /* 3. Re-enable b at {a:0.6, b:0.4}: base_adapters preserved, reuses slot 0 in place! */
    REQUIRE_EQ(engine.gen_lora_acquire({{"a", 0.6}, {"b", 0.4}}, &slot, &hold, &note, &why), RAD_OK);
    CHECK_EQ(slot, 0);
    hold.reset();

    /* 4. Superset update to {a:0.6} again, then unload `b` while slot 0 holds {a:0.6}:
     *    lora_unload("b") must detect `b` in base_adapters and drain slot 0 (held == 1). */
    REQUIRE_EQ(engine.gen_lora_acquire({{"a", 0.6}}, &slot, &hold, &note, &why), RAD_OK);
    CHECK_EQ(slot, 0);
    int held = 0;
    REQUIRE_EQ(engine.lora_unload("b", &why, &held), RAD_OK);
    CHECK_EQ(held, 1);
    hold.reset();

    /* 5. Re-acquiring {a:0.6} after `b` was unloaded succeeds cleanly via fresh pack. */
    REQUIRE_EQ(engine.gen_lora_acquire({{"a", 0.6}}, &slot, &hold, &note, &why), RAD_OK);
    CHECK_EQ(slot, 0);
    hold.reset();

    stop_ticker.store(true, std::memory_order_relaxed);
    ticker.join();
}

/* --lora-merge auto: a combination the slots hold exactly (rank 1 here) takes a slot on the base
 * weights and runs beside requests with no adapters; one past the slot rank (rank 3 over rank-2
 * sites) is merged, so it waits (RAD_E_FULL) while anything holds the base. The host backend reads
 * its weights from the container's mapping, which cannot be written: the merge is refused by name
 * and the base keeps serving. (The merge itself is checked on a card, docs/LORA-MERGE.md.) */
TEST(merge_auto_slots_what_fits_and_gates_what_merges) {
    tiny::TempDir dir("generator-lora-merge");
    REQUIRE(dir.ok());
    const std::string pipeline = dir / "pipeline", library = dir / "loras";
    REQUIRE_EQ(::mkdir(pipeline.c_str(), 0700), 0);
    REQUIRE_EQ(::mkdir(library.c_str(), 0700), 0);
    const std::string home = generator_test_home();
    REQUIRE(!home.empty());
    tiny::QwenImage shape;
    shape.te_hidden = 128;
    shape.te_head_dim = 32;
    shape.te_ffn = 256;
    REQUIRE(tiny::write_qwen_image(pipeline, shape));
    const std::string model = dir / "tiny.rad";
    std::string conversion_log;
    const int conversion_status = tiny::run({RAD_E2E_CONVERT, pipeline, "-o", model, "--kernels", "libref"},
        {std::string("RADIANCE_HOME=") + home, "ROCR_VISIBLE_DEVICES=99"},
        &conversion_log, 60);
    if (conversion_status != 0) std::fprintf(stderr, "conversion failed (%d):\n%s\n", conversion_status, conversion_log.c_str());
    REQUIRE_EQ(conversion_status, 0);
    auto write_adapter = [&](const std::string& name, int rank, uint64_t seed) {
        tiny::Rng random(seed);
        const std::string key = "transformer.transformer_blocks.0.attn.to_q";
        return tiny::write_safetensors(library + "/" + name + ".safetensors", {
            tiny::noise(key + ".lora_A.weight", {rank, 128}, random, 0, 1, "F32"),
            tiny::noise(key + ".lora_B.weight", {128, rank}, random, 0, 1, "F32")});
    };
    REQUIRE(write_adapter("one", 1, 1));
    REQUIRE(write_adapter("wide", 3, 2));
    rad::Config config;
    config.model = model;
    config.radiance_home = home;
    config.kernel_hierarchy = {"libref"};
    config.accept_reference_kernels = true;
    config.max_seqs = 2;
    config.max_ctx = 2048;
    config.image_gen_max_pixels = 64 * 64;
    config.prefix_cache = false;
    config.lora.dir = library;
    config.lora.max_rank = 2;
    config.lora.merge = rad::LoraConfig::kMergeAuto;
    rad::Engine engine(std::move(config));
    REQUIRE_EQ(engine.start(), RAD_OK);
    std::string note, why;
    auto acquire = [&](const std::vector<rad::Engine::LoraUse>& uses, std::shared_ptr<void>* hold) {
        int32_t slot = 7;
        const int s = engine.gen_lora_acquire(uses, &slot, hold, &note, &why);
        if (s == RAD_OK) CHECK_EQ(slot, -1);
        if (s < 0 && s != RAD_E_FULL) std::fprintf(stderr, "    acquire refused: %s\n", why.c_str());
        return s;
    };
    auto acquire_slot = [&](const std::vector<rad::Engine::LoraUse>& uses, std::shared_ptr<void>* hold,
                            int32_t* slot) {
        return engine.gen_lora_acquire(uses, slot, hold, &note, &why);
    };
    std::shared_ptr<void> base, one, refused;
    int32_t slot = -1;
    REQUIRE_EQ(acquire({}, &base), RAD_OK);
    REQUIRE_EQ(acquire_slot({{"one", 1.0}}, &one, &slot), RAD_OK);   /* exact in a slot: beside the base */
    CHECK(slot >= 0);
    CHECK_EQ(acquire({{"wide", 1.0}}, &refused), RAD_E_FULL);         /* merging waits for both */
    base.reset();
    CHECK_EQ(acquire({{"wide", 1.0}}, &refused), RAD_E_FULL);
    one.reset();
    CHECK_EQ(acquire({{"wide", 1.0}}, &refused), RAD_E_UNSUPPORTED);  /* mapped weights: refused */
    CHECK(why.find("--lora-merge") != std::string::npos);
    CHECK(!refused);
    REQUIRE_EQ(acquire({}, &base), RAD_OK);                           /* the base still serves */
    REQUIRE_EQ(acquire_slot({{"one", 1.0}}, &one, &slot), RAD_OK);
}

TEST(lora_snapshot_asks_broker_to_reclaim_host_room_when_headroom_is_short) {
    tiny::TempDir dir("generator-lora-reclaim");
    REQUIRE(dir.ok());
    const std::string pipeline = dir / "pipeline", library = dir / "loras";
    REQUIRE_EQ(::mkdir(pipeline.c_str(), 0700), 0);
    REQUIRE_EQ(::mkdir(library.c_str(), 0700), 0);
    const std::string home = generator_test_home();
    REQUIRE(!home.empty());
    tiny::QwenImage shape;
    shape.te_hidden = 128;
    shape.te_head_dim = 32;
    shape.te_ffn = 256;
    REQUIRE(tiny::write_qwen_image(pipeline, shape));
    const std::string model = dir / "tiny.rad";
    std::string conversion_log;
    const int conversion_status = tiny::run({RAD_E2E_CONVERT, pipeline, "-o", model, "--kernels", "libref"},
        {std::string("RADIANCE_HOME=") + home, "ROCR_VISIBLE_DEVICES=99"},
        &conversion_log, 60);
    if (conversion_status != 0) std::fprintf(stderr, "conversion failed (%d):\n%s\n", conversion_status, conversion_log.c_str());
    REQUIRE_EQ(conversion_status, 0);
    const std::string path = library + "/local.safetensors";
    tiny::Rng random(1);
    const std::string key = "transformer.transformer_blocks.0.attn.to_q";
    REQUIRE(tiny::write_safetensors(path, {
        tiny::noise(key + ".lora_A.weight", {1, 128}, random, 0, 1, "F32"),
        tiny::noise(key + ".lora_B.weight", {128, 1}, random, 0, 1, "F32")}));

    struct RecordingBroker final : rad::VramBroker {
        int calls = 0;
        int64_t last_bytes = 0;
        int64_t last_margin = 0;
        int grant(const rad::VramAsk&, rad::VramGrant* g, std::string*) override {
            g->common = (int64_t)2048 << 20;
            return RAD_OK;
        }
        bool reclaim_host_room(int64_t bytes, int64_t margin) override {
            ++calls;
            last_bytes = bytes;
            last_margin = margin;
            return false;
        }
    } broker;

    constexpr int64_t huge_headroom_mib = (int64_t)1 << 30;
    std::string why;
    {
        rad::Config config;
        config.model = model;
        config.radiance_home = home;
        config.kernel_hierarchy = {"libref"};
        config.accept_reference_kernels = true;
        config.max_seqs = 2;
        config.max_ctx = 2048;
        config.image_gen_max_pixels = 64 * 64;
        config.prefix_cache = false;
        config.lora.dir = library;
        config.lora.max_rank = 2;
        config.lora.max_loras = 1;
        config.host_headroom_mib = 0;
        rad::Engine engine(std::move(config));
        engine.set_broker(&broker);
        REQUIRE_EQ(engine.start(), RAD_OK);

        /* With normal headroom, lockable_room passes without asking the broker to reclaim. */
        int32_t slot = -1;
        std::shared_ptr<void> hold;
        std::string note;
        REQUIRE_EQ(engine.gen_lora_acquire({{"local", 1.0}}, &slot, &hold, &note, &why), RAD_OK);
        CHECK_EQ(broker.calls, 0);
        hold.reset();
    } // Stop this engine so the next one's grant fits the emulated card.

    /* With headroom above available RAM, snapshot_gen_adapter asks the broker before refusing. */
    rad::Config tight;
    tight.model = model;
    tight.radiance_home = home;
    tight.kernel_hierarchy = {"libref"};
    tight.accept_reference_kernels = true;
    tight.max_seqs = 2;
    tight.max_ctx = 2048;
    tight.image_gen_max_pixels = 64 * 64;
    tight.prefix_cache = false;
    tight.lora.dir = library;
    tight.lora.max_rank = 2;
    tight.lora.max_loras = 1;
    tight.embedding_placement = rad::TablePlacement::Vram;
    tight.host_headroom_mib = huge_headroom_mib;
    rad::Engine tight_engine(std::move(tight));
    tight_engine.set_broker(&broker);
    REQUIRE_EQ(tight_engine.start(), RAD_OK);
    CHECK_EQ(tight_engine.lora_load("explicit", path, &why), RAD_E_NOMEM);
    CHECK_EQ(broker.calls, 1);
    CHECK(broker.last_bytes > 0);
    CHECK_EQ(broker.last_margin, huge_headroom_mib << 20);
}

int main(int argc, char** argv) {
    ::setenv("ROCR_VISIBLE_DEVICES", "99", 1);
    ::setenv("RADIANCE_HOST_VRAM_MIB", "2048", 1);
    ::setenv("OMP_NUM_THREADS", "2", 1);
    return radtest::run_all(argc, argv);
}
