/* fleet_guard_test.cpp -- Behavioral & white-box refusal/reload/swap-hold/host-fill tests
 * against Fleet's real implementation (core/fleet/fleet.cpp), compiled once instead of five times. */
#include "rad_test.h"
#include "engine_priv.h"
#include "server/server.h"
#include "../core/fleet/fleet.cpp"
#include "cpp-httplib/httplib.h"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <optional>
#include <sstream>
#include <thread>

namespace rad {
struct EngineMemoryTestAccess {
    static RadStream init(Engine& e) {
        auto rank = std::make_unique<Engine::Rank>();
        CtxDesc desc; desc.program = &rank->program;
        if (rank->ctx.init(desc) < 0) return nullptr;
        auto stream = rank->ctx.stream();
        e.ranks_.push_back(std::move(rank));
        return stream;
    }
};
}  // namespace rad

namespace rad::fleet {
namespace {

struct FleetConfigCheckTestAccess {
    static void exercise() {
        const std::string original = "models:\n  primary:\n    model: /m/primary.rad\n";
        const std::string path = radtest::tmp_path("fleet-config-check.yaml");
        std::ofstream(path) << original;
        FleetConfig config;
        REQUIRE_EQ(parse(original, path, &config), RAD_OK);
        Fleet fleet(config);
        auto on_disk = [&] { std::stringstream s; s << std::ifstream(path).rdbuf(); return s.str(); };
        auto unchanged = [&] {
            CHECK_EQ(on_disk(), original);
            CHECK_EQ(fleet.models_.size(), (size_t)1);
            CHECK(fleet.find("primary") != nullptr);
            CHECK(fleet.find("secondary") == nullptr);
            CHECK_EQ(fleet.fc_.models.size(), (size_t)1);
        };

        FleetConfig nf;
        CHECK_EQ(fleet.check(original + "  secondary:\n    model: /m/secondary.rad\n", path, &nf), "");
        CHECK_EQ(nf.models.size(), (size_t)2);
        unchanged();

        const std::string typo = fleet.check(original + "    max-num-seq: 2\n", "<request body>", &nf);
        CHECK(typo.rfind("the file does not load: <request body>:4:", 0) == 0);
        CHECK(typo.find("max-num-seq") != std::string::npos);
        unchanged();

        CHECK_EQ(fleet.check("server:\n  port: 9999\n" + original, path, &nf),
                 "server: and cards: changes need a restart");
        CHECK_EQ(fleet.check("server:\n  read-timeout: 120\n" + original, path, &nf),
                 "server: and cards: changes need a restart");
        CHECK_EQ(fleet.check("server:\n  max-body-mib: 64\n" + original, path, &nf),
                 "server: and cards: changes need a restart");
        CHECK_EQ(fleet.check("server:\n  trusted-proxy: [127.0.0.1/32]\n" + original, path, &nf),
                 "server: and cards: changes need a restart");
        CHECK_EQ(fleet.check("scheduler:\n  keepalive: 5s\n" + original, path, &nf),
                 "server: and cards: changes need a restart");
        CHECK(!fleet.check("memory:\n  host-mib: 4096\n" + original, path, &nf).empty());
        CHECK(!fleet.check("memory:\n  queue-reserve: 4\n" + original, path, &nf).empty());
        CHECK_EQ(fleet.check("memory:\n  host-floor-mib: 4096\n" + original, path, &nf),
                 "memory.host-mib, memory.host-floor-mib and memory.queue-reserve changes need a restart");
        /* The default spelled out is no change. */
        CHECK_EQ(fleet.check("memory:\n  host-floor-mib: 8192\n" + original, path, &nf), "");
        /* The fleet's own key, named where it is misplaced or misspelled. */
        CHECK(fleet.check(original + "    host-floor-mib: 4096\n", path, &nf).find(
                  "host-floor-mib belongs under memory:") != std::string::npos);
        CHECK(fleet.check("memory:\n  host-flor-mib: 4096\n" + original, path, &nf).find(
                  "did you mean host-floor-mib?") != std::string::npos);
        CHECK(fleet.check("memory:\n  host-floor-mib: 1024\n" + original, path, &nf).find(
                  "memory.host-floor-mib must be in [2048, ") != std::string::npos);
        unchanged();

        const std::string bad_utf8 = original + "    metadata:\n      note: \"caf\xe9\"\n";
        CHECK(!fleet.check(bad_utf8, "<request body>", &nf).empty());
        unchanged();
    }
};

/* memory.host-floor-mib is the margin every host check keeps: the one a load's engine is handed
 * (its broker's host_margin, beside the reservations of loads in flight) and the one host_room
 * subtracts from what the host has free. */
struct FleetHostFloorTestAccess {
    static void floor_is_the_host_margin() {
        const std::string text = "memory:\n  host-floor-mib: 4096\nmodels:\n  primary:\n    model: /m/primary.rad\n";
        FleetConfig config;
        REQUIRE_EQ(parse(text, "floor.yaml", &config), RAD_OK);
        Fleet fleet(config);
        auto* model = fleet.find("primary");
        REQUIRE(model != nullptr);
        Fleet::LoadBroker broker;
        broker.f = &fleet;
        broker.m = model;
        CHECK_EQ(fleet.host_floor_, 4096 * kMiB);
        CHECK_EQ(broker.host_margin(), 4096 * kMiB);
        /* Another load's reservation is kept free too; this model's own is not counted twice. */
        fleet.host_reserve_.fetch_add(512 * kMiB);
        CHECK_EQ(broker.host_margin(), 4608 * kMiB);
        model->pools_held.fetch_add(512 * kMiB);
        CHECK_EQ(broker.host_margin(), 4096 * kMiB);
        model->pools_held.store(0);
        fleet.host_reserve_.store(0);

        FleetConfig stock;
        REQUIRE_EQ(parse("models:\n  primary:\n    model: /m/primary.rad\n", "floor.yaml", &stock), RAD_OK);
        Fleet unchanged(stock);
        CHECK_EQ(unchanged.host_floor_, (int64_t)8 << 30);

        /* A floor past what any host has leaves no room, whatever the budget says. */
        FleetConfig huge;
        REQUIRE_EQ(parse("memory:\n  host-mib: 1048576\n  host-floor-mib: " +
                         std::to_string(kMaxHostFloorMib) + "\nmodels:\n  primary:\n    model: /m/primary.rad\n",
                         "floor.yaml", &huge), RAD_OK);
        Fleet none(huge);
        CHECK_EQ(none.host_room(), 0);
    }

    static void reclaim_host_room_evicts_parked_without_reserving() {
        const std::string yaml =
            "models:\n"
            "  primary:\n    model: /m/primary.rad\n"
            "  secondary:\n    model: /m/secondary.rad\n"
            "  pinned:\n    model: /m/pinned.rad\n    pin: true\n";
        FleetConfig cfg;
        REQUIRE_EQ(parse(yaml, "reclaim-host-room.yaml", &cfg), RAD_OK);
        Fleet fleet(cfg);
        for (const auto& e : cfg.models)
            fleet.front_.add(e.name, {}, cfg.load_timeout_ms, false);

        Fleet::Model* primary = fleet.find("primary");
        Fleet::Model* secondary = fleet.find("secondary");
        Fleet::Model* pinned = fleet.find("pinned");
        REQUIRE(primary != nullptr && secondary != nullptr && pinned != nullptr);
        primary->engine = std::make_shared<Engine>(primary->entry.cfg);
        primary->resident = true;
        secondary->engine = std::make_shared<Engine>(secondary->entry.cfg);
        secondary->parked = true;
        secondary->parked_ns = 10;
        pinned->engine = std::make_shared<Engine>(pinned->entry.cfg);
        pinned->parked = true;
        pinned->parked_ns = 20;
        pinned->pinned.store(true, std::memory_order_release);

        Fleet::LoadBroker broker;
        broker.f = &fleet;
        broker.m = primary;

        /* Already fits with zero margin: returns true without touching parked models. */
        CHECK(broker.reclaim_host_room(1, 0));
        CHECK(secondary->engine != nullptr);

        /* Room past what the host has forces eviction of expendable parked models, while keeping
         * the caller, pinned models and load reservations untouched. */
        const int64_t huge = (int64_t)1 << 48;
        CHECK(!broker.reclaim_host_room(huge, (int64_t)4 << 30));
        CHECK(primary->engine != nullptr);
        CHECK(pinned->engine != nullptr);
        CHECK(secondary->engine == nullptr);
        CHECK_EQ(fleet.host_reserve_.load(), 0);
        CHECK_EQ(primary->pools_held.load(), 0);
    }
};

struct FleetHostFillTestAccess {
    static void fill_waits_for_serving() {
        if (!device_is_host() || !VMem::supported()) {
            radtest::skip("needs the host virtual-memory backend");
            return;
        }
        FleetConfig config;
        REQUIRE_EQ(parse("models:\n  primary:\n    model: /m/primary.rad\n  secondary:\n    model: /m/secondary.rad\n",
                         "fill-guard.yaml", &config), RAD_OK);
        Fleet fleet(config);
        for (const auto& entry : config.models)
            fleet.front_.add(entry.name, {}, 1000, false);
        server::Server primary(server::Deps{}, server::ServerOptions{});
        fleet.front_.attach("primary", {}, &primary);
        auto* model = fleet.find("secondary");
        REQUIRE(model != nullptr);
        model->engine = std::make_shared<Engine>(model->entry.cfg);
        model->parked = true;
        fleet.front_.set_parked("secondary", true);
        EngineScope owner(model->engine->owner(), "fill-policy-test");
        constexpr int64_t bytes = (int64_t)64 << 20;
        void* page = rad_dev_alloc(bytes, RAD_MEM_DEVICE);
        REQUIRE(page != nullptr);
        struct Cleanup {
            Fleet::Model* model; void* page;
            ~Cleanup() {
                if (model->worker.joinable()) model->worker.join();
                rad_dev_free(page, RAD_MEM_DEVICE);
            }
        } cleanup{model, page};
        dev_page_seal(page);
        dev_page_refilled(page);
        PageOut request;
        PageResult result;
        CHECK_OK(dev_page_out(model->engine->owner(), request, &result));
        const int64_t pending = dev_page_fillable(model->engine->owner());
        REQUIRE(pending >= bytes);
        auto response = fleet.front_.hold_active_job(&primary);
        REQUIRE(bool(response));
        CHECK_EQ(fleet.front_.activity("primary").leases, 1);
        CHECK(fleet.quiet());
        fleet.fill_tick();
        CHECK(!model->worker.joinable());
        CHECK_EQ(dev_page_fillable(model->engine->owner()), pending);
        response.reset();
        CHECK_EQ(fleet.front_.activity("primary").leases, 0);
        fleet.fill_tick();
        CHECK(model->worker.joinable());
        if (model->worker.joinable()) model->worker.join();
    }
};

struct FleetLoadCancelTestAccess {
    static std::unique_ptr<Fleet> one_model(FleetConfig* config) {
        CHECK_EQ(parse("models:\n  q:\n    model: /m/q.rad\n", "load-cancel.yaml", config), RAD_OK);
        auto fleet = std::make_unique<Fleet>(*config);
        fleet->front_.add("q", {}, config->load_timeout_ms, false);
        return fleet;
    }

    /* A load asked to stop leaves the model cold without failing it, and the ask ends with the
     * op; a wait for room returns at once. */
    static void cancelled_load_stays_cold() {
        FleetConfig config;
        auto fleet = one_model(&config);
        Fleet::Model* m = fleet->find("q");
        REQUIRE(m != nullptr);
        CHECK(!fleet->cancel_load("q", false));   /* no load in flight */
        m->cancel.store(Fleet::kCancelAlways);
        std::string why;
        CHECK_EQ(fleet->make_room_waiting(*m, { { 0, 1 } }, &why, nullptr, -1), RAD_E_NOMEM);
        CHECK_EQ(why, std::string("its load was cancelled"));
        REQUIRE(fleet->start_op(*m, Fleet::kLoad));
        m->worker.join();
        CHECK_EQ(m->op.load(), (int)Fleet::kIdle);
        CHECK_EQ(m->cancel.load(), (int)Fleet::kCancelNone);
        CHECK_EQ(m->cancels, 1);
        CHECK_EQ(m->failures, 0);
        CHECK(m->engine == nullptr);
        CHECK(fleet->front_.activity("q").state == server::Front::State::Cold);
        /* A cancelled warm load is an ordinary one afterwards. */
        m->warm.store(true);
        m->cancel.store(Fleet::kCancelAlways);
        REQUIRE(fleet->start_op(*m, Fleet::kLoad));
        m->worker.join();
        CHECK(!m->warm.load());
        /* A failure of the op's own keeps its retry wait. */
        fleet->front_.fail("q", "bad file", "load_failed", 15000);
        m->cancel.store(Fleet::kCancelAlways);
        fleet->finish_cancel(*m);
        CHECK(fleet->front_.activity("q").state == server::Front::State::Failed);
    }

    /* A cancel that comes after the op's last safe point is still seen as it ends. */
    static void late_cancel_is_seen_as_the_op_ends() {
        FleetConfig config;
        auto fleet = one_model(&config);
        Fleet::Model* m = fleet->find("q");
        REQUIRE(m != nullptr);
        m->cancel.store(Fleet::kCancelUnwanted);
        REQUIRE(fleet->start_op(*m, Fleet::kFill));
        m->worker.join();
        CHECK_EQ(m->op.load(), (int)Fleet::kIdle);
        CHECK_EQ(m->cancel.load(), (int)Fleet::kCancelNone);
        CHECK_EQ(m->cancels, 1);
    }

    /* An admin load whose client left stops only while nothing else waits for it, re-checked
     * at the safe point; a load not started yet loses its queued demand. */
    static void unwanted_cancel_spares_demanded_load() {
        FleetConfig config;
        auto fleet = one_model(&config);
        Fleet::Model* m = fleet->find("q");
        REQUIRE(m != nullptr);
        fleet->demand("q");
        CHECK(!fleet->cancel_load("q", true));
        CHECK(fleet->demands_.empty());
        REQUIRE_EQ(fleet->dropped_.size(), 1u);
        fleet->dropped_.clear();
        m->op.store(Fleet::kLoad);
        CHECK(!fleet->demanded(*m));
        fleet->admin_waits_["q"] = 1;
        fleet->demand("q");
        CHECK(fleet->demanded(*m));
        CHECK(!fleet->cancel_load("q", true));
        CHECK_EQ(fleet->demands_.size(), 1u);
        fleet->admin_waits_.clear();
        m->pinned.store(true);
        CHECK(!fleet->cancel_load("q", true));
        CHECK(fleet->cancel_load("q", false));
        CHECK_EQ(m->cancel.load(), (int)Fleet::kCancelAlways);
        m->cancel.store(Fleet::kCancelNone);
        m->pinned.store(false);
        CHECK(fleet->cancel_load("q", true));
        CHECK_EQ(m->cancel.load(), (int)Fleet::kCancelUnwanted);
        /* A request (here an admin load) that came since keeps the load. */
        fleet->admin_waits_["q"] = 1;
        CHECK(!fleet->stop_here(*m));
        CHECK_EQ(m->cancel.load(), (int)Fleet::kCancelNone);
        fleet->admin_waits_.clear();
        CHECK(fleet->cancel_load("q", true));
        CHECK(fleet->stop_here(*m));
        CHECK_EQ(m->cancel.load(), (int)Fleet::kCancelStopped);
        /* Once stopped it stays stopped, whatever comes after. */
        fleet->admin_waits_["q"] = 1;
        CHECK(fleet->stop_here(*m));
        fleet->admin_waits_.clear();
        m->cancel.store(Fleet::kCancelNone);
        m->op.store(Fleet::kIdle);
    }
};

struct FleetLoadRetryTestAccess {
    /* The loop passes over a demand for a model that is loading, so a load that ends to start
     * again is asked for only once its op is idle. */
    static void asks_again_once_idle() {
        FleetConfig config;
        REQUIRE_EQ(parse("models:\n  q:\n    model: /m/q.rad\n", "load-retry.yaml", &config), RAD_OK);
        Fleet fleet(config);
        Fleet::Model* m = fleet.find("q");
        REQUIRE(m != nullptr);
        m->load_again = true;
        REQUIRE(fleet.start_op(*m, Fleet::kFill));
        m->worker.join();
        CHECK_EQ(m->op.load(), (int)Fleet::kIdle);
        CHECK(!m->load_again);
        REQUIRE_EQ(fleet.demands_.size(), 1u);
        CHECK_EQ(fleet.demands_[0], std::string("q"));
    }

    /* Two loads of an exclusive group asked for at once: the one that gives way waits for the
     * other as long as it loads (2: something passing), rather than start beside it and both start
     * again; the one going first does not wait for it. A load holding its host memory goes first
     * over one still waiting for that memory. */
    static void exclusive_partner_waits_its_turn() {
        FleetConfig config;
        REQUIRE_EQ(parse("groups:\n  pair: {exclusive: [a, b]}\n"
                         "models:\n  a:\n    model: /m/a.rad\n  b:\n    model: /m/b.rad\n",
                         "exclusive-turn.yaml", &config), RAD_OK);
        Fleet fleet(config);
        Fleet::Model* a = fleet.find("a");
        Fleet::Model* b = fleet.find("b");
        REQUIRE(a != nullptr && b != nullptr);
        const std::map<int, int64_t> need{ { 0, 1 } };
        a->op.store(Fleet::kLoad);
        b->op.store(Fleet::kLoad);
        a->waiting.store(true);
        b->waiting.store(true);
        CHECK_EQ(fleet.passing_on(*b, need), 2);
        CHECK_EQ(fleet.passing_on(*a, need), 0);
        a->waiting.store(false);
        a->starting.store(true);
        CHECK_EQ(fleet.passing_on(*b, need), 2);
        a->starting.store(false);
        /* b holds its host memory and waits for VRAM; a waits in its host wait for that memory. */
        b->pools_held.store(1);
        CHECK_EQ(fleet.passing_on(*b, need), 0);
        b->pools_held.store(0);
        a->op.store(Fleet::kIdle);
        b->op.store(Fleet::kIdle);
    }
};

struct FleetMemoryTestAccess {
    static void passive_card_status() {
        if (!device_is_host()) SKIP("needs deterministic host VRAM accounting");
        FleetConfig config;
        REQUIRE_EQ(parse("models:\n  a: {model: /m/a.rad}\n", "idle.yaml", &config), RAD_OK);
        Fleet fleet(config);
        const std::string dev = radtest::make_tmp_dir("idle-card");
        std::filesystem::create_directory(dev + "/power");
        ::write_file(dev + "/gpu_busy_percent", "75\n");
        RadDeviceProps p{};
        CHECK_OK(rad_dev_set(0));
        CHECK_OK(rad_dev_props(0, &p));
        fleet.cards_ = {0};
        fleet.inventory_[0] = {p.arch, p.name, dev, p.vram_bytes};

        /* Even with no model, a different user of the device changes history's free bytes. */
        const auto before = fleet.status(false)["cards"][0]["free_bytes"].get<int64_t>();
        constexpr int64_t bytes = 1 << 20;
        void* page = rad_dev_alloc(bytes, RAD_MEM_DEVICE);
        REQUIRE(page);
        const json sample = fleet.status(false)["cards"][0];
        const auto after = sample["free_bytes"].get<int64_t>();
        rad_dev_free(page, RAD_MEM_DEVICE);
        CHECK_EQ(before - after, bytes);
        CHECK_EQ(sample["used_bytes"].get<int64_t>(), p.vram_bytes - after);
        CHECK(!sample.contains("process_bytes"));  /* no KFD attribution on the host backend */

        for (const char* state : {"suspending", "suspended"}) {
            ::write_file(dev + "/power/runtime_status", state);
            const json card = fleet.status()["cards"][0];
            CHECK(card["suspended"].get<bool>());
            CHECK_EQ(card["busy"].get<double>(), 0.0);
            CHECK_EQ(card["free_bytes"].get<int64_t>(), before);
        }
        ::write_file(dev + "/power/runtime_status", "active");
        CHECK_EQ(fleet.status()["cards"][0]["busy"].get<double>(), 0.75);
    }

    /* A load on another card can temporarily prevent the last unload from trimming. Its
     * eventual placement must not cause a retry to tear down a new resident's card. */
    static void deferred_reclaim() {
        FleetConfig config;
        REQUIRE_EQ(parse("models:\n  a:\n    model: /m/a.rad\n  b:\n    model: /m/b.rad\n",
                         "reclaim.yaml", &config), RAD_OK);
        Fleet fleet(config);
        auto* a = fleet.find("a");
        auto* b = fleet.find("b");
        REQUIRE(a && b);
        b->op.store(Fleet::kLoad);
        a->engine = std::make_shared<Engine>(a->entry.cfg);
        a->cards = {0};
        REQUIRE(fleet.unload(*a, 0, "last engine leaves during another load"));
        fleet.reclaim_tick();
        CHECK(fleet.pending_reclaim_.count(0));
        b->engine = std::make_shared<Engine>(b->entry.cfg);
        b->cards = {0};
        b->op.store(Fleet::kIdle);
        CHECK(!fleet.card_quiet(0, nullptr));
        fleet.reclaim_tick();
        CHECK(fleet.pending_reclaim_.empty());
        b->parked = true;
        CHECK(fleet.card_quiet(0, nullptr));
        CHECK(!fleet.card_empty(0, nullptr));
        a->op.store(Fleet::kUnload);
        REQUIRE(fleet.unload(*b, 0, "concurrent unload"));
        CHECK(fleet.pending_reclaim_.count(0));
        a->op.store(Fleet::kIdle);
        fleet.reclaim_tick();
        CHECK(fleet.pending_reclaim_.empty());
        CHECK(fleet.card_empty(0, nullptr));
    }

    static void exercise() {
        const std::string original = "models:\n  primary:\n    model: /m/primary.rad\n  secondary:\n    model: /m/secondary.rad\n";
        FleetConfig config;
        REQUIRE_EQ(parse(original, "guard.yaml", &config), RAD_OK);
        const std::string path = radtest::tmp_path("fleet-guard.yaml");
        std::ofstream(path).close();
        REQUIRE(std::filesystem::exists(path));
        config.path = path;
        Fleet fleet(config);
        for (const auto& entry : config.models)
            fleet.front_.add(entry.name, entry.aliases, 1000, false);
        auto* model = fleet.find("secondary");
        REQUIRE(model != nullptr);
        model->engine = std::make_shared<Engine>(model->entry.cfg);
        model->claim = 8192; model->charge = 4096;
        model->resident = true;
        model->entry.park.ram = ParkSpec::Ram::Never;
        fleet.front_.set_parked("secondary", true);
        Engine* before = model->engine.get();
        RadStream stream = EngineMemoryTestAccess::init(*before);
        REQUIRE(stream != nullptr);
        void* gate = nullptr;
        REQUIRE_EQ(rad_stream_gate(stream, &gate), RAD_OK);
        struct Cleanup {
            void*& gate;
            ~Cleanup() { if (gate) rad_gate_open(gate); }
        } cleanup{gate};
        CHECK_EQ(before->prepare_unload(), RAD_E_STATE);
        CHECK(!fleet.unload(*model, 0, "test refused unload"));
        CHECK(!fleet.take_from(*model, {}, "test refused eviction"));
        auto unchanged = [&] {
            CHECK(fleet.find("secondary") == model);
            CHECK(model->engine.get() == before);
            CHECK_EQ(model->claim, 8192);
            CHECK_EQ(model->charge, 4096);
            CHECK(model->resident);
            CHECK_EQ(model->unloads, 0);
            CHECK(fleet.front_.activity("secondary").state == server::Front::State::Parked);
        };
        unchanged();
        auto write = [&](const std::string& yaml) { std::ofstream file(path); file << yaml; };
        write("models:\n  primary:\n    model: /m/primary.rad\n");
        CHECK(!fleet.reload().empty());
        unchanged();
        write(original + "    max-num-seqs: 2\n");
        const auto old_args = model->entry.args;
        CHECK(!fleet.reload().empty());
        CHECK(model->entry.args == old_args);
        unchanged();
        CHECK_OK(rad_gate_open(gate)); gate = nullptr;
        CHECK(fleet.unload(*model, 0, "test recovered unload"));
        CHECK(!model->engine);
        CHECK(!model->resident);
        CHECK_EQ(model->unloads, 1);
        CHECK(fleet.unload(*model, 0, "idempotent unload"));
        CHECK_EQ(model->unloads, 1);
        write("models:\n  primary:\n    model: /m/primary.rad\n");
        CHECK(fleet.reload().empty());
        CHECK(fleet.find("secondary") == nullptr);
    }
};

struct FleetWaitOrderTestAccess {
    /* Two loads waiting for host memory that cannot both fit would wait for each other: the
     * later one ends its start, to start again, and the earlier one keeps waiting. */
    static void later_host_wait_gives_way() {
        FleetConfig config;
        REQUIRE_EQ(parse("models:\n  a:\n    model: /m/a.rad\n  b:\n    model: /m/b.rad\n",
                         "wait-order.yaml", &config), RAD_OK);
        Fleet fleet(config);
        Fleet::Model* a = fleet.find("a");
        Fleet::Model* b = fleet.find("b");
        REQUIRE(a != nullptr && b != nullptr);
        a->wait_since_ns.store(1);
        a->waiting_host.store(true);
        b->wait_since_ns.store(2);
        CHECK(fleet.host_wait_ahead(*b));
        CHECK(!fleet.host_wait_ahead(*a));
        /* Short now, since a counts on all of it, but there once a is in and may be unloaded. */
        if (host_available() < fleet.host_floor_ + ((int64_t)1 << 30)) {
            radtest::skip("needs a host with more than its floor free");
            return;
        }
        constexpr int64_t taken = (int64_t)1 << 50;
        a->pools_held.store(taken);
        fleet.host_reserve_.store(taken);
        CHECK(!fleet.load_host_room(*b, 1, 0, /*reserve=*/true));
        CHECK(b->room_retry.load());
        CHECK_EQ(b->pools_held.load(), 0);
        CHECK_EQ(fleet.host_reserve_.load(), taken);
        a->waiting_host.store(false);
        CHECK(!fleet.host_wait_ahead(*b));
    }

    /* A load that could not have its host memory with every model it may take from unloaded
     * fails at once with the figures, without giving way to an earlier waiter; what a pinned
     * model counts on is no room for it. */
    static void never_fitting_load_fails_at_once() {
        FleetConfig config;
        REQUIRE_EQ(parse("models:\n  a:\n    model: /m/a.rad\n  b:\n    model: /m/b.rad\n",
                         "never-fits.yaml", &config), RAD_OK);
        Fleet fleet(config);
        Fleet::Model* a = fleet.find("a");
        Fleet::Model* b = fleet.find("b");
        REQUIRE(a != nullptr && b != nullptr);
        a->wait_since_ns.store(1);
        a->waiting_host.store(true);
        b->wait_since_ns.store(2);
        constexpr int64_t too_much = (int64_t)1 << 60;
        CHECK(!fleet.load_host_room(*b, too_much, 0, /*reserve=*/true));
        CHECK(!b->room_retry.load());
        CHECK_EQ(fleet.host_reserve_.load(), 0);
        CHECK(b->no_room.find("could ever be made free") != std::string::npos);
        a->pools_held.store(too_much);
        a->entry.priority = b->entry.priority + 1;
        if (host_available() >= fleet.host_floor_ + ((int64_t)1 << 30)) {
            CHECK(fleet.never_fits(*b, 1).empty());
            bool perm = true;
            CHECK(!fleet.never_fits(*b, 1, &perm).empty());
            CHECK(!perm);
        }
        a->pinned.store(true);
        bool perm = false;
        CHECK(!fleet.never_fits(*b, 1, &perm).empty());
        CHECK(perm);
        CHECK(!fleet.never_fits(*b, 1).empty());
    }
};

struct FleetReloadTestAccess {
    static void reload_restates_metadata() {
        const std::string path = radtest::tmp_path("fleet-reload-metadata.yaml");
        const std::string head = "server: {host: 127.0.0.1, port: 0}\nmodels:\n";
        FleetConfig cfg;
        REQUIRE_EQ(parse(head + "  q: {model: /m/q.rad, aliases: [chat], metadata: {tier: slow}}\n",
                         "reload-metadata.yaml", &cfg), RAD_OK);
        cfg.path = path;
        Fleet fleet(cfg);
        for (const auto& e : cfg.models)
            fleet.front_.add(e.name, e.aliases, cfg.load_timeout_ms, false, {}, false,
                             e.cfg.max_ctx, false, {}, {}, e.metadata);
        std::thread serve([&] { fleet.front_.run(); });
        for (int i = 0; i < 200 && !fleet.front_.port(); ++i)
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        REQUIRE(fleet.front_.port() > 0);
        httplib::Client client("127.0.0.1", fleet.front_.port());
        auto metadata = [&](const char* id) {
            const auto r = client.Get(std::string("/v1/models/") + id);
            if (!r || r->status != 200) return std::string("unanswered");
            const json card = json::parse(r->body, nullptr, false);
            return card.contains("metadata") ? card["metadata"].dump() : std::string();
        };
        CHECK_EQ(metadata("chat"), "{\"tier\":\"slow\"}");

        std::ofstream(path) << head << "  q: {model: /m/q.rad, aliases: [chat], metadata: {tier: fast}}\n"
                                       "  coding: {pool: [q], metadata: {tier: any},"
                                       " request-defaults: {num_inference_steps: 4}}\n";
        CHECK(fleet.reload().empty());
        CHECK_EQ(metadata("chat"), "{\"tier\":\"fast\"}");
        CHECK_EQ(metadata("coding"), "{\"tier\":\"any\"}");
        if (const auto r = client.Get("/v1/models/coding"))
            CHECK_EQ(json::parse(r->body, nullptr, false)["request_defaults"].dump(),
                     "{\"num_inference_steps\":4}");
        else CHECK(false);

        std::ofstream(path) << head << "  q: {model: /m/q.rad, aliases: [chat]}\n";
        CHECK(fleet.reload().empty());
        CHECK_EQ(metadata("q"), "");
        fleet.front_.stop();
        serve.join();
    }
};

struct FleetClaimTestAccess {
    static std::unique_ptr<Fleet> fleet_of(const std::string& yaml) {
        FleetConfig cfg;
        CHECK_EQ(parse(yaml, "claim.yaml", &cfg), RAD_OK);
        auto fleet = std::make_unique<Fleet>(cfg);
        fleet->cards_ = { 0, 1 };
        fleet->auto_cards_ = { 0, 1 };
        return fleet;
    }
    static bool alone(Fleet& fleet, const char* name, const std::vector<int>& cards) {
        CHECK(fleet.find(name) != nullptr);
        return fleet.cards_to_itself(name, cards);
    }

    static void cards_to_itself_follows_groups_and_cards() {
        auto f = fleet_of("models:\n  a: {model: /m/a.rad}\n  b: {model: /m/b.rad}\n");
        CHECK(!alone(*f, "a", { 0 }));
        f = fleet_of("groups:\n  one: {exclusive: [a, b]}\n"
                     "models:\n  a: {model: /m/a.rad}\n  b: {model: /m/b.rad}\n");
        CHECK(alone(*f, "a", { 0 }));
        CHECK(alone(*f, "b", { 0, 1 }));
        f = fleet_of("groups:\n  one: {exclusive: [a, b]}\n"
                     "models:\n  a: {model: /m/a.rad}\n  b: {model: /m/b.rad}\n"
                     "  c: {model: /m/c.rad}\n");
        CHECK(!alone(*f, "a", { 0 }));
        f = fleet_of("groups:\n  one: {exclusive: [a, b]}\n"
                     "models:\n  a: {model: /m/a.rad, cards: [0]}\n  b: {model: /m/b.rad, cards: [0]}\n"
                     "  c: {model: /m/c.rad, cards: [1]}\n");
        CHECK(alone(*f, "a", { 0 }));
        CHECK(alone(*f, "c", { 1 }));
        f = fleet_of("models:\n  a: {model: /m/a.rad, cards: [0]}\n  b: {model: /m/b.rad, cards: [1]}\n");
        CHECK(alone(*f, "a", { 0 }));
        CHECK(alone(*f, "b", { 1 }));
        f = fleet_of("models:\n  a: {model: /m/a.rad, cards: [0]}\n  b: {model: /m/b.rad}\n");
        CHECK(!alone(*f, "a", { 0 }));
        CHECK(!alone(*f, "b", { 0 }));
        CHECK(alone(*f, "b", { 1 }));
        CHECK(!alone(*f, "b", { 0, 1 }));
        f = fleet_of("groups:\n  pair: {together: [a, b]}\n"
                     "models:\n  a: {model: /m/a.rad}\n  b: {model: /m/b.rad}\n");
        CHECK(!alone(*f, "a", { 0 }));
        f = fleet_of("groups:\n  one: {exclusive: [a, b]}\n  two: {exclusive: [b, c]}\n"
                     "models:\n  a: {model: /m/a.rad}\n  b: {model: /m/b.rad}\n"
                     "  c: {model: /m/c.rad}\n");
        CHECK(!alone(*f, "a", { 0 }));
        CHECK(alone(*f, "b", { 0 }));
    }

    static bool room_for_test(int64_t bytes) {
        RadDeviceProps p{};
        if (rad_dev_props(0, &p) != RAD_OK || dev_integrated(0) || p.vram_free < bytes) {
            radtest::skip("needs a discrete device with free VRAM");
            return false;
        }
        return true;
    }
    static int64_t grant_of(const std::string& yaml, int64_t need, int64_t want) {
        FleetConfig cfg;
        CHECK_EQ(parse(yaml, "claim-grant.yaml", &cfg), RAD_OK);
        Fleet fleet(cfg);
        for (const auto& entry : cfg.models)
            fleet.front_.add(entry.name, {}, cfg.load_timeout_ms, false);
        fleet.cards_ = { 0 };
        fleet.auto_cards_ = { 0 };
        Fleet::Model* m = fleet.find("a");
        CHECK(m != nullptr);
        if (!m) return -1;
        m->warm.store(true);
        VramAsk ask;
        ask.cards = { 0 };
        ask.need = need;
        ask.want = want;
        VramGrant granted{};
        std::string why;
        CHECK_EQ(fleet.grant(*m, ask, &granted, &why), (int)RAD_OK);
        CHECK(m->claim == granted.common || m->claim == need);
        CHECK(m->claim <= granted.common);
        return granted.common;
    }

    static void grant_gives_want_to_a_model_alone_on_its_cards() {
        constexpr int64_t MiB = (int64_t)1 << 20;
        if (!room_for_test(2048 * MiB)) return;
        const std::string excl = "groups:\n  one: {exclusive: [a, b]}\n"
                                 "models:\n  a: {model: /m/a.rad}\n  b: {model: /m/b.rad}\n";
        CHECK_EQ(grant_of(excl, 256 * MiB, 1024 * MiB), 1024 * MiB);
        CHECK_EQ(grant_of("models:\n  a: {model: /m/a.rad}\n  b: {model: /m/b.rad}\n", 256 * MiB,
                          1024 * MiB),
                 256 * MiB);
        RadDeviceProps p{};
        REQUIRE_EQ(rad_dev_props(0, &p), RAD_OK);
        const int64_t most = grant_of(excl, 256 * MiB, p.vram_bytes * 2);
        CHECK(most > 256 * MiB);
        CHECK(most <= p.vram_free - 256 * MiB);
        CHECK_EQ(grant_of("groups:\n  one: {exclusive: [a, b]}\n"
                          "models:\n  a: {model: /m/a.rad, gpu-memory-mib: 512}\n"
                          "  b: {model: /m/b.rad}\n",
                          256 * MiB, 1024 * MiB),
                 512 * MiB);
    }
};

struct FleetSwapHoldTestAccess {
    struct Fixture {
        std::unique_ptr<Fleet> fleet;
        std::unique_ptr<server::Server> srv;
        Fleet::Model* primary = nullptr;
        Fleet::Model* secondary = nullptr;
    };

    static void init_fixture(const std::string& extra_scheduler, Fixture* f) {
        std::string yaml;
        if (!extra_scheduler.empty()) yaml += "scheduler: {" + extra_scheduler + "}\n";
        yaml += "models:\n  primary:\n    model: /m/primary.rad\n  secondary:\n    model: /m/secondary.rad\n";
        FleetConfig config;
        REQUIRE_EQ(parse(yaml, "swap-hold.yaml", &config), RAD_OK);
        f->fleet = std::make_unique<Fleet>(config);
        for (const auto& entry : config.models)
            f->fleet->front_.add(entry.name, {}, config.load_timeout_ms, false);
        f->srv = std::make_unique<server::Server>(server::Deps{}, server::ServerOptions{});
        f->fleet->front_.attach("primary", {}, f->srv.get());
        f->primary = f->fleet->find("primary");
        f->secondary = f->fleet->find("secondary");
        REQUIRE(f->primary != nullptr);
        REQUIRE(f->secondary != nullptr);
        f->primary->engine = std::make_shared<Engine>(f->primary->entry.cfg);
        f->primary->resident = true;
        f->primary->cards = { 0 };
        f->primary->on_ns = 1;
    }

    static void off_by_default() {
        Fixture f;
        init_fixture("", &f);
        auto lease = f.fleet->front_.hold_active_job(f.srv.get());
        REQUIRE(bool(lease));
        const uint64_t now = rad_mono_ns();
        const auto act = f.fleet->front_.activity("primary");
        CHECK_EQ(act.leases, 1);
        CHECK(!f.fleet->in_quantum(*f.primary, act, now));
        CHECK(!f.fleet->swap_held(*f.primary, act, f.secondary, now));
        const std::vector<Resident> res = f.fleet->residents(f.secondary);
        REQUIRE_EQ(res.size(), 1u);
        CHECK(res[0].busy);
        CHECK(!res[0].keep);
        CHECK_EQ(f.fleet->passing_on(*f.secondary, { { 0, 1 } }), 0);
    }

    static void holds_busy_until_idle_or_limit() {
        Fixture f;
        init_fixture("swap-hold: 5s", &f);
        auto lease = f.fleet->front_.hold_active_job(f.srv.get());
        REQUIRE(bool(lease));
        {
            const uint64_t now = rad_mono_ns();
            const auto act = f.fleet->front_.activity("primary");
            CHECK(f.fleet->swap_held(*f.primary, act, f.secondary, now));
            const std::vector<Resident> res = f.fleet->residents(f.secondary);
            REQUIRE_EQ(res.size(), 1u);
            CHECK(res[0].keep);
            CHECK_EQ(f.fleet->passing_on(*f.secondary, { { 0, 1 } }), 2);
        }
        {
            const uint64_t now = rad_mono_ns();
            f.secondary->wait_since_ns.store(now - 4000000000ull, std::memory_order_relaxed);
            const auto act = f.fleet->front_.activity("primary");
            CHECK(f.fleet->swap_held(*f.primary, act, f.secondary, now));
            CHECK_EQ(f.fleet->passing_on(*f.secondary, { { 0, 1 } }), 2);
        }
        {
            const uint64_t now = rad_mono_ns();
            f.secondary->wait_since_ns.store(now - 5000000000ull, std::memory_order_relaxed);
            const auto act = f.fleet->front_.activity("primary");
            CHECK(!f.fleet->swap_held(*f.primary, act, f.secondary, now));
            const std::vector<Resident> res = f.fleet->residents(f.secondary);
            REQUIRE_EQ(res.size(), 1u);
            CHECK(!res[0].keep);
            CHECK_EQ(f.fleet->passing_on(*f.secondary, { { 0, 1 } }), 0);
        }
        {
            const uint64_t now = rad_mono_ns();
            f.secondary->wait_since_ns.store(now - 1000000000ull, std::memory_order_relaxed);
            lease.reset();
            const auto act = f.fleet->front_.activity("primary");
            CHECK_EQ(act.leases, 0);
            CHECK(!f.fleet->swap_held(*f.primary, act, f.secondary, now));
            const std::vector<Resident> res = f.fleet->residents(f.secondary);
            REQUIRE_EQ(res.size(), 1u);
            CHECK(!res[0].busy);
            CHECK(!res[0].keep);
            CHECK_EQ(f.fleet->passing_on(*f.secondary, { { 0, 1 } }), 0);
        }
    }

    static void holds_queued_waiters_without_lease() {
        Fixture f;
        init_fixture("swap-hold: 5s", &f);
        const uint64_t now = rad_mono_ns();
        f.secondary->wait_since_ns.store(now - 1000000000ull, std::memory_order_relaxed);
        server::Front::Activity queued{};
        queued.leases = 0;
        queued.waiting = 1;
        CHECK(f.fleet->swap_held(*f.primary, queued, f.secondary, now));
        f.secondary->wait_since_ns.store(now - 5000000000ull, std::memory_order_relaxed);
        CHECK(!f.fleet->swap_held(*f.primary, queued, f.secondary, now));
    }

    /* As its op ends, a cancel from a client that left keeps a model that came in; an unload's
     * unloads it. */
    static void finished_cancel_keeps_or_unloads() {
        Fixture f;
        init_fixture("", &f);
        /* A stopped restore leaves the model parked, and the Front says so. */
        f.primary->parked = true;
        f.fleet->front_.detach("primary", 0);
        f.fleet->front_.loading("primary");
        f.primary->cancel.store(Fleet::kCancelStopped);
        f.fleet->finish_cancel(*f.primary);
        CHECK(f.primary->engine != nullptr);
        CHECK(f.fleet->front_.activity("primary").state == server::Front::State::Parked);
        CHECK_EQ(f.primary->cancels, 1);
        f.primary->cancels = 0;
        f.primary->parked = false;
        f.fleet->front_.attach("primary", {}, f.srv.get());
        f.primary->cancel.store(Fleet::kCancelUnwanted);
        f.fleet->finish_cancel(*f.primary);
        CHECK(f.primary->engine != nullptr);
        CHECK(f.primary->resident);
        CHECK_EQ(f.primary->cancels, 0);
        CHECK_EQ(f.primary->cancel.load(), (int)Fleet::kCancelNone);
        f.primary->cancel.store(Fleet::kCancelAlways);
        f.fleet->finish_cancel(*f.primary);
        CHECK(f.primary->engine == nullptr);
        CHECK(!f.primary->resident);
        CHECK_EQ(f.primary->cancels, 1);
        CHECK(f.fleet->front_.activity("primary").state == server::Front::State::Cold);
    }

    static void skips_pinned_and_parked() {
        Fixture f;
        init_fixture("swap-hold: 5s", &f);
        auto lease = f.fleet->front_.hold_active_job(f.srv.get());
        REQUIRE(bool(lease));
        const uint64_t now = rad_mono_ns();
        const auto act = f.fleet->front_.activity("primary");
        f.primary->entry.pin = true;
        f.primary->pinned.store(true, std::memory_order_release);
        CHECK(!f.fleet->swap_held(*f.primary, act, f.secondary, now));
        CHECK_EQ(f.fleet->passing_on(*f.secondary, { { 0, 1 } }), 0);
        f.primary->entry.pin = false;
        f.primary->pinned.store(false, std::memory_order_release);
        f.primary->parked = true;
        CHECK(!f.fleet->swap_held(*f.primary, act, f.secondary, now));
        f.primary->parked = false;
        CHECK(!f.fleet->swap_held(*f.primary, act, nullptr, now));
    }

    static void make_host_room_honors_swap_hold() {
        Fixture f;
        init_fixture("swap-hold: 5s", &f);
        auto lease = f.fleet->front_.hold_active_job(f.srv.get());
        REQUIRE(bool(lease));
        const uint64_t now = rad_mono_ns();
        f.secondary->wait_since_ns.store(now - 1000000000ull, std::memory_order_relaxed);
        const int64_t huge = (int64_t)1 << 50;
        CHECK(!f.fleet->make_host_room(huge, f.secondary, true, true, true));
        CHECK(f.primary->resident);
        CHECK(f.primary->engine != nullptr);
        f.secondary->wait_since_ns.store(now - 5000000000ull, std::memory_order_relaxed);
        CHECK(!f.fleet->make_host_room(huge, f.secondary, true, true, true));
        CHECK(!f.primary->resident);
    }

    static void reload_updates_swap_hold() {
        const std::string path = radtest::tmp_path("fleet-swap-hold-reload.yaml");
        auto make_yaml = [](const std::string& sched) {
            return "scheduler: {" + sched + "}\n"
                   "models:\n  primary:\n    model: /m/primary.rad\n"
                   "  secondary:\n    model: /m/secondary.rad\n";
        };
        FleetConfig cfg;
        REQUIRE_EQ(parse(make_yaml("swap-hold: 0"), "swap-hold-reload.yaml", &cfg), RAD_OK);
        cfg.path = path;
        Fleet fleet(cfg);
        for (const auto& entry : cfg.models)
            fleet.front_.add(entry.name, entry.aliases, cfg.load_timeout_ms, false);
        CHECK_EQ(fleet.fc_.swap_hold_ms, 0);
        { std::ofstream(path) << make_yaml("swap-hold: 15s"); }
        CHECK(fleet.reload().empty());
        CHECK_EQ(fleet.fc_.swap_hold_ms, 15000);
    }

    static void wait_clock_reentrant_across_sequential_waits() {
        std::atomic<uint64_t> stamp{ 0 };
        {
            std::optional<WaitClock> outer;
            outer.emplace(stamp);
            const uint64_t first = stamp.load(std::memory_order_relaxed);
            CHECK(first > 0);
            { const WaitClock phase1(stamp); CHECK_EQ(stamp.load(std::memory_order_relaxed), first); }
            CHECK_EQ(stamp.load(std::memory_order_relaxed), first);
            { const WaitClock phase2(stamp); CHECK_EQ(stamp.load(std::memory_order_relaxed), first); }
            CHECK_EQ(stamp.load(std::memory_order_relaxed), first);
        }
        CHECK_EQ(stamp.load(std::memory_order_relaxed), 0u);
    }

    static void together_group_preserves_keep_from_non_first_member() {
        const std::string yaml =
            "scheduler: {swap-hold: 5s}\n"
            "groups:\n  pair: {together: [primary, secondary]}\n"
            "models:\n  primary:\n    model: /m/primary.rad\n"
            "  secondary:\n    model: /m/secondary.rad\n"
            "  tertiary:\n    model: /m/tertiary.rad\n";
        FleetConfig config;
        REQUIRE_EQ(parse(yaml, "together-keep.yaml", &config), RAD_OK);
        Fleet fleet(config);
        for (const auto& entry : config.models)
            fleet.front_.add(entry.name, {}, config.load_timeout_ms, false);
        server::Server srv1(server::Deps{}, server::ServerOptions{});
        server::Server srv2(server::Deps{}, server::ServerOptions{});
        fleet.front_.attach("primary", {}, &srv1);
        fleet.front_.attach("secondary", {}, &srv2);
        Fleet::Model* primary = fleet.find("primary");
        Fleet::Model* secondary = fleet.find("secondary");
        Fleet::Model* tertiary = fleet.find("tertiary");
        REQUIRE(primary != nullptr && secondary != nullptr && tertiary != nullptr);
        primary->engine = std::make_shared<Engine>(primary->entry.cfg);
        primary->resident = true; primary->cards = { 0 }; primary->on_ns = 1;
        secondary->engine = std::make_shared<Engine>(secondary->entry.cfg);
        secondary->resident = true; secondary->cards = { 0 }; secondary->on_ns = 1;
        auto lease = fleet.front_.hold_active_job(&srv2);
        REQUIRE(bool(lease));
        const std::vector<Resident> res = fleet.residents(tertiary);
        REQUIRE_EQ(res.size(), 1u);
        CHECK_EQ(res[0].members.size(), 2u);
        CHECK(res[0].busy);
        CHECK(res[0].keep);
    }

    /* Audit 51 (50857d73): make_host_room() MUST NEVER unload parked models that are pinned,
     * higher priority than `keep`, or `together` partners of `keep`. */
    static void make_host_room_protects_pinned_high_priority_and_together_parked() {
        const std::string yaml =
            "groups:\n  pair: {together: [requester, partner]}\n"
            "models:\n"
            "  requester:\n    model: /m/req.rad\n    priority: 5\n"
            "  partner:\n    model: /m/part.rad\n    priority: 1\n"
            "  vip:\n    model: /m/vip.rad\n    priority: 10\n"
            "  pinned:\n    model: /m/pin.rad\n    priority: 1\n    pin: true\n"
            "  expendable:\n    model: /m/exp.rad\n    priority: 1\n";
        FleetConfig cfg;
        REQUIRE_EQ(parse(yaml, "host-room-protect.yaml", &cfg), RAD_OK);
        Fleet fleet(cfg);
        for (const auto& e : cfg.models)
            fleet.front_.add(e.name, {}, cfg.load_timeout_ms, false);

        auto setup_parked = [&](const char* name, uint64_t parked_ns) -> Fleet::Model* {
            Fleet::Model* m = fleet.find(name);
            if (!m) { CHECK(m != nullptr); return nullptr; }
            m->engine = std::make_shared<Engine>(m->entry.cfg);
            m->resident = false;
            m->parked = true;
            m->parked_ns = parked_ns;
            m->pinned.store(m->entry.pin, std::memory_order_release);
            return m;
        };
        Fleet::Model* req     = fleet.find("requester");
        Fleet::Model* partner = setup_parked("partner", 10);
        Fleet::Model* vip     = setup_parked("vip", 20);
        Fleet::Model* pinned  = setup_parked("pinned", 30);
        Fleet::Model* exp     = setup_parked("expendable", 40);
        REQUIRE(req != nullptr && partner != nullptr && vip != nullptr &&
                pinned != nullptr && exp != nullptr);

        const int64_t huge = (int64_t)1 << 50;
        (void)fleet.make_host_room(huge, req, /*force=*/true, /*unload_parked=*/true, /*unload_live=*/false);
        CHECK(partner->engine != nullptr);  /* together partner protected */
        CHECK(vip->engine != nullptr);      /* higher priority protected */
        CHECK(pinned->engine != nullptr);   /* pinned model protected */
        CHECK(exp->engine == nullptr);      /* expendable parked model unloaded */
    }

    /* Audit 51 (50857d73): make_room() must refuse destructive emptying when another model holds
     * an active Reservation touching the requested card. */
    static void make_room_refuses_empty_when_other_reservation_exists() {
        Fixture f;
        init_fixture("", &f);
        f.fleet->cards_ = { 0 };
        Fleet::Model* other = f.fleet->find("secondary");
        REQUIRE(other != nullptr);
        {
            std::lock_guard<std::mutex> lk(f.fleet->mu_);
            Fleet::Reservation r;
            r.m = f.primary;
            r.claim = (int64_t)1 << 30;
            r.cards = { 0 };
            f.fleet->reserved_.push_back(r);
        }
        std::string why;
        const int rc = f.fleet->make_room(*other, { { 0, (int64_t)1 << 50 } }, &why);
        CHECK_EQ(rc, (int)RAD_E_NOMEM);
        CHECK(f.primary->resident);
        CHECK(f.primary->engine != nullptr);
    }

    /* Audit 51 (50857d73): concurrent last_used_ns / on_ns updates ahead of `now` must not
     * underflow uint64_t subtraction in ttl_tick() and prematurely evict live models. */
    static void ttl_tick_survives_future_timestamps_without_underflow() {
        const std::string yaml =
            "models:\n"
            "  primary:\n    model: /m/p.rad\n    ttl: 60s\n";
        FleetConfig cfg;
        REQUIRE_EQ(parse(yaml, "ttl-underflow.yaml", &cfg), RAD_OK);
        Fleet fleet(cfg);
        fleet.front_.add("primary", {}, cfg.load_timeout_ms, false);
        server::Server srv(server::Deps{}, server::ServerOptions{});
        fleet.front_.attach("primary", {}, &srv);
        Fleet::Model* m = fleet.find("primary");
        REQUIRE(m != nullptr);
        m->engine = std::make_shared<Engine>(m->entry.cfg);
        m->resident = true;
        m->cards = { 0 };
        /* Stamp on_ns far in the future to exercise unsigned underflow guard. */
        m->on_ns = rad_mono_ns() + 60000000000ull;
        fleet.ttl_tick();
        CHECK(m->resident);
        CHECK(m->engine != nullptr);
    }

    static void grant_caps_oversized_kv_one_and_ignores_parked_models() {
        RadDeviceProps p{};
        if (rad_dev_props(0, &p) != RAD_OK || p.vram_bytes <= (4ll << 30)) {
            radtest::skip("needs a device with >4 GiB reported VRAM");
            return;
        }
        Fixture f;
        init_fixture("", &f);
        f.fleet->cards_ = { 0 };
        /* Leave primary parked on card 0; a parked model holds no VRAM and must not block
         * try_empty_card_cap() when secondary's kv_one pushes claim past physical VRAM. */
        f.primary->resident = false;
        f.primary->parked = true;
        f.primary->cards = { 0 };
        f.secondary->warm.store(true);

        const int64_t hard = std::min<int64_t>(p.vram_bytes / 4, 2ll << 30);
        VramAsk ask;
        ask.cards = { 0 };
        ask.kv_fixed = 0;
        ask.kv_one = p.vram_bytes;
        ask.kv_ceiling = p.vram_bytes;
        ask.need = hard + ask.kv_one;
        ask.want = ask.need;

        VramGrant granted;
        std::string why;
        const int rc = f.fleet->grant(*f.secondary, ask, &granted, &why);
        CHECK_EQ(rc, (int)RAD_OK);
        CHECK(granted.common > hard);
        CHECK(granted.common <= p.vram_bytes);
        CHECK(!f.secondary->room_retry.load());
    }

    static void asymmetric_reservation_and_park_accounting() {
        Fixture f;
        init_fixture("", &f);
        const int64_t gib = 1ll << 30;
        Fleet::Reservation r;
        r.m = f.primary;
        r.cards = { 1, 0 };
        r.claim = 8 * gib;
        r.expert_extra = { 0, 2 * gib };
        f.fleet->reserved_.push_back(r);
        CHECK_EQ(f.fleet->pending_on(0), 10 * gib);
        CHECK_EQ(f.fleet->pending_on(1), 8 * gib);
        CHECK_EQ(f.fleet->pending_on(2), 0);
        f.fleet->reserved_.front().claim = 0;
        CHECK_EQ(f.fleet->pending_on(0), 0);

        auto& m = *f.primary;
        m.cards = { 1, 0 };
        m.card_charge = { { 0, 10 * gib }, { 1, 8 * gib } };
        m.parked = true;
        m.out = { { 0, 6 * gib }, { 1, gib } };
        CHECK_EQ(m.most_on(), 7 * gib);
        m.parked = false;
        m.out.clear();
        CHECK_EQ(m.most_on(), 10 * gib);
    }

    static void grant_does_not_retry_when_hard_floor_exceeds_card() {
        RadDeviceProps p{};
        if (rad_dev_props(0, &p) != RAD_OK || p.vram_bytes <= (4ll << 30)) {
            radtest::skip("needs a device with >4 GiB reported VRAM");
            return;
        }
        Fixture f;
        init_fixture("", &f);
        f.fleet->cards_ = { 0 };
        f.primary->starting.store(true);
        {
            std::lock_guard<std::mutex> lk(f.fleet->mu_);
            Fleet::Reservation r;
            r.m = f.primary;
            r.claim = 1ll << 30;
            r.cards = { 0 };
            f.fleet->reserved_.push_back(r);
        }
        f.secondary->warm.store(true);

        VramAsk ask;
        ask.cards = { 0 };
        ask.need = p.vram_bytes + (4ll << 30);
        ask.want = ask.need;

        VramGrant granted;
        std::string why;
        const int rc = f.fleet->grant(*f.secondary, ask, &granted, &why);
        CHECK_EQ(rc, (int)RAD_E_NOMEM);
        CHECK(!f.secondary->room_retry.load());
    }

    static void exclusive_partner_yields_and_waiting_host_passing_on() {
        const std::string yaml =
            "groups:\n  ex: {exclusive: [alpha, beta]}\n"
            "models:\n  alpha:\n    model: /m/alpha.rad\n"
            "  beta:\n    model: /m/beta.rad\n";
        FleetConfig config;
        REQUIRE_EQ(parse(yaml, "exclusive-race.yaml", &config), RAD_OK);
        Fleet fleet(config);
        Fleet::Model* a = fleet.find("alpha");
        Fleet::Model* b = fleet.find("beta");
        REQUIRE(a != nullptr && b != nullptr);

        /* Both enter kLoad concurrently with the same priority and wait timestamp: exactly one
         * must yield (strict total order on name), preventing mutual livelock. */
        a->op.store(Fleet::kLoad);
        b->op.store(Fleet::kLoad);
        a->wait_since_ns.store(1000);
        b->wait_since_ns.store(1000);
        CHECK(!fleet.exclusive_partner_yields(*a));
        CHECK(fleet.exclusive_partner_yields(*b));

        /* When beta is blocked in load_host_room (waiting_host) holding no pools, alpha sees
         * passing_on == 0 (beta is yielding) rather than spinning on beta as an active loader. */
        b->waiting_host.store(true);
        b->pools_held = 0;
        const std::map<int, int64_t> need = { { 0, 1ll << 30 } };
        CHECK_EQ(fleet.passing_on(*a, need), 0);

        /* Once beta actually holds host pools, alpha yields to it so the two never race. */
        b->pools_held = 1ll << 30;
        CHECK(fleet.exclusive_partner_yields(*a));
        CHECK(!fleet.exclusive_partner_yields(*b));
    }
};

struct FleetQueuePolicyTestAccess {
    static void queue_reserve_zero_and_hws_cap() {
        const std::string path = radtest::tmp_path("fleet-queue-reserve-zero.yaml");
        const std::string zero_yaml = "memory:\n  queue-reserve: 0\nmodels:\n  a:\n    model: /m/a.rad\n";
        std::ofstream(path) << zero_yaml;
        FleetConfig fc0;
        REQUIRE_EQ(parse(zero_yaml, path, &fc0), RAD_OK);
        Fleet fleet0(fc0);
        CHECK_EQ(fleet0.queue_reserve_, 0);
        CHECK_EQ(fleet0.queue_keep_, 0);
        FleetConfig nf;
        CHECK(!fleet0.check("memory:\n  queue-reserve: 1\nmodels:\n  a:\n    model: /m/a.rad\n", path, &nf).empty());

        const std::string unset_yaml = "models:\n  a:\n    model: /m/a.rad\n";
        FleetConfig fcu;
        REQUIRE_EQ(parse(unset_yaml, path, &fcu), RAD_OK);
        Fleet fleet_unset(fcu);
        CHECK_EQ(fleet_unset.queue_reserve_, kReserveQueues);
        CHECK(!fleet_unset.check(zero_yaml, path, &nf).empty());

        const int64_t plenty = 16ll * kQueueBytes;
        /* gfx1030 (hws_cap = 8): never speculatively pre-open to 8. */
        CHECK_EQ(queues_to_reopen(0, 0, 8, 8, plenty), 7);
        CHECK_EQ(queues_to_reopen(6, 0, 1, 8, plenty), 1);
        CHECK_EQ(queues_to_reopen(7, 0, 1, 8, plenty), 0);
        CHECK_EQ(queues_to_reopen(0, 0, 0, 8, plenty), 0);
        /* gfx1030 with amdgpu.num_kcq=2 (hws_cap = 14): caps at 13. */
        CHECK_EQ(queues_to_reopen(6, 0, 8, 14, plenty), 7);
        /* MES / host (hws_cap = 0): uncapped up to kMaxQueuesAhead. */
        CHECK_EQ(queues_to_reopen(0, 0, 8, 0, plenty), 8);
        CHECK_EQ(queues_to_reopen(0, 0, 24, 0, 32ll * kQueueBytes), 24);
        /* Room-limited. */
        CHECK_EQ(queues_to_reopen(0, 0, 8, 0, kQueueBytes), 1);

        /* High-priority fallback on pre-MES HWS cards. */
        CHECK(!dev_downgrade_high_priority(3, 8, nullptr));
        CHECK(!dev_downgrade_high_priority(6, 8, nullptr));
        CHECK(dev_downgrade_high_priority(7, 8, nullptr));
        CHECK(dev_downgrade_high_priority(8, 8, nullptr));
        CHECK(!dev_downgrade_high_priority(7, 0, nullptr));
        CHECK(dev_downgrade_high_priority(0, 0, "0"));
        CHECK(!dev_downgrade_high_priority(7, 8, "1"));
    }
};

}  // namespace
}  // namespace rad::fleet

TEST(cards_to_itself_follows_groups_and_cards) {
    rad::fleet::FleetClaimTestAccess::cards_to_itself_follows_groups_and_cards();
}
TEST(grant_gives_want_to_a_model_alone_on_its_cards) {
    rad::fleet::FleetClaimTestAccess::grant_gives_want_to_a_model_alone_on_its_cards();
}
TEST(check_validates_candidate_text_without_touching_file_or_fleet) {
    rad::fleet::FleetConfigCheckTestAccess::exercise();
}
TEST(host_floor_is_the_host_margin) {
    rad::fleet::FleetHostFloorTestAccess::floor_is_the_host_margin();
}
TEST(reclaim_host_room_evicts_parked_without_reserving) {
    rad::fleet::FleetHostFloorTestAccess::reclaim_host_room_evicts_parked_without_reserving();
}
TEST(automatic_host_fill_waits_for_active_responses_then_resumes_when_idle) {
    rad::fleet::FleetHostFillTestAccess::fill_waits_for_serving();
}
TEST(cancelled_load_stays_cold) {
    rad::fleet::FleetLoadCancelTestAccess::cancelled_load_stays_cold();
}
TEST(unwanted_cancel_spares_demanded_load) {
    rad::fleet::FleetLoadCancelTestAccess::unwanted_cancel_spares_demanded_load();
}
TEST(late_cancel_is_seen_as_the_op_ends) {
    rad::fleet::FleetLoadCancelTestAccess::late_cancel_is_seen_as_the_op_ends();
}
TEST(load_that_starts_again_is_asked_for_once_idle) {
    rad::fleet::FleetLoadRetryTestAccess::asks_again_once_idle();
}
TEST(exclusive_partner_waits_its_turn) {
    rad::fleet::FleetLoadRetryTestAccess::exclusive_partner_waits_its_turn();
}
TEST(idle_history_tracks_vram_and_skips_sensors_during_suspend) {
    rad::fleet::FleetMemoryTestAccess::passive_card_status();
}
TEST(deferred_card_reclaim_rechecks_ownership_after_concurrent_operations) {
    rad::fleet::FleetMemoryTestAccess::deferred_reclaim();
}
TEST(refused_unload_preserves_fleet_ownership_and_reload_configuration) {
    rad::fleet::FleetMemoryTestAccess::exercise();
}
TEST(reload_restates_metadata) {
    rad::fleet::FleetReloadTestAccess::reload_restates_metadata();
}
TEST(later_host_wait_gives_way_to_earlier) {
    rad::fleet::FleetWaitOrderTestAccess::later_host_wait_gives_way();
}
TEST(never_fitting_load_fails_at_once) {
    rad::fleet::FleetWaitOrderTestAccess::never_fitting_load_fails_at_once();
}
TEST(swap_hold_off_by_default) { rad::fleet::FleetSwapHoldTestAccess::off_by_default(); }
TEST(swap_hold_keeps_busy_model_until_idle_or_limit) { rad::fleet::FleetSwapHoldTestAccess::holds_busy_until_idle_or_limit(); }
TEST(finished_cancel_keeps_or_unloads) { rad::fleet::FleetSwapHoldTestAccess::finished_cancel_keeps_or_unloads(); }
TEST(swap_hold_holds_queued_waiters_without_lease) { rad::fleet::FleetSwapHoldTestAccess::holds_queued_waiters_without_lease(); }
TEST(swap_hold_skips_pinned_and_parked) { rad::fleet::FleetSwapHoldTestAccess::skips_pinned_and_parked(); }
TEST(swap_hold_make_host_room_honors_hold_then_unloads) { rad::fleet::FleetSwapHoldTestAccess::make_host_room_honors_swap_hold(); }
TEST(swap_hold_reload_updates_duration) { rad::fleet::FleetSwapHoldTestAccess::reload_updates_swap_hold(); }
TEST(wait_clock_is_reentrant_across_sequential_waits) { rad::fleet::FleetSwapHoldTestAccess::wait_clock_reentrant_across_sequential_waits(); }
TEST(together_group_preserves_keep_from_non_first_member) { rad::fleet::FleetSwapHoldTestAccess::together_group_preserves_keep_from_non_first_member(); }
TEST(make_host_room_protects_pinned_high_priority_and_together_parked) {
    rad::fleet::FleetSwapHoldTestAccess::make_host_room_protects_pinned_high_priority_and_together_parked();
}
TEST(make_room_refuses_empty_when_other_reservation_exists) {
    rad::fleet::FleetSwapHoldTestAccess::make_room_refuses_empty_when_other_reservation_exists();
}
TEST(ttl_tick_survives_future_timestamps_without_underflow) {
    rad::fleet::FleetSwapHoldTestAccess::ttl_tick_survives_future_timestamps_without_underflow();
}
TEST(grant_caps_oversized_kv_one_and_ignores_parked_models) {
    rad::fleet::FleetSwapHoldTestAccess::grant_caps_oversized_kv_one_and_ignores_parked_models();
}
TEST(grant_does_not_retry_when_hard_floor_exceeds_card) {
    rad::fleet::FleetSwapHoldTestAccess::grant_does_not_retry_when_hard_floor_exceeds_card();
}
TEST(queue_reserve_zero_and_hws_cap_policy) {
    rad::fleet::FleetQueuePolicyTestAccess::queue_reserve_zero_and_hws_cap();
}

TEST(asymmetric_reservation_and_park_accounting) {
    rad::fleet::FleetSwapHoldTestAccess::asymmetric_reservation_and_park_accounting();
}

TEST(exclusive_partner_yields_and_waiting_host_passing_on) {
    rad::fleet::FleetSwapHoldTestAccess::exclusive_partner_yields_and_waiting_host_passing_on();
}

RAD_TEST_MAIN()
