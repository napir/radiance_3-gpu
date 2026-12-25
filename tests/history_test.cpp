/* history_test.cpp -- the dashboard's hour of history (core/server/history.h).
 *
 *   Rows     what two consecutive /stats objects yield: instantaneous figures from one, rates from
 *            the difference, and nothing where a counter did not move
 *   Encoder  the encoder's busy share across a long pass, items a second and queue, and a gap where
 *            a counter went back
 *   Fleet    a card's telemetry, a model's state and its bytes on each card
 *   Ring     an hour is kept, a value a sample did not yield is null, and `since` cuts
 *   Requests a request is recorded once when it finishes, seen done or gone between two samples
 *   Starts   a model's counters start over with it: no rate across a restart
 *   Live     a response body carries the latest sample's object, and none for a model not open
 *
 * No server: JSON objects in, JSON out.
 */
#include "rad_test.h"

#include "server/history.h"

#include <cmath>
#include <cstdlib>
#include <string>

using namespace rad;
using namespace rad::server;

namespace {

double of(const History::Row& r, const std::string& k) {
    for (const auto& [name, v] : r)
        if (name == k) return v;
    return std::nan("");
}
bool has(const History::Row& r, const std::string& k) { return std::isfinite(of(r, k)); }

/* steps_prefill / steps_mixed stay 0 unless a test passes them: they show a sample carried prefill
 * work. */
json stats(int64_t started, double steps_decode, double step_ns_decode, double total_requests,
           double steps_prefill = 0, double steps_mixed = 0) {
    return json::parse(R"({"started_at": )" + std::to_string(started) + R"(, "decode_tps": 120.5, "prefill_tps": 900,
        "steps_prefill": )" + std::to_string(steps_prefill) + R"(, "steps_mixed": )" + std::to_string(steps_mixed) + R"(,
        "running": 2, "waiting": 1, "preempted": 0, "in_flight": 3, "prefix_hit_rate": 0.75,
        "kv_bytes_used": 4000, "kv_bytes_total": 16000, "kv_tokens_used": 1000, "kv_tokens_total": 4000, "kv_tokens_max": 6000,
        "kv_tokens_cached": 250,
        "step_ns_decode_best": 21000000, "jobs": {"running": 0, "done": 0, "last_ms": 0},
        "steps": )" + std::to_string(steps_decode) + R"(, "step_ns": )" + std::to_string(step_ns_decode) + R"(,
        "steps_decode": )" + std::to_string(steps_decode) + R"(, "step_ns_decode": )" + std::to_string(step_ns_decode) + R"(,
        "total_requests": )" + std::to_string(total_requests) + R"(,
        "draft_positions": [{"reached": )" + std::to_string(steps_decode) + R"(, "accepted": )" +
        std::to_string(steps_decode / 2) + R"(}], "requests": []})");
}

}  // namespace

TEST(one_stats_object_yields_the_instantaneous_figures_and_no_rate) {
    const History::Row r = History::model_row(stats(7, 100, 2.2e9, 10), nullptr, 0);
    CHECK_EQ(of(r, "decode"), 120.5);
    CHECK_EQ(of(r, "running"), 2.0);
    CHECK_EQ(of(r, "flight"), 3.0);
    CHECK_EQ(of(r, "hit"), 0.75);
    /* A quarter of the tokens are kept turns, so a quarter of the bytes. */
    CHECK_EQ(of(r, "kvKept"), 1000.0);
    CHECK_EQ(of(r, "kvRead"), 3000.0);
    /* The pool in tokens: held, what it holds now, and the most its carve could hold. */
    CHECK_EQ(of(r, "kvTokUsed"), 1000.0);
    CHECK_EQ(of(r, "kvTokCap"), 4000.0);
    CHECK_EQ(of(r, "kvTokMax"), 6000.0);
    CHECK_EQ(of(r, "kvTokKept"), 250.0);
    CHECK_EQ(of(r, "kvTokRead"), 750.0);
    CHECK_EQ(of(r, "stepBest"), 21.0);
    CHECK(!has(r, "step"));
    CHECK(!has(r, "reqRate"));
    CHECK(!has(r, "accept"));
}

TEST(two_stats_objects_yield_rates_over_the_time_between_them) {
    const json a = stats(7, 100, 2.2e9, 10), b = stats(7, 150, 3.3e9, 14);
    const History::Row r = History::model_row(b, &a, 2.0);
    CHECK_EQ(of(r, "reqRate"), 2.0);                 /* four requests in two seconds */
    CHECK_EQ(of(r, "step"), 22.0);                   /* 1.1e9 ns over 50 steps */
    CHECK_EQ(of(r, "accept"), 0.5);                  /* 25 accepted of 50 reached */
    CHECK_EQ(of(r, "tokStep"), 1.5);
    /* No step ran: no step time, and the counters that did not move yield no acceptance. */
    const History::Row idle = History::model_row(a, &a, 1.0);
    CHECK(!has(idle, "step"));
    CHECK(!has(idle, "accept"));
    CHECK_EQ(of(idle, "reqRate"), 0.0);
}

/* The engine's decode rate is its own recent average and holds its last value when the device stops
 * advancing: while requests decode and no decode step finished, the rate is a gap, not that value. */
TEST(a_frozen_decode_rate_is_a_gap_not_a_stale_number) {
    const json a = stats(7, 100, 2.2e9, 10);
    json frozen = stats(7, 100, 2.2e9, 10);                       /* nothing moved */
    frozen["requests"] = json::parse(R"([{"id": "r1", "state": "decode"}])");
    CHECK(!has(History::model_row(frozen, &a, 1.0), "decode"));
    CHECK_EQ(of(History::model_row(frozen, &a, 1.0), "busy"), 1.0);
    /* With nothing decoding the held average is no reading at all: the rate is 0. */
    CHECK_EQ(of(History::model_row(stats(7, 100, 2.2e9, 10), &a, 1.0), "decode"), 0.0);
    /* The engine's own zero is a reading -- idle, nothing accepted -- not a leftover. */
    json idle = stats(7, 100, 2.2e9, 10);
    idle["decode_tps"] = 0.0;
    CHECK_EQ(of(History::model_row(idle, &a, 1.0), "decode"), 0.0);
    /* One step in the interval proves the number is current. */
    CHECK_EQ(of(History::model_row(stats(7, 101, 2.22e9, 10), &a, 1.0), "decode"), 120.5);
}

TEST(a_prompt_s_prefill_rate_is_its_fresh_tokens_over_its_own_prefill_time_once) {
    json a = stats(7, 100, 2.2e9, 10), b = stats(7, 100, 2.2e9, 10);
    b["requests"] = json::parse(R"([{"id": "r1", "state": "decode", "prompt": 5000, "cached": 1000, "prefill_s": 2.0}])");
    CHECK_EQ(of(History::model_row(b, &a, 1.0), "prefillRate"), 2000.0);
    /* The next sample sees the same request past its prefill: it is counted once. */
    CHECK(!has(History::model_row(b, &b, 1.0), "prefillRate"));
}

TEST(the_encoder_figures_come_from_two_stats_objects_and_a_reset_is_a_gap) {
    json a = stats(7, 100, 2.2e9, 10), b = stats(7, 100, 2.2e9, 10);
    a["encode_items"] = 4;  a["encode_patches"] = 4000; a["encode_ns"] = 1.0e9; a["encode_pending"] = 0;
    b["encode_items"] = 6;  b["encode_patches"] = 7000; b["encode_ns"] = 2.5e9; b["encode_pending"] = 1;
    const History::Row r = History::model_row(b, &a, 2.0);
    CHECK_NEAR(of(r, "encBusy"), 0.75, 1e-12);       /* 1.5 s of encoding in two seconds */
    CHECK_EQ(of(r, "encRate"), 1.0);
    CHECK_EQ(of(r, "encPatch"), 1500.0);
    CHECK_EQ(of(r, "encWait"), 1.0);
    /* A 3 s pass read at 5 Hz: encode_ns grows as it runs, so every sample it spans reads fully
     * busy and the busy area is the pass, not one spike at its end. */
    json prev = b;
    double area = 0;
    for (int i = 1; i <= 15; ++i) {
        json cur = prev;
        cur["encode_ns"] = 2.5e9 + i * 0.2e9;
        const double v = of(History::model_row(cur, &prev, 0.2), "encBusy");
        CHECK_NEAR(v, 1.0, 1e-9);
        area += v * 0.2;
        prev = cur;
    }
    CHECK_NEAR(area, 3.0, 1e-9);
    /* A sample a little shorter than the server's clock says (sampler jitter) reads as fully busy. */
    json c = b;
    c["encode_ns"] = 2.5e9 + 0.21e9;
    CHECK_EQ(of(History::model_row(c, &b, 0.2), "encBusy"), 1.0);
    /* The counters went back without a new start: no rate, not a negative one. The queue is
     * instantaneous and still reads. */
    const History::Row back = History::model_row(a, &b, 1.0);
    CHECK(!has(back, "encBusy"));
    CHECK(!has(back, "encRate"));
    CHECK(!has(back, "encPatch"));
    CHECK_EQ(of(back, "encWait"), 0.0);
    /* A /stats object without the encoder's keys yields none of its figures. */
    const History::Row none = History::model_row(stats(7, 150, 3.3e9, 10), &a, 1.0);
    CHECK(!has(none, "encBusy"));
    CHECK(!has(none, "encWait"));
}


/* The prefill average is aged only by steps, so while the model only decodes it holds the last
 * prompt's rate: with no prompt in prefill the rate reads 0, not that value. */
TEST(a_held_prefill_rate_reads_zero_not_a_steady_throughput) {
    const json a = stats(7, 100, 2.2e9, 10);
    /* Fifty decode steps and no prefill work: the held number is a leftover; the rate is 0. */
    CHECK_EQ(of(History::model_row(stats(7, 150, 3.3e9, 10), &a, 1.0), "prefill"), 0.0);
    /* A prompt in prefill whose step has not finished yet: the rate is under way, so it stands. */
    json prefilling = stats(7, 150, 3.3e9, 10);
    prefilling["requests"] = json::parse(R"([{"id": "r1", "state": "prefill"}])");
    CHECK_EQ(of(History::model_row(prefilling, &a, 1.0), "prefill"), 900.0);
    /* One prefill-bearing step in the interval proves it is current. A mixed step carries a
     * prefill chunk as well as decode rows, so either shape licenses the figure. */
    CHECK_EQ(of(History::model_row(stats(7, 150, 3.3e9, 10, 1, 0), &a, 1.0), "prefill"), 900.0);
    CHECK_EQ(of(History::model_row(stats(7, 150, 3.3e9, 10, 0, 1), &a, 1.0), "prefill"), 900.0);
    /* The engine's own zero is a reading and always passes: the graph reads 0 through idle. */
    json idle = stats(7, 100, 2.2e9, 10);
    idle["prefill_tps"] = 0.0;
    CHECK_EQ(of(History::model_row(idle, &a, 1.0), "prefill"), 0.0);
    /* The ring's first sample has nothing to be gated against, so the figure stands. */
    CHECK_EQ(of(History::model_row(stats(7, 100, 2.2e9, 10), nullptr, 0), "prefill"), 900.0);
}

/* A prefill chunk can run for seconds and the counters are published when it ends, so the samples
 * inside it see no step advance: with the step open as a prefill-bearing one, the engine's last
 * rate is what is under way, and a zero (no prompt measured yet) is not a reading. */
TEST(a_running_prefill_step_keeps_the_prefill_line_drawing) {
    const json a = stats(7, 100, 2.2e9, 10);
    json inside = a;
    inside["step_open_phase"] = 0;
    inside["step_open_s"] = 1.5;
    CHECK_EQ(of(History::model_row(inside, &a, 0.2), "prefill"), 900.0);
    inside["step_open_phase"] = 2;
    CHECK_EQ(of(History::model_row(inside, &a, 0.2), "prefill"), 900.0);
    inside["prefill_tps"] = 0.0;
    CHECK(!has(History::model_row(inside, &a, 0.2), "prefill"));
    /* An open decode step with no prompt in prefill: the prefill rate is 0. */
    json decoding = a;
    decoding["step_open_phase"] = 1;
    CHECK_EQ(of(History::model_row(decoding, &a, 0.2), "prefill"), 0.0);
    /* An idle model with no requests, no step open and none finished is not busy. */
    json idle = a;
    idle["running"] = 0;
    idle["step_open_phase"] = -1;
    CHECK_EQ(of(History::model_row(idle, &a, 0.2), "busy"), 0.0);
}

/* Experts that all sit in VRAM have no hit rate and no moves to chart. */
TEST(expert_hits_and_moves_need_a_tiered_model) {
    json a = stats(7, 100, 2.2e9, 10), b = stats(7, 150, 3.3e9, 10);
    for (json* s : { &a, &b }) (*s)["experts"] = { { "tiered", false }, { "routed", 0 }, { "routed_res", 0 },
                                                   { "promotions", 0 }, { "demotions", 0 } };
    b["experts"]["routed"] = 100;
    b["experts"]["routed_res"] = 100;
    b["experts"]["promotions"] = 4;
    CHECK(!has(History::model_row(b, &a, 1.0), "expHit"));
    CHECK(!has(History::model_row(b, &a, 1.0), "expIn"));
    a["experts"]["tiered"] = true;
    b["experts"]["tiered"] = true;
    const History::Row r = History::model_row(b, &a, 2.0);
    CHECK_EQ(of(r, "expHit"), 1.0);
    CHECK_EQ(of(r, "expIn"), 2.0);
}

/* KV given up a second, from /stats `kv_dropped`: one band per tier lost from, `dead` apart from
 * whichever tier lost it, moves to the host apart from losses; a counter that went back is no
 * negative rate. Snapshots by why. Without the objects, no figures. */
TEST(kv_drops_are_rates_by_where_they_went_and_dead_is_its_own_band) {
    json a = stats(7, 100, 2.2e9, 10), b = stats(7, 150, 3.3e9, 10);
    CHECK(!has(History::model_row(b, &a, 1.0), "dropVram"));
    auto drops = [](double vp, double vd, double th, double hp, double hd, double run, double hit) {
        return json{ { "vram", { { "pressure", vp }, { "reserve", 0 }, { "dead", vd } } },
                     { "vram_to_host", { { "pressure", th }, { "ttl", th } } },
                     { "host", { { "pressure", hp }, { "dead", hd } } },
                     { "running", { { "preempt", run } } },
                     { "hit", { { "no_snapshot", hit } } } };
    };
    a["kv_dropped"] = drops(100, 10, 50, 0, 0, 0, 1000);
    b["kv_dropped"] = drops(300, 50, 150, 40, 20, 64, 900);   /* `hit` went back */
    a["snapshots_dropped"] = { { "retention", 1 }, { "store_full", 0 }, { "ttl", 0 }, { "release", 0 }, { "dead", 0 } };
    b["snapshots_dropped"] = { { "retention", 3 }, { "store_full", 0 }, { "ttl", 0 }, { "release", 0 }, { "dead", 4 } };
    const History::Row r = History::model_row(b, &a, 2.0);
    CHECK_EQ(of(r, "dropVram"), 100.0);
    CHECK_EQ(of(r, "dropDead"), 30.0);      /* (40 from VRAM + 20 from the host) / 2 s */
    CHECK_EQ(of(r, "dropHost"), 20.0);
    CHECK_EQ(of(r, "dropToHost"), 100.0);   /* every why of the move */
    CHECK_EQ(of(r, "dropRun"), 32.0);
    CHECK_EQ(of(r, "dropHit"), 0.0);
    CHECK_EQ(of(r, "snapRet"), 1.0);
    CHECK_EQ(of(r, "snapDead"), 2.0);
    CHECK_EQ(of(r, "snapFull"), 0.0);
}

TEST(the_fleet_row_holds_telemetry_states_and_bytes_per_card) {
    const json f = json::parse(R"({"models": [
        {"id": "a", "state": "resident", "cards": [0, 1], "vram_bytes_per_card": 1000},
        {"id": "b", "state": "parked", "cards": [1], "vram_bytes_per_card": 0},
        {"id": "c", "state": "cold"}],
      "cards": [{"card": 0, "busy": 0.5, "power_w": 200, "temp_c": 60, "free_bytes": 7, "mem_busy": 0.25,
                 "sclk_mhz": 2653, "mclk_mhz": 1258, "temp_mem_c": 68, "fan_pct": 93, "process_bytes": 1200},
                {"card": 1, "free_bytes": 9}, {"card": 2, "process_bytes": 0}]})");
    const History::Row r = History::fleet_row(f);
    CHECK_EQ(of(r, "s:a"), 3.0);
    CHECK_EQ(of(r, "s:b"), 1.0);
    CHECK_EQ(of(r, "s:c"), 0.0);
    CHECK_EQ(of(r, "busy0"), 0.5);
    CHECK_EQ(of(r, "power0"), 200.0);
    CHECK_EQ(of(r, "temp0"), 60.0);
    CHECK_EQ(of(r, "memb0"), 0.25);
    CHECK_EQ(of(r, "sclk0"), 2653.0);
    CHECK_EQ(of(r, "mclk0"), 1258.0);
    CHECK_EQ(of(r, "tmem0"), 68.0);
    CHECK_EQ(of(r, "fan0"), 93.0);
    CHECK_EQ(of(r, "process0"), 1200.0);
    CHECK(!has(r, "process1"));
    CHECK_EQ(of(r, "process2"), 0.0);
    CHECK(!has(r, "busy1"));                         /* not sampled is a gap, not a zero */
    for (const char* k : { "memb1", "sclk1", "mclk1", "tmem1", "fan1" }) CHECK(!has(r, k));
    CHECK_EQ(of(r, "c0:a"), 1000.0);
    CHECK_EQ(of(r, "c1:a"), 1000.0);
    CHECK_EQ(of(r, "c0:b"), 0.0);                    /* a model with nothing on a card is an empty band */
    CHECK_EQ(of(r, "c1:c"), 0.0);
}

TEST(the_ring_keeps_an_hour_and_since_cuts) {
    History h;
    for (int i = 0; i < History::kKeepS + 10; ++i) h.model_sample("m", stats(7, 100 + i, 2.2e9 + 2e7 * i, 10), 1000.0 + i);
    json all = h.model_since("m", 0);
    CHECK_EQ((int)all["t"].size(), History::kKeepS);
    CHECK_EQ(all["t"][0].get<double>(), 1010.0);                    /* the ten oldest are gone */
    CHECK_EQ((int)all["c"]["decode"].size(), History::kKeepS);
    CHECK_EQ(all["keep_s"].get<int>(), History::kKeepS);
    json tail = h.model_since("m", 1000.0 + History::kKeepS + 7);
    CHECK_EQ((int)tail["t"].size(), 2);
    CHECK_EQ((int)tail["c"]["step"].size(), 2);
    CHECK_EQ(tail["c"]["step"][0].get<double>(), 20.0);
    /* A model nobody sampled answers with nothing. */
    CHECK_EQ((int)h.model_since("other", 0)["t"].size(), 0);
}

TEST(a_value_a_sample_did_not_yield_is_null_and_an_empty_column_is_left_out) {
    History h;
    h.model_sample("m", stats(7, 100, 2.2e9, 10), 10.0);
    h.model_sample("m", stats(7, 150, 3.3e9, 10), 11.0);
    json j = h.model_since("m", 0);
    CHECK(j["c"]["step"][0].is_null());              /* the first sample has no predecessor */
    CHECK_EQ(j["c"]["step"][1].get<double>(), 22.0);
    CHECK(!j["c"].contains("lkAr"));                 /* no link counters in these objects */
}

TEST(a_model_s_rows_carry_its_own_cards_figures_from_the_latest_fleet_sample) {
    /* /history?model= answers callers the fleet's routes refuse, so a model's rows carry what its
     * cards report, and only its cards'. */
    History h;
    h.fleet_sample(json::parse(R"({"models": [{"id": "m", "cards": [1, 2]}, {"id": "n", "cards": [0]}],
        "cards": [{"card": 0, "busy": 0.5},
                  {"card": 1, "busy": 1.0, "mem_busy": 0.35, "sclk_mhz": 2900, "fan_pct": 80},
                  {"card": 2, "busy": 0.9, "temp_c": 70}]})"), 10.0);
    h.model_sample("m", stats(7, 100, 2.2e9, 10), 10.0);
    json j = h.model_since("m", 0);
    CHECK_EQ(j["c"]["busy1"][0].get<double>(), 1.0);
    CHECK_EQ(j["c"]["memb1"][0].get<double>(), 0.35);
    CHECK_EQ(j["c"]["sclk1"][0].get<double>(), 2900.0);
    CHECK_EQ(j["c"]["fan1"][0].get<double>(), 80.0);
    CHECK_EQ(j["c"]["busy2"][0].get<double>(), 0.9);
    CHECK_EQ(j["c"]["temp2"][0].get<double>(), 70.0);
    CHECK(!j["c"].contains("busy0"));                /* another model's card */
    CHECK(!j["c"].contains("memb2"));                /* a figure the card did not report */
    /* A model the fleet names no cards for gets no card columns. */
    h.model_sample("x", stats(7, 100, 2.2e9, 10), 10.0);
    CHECK(!h.model_since("x", 0)["c"].contains("busy0"));
}

TEST(a_request_is_recorded_once_when_it_finishes) {
    History h;
    json s = stats(7, 100, 2.2e9, 10);
    s["requests"] = json::parse(R"([{"id": "r1", "state": "decode", "prompt": 400, "cached": 0, "output": 10, "ctx": 410, "tps": 50},
                                    {"id": "r2", "state": "decode", "prompt": 100, "cached": 0, "output": 5, "ctx": 105, "tps": 40}])");
    h.model_sample("m", s, 10.0);
    CHECK_EQ((int)h.model_since("m", 0)["requests"].size(), 0);
    /* r1 is seen done and stays in the table for a while; r2 leaves between two samples. */
    s["requests"] = json::parse(R"([{"id": "r1", "state": "done", "prompt": 400, "cached": 100, "output": 90, "ctx": 490,
                                     "ttft_s": 0.25, "prefill_s": 0.5, "tps": 55}])");
    h.model_sample("m", s, 11.0);
    h.model_sample("m", s, 12.0);
    json r = h.model_since("m", 0)["requests"];
    REQUIRE_EQ((int)r.size(), 2);
    CHECK_EQ(r[0]["id"].get<std::string>(), "r1");
    CHECK_EQ(r[0]["out"].get<double>(), 90.0);
    CHECK_EQ(r[0]["pf"].get<double>(), 600.0);       /* 300 fresh tokens in half a second */
    CHECK_EQ(r[0]["ttft"].get<double>(), 0.25);
    CHECK_EQ(r[1]["id"].get<std::string>(), "r2");
    CHECK(r[1]["ttft"].is_null());
    /* `since` cuts the requests as it cuts the samples. */
    CHECK_EQ((int)h.model_since("m", 11.5)["requests"].size(), 0);
}

/* When a finished request stays visible with state "done" carrying its final counters and then
 * ages out on a later sample, History records the final counters once (issue #793). */
TEST(done_request_records_final_counters_once_and_ignores_subsequent_aging) {
    History h;
    json s = stats(7, 100, 2.2e9, 10);
    s["requests"] = json::parse(
        R"([{"id": "r1", "state": "decode", "prompt": 6865, "cached": 0, "output": 78, "ctx": 6943, "ttft_s": 5.56, "prefill_s": 5.56, "tps": 81.92}])");
    h.model_sample("m", s, 10.0);
    s["requests"] = json::parse(
        R"([{"id": "r1", "state": "done", "prompt": 6865, "cached": 0, "output": 128, "ctx": 6993, "ttft_s": 5.56, "prefill_s": 5.56, "tps": 68.4}])");
    h.model_sample("m", s, 11.0);
    h.model_sample("m", s, 12.0);   /* still in recent_done_ window */
    s["requests"] = json::array();
    h.model_sample("m", s, 16.0);   /* aged out */

    const json out = h.model_since("m", 0);
    REQUIRE_EQ((int)out["requests"].size(), 1);
    const json& r = out["requests"][0];
    CHECK_EQ(r["out"].get<double>(), 128.0);
    CHECK_EQ(r["ctx"].get<double>(), 6993.0);
    CHECK_NEAR(r["tps"].get<double>(), 68.4, 1e-3);
}

/* A page asks for what came after the last sample time it was given. Times are sent to the
 * millisecond, so a sample taken between two milliseconds must not be later than its own sent
 * time: asked with it, the history answers with nothing of that sample, and with no request that
 * finished in it. */
TEST(asking_with_the_last_time_given_repeats_neither_a_sample_nor_a_request) {
    for (double frac : { 0.0, 0.0004, 0.0006, 0.84561, 0.9996 }) {
        History h;
        json s = stats(7, 100, 2.2e9, 10);
        s["requests"] = json::parse(R"([{"id": "r1", "state": "decode", "prompt": 40, "cached": 0, "output": 3, "ctx": 43, "tps": 50}])");
        h.model_sample("m", s, 1794590850.0 + frac);
        s["requests"] = json::array();
        h.model_sample("m", s, 1794590851.0 + frac);       /* r1 is gone: it finished */
        const json all = h.model_since("m", 0);
        REQUIRE_EQ((int)all["t"].size(), 2);
        REQUIRE_EQ((int)all["requests"].size(), 1);
        const double last = all["t"][1].get<double>();
        /* The page sends the number back as text. */
        const double asked = std::strtod(json(last).dump().c_str(), nullptr);
        const json next = h.model_since("m", asked);
        CHECK_EQ((int)next["t"].size(), 0);
        CHECK_EQ((int)next["requests"].size(), 0);
        /* Asked with the sample before, it gets exactly the last one and its request. */
        const json one = h.model_since("m", all["t"][0].get<double>());
        CHECK_EQ((int)one["t"].size(), 1);
        CHECK_EQ((int)one["requests"].size(), 1);
        h.fleet_sample(json::parse(R"({"models": [], "cards": [{"card": 0, "free_bytes": 7}]})"), 1794590851.0 + frac);
        const json f = h.fleet_since(0);
        REQUIRE_EQ((int)f["t"].size(), 1);
        CHECK_EQ((int)h.fleet_since(f["t"][0].get<double>())["t"].size(), 0);
    }
}

TEST(a_restarted_model_yields_no_rate_across_the_restart) {
    History h;
    h.model_sample("m", stats(7, 5000, 9e10, 400), 10.0);
    h.model_sample("m", stats(8, 10, 2.2e8, 1), 11.0);        /* started_at moved: counters began again */
    json j = h.model_since("m", 0);
    CHECK(!j["c"].contains("step"));
    h.model_sample("m", stats(8, 20, 4.4e8, 3), 12.0);
    j = h.model_since("m", 0);
    CHECK_EQ(j["c"]["step"][2].get<double>(), 22.0);
    CHECK_EQ(j["c"]["reqRate"][2].get<double>(), 2.0);
    h.forget("m");
    CHECK_EQ((int)h.model_since("m", 0)["t"].size(), 0);
}

TEST(a_body_carries_the_latest_sample_s_object_as_live) {
    History h;
    CHECK_EQ(h.fleet_body(0), R"({"keep_s":3600,"t":[],"c":{},"live":null})");
    const json s = stats(7, 100, 2.2e9, 10);
    h.model_sample("m", s, 10.0, R"({"decode_tps":120.5})");
    json b = json::parse(h.model_body("m", 0));
    CHECK_EQ(b["live"]["decode_tps"].get<double>(), 120.5);
    CHECK_EQ((int)b["t"].size(), 1);
    /* A model that is not open keeps its history and has no live object. */
    h.model_closed("m");
    b = json::parse(h.model_body("m", 0));
    CHECK(b["live"].is_null());
    CHECK_EQ((int)b["t"].size(), 1);
    CHECK(json::parse(h.model_body("unknown", 0))["live"].is_null());
}

TEST(the_ring_wraps_cleanly_past_kRows_at_five_hz) {
    History h;
    const int total = History::kRows + 50;
    for (int i = 0; i < total; ++i)
        h.model_sample("m", stats(7, 100 + i, 2.2e9 + 2e7 * i, 10), 1000.0 + 0.2 * i);
    const json all = h.model_since("m", 0);
    CHECK_EQ((int)all["t"].size(), History::kRows);
    CHECK_NEAR(all["t"][0].get<double>(), 1000.0 + 0.2 * 50, 1e-6);
    CHECK_NEAR(all["t"][History::kRows - 1].get<double>(), 1000.0 + 0.2 * (total - 1), 1e-6);
    const json tail = h.model_since("m", all["t"][History::kRows - 3].get<double>());
    CHECK_EQ((int)tail["t"].size(), 2);
}

TEST(closed_models_and_absent_fleet_columns_expire_after_kKeepS) {
    History h;
    const json active = json::parse(R"({"models": [
        {"id": "a", "state": "resident", "cards": [0], "vram_bytes_per_card": 100},
        {"id": "b", "state": "resident", "cards": [0], "vram_bytes_per_card": 200}],
      "cards": [{"card": 0, "free_bytes": 7}]})");
    const json only_b = json::parse(R"({"models": [
        {"id": "b", "state": "resident", "cards": [0], "vram_bytes_per_card": 200}],
      "cards": [{"card": 0, "free_bytes": 7}]})");

    h.fleet_sample(active, 1000.0);
    h.model_sample("a", stats(7, 100, 2.2e9, 10), 1000.0, R"({"decode_tps":120.5})");
    h.model_sample("b", stats(7, 100, 2.2e9, 10), 1000.0, R"({"decode_tps":120.5})");
    h.model_closed("a");

    /* Still within the kept hour: closed model and its fleet columns remain. */
    h.fleet_sample(only_b, 1000.0 + History::kKeepS);
    CHECK_EQ((int)h.model_since("a", 0)["t"].size(), 1);
    CHECK_EQ((int)h.model_since("b", 0)["t"].size(), 1);

    /* Past kKeepS: closed model `a` is evicted while open `b` stays; `a`'s absent fleet columns
     * drop out and resume cleanly if `a` returns later. */
    h.fleet_sample(only_b, 1001.0 + History::kKeepS);
    CHECK_EQ((int)h.model_since("a", 0)["t"].size(), 0);
    CHECK_EQ((int)h.model_since("b", 0)["t"].size(), 1);
    CHECK(!h.fleet_since(0)["c"].contains("s:a"));
    CHECK(!h.fleet_since(0)["c"].contains("c0:a"));

    h.fleet_sample(active, 1002.0 + History::kKeepS);
    const json f = h.fleet_since(0);
    REQUIRE(f["c"].contains("s:a"));
    CHECK_EQ(f["c"]["s:a"].back().get<double>(), 3.0);
    CHECK(f["c"]["s:a"][0].is_null());
}

RAD_TEST_MAIN()
