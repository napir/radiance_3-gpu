/* front_test.cpp -- the listener in front of every model (core/server/front.h).
 *
 *   Read     a request's model comes from the query, a form field, or the body's top-level
 *            string, found without parsing the body
 *   Merged   several models' metrics are one exposition, each family declared once
 *   Reads    what the dashboard polls is told apart from requests for work
 *   Jobs     a finished job is answered by its id with no model, until it expires or is deleted
 *
 * Most cases dispatch in process; discovery activity also uses a loopback listener.
 */
#include "server_fakes.h"
#include "cpp-httplib/httplib.h"

#include "server/front.h"

#include <chrono>
#include <condition_variable>
#include <filesystem>
#include <map>
#include <fstream>
#include <ctime>
#include <algorithm>
#include <mutex>
#include <string>
#include <vector>

using namespace rad;
using namespace rad::server;

namespace {

TransportOptions loopback_opts(const char* api_key = nullptr) {
    TransportOptions o;
    o.host = "127.0.0.1";
    o.port = 0;
    if (api_key) o.api_key = api_key;
    return o;
}

struct LoopbackFront {
    Front front;
    std::thread thread;
    explicit LoopbackFront(const TransportOptions& o = loopback_opts()) : front(o, 0) {}
    ~LoopbackFront() { front.stop(); if (thread.joinable()) thread.join(); }
    bool start() {
        thread = std::thread([this] { front.run(); });
        for (int i = 0; i < 200 && !front.port(); ++i)
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        return front.port() > 0;
    }
    httplib::Client client(int timeout_s = 10) const {
        httplib::Client c("127.0.0.1", front.port());
        c.set_read_timeout(timeout_s, 0);
        return c;
    }
};

struct DemandLog {
    std::mutex mu;
    std::condition_variable cv;
    std::vector<std::string> names;
    void wire(Front& f) {
        f.set_demand([this](const std::string& n) {
            {
                std::lock_guard<std::mutex> lk(mu);
                names.push_back(n);
            }
            cv.notify_all();
        });
    }
    void clear() { std::lock_guard<std::mutex> lk(mu); names.clear(); }
    bool empty() { std::lock_guard<std::mutex> lk(mu); return names.empty(); }
    std::string front_or_empty() {
        std::lock_guard<std::mutex> lk(mu);
        return names.empty() ? std::string() : names.front();
    }
    bool contains(const char* name) {
        std::lock_guard<std::mutex> lk(mu);
        return std::find(names.begin(), names.end(), name) != names.end();
    }
    bool wait_any(int timeout_s = 10) {
        std::unique_lock<std::mutex> lk(mu);
        return cv.wait_for(lk, std::chrono::seconds(timeout_s), [&] { return !names.empty(); });
    }
};

std::string comp_body(const char* model) {
    return std::string(R"({"model":")") + model + R"(","prompt":"hello","max_tokens":2})";
}

const json* find_card(const json& data, const char* id) {
    for (const json& c : data)
        if (c.value("id", "") == id) return &c;
    return nullptr;
}

}  /* namespace */

TEST(the_top_level_model_string_is_found_without_a_parse) {
    size_t b = 0, e = 0;
    const std::string body =
        R"({"messages":[{"role":"user","content":"say \"model\": no"}],"n":2,"x":{"model":"inner"},)"
        R"( "model" : "qwen:sql", "stream": true})";
    CHECK(json_top_string(body, "model", &b, &e));
    CHECK_EQ(body.substr(b, e - b), "qwen:sql");
    CHECK(!json_top_string(R"({"messages":[]})", "model", &b, &e));
    CHECK(!json_top_string(R"({"model": 3})", "model", &b, &e));
    CHECK(!json_top_string(R"([{"model":"x"}])", "model", &b, &e));
    CHECK(!json_top_string(R"({"model":"unterminated)", "model", &b, &e));
}

TEST(a_request_names_its_model_by_query_form_or_body) {
    HttpRequest q;
    q.body = R"({"model":"a"})";
    CHECK_EQ(Front::requested_model(q), "a");
    q.query["model"] = "b";
    CHECK_EQ(Front::requested_model(q), "b");
    HttpRequest f;
    f.form.push_back(FormPart{ "model", "", "", "whisper" });
    CHECK_EQ(Front::requested_model(f), "whisper");
    HttpRequest esc;
    esc.body = R"({"model":"a\u002db"})";
    CHECK_EQ(Front::requested_model(esc), "a-b");
    CHECK_EQ(Front::requested_model(HttpRequest{}), "");
}

TEST(the_dashboards_reads_do_not_count_as_wanting_a_model) {
    HttpRequest q;
    for (const char* path : { "/stats", "/sessions", "/graph", "/server_info", "/admin/control-vector" }) {
        q.path = path;
        q.method = "GET";
        CHECK(Front::dashboard_read(q));
        /* The router dispatches a doubled or trailing slash to the same route; so must the
         * read's exemption, or the read wakes a model for a slash. */
        q.path = std::string("/") + path;
        CHECK(Front::dashboard_read(q));
        q.path = std::string(path) + "/";
        CHECK(Front::dashboard_read(q));
    }
    q.path = "/admin/control-vector";
    q.method = "POST";
    CHECK(!Front::dashboard_read(q));
    q.path = "/v1/chat/completions";
    CHECK(!Front::dashboard_read(q));
    q.method = "GET";
    q.path = "/v1/videos/abc";
    CHECK(!Front::dashboard_read(q));
}

/* The set that must not wake a model for a caller its handler will refuse: exactly the routes
 * Server::register_routes guards with local_operator keyless, and nothing beside them. */
TEST(guarded_routes_are_the_local_operator_ones) {
    /* guarded_route reads the front's own copied routes, so the decision is made by an
     * instance's matcher -- a Front with no models installed still carries the full route table
     * (its prototype does), which is exactly the set whose handlers guard. */
    Front f(TransportOptions{}, 0);
    HttpRequest q;
    q.method = "GET";    q.path = "/diagnostics";          CHECK(f.guarded_route(q));
    /* The router collapses "//x" and "x/" into "/x" (split_path, http.cpp) -- the guard sees
     * the same path the handler reaches, or a slash buys the wake the guard denies. */
    q.path = "//diagnostics";                              CHECK(f.guarded_route(q));
    q.path = "/diagnostics/";                              CHECK(f.guarded_route(q));
    q.method = "POST";   q.path = "/reset_prefix_cache";   CHECK(f.guarded_route(q));
    q.path = "/admin/control-vector";                      CHECK(f.guarded_route(q));
    q.method = "GET";    q.path = "/admin/control-vector"; CHECK(f.guarded_route(q));
    q.method = "DELETE"; q.path = "/sessions";             CHECK(f.guarded_route(q));
    /* The :label form is registered and guarded next to it (server.cpp); the front must not
     * wake a model for a stranger's DELETE /sessions/whatever either. */
    q.path = "/sessions/abc";                              CHECK(f.guarded_route(q));
    q.method = "POST";   q.path = "/v1/load_lora_adapter"; CHECK(f.guarded_route(q));
    q.path = "/v1/unload_lora_adapter";                    CHECK(f.guarded_route(q));
    /* The rest is unguarded: the open dashboard reads stay as they are, and inference keeps
     * waking its model for whoever asks -- that is what a keyless box is for. */
    q.method = "GET";    q.path = "/sessions";             CHECK(!f.guarded_route(q));
    q.path = "/stats";                                     CHECK(!f.guarded_route(q));
    q.method = "POST";   q.path = "/v1/chat/completions";  CHECK(!f.guarded_route(q));
    q.method = "GET";    q.path = "/v1/models";            CHECK(!f.guarded_route(q));
    /* Shapes the :label pattern cannot match are no route at all, so they wake nothing -- but a
     * trailing slash is not such a shape: the router collapses it to the guarded bare route. */
    q.method = "DELETE"; q.path = "/sessions/";            CHECK(f.guarded_route(q));
    q.path = "/sessions/a/b";                              CHECK(!f.guarded_route(q));
}

TEST(a_generator_lists_its_adapter_files_without_waking) {
    const std::string dir = radtest::make_tmp_dir("front_loras");
    std::filesystem::create_directories(dir + "/style");
    for (const char* f : {"/detail.safetensors", "/style/ink.safetensors", "/notes.txt"})
        std::ofstream(dir + f) << "x";
    /* Each adapter's own facts beside it: one well formed, one not, and `named` without. */
    std::ofstream(dir + "/detail.metadata.json") << R"({"model_name":"Detail","base_model":"SDXL 1.0","notes":"x"})";
    std::ofstream(dir + "/style/ink.metadata.json") << "{not json";
    LoraConfig lora;
    lora.dir = dir;
    lora.adapters = {{"named", "/elsewhere/named.safetensors"}};
    Fixture model(Fixture::Tweak{[dir](ServerOptions& options, Deps&) {
        options.gen_loras = [dir] {
            return std::map<std::string, std::string>{{"open", dir + "/detail.safetensors"}};
        };
    }});
    Front front(TransportOptions{}, 0);
    front.add("painter", {}, 20, false, {}, false, 0, false, R"({"image_generation":true})", lora);
    front.add("writer", {}, 20, false, {}, false, 0, false, R"({"chat":true})", lora);
    int demanded = 0;
    front.set_demand([&](const std::string&) { ++demanded; });
    const auto list = [&front](const std::string& model) {
        HttpRequest q;
        q.method = "GET";
        q.path = "/v1/loras";
        q.query["model"] = model;
        return front.forward(std::move(q));
    };
    for (bool parked : {false, true}) {
        front.set_parked("painter", parked);
        const auto cold = list("painter");
        REQUIRE_EQ(cold.status, 200);
        const json data = json::parse(cold.body)["data"];
        REQUIRE_EQ(data.size(), (size_t)3);
        CHECK_EQ(data[0]["id"], "detail");
        CHECK_EQ(data[1]["id"], "named");
        CHECK_EQ(data[2]["id"], "style/ink");
        CHECK_EQ(data[0]["object"], "lora");
        CHECK_EQ(data[0]["metadata"].dump(),
                 R"({"model_name":"Detail","base_model":"SDXL 1.0","notes":"x"})");
        CHECK(!data[1].contains("metadata"));
        CHECK(!data[2].contains("metadata"));
    }
    CHECK_EQ(demanded, 0);
    /* A model not known to generate is asked, as a loaded one would answer for itself. */
    list("writer");
    CHECK(demanded > 0);
    front.set_parked("painter", false);
    front.attach("painter", {}, model.srv.get());
    const auto open = list("painter");
    REQUIRE_EQ(open.status, 200);
    const json opened = json::parse(open.body)["data"][0];
    CHECK_EQ(opened["id"], "open");
    CHECK_EQ(opened["metadata"]["model_name"], "Detail");
}

/* A client checking a prompt's fit asks a model that is not open: its tokenizer-only server
 * (Engine::prompt_server) answers, as the loaded model does, without loading it or counting a
 * use. What that server refuses (an image part) loads the model as before. */
TEST(a_model_not_open_counts_prompt_tokens_without_loading) {
    Fixture loaded;
    Fixture counter(Fixture::Tweak{[](ServerOptions&, Deps& d) {
        d.sched = nullptr;
        d.grammar = nullptr;
    }});
    Front front(TransportOptions{}, 0);
    front.add("writer", {}, 20, false, {}, false, 0, false, R"({"chat":true})");
    front.add("painter", {}, 20, false, {}, false, 0, false, R"({"image_generation":true})");
    DemandLog demanded;
    demanded.wire(front);
    int asked = 0;
    front.set_counter([&](const std::string& name) {
        ++asked;
        CHECK_EQ(name, "writer");
        return std::shared_ptr<Server>(counter.srv.get(), [](Server*) {});
    });
    const auto count = [&front](const char* path, const std::string& model, const char* content) {
        HttpRequest q;
        q.method = "POST";
        q.path = path;
        q.body = R"({"model":")" + model + R"(","messages":[{"role":"user","content":)" +
                 content + "}]}";
        return front.forward(std::move(q));
    };
    const char* const text = R"("How many tokens is this?")";
    const char* const paths[] = { "/v1/chat/completions/input_tokens",
                                  "/v1/messages/count_tokens" };
    std::vector<std::string> cold;
    for (const char* p : paths) {
        const HttpResponse r = count(p, "writer", text);
        REQUIRE_EQ(r.status, 200);
        cold.push_back(r.body);
    }
    CHECK(json::parse(cold[0]).value("input_tokens", (int64_t)0) > 0);
    CHECK(demanded.empty());
    CHECK_EQ(front.activity("writer").uses, (uint64_t)0);
    CHECK_EQ(asked, 2);

    count(paths[0], "writer",
          R"([{"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}}])");
    CHECK(demanded.contains("writer"));
    demanded.clear();
    count(paths[0], "painter", text);
    CHECK(demanded.contains("painter"));
    CHECK_EQ(asked, 3);

    front.attach("writer", {}, loaded.srv.get());
    for (size_t i = 0; i < 2; ++i) {
        const HttpResponse r = count(paths[i], "writer", text);
        REQUIRE_EQ(r.status, 200);
        CHECK_EQ(r.body, cold[i]);
    }
    CHECK_EQ(asked, 3);
    CHECK_EQ(front.activity("writer").uses, (uint64_t)2);
}

TEST(slot_changes_do_not_bring_a_model_back_but_an_upload_does) {
    Front f(TransportOptions{}, 0);
    f.add("test-model", {}, 20, false);
    int asked = 0;
    f.set_demand([&](const std::string&) { ++asked; });
    const auto send = [&f](const char* method, const std::string& path) {
        HttpRequest q;
        q.method = method;
        q.path = path;
        q.query["model"] = "test-model";
        q.body = R"({"strength":1})";
        q.headers["Content-Type"] = "application/json";
        return f.forward(std::move(q));
    };
    for (const auto& [method, path] : { std::pair<const char*, const char*>
             { "GET", "/admin/control-vectors" },
             { "POST", "/admin/control-vectors/b" },
             { "DELETE", "/admin/control-vectors/b" },
             { "DELETE", "//admin/control-vectors/b/" } }) {
        const HttpResponse r = send(method, path);
        CHECK_EQ(r.status, 409);
        CHECK(r.body.find("model_not_open") != std::string::npos);
    }
    CHECK(send("DELETE", "/admin/control-vectors/b").body.find("an upload does") !=
          std::string::npos);
    CHECK_EQ(asked, 0);
    HttpRequest q;
    q.method = "POST";
    q.path = "/admin/control-vectors";
    CHECK(f.guarded_route(q));
    CHECK(!Front::dashboard_read(q));
    CHECK_EQ(send("POST", "/admin/control-vectors").status, 503);
    CHECK(asked > 0);
}

/* A model that is not open refuses a request before loading for it. Without slots a string
 * `control_vector` is one of those refusals, as it always was; with them the name is the loaded
 * server's to judge. */
TEST(a_slot_name_wakes_only_a_model_configured_with_slots) {
    for (const bool slots : { false, true }) {
        Front f(TransportOptions{}, 0);
        f.add("test-model", {}, 20, false, {}, slots);
        int asked = 0;
        f.set_demand([&](const std::string&) { ++asked; });
        const auto send = [&f](const char* value) {
            HttpRequest q;
            q.method = "POST";
            q.path = "/v1/chat/completions";
            q.body = std::string(R"({"model":"test-model","messages":[],"control_vector":)") +
                     value + "}";
            q.headers["Content-Type"] = "application/json";
            return f.forward(std::move(q)).status;
        };
        CHECK_EQ(send("7"), 400);
        CHECK_EQ(asked, 0);
        CHECK_EQ(send("\"b\""), slots ? 503 : 400);
        CHECK_EQ(asked > 0, slots);
        f.update("test-model", {}, 20, false, !slots);
        CHECK_EQ(send("\"b\""), slots ? 400 : 503);
    }
}

/* An open model's server answers its own slot routes, the model named by the query. */
TEST(slot_routes_reach_the_named_models_server) {
    FakeCvecSlots cv;
    Fixture model(Fixture::Tweak{ [&](ServerOptions&, Deps& d) { cv.wire(d); } });
    Front f(TransportOptions{}, 0);
    f.add("test-model", {}, 100, false);
    f.attach("test-model", {}, model.srv.get());
    HttpRequest q;
    q.method = "POST";
    q.path = "/admin/control-vectors";
    q.query = { { "model", "test-model" }, { "name", "x" }, { "first", "1" }, { "last", "3" } };
    q.headers["Content-Type"] = "application/octet-stream";
    q.body = "GGUF";
    CHECK_EQ(f.forward(q).status, 200);
    CHECK_EQ(cv.called, std::string("upload"));
    q = HttpRequest{};
    q.method = "DELETE";
    q.path = "/admin/control-vectors/b";
    q.query["model"] = "test-model";
    CHECK_EQ(f.forward(q).status, 200);
    CHECK_EQ(cv.called, std::string("remove"));
    CHECK_EQ(cv.name, std::string("b"));
    q.method = "GET";
    q.path = "/admin/control-vectors";
    CHECK(Front::dashboard_read(q));
    {
        const HttpResponse l = f.forward(q);       /* holds its lease while it lives */
        CHECK_EQ(l.status, 200);
        CHECK(l.body.find("\"vectors\"") != std::string::npos);
    }
    CHECK(f.detach("test-model", 1000));
}

TEST(a_finished_job_is_answered_by_its_id_with_no_model) {
    Front f(TransportOptions{}, 0);
    const int64_t later = (int64_t)std::time(nullptr) + 100;
    int asked = 0;
    const Handler answer = [&](const HttpRequest&) { ++asked; return HttpResponse::json_body(200, "{}"); };
    f.keep_job("video_a", later, 8, answer);
    f.keep_job("shape_b", later, 8, answer);
    HttpRequest q;
    q.method = "GET";
    q.path = "/v1/videos/video_a";
    CHECK(f.kept_job(q) != nullptr);
    q.path = "/v1/videos/video_a/content";
    CHECK(f.kept_job(q) != nullptr);
    q.path = "/status/shape_b";
    CHECK(f.kept_job(q) != nullptr);
    /* Another job, a prefix of the id, and a route that names no job. */
    q.path = "/v1/videos/video_b";
    CHECK(f.kept_job(q) == nullptr);
    q.path = "/v1/videos/video_";
    CHECK(f.kept_job(q) == nullptr);
    q.path = "/v1/chat/completions";
    CHECK(f.kept_job(q) == nullptr);
    /* A delete is answered once and forgets it. */
    q.method = "DELETE";
    q.path = "/v1/videos/video_a";
    const Handler del = f.kept_job(q);
    CHECK(del != nullptr);
    CHECK_EQ(del(q).status, 200);
    CHECK_EQ(asked, 1);
    q.method = "GET";
    CHECK(f.kept_job(q) == nullptr);
}

/* A job id with no model is asked only of the model holding it: any other would refuse it, and
 * log and count the refusal, on every poll. */
TEST(a_job_id_is_asked_only_of_the_model_holding_it) {
    Fixture model;
    Front f(TransportOptions{}, 0);
    f.add("test-model", {}, 100, false);
    f.attach("test-model", {}, model.srv.get());
    const auto refusals = [&] {
        const std::string m = model.get("/metrics").body;
        const size_t at = m.find("class=\"5xx\"} ");
        return m.substr(at, m.find('\n', at) - at);
    };
    const std::string before = refusals();
    HttpRequest q;
    q.method = "GET";
    q.path = "/v1/videos/video_a";
    CHECK_EQ(f.forward(q).status, 404);
    CHECK_EQ(refusals(), before);
    CHECK(f.detach("test-model", 1000));
}

TEST(kept_jobs_expire_and_the_oldest_go_past_the_count) {
    Front f(TransportOptions{}, 0);
    const int64_t now = (int64_t)std::time(nullptr);
    const Handler answer = [](const HttpRequest&) { return HttpResponse::json_body(200, "{}"); };
    HttpRequest q;
    q.method = "GET";
    f.keep_job("old", now - 1, 8, answer);
    q.path = "/v1/videos/old";
    CHECK(f.kept_job(q) == nullptr);
    f.keep_job("a", now + 100, 2, answer);
    f.keep_job("b", now + 100, 2, answer);
    f.keep_job("c", now + 100, 2, answer);
    q.path = "/v1/videos/a";
    CHECK(f.kept_job(q) == nullptr);
    q.path = "/v1/videos/b";
    CHECK(f.kept_job(q) != nullptr);
    q.path = "/v1/videos/c";
    CHECK(f.kept_job(q) != nullptr);
}

TEST(metrics_from_several_models_declare_each_family_once) {
    const std::string a =
        "# HELP rad_requests_total Requests.\n# TYPE rad_requests_total counter\n"
        "rad_requests_total{model_name=\"a\"} 3\n"
        "# HELP rad_step_seconds Step time.\n# TYPE rad_step_seconds histogram\n"
        "rad_step_seconds_bucket{model_name=\"a\",le=\"0.1\"} 1\nrad_step_seconds_sum{model_name=\"a\"} 0.05\n";
    const std::string b =
        "# HELP rad_requests_total Requests.\n# TYPE rad_requests_total counter\n"
        "rad_requests_total{model_name=\"b\"} 5\n";
    const std::string m = merge_metrics({ a, b });
    CHECK_EQ(m,
             "# HELP rad_requests_total Requests.\n# TYPE rad_requests_total counter\n"
             "rad_requests_total{model_name=\"a\"} 3\nrad_requests_total{model_name=\"b\"} 5\n"
             "# HELP rad_step_seconds Step time.\n# TYPE rad_step_seconds histogram\n"
             "rad_step_seconds_bucket{model_name=\"a\",le=\"0.1\"} 1\n"
             "rad_step_seconds_sum{model_name=\"a\"} 0.05\n");
}


TEST(model_cards_report_declared_and_learnt_capabilities_without_waking_models) {
    Fixture model;
    DemandLog demand;
    LoopbackFront lf;
    Front& front = lf.front;
    demand.wire(front);
    const json configured = {{"video_generation", true}, {"video_max_frames", 345}};
    front.add("test-model", {"alias"}, 100, false, {}, false, 0, false, configured.dump());
    front.add("pool", {}, 100, false, {"test-model"});
    front.add("unknown", {}, 100, false);
    REQUIRE(lf.start());
    httplib::Client client = lf.client(2);
    const auto check_cold = [&](const json& expected) {
        const auto list = client.Get("/v1/models");
        REQUIRE(list && list->status == 200);
        const json data = json::parse(list->body)["data"];
        for (const char* id : {"test-model", "alias", "pool"}) {
            const json* card = find_card(data, id);
            REQUIRE(card);
            CHECK_EQ(card->value("state", ""), "cold");
            CHECK(card->contains("capabilities") && (*card)["capabilities"] == expected);
            const auto detail = client.Get(std::string("/v1/models/") + id);
            REQUIRE(detail && detail->status == 200);
            const json one = json::parse(detail->body);
            CHECK(one.contains("capabilities") && one["capabilities"] == expected);
        }
        const json* unknown = find_card(data, "unknown");
        REQUIRE(unknown);
        CHECK(!unknown->contains("capabilities"));
        CHECK(demand.empty());
    };
    check_cold(configured);
    front.attach("test-model", {"alias"}, model.srv.get());
    REQUIRE(front.detach("test-model", 100));
    check_cold(json::parse(model.srv->capabilities_json()));
    const json replacement = {{"embedding", true}};
    front.update("test-model", {"alias"}, 100, false, false, 0, replacement.dump(), true);
    check_cold(replacement);
    front.seed_caps("test-model", R"({"chat":true,"embedding":false})");
    check_cold({{"chat", true}, {"embedding", true}});
}

/* Exercise the public routes: both cards and collection reads retain the server while they
 * inspect it, but only a request for work changes its idle clock and use count. */
TEST(model_discovery_does_not_restart_the_idle_clock) {
    Fixture model;
    std::atomic<bool> held_during_description{ false };
    LoopbackFront lf;
    Front& front = lf.front;
    front.add("test-model", {}, 100, false);
    front.attach("test-model", {}, model.srv.get());
    front.set_describe([&front, &held_during_description](const std::string& name) {
        held_during_description.store(front.activity(name).leases == 1);
        return std::string("{}");
    });
    REQUIRE(lf.start());
    httplib::Client client = lf.client(2);
    const auto before = front.activity("test-model");
    for (const char* path : { "/v1/models", "/models", "/v1/models/test-model" }) {
        const auto response = client.Get(path);
        CHECK(response != nullptr);
        if (!response) continue;
        CHECK_EQ(response->status, 200);
        const json card = json::parse(response->body, nullptr, false);
        CHECK(card.is_object());
        if (std::string(path) == "/v1/models/test-model")
            CHECK_EQ(card.value("id", ""), "test-model");
        else {
            CHECK(card.contains("data"));
            if (card.contains("data")) {
                CHECK(!card["data"].empty());
                if (!card["data"].empty()) CHECK_EQ(card["data"][0].value("id", ""), "test-model");
            }
        }
        const auto after = front.activity("test-model");
        CHECK_EQ(after.uses, before.uses);
        CHECK_EQ(after.last_used_ns, before.last_used_ns);
        CHECK_EQ(after.leases, 0);
    }
    CHECK(held_during_description.load());
    const auto response = client.Post("/v1/completions", comp_body("test-model"), "application/json");
    CHECK(response != nullptr);
    if (response) CHECK_EQ(response->status, 200);
    const auto after_work = front.activity("test-model");
    CHECK_EQ(after_work.uses, before.uses + 1);
    CHECK(after_work.last_used_ns >= before.last_used_ns);
    CHECK_EQ(after_work.leases, 0);
}

TEST(discovery_keeps_declared_limits_after_parking_and_unloading) {
    FakeImageGen image;
    image.inf.max_refs = 0;
    image.inf.max_tokens = 768;
    Fixture model(Fixture::Tweak{[&](ServerOptions& o, Deps& d) {
        o.model_id = "painter";
        d.images = &image;
    }});
    LoopbackFront lf;
    Front& front = lf.front;
    DemandLog demands;
    demands.wire(front);
    front.add("painter", {}, 100, false);
    front.add("gallery", {"gallery-alias"}, 100, false, {"painter"});
    REQUIRE(lf.start());
    httplib::Client client = lf.client(2);

    auto check = [&](const char* state, const json& expected) {
        const auto listing = client.Get("/v1/models");
        REQUIRE(listing && listing->status == 200);
        const json data = json::parse(listing->body)["data"];
        for (const char* id : {"painter", "gallery", "gallery-alias"}) {
            const json* listed = find_card(data, id);
            REQUIRE(listed);
            CHECK_EQ(listed->value("state", ""), state);
            const auto detail = client.Get(std::string("/v1/models/") + id);
            REQUIRE(detail && detail->status == 200);
            const json card = json::parse(detail->body);
            for (const json* item : {listed, &card}) {
                CHECK_EQ(item->contains("capabilities"), !expected.is_null());
                if (!expected.is_null()) CHECK(item->at("capabilities") == expected);
            }
        }
        CHECK(demands.empty());
        CHECK_EQ(front.activity("painter").uses, 0u);
    };
    check("cold", nullptr);
    front.attach("painter", {}, model.srv.get());
    const json caps = json::parse(model.srv->capabilities_json());
    CHECK(caps.value("image_generation", false));
    check("resident", caps);
    REQUIRE(front.detach("painter", 0));
    front.set_parked("painter", true);
    check("parked", caps);
    front.set_parked("painter", false);
    check("cold", caps);
}

/* A model's configured context is on its card before it loads, so a client sizes a session
 * without waking it; an open engine's own card still says what it serves. */
TEST(a_card_reports_the_configured_context_without_an_engine) {
    Fixture chat(Fixture::Tweak{[](ServerOptions& o, Deps&) {
        o.model_id = "chat";
        o.max_ctx = 32768;
    }});
    LoopbackFront lf;
    Front& front = lf.front;
    DemandLog demanded;
    demanded.wire(front);
    front.add("chat", {}, 100, false, {}, false, 65536);
    front.add("long", {"long-alias"}, 100, false, {}, false, 131072);
    front.add("trained", {}, 100, false);
    front.add("pool", {}, 100, false, {"long", "trained"});
    REQUIRE(lf.start());
    httplib::Client client = lf.client(2);

    auto listed = [&](const char* id) {
        const auto r = client.Get("/v1/models");
        CHECK(r && r->status == 200);
        if (!r || r->status != 200) return json::object();
        const json data = json::parse(r->body)["data"];
        const json* card = find_card(data, id);
        CHECK(card != nullptr);
        return card ? *card : json::object();
    };
    auto single = [&](const char* id) {
        const auto r = client.Get(std::string("/v1/models/") + id);
        CHECK(r && r->status == 200);
        return r && r->status == 200 ? json::parse(r->body) : json::object();
    };
    for (const char* id : { "long", "long-alias", "pool" }) {
        CHECK_EQ(listed(id).value("max_model_len", 0), 131072);
        CHECK_EQ(single(id).value("max_model_len", 0), 131072);
    }
    CHECK(!listed("trained").contains("max_model_len"));
    CHECK(!single("trained").contains("max_model_len"));
    CHECK_EQ(listed("chat").value("max_model_len", 0), 65536);

    front.set_parked("long", true);
    CHECK_EQ(listed("long").value("state", ""), "parked");
    CHECK_EQ(single("long").value("max_model_len", 0), 131072);
    front.update("long", {"long-alias"}, 100, false, false, 8192);
    CHECK_EQ(listed("long").value("max_model_len", 0), 8192);

    front.attach("chat", {}, chat.srv.get());
    CHECK_EQ(listed("chat").value("max_model_len", 0), 32768);
    CHECK_EQ(single("chat").value("max_model_len", 0), 32768);
    CHECK(demanded.empty());
}

/* A virtual id (§8.5) is not a model: it routes to whichever member answers, refuses reads
 * without waking one, and its card describes the member it routes to. */
TEST(a_virtual_id_routes_to_the_resident_member) {
    Fixture flashnext(Fixture::Tweak{[](ServerOptions& o, Deps&) { o.model_id = "flashnext"; }});
    Fixture qwen(Fixture::Tweak{[](ServerOptions& o, Deps&) { o.model_id = "qwen"; }});
    LoopbackFront lf;
    Front& front = lf.front;
    DemandLog demanded;
    demanded.wire(front);
    front.add("flashnext", {}, 300, false);
    front.add("qwen", {}, 300, false);
    front.add("coding", {"assist"}, 300, false, {"flashnext", "qwen"});
    REQUIRE(lf.start());
    httplib::Client client = lf.client(10);

    /* Cold: a request naming the virtual id asks for the front of the pool and waits on it;
     * the timeout names both the id and the member. */
    auto r = client.Post("/v1/completions", comp_body("coding"), "application/json");
    CHECK(r != nullptr);
    if (r) CHECK_EQ(r->status, 503);
    if (r) CHECK(r->body.find("routes to 'flashnext'") != std::string::npos);
    CHECK(!demanded.empty());
    if (!demanded.empty()) CHECK_EQ(demanded.front_or_empty(), "flashnext");
    demanded.clear();   /* what comes next must ask for nothing */

    /* Reads do not wake a model, and say so through the routing. */
    if (const auto cold_health = client.Get("/health?model=coding")) {
        CHECK_EQ(cold_health->status, 503);
        const json j = json::parse(cold_health->body, nullptr, false);
        CHECK_EQ(j.value("model", ""), "flashnext");
        CHECK_EQ(j.value("via", ""), "coding");
    } else CHECK(false);

    if (const auto cards = client.Get("/v1/models")) {
        const json data = json::parse(cards->body)["data"];
        const json* coding = find_card(data, "coding");
        CHECK(coding != nullptr);
        if (coding) {
            CHECK(coding->value("virtual", false));
            CHECK_EQ(coding->value("routes_to", ""), "flashnext");
            CHECK_EQ(coding->value("state", ""), "cold");
        }
    } else CHECK(false);
    CHECK(demanded.empty());   /* the reads above woke nothing */

    /* The single card of a virtual id describes the member it routes to, under the name that
     * was asked -- cold as well as resident (§8.5). */
    struct CardCase { const char* path; const char* id; bool check_state; };
    for (const CardCase& tc : { CardCase{ "/v1/models/coding", "coding", true },
                                CardCase{ "/v1/models/assist", "assist", false } }) {
        const auto card = client.Get(tc.path);
        CHECK(card != nullptr);
        if (!card) continue;
        CHECK_EQ(card->status, 200);
        const json j = json::parse(card->body, nullptr, false);
        CHECK_EQ(j.value("id", ""), tc.id);
        CHECK(j.value("virtual", false));
        CHECK_EQ(j.value("routes_to", ""), "flashnext");
        if (tc.check_state) CHECK_EQ(j.value("state", ""), "cold");
    }

    front.attach("qwen", {}, qwen.srv.get());
    /* The resident member answers -- under its own name: the body named `coding` or `assist`,
     * the server serves `qwen`, and the adapter-less rewrite is what made them meet. */
    for (const char* name : { "coding", "assist" }) {
        r = client.Post("/v1/completions", comp_body(name), "application/json");
        CHECK(r != nullptr);
        if (r) {
            CHECK_EQ(r->status, 200);
            CHECK_EQ(json::parse(r->body, nullptr, false).value("model", ""), "qwen");
        }
    }
    if (const auto warm_cards = client.Get("/v1/models")) {
        const json data = json::parse(warm_cards->body)["data"];
        const json* coding = find_card(data, "coding");
        CHECK(coding != nullptr);
        if (coding) {
            CHECK(coding->value("virtual", false));
            CHECK_EQ(coding->value("routes_to", ""), "qwen");
            CHECK_EQ(coding->value("state", ""), "resident");
        }
    }
    /* Once a member is resident the reads route through it: health answers through the member
     * and still says which id was asked; the single card keeps the markers. */
    if (const auto warm_health = client.Get("/health?model=coding")) {
        CHECK_EQ(warm_health->status, 200);
        CHECK_EQ(json::parse(warm_health->body, nullptr, false).value("via", ""), "coding");
    } else CHECK(false);
    if (const auto warm_card = client.Get("/v1/models/coding")) {
        CHECK_EQ(warm_card->status, 200);
        const json j = json::parse(warm_card->body, nullptr, false);
        CHECK_EQ(j.value("id", ""), "coding");
        CHECK(j.value("virtual", false));
        CHECK_EQ(j.value("routes_to", ""), "qwen");
    } else CHECK(false);

    /* The member's own name keeps its force-load semantics: flashnext is cold and naming it
     * demands flashnext, not the resident qwen. */
    demanded.clear();
    r = client.Post("/v1/completions", comp_body("flashnext"), "application/json");
    CHECK(r != nullptr);
    if (r) CHECK_EQ(r->status, 503);
    CHECK(!demanded.empty());
    if (!demanded.empty()) CHECK_EQ(demanded.front_or_empty(), "flashnext");
}

/* metadata (add, update) rides every card of the name and its aliases, from the entry and not the
 * engine, so cold and resident cards carry the same; a name without it has no field. */
TEST(cards_carry_the_operator_metadata) {
    Fixture qwen(Fixture::Tweak{[](ServerOptions& o, Deps&) { o.model_id = "qwen"; }});
    LoopbackFront lf;
    Front& front = lf.front;
    const std::string md = "{\"display_name\":\"Qwen\",\"tags\":[\"chat\"]}";
    front.add("qwen", {"chat"}, 300, false, {}, false, 0, false, {}, {}, md);
    front.add("plain", {}, 300, false);
    front.add("coding", {}, 300, false, {"qwen"}, false, 0, false, {}, {},
              "{\"display_name\":\"Coding\"}");
    REQUIRE(lf.start());
    httplib::Client client = lf.client(10);
    const json want = json::parse(md);

    auto check_cards = [&] {
        const auto list = client.Get("/v1/models");
        REQUIRE(list != nullptr);
        const json data = json::parse(list->body)["data"];
        for (const char* id : { "qwen", "chat" }) {
            const json* c = find_card(data, id);
            CHECK(c != nullptr);
            if (c) CHECK_EQ((*c)["metadata"], want);
        }
        const json* coding = find_card(data, "coding");
        CHECK(coding != nullptr);
        if (coding) CHECK_EQ((*coding)["metadata"].value("display_name", ""), "Coding");
        const json* plain = find_card(data, "plain");
        CHECK(plain != nullptr);
        if (plain) CHECK(!plain->contains("metadata"));
        for (const char* path : { "/v1/models/qwen", "/v1/models/chat" }) {
            const auto one = client.Get(path);
            CHECK(one != nullptr);
            if (!one) continue;
            const json j = json::parse(one->body, nullptr, false);
            CHECK_EQ(j.value("id", ""), "qwen");
            CHECK_EQ(j["metadata"], want);
        }
        if (const auto one = client.Get("/v1/models/coding"))
            CHECK_EQ(json::parse(one->body)["metadata"].value("display_name", ""), "Coding");
        else CHECK(false);
        if (const auto one = client.Get("/v1/models/plain"))
            CHECK(!json::parse(one->body).contains("metadata"));
        else CHECK(false);
    };
    check_cards();   /* cold */
    front.attach("qwen", {"chat"}, qwen.srv.get());
    check_cards();   /* resident */

    /* A reload restates it: the new value from then on, and none once it is gone. */
    front.update("qwen", {"chat"}, 300, false, false, 0, {}, false, {}, "{\"tier\":\"fast\"}");
    if (const auto one = client.Get("/v1/models/chat"))
        CHECK_EQ(json::parse(one->body)["metadata"], json::parse("{\"tier\":\"fast\"}"));
    else CHECK(false);
    front.update("qwen", {"chat"}, 300, false);
    if (const auto one = client.Get("/v1/models/qwen"))
        CHECK(!json::parse(one->body).contains("metadata"));
    else CHECK(false);
}

/* The pool is a preference order: its front answers among co-resident members, demand steps
 * over a failed preference whose retry is pending, and an all-failed pool refuses by its front. */
TEST(a_virtual_id_follows_the_pool_preference_order) {
    Fixture flashnext(Fixture::Tweak{[](ServerOptions& o, Deps&) { o.model_id = "flashnext"; }});
    Fixture qwen(Fixture::Tweak{[](ServerOptions& o, Deps&) { o.model_id = "qwen"; }});
    LoopbackFront lf;
    Front& front = lf.front;
    DemandLog demanded;
    demanded.wire(front);
    front.add("flashnext", {}, 300, false);
    front.add("qwen", {}, 300, false);
    front.add("coding", {}, 300, false, {"flashnext", "qwen"});
    REQUIRE(lf.start());
    httplib::Client client = lf.client(10);

    /* Co-resident members: qwen opened first, yet flashnext -- the front of the pool -- takes the
     * request the moment it is open too. */
    front.attach("qwen", {}, qwen.srv.get());
    front.attach("flashnext", {}, flashnext.srv.get());
    auto r = client.Post("/v1/completions", comp_body("coding"), "application/json");
    CHECK(r != nullptr);
    if (r) {
        CHECK_EQ(r->status, 200);
        CHECK_EQ(json::parse(r->body, nullptr, false).value("model", ""), "flashnext");
    }

    /* A failed front is not demanded while its retry is pending: the request asks the next
     * preference and waits on it instead. */
    CHECK(front.detach("flashnext", 5000));
    front.fail("flashnext", "boom", "insufficient_memory", 60000);
    CHECK(front.detach("qwen", 5000));
    demanded.clear();
    r = client.Post("/v1/completions", comp_body("coding"), "application/json");
    CHECK(r != nullptr);
    if (r) {
        CHECK_EQ(r->status, 503);
        CHECK(r->body.find("routes to 'qwen'") != std::string::npos);
    }
    CHECK(demanded.contains("qwen"));
    CHECK(!demanded.contains("flashnext"));

    /* Every preference failed within its window: the refusal names the front of the pool and
     * carries its Retry-After -- demand stays quiet until a retry opens. */
    front.fail("qwen", "boom", "insufficient_memory", 60000);
    demanded.clear();
    r = client.Post("/v1/completions", comp_body("coding"), "application/json");
    CHECK(r != nullptr);
    if (r) {
        CHECK_EQ(r->status, 503);
        CHECK(r->body.find("routes to 'flashnext'") != std::string::npos);
        CHECK(r->has_header("Retry-After"));
    }
    CHECK(demanded.empty());
}

/* With balance, co-resident members share the load: a request goes to the open member with the
 * fewest responses in flight, so a second copy of a model on another card takes requests while the
 * first is busy; on a tie (an idle pool) the front of the pool still answers. */
TEST(a_balanced_virtual_id_routes_to_its_least_busy_open_member) {
    Fixture gpu0(Fixture::Tweak{[](ServerOptions& o, Deps&) { o.model_id = "embed-gpu0"; }});
    Fixture gpu1(Fixture::Tweak{[](ServerOptions& o, Deps&) { o.model_id = "embed-gpu1"; }});
    LoopbackFront lf;
    Front& front = lf.front;
    front.add("embed-gpu0", {}, 300, false);
    front.add("embed-gpu1", {}, 300, false);
    front.add("embed", {}, 300, false, {"embed-gpu0", "embed-gpu1"}, false, 0, /*balance=*/true);
    front.add("embed-ordered", {}, 300, false, {"embed-gpu0", "embed-gpu1"});
    REQUIRE(lf.start());
    front.attach("embed-gpu0", {}, gpu0.srv.get());
    front.attach("embed-gpu1", {}, gpu1.srv.get());
    auto answered_by = [&](httplib::Client& c) {
        auto r = c.Post("/v1/completions", comp_body("embed"), "application/json");
        return r && r->status == 200 ? json::parse(r->body, nullptr, false).value("model", "")
                                     : std::string("(failed)");
    };

    /* Idle: the front of the pool answers. */
    httplib::Client client = lf.client(10);
    CHECK_EQ(answered_by(client), "embed-gpu0");

    /* A request that never finishes holds gpu0 (its client gives up after a second): the next
     * request goes to gpu1, which is idle. A pool without balance still routes to its front,
     * busy or not (a virtual id's activity is the member it routes to). */
    gpu0.sched.reply = "abcdefgh";
    gpu0.sched.hang = true;
    std::thread holder([&] {
        httplib::Client c = lf.client(1);
        (void)answered_by(c);
    });
    REQUIRE(eventually([&] { return front.activity("embed-gpu0").leases == 1; }));
    CHECK_EQ(front.activity("embed").leases, 0);
    CHECK_EQ(front.activity("embed-ordered").leases, 1);
    CHECK_EQ(answered_by(client), "embed-gpu1");
    holder.join();

    /* Both idle again: back to the front. */
    REQUIRE(eventually([&] { return front.activity("embed-gpu0").leases == 0; }));
    gpu0.sched.hang = false;
    CHECK_EQ(answered_by(client), "embed-gpu0");
}

/* A request that joined a member loading follows the handover: whichever member opens first
 * answers it (§8.5), and it is never left waiting on the one that lost the race. */
TEST(a_request_joins_a_loading_member_and_follows_the_first_to_open) {
    Fixture flashnext(Fixture::Tweak{[](ServerOptions& o, Deps&) { o.model_id = "flashnext"; }});
    Fixture qwen(Fixture::Tweak{[](ServerOptions& o, Deps&) { o.model_id = "qwen"; }});
    LoopbackFront lf;
    Front& front = lf.front;
    DemandLog demanded;
    demanded.wire(front);
    front.add("flashnext", {}, 10000, false);
    front.add("qwen", {}, 10000, false);
    front.add("coding", {}, 10000, false, {"flashnext", "qwen"});
    REQUIRE(lf.start());
    httplib::Client client = lf.client(30);
    httplib::Result answer;
    std::thread worker([&] {
        answer = client.Post("/v1/completions", comp_body("coding"), "application/json");
    });
    /* Wait for the request to ask for its member: the demand is its arrival signal. */
    const bool arrived = demanded.wait_any(10);
    CHECK(arrived);
    if (arrived) {
        CHECK_EQ(demanded.front_or_empty(), "flashnext");   /* it asked for the preferred member */
        /* Another request brings qwen up first while flashnext still waits for room: the
         * waiting request re-routes onto the member that opened, rather than sitting through
         * the preferred member's slower load. */
        front.loading("qwen");
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        front.attach("qwen", {}, qwen.srv.get());
    }
    worker.join();
    CHECK(answer != nullptr);
    if (answer) {
        CHECK_EQ(answer->status, 200);
        CHECK_EQ(json::parse(answer->body, nullptr, false).value("model", ""), "qwen");
    }
}

/* With nothing open, a pool asks for the first member the fleet says has room beside busy
 * work (set_room), else -- room unknown, the default -- for the first, as before. A
 * low-priority request does not ask by room. */
TEST(a_cold_pool_asks_for_the_first_member_with_room) {
    LoopbackFront lf;
    Front& front = lf.front;
    DemandLog demanded;
    demanded.wire(front);
    front.add("fast", {}, 100, false);
    front.add("one", {}, 100, false);
    front.add("klein", {}, 100, false, {"fast", "one"});
    REQUIRE(lf.start());
    httplib::Client client = lf.client(10);
    auto ask = [&](const std::string& body) {
        demanded.clear();
        const auto r = client.Post("/v1/completions", body, "application/json");
        CHECK(r != nullptr);
        if (r) CHECK_EQ(r->status, 503);
        return demanded.front_or_empty();
    };
    CHECK_EQ(ask(comp_body("klein")), "fast");
    front.set_room("one", true);
    CHECK_EQ(ask(comp_body("klein")), "one");
    CHECK_EQ(ask(R"({"model":"klein","prompt":"hello","max_tokens":2,"priority":-1})"), "fast");
    front.set_room("fast", true);
    CHECK_EQ(ask(comp_body("klein")), "fast");
}

/* pool-spill: an open member holding that many requests sends new ones to a member that has
 * room (and answers them there once it opens); without room, or for a low-priority request, or
 * with spill off, they stay on the open member. Nothing in flight moves. */
TEST(a_busy_pool_member_spills_to_a_member_with_room) {
    Fixture fast(Fixture::Tweak{[](ServerOptions& o, Deps&) { o.model_id = "fast"; }});
    Fixture one(Fixture::Tweak{[](ServerOptions& o, Deps&) { o.model_id = "one"; }});
    LoopbackFront lf;
    Front& front = lf.front;
    DemandLog demanded;
    demanded.wire(front);
    front.add("fast", {}, 100, false);
    front.add("one", {}, 100, false);
    front.add("klein", {}, 100, false, {"fast", "one"});
    front.set_spill("klein", 1);
    front.add("plain", {}, 100, false, {"fast", "one"});
    REQUIRE(lf.start());
    httplib::Client client = lf.client(10);
    auto served = [&](const std::string& body) {
        demanded.clear();
        const auto r = client.Post("/v1/completions", body, "application/json");
        CHECK(r != nullptr);
        if (!r || r->status != 200) return std::string();
        return json::parse(r->body, nullptr, false).value("model", std::string());
    };
    front.attach("fast", {}, fast.srv.get());
    front.set_room("one", true);
    CHECK_EQ(served(comp_body("klein")), "fast");   /* idle: no spill */

    std::shared_ptr<void> busy;
    REQUIRE(front.partner("fast", &busy) == fast.srv.get());
    CHECK_EQ(served(comp_body("klein")), "");       /* spilled to one: cold, so it waits */
    CHECK_EQ(demanded.front_or_empty(), "one");
    CHECK_EQ(served(comp_body("plain")), "fast");   /* spill off: as before */
    CHECK_EQ(served(R"({"model":"klein","prompt":"hello","max_tokens":2,"priority":-1})"), "fast");
    CHECK(demanded.empty());
    front.set_room("one", false);
    CHECK_EQ(served(comp_body("klein")), "fast");   /* no room beside busy work: stays */

    front.attach("one", {}, one.srv.get());
    CHECK_EQ(served(comp_body("klein")), "one");    /* open below the threshold */
    busy.reset();
    CHECK_EQ(served(comp_body("klein")), "fast");   /* the preferred member is free again */
    if (const auto cards = client.Get("/v1/models")) {
        const json data = json::parse(cards->body)["data"];
        const json* k = find_card(data, "klein");
        CHECK(k != nullptr);
        if (k) CHECK(k->value("pool", json()) == json::array({"fast", "one"}));
    } else CHECK(false);
}

/* What a request asks of a pool member, and whether a member's card takes it: a limit the card
 * does not state takes anything. */
TEST(a_pool_request_fits_by_the_member_card) {
    HttpRequest q;
    q.body = R"({"model":"v","size":"2048x2048","images":["a","b","c","d"],"loras":[{"name":"x"}],"priority":-3,"n":3})";
    const Front::Ask a = Front::read_ask(q);
    CHECK_EQ(a.width, 2048);
    CHECK_EQ(a.height, 2048);
    CHECK_EQ(a.refs, 4);
    CHECK_EQ(a.n, 3);
    CHECK(a.loras);
    CHECK(a.low);
    HttpRequest form;
    form.form = { FormPart{ "image[]", "", "", "x" }, FormPart{ "image[]", "", "", "y" },
                  FormPart{ "seconds", "", "", "8" } };
    const Front::Ask f = Front::read_ask(form);
    CHECK_EQ(f.refs, 2);
    CHECK_EQ(f.seconds, 8.0);
    CHECK(!f.low);

    CHECK(Front::fits("", a));
    CHECK(Front::fits(R"({"chat":true})", a));
    const std::string small = R"({"image_generation":true,"image_edit":true,"image_max_output_pixels":1806336,"image_max_ref_images":3})";
    const std::string large = R"({"image_generation":true,"image_edit":true,"image_max_output_pixels":4194304,"image_max_ref_images":4})";
    CHECK(!Front::fits(small, a));
    CHECK(Front::fits(large, a));
    CHECK(!Front::fits(R"({"image_generation":true,"image_edit":false})", a));
    CHECK(!Front::fits(R"({"loras":false})", a));
    CHECK(!Front::fits(R"({"image_max_batch":2})", a));
    CHECK(Front::fits(R"({"image_max_batch":4})", a));
    const std::string video = R"({"video_max_frames":121,"video_fps_num":24,"video_fps_den":1})";
    CHECK(!Front::fits(video, f));
    Front::Ask shorter = f;
    shorter.seconds = 5;
    CHECK(Front::fits(video, shorter));

    /* A pool's card states the widest limits among its members, and why it refuses. */
    const json pool = json::parse(Front::pool_caps(small, {small, large, ""}));
    CHECK_EQ(pool.value("image_max_ref_images", 0), 4);
    CHECK(pool["image_max_ref_images"].is_number_integer());
    CHECK_EQ(pool.value("image_max_output_pixels", 0), 4194304);
    CHECK_EQ(json::parse(Front::pool_caps(R"({"image_max_batch":2})", {R"({"image_max_batch":2})", R"({"image_max_batch":4})"})).value("image_max_batch", 0), 4);
    CHECK(!json::parse(Front::pool_caps(small, {small, R"({"image_generation":true})"})).contains("image_max_ref_images"));
    Front::Ask five = a;
    five.refs = 5;
    CHECK_EQ(Front::misfit(pool.dump(), five), "takes at most 4 pictures a request");
}

/* A reload that drops a virtual id removes the name while a request still waits through it:
 * the removal drains behind that wait -- the routing it reads is never freed underneath -- and
 * the request completes on the member it was waiting for. */
TEST(removing_a_virtual_id_drains_behind_a_request_waiting_through_it) {
    Fixture qwen(Fixture::Tweak{[](ServerOptions& o, Deps&) { o.model_id = "qwen"; }});
    LoopbackFront lf;
    Front& front = lf.front;
    DemandLog demanded;
    demanded.wire(front);
    front.add("qwen", {}, 10000, false);
    front.add("coding", {}, 10000, false, {"qwen"});
    REQUIRE(lf.start());
    httplib::Client client = lf.client(30);
    httplib::Result answer;
    std::thread worker([&] {
        answer = client.Post("/v1/completions", comp_body("coding"), "application/json");
    });
    const bool arrived = demanded.wait_any(10);
    CHECK(arrived);
    if (!arrived) {
        /* Stop first: cutting the listener ends the blocked Post, so the worker can be joined
         * while `client` and `answer` are still alive. */
        front.stop();
        worker.join();
        return;
    }
    /* The reload drops the id mid-wait. The entered flag says the reloader got to the call:
     * the wait has been counted on the virtual name since before the demand fired, so a
     * draining remove cannot return before the attach below no matter how it is scheduled. */
    std::atomic<bool> removed{false};
    std::mutex rm;
    std::condition_variable rcv;
    bool entered = false;
    std::thread reloader([&] {
        {
            std::lock_guard<std::mutex> lk(rm);
            entered = true;
        }
        rcv.notify_all();
        front.remove("coding");
        removed.store(true);
    });
    {
        std::unique_lock<std::mutex> lk(rm);
        CHECK(rcv.wait_for(lk, std::chrono::seconds(10), [&] { return entered; }));
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    CHECK(!removed.load());   /* it drains behind the request that waits through the name */
    front.attach("qwen", {}, qwen.srv.get());   /* the member opens and the wait ends */
    worker.join();
    CHECK(answer != nullptr);
    if (answer) {
        CHECK_EQ(answer->status, 200);
        CHECK_EQ(json::parse(answer->body, nullptr, false).value("model", ""), "qwen");
    }
    reloader.join();
    CHECK(removed.load());
    /* The dropped id answers 404 to the next request; the member keeps serving its own name. */
    const auto gone = client.Post("/v1/completions", comp_body("coding"), "application/json");
    CHECK(gone != nullptr);
    if (gone) CHECK_EQ(gone->status, 404);
    CHECK(!front.is_virtual("coding"));
}

/* `virtual:tail` and `alias:tail` are the member's adapter: it is acquired on the member's
 * server under the tail's own name, and the lease is counted under that member's adapter
 * exactly as `member:tail` would be. */
TEST(an_adapter_named_through_a_virtual_id_is_counted_on_the_member) {
    std::mutex gm;
    std::string acquired;
    Fixture qwen(Fixture::Tweak{[&](ServerOptions& o, Deps&) {
        o.model_id = "qwen";
        o.lora_names = [] { return std::vector<std::string>{"sql"}; };
        o.lora_acquire = [&](const std::string& m, int32_t*, uint64_t*, std::shared_ptr<void>*) {
            if (m != "sql") return (int)RAD_E_INVAL;
            std::lock_guard<std::mutex> lk(gm);
            acquired = m;
            return (int)RAD_OK;
        };
        o.lora_load = [](const std::string&, const std::string&, std::string* e) {
            *e = "the fake loads nothing"; return (int)RAD_E_INVAL;
        };
    }});
    LoopbackFront lf;
    Front& front = lf.front;
    front.add("qwen", {}, 10000, false);
    front.add("coding", {"assist"}, 10000, false, {"qwen"});
    front.attach("qwen", {}, qwen.srv.get());
    REQUIRE(lf.start());
    httplib::Client client = lf.client(30);
    /* The fake scheduler takes requests and leaves them for the test: the request rests inside
     * the member with its lease held, which is when the front's books can be read. */
    qwen.sched.manual = true;
    auto seen_n = [&] {
        std::lock_guard<std::mutex> lk(qwen.sched.mu);
        return qwen.sched.seen.size();
    };
    auto probe = [&](const char* model, size_t expect_seen) {
        httplib::Result answer;
        std::thread worker([&] {
            answer = client.Post("/v1/completions", comp_body(model), "application/json");
        });
        const bool got = eventually([&] { return seen_n() == expect_seen; });
        CHECK(got);
        {
            std::lock_guard<std::mutex> lk(gm);
            CHECK_EQ(acquired, "sql");   /* the member is asked for `sql`, not `coding:sql` */
        }
        /* The lease is booked on the member's adapter -- the whole point of the extraction. */
        CHECK_EQ(front.adapter_leases("qwen", "sql"), 1);
        if (got) qwen.sched.finish(seen_n() - 1, Finish::Stop);
        worker.join();
        CHECK(answer != nullptr);
        if (answer) {
            CHECK_EQ(answer->status, 200);
            CHECK_EQ(json::parse(answer->body, nullptr, false).value("model", ""), "sql");
        }
    };
    probe("coding:sql", 1);   /* the virtual name */
    probe("assist:sql", 2);   /* and its alias */
    probe("qwen:sql", 3);     /* the member's own base:adapter spelling */
    qwen.sched.manual = false;
    CHECK_EQ(front.adapter_leases("qwen", "sql"), 0);   /* every lease was given back */
}

TEST(health_error_detail_is_gated_behind_operator_rule) {
    LoopbackFront lf(loopback_opts("k"));
    Front& front = lf.front;
    front.add("m", {}, 300, false);
    front.fail("m", "internal detail", "load_failed", 60000);
    front.set_operator_rule([](const HttpRequest& q) {
        return q.authenticated || q.raw_peer.empty();
    });
    REQUIRE(lf.start());
    httplib::Client client = lf.client(2);

    auto check_health = [&](const httplib::Headers& hdr, const char* want_error) {
        const auto r = hdr.empty() ? client.Get("/health?model=m")
                                   : client.Get("/health?model=m", hdr);
        REQUIRE(r != nullptr);
        CHECK_EQ(r->status, 503);
        const json j = json::parse(r->body, nullptr, false);
        REQUIRE(j.is_object());
        if (want_error) CHECK_EQ(j.value("error", ""), std::string(want_error));
        else CHECK(!j.contains("error"));
    };
    check_health({}, nullptr);
    check_health({ { "Authorization", "Bearer k" } }, "internal detail");
    /* Keyless local_operator rule with cross-origin header hides detail too. */
    front.set_operator_rule([](const HttpRequest& q) {
        return local_operator(q, "127.0.0.1", {}, false);
    });
    check_health({ { "Origin", "http://evil.test" } }, nullptr);
}

/* A failed load's refusal names its kind: one asking again may cure is a 503 with Retry-After, one
 * it cannot is a 500 without. */
TEST(a_failed_load_is_refused_with_its_kind) {
    LoopbackFront lf(loopback_opts("k"));
    Front& front = lf.front;
    front.add("busy", {}, 300, false);
    front.add("gone", {}, 300, false);
    front.fail("busy", "no room", "insufficient_memory", 60000);
    front.fail("gone", "no file", "weights_unavailable", 60000);
    REQUIRE(lf.start());
    httplib::Client client = lf.client(2);
    const httplib::Headers key{ { "Authorization", "Bearer k" } };
    auto ask = [&](const char* model) {
        return client.Post("/v1/chat/completions", key,
                           std::string(R"({"model":")") + model + R"(","messages":[{"role":"user","content":"hi"}]})",
                           "application/json");
    };
    auto r = ask("busy");
    REQUIRE(r != nullptr);
    CHECK_EQ(r->status, 503);
    CHECK(r->has_header("Retry-After"));
    CHECK_EQ(json::parse(r->body)["error"].value("code", ""), std::string("insufficient_memory"));
    r = ask("gone");
    REQUIRE(r != nullptr);
    CHECK_EQ(r->status, 500);
    CHECK(!r->has_header("Retry-After"));
    CHECK_EQ(json::parse(r->body)["error"].value("code", ""), std::string("weights_unavailable"));
}

/* A load out of memory for now holds a request whose wait outlasts the retry window: it asks for
 * the load again then and gets that load's outcome. One whose wait ends first is refused at once. */
TEST(a_request_waits_out_a_memory_failure_within_its_wait) {
    Front front(TransportOptions{}, 0);
    front.add("busy", {}, 5000, false);
    front.add("brief", {}, 50, false);
    DemandLog demanded;
    demanded.wire(front);
    auto ask = [&](const char* model) {
        HttpRequest q;
        q.method = "POST";
        q.path = "/v1/completions";
        q.body = comp_body(model);
        q.headers["Content-Type"] = "application/json";
        return front.forward(std::move(q));
    };
    auto code = [](const HttpResponse& r) { return json::parse(r.body)["error"].value("code", ""); };
    front.fail("brief", "no room", "insufficient_memory", 60000);
    HttpResponse r = ask("brief");
    CHECK_EQ(r.status, 503);
    CHECK_EQ(code(r), std::string("insufficient_memory"));
    CHECK(demanded.empty());

    front.fail("busy", "no room", "insufficient_memory", 200);
    std::thread loader([&] {
        if (demanded.wait_any(5)) front.fail("busy", "boom", "load_failed", 60000);
    });
    r = ask("busy");
    loader.join();
    CHECK(demanded.contains("busy"));
    CHECK_EQ(r.status, 503);
    CHECK_EQ(code(r), std::string("load_failed"));
}

/* When a client disconnects while Server::handoff_prefill is waiting on the prefill model, the
 * prefill-only request is cancelled on the prefill end and submit_all returns RAD_E_CANCELLED
 * without ever submitting the abandoned prompt to the decode end (blocking and streaming alike). */
TEST(a_client_that_leaves_during_handoff_prefill_cancels_it_and_never_submits_to_decode) {
    ParcelLayout L;
    L.slot_bytes = 64;
    L.block_tokens = 16;
    L.sig = 0x12345678ull;

    Front front(TransportOptions{}, 0);
    Fixture pre(Fixture::Tweak{[&](ServerOptions& o, Deps& d) {
        o.model_id = "pre";
        d.handoff.layout = [L] { return L; };
        d.handoff.take = [L](int64_t from, int64_t to, const ParcelLayout& want) {
            if (want != L) return std::shared_ptr<KVParcel>{};
            auto p = std::make_shared<KVParcel>();
            p->layout = L;
            p->first_token = from;
            p->n_tokens = to;
            return p;
        };
    }});
    pre.sched.manual = true;

    Fixture gen(Fixture::Tweak{[&](ServerOptions& o, Deps& d) {
        o.model_id = "gen";
        d.front = &front;
        d.handoff.prefill_model = "pre";
        d.handoff.layout = [L] { return L; };
        d.handoff.range = [](const std::vector<int32_t>& prompt, int64_t* from, int64_t* to) {
            if (prompt.size() < 32) return false;
            *from = 0;
            *to = 16;
            return true;
        };
    }});

    front.add("pre", {}, 100, false);
    front.attach("pre", {}, pre.srv.get());
    front.add("gen", {}, 100, false);
    front.attach("gen", {}, gen.srv.get());

    const std::string long_text(40, 'a');
    for (bool streaming : { false, true }) {
        std::atomic<bool> gone{ false };
        HttpRequest req;
        req.method = "POST";
        req.path = "/v1/completions";
        req.body = json({{"model", "gen"}, {"prompt", long_text}, {"max_tokens", 8},
                         {"stream", streaming}}).dump();
        req.closed = [&gone] { return gone.load(std::memory_order_acquire); };

        const size_t pre_before = pre.sched.submitted.size();
        HttpResponse res;
        std::thread caller([&] { res = gen.srv->router().dispatch(req); });

        /* Wait until the decode server has submitted the prefix to the prefill end, then hang up. */
        REQUIRE(eventually([&] {
            std::lock_guard<std::mutex> lk(pre.sched.mu);
            return pre.sched.submitted.size() > pre_before;
        }));
        gone.store(true, std::memory_order_release);
        caller.join();

        CHECK_EQ(res.status, 499);
        CHECK(pre.sched.saw_cancel());
        CHECK(gen.sched.submitted.empty());
        CHECK_EQ(gen.srv->in_flight(), 0);
    }
}

TEST(dp_prefill_virtual_pool_routes_by_prefix_hit_least_busy_and_failover) {
    Front front(TransportOptions{}, 0);
    ParcelLayout L;
    L.slot_bytes = 256;
    L.block_tokens = 16;
    L.sig = 0x99;
    L.base_sig = 0x88;
    L.container_sig = 0x77;

    std::atomic<int64_t> hit0{0}, hit1{0};
    std::atomic<bool> refuse0{false}, refuse1{false};
    std::atomic<int> takes0{0}, takes1{0};

    /* Holds every take() until `want` of them have arrived (step 4), so the requests really are in
     * flight together. Without it, on a loaded host one request can finish before the next one
     * starts, and the split depends on the tie-break between idle replicas. Bounded at 5 s so a
     * router that serializes takes fails a check instead of hanging. */
    struct Gate {
        std::mutex m;
        std::condition_variable cv;
        int want = 0, arrived = 0;
        void pass() {
            std::unique_lock<std::mutex> lk(m);
            if (want == 0) return;
            ++arrived;
            cv.notify_all();
            cv.wait_for(lk, std::chrono::seconds(5), [&] { return arrived >= want; });
        }
    } gate;

    auto make_pre = [&](const std::string& name, std::atomic<int64_t>* hit,
                        std::atomic<bool>* refuse, std::atomic<int>* takes) {
        return std::make_unique<Fixture>(Fixture::Tweak{[&, name, hit, refuse, takes](ServerOptions& o, Deps& d) {
            o.model_id = name;
            d.front = &front;
            d.handoff.layout = [L] { return L; };
            d.handoff.probe_prefix = [hit](const std::vector<int32_t>&) {
                return hit->load(std::memory_order_acquire);
            };
            d.handoff.take = [L, refuse, takes, &gate](int64_t from, int64_t to,
                                                       const ParcelLayout&)
                -> std::shared_ptr<KVParcel> {
                if (refuse->load(std::memory_order_acquire)) return nullptr;
                takes->fetch_add(1);
                gate.pass();
                auto p = std::make_shared<KVParcel>();
                p->layout = L;
                p->first_token = from;
                p->n_tokens = to;
                p->state.store(KVParcel::Ready, std::memory_order_release);
                return p;
            };
        }});
    };

    auto pre0 = make_pre("pre0", &hit0, &refuse0, &takes0);
    auto pre1 = make_pre("pre1", &hit1, &refuse1, &takes1);
    Fixture gen(Fixture::Tweak{[&](ServerOptions& o, Deps& d) {
        o.model_id = "gen";
        d.front = &front;
        d.handoff.prefill_model = "pre-pool";
        d.handoff.layout = [L] { return L; };
        d.handoff.range = [](const std::vector<int32_t>& prompt, int64_t* from, int64_t* to) {
            if (prompt.size() < 32) return false;
            *from = 0;
            *to = 16;
            return true;
        };
    }});

    front.add("pre0", {}, 100, false);
    front.attach("pre0", {}, pre0->srv.get());
    front.add("pre1", {}, 100, false);
    front.attach("pre1", {}, pre1->srv.get());
    front.add("pre-pool", {}, 100, false, {"pre0", "pre1"});
    front.add("gen", {}, 100, false);
    front.attach("gen", {}, gen.srv.get());

    /* Verify partner_candidates sees both open replicas. */
    std::vector<Front::PartnerCandidate> cands;
    front.partner_candidates("pre-pool", &cands);
    REQUIRE_EQ(cands.size(), (size_t)2);
    cands.clear();

    const std::string long_text(40, 'a');
    auto send_once = [&]() {
        HttpRequest req;
        req.method = "POST";
        req.path = "/v1/completions";
        req.body = json({{"model", "gen"}, {"prompt", long_text}, {"max_tokens", 2}}).dump();
        return gen.srv->router().dispatch(req);
    };

    /* 1. Equal idle replicas with no prefix hit: round-robin distributes across pre0 and pre1. */
    CHECK_EQ(send_once().status, 200);
    CHECK_EQ(send_once().status, 200);
    CHECK_EQ(takes0.load(), 1);
    CHECK_EQ(takes1.load(), 1);

    /* 2. Prefix affinity: when pre1 holds a prefix hit, requests route to pre1. */
    hit0.store(0);
    hit1.store(16);
    CHECK_EQ(send_once().status, 200);
    CHECK_EQ(send_once().status, 200);
    CHECK_EQ(takes0.load(), 1);
    CHECK_EQ(takes1.load(), 3);

    /* 3. Pool failover: if preferred replica pre1's pool is full (refuse1), failover to pre0! */
    refuse1.store(true);
    CHECK_EQ(send_once().status, 200);
    CHECK_EQ(takes0.load(), 2);
    CHECK_EQ(takes1.load(), 3);

    /* 4. Concurrent 4-thread arrival with no prefix hits must split exactly 2-2 across pre0/pre1
     *    even while take() has latency (no quiet-lease pollution or thundering herd). */
    refuse1.store(false);
    hit0.store(0);
    hit1.store(0);
    const int base0 = takes0.load(), base1 = takes1.load();
    gate.want = 4;
    std::vector<std::thread> workers;
    std::atomic<int> ok_cnt{0};
    for (int t = 0; t < 4; ++t) {
        workers.emplace_back([&]() {
            if (send_once().status == 200) ok_cnt.fetch_add(1);
        });
    }
    for (auto& w : workers) w.join();
    CHECK_EQ(ok_cnt.load(), 4);
    CHECK_EQ(takes0.load() - base0, 2);
    CHECK_EQ(takes1.load() - base1, 2);
    /* Active DP pool members must record uses/last_used_ns so idle-park sees handoff traffic. */
    CHECK(front.activity("pre0").uses >= 2);
    CHECK(front.activity("pre1").uses >= 2);
}

TEST(non_streaming_lease_aborts_promptly_when_client_disconnects) {
    Front front(TransportOptions{}, 0);
    front.add("cold-m", {}, 30000, false);
    std::atomic<int> demands{0};
    front.set_demand([&](const std::string&) { demands.fetch_add(1); });

    std::atomic<bool> gone{false};
    HttpRequest req;
    req.method = "POST";
    req.path = "/v1/completions";
    req.body = R"({"model":"cold-m","prompt":"hi","max_tokens":4})";
    req.closed = [&gone] { return gone.load(std::memory_order_acquire); };

    HttpResponse res;
    const auto t0 = std::chrono::steady_clock::now();
    std::thread caller([&] { res = front.forward(std::move(req)); });
    REQUIRE(eventually([&] { return front.activity("cold-m").waiting == 1; }));
    gone.store(true, std::memory_order_release);
    caller.join();
    const auto elapsed_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();

    CHECK_EQ(res.status, 499);
    CHECK_EQ(front.activity("cold-m").waiting, 0);
    CHECK(elapsed_ms < 2000);
}

TEST(virtual_pool_prefers_parked_member_over_cold_member) {
    Front front(TransportOptions{}, 0);
    front.add("m-cold", {}, 500, false);
    front.add("m-parked", {}, 500, false);
    front.set_parked("m-parked", true);
    front.add("pool", {}, 500, false, {"m-cold", "m-parked"});

    std::string demanded;
    std::mutex mu;
    front.set_demand([&](const std::string& name) {
        std::lock_guard<std::mutex> lk(mu);
        if (demanded.empty()) demanded = name;
    });

    std::atomic<bool> gone{false};
    HttpRequest req;
    req.method = "POST";
    req.path = "/v1/completions";
    req.body = R"({"model":"pool","prompt":"hi","max_tokens":4})";
    req.closed = [&gone] { return gone.load(std::memory_order_acquire); };

    std::thread caller([&] { (void)front.forward(std::move(req)); });
    REQUIRE(eventually([&] {
        std::lock_guard<std::mutex> lk(mu);
        return !demanded.empty();
    }));
    gone.store(true, std::memory_order_release);
    caller.join();
    CHECK_EQ(demanded, "m-parked");
}

TEST(prefix_cache_save_does_not_wake_cold_model) {
    Front front(TransportOptions{}, 0);
    front.add("cold-m", {}, 500, false);
    std::atomic<int> demands{0};
    front.set_demand([&](const std::string&) { demands.fetch_add(1); });

    HttpRequest req;
    req.method = "POST";
    req.path = "/admin/prefix-cache/save";
    req.body = R"({"model":"cold-m"})";
    const HttpResponse res = front.forward(std::move(req));
    CHECK_EQ(res.status, 409);
    CHECK_EQ(demands.load(), 0);
}

TEST(health_is_200_for_a_cold_optional_solo_model) {
    LoopbackFront lf;
    Front& front = lf.front;
    DemandLog demanded;
    demanded.wire(front);
    front.add("solo", {}, 500, /*required=*/false);
    REQUIRE(lf.start());
    httplib::Client client = lf.client(2);

    const auto overall = client.Get("/health");
    REQUIRE(overall != nullptr);
    CHECK_EQ(overall->status, 200);
    const json oj = json::parse(overall->body);
    CHECK_EQ(oj.value("status", ""), "ok");
    CHECK_EQ(oj["models"].value("solo", ""), "cold");

    const auto one = client.Get("/health?model=solo");
    REQUIRE(one != nullptr);
    CHECK_EQ(one->status, 503);
    CHECK_EQ(json::parse(one->body).value("status", ""), "cold");
    CHECK(demanded.empty());
}

TEST(removing_virtual_id_with_abort_waiters_returns_404_immediately) {
    Front front(TransportOptions{}, 0);
    front.add("cold-m", {}, 30000, false);
    front.add("pool", {}, 30000, false, { "cold-m" });
    front.set_demand([](const std::string&) {});

    HttpRequest req;
    req.method = "POST";
    req.path = "/v1/completions";
    req.body = R"({"model":"pool","prompt":"hi","max_tokens":4})";
    HttpResponse res;
    std::thread caller([&] { res = front.forward(std::move(req)); });
    REQUIRE(eventually([&] { return front.activity("pool").waiting == 1; }));

    const auto t0 = std::chrono::steady_clock::now();
    front.remove("pool", /*abort_waiters=*/true);
    caller.join();
    const auto ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
    CHECK_EQ(res.status, 404);
    CHECK(ms < 2000);
}

TEST(cold_loras_handles_non_boolean_capabilities_and_kept_job_validates_route_and_method) {
    Front front(TransportOptions{}, 0);
    LoraConfig lc;
    lc.adapters.push_back({ "a", "/tmp/nonexistent.safetensors" });
    front.add("m", {}, 500, false, {}, false, 0, false, R"({"image_generation":"yes","video_generation":1})", lc);
    /* Non-boolean capability values must not throw rad::Json::exception. */
    CHECK(!front.cold_loras("m").has_value());

    const int64_t later = (int64_t)std::time(nullptr) + 600;
    auto ok = [](const HttpRequest&) { return HttpResponse::json_body(200, R"({"ok":true})"); };
    front.keep_job("shape_1", later, 8, ok, "/status/");
    front.keep_job("video_1", later, 8, ok, "/v1/videos/");

    /* Cross-endpoint and wrong-method probes must not match or delete kept jobs. */
    HttpRequest bad_del;
    bad_del.method = "DELETE";
    bad_del.path = "/status/shape_1";
    CHECK(!front.kept_job(bad_del));
    HttpRequest cross;
    cross.method = "GET";
    cross.path = "/v1/videos/shape_1";
    CHECK(!front.kept_job(cross));
    HttpRequest cross2;
    cross2.method = "GET";
    cross2.path = "/status/video_1";
    CHECK(!front.kept_job(cross2));
    HttpRequest bogus_sub;
    bogus_sub.method = "GET";
    bogus_sub.path = "/v1/videos/video_1/bogus";
    CHECK(!front.kept_job(bogus_sub));

    /* Shape must still exist after the rejected DELETE /status/shape_1. */
    HttpRequest good_shape;
    good_shape.method = "GET";
    good_shape.path = "/status/shape_1";
    CHECK(front.kept_job(good_shape) != nullptr);
    /* Video GET and DELETE work on /v1/videos/video_1 only. */
    HttpRequest good_vid;
    good_vid.method = "GET";
    good_vid.path = "/v1/videos/video_1/content";
    CHECK(front.kept_job(good_vid) != nullptr);
    HttpRequest del_vid;
    del_vid.method = "DELETE";
    del_vid.path = "/v1/videos/video_1";
    CHECK(front.kept_job(del_vid) != nullptr);
    CHECK(!front.kept_job(good_vid));
}

TEST(audit26_front_partner_cancel_sse_sanitize_and_virtual_promotion) {
    /* 1. partner_candidates() unblocks promptly on cancel() and on begin_stop() rather than
     * waiting out the full load timeout. */
    {
        Front front(TransportOptions{}, 0);
        front.add("cold-pre", {}, 30000, false);
        front.set_demand([](const std::string&) {});

        std::atomic<bool> cancel{false};
        std::vector<Front::PartnerCandidate> cands;
        const auto t0 = std::chrono::steady_clock::now();
        std::thread waiter([&] {
            front.partner_candidates("cold-pre", &cands, [&] { return cancel.load(); });
        });
        REQUIRE(eventually([&] { return front.activity("cold-pre").waiting == 1; }));
        cancel.store(true);
        waiter.join();
        const auto ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
        CHECK(cands.empty());
        CHECK(ms < 2000);

        /* And begin_stop() unblocks an uncancelled partner_candidates() call immediately. */
        const auto t1 = std::chrono::steady_clock::now();
        std::thread waiter2([&] { front.partner_candidates("cold-pre", &cands); });
        REQUIRE(eventually([&] { return front.activity("cold-pre").waiting == 1; }));
        front.begin_stop();
        waiter2.join();
        const auto ms2 =
            std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t1).count();
        CHECK(cands.empty());
        CHECK(ms2 < 2000);
    }

    /* 2. forward_waiting() strips CR/LF from model suffix so SSE comments cannot inject events. */
    {
        Front front(TransportOptions{}, /*keepalive_ms=*/20);
        front.add("cold-m", {}, 5000, false);
        front.set_demand([](const std::string&) {});

        HttpRequest req;
        req.method = "POST";
        req.path = "/v1/completions";
        req.body = R"({"model":"cold-m:x\ndata: {\"injected\":true}","prompt":"hi","stream":true})";
        HttpResponse res = front.forward(std::move(req));
        CHECK_EQ(res.status, 200);
        REQUIRE(res.streaming());
        std::string chunk;
        REQUIRE(res.next(chunk));
        CHECK(chunk.starts_with(": loading model "));
        CHECK(chunk.find("\ndata: {\"injected\"") == std::string::npos);
        CHECK(chunk.find('\n') == chunk.size() - 2);
        front.begin_stop();
        while (res.next(chunk)) {}
    }

    /* 3. Hot reload promoting an ordinary Cold model into a virtual pool wakes waiters and routes
     * them to the open pool member instead of hanging until load_timeout_ms. */
    {
        Front front(TransportOptions{}, 0);
        FakeScheduler sched;
        FakeTokenizer tok;
        Deps d;
        d.sched = &sched;
        d.tok = &tok;
        ServerOptions so;
        so.model_id = "member-b";
        Server srv(d, so);
        front.add("member-b", {}, 5000, false);
        front.attach("member-b", {}, &srv);
        front.add("foo", {}, 30000, false);
        front.set_demand([](const std::string&) {});

        HttpRequest req;
        req.method = "POST";
        req.path = "/v1/completions";
        req.body = R"({"model":"foo","prompt":"hi","max_tokens":2})";
        HttpResponse res;
        const auto t0 = std::chrono::steady_clock::now();
        std::thread caller([&] { res = front.forward(std::move(req)); });
        REQUIRE(eventually([&] { return front.activity("foo").waiting == 1; }));

        /* Promote "foo" to a virtual pool backed by already-open "member-b". */
        front.add("foo", {}, 30000, false, { "member-b" });
        caller.join();
        const auto ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
        CHECK_EQ(res.status, 200);
        CHECK(ms < 3000);
        CHECK_EQ(front.activity("foo").waiting, 0);
        CHECK_EQ(front.activity("member-b").waiting, 0);
        front.detach("member-b", 1000);
    }
}

TEST(front_rejects_invalid_utf8_virtual_model_suffix_without_throwing) {
    LoopbackFront lf;
    Front& front = lf.front;
    FakeScheduler sched;
    FakeTokenizer tok;
    Deps d;
    d.sched = &sched;
    d.tok = &tok;
    ServerOptions so;
    so.model_id = "member-a";
    Server srv(d, so);
    front.add("member-a", {}, 5000, false);
    front.attach("member-a", {}, &srv);
    front.add("virt", {}, 5000, false, { "member-a" });
    REQUIRE(lf.start());
    httplib::Client client = lf.client(2);

    const auto r_health = client.Get("/health?model=virt:%ff");
    REQUIRE(r_health != nullptr);
    CHECK_EQ(r_health->status, 404);

    const auto r_models = client.Get("/v1/models/virt:%ff");
    REQUIRE(r_models != nullptr);
    CHECK_EQ(r_models->status, 404);

    const std::string bad_body =
        std::string(R"({"model":"virt:)") + "\xff" + R"(","prompt":"hi","max_tokens":2})";
    const auto r_post = client.Post("/v1/completions", bad_body, "application/json");
    REQUIRE(r_post != nullptr);
    CHECK_EQ(r_post->status, 404);

    front.detach("member-a", 1000);
}

TEST(virtual_to_ordinary_hot_reload_does_not_double_count_waiters) {
    Front front(TransportOptions{}, 0);
    FakeScheduler sched;
    FakeTokenizer tok;
    Deps d;
    d.sched = &sched;
    d.tok = &tok;
    ServerOptions so;
    so.model_id = "pool";
    Server srv(d, so);
    front.add("member-a", {}, 30000, false);
    front.add("pool", {}, 30000, false, { "member-a" });
    front.set_demand([](const std::string&) {});

    HttpRequest req;
    req.method = "POST";
    req.path = "/v1/completions";
    req.body = R"({"model":"pool","prompt":"hi","max_tokens":2})";
    HttpResponse res;
    std::thread caller([&] { res = front.forward(std::move(req)); });
    REQUIRE(eventually([&] { return front.activity("member-a").waiting == 1; }));

    /* Hot-reload "pool" from a virtual pool into an ordinary model while the request is waiting. */
    front.add("pool", {}, 30000, false);
    REQUIRE(eventually([&] { return front.activity("member-a").waiting == 0; }));
    CHECK_EQ(front.activity("pool").waiting, 1);

    /* Attach an engine to the now-ordinary "pool" model and confirm clean completion. */
    front.attach("pool", {}, &srv);
    caller.join();
    CHECK_EQ(res.status, 200);
    CHECK_EQ(front.activity("pool").waiting, 0);
    CHECK_EQ(front.activity("member-a").waiting, 0);
    front.detach("pool", 1000);
}

/* Audit 51 (50857d73): forward_waiting() SSE wait must honor req.closed and wake immediately
 * when the client disconnects while waiting for a cold model load, dropping waiting back to 0. */
TEST(forward_waiting_sse_wakes_immediately_when_client_disconnects) {
    Front front(TransportOptions{}, /*keepalive_ms=*/20);
    front.add("cold-sse", {}, /*load_timeout_ms=*/30000, false);
    front.set_demand([](const std::string&) {});

    std::atomic<bool> gone{ false };
    HttpRequest req;
    req.method = "POST";
    req.path = "/v1/completions";
    req.body = R"({"model":"cold-sse","prompt":"hi","stream":true})";
    req.closed = [&] { return gone.load(std::memory_order_acquire); };

    HttpResponse res = front.forward(std::move(req));
    REQUIRE_EQ(res.status, 200);
    REQUIRE(res.streaming());
    std::string chunk;
    REQUIRE(res.next(chunk));
    CHECK(chunk.starts_with(": loading model "));

    /* Drain remaining chunks on a thread, then flip req.closed -> must finish well under 30s! */
    const auto t0 = std::chrono::steady_clock::now();
    std::thread reader([&] {
        std::string c;
        while (res.next(c)) {}
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(40));
    gone.store(true, std::memory_order_release);
    reader.join();
    const auto ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
    CHECK(ms < 2000);
    CHECK_EQ(front.activity("cold-sse").waiting, 0);
}

/* A refusal while a stream waits for its model is the error event the endpoint's own stream ends
 * in: a typed `error` event for images, a bare data event for completions. */
TEST(a_refusal_during_a_load_wait_streams_as_the_endpoints_error) {
    for (const char* path : { "/v1/images/generations", "/v1/images/generations/",
                              "/v1/responses", "/v1/completions" }) {
        Front front(TransportOptions{}, /*keepalive_ms=*/20);
        front.add("cold-err", {}, 30000, false);
        front.set_demand([](const std::string&) {});
        HttpRequest req;
        req.method = "POST";
        req.path = path;
        req.body = R"({"model":"cold-err","prompt":"x","stream":true})";
        HttpResponse res = front.forward(std::move(req));
        REQUIRE(res.streaming());
        std::string chunk, last;
        REQUIRE(res.next(chunk));
        CHECK(chunk.starts_with(": loading model "));
        front.begin_stop();
        while (res.next(chunk)) last = chunk;
        if (std::string(path) == "/v1/completions") {
            CHECK(last.starts_with("data: {\"error\":{"));
        } else {
            CHECK(last.starts_with("event: error\ndata: {\"type\":\"error\",\"error\":{"));
        }
    }
}

TEST(read_ask_ignores_null_image_and_pool_caps_merges_ref_limit_when_widening_edit) {
    HttpRequest q;
    q.body = R"({"model":"pool","prompt":"cat","image":null,"images":null})";
    CHECK_EQ(Front::read_ask(q).refs, (int64_t)0);

    const std::string merged = Front::pool_caps(
        R"({"image_generation":true,"image_edit":false})",
        { R"({"image_generation":true,"image_edit":false})",
          R"({"image_generation":true,"image_edit":true,"image_max_ref_images":2})" });
    const json c = json::parse(merged);
    CHECK(c.value("image_edit", false));
    REQUIRE(c.contains("image_max_ref_images"));
    CHECK_EQ(c["image_max_ref_images"].get<int>(), 2);
}

/* A pool states the most adapter combinations and the highest rank among the members that take
 * adapters, and none when one of them states none. */
TEST(a_pool_card_states_the_widest_lora_slots_and_rank) {
    const std::string none = R"({"loras":false})";
    const std::string few = R"({"loras":true,"max_loras":1,"max_lora_rank":128})";
    const std::string many = R"({"loras":true,"max_loras":4,"max_lora_rank":64})";
    const json c = json::parse(Front::pool_caps(none, { none, few, many }));
    CHECK(c.value("loras", false));
    REQUIRE(c.contains("max_loras"));
    CHECK(c["max_loras"].is_number_integer());
    CHECK_EQ(c["max_loras"].get<int>(), 4);
    CHECK_EQ(c.value("max_lora_rank", 0), 128);
    CHECK(!json::parse(Front::pool_caps(few, { few, R"({"loras":true})" })).contains("max_loras"));
    CHECK(!json::parse(Front::pool_caps(none, { none })).contains("max_loras"));
}

/* Request defaults fill what an image or video request leaves out or sends null, in a JSON body
 * or as form fields; what the request names wins, under any of its spellings, and a field the
 * endpoint does not take stays out. */
TEST(request_defaults_fill_what_a_request_leaves_out) {
    const std::string d = R"({"num_inference_steps":4,"guidance_scale":1.0,"size":"768x1024",)"
                          R"("loras":[{"name":"fast","weight":0.8}],"rebalance":"balanced",)"
                          R"("latent_upscale":2.0,"upscale_refine_steps":3})";
    auto filled = [&](const char* path, const std::string& body) {
        HttpRequest q;
        q.method = "POST";
        q.path = path;
        q.body = body;
        Front::fill_defaults(&q, path, d);
        return json::parse(q.body, nullptr, false);
    };
    json b = filled("/v1/images/generations", R"({"model":"m","prompt":"x","guidance_scale":null})");
    CHECK_EQ(b.value("num_inference_steps", 0), 4);
    CHECK_EQ(b.value("guidance_scale", 0.0), 1.0);
    CHECK_EQ(b.value("size", ""), "768x1024");
    CHECK_EQ(b["loras"][0].value("name", ""), "fast");
    CHECK_EQ(b.value("rebalance", ""), "balanced");
    CHECK(!b.contains("latent_upscale"));
    CHECK(!b.contains("upscale_refine_steps"));

    b = filled("/v1/images/generations",
               R"({"prompt":"x <lora:mine>","num_inference_steps":20,"true_cfg_scale":4,"width":512,"height":512})");
    CHECK_EQ(b.value("num_inference_steps", 0), 20);
    CHECK(!b.contains("guidance_scale"));
    CHECK(!b.contains("size"));
    CHECK(!b.contains("loras"));
    CHECK_EQ(filled("/v1/images/generations", R"({"prompt":"x","loras":[]})")["loras"].size(), 0u);
    b = filled("/v1/images/edits", R"({"prompt":"x"})");
    CHECK(!b.contains("size"));
    CHECK_EQ(b.value("num_inference_steps", 0), 4);

    b = filled("/v1/videos", R"({"prompt":"x","target":{"aspect_ratio":"16:9"}})");
    CHECK(!b.contains("size"));
    CHECK(!b.contains("rebalance"));
    CHECK_EQ(b.value("latent_upscale", 0.0), 2.0);
    CHECK_EQ(b.value("upscale_refine_steps", 0), 3);
    b = filled("/v1/videos", R"({"prompt":"x","latent_upscale":1})");
    CHECK(!b.contains("upscale_refine_steps"));

    /* Only a generation is filled, and a body that is not an object is left for its refusal. */
    CHECK(!filled("/v1/chat/completions", R"({"messages":[]})").contains("num_inference_steps"));
    HttpRequest bad;
    bad.method = "POST";
    bad.body = "[1]";
    Front::fill_defaults(&bad, "/v1/images/generations", d);
    CHECK_EQ(bad.body, "[1]");

    HttpRequest form;
    form.method = "POST";
    form.form = { FormPart{ "prompt", "", "", "x" }, FormPart{ "num_inference_steps", "", "", "8" },
                  FormPart{ "image", "a.png", "image/png", "..." } };
    Front::fill_defaults(&form, "/v1/images/edits", d);
    std::map<std::string, std::string> fields;
    for (const FormPart& p : form.form) fields[p.name] = p.data;
    CHECK_EQ(fields["num_inference_steps"], "8");
    CHECK_EQ(fields["guidance_scale"], "1.0");
    CHECK_EQ(fields["rebalance"], "balanced");
    CHECK_EQ(json::parse(fields["loras"])[0].value("weight", 0.0), 0.8);
    CHECK(!fields.count("size"));
}

/* A card shows the defaults its name is served with, a virtual id's over its member's, and the
 * capabilities they change; a name without them has no field. */
TEST(cards_show_the_request_defaults) {
    LoopbackFront lf;
    Front& front = lf.front;
    const json caps = {{"image_generation", true}, {"image_default_steps", 50},
                       {"image_default_guidance", 3.0}, {"image_negative_prompt", true},
                       {"image_guidance_off", 1.0}, {"image_default_size", "1024x1024"}};
    front.add("img", {}, 100, false, {}, false, 0, false, caps.dump(), {}, {},
              R"({"guidance_scale":4.0,"size":"768x1024"})");
    front.add("img-fast", {}, 100, false, {"img"}, false, 0, false, {}, {}, {},
              R"({"num_inference_steps":4,"guidance_scale":1.0})");
    front.add("plain", {}, 100, false, {}, false, 0, false, caps.dump());
    REQUIRE(lf.start());
    httplib::Client client = lf.client(2);
    const auto list = client.Get("/v1/models");
    REQUIRE(list && list->status == 200);
    const json data = json::parse(list->body)["data"];
    REQUIRE(find_card(data, "img-fast"));
    const auto one = client.Get("/v1/models/img-fast");
    REQUIRE(one && one->status == 200);
    for (const json& c : { *find_card(data, "img-fast"), json::parse(one->body) }) {
        CHECK_EQ(c["request_defaults"].dump(),
                 R"({"guidance_scale":1.0,"size":"768x1024","num_inference_steps":4})");
        const json& k = c["capabilities"];
        CHECK_EQ(k.value("image_default_steps", 0), 4);
        CHECK_EQ(k.value("image_default_size", ""), "768x1024");
        CHECK(!k.value("image_negative_prompt", true));
        CHECK(!k.contains("image_default_guidance"));
    }
    const json* img = find_card(data, "img");
    REQUIRE(img);
    CHECK_EQ((*img)["capabilities"].value("image_default_guidance", 0.0), 4.0);
    CHECK_EQ((*img)["capabilities"].value("image_default_steps", 0), 50);
    const json* plain = find_card(data, "plain");
    REQUIRE(plain);
    CHECK(!plain->contains("request_defaults"));
    CHECK_EQ((*plain)["capabilities"], caps);
}

/* The recommended ranges in request defaults replace the card's own and are no request field;
 * a video's default refine steps follow its defaults too. */
TEST(request_defaults_replace_the_recommended_ranges_on_the_card) {
    LoopbackFront lf;
    Front& front = lf.front;
    const json image = {{"image_generation", true}, {"image_recommended_steps", {30, 50}},
                        {"image_recommended_guidance", {2.5, 4.0}}};
    const json video = {{"video_generation", true}, {"video_upscale_refine_steps", 3},
                        {"video_latent_upscale_max", 2.0}};
    front.add("img", {}, 100, false, {}, false, 0, false, image.dump(), {}, {},
              R"({"recommended_steps":[4,8],"recommended_guidance":[1.0,1.0]})");
    front.add("vid", {}, 100, false, {}, false, 0, false, video.dump(), {}, {},
              R"({"latent_upscale":2.0,"upscale_refine_steps":5})");
    REQUIRE(lf.start());
    httplib::Client client = lf.client(2);
    const auto img = client.Get("/v1/models/img");
    REQUIRE(img && img->status == 200);
    const json i = json::parse(img->body);
    CHECK(!i.contains("request_defaults"));
    CHECK_EQ(i["capabilities"]["image_recommended_steps"], json::array({ 4, 8 }));
    CHECK_EQ(i["capabilities"]["image_recommended_guidance"], json::array({ 1.0, 1.0 }));
    const auto vid = client.Get("/v1/models/vid");
    REQUIRE(vid && vid->status == 200);
    CHECK_EQ(json::parse(vid->body)["capabilities"].value("video_upscale_refine_steps", 0), 5);

    HttpRequest q;
    q.method = "POST";
    q.path = "/v1/images/generations";
    q.body = R"({"prompt":"x"})";
    Front::fill_defaults(&q, q.path, R"({"recommended_steps":[4,8]})");
    CHECK_EQ(q.body, R"({"prompt":"x"})");
}

RAD_TEST_MAIN()
