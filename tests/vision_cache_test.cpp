#include "rad_test.h"
#include "mm/media.h"
#include "server/request_scope.h"
#include "vision_cache.h"

using namespace rad;
using namespace rad::ds41vision;
using namespace std::chrono_literals;
namespace {
static Scope a = {41}, b = {42};

static auto image(int color, Scope s = a, int h = 6, int w = 7) {
    auto it = std::make_shared<mm::Item>();
    it->kind = mm::Kind::Image;
    it->n_seg = it->grid_t = 1;
    it->grid_h = h; it->grid_w = w;
    it->n_patch = h*w; it->patch_dim=592;
    it->pixels.resize((size_t)(it->n_patch*it->patch_dim),color);
    it->rows_h=(h+2)/3; it->rows_w=(w+2)/3;
    it->seg_rows=it->rows_h*it->rows_w;
    it->rope_1d=it->patch_raster=true;
    it->seg_at.push_back(0);
    auto put = [&](int type) {
        it->types.push_back(type);
        it->row_tokens.push_back((int32_t)it->expand.size());
        it->expand.push_back(1234);
    };
    put(0);
    for (int y=0; y<it->rows_h; ++y) {
        for(int x=0; x<it->rows_w; ++x) put(1);
        put(2);
    }
    put(3);
    // Deliberately collide both content hashes.
    it->key_hi=0x11; it->key_lo=0x22;
    attach(it,s);
    return it;
}
static RadEncoderDecl encoder(){
    RadEncoderDecl e{};
    e.out=1; e.span_rows=2; e.patch_dim=592; e.merge=9; e.modalities=RAD_MM_IMAGE;
    e.n_embd=64; e.max_patches=16380;
    return e;
}
TEST(vision_cache_verifies_image_layout_bounds_and_expiry) {
    auto e = encoder();
    auto now=std::chrono::steady_clock::now();
    auto complete=[&](auto& c,int color, Scope s = a) {
        auto it=image(color,s);
        it->embd.resize(it->n_rows()*e.n_embd,color+100);
        c.remember(it,e,now);
    };
    Cache disabled(0);
    complete(disabled,1);
    REQUIRE(!disabled.count());
    Cache small(3000);
    complete(small,1);
    REQUIRE(!small.count());
    Cache c(256UL<<20);
    complete(c,1); complete(c,2); complete(c,3); complete(c,4);
    REQUIRE(c.count()==4);
    size_t per=c.bytes()/4;
    complete(c,2); REQUIRE(c.count()==4);
    for (int color: {3,1,4,2}) {
        auto it=image(color);
        REQUIRE(c.restore(it,e,now+1s));
        REQUIRE(it->encoded && it->seg_done == 1 && it->pixels.empty());
        REQUIRE(it->embd == std::vector<uint16_t>(it->n_rows()*e.n_embd,color+100));
        REQUIRE(!c.restore(it,e,now+1s));
        it->embd[0]=0;
        auto other=image(color);
        REQUIRE(c.restore(other,e,now+1s) && other->embd[0]==color+100);
    }
    REQUIRE(!c.restore(image(3,b),e,now));
    REQUIRE(!c.restore(image(5),e,now));
    REQUIRE(!c.restore(image(2,a,7,6),e,now));
    auto x=image(2);
    x->pixels[1234]^=1;
    REQUIRE(!c.restore(x,e,now));
    x=image(2); x->types[1]=2; REQUIRE(!c.restore(x,e,now));
    x=image(2); x->row_tokens[1]=3; REQUIRE(!c.restore(x,e,now));
    x=image(2); x->expand[1]=666; REQUIRE(!c.restore(x,e,now));
    x=image(2); x->cancelled.store(true); REQUIRE(!c.restore(x,e,now));
    x=image(2); x->patch_raster=false; REQUIRE(!c.restore(x,e,now));
    x=image(2); x->key_lo=0; REQUIRE(!c.restore(x,e,now));
    x=image(2); x->seg_done=1; REQUIRE(!c.restore(x,e,now));
    x=image(2); x->kind=mm::Kind::Video; REQUIRE(!c.restore(x,e,now));
    x=image(2); x->aux_embd.resize(1); REQUIRE(!c.restore(x,e,now));
    x=image(2); x->embd.resize(x->n_rows()*e.n_embd); REQUIRE(c.restore(x,e,now));
    x=image(2);
    auto alternate=e; alternate.span_rows++; REQUIRE(!c.restore(x,alternate,now));
    alternate=e; alternate.n_embd*=2; REQUIRE(!c.restore(x,alternate,now));
    alternate=e; alternate.merge=4; REQUIRE(!c.restore(x,alternate,now));
    alternate=e; alternate.n_aux++; REQUIRE(!c.restore(x,alternate,now));
    auto no_tag=std::get_deleter<Tag>(x)->owner;
    REQUIRE(!c.restore(no_tag,e,now));
    Cache replacement(256UL<<20); REQUIRE(!replacement.restore(x,e,now));
    REQUIRE(c.restore(image(1),e,now+1799s));
    REQUIRE(!c.restore(image(2),e,now+1801s));
    REQUIRE(c.restore(image(1),e,now+1801s));
    REQUIRE(!c.restore(image(1),e,now+3601s));
    REQUIRE(!c.bytes() && !c.count());
    Cache lru(per*2);
    complete(lru,1); complete(lru,2);
    REQUIRE(lru.restore(image(1),e,now));
    complete(lru,3);
    REQUIRE(lru.bytes()<=per*2 && lru.count()==2);
    REQUIRE(!lru.restore(image(2),e,now));
    REQUIRE(lru.restore(image(3),e,now) && lru.restore(image(1),e,now));
    for (int i=0;i<160;i++) complete(c,i);
    REQUIRE(c.count()==128);
    auto invalid=image(1,b); invalid->embd.resize(2); c.remember(invalid,e,now);
    REQUIRE(!c.restore(image(1,b),e,now));
    invalid->embd.resize(invalid->n_rows()*e.n_embd); invalid->cancelled.store(true);
    c.remember(invalid,e,now); REQUIRE(!c.restore(image(1,b),e,now));
}
TEST(vision_cache_round_trips_real_deepseek_processor_output) {
    mm::VisionConfig config;
    config.family = mm::Family::DeepSeek41;
    config.patch = 14;
    config.temporal = 1;
    config.merge = 3;
    config.max_image_tokens = 1024;
    config.image_token = "<image>";
    config.tok_image = 100;
    config.image_min_pixels = config.video_min_pixels = 295936;
    config.max_patches = config.max_image_tokens * 9;
    config.image_max_pixels = config.video_max_pixels = config.max_patches * 14 * 14;
    config.min_frames = config.max_frames = 1;
    config.fps = 1.0;
    mm::Processor processor;
    REQUIRE_EQ(processor.init(config, [](const std::string&) { return std::vector<int32_t>{1}; }), RAD_OK);
    mm::Frame frame;
    frame.w = 200;
    frame.h = 120;
    frame.rgb.assign(frame.w * frame.h * 3, 41);
    std::string error;
    std::shared_ptr<mm::Item> original, repeated, changed;
    REQUIRE_EQ(processor.image_from(frame, &original, &error), RAD_OK);
    REQUIRE_EQ(processor.image_from(frame, &repeated, &error), RAD_OK);
    frame.rgb.assign(frame.rgb.size(), 0);
    REQUIRE_EQ(processor.image_from(frame, &changed, &error), RAD_OK);
    for (auto* item : {&original, &repeated, &changed}) attach(*item, a);
    auto enc = encoder();
    enc.max_patches = config.max_patches;
    Cache cache(32u << 20);
    original->embd.resize(original->n_rows() * enc.n_embd);
    for (size_t i = 0; i < original->embd.size(); ++i) original->embd[i] = uint16_t(i);
    cache.remember(original, enc);
    REQUIRE(cache.restore(repeated, enc));
    CHECK(original->embd == repeated->embd);
    CHECK(repeated->pixels.empty());
    CHECK(!cache.restore(changed, enc));
}

#ifdef RAD_HAVE_VISION_DIGEST
TEST(vision_cache_isolates_connections_and_sessions){
    server::HttpRequest req;
    req.path="/v1/chat/completions"; req.raw_peer=req.peer="127.0.0.1:4567";
    req.body=R"({"model":"ds1214","messages":["hello"]})";
    auto base=req.body;
    REQUIRE(!identity(req));
    Scope first, labeled, anthropic;
    {
        Connection conn;
        first = identity(req).value();
        req.body=R"({"model":"ds1214","messages":["followup"]})";
        REQUIRE(identity(req).value()==first);
        req.headers["Authorization"]="Bearer dummy";
        REQUIRE(identity(req).value()!=first);
        req.headers.clear();
        req.headers["Cookie"]="session_token=example";
        REQUIRE(identity(req).value()!=first); req.headers.clear();
        req.body=R"({"model":"ds1214","user":"changed"})"; REQUIRE(identity(req).value()!=first);
        req.body=R"({"model":"ds1214","session_id":"session"})";
        labeled=identity(req).value(); REQUIRE(labeled!=first);
        req.body=R"({"model":"ds1214","metadata":{"user_id":"session"}})";
        anthropic=identity(req).value(); REQUIRE(anthropic!=labeled && anthropic!=first);
    }
    REQUIRE(!socket_id);
    {
        Connection conn;
        req.body=base;
        REQUIRE(identity(req).value()!=first);
        req.raw_peer=req.peer="127.0.0.1:9999";
        req.body=R"({"model":"ds1214","session_id":"session"})";
        REQUIRE(identity(req).value()==labeled);
        req.peer="192.0.2.1:9999"; REQUIRE(identity(req).value()!=labeled);
        req.peer=req.raw_peer;
        req.body=R"({"model":"ds1214","metadata":{"user_id":"session"}})";
        REQUIRE(identity(req).value()==anthropic);
        req.body=R"({"model":"ds1214","session_id":"session2"})";
        REQUIRE(identity(req).value()!=labeled);
        req.body="{\"session_id\":\""+std::string(144,'a')+"\"}";
        auto long_session=identity(req).value();
        req.body[150]='b'; REQUIRE(identity(req).value()!=long_session);
        req.body="{"; REQUIRE(!identity(req)); req.body=base;
        mm::PromptMedia media;
        auto ip=image(2);
        auto original=std::get_deleter<Tag>(ip)->owner;
        std::weak_ptr<mm::Item> weak=original;
        media.items.push_back({original,3});
        REQUIRE(!std::get_deleter<Tag>(media.items[0].item));
        {
            mark(media, req);
            auto tag=std::get_deleter<Tag>(media.items[0].item);
            REQUIRE(tag && tag->scope==identity(req).value());
            REQUIRE(tag->owner.get()==original.get());
        }
        ip.reset(); original.reset();
        REQUIRE(!weak.expired());
        media.items.clear();
        REQUIRE(weak.expired());

    }
}
TEST(vision_cache_reuses_only_matching_media_on_a_new_socket) {
    Cache cache(1 << 20);
    auto enc = encoder();
    auto request = [&](int port, const char* tenant, int color) {
        Connection connection;
        server::HttpRequest req;
        req.path = "/v1/messages";
        req.raw_peer = req.peer = "127.0.0.1:" + std::to_string(port);
        req.body = R"({"model":"ds1214","metadata":{"session_id":"stable"}})";
        req.headers["X-Tenant-Id"] = tenant;
        mm::PromptMedia media;
        auto it = image(color);
        media.items.push_back({std::get_deleter<Tag>(it)->owner, 3});
        mark(media, req);
        return media.items.front().item;
    };
    auto first = request(37001, "tenant-a", 3);
    REQUIRE(!cache.restore(first, enc));
    first->embd.resize(first->n_rows() * enc.n_embd, 123);
    cache.remember(first, enc);
    auto hit = request(37002, "tenant-a", 3);
    REQUIRE(cache.restore(hit, enc));
    REQUIRE(hit->encoded && hit->embd == first->embd);
    REQUIRE(!cache.restore(request(37003, "tenant-b", 3), enc));
    REQUIRE(!cache.restore(request(37004, "tenant-a", 4), enc));
}

TEST(vision_cache_reconnect_requires_session_or_matched_tool_history) {
    server::HttpRequest req;
    req.path="/v1/messages";
    const std::string id="call_4ac8e7588cb61cfad53fec45";
    auto payload=[](std::string a, std::string b) {
        return R"({"model":"ds1214","messages":[{"role":"assistant","content":[{"type":"tool_use","id":")"+a+
               R"(","name":"read","input":{}}]},{"role":"user","content":[{"type":"tool_result","tool_use_id":")"+b+
               R"(","content":"example"}]}]})";
    };
    int port=34000;
    auto key=[&](const std::string& body) {
        Connection c;
        req.raw_peer=req.peer="127.0.0.1:"+std::to_string(port++);
        req.body=body;
        return identity(req).value();
    };
    auto p=payload(id,id);
    auto s=key(p);
    REQUIRE(key(p)==s);
    auto more=p.substr(0,p.size()-2)+R"(,{"role":"assistant","content":"more"}]})";
    REQUIRE(key(more)==s);
    REQUIRE(key(payload(id+"a",id+"a"))!=s);
    REQUIRE(key(payload(id,"other"))!=key(payload(id,"other")));
    REQUIRE(key(payload("call_1","call_1"))!=key(payload("call_1","call_1")));
    req.headers["Authorization"]="test";
    REQUIRE(key(p)!=s);
    req.headers.clear();
    req.headers["X-Tenant-ID"]="test";
    REQUIRE(key(p)!=s);
    req.headers.clear();
    std::string anon=R"({"model":"ds1214"})";
    REQUIRE(key(anon)!=key(anon));
    req.headers["x-session-id"]="one";
    auto one=key(anon);
    REQUIRE(key(anon)==one);
    req.headers["X-Session-ID"]="two";
    REQUIRE(key(anon)!=one);
    req.headers.clear();
    auto meta=R"({"model":"ds1214","metadata":{"session_id":"test"}})";
    REQUIRE(key(meta)==key(meta));
    auto chat=R"({"messages":[{"role":"assistant","tool_calls":[{"id":"call_a3457892875698347dead123","type":"function"}]},{"role":"tool","tool_call_id":"call_a3457892875698347dead123","content":"a"}]})";
    REQUIRE(key(chat)==key(chat));
}
#endif
}
RAD_TEST_MAIN()
