// gate_llg.cpp — C3 constrained output, CPU only: the llguidance vocabulary over our tokenizer, request
// parsing, and a token walk through each constraint (every token of a valid answer allowed, a wrong first
// token masked, EOS allowed only once the answer is complete, free text while thinking).
//   g++ -O2 -std=c++17 -I include tests/gate_llg.cpp third_party/llg/target/release/libllg_ffi.a -ldl -lpthread -lm
//   ./gate_llg <tokenizer.json>
#include "llg_constraint.h"
#include "dsv4_engine.h"
#include "dsml_tolerant.h"
#include <chrono>
#include <deque>
#include <cstdio>

static int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { ++fails; printf("FAIL %s:%d ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

static bool allowed(const std::vector<uint32_t>& b, int t) { return (b[t >> 5] >> (t & 31)) & 1u; }

// walk `text` (tokenised) through a matcher; return false at the first masked token
static bool walk(dsv4llg::Matcher& m, const dsv4tok::Tokenizer& tok, const std::string& text, bool want_eos) {
    std::vector<uint32_t> bits(dsv4srv::kMaskWords);
    for (int t : tok.encode(text)) {
        std::fill(bits.begin(), bits.end(), 0u);
        if (m.mask(bits.data(), bits.size()) && !allowed(bits, t)) { printf("  masked token %d in \"%s\"\n", t, text.c_str()); return false; }
        m.commit(t);
    }
    std::fill(bits.begin(), bits.end(), 0u);
    const bool constrained = m.mask(bits.data(), bits.size());
    if (!constrained) return !want_eos;
    return allowed(bits, tok.eos_id) == want_eos;
}

// ---- engine replay -----------------------------------------------------------------------------------
// Engine::generate's decision loop on the CPU, around a scripted "model": the drift text it wants to write
// (the live REAP output) and, where the mask refuses its next drift token, the canonical text's next token
// (else EOS, else the lowest allowed id) -- the best-ranked allowed token of a model that knows the format.
// After such a substitution the model abandons the tag it was misspelling and resumes its drift after the
// tag's '>' (so it keeps trying "</invoke>", "</calls></think>The weather..." -- the live ramble).
// Speculation is K accepted drafts + a bonus per verify, drained from q with on_token() but no mask_live()
// check in between, exactly as in v41_engine.cu; the per-step choice is dsv4srv::MaskPlan, the engine's own.
struct Replay { std::string raw; int live_steps = 0, steps = 0; bool eos = false; std::string err; bool eos_inside = false; };
static Replay replay(const dsv4llg::Vocab& v, const dsv4tok::Tokenizer& tok, const dsv4llg::json& tools, bool thinking,
                     const std::string& drift, const std::string& canon, int K, int max_tokens) {
    Replay o;
    auto tm = dsv4llg::tool_matcher(&v, tools, thinking);
    if (!tm) { o.err = "no matcher"; return o; }
    dsv4srv::GenParams p;
    p.mask = [tm](uint32_t* b) { return tm->mask(b, dsv4srv::kMaskWords); };
    p.mask_live = [tm] { return tm->live(); };
    const dsv4srv::MaskPlan plan(p);
    const std::vector<int> Dt = tok.encode(drift), Ct = tok.encode(canon);
    const int eos = tok.eos_id;
    size_t di = 0;
    std::vector<uint32_t> bits(dsv4srv::kMaskWords);
    auto pick_masked = [&]() -> int {
        std::fill(bits.begin(), bits.end(), 0u);
        if (!p.mask(bits.data())) return di < Dt.size() ? Dt[di++] : eos;
        if (di < Dt.size() && allowed(bits, Dt[di])) return Dt[di++];
        size_t off = 0;
        for (int c : Ct) {
            if (off == o.raw.size()) {
                if (canon.compare(0, off, o.raw) == 0 && allowed(bits, c)) {
                    // the model gives up the tag it was misspelling: resume its drift after that tag's '>'
                    while (di < Dt.size() && tok.decode({Dt[di]}, false).find('>') == std::string::npos) ++di;
                    if (di < Dt.size()) ++di;
                    return c;
                }
                break;
            }
            off += tok.decode({c}, false).size();
            if (off > o.raw.size()) break;
        }
        if (allowed(bits, eos)) return eos;
        for (int i = 0; i < (int)bits.size() * 32; ++i) if (allowed(bits, i)) return i;
        return eos;
    };
    std::deque<int> q;
    q.push_back(plan.live(p) ? pick_masked() : (di < Dt.size() ? Dt[di++] : eos));
    for (int n = 0; n < max_tokens; ++n) {
        const int t = q.front(); q.pop_front();
        tm->commit(t);                                       // run_generation's on_token: commit first
        ++o.steps;
        if (t == eos) { o.eos = true; break; }
        o.raw += tok.decode({t}, false);
        if (!q.empty()) continue;                            // accepted drafts drain without a live() check
        if (plan.live(p)) { ++o.live_steps; q.push_back(pick_masked()); }
        else for (int k = 0; k <= K && di < Dt.size(); ++k) q.push_back(Dt[di++]);
        if (q.empty()) q.push_back(eos);
    }
    o.err = tm->error();
    o.eos_inside = tm->eos_inside();
    if (o.eos) o.raw += dsv41enc::EOS;
    return o;
}

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: gate_llg <tokenizer.json>\n"); return 2; }
    dsv4tok::Tokenizer tok; tok.load(argv[1]);
    dsv4llg::Vocab v(argv[1], &tok);
    printf("think_end id %d\n", v.think_end_id());
    CHECK(v.think_end_id() > 0, "</think> is not one token");
    using dsv4llg::json;

    // request parsing
    auto c = dsv4llg::request_constraint(json::parse(R"({"response_format":{"type":"json_object"}})"));
    CHECK(c.first == "json", "json_object -> %s", c.first.c_str());
    CHECK(dsv4llg::request_constraint(json::parse(R"({"response_format":{"type":"text"}})")).first.empty(), "text");
    CHECK(dsv4llg::request_constraint(json::parse(R"({})")).first.empty(), "none");
    bool threw = false;
    try { dsv4llg::request_constraint(json::parse(R"({"response_format":{"type":"json_schema"}})")); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw, "json_schema without schema accepted");
    threw = false;
    try { dsv4llg::Matcher bad(v, "lark", "start: (", false); } catch (const std::invalid_argument& e) { threw = true; printf("bad lark -> %s\n", e.what()); }
    CHECK(threw, "bad lark accepted");

    // json_schema walk
    const auto sc = dsv4llg::request_constraint(json::parse(R"({"response_format":{"type":"json_schema","json_schema":{"name":"x","schema":
        {"type":"object","properties":{"name":{"type":"string"},"age":{"type":"integer"}},"required":["name","age"],"additionalProperties":false}}}})"));
    { dsv4llg::Matcher m(v, sc.first, sc.second, false);
      CHECK(walk(m, tok, R"({"name": "Ada", "age": 36})", true), "valid schema answer rejected or EOS not allowed at end"); }
    { dsv4llg::Matcher m(v, sc.first, sc.second, false);
      CHECK(walk(m, tok, R"({"name": "Ada")", false), "EOS allowed mid-object"); }
    { dsv4llg::Matcher m(v, sc.first, sc.second, false);
      std::vector<uint32_t> bits(dsv4srv::kMaskWords);
      CHECK(m.mask(bits.data(), bits.size()), "not constrained at start");
      const int hello = tok.encode("Hello")[0];
      CHECK(!allowed(bits, hello), "prose token allowed at start of a JSON answer");
      CHECK(!allowed(bits, tok.eos_id), "EOS allowed before any JSON");
      int n = 0; for (auto w : bits) n += __builtin_popcount(w);
      printf("tokens allowed at start: %d\n", n); }
    // a wrong key is refused somewhere along the walk
    { dsv4llg::Matcher m(v, sc.first, sc.second, false);
      CHECK(!walk(m, tok, R"({"nom": "Ada", "age": 36})", true), "wrong key accepted"); }

    // thinking: free until </think>, then constrained
    { dsv4llg::Matcher m(v, "regex", "(yes|no)", true);
      std::vector<uint32_t> bits(dsv4srv::kMaskWords);
      CHECK(!m.mask(bits.data(), bits.size()), "constrained while thinking");
      for (int t : tok.encode("Let me think about it carefully.")) m.commit(t);
      CHECK(!m.mask(bits.data(), bits.size()), "constrained before </think>");
      m.commit(v.think_end_id());
      CHECK(walk(m, tok, "yes", true), "regex answer after </think> rejected"); }

    // lark extension
    { const auto lc = dsv4llg::request_constraint(json::parse(R"({"grammar":{"type":"lark","data":"start: \"A\" | \"B\" | \"C\""}})"));
      dsv4llg::Matcher m(v, lc.first, lc.second, false);
      CHECK(walk(m, tok, "B", true), "lark choice rejected");
      dsv4llg::Matcher m2(v, lc.first, lc.second, false);
      CHECK(!walk(m2, tok, "D", true), "lark accepted D"); }

    // mask latency over a long schema answer (budget: < 0.4% of a 40 ms decode step = 160 us)
    { const auto ac = dsv4llg::request_constraint(json::parse(R"({"response_format":{"type":"json_schema","json_schema":{"schema":
          {"type":"object","properties":{"items":{"type":"array","items":{"type":"object","properties":{"id":{"type":"integer"},
          "label":{"type":"string"},"score":{"type":"number"}},"required":["id","label","score"]}}},"required":["items"]}}}})"));
      std::string ans = R"({"items": [)";
      for (int i = 0; i < 40; ++i) ans += (i ? ", " : "") + std::string(R"({"id": )") + std::to_string(i) + R"(, "label": "item number )" + std::to_string(i) + R"( of the list", "score": 0.)" + std::to_string(i * 7 % 100) + "}";
      ans += "]}";
      dsv4llg::Matcher m(v, ac.first, ac.second, false);
      std::vector<uint32_t> bits(dsv4srv::kMaskWords);
      const auto ids = tok.encode(ans);
      double tot = 0, mx = 0; bool ok = true;
      for (int t : ids) {
          std::fill(bits.begin(), bits.end(), 0u);
          const auto t0 = std::chrono::steady_clock::now();
          m.mask(bits.data(), bits.size());
          const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
          tot += us; mx = std::max(mx, us);
          if (!allowed(bits, t)) ok = false;
          m.commit(t);
      }
      CHECK(ok, "long schema answer masked");
      printf("mask latency over %zu tokens: mean %.1f us, max %.1f us\n", ids.size(), tot / ids.size(), mx);
      CHECK(tot / ids.size() < 400, "mean mask latency %.1f us", tot / ids.size()); }

    // ---- tool-call envelope: lazy, dormant until "<｜DSML｜", then the canonical block ----
    { const json tools = json::parse(R"([{"type":"function","function":{"name":"get_weather","parameters":{"type":"object",
          "properties":{"city":{"type":"string"},"days":{"type":"integer"},"unit":{"type":"string","enum":["C","F"]}},"required":["city"]}}},
          {"type":"function","function":{"name":"write_file","parameters":{"type":"object",
          "properties":{"path":{"type":"string"},"content":{"type":"string"},"tags":{"type":"array","items":{"type":"string"}}},
          "required":["path","content"]}}},
          {"type":"function","function":{"name":"ping","parameters":{"type":"object","properties":{}}}}])");
      const std::string g = dsv4llg::tool_grammar(tools);
      CHECK(!g.empty(), "no tool grammar");
      auto t0 = std::chrono::steady_clock::now();
      auto mk = [&](bool thinking) { auto m = dsv4llg::tool_matcher(&v, tools, thinking); CHECK(m != nullptr, "tool matcher did not compile"); return m; };
      { auto m = mk(false); }
      printf("tool grammar compile: %.2f ms\n", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
      const std::string D = "｜DSML｜";
      const std::string canon = "Let me check.\n\n<" + D + " calls>\n<" + D + " invoke name=\"get_weather\">\n"
          "<" + D + " parameter name=\"city\" string=\"true\">Paris</" + D + " parameter>\n"
          "<" + D + " parameter name=\"days\" string=\"false\">3</" + D + " parameter>\n"
          "<" + D + " parameter name=\"unit\" string=\"true\">C</" + D + " parameter>\n</" + D + " invoke>\n"
          "<" + D + " invoke name=\"write_file\">\n"
          "<" + D + " parameter name=\"path\" string=\"true\">a.html</" + D + " parameter>\n"
          "<" + D + " parameter name=\"content\" string=\"true\"><html>\n  <p>a < b</p>\n</html>\n</" + D + " parameter>\n"
          "<" + D + " parameter name=\"tags\" string=\"false\">[\"x\", \"y\"]</" + D + " parameter>\n</" + D + " invoke>\n"
          "<" + D + " invoke name=\"ping\">\n\n</" + D + " invoke>\n</" + D + " calls>";
      { auto m = mk(false);
        CHECK(walk(*m, tok, canon, true), "canonical multi-invoke block rejected, or EOS not forced at its end");
        std::vector<uint32_t> bits(dsv4srv::kMaskWords);
        CHECK(m->mask(bits.data(), bits.size()), "not constrained after the block");
        int n = 0; for (auto w : bits) n += __builtin_popcount(w);
        CHECK(n == 1 && allowed(bits, tok.eos_id), "after </calls> only EOS (%d allowed)", n); }
      // the encoder's own rendering is inside the grammar (byte-exact envelope)
      { json tc; tc["type"] = "function";
        tc["function"] = json{{"name", "get_weather"}, {"arguments", "{\"city\": \"Oslo\", \"days\": 2}"}};
        json asst; asst["role"] = "assistant"; asst["content"] = ""; asst["tool_calls"] = json::array({tc});
        const std::string enc = dsv41enc::encode_messages(json::array({json{{"role","user"},{"content","w?"}}, asst}), "chat");
        std::string ans = enc.substr(enc.find(dsv41enc::ASSISTANT_SP) + std::string(dsv41enc::ASSISTANT_SP).size());
        ans = ans.substr(0, ans.rfind(dsv41enc::EOS));
        auto m = mk(false);
        CHECK(walk(*m, tok, ans, true), "encoder-rendered call rejected"); }
      // dormant: free text and no tool call -> never constrained, never live
      { auto m = mk(false);
        std::vector<uint32_t> bits(dsv4srv::kMaskWords);
        bool any = false;
        for (int t : tok.encode("The weather in Paris is <b>mild</b>; use calls> wisely.")) { any |= m->mask(bits.data(), bits.size()); m->commit(t); }
        CHECK(!any && !m->live() && !m->triggered(), "constrained or live without the trigger"); }
      // thinking: DSML in the reasoning does not trigger; after </think> it does
      { auto m = mk(true);
        for (int t : tok.encode("I will write <" + D + " calls> next.")) m->commit(t);
        CHECK(!m->live(), "triggered inside the reasoning");
        m->commit(v.think_end_id());
        CHECK(!m->live(), "live right after </think>");
        CHECK(walk(*m, tok, "\n\n<" + D + " calls>\n<" + D + " invoke name=\"ping\">\n\n</" + D + " invoke>\n</" + D + " calls>", true),
              "thinking-mode call after </think> rejected"); }
      // the observed drift is refused at its first wrong token
      auto refused = [&](const std::string& text) { auto m = mk(false); return !walk(*m, tok, text, true); };
      CHECK(refused("<" + D + " calls>\n<" + D + " invoke name=\"get_weather\">\n<parameter name=\"city\" string=\"true\">Paris</parameter>\n</invoke>\n</" + D + " calls>"),
            "observed <parameter> drift allowed");
      CHECK(refused("<" + D + " calls>\n<" + D + " invoke name=\"get_weather\">\n<" + D + " parameter name=\"city\" string=\"true\">Paris</" + D + " parameter>\n</invoke>"),
            "</invoke> drift allowed");
      CHECK(refused("<" + D + " calls>\n<" + D + " invoke name=\"get_wether\">\n"), "unknown tool name allowed");
      CHECK(refused("<" + D + " calls>\n<" + D + " invoke name=\"get_weather\">\n<" + D + " parameter name=\"town\""), "unknown parameter allowed");
      CHECK(refused("<" + D + " calls>\n<" + D + " invoke name=\"get_weather\">\n<" + D + " parameter name=\"days\" string=\"false\">five"), "non-integer days allowed");
      CHECK(refused("<" + D + " calls>\n<" + D + " invoke name=\"get_weather\">\n<" + D + " parameter name=\"unit\" string=\"true\">K<"), "unit outside its enum allowed");
      CHECK(refused("<" + D + " calls>\n<" + D + " invoke name=\"get_weather\">\n\n</" + D + " invoke>"), "required-parameter tool closed with none");
      CHECK(refused("<" + D + "tool_calls>\n"), "V4 opener allowed (the envelope is canonical V4.1)");
      { auto m = mk(false);   // EOS is never masked by the envelope (it may force spelling, never continuation)
        CHECK(walk(*m, tok, "<" + D + " calls>\n<" + D + " invoke name=\"ping\">\n\n</" + D + " invoke>\n", true), "EOS masked mid-block");
        auto m2 = mk(false);
        CHECK(walk(*m2, tok, "<" + D + " calls>\n<" + D + " invoke name=\"get_weather\">\n<" + D + " parameter name=\"city\" string=\"true\">Par", true),
              "EOS masked inside a value");
        m2->commit(tok.eos_id);
        CHECK(m2->eos_inside() && m2->error().empty(), "EOS inside the envelope is recorded, not an error"); }
      // the live failure (2026-11-01): drift spellings were legal VALUE text, so nothing was ever forced
      CHECK(refused("<" + D + " calls>\n<" + D + " invoke name=\"get_weather\">\n<" + D + " parameter name=\"city\" string=\"true\">Paris</parameter>"),
            "</parameter> accepted as value text");
      CHECK(refused("<" + D + " calls>\n<" + D + " invoke name=\"get_weather\">\n<" + D + " parameter name=\"city\" string=\"true\">Paris\n</" + D + " invoke>"),
            "an invoke closer accepted as value text");
      CHECK(refused("<" + D + " calls>\n<" + D + " invoke name=\"get_weather\">\n<" + D + " parameter name=\"city\" string=\"true\">Paris</think>"),
            "</think> accepted as value text");
      // a tool without properties takes any parameter name
      { auto m = mk(false);
        CHECK(walk(*m, tok, "<" + D + " calls>\n<" + D + " invoke name=\"ping\">\n<" + D + " parameter name=\"host\" string=\"true\">x</" + D +
                   " parameter>\n</" + D + " invoke>\n</" + D + " calls>", true), "free parameter on a schema-less tool rejected"); }
      // switch and fallback
      setenv("DSV41_TOOL_GRAMMAR", "0", 1);
      CHECK(dsv4llg::tool_matcher(&v, tools, false) == nullptr, "DSV41_TOOL_GRAMMAR=0 still builds a matcher");
      unsetenv("DSV41_TOOL_GRAMMAR");
      CHECK(dsv4llg::tool_matcher(&v, json::array(), false) == nullptr && dsv4llg::tool_matcher(nullptr, tools, false) == nullptr,
            "a matcher without tools / vocabulary");
      { const json odd = json::parse(R"([{"type":"function","function":{"name":"q","parameters":{"type":"object",
            "properties":{"n":{"type":"object","properties":{"a":{"type":"string","pattern":"(["}}}},"required":["n"]}}}])");
        std::string why;
        auto m = dsv4llg::tool_matcher(&v, odd, false, &why);
        printf("odd schema -> %s %s\n", m ? "matcher" : "none", why.c_str());
        CHECK(m != nullptr && !why.empty(), "unsupported property schema did not fall back to untyped JSON");
        if (m) { const bool w = walk(*m, tok, "<" + D + " calls>\n<" + D + " invoke name=\"q\">\n<" + D + " parameter name=\"n\" string=\"false\">{\"a\": 1}</" + D +
                          " parameter>\n</" + D + " invoke>\n</" + D + " calls>", true);
                 CHECK(w && m->error().empty(), "untyped fallback rejected a JSON value: %s", m->error().c_str()); } }
      // per-token mask latency inside a long string value (the expensive lexeme)
      { auto m = mk(false);
        std::string val; for (int i = 0; i < 60; ++i) val += "line " + std::to_string(i) + ": <div class=\"x\">a < b && c > d</div>\n";
        const std::string text = "<" + D + " calls>\n<" + D + " invoke name=\"write_file\">\n<" + D + " parameter name=\"path\" string=\"true\">f</" + D +
            " parameter>\n<" + D + " parameter name=\"content\" string=\"true\">" + val + "</" + D + " parameter>\n</" + D + " invoke>\n</" + D + " calls>";
        std::vector<uint32_t> bits(dsv4srv::kMaskWords);
        double tot = 0, mx = 0; size_t n = 0; bool ok = true;
        for (int t : tok.encode(text)) {
            std::fill(bits.begin(), bits.end(), 0u);
            const auto a = std::chrono::steady_clock::now();
            const bool c = m->mask(bits.data(), bits.size());
            const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - a).count();
            if (c) { tot += us; mx = std::max(mx, us); ++n; if (!allowed(bits, t)) ok = false; }
            m->commit(t);
        }
        CHECK(ok, "long string value masked");
        printf("tool envelope mask latency over %zu tokens: mean %.1f us, max %.1f us\n", n, n ? tot / n : 0.0, mx);
        // budget 1 ms = 2.5% of a 40 ms AR step, paid only inside a call block (a free-text value is the worst case:
        // ~all 129k tokens stay allowed, so llguidance walks the whole trie every step)
        CHECK(n && tot / n < 1000, "mean envelope mask latency %.1f us", n ? tot / n : 0.0); }
      // the dormant per-token cost: commit() before the trigger
      { auto m = mk(false);
        const auto ids = tok.encode(std::string(4000, 'a') + " plain prose without any marker, repeated. ");
        const auto a = std::chrono::steady_clock::now();
        for (int t : ids) m->commit(t);
        printf("dormant commit: %.3f us/token over %zu tokens\n",
               std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - a).count() / ids.size(), ids.size()); }
    }

    // ---- engine replay of the live drift: grammar must close the block and end the turn ----
    { const json tools = json::parse(R"([{"type":"function","function":{"name":"get_weather","description":"Weather",
          "parameters":{"type":"object","properties":{"city":{"type":"string","description":"City name"}},"required":["city"]}}}])");
      const std::string D = "｜DSML｜";
      const std::string blk = "\n\n<" + D + " calls>\n<" + D + " invoke name=\"get_weather\">\n<" + D +
          " parameter name=\"city\" string=\"true\">Paris</" + D + " parameter>\n</" + D + " invoke>\n</" + D + " calls>";
      struct Case { const char* name; bool thinking; std::string drift, canon; };
      const std::string why = "We need to call get_weather for Paris.</think>";
      const std::vector<Case> cases = {
        // live 2026-11-01, grammar ON, thinking: "</parameter>" then a closed block, then a ramble to max_tokens
        {"live thinking drift", true, why + "\n\n<" + D + " calls>\n<" + D + " invoke name=\"get_weather\">\n<" + D +
             " parameter name=\"city\" string=\"true\">Paris</parameter>\n</" + D + " invoke>\n</" + D +
             " calls></think>The current weather in Paris is sunny and mild, around 18 degrees, with a light breeze.", why + blk},
        // the two samples from the first report
        {"observed thinking", true, why + "\n\n<" + D + " calls>\n<" + D + " invoke name=\"get_weather\">\n"
             "<parameter name=\"city\" string=\"true\">Paris</parameter>\n</invoke>\n</parameter>\n</invoke>", why + blk},
        {"observed chat", false, "<" + D + " calls>\n<" + D + " invoke name=\"get_weather\">\n"
             "<parameter name=\"city\" string=\"true\">Paris</parameter>\n</invoke>\n</parameter>\n</function>\n</assistant>", blk.substr(2)},
      };
      for (const auto& c : cases)
        for (int K : {0, 1, 3, 7}) {
          const Replay r = replay(v, tok, tools, c.thinking, c.drift, c.canon, K, 300);
          std::vector<std::string> notes;
          const json pj = dsv41enc::parse_completion(r.raw, c.thinking ? "thinking" : "chat", tools, &notes);
          json args;
          try { args = json::parse(pj["tool_calls"].at(0)["function"]["arguments"].get<std::string>()); } catch (...) {}
          // well-formed: the reference parser's own result (chat mode has no "\n\n" before an opener at the very
          // start of the answer, which the reference does not accept -- that one note is the only one allowed)
          bool clean = true;
          for (const auto& nt : notes) clean = clean && nt == "completion is not well-formed DSML; tolerant parse" && !c.thinking;
          const bool canonical = r.raw.find("Paris</" + D + " parameter>\n</" + D + " invoke>\n</" + D + " calls>" +
                                            dsv41enc::EOS) != std::string::npos;
          const bool ok = r.eos && r.err.empty() && r.steps < 200 && clean && canonical && args == json{{"city", "Paris"}};
          CHECK(ok, "replay %s K=%d: eos=%d steps=%d live=%d err=%s notes=%zu raw=<<<%s>>>", c.name, K, (int)r.eos, r.steps,
                r.live_steps, r.err.c_str(), notes.size(), r.raw.c_str());
          if (ok && K == 3) printf("replay %s K=3: %d steps (%d under the mask), canonical block, EOS\n", c.name, r.steps, r.live_steps);
        }
      // no call: the matcher never goes live, every step is the speculative one
      { const Replay r = replay(v, tok, tools, true, "Simple.</think>The answer is 4.<｜end▁of▁sentence｜>", "", 3, 100);
        CHECK(r.eos && r.live_steps == 0 && r.err.empty(), "replay no-call: live %d", r.live_steps); }
      // the model stops inside a value: EOS is allowed, the parser recovers the call
      { const Replay r = replay(v, tok, tools, false, "<" + D + " calls>\n<" + D + " invoke name=\"get_weather\">\n<" + D +
            " parameter name=\"city\" string=\"true\">Paris<｜end▁of▁sentence｜>", "", 3, 100);
        const json pj = dsv41enc::parse_completion(r.raw, "chat", tools);
        CHECK(r.eos && r.eos_inside && pj["tool_calls"].size() == 1, "replay EOS inside a value: eos=%d inside=%d raw=%s",
              (int)r.eos, (int)r.eos_inside, r.raw.c_str()); }
    }

    printf(fails ? "GATE FAIL (%d)\n" : "GATE PASS\n", fails);
    return fails ? 1 : 0;
}
