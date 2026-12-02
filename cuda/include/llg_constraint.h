// llg_constraint.h — C3 grammar-constrained output for the v41 server, on llguidance (MIT; built as
// third_party/llg/target/release/libllg_ffi.a by scripts/build_v41.sh).
//
// Request surface (OpenAI-compatible, plus one extension):
//   response_format {"type":"json_object"}                         -> any JSON object
//   response_format {"type":"json_schema","json_schema":{"schema":S}} -> JSON matching S
//   grammar {"type":"lark"|"regex"|"json","data":...}               -> extension (llguidance syntax)
// The constraint covers the answer only: in thinking mode it starts after the model's `</think>`, so the
// reasoning is free text. The engine applies the mask on the GPU (GenParams::mask) and runs plain AR for
// the request.
//
// Tool-call envelope (tool_grammar + a Matcher with a trigger): a request with tools gets a LAZY constraint
// that is dormant until the answer writes "<｜DSML｜" -- the calls opener -- and from there forces the
// canonical DSML block (invoke names from the request's tools, parameter names from that tool's schema,
// string="true" raw text / string="false" schema-typed JSON, canonical closers, then EOS). Free text is
// never constrained. While dormant, mask() leaves every token free and live() is false, which the engine
// reads (GenParams::mask_live) to keep speculative decoding on until the trigger; per token that costs one
// token decode and a 16-byte tail compare. DSV41_TOOL_GRAMMAR=0 turns it off.
#pragma once
#include "third_party/llguidance.h"
#include "third_party/json.hpp"
#include "tokenizer_dsv4.h"
#include "encoding_dsv41.h"
#include <cstdlib>
#include <fstream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace dsv4llg {

using json = nlohmann::ordered_json;

// The vocabulary, once per process: tokenizer.json for the token bytes (llguidance marks the added tokens
// special), our own BPE for re-tokenising forced text.
class Vocab {
public:
    Vocab(const std::string& tokenizer_json_path, const dsv4tok::Tokenizer* tok) : tok_(tok) {
        std::ifstream f(tokenizer_json_path, std::ios::binary);
        if (!f) throw std::runtime_error("llg: cannot read " + tokenizer_json_path);
        std::stringstream ss; ss << f.rdbuf(); tj_ = ss.str();
        LlgTokenizerInit init{};
        init.tok_eos = (LlgToken)tok->eos_id;
        init.tokenizer_json = tj_.c_str();
        init.tokenize_fn = &Vocab::tokenize;
        init.tokenize_user_data = this;
        char err[1024] = {0};
        t_ = llg_new_tokenizer(&init, err, sizeof err);
        if (!t_) throw std::runtime_error(std::string("llg tokenizer: ") + err);
    }
    ~Vocab() { if (t_) llg_free_tokenizer(t_); }
    Vocab(const Vocab&) = delete; Vocab& operator=(const Vocab&) = delete;
    const LlgTokenizer* get() const { return t_; }
    int think_end_id() const {
        const auto ids = tok_->encode("</think>");
        return ids.size() == 1 ? ids[0] : -1;
    }
    std::string token_bytes(int id) const { return tok_->decode({id}, /*skip_special=*/false); }
    int eos_id() const { return tok_->eos_id; }

private:
    // llguidance re-tokenises FORCED text with this and then allows only that tokenisation, so it must
    // split out the added tokens like the model's own tokenizer does: with encode_run() a forced
    // "<｜DSML｜ invoke" allowed the byte pieces of "｜DSML｜" and masked the real token 128825 (tool envelope).
    static size_t tokenize(const void* ud, const uint8_t* b, size_t n, uint32_t* out, size_t cap) {
        const std::vector<int> ids = static_cast<const Vocab*>(ud)->tok_->encode(std::string((const char*)b, n));
        for (size_t i = 0; i < ids.size() && i < cap; ++i) out[i] = (uint32_t)ids[i];
        return ids.size();
    }
    const dsv4tok::Tokenizer* tok_;
    std::string tj_;
    LlgTokenizer* t_ = nullptr;
};

// Pick the constraint a request asks for: {} (none) or {type, data}. Throws std::invalid_argument on a
// malformed spec (-> 400).
inline std::pair<std::string, std::string> request_constraint(const json& body) {
    if (body.contains("grammar") && !body["grammar"].is_null()) {
        const json& g = body["grammar"];
        const std::string t = g.value("type", "lark");
        if (t != "lark" && t != "regex" && t != "json" && t != "llguidance")
            throw std::invalid_argument("grammar.type must be lark, regex, json or llguidance");
        if (!g.contains("data")) throw std::invalid_argument("grammar.data missing");
        return {t, g["data"].is_string() ? g["data"].get<std::string>() : g["data"].dump()};
    }
    if (!body.contains("response_format") || !body["response_format"].is_object()) return {};
    const json& rf = body["response_format"];
    const std::string t = rf.value("type", "text");
    if (t == "text") return {};
    if (t == "json_object") return {"json", R"({"type":"object"})"};
    if (t == "json_schema") {
        const json& js = rf.contains("json_schema") ? rf["json_schema"] : json();
        if (!js.is_object() || !js.contains("schema")) throw std::invalid_argument("response_format.json_schema.schema missing");
        return {"json", js["schema"].dump()};
    }
    throw std::invalid_argument("response_format.type must be text, json_object or json_schema");
}

// One request's matcher. mask() fills the engine's bit buffer; commit() follows every emitted token.
// `trigger` non-empty = lazy: the grammar applies only to what follows the first occurrence of `trigger` in
// the answer (the bytes of the emitted tokens, after </think> in thinking mode); before that the matcher is
// dormant and costs no grammar work at all.
class Matcher {
public:
    Matcher(const Vocab& v, const std::string& type, const std::string& data, bool thinking,
            const std::string& trigger = "")
        : active_(!thinking), think_end_(v.think_end_id()), eos_(v.eos_id()), v_(&v), trigger_(trigger), triggered_(trigger.empty()) {
        LlgConstraintInit init;
        llg_constraint_init_set_defaults(&init, v.get());
        init.ff_tokens_ok = false; init.backtrack_ok = false;
        m_ = llg_new_matcher(&init, type.c_str(), data.c_str());
        if (!m_ || llg_matcher_is_error(m_)) {
            const std::string e = m_ ? llg_matcher_get_error(m_) : "null matcher";
            if (m_) llg_free_matcher(m_);
            m_ = nullptr;
            throw std::invalid_argument("grammar: " + e);
        }
        buf_.resize(llg_matcher_get_mask_byte_size(m_) / 4);
    }
    ~Matcher() { if (m_) llg_free_matcher(m_); }
    Matcher(const Matcher&) = delete; Matcher& operator=(const Matcher&) = delete;

    // false = leave this token free (still thinking, not yet triggered, or the matcher failed: the error is reported)
    //
    // A lazy (trigger) matcher ALSO always allows EOS: the envelope may force how a call is spelled, never
    // that the turn goes on. The first live window (2026-11-01) showed why -- the grammar sat inside a
    // value, EOS was masked, and every tool turn ran to max_tokens, where the same model with the grammar
    // off stopped after ~50 tokens. A stop mid-block is the tolerant parser's to recover (dsml_tolerant.h).
    bool mask(uint32_t* bits, size_t words) {
        if (!live()) return false;
        if (llg_matcher_compute_mask_into(m_, buf_.data(), buf_.size() * 4) != 0) { fail(); return false; }
        std::copy(buf_.begin(), buf_.begin() + std::min(words, buf_.size()), bits);
        if (!trigger_.empty() && eos_ >= 0 && (size_t)(eos_ >> 5) < words) bits[eos_ >> 5] |= 1u << (eos_ & 31);
        return true;
    }
    void commit(int tok) {
        if (!active_) { if (tok == think_end_) active_ = true; return; }
        if (!triggered_) {                              // dormant: watch the answer's bytes for the trigger
            tail_ += v_->token_bytes(tok);
            const size_t p = tail_.find(trigger_);
            if (p != std::string::npos) {
                triggered_ = true;
                // a token that ran past the trigger (a byte-spelled "｜DSML｜" merged with what follows) left
                // bytes the grammar never saw: no token-exact way to feed them, so stand down
                if (p + trigger_.size() != tail_.size()) { err_ = "tool grammar: trigger ended mid-token"; failed_ = true; }
            } else if (tail_.size() > trigger_.size()) tail_.erase(0, tail_.size() - trigger_.size());
            return;
        }
        if (failed_ || llg_matcher_is_stopped(m_)) return;
        if (tok == eos_ && !trigger_.empty() && !llg_matcher_is_accepting(m_)) { eos_early_ = true; return; }   // allowed above
        if (llg_matcher_consume_token(m_, (uint32_t)tok) != 0) fail();
    }
    bool accepting() { return m_ && !failed_ && llg_matcher_is_accepting(m_); }
    // the constraint is in force for the next token (GenParams::mask_live): thinking over, trigger seen, no error
    bool live() const { return active_ && triggered_ && !failed_; }
    bool triggered() const { return active_ && triggered_; }
    bool eos_inside() const { return eos_early_; }     // the model stopped inside the envelope (see mask())
    const std::string& error() const { return err_; }

private:
    void fail() { failed_ = true; const char* e = llg_matcher_get_error(m_); err_ = e ? e : "matcher error"; }
    LlgMatcher* m_ = nullptr;
    std::vector<uint32_t> buf_;
    bool active_, failed_ = false;
    int think_end_, eos_;
    bool eos_early_ = false;
    const Vocab* v_;
    std::string trigger_, tail_;
    bool triggered_;
    std::string err_;
};

// ---- tool-call envelope ------------------------------------------------------------------------------
//
// DSV41_TOOL_GRAMMAR=0 disables it (default on).
inline bool tool_grammar_enabled() {
    const char* e = getenv("DSV41_TOOL_GRAMMAR");
    return !(e && *e == '0');
}

// The trigger, and the grammar for everything after it. "｜DSML｜" is a non-special added token, so
// llguidance gives it its plain bytes and the literals below match it.
inline constexpr const char* TOOL_TRIGGER = "<｜DSML｜";

namespace tg_detail {
inline std::string lit(const std::string& s) { return json(s).dump(); }   // a lark string literal
// which value spellings a property schema admits: {string="true" raw text, string="false" JSON}
inline std::pair<bool, bool> branches(const json& prop) {
    if (!prop.is_object() || !prop.contains("type")) {
        if (prop.is_object() && prop.contains("enum") && prop["enum"].is_array() && !prop["enum"].empty()) {
            bool all_str = true;
            for (const auto& e : prop["enum"]) all_str = all_str && e.is_string();
            if (all_str) return {true, false};
        }
        return {true, true};
    }
    const json& t = prop["type"];
    if (t.is_string()) return {t == "string", t != "string"};
    bool s = false, o = false;
    if (t.is_array()) for (const auto& x : t) { if (x == "string") s = true; else o = true; }
    if (!s && !o) return {true, true};
    return {s, o};
}
} // namespace tg_detail

// Lark grammar for the canonical V4.1 block after "<｜DSML｜", for the request's tools (OpenAI format):
//   ' calls>\n' INVOKE ('\n' INVOKE)* '\n</｜DSML｜ calls>'                       then EOS
//   INVOKE = '<｜DSML｜ invoke name="NAME">\n' (PARAM ('\n' PARAM)*)? '\n</｜DSML｜ invoke>'
//   PARAM  = '<｜DSML｜ parameter name="KEY" string="true">' TEXT '</｜DSML｜ parameter>'
//          | '<｜DSML｜ parameter name="KEY" string="false">' JSON '</｜DSML｜ parameter>'
// -- byte-exact with encoding_dsv41.h render_tools / encode_arguments_to_dsml. KEY ranges over the tool's
// schema properties (any name when it declares none); a tool with required properties needs >= 1
// parameter. TEXT runs lazily to the first closer and may not contain a drift spelling (DRIFT below); a string enum is its literals. JSON follows the
// property schema when `typed` and the property has no $ref (it is compiled alone, without its parent's
// $defs), else it is any JSON. Returns "" when there are no tools.
inline std::string tool_grammar(const json& tools_openai, bool typed = true) {
    using tg_detail::lit;
    const json fns = dsv41enc::tools_from_openai(tools_openai.is_array() ? tools_openai : json::array());
    const std::string D = dsv41enc::DSML;
    const std::string P_CLOSE = "</" + D + " parameter>";
    std::string g, inv;
    int ti = 0;
    for (const auto& f : fns) {
        const std::string name = f.value("name", "");
        if (name.empty()) continue;
        const std::string t = "t" + std::to_string(ti++);
        inv += std::string(inv.empty() ? "" : " | ") + t;
        const json ps = f.contains("parameters") && f["parameters"].is_object() ? f["parameters"] : json::object();
        const json props = ps.contains("properties") && ps["properties"].is_object() ? ps["properties"] : json::object();
        const bool need = ps.contains("required") && ps["required"].is_array() && !ps["required"].empty();
        const std::string list = t + "_p (\"\\n\" " + t + "_p)*";
        g += t + ": " + lit("<" + D + " invoke name=\"" + name + "\">") + " \"\\n\" " + t + "_b " + lit("</" + D + " invoke>") + "\n";
        if (props.empty()) {
            g += t + "_b: (" + list + ")? \"\\n\"\n";
            g += t + "_p: " + lit("<" + D + " parameter name=\"") + " PNAME " + lit("\" string=\"true\">") + " sval | " +
                 lit("<" + D + " parameter name=\"") + " PNAME " + lit("\" string=\"false\">") + " jany " + lit(P_CLOSE) + "\n";
            continue;
        }
        g += t + "_b: " + (need ? list : "(" + list + ")?") + " \"\\n\"\n";
        std::string alts;
        int pj = 0;
        for (auto it = props.begin(); it != props.end(); ++it, ++pj) {
            const std::string pr = t + "_p" + std::to_string(pj);
            const std::string head = "<" + D + " parameter name=\"" + it.key() + "\" string=\"";
            const json& pv = it.value();
            const auto br = tg_detail::branches(pv);
            std::string body;
            if (br.first) {
                if (!br.second && pv.is_object() && pv.contains("enum") && pv["enum"].is_array()) {
                    std::string e;
                    for (const auto& x : pv["enum"]) if (x.is_string()) e += std::string(e.empty() ? "" : " | ") + lit(x.get<std::string>());
                    body += lit(head + "true\">") + " (" + e + ") " + lit(P_CLOSE);
                } else body += lit(head + "true\">") + " sval";
            }
            if (br.second) {
                const bool own = typed && pv.is_object() && pv.dump().find("$ref") == std::string::npos;
                body += std::string(body.empty() ? "" : " | ") + lit(head + "false\">") + " " + (own ? pr + "_j" : std::string("jany")) +
                        " " + lit(P_CLOSE);
                if (own) g += pr + "_j: %json " + pv.dump() + "\n";
            }
            g += pr + ": " + body + "\n";
            alts += std::string(alts.empty() ? "" : " | ") + pr;
        }
        g += t + "_p: " + alts + "\n";
    }
    if (inv.empty()) return "";
    // "\n" is its own lexeme everywhere: llguidance lexes literals by maximal munch, so a "\n</...calls>"
    // literal beside a "\n" + invoke path swallowed the "\n<" of a second invoke and refused it
    return "start: " + lit(" calls>") + " (\"\\n\" inv)+ \"\\n\" " + lit("</" + D + " calls>") + "\n" +
           "inv: " + inv + "\n" + g +
           // A raw value runs lazily to the canonical closer, but must not CONTAIN the drift spellings: live
           // (2026-11-01) the REAP model wrote "Paris</parameter>\n</｜DSML｜ invoke>..." and, with a bare
           // /(?s:.*)/ body, all of it -- and everything after, to max_tokens -- was legal value text, so the
           // matcher stayed "in control" and forced nothing. Excluding them masks "parameter" after "</",
           // which leaves the closer's "｜DSML｜" as the model's best allowed token; and once "</｜DSML｜" is
           // written the only way on is " parameter>" (the body may hold no DSML at all). "</p>", "a < b" and
           // other markup still pass.
           "sval[suffix=" + lit(P_CLOSE) + "]: SVALBODY\n" +
           "SVALBODY: /(?s:.*)/ & ~(/(?s:.*)/ DRIFT /(?s:.*)/)\n" +
           "DRIFT: \"</parameter\" | \"</invoke\" | \"</function\" | \"</assistant\" | \"</calls\" | \"</tool\" | \"<parameter\" | "
           "\"<invoke\" | \"<function\" | " + lit("<" + D) + " | " + lit("</" + D) +
           " | \"</think>\"\n" +
           "jany: %json {}\n" +
           "PNAME: /[A-Za-z0-9_.\\-]+/\n";
}

// The lazy envelope matcher for a request with tools, or null (no tools, switched off, or no grammar
// compiles -- `log` says why). A typed grammar llguidance rejects (an unsupported schema keyword) falls
// back to untyped JSON values before giving up.
inline std::shared_ptr<Matcher> tool_matcher(const Vocab* v, const json& tools_openai, bool thinking, std::string* log = nullptr) {
    if (!v || !tool_grammar_enabled()) return nullptr;
    std::string why;
    for (bool typed : {true, false}) {
        const std::string g = tool_grammar(tools_openai, typed);
        if (g.empty()) return nullptr;
        try {
            auto m = std::make_shared<Matcher>(*v, "lark", g, thinking, TOOL_TRIGGER);
            if (!typed && log) *log = "tool grammar: schema-typed values rejected (" + why + "), values are any JSON";
            return m;
        } catch (const std::exception& e) { why += std::string(typed ? "typed: " : "; untyped: ") + e.what(); }
    }
    if (log) *log = "tool grammar off for this request: " + why;
    return nullptr;
}

} // namespace dsv4llg
