// dsml_tolerant.h — the server's completion parser: the reference parser first, a tolerant DSML
// tool-call parser when that fails.
//
// WHY. The REAP calibration corpus held no DSML tool calls, so the experts that format the call block
// were pruned with everything else that corpus never routed to. Live (greedy, one get_weather tool,
// thinking and chat mode alike) the model opens the block correctly and then drifts into a
// generic-XML spelling:
//     <｜DSML｜ calls>
//     <｜DSML｜ invoke name="get_weather">
//     <parameter name="city" string="true">Paris</parameter>
//     </invoke>
//     </parameter>
//     </function>
//     </assistant><｜end▁of▁sentence｜>
// The reference parser (parse_message_from_completion_text) read that as a call with arguments "{}"
// (/v1/chat/completions), and with no "\n\n" before the opener -- chat mode, where the answer starts
// AT the block -- not as a call at all (/v1/messages: no tool_use, the markup as text). The envelope
// grammar (llg_constraint.h tool_grammar) stops the drift at the source; this is the second layer, and
// the only one when the grammar is off or a call was already past its trigger.
//
// CONTRACT
//   * A completion the reference parser accepts STRICTLY is returned exactly as it parses it, so
//     /v1/chat/completions is byte-identical for well-formed calls (gated in tests/gate_api.cpp).
//   * A completion with no "｜DSML｜" anywhere is returned as the reference's LENIENT parse (the old
//     server behaviour: max_tokens cuts, a missing </think>).
//   * Otherwise: calls are parsed only after a calls OPENER -- "<｜DSML｜ calls>", "<｜DSML｜calls>", V4's
//     "<｜DSML｜tool_calls>" (and " tool_calls" / "function_calls"). Inside the block, invoke and
//     parameter tags are accepted with or without the DSML token and the leading space; closers may be
//     missing, garbled or extra (</invoke>, </parameter>, </function>, </assistant>, no </calls> before
//     EOS). A parameter value runs to the first parameter closer that is followed only by whitespace
//     and closing tags -- so values may hold newlines, angle brackets and even "</p>" -- or, with no such
//     closer, to the next parameter/invoke opener with trailing whitespace and closers stripped.
//   * string="true" -> a JSON string; string="false" -> the value JSON-parsed, falling back to the
//     string; no attribute -> the tool schema's type when it says "string", else JSON-parse-or-string.
//   * Content stops at the first "｜DSML｜" in the answer: markup is never user-visible text, and DSML
//     that does not follow an opener (a stray invoke, a garbled opener) is dropped, never run as a call.
//   * Names are checked against the request's tools (OpenAI format) when given: unknown tools and
//     parameters are KEPT and noted, as are missing required parameters. The notes go to the server log.
#pragma once
#include "encoding_dsv41.h"
#include <set>
#include <string>
#include <vector>

namespace dsv41enc {

namespace dsml_detail {

inline bool is_ws(char c) { return c == ' ' || c == '\n' || c == '\t' || c == '\r'; }
inline bool is_name_ch(char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_'; }

// One tag at text[p] ('<'): "<" ["/"] [｜DSML｜] [ws] NAME [attrs] ">". attrs is what lies between the
// name and '>' (no '<' and no newline in it; a closer has none). Returns false if text[p] is no tag.
struct Tag { size_t begin = 0, end = 0; bool closing = false, dsml = false; std::string name, attrs; };
inline bool tag_at(const std::string& t, size_t p, Tag& g) {
    if (p >= t.size() || t[p] != '<') return false;
    size_t i = p + 1;
    g = Tag(); g.begin = p;
    if (i < t.size() && t[i] == '/') { g.closing = true; ++i; }
    const std::string D = DSML;
    if (t.compare(i, D.size(), D) == 0) { g.dsml = true; i += D.size(); }
    while (i < t.size() && (t[i] == ' ' || t[i] == '\t')) ++i;
    const size_t n0 = i;
    while (i < t.size() && is_name_ch(t[i])) ++i;
    if (i == n0) return false;
    g.name = t.substr(n0, i - n0);
    const size_t a0 = i;
    while (i < t.size() && t[i] != '>' && t[i] != '<' && t[i] != '\n' && i - a0 < 1024) ++i;
    if (i >= t.size() || t[i] != '>') {
        // an opener whose '>' never came (calls only): "<｜DSML｜ calls\n" still opens the block
        if (g.dsml && !g.closing && (i >= t.size() || t[i] == '\n')) { g.end = i; g.attrs = t.substr(a0, i - a0); return true; }
        return false;
    }
    g.attrs = t.substr(a0, i - a0);
    if (g.closing) { for (char c : g.attrs) if (!is_ws(c)) return false; }
    g.end = i + 1;
    return true;
}

inline bool is_calls_name(const std::string& n) { return n == "calls" || n == "tool_calls" || n == "function_calls"; }
inline bool is_param_name(const std::string& n) { return n == "parameter" || n == "param"; }
// closers the drifting model writes after a value; stripping them never removes value text
inline bool is_known_closer(const std::string& n) {
    static const std::set<std::string> k = {"parameter", "param", "invoke", "function", "assistant", "calls",
        "tool_calls", "function_calls", "tool_call", "arguments", "args", "tool", "call"};
    return k.count(n) > 0;
}

// attr="value" (or 'value') inside a tag's attrs
inline bool attr(const std::string& attrs, const char* key, std::string& out) {
    const std::string k = key;
    size_t p = 0;
    while ((p = attrs.find(k, p)) != std::string::npos) {
        const bool word_start = p == 0 || is_ws(attrs[p - 1]);
        size_t i = p + k.size();
        while (i < attrs.size() && attrs[i] == ' ') ++i;
        if (word_start && i < attrs.size() && attrs[i] == '=') {
            ++i;
            while (i < attrs.size() && attrs[i] == ' ') ++i;
            if (i < attrs.size() && (attrs[i] == '"' || attrs[i] == '\'')) {
                const char q = attrs[i];
                const size_t e = attrs.find(q, i + 1);
                if (e == std::string::npos) { out = attrs.substr(i + 1); return true; }
                out = attrs.substr(i + 1, e - i - 1);
                return true;
            }
        }
        p += k.size();
    }
    return false;
}

// first tag at or after `from` satisfying pred
template <class P> inline bool find_tag(const std::string& t, size_t from, size_t to, Tag& g, P pred) {
    for (size_t p = t.find('<', from); p != std::string::npos && p < to; p = t.find('<', p + 1))
        if (tag_at(t, p, g) && g.end <= to && pred(g)) return true;
    return false;
}

// t[p..to) is whitespace and known closing tags only
inline bool only_closers(const std::string& t, size_t p, size_t to) {
    Tag g;
    while (p < to) {
        if (is_ws(t[p])) { ++p; continue; }
        if (tag_at(t, p, g) && g.closing && g.end <= to && is_known_closer(g.name)) { p = g.end; continue; }
        return false;
    }
    return true;
}

// strip trailing whitespace and known closers from t[a..e)
inline size_t strip_tail(const std::string& t, size_t a, size_t e) {
    for (;;) {
        while (e > a && is_ws(t[e - 1])) --e;
        if (e > a && t[e - 1] == '>') {
            const size_t lt = t.rfind('<', e - 1);
            Tag g;
            if (lt != std::string::npos && lt >= a && tag_at(t, lt, g) && g.end == e && g.closing && is_known_closer(g.name)) {
                e = lt; continue;
            }
        }
        // a closer cut off by EOS ("Paris</", "Paris</｜DSML｜ param"): the grammar allows EOS anywhere
        const size_t lt = e > a ? t.rfind('<', e - 1) : std::string::npos;
        if (lt != std::string::npos && lt >= a && e - lt <= 32 && t.find_first_of(">\n", lt) >= e &&
            (e - lt == 1 || t[lt + 1] == '/')) { e = lt; continue; }
        return e;
    }
}

// "properties" / "required" of a tool's parameter schema, keyed by the name the prompt rendered
struct ToolSchema { json props = json::object(); std::set<std::string> required; };
inline std::map<std::string, ToolSchema> tool_schemas(const json& tools) {
    std::map<std::string, ToolSchema> m;
    if (!tools.is_array()) return m;
    for (const auto& t : tools) {
        const json& f = t.is_object() && t.contains("function") ? t["function"] : t;
        if (!f.is_object()) continue;
        std::string name;
        try { name = tool_name_for_encoding(f); } catch (...) { name = str_or(f, "name"); }
        ToolSchema s;
        const json& ps = f.contains("parameters") ? f["parameters"] : json();
        if (ps.is_object() && ps.contains("properties") && ps["properties"].is_object()) s.props = ps["properties"];
        if (ps.is_object() && ps.contains("required") && ps["required"].is_array())
            for (const auto& r : ps["required"]) if (r.is_string()) s.required.insert(r.get<std::string>());
        m[name] = s;
    }
    return m;
}
inline bool schema_is_string(const json& prop) {
    return prop.is_object() && prop.contains("type") && prop["type"].is_string() && prop["type"] == "string";
}

} // namespace dsml_detail

// Calls in the block body t[from..to) (after the opener). `notes` gets one line per repair or mismatch.
inline json parse_dsml_calls_tolerant(const std::string& t, size_t from, size_t to, const json& tools,
                                      std::vector<std::string>* notes) {
    using namespace dsml_detail;
    auto note = [&](const std::string& s) { if (notes) notes->push_back(s); };
    const auto schemas = tool_schemas(tools);
    // the block ends at its closer; with none (or the model running on into junk) at EOS / the end
    Tag g;
    if (find_tag(t, from, to, g, [](const Tag& x) { return x.closing && is_calls_name(x.name); })) to = g.begin;
    else note("no </calls> closer");

    auto is_invoke_open = [](const Tag& x) { std::string n; return !x.closing && x.name == "invoke" && attr(x.attrs, "name", n); };
    auto is_param_open  = [](const Tag& x) { std::string n; return !x.closing && is_param_name(x.name) && attr(x.attrs, "name", n); };
    std::vector<Tag> invs;
    for (size_t p = from; find_tag(t, p, to, g, is_invoke_open); p = g.end) invs.push_back(g);

    json calls = json::array();
    for (size_t k = 0; k < invs.size(); ++k) {
        const size_t b0 = invs[k].end, b1 = k + 1 < invs.size() ? invs[k + 1].begin : to;
        std::string qname; attr(invs[k].attrs, "name", qname);
        if (qname.empty()) { note("invoke without a name skipped"); continue; }
        if (!invs[k].dsml) note("invoke tag without the DSML token");
        const auto sit = schemas.find(qname);
        if (!schemas.empty() && sit == schemas.end()) note("unknown tool \"" + qname + "\" (kept)");

        std::vector<Tag> ps;
        for (size_t p = b0; find_tag(t, p, b1, g, is_param_open); p = g.end) ps.push_back(g);
        json args = json::object();
        for (size_t j = 0; j < ps.size(); ++j) {
            const size_t v0 = ps[j].end, s1 = j + 1 < ps.size() ? ps[j + 1].begin : b1;
            std::string key, typ; attr(ps[j].attrs, "name", key);
            const bool has_typ = attr(ps[j].attrs, "string", typ);
            if (!ps[j].dsml) note("parameter \"" + key + "\" without the DSML token");
            // the value ends at the first parameter closer followed only by whitespace and closers
            size_t v1 = std::string::npos;
            for (size_t p = v0; find_tag(t, p, s1, g, [](const Tag& x) { return x.closing && is_param_name(x.name); }); p = g.end)
                if (only_closers(t, g.end, s1)) { v1 = g.begin; break; }
            if (v1 == std::string::npos) { v1 = strip_tail(t, v0, s1); note("parameter \"" + key + "\" has no closer"); }
            const std::string raw = t.substr(v0, v1 - v0);

            const json* prop = nullptr;
            if (sit != schemas.end()) {
                if (sit->second.props.contains(key)) prop = &sit->second.props[key];
                else if (!sit->second.props.empty()) note("tool \"" + qname + "\": unknown parameter \"" + key + "\" (kept)");
            }
            bool as_string;
            if (has_typ && typ == "true") as_string = true;
            else if (has_typ && typ == "false") as_string = false;
            else { as_string = prop && schema_is_string(*prop); if (has_typ) note("parameter \"" + key + "\": string=\"" + typ + "\""); }
            json v;
            if (as_string) v = raw;
            else {
                try { v = json::parse(raw); } catch (...) { v = raw; if (has_typ) note("parameter \"" + key + "\": string=\"false\" value is not JSON (kept as a string)"); }
            }
            if (args.contains(key)) note("parameter \"" + key + "\" repeated (last kept)");
            args[key] = v;
        }
        if (sit != schemas.end())
            for (const auto& r : sit->second.required)
                if (!args.contains(r)) note("tool \"" + qname + "\": required parameter \"" + r + "\" missing");

        json ns; std::string name;
        try { split_tool_name(qname, json(), ns, name); } catch (...) { name = qname; ns = json(); }
        json c = json::object(); c["type"] = "function";
        c["function"] = json::object(); c["function"]["name"] = name; c["function"]["arguments"] = to_json(args);
        if (!ns.is_null()) c["namespace"] = ns;
        calls.push_back(c);
    }
    if (invs.empty()) note("calls block without an invoke");
    return calls;
}

// The reference parser's strict mode does not catch every drift: an invoke whose parameters are
// spelled "<parameter ...>" parses STRICTLY as a call with no arguments (its read_until runs to the end
// of the text when no DSML parameter or invoke closer follows, and nothing asserts on that). Its result
// is taken only when every DSML tag of the block was consumed by it and no un-DSML'd tag is present.
inline bool reference_parse_complete(const std::string& text, const json& ref) {
    const json& calls = ref["tool_calls"];
    if (calls.empty()) return true;
    const std::string D = DSML;
    const size_t o = text.find("<" + D + CALLS + ">");
    if (o == std::string::npos) return false;
    const std::string blk = text.substr(o);
    auto count = [&](const std::string& s) { size_t n = 0; for (size_t p = blk.find(s); p != std::string::npos; p = blk.find(s, p + 1)) ++n; return n; };
    size_t nargs = 0;
    for (const auto& c : calls) {
        try { const json a = json::parse(c["function"]["arguments"].get<std::string>()); if (!a.is_object()) return false; nargs += a.size(); }
        catch (...) { return false; }
    }
    return count("</" + D + CALLS + ">") == 1 &&
           count("<" + D + INVOKE + " ") == calls.size() && count("</" + D + INVOKE + ">") == calls.size() &&
           count("<" + D + PARAM + " ") == nargs && count("</" + D + PARAM + ">") == nargs &&
           count("<parameter") + count("</parameter") + count("<invoke") + count("</invoke") == 0;
}

// The completion holds a calls block that was CLOSED: an opener, then a calls closer (any spelling) after
// it. /v1/messages uses it for stop_reason: a call whose block closed is tool_use even when generation ran
// on past it (to max_tokens); an unclosed one keeps its tool_use blocks but reports how the turn ended.
inline bool calls_block_closed(const std::string& text) {
    using namespace dsml_detail;
    Tag g;
    if (!find_tag(text, 0, text.size(), g, [](const Tag& x) { return !x.closing && x.dsml && is_calls_name(x.name); })) return false;
    return find_tag(text, g.end, text.size(), g, [](const Tag& x) { return x.closing && is_calls_name(x.name); });
}

// The server's parse of a completion: {role, content, reasoning_content, tool_calls}, the shape of
// parse_message_from_completion_text. `tools`: the request's tools (OpenAI format) or null.
inline json parse_completion(const std::string& text_in, const std::string& mode, const json& tools = json(),
                             std::vector<std::string>* notes = nullptr) {
    using namespace dsml_detail;
    const std::string D = DSML;
    try {
        json ref = parse_message_from_completion_text(text_in, mode, true);
        if (reference_parse_complete(text_in, ref)) return ref;
    } catch (...) {}
    if (text_in.find(D) == std::string::npos) return parse_message_from_completion_text(text_in, mode, false);
    if (notes) notes->push_back("completion is not well-formed DSML; tolerant parse");

    std::string text = text_in;
    if (text.rfind(THINK_START, 0) == 0) text = text.substr(std::string(THINK_START).size());
    size_t end = text.find(EOS);
    if (end == std::string::npos) end = text.size();
    auto is_opener = [](const Tag& x) { return !x.closing && x.dsml && is_calls_name(x.name); };
    auto rstrip_nl = [](std::string s) { while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.pop_back(); return s; };

    json o = json::object();
    o["role"] = "assistant";
    std::string reasoning;
    size_t i = 0;
    Tag g;
    if (mode == "thinking") {
        const size_t te = text.find(THINK_END);
        if (te != std::string::npos && te < end) { reasoning = text.substr(0, te); i = te + std::string(THINK_END).size(); }
        else if (find_tag(text, 0, end, g, is_opener)) { reasoning = rstrip_nl(text.substr(0, g.begin)); i = g.begin; }
        else { o["content"] = ""; o["reasoning_content"] = text.substr(0, end); o["tool_calls"] = json::array(); return o; }
    }
    // content: up to the first DSML of the answer (never shown), then the block if an opener follows
    const size_t d = text.find(D, i);
    size_t cut = d < end ? d : end;
    if (cut < end && cut >= i + 1 && text[cut - 1] == '<') cut -= 1;                              // "<｜DSML｜"
    else if (cut < end && cut >= i + 2 && text.compare(cut - 2, 2, "</") == 0) cut -= 2;          // "</｜DSML｜"
    std::string content = text.substr(i, cut - i);
    json calls = json::array();
    if (cut < end) {
        content = rstrip_nl(content);
        if (find_tag(text, cut, end, g, is_opener)) {
            if (g.begin != cut && notes) notes->push_back("DSML before the calls opener dropped");
            calls = parse_dsml_calls_tolerant(text, g.end, end, tools, notes);
        } else if (notes) notes->push_back("DSML without a calls opener dropped (not a call)");
    }
    o["content"] = content; o["reasoning_content"] = reasoning; o["tool_calls"] = calls;
    return o;
}

} // namespace dsv41enc
