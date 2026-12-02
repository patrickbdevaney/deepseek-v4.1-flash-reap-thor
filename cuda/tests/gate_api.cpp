// gate_api.cpp — Gate S1 (part 2): OpenAI request/response shaping, no GPU required.
//
// Covers the model-specific behaviour that is easy to get wrong by porting habits from the other
// servers in this family (CHAT_FORMAT.md): the two orthogonal thinking controls, the tools ->
// system-message fold, the DSML tool-call round-trip including the string="true|false" typing
// signal, and the sampling defaults (temperature 1.0, top_p 0.95 only when tools are present).
//
//   build: g++ -O1 -std=c++17 -I include tests/gate_api.cpp -o build/gate_api
#include "openai_api.h"
#include <cstdio>
#include <string>

using dsv4api::json;
static int pass = 0, fail = 0;
static void ck(bool ok, const char* what, const std::string& detail = "") {
    printf("[%s] %s%s\n", ok ? "PASS" : "FAIL", what, detail.empty() ? "" : ("  " + detail).c_str());
    ok ? ++pass : ++fail;
}

int main() {
    // ---- thinking_mode: native field, enable_thinking, chat_template_kwargs, and the default ----
    {
        auto mode = [](json b){ b["messages"] = json::array(); return dsv4api::parse_chat_request(b).thinking_mode; };
        ck(mode(json::object()) == "thinking", "default thinking_mode is 'thinking'");
        ck(mode(json{{"thinking_mode","chat"}}) == "chat", "explicit thinking_mode honoured");
        ck(mode(json{{"enable_thinking",false}}) == "chat", "enable_thinking=false -> chat");
        ck(mode(json{{"chat_template_kwargs", json{{"thinking",false}}}}) == "chat",
           "chat_template_kwargs.thinking=false -> chat");
        ck(mode(json{{"thinking_mode","nonsense"}}) == "thinking", "invalid thinking_mode falls back safely");
    }

    // ---- reasoning_effort is independent of thinking_mode, and validated ----
    {
        json b; b["messages"] = json::array(); b["reasoning_effort"] = "max";
        auto r = dsv4api::parse_chat_request(b);
        ck(r.reasoning_effort == "max" && r.thinking_mode == "thinking",
           "reasoning_effort is orthogonal to thinking_mode");
        b["reasoning_effort"] = 37;                             // V4.1: numeric 1..100
        ck(dsv4api::parse_chat_request(b).reasoning_effort == 37, "numeric reasoning_effort accepted");
        b["reasoning_effort"] = 500;
        ck(dsv4api::parse_chat_request(b).reasoning_effort.is_null(),
           "out-of-range reasoning_effort falls back to the default (high = 75)");
    }

    // ---- sampling defaults: temperature 1.0, top_p 0.95 ONLY with tools ----
    {
        json b; b["messages"] = json::array({json{{"role","user"},{"content","hi"}}});
        auto plain = dsv4api::parse_chat_request(b);
        ck(plain.sampling.temperature == 1.0, "default temperature is 1.0 (NOT gemma/Laguna's 0.7)");
        ck(plain.sampling.top_p == 1.0, "default top_p is 1.0 without tools");

        b["tools"] = json::array({json{{"type","function"},{"function",json{{"name","f"},{"parameters",json::object()}}}}});
        auto agentic = dsv4api::parse_chat_request(b);
        ck(agentic.sampling.top_p == 0.95, "top_p becomes 0.95 when tools are present (agentic)");
        ck(agentic.has_tools, "has_tools detected");

        b["top_p"] = 0.5;
        ck(dsv4api::parse_chat_request(b).sampling.top_p == 0.5, "explicit top_p overrides the default");
    }

    // ---- tools fold onto the system message (the encoder expects them there, not on the request) ----
    {
        json b;
        b["messages"] = json::array({json{{"role","user"},{"content","hi"}}});
        b["tools"] = json::array({json{{"type","function"},{"function",json{{"name","f"},{"parameters",json::object()}}}}});
        auto r = dsv4api::parse_chat_request(b);
        ck(r.messages.size() == 2 && r.messages[0].value("role","") == "system" && r.messages[0].contains("tools"),
           "tools with no system message -> a system message is created to carry them");

        json b2;
        b2["messages"] = json::array({json{{"role","system"},{"content","s"}}, json{{"role","user"},{"content","hi"}}});
        b2["tools"] = b["tools"];
        auto r2 = dsv4api::parse_chat_request(b2);
        ck(r2.messages.size() == 2 && r2.messages[0].contains("tools"),
           "tools with an existing system message -> attached, no message added");
    }

    // ---- prompt building actually reaches the encoder, and the effort prefix leads ----
    {
        json b;
        b["messages"] = json::array({json{{"role","user"},{"content","q"}}});
        b["reasoning_effort"] = "high";
        const std::string p = dsv4api::build_prompt(dsv4api::parse_chat_request(b));
        const std::string pfx = std::string(dsv41enc::SYSTEM_SP) + "Reasoning Effort: 75 ";
        ck(p.rfind(dsv41enc::BOS, 0) == 0, "prompt starts with BOS");
        ck(p.find(pfx) == std::string::npos ? false : p.find(pfx) < 40,
           "reasoning_effort prefix sits at the FRONT (prefix-cache hazard, CHAT_FORMAT §2.2)");
    }

    // ---- DSML tool-call round trip, including the string="true|false" typing signal ----
    {
        json tc; tc["type"] = "function";
        tc["function"] = json{{"name","get_weather"},
                              {"arguments","{\"location\": \"Beijing\", \"days\": 5, \"metric\": true}"}};
        json asst; asst["role"] = "assistant"; asst["content"] = ""; asst["tool_calls"] = json::array({tc});
        json msgs = json::array({json{{"role","user"},{"content","w?"}}, asst});
        const std::string enc = dsv41enc::encode_messages(msgs, "chat");

        ck(enc.find("string=\"true\">Beijing") != std::string::npos, "string param encoded with string=\"true\"");
        ck(enc.find("string=\"false\">5")      != std::string::npos, "number param encoded with string=\"false\"");
        ck(enc.find("string=\"false\">true")   != std::string::npos, "bool param encoded with string=\"false\"");

        // parse it back out of the assistant turn
        const size_t a = enc.find(dsv41enc::ASSISTANT_SP);
        const json parsed = dsv41enc::parse_message_from_completion_text(
            enc.substr(a + std::string(dsv41enc::ASSISTANT_SP).size()), "chat");
        ck(parsed["tool_calls"].size() == 1, "one tool call parsed back");
        if (parsed["tool_calls"].size() == 1) {
            const std::string args = parsed["tool_calls"][0]["function"]["arguments"].get<std::string>();
            json a2; bool ok = true;
            try { a2 = json::parse(args); } catch (...) { ok = false; }
            ck(ok && a2.value("location", "") == "Beijing", "string arg round-trips as a string", args);
            ck(ok && a2["days"].is_number() && a2["days"] == 5, "number arg round-trips as a NUMBER, not \"5\"");
            ck(ok && a2["metric"].is_boolean() && a2["metric"] == true, "bool arg round-trips as a bool");
            ck(parsed["tool_calls"][0]["function"].value("name","") == "get_weather", "tool name round-trips");
        }
    }

    // ---- response shaping ----
    {
        json parsed = json::object();
        parsed["content"] = "hello";
        parsed["reasoning_content"] = "thinking...";
        parsed["tool_calls"] = json::array();
        const json r = dsv4api::chat_completion_response("abcdef123456", "m", parsed, 10, 3, 1700000000);
        ck(r["choices"][0]["message"]["reasoning_content"] == "thinking...",
           "reasoning_content surfaced as its own field");
        ck(r["choices"][0]["finish_reason"] == "stop", "finish_reason 'stop' with no tool calls");
        ck(r["usage"]["total_tokens"] == 13, "usage totals add up");

        json tc; tc["type"]="function"; tc["function"]=json{{"name","f"},{"arguments","{}"}};
        parsed["tool_calls"] = json::array({tc});
        const json r2 = dsv4api::chat_completion_response("abcdef123456", "m", parsed, 10, 3, 1700000000);
        ck(r2["choices"][0]["finish_reason"] == "tool_calls", "finish_reason 'tool_calls' when a call is present");
        ck(r2["choices"][0]["message"]["tool_calls"][0].contains("id"), "tool calls get ids");
    }

    // ---- SSE framing ----
    {
        const std::string c = dsv4api::sse_chunk("id","m",0,"tok","",nullptr);
        ck(c.rfind("data: ",0) == 0 && c.size() > 8 && c.compare(c.size()-2,2,"\n\n") == 0,
           "SSE chunk is 'data: {...}\\n\\n'");
    }

    // ---- Anthropic /v1/messages: the same prompt as the equivalent OpenAI request ----
    {
        json tool_oa = json::parse(R"({"type":"function","function":{"name":"get_weather","description":"Weather",
            "parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}})");
        json oa = json::parse(R"({"messages":[{"role":"system","content":"Be brief."},
            {"role":"user","content":"Weather in Paris?"},
            {"role":"assistant","content":"","reasoning_content":"need a tool",
             "tool_calls":[{"id":"t1","type":"function","function":{"name":"get_weather","arguments":"{\"city\": \"Paris\"}"}}]},
            {"role":"tool","tool_call_id":"t1","content":"sunny"}],"thinking_mode":"thinking"})");
        oa["tools"] = json::array({tool_oa});
        json an = json::parse(R"({"model":"claude-sonnet-4-5","max_tokens":64,
            "system":[{"type":"text","text":"Be brief.","cache_control":{"type":"ephemeral"}}],
            "thinking":{"type":"enabled","budget_tokens":10000},
            "tools":[{"name":"get_weather","description":"Weather",
              "input_schema":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}],
            "messages":[{"role":"user","content":"Weather in Paris?"},
              {"role":"assistant","content":[{"type":"thinking","thinking":"need a tool","signature":"x"},
                {"type":"tool_use","id":"t1","name":"get_weather","input":{"city":"Paris"}}]},
              {"role":"user","content":[{"type":"tool_result","tool_use_id":"t1","content":"sunny"}]}]})");
        const auto ar = dsv4api::parse_anthropic_request(an, true, true);
        const std::string p_oa = dsv4api::build_prompt(dsv4api::parse_chat_request(oa));
        const std::string p_an = dsv4api::build_prompt(ar.chat);
        ck(p_an == p_oa, "Anthropic tools/thinking/tool_use/tool_result render the OpenAI prompt byte-for-byte");
        ck(ar.chat.model == "claude-sonnet-4-5" && ar.chat.sampling.top_p == 0.95 && !ar.prefill,
           "requested model kept; tools -> agentic top_p 0.95");

        json an2 = an; an2["thinking"] = json{{"type", "disabled"}};
        ck(dsv4api::parse_anthropic_request(an2, true, true).chat.thinking_mode == "chat", "thinking disabled -> chat mode");
        an2.erase("thinking");
        ck(dsv4api::parse_anthropic_request(an2, true, true).chat.thinking_mode == "chat", "thinking absent -> chat mode");
        an2["tool_choice"] = json{{"type", "none"}};
        ck(!dsv4api::parse_anthropic_request(an2, true, true).chat.has_tools, "tool_choice none withholds the tools");
        an2["tool_choice"] = json{{"type", "tool"}, {"name", "get_weather"}};
        ck(dsv4api::build_prompt(dsv4api::parse_anthropic_request(an2, true, true).chat).find("`get_weather` tool") != std::string::npos,
           "tool_choice tool adds the closing instruction");
        an2["stop_sequences"] = json::array({"END"}); an2["temperature"] = 0.0;
        const auto s2 = dsv4api::parse_anthropic_request(an2, true, true).chat.sampling;
        ck(s2.stop.size() == 1 && s2.stop[0] == "END" && s2.temperature == 0.0 && s2.max_tokens == 64,
           "stop_sequences / temperature / max_tokens carried");

        json bad = an; bad.erase("max_tokens");
        bool threw = false;
        try { dsv4api::parse_anthropic_request(bad, true, true); } catch (const std::invalid_argument&) { threw = true; }
        ck(threw, "missing max_tokens is a 400");
        ck(dsv4api::parse_anthropic_request(bad, true, false).chat.messages.size() == 4, "count_tokens needs no max_tokens");

        json pre = json::parse(R"({"max_tokens":8,"messages":[{"role":"user","content":"Say hi"},
            {"role":"assistant","content":"Hi"}]})");
        const auto ap = dsv4api::parse_anthropic_request(pre, true, true);
        const std::string pp = dsv4api::build_prompt(ap.chat);
        ck(ap.prefill && pp.size() >= 2 && pp.compare(pp.size() - 2, 2, "Hi") == 0, "assistant prefill renders without EOS");

        json img = json::parse(R"({"max_tokens":8,"messages":[{"role":"user","content":[
            {"type":"image","source":{"type":"base64","media_type":"image/png","data":"AAAA"}},
            {"type":"tool_result","tool_use_id":"x","is_error":true,"content":"boom"}]}]})");
        json imgs = json::array();
        const std::string pi = dsv4api::build_prompt(dsv4api::parse_anthropic_request(img, true, true).chat, &imgs);
        ck(imgs.size() == 1 && imgs[0]["source"]["data"] == "AAAA", "image block -> encoder image record");
        ck(pi.find("<tool_result>Error: boom</tool_result>") != std::string::npos, "is_error marks the tool result");
        imgs = json::array();
        dsv4api::build_prompt(dsv4api::parse_anthropic_request(img, false, true).chat, &imgs);
        ck(imgs.empty(), "no vision tower: image becomes a note, not a 400");

        json parsed = dsv41enc::parse_message_from_completion_text(
            "need a tool</think>\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_weather\">\n"
            "<｜DSML｜ parameter name=\"city\" string=\"true\">Paris</｜DSML｜ parameter>\n"
            "<｜DSML｜ parameter name=\"days\" string=\"false\">3</｜DSML｜ parameter>\n"
            "</｜DSML｜ invoke>\n</｜DSML｜ calls><｜end▁of▁sentence｜>", "thinking", true);
        const json m = dsv4api::anthropic_message_response("abc", "claude-x", parsed, true, "tool_use", json(),
                                                            dsv4api::anthropic_usage(100, 60, 7));
        ck(m["content"].size() == 2 && m["content"][0]["type"] == "thinking" && m["content"][1]["type"] == "tool_use",
           "response blocks: thinking, tool_use (no empty text beside a call)");
        ck(m["content"][1]["input"] == json{{"city", "Paris"}, {"days", 3}} &&
           m["content"][1]["id"].get<std::string>().rfind("toolu_", 0) == 0, "tool_use input is a typed object, id toolu_");
        ck(m["usage"]["input_tokens"] == 40 && m["usage"]["cache_read_input_tokens"] == 60,
           "usage: input_tokens excludes cache reads");
        const std::string ev = dsv4api::anthropic_sse("ping", json{{"type", "ping"}});
        ck(ev == "event: ping\ndata: {\"type\":\"ping\"}\n\n", "SSE event framing");
    }

    // ---- tolerant DSML parse (dsml_tolerant.h): the REAP model drifts out of DSML mid-call ----
    {
        const json tools = json::parse(R"([{"type":"function","function":{"name":"get_weather","parameters":{"type":"object",
            "properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city"]}}},
            {"type":"function","function":{"name":"write_file","parameters":{"type":"object",
            "properties":{"path":{"type":"string"},"content":{"type":"string"}},"required":["path","content"]}}}])");
        auto args_of = [](const json& p, size_t k) -> json {
            if (!p.contains("tool_calls") || p["tool_calls"].size() <= k) return json();
            try { return json::parse(p["tool_calls"][k]["function"]["arguments"].get<std::string>()); } catch (...) { return json(); }
        };
        auto name_of = [](const json& p, size_t k) -> std::string {
            return p["tool_calls"].size() > k ? p["tool_calls"][k]["function"].value("name", "") : "";
        };
        auto no_markup = [](const json& p) {
            for (const char* f : {"content", "reasoning_content"}) {
                const std::string s = p.value(f, "");
                if (s.find("DSML") != std::string::npos || s.find("<parameter") != std::string::npos ||
                    s.find("</invoke>") != std::string::npos) return false;
            }
            return true;
        };

        // observed live, thinking mode
        const std::string obs1 = "The user wants the weather.</think>\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_weather\">\n"
            "<parameter name=\"city\" string=\"true\">Paris</parameter>\n</invoke>\n</parameter>\n</invoke><｜end▁of▁sentence｜>";
        std::vector<std::string> notes;
        json p = dsv41enc::parse_completion(obs1, "thinking", tools, &notes);
        ck(p["tool_calls"].size() == 1 && name_of(p, 0) == "get_weather" && args_of(p, 0) == json{{"city", "Paris"}},
           "observed sample 1 (thinking): get_weather {city: Paris}", p.dump());
        ck(p.value("content", "") == "" && p.value("reasoning_content", "") == "The user wants the weather." && no_markup(p),
           "observed sample 1: no markup in content/reasoning");
        ck(!notes.empty(), "observed sample 1: repairs are noted for the log");

        // observed live, chat mode: the answer starts AT the block (no "\n\n")
        const std::string obs2 = "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_weather\">\n"
            "<parameter name=\"city\" string=\"true\">Paris</parameter>\n</invoke>\n</parameter>\n</function>\n</assistant><｜end▁of▁sentence｜>";
        p = dsv41enc::parse_completion(obs2, "chat", tools);
        ck(p["tool_calls"].size() == 1 && args_of(p, 0) == json{{"city", "Paris"}} && p.value("content", "x") == "" && no_markup(p),
           "observed sample 2 (chat, no leading \\n\\n): get_weather {city: Paris}, empty content", p.dump());
        // ... and both endpoints see it: finish_reason tool_calls, a tool_use block with the typed input
        const json oa = dsv4api::chat_completion_response("abcdef123456", "m", p, 10, 3, 0);
        ck(oa["choices"][0]["finish_reason"] == "tool_calls" &&
           oa["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] == "{\"city\": \"Paris\"}",
           "observed sample 2 -> /v1/chat/completions tool call with its arguments");
        const json an = dsv4api::anthropic_message_response("abc", "m", p, true, "tool_use", json(), dsv4api::anthropic_usage(1, 0, 1));
        ck(an["content"].size() == 1 && an["content"][0]["type"] == "tool_use" && an["content"][0]["input"] == json{{"city", "Paris"}},
           "observed sample 2 -> /v1/messages tool_use block", an["content"].dump());

        // canonical V4.1: the tolerant entry point returns exactly what the reference parser returns
        const std::string canon = "need a tool</think>\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_weather\">\n"
            "<｜DSML｜ parameter name=\"city\" string=\"true\">Paris</｜DSML｜ parameter>\n"
            "<｜DSML｜ parameter name=\"days\" string=\"false\">3</｜DSML｜ parameter>\n"
            "</｜DSML｜ invoke>\n</｜DSML｜ calls><｜end▁of▁sentence｜>";
        notes.clear();
        ck(dsv41enc::parse_completion(canon, "thinking", tools, &notes) ==
           dsv41enc::parse_message_from_completion_text(canon, "thinking", true) && notes.empty(),
           "canonical block: identical to the reference parse, nothing noted");
        // the encoder's own rendering of a two-call turn, round-tripped byte-identically
        {
            json tc1; tc1["type"] = "function"; tc1["function"] = json{{"name", "get_weather"}, {"arguments", "{\"city\": \"Oslo\", \"days\": 2}"}};
            json tc2; tc2["type"] = "function"; tc2["function"] = json{{"name", "write_file"}, {"arguments", "{\"path\": \"a.html\", \"content\": \"<p>x</p>\\n<b>y</b>\"}"}};
            json asst; asst["role"] = "assistant"; asst["content"] = "Checking."; asst["tool_calls"] = json::array({tc1, tc2});
            const std::string enc = dsv41enc::encode_messages(json::array({json{{"role","user"},{"content","w?"}}, asst}), "chat");
            const std::string tail = enc.substr(enc.find(dsv41enc::ASSISTANT_SP) + std::string(dsv41enc::ASSISTANT_SP).size());
            const json a = dsv41enc::parse_completion(tail, "chat", tools), b = dsv41enc::parse_message_from_completion_text(tail, "chat");
            ck(a == b && a["tool_calls"].size() == 2, "encoder-rendered two-call turn: identical to the reference parse");
        }

        // V4 (0731) spelling: unspaced tool_calls / invoke / parameter
        const std::string v4 = "\n\n<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"get_weather\">\n"
            "<｜DSML｜parameter name=\"city\" string=\"true\">Rome</｜DSML｜parameter>\n"
            "<｜DSML｜parameter name=\"days\" string=\"false\">2</｜DSML｜parameter>\n"
            "</｜DSML｜invoke>\n</｜DSML｜tool_calls><｜end▁of▁sentence｜>";
        p = dsv41enc::parse_completion(v4, "chat", tools);
        ck(p["tool_calls"].size() == 1 && args_of(p, 0) == json{{"city", "Rome"}, {"days", 2}} && p.value("content", "x") == "",
           "V4 unspaced tool_calls block parsed, days typed as a number", p.dump());
        // "<｜DSML｜calls>" (V4.1 names, no space) with a missing </calls> before EOS
        p = dsv41enc::parse_completion("Sure.\n\n<｜DSML｜calls>\n<｜DSML｜invoke name=\"get_weather\">\n"
            "<｜DSML｜ parameter name=\"city\" string=\"true\">Lyon</｜DSML｜ parameter>\n</｜DSML｜ invoke><｜end▁of▁sentence｜>", "chat", tools);
        ck(p["tool_calls"].size() == 1 && args_of(p, 0) == json{{"city", "Lyon"}} && p.value("content", "") == "Sure.",
           "<｜DSML｜calls> opener, no </calls> before EOS; content before the block kept", p.dump());

        // multi-invoke, mixed drift, string=false fallback, values with newlines and angle brackets
        const std::string multi = "Two calls.\n\n<｜DSML｜ calls>\n"
            "<｜DSML｜ invoke name=\"get_weather\">\n<parameter name=\"city\" string=\"true\">New York</parameter>\n"
            "<parameter name=\"days\" string=\"false\">five</parameter>\n</invoke>\n"
            "<｜DSML｜ invoke name=\"write_file\">\n<｜DSML｜ parameter name=\"path\" string=\"true\">index.html</｜DSML｜ parameter>\n"
            "<parameter name=\"content\" string=\"true\"><html>\n  <p>a < b</p>\n</html>\n</parameter>\n</invoke>\n"
            "</｜DSML｜ calls><｜end▁of▁sentence｜>";
        p = dsv41enc::parse_completion(multi, "chat", tools);
        ck(p["tool_calls"].size() == 2 && name_of(p, 0) == "get_weather" && name_of(p, 1) == "write_file",
           "multi-invoke: two calls, in order", p.dump());
        ck(args_of(p, 0) == json{{"city", "New York"}, {"days", "five"}}, "string=\"false\" that is not JSON falls back to a string");
        ck(args_of(p, 1).value("content", "") == "<html>\n  <p>a < b</p>\n</html>\n" && args_of(p, 1).value("path", "") == "index.html",
           "multiline value with angle brackets and </p> kept whole", args_of(p, 1).dump());
        ck(p.value("content", "") == "Two calls." && no_markup(p), "multi-invoke: content before the block, no markup");

        // a value with no closer at all runs to the next parameter / the end of the invoke
        p = dsv41enc::parse_completion("<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_weather\">\n"
            "<parameter name=\"city\" string=\"true\">Berlin\n<parameter name=\"days\" string=\"false\">4\n</invoke><｜end▁of▁sentence｜>", "chat", tools);
        ck(args_of(p, 0) == json{{"city", "Berlin"}, {"days", 4}}, "values without closers end at the next tag", p.dump());
        // no string= attribute: the schema decides
        p = dsv41enc::parse_completion("<｜DSML｜ calls>\n<invoke name=\"get_weather\">\n<parameter name=\"city\">42</parameter>\n"
            "<parameter name=\"days\">7</parameter>\n</invoke>\n</calls><｜end▁of▁sentence｜>", "chat", tools);
        ck(args_of(p, 0) == json{{"city", "42"}, {"days", 7}}, "missing string= typed from the tool schema", p.dump());
        // unknown names kept, and noted
        notes.clear();
        p = dsv41enc::parse_completion("<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_wether\">\n<parameter name=\"town\" string=\"true\">X</parameter>\n"
            "</invoke><｜end▁of▁sentence｜>", "chat", tools, &notes);
        bool noted = false; for (auto& n : notes) noted |= n.find("unknown tool") != std::string::npos;
        ck(name_of(p, 0) == "get_wether" && args_of(p, 0) == json{{"town", "X"}} && noted, "unknown tool name kept and noted");
        notes.clear();
        p = dsv41enc::parse_completion("<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_weather\">\n<parameter name=\"town\" string=\"true\">X</parameter>\n"
            "</invoke><｜end▁of▁sentence｜>", "chat", tools, &notes);
        bool unk = false, req = false;
        for (auto& n : notes) { unk |= n.find("unknown parameter \"town\"") != std::string::npos; req |= n.find("\"city\" missing") != std::string::npos; }
        ck(args_of(p, 0) == json{{"town", "X"}} && unk && req, "unknown parameter kept; unknown + missing-required noted");

        // garbage that must NOT become a call
        p = dsv41enc::parse_completion("Use <invoke name=\"get_weather\"><parameter name=\"city\">Paris</parameter></invoke> in XML.<｜end▁of▁sentence｜>", "chat", tools);
        ck(p["tool_calls"].empty() && p.value("content", "").find("<invoke") != std::string::npos, "XML in prose without DSML: plain content, no call");
        p = dsv41enc::parse_completion("Hello.\n\n<｜DSML｜ invoke name=\"get_weather\">\n<｜DSML｜ parameter name=\"city\" string=\"true\">Paris</｜DSML｜ parameter>\n"
            "</｜DSML｜ invoke><｜end▁of▁sentence｜>", "chat", tools);
        ck(p["tool_calls"].empty() && p.value("content", "") == "Hello." && no_markup(p), "invoke without a calls opener: no call, markup dropped", p.dump());
        p = dsv41enc::parse_completion("Hi <｜DSML｜ calls>\nnothing here\n</｜DSML｜ calls><｜end▁of▁sentence｜>", "chat", tools);
        ck(p["tool_calls"].empty() && p.value("content", "") == "Hi " && no_markup(p), "opener with no invoke: no call, markup dropped", p.dump());
        p = dsv41enc::parse_completion("<｜DSML｜ calls>\n<｜DSML｜ invoke>\n</｜DSML｜ invoke>\n</｜DSML｜ calls><｜end▁of▁sentence｜>", "chat", tools);
        ck(p["tool_calls"].empty(), "invoke with no name: no call");
        // DSML in the reasoning is not a call, and the reasoning is untouched by the answer's repair
        p = dsv41enc::parse_completion("I could write <｜DSML｜ calls> here</think>The answer is 4.<｜end▁of▁sentence｜>", "thinking", tools);
        ck(p["tool_calls"].empty() && p.value("content", "") == "The answer is 4.", "DSML inside the reasoning is not a call");
        // no DSML anywhere: exactly the reference's lenient parse (max_tokens cut, no </think>)
        ck(dsv41enc::parse_completion("still thinking", "thinking", tools) ==
           dsv41enc::parse_message_from_completion_text("still thinking", "thinking"), "no DSML: the reference's lenient parse");
        ck(dsv41enc::parse_completion("plain answer", "chat") == dsv41enc::parse_message_from_completion_text("plain answer", "chat"),
           "no DSML, no EOS: the reference's lenient parse");
        // EOS inside the envelope (the grammar allows it anywhere): a cut-off closer is not part of the value
        p = dsv41enc::parse_completion("<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_weather\">\n"
            "<｜DSML｜ parameter name=\"city\" string=\"true\">Paris</｜DSML｜ param<｜end▁of▁sentence｜>", "chat", tools);
        ck(args_of(p, 0) == json{{"city", "Paris"}}, "EOS mid-closer: value without the closer fragment", p.dump());
        p = dsv41enc::parse_completion("<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_weather\">\n"
            "<｜DSML｜ parameter name=\"city\" string=\"true\">Paris</<｜end▁of▁sentence｜>", "chat", tools);
        ck(args_of(p, 0) == json{{"city", "Paris"}}, "EOS after \"</\": value without the fragment", p.dump());

        // /v1/messages stop_reason and tool_use blocks when the model runs on past a closed block (live 2026-11-01:
        // grammar-off thinking turn rambled to max_tokens after a valid call and the tool_use was dropped)
        const std::string ramble = "We need the tool.</think>\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_weather\">\n"
            "<｜DSML｜ parameter name=\"city\" string=\"true\">Paris</parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls></think>"
            "The current weather in Paris is mild and";
        p = dsv41enc::parse_completion(ramble, "thinking", tools);
        ck(p["tool_calls"].size() == 1 && args_of(p, 0) == json{{"city", "Paris"}}, "ramble after a closed block: call parsed", p.dump());
        ck(dsv41enc::calls_block_closed(ramble), "calls_block_closed: closed block followed by text");
        ck(!dsv41enc::calls_block_closed("<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"x\">\n"), "calls_block_closed: open block");
        ck(dsv4api::anthropic_stop_reason(ramble, "", false, 1024, 1024, true) == "tool_use",
           "stop_reason: closed block + max_tokens -> tool_use");
        ck(dsv4api::anthropic_stop_reason(obs1, "", true, 50, 1024, true) == "tool_use", "stop_reason: unclosed block + EOS -> tool_use");
        ck(dsv4api::anthropic_stop_reason("<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_weather\">\n<parameter name=\"city\" string=\"true\">Pa",
                                          "", false, 64, 64, true) == "max_tokens", "stop_reason: unclosed block cut by max_tokens -> max_tokens");
        ck(dsv4api::anthropic_stop_reason("hi", "", false, 64, 64, false) == "max_tokens" &&
           dsv4api::anthropic_stop_reason("hi", "", true, 3, 64, false) == "end_turn" &&
           dsv4api::anthropic_stop_reason(ramble, "END", false, 9, 64, true) == "stop_sequence", "stop_reason: plain cases unchanged");
        const json mr = dsv4api::anthropic_message_response("abc", "m", p, true, "max_tokens", json(), dsv4api::anthropic_usage(1, 0, 1));
        bool has_use = false; for (const auto& b2 : mr["content"]) has_use |= b2["type"] == "tool_use";
        ck(has_use, "max_tokens turn with a parsed call keeps its tool_use block");

        // a request's tools reach the parser
        json b; b["messages"] = json::array({json{{"role","user"},{"content","hi"}}}); b["tools"] = tools;
        ck(dsv4api::parse_chat_request(b).tools == tools, "ChatRequest carries the request's tools");
    }

    printf("\nGate API: %d passed, %d failed -> %s\n", pass, fail, fail ? "FAIL" : "PASS");
    return fail ? 1 : 0;
}
