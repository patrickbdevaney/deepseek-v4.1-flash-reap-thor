// openai_api.h — OpenAI-compatible request/response shaping for DeepSeek-V4.1-Flash-1017 (REAP).
//
// Kept separate from the HTTP transport and from the engine so it can be unit-gated without a GPU
// (tests/gate_api.cpp). The engine-facing surface is deliberately tiny: a prompt string in,
// generated text out.
//
// Model-specific behaviour that differs from the other servers in this family — do not carry
// gemma's or Laguna's defaults over by habit (CHAT_FORMAT.md §4):
//   temperature 1.0 (NOT 0.7), top_p 0.95 for agentic/tool use, 1.0 otherwise.
//   thinking_mode {chat, thinking} AND reasoning_effort (1..100 or low/high/max, default high = 75)
//   are INDEPENDENT controls; the effort prefix renders in thinking mode only (encoding_dsv41.h).
#pragma once
#include "encoding_dsv41.h"
#include "dsml_tolerant.h"
#include <string>
#include <vector>
#include <cstdint>

namespace dsv4api {

using dsv41enc::json;

struct SamplingParams {
    double temperature = 1.0;      // DeepSeek's own recommendation; NOT 0.7
    double top_p       = 1.0;      // 0.95 when tools are present (agentic use)
    int    max_tokens  = 512;
    std::vector<std::string> stop;
    uint64_t seed = 0;
    bool  has_seed = false;
};

struct ChatRequest {
    std::string model = "deepseek-v4.1-flash-reap";
    json messages = json::array();
    std::string thinking_mode   = "thinking";   // {chat, thinking}
    json reasoning_effort;                      // null (= "high") | 1..100 | low/high/max; thinking-mode only
    bool stream = false;
    bool has_tools = false;
    json tools;                                 // the request's tools (OpenAI format): tool-call parse + grammar
    SamplingParams sampling;
};

inline bool truthy(const json& v, bool dflt) {
    if (v.is_boolean()) return v.get<bool>();
    if (v.is_number())  return v.get<double>() != 0.0;
    return dflt;
}

// Parse an OpenAI /v1/chat/completions body. Tolerant of the usual client variations.
inline ChatRequest parse_chat_request(const json& b) {
    ChatRequest r;
    if (b.contains("model") && b["model"].is_string()) r.model = b["model"].get<std::string>();
    if (b.contains("messages")) r.messages = b["messages"];
    if (b.contains("stream"))   r.stream   = truthy(b["stream"], false);

    // Tools live on the request in the OpenAI schema; the DeepSeek encoder expects them attached to
    // the system message, so fold them in here (creating a system message if there isn't one).
    if (b.contains("tools") && b["tools"].is_array() && !b["tools"].empty()) {
        r.has_tools = true;
        r.tools = b["tools"];
        bool placed = false;
        for (auto& m : r.messages)
            if (m.value("role","") == "system") { m["tools"] = b["tools"]; placed = true; break; }
        if (!placed) {
            json sys; sys["role"] = "system"; sys["content"] = ""; sys["tools"] = b["tools"];
            r.messages.insert(r.messages.begin(), sys);
        }
    }

    // Thinking control. Accept both our native field and the common `chat_template_kwargs`
    // / `enable_thinking` spellings clients use.
    if (b.contains("thinking_mode") && b["thinking_mode"].is_string())
        r.thinking_mode = b["thinking_mode"].get<std::string>();
    else if (b.contains("enable_thinking"))
        r.thinking_mode = truthy(b["enable_thinking"], true) ? "thinking" : "chat";
    else if (b.contains("chat_template_kwargs") && b["chat_template_kwargs"].contains("thinking"))
        r.thinking_mode = truthy(b["chat_template_kwargs"]["thinking"], true) ? "thinking" : "chat";
    if (r.thinking_mode != "chat" && r.thinking_mode != "thinking") r.thinking_mode = "thinking";

    // V4.1: int 1..100 or low/high/max ("medium" from OpenAI clients maps to the default); an invalid
    // value falls back to the default rather than failing the request.
    if (b.contains("reasoning_effort")) {
        json e = b["reasoning_effort"];
        if (e.is_number_float()) e = (long long)e.get<double>();
        if (e.is_string() && e.get<std::string>() == "medium") e = json();
        try { (void)dsv41enc::effort_budget(e); r.reasoning_effort = e; } catch (...) { r.reasoning_effort = json(); }
    }

    auto& s = r.sampling;
    if (b.contains("temperature") && b["temperature"].is_number()) s.temperature = b["temperature"].get<double>();
    // top_p default depends on whether this is an agentic turn — DeepSeek recommends 0.95 with tools.
    s.top_p = r.has_tools ? 0.95 : 1.0;
    if (b.contains("top_p") && b["top_p"].is_number()) s.top_p = b["top_p"].get<double>();
    if (b.contains("max_tokens") && b["max_tokens"].is_number())            s.max_tokens = b["max_tokens"].get<int>();
    else if (b.contains("max_completion_tokens") && b["max_completion_tokens"].is_number())
                                                                            s.max_tokens = b["max_completion_tokens"].get<int>();
    if (b.contains("seed") && b["seed"].is_number()) { s.seed = b["seed"].get<uint64_t>(); s.has_seed = true; }
    if (b.contains("stop")) {
        if (b["stop"].is_string()) s.stop.push_back(b["stop"].get<std::string>());
        else if (b["stop"].is_array()) for (auto& x : b["stop"]) if (x.is_string()) s.stop.push_back(x.get<std::string>());
    }
    return r;
}

inline std::string build_prompt(const ChatRequest& r, json* images = nullptr) {
    return dsv41enc::encode_messages(r.messages, r.thinking_mode, json::array(), true, true, r.reasoning_effort, images);
}

// Non-streaming response. `parsed` comes from dsv41enc::parse_message_from_completion_text.
inline json chat_completion_response(const std::string& id, const std::string& model,
                                     const json& parsed, int prompt_tokens, int completion_tokens,
                                     long created) {
    json msg = json::object();
    msg["role"] = "assistant";
    msg["content"] = parsed.value("content", "");
    const std::string rc = parsed.value("reasoning_content", "");
    if (!rc.empty()) msg["reasoning_content"] = rc;      // surfaced separately, as vLLM/SGLang do
    const bool has_tc = parsed.contains("tool_calls") && !parsed["tool_calls"].empty();
    if (has_tc) {
        json tcs = json::array();
        int i = 0;
        for (const auto& tc : parsed["tool_calls"]) {
            json o = tc;
            o["id"] = "call_" + id.substr(0,8) + "_" + std::to_string(i++);
            tcs.push_back(o);
        }
        msg["tool_calls"] = tcs;
    }
    json choice = json::object();
    choice["index"] = 0;
    choice["message"] = msg;
    choice["finish_reason"] = has_tc ? "tool_calls" : "stop";

    json out = json::object();
    out["id"] = "chatcmpl-" + id;
    out["object"] = "chat.completion";
    out["created"] = created;
    out["model"] = model;
    out["choices"] = json::array({choice});
    json usage = json::object();
    usage["prompt_tokens"] = prompt_tokens;
    usage["completion_tokens"] = completion_tokens;
    usage["total_tokens"] = prompt_tokens + completion_tokens;
    out["usage"] = usage;
    return out;
}

// One SSE chunk of a streamed completion.
inline std::string sse_chunk(const std::string& id, const std::string& model, long created,
                             const std::string& delta_content, const std::string& delta_reasoning,
                             const char* finish_reason) {
    json d = json::object();
    if (!delta_content.empty())   d["content"] = delta_content;
    if (!delta_reasoning.empty()) d["reasoning_content"] = delta_reasoning;
    json choice = json::object();
    choice["index"] = 0;
    choice["delta"] = d;
    if (finish_reason) choice["finish_reason"] = finish_reason; else choice["finish_reason"] = nullptr;
    json o = json::object();
    o["id"] = "chatcmpl-" + id;
    o["object"] = "chat.completion.chunk";
    o["created"] = created;
    o["model"] = model;
    o["choices"] = json::array({choice});
    // dump with the replace handler, not the throwing default: deltas carry model-generated text
    // and this model's byte-level BPE can emit sequences that are not valid UTF-8 on their own.
    // See dump_lossy() in server.cpp for the incident this comes from.
    return "data: " + o.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n";
}

inline json models_response(const std::string& model, long created) {
    json m = json::object();
    m["id"] = model; m["object"] = "model"; m["created"] = created; m["owned_by"] = "local";
    json o = json::object();
    o["object"] = "list";
    o["data"] = json::array({m});
    return o;
}

// ---- Anthropic Messages API (/v1/messages) --------------------------------------------------------
//
// The Anthropic request is translated into the OpenAI-shaped body parse_chat_request() already
// takes, so the prompt, the tools -> system fold, the image path and the sampling defaults are the
// SAME code as /v1/chat/completions; only the response framing differs. The encoder speaks content
// blocks natively (encoding_dsv41.h: text / image / tool_result in user turns), so user content
// passes through almost untouched. Assistant turns become {content, reasoning_content, tool_calls}:
// thinking blocks are the past reasoning, and the encoder decides whether they render (kept on
// every turn when tools are present, dropped before the last user turn otherwise -- exactly as
// for an OpenAI client that sends reasoning_content back).
//
// Errors thrown as std::invalid_argument are the client's fault (400 invalid_request_error).

struct AnthropicRequest {
    ChatRequest chat;            // what /v1/chat/completions would have built
    bool prefill = false;        // last message is an assistant turn to continue (rendered without EOS)
};

inline json anthropic_error(const std::string& type, const std::string& message) {
    return json{{"type", "error"}, {"error", json{{"type", type}, {"message", message}}}};
}

// One SSE event: Anthropic names every event, and the data repeats the name as `type`. Lossy dump
// for the same reason as sse_chunk: deltas carry model text that need not be valid UTF-8.
inline std::string anthropic_sse(const char* event, const json& data) {
    return std::string("event: ") + event + "\ndata: " +
           data.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n";
}

inline std::string anthropic_text_of(const json& c, const char* sep) {
    if (c.is_string()) return c.get<std::string>();
    std::string out; bool first = true;
    if (c.is_array())
        for (const auto& b : c)
            if (b.is_object() && b.value("type", "") == "text") {
                if (!first) out += sep;
                out += b.value("text", ""); first = false;
            }
    return out;
}

// A user content block in the encoder's terms. text/tool_result/image already are; an image on a
// server without a vision tower becomes a note rather than failing the whole conversation, since an
// agent that once read an image file would otherwise get a 400 on every later turn.
inline json anthropic_user_block(const json& b, bool vision) {
    if (!b.is_object()) return b;
    const std::string t = b.value("type", "");
    if (t == "text") return json{{"type", "text"}, {"text", b.value("text", "")}};
    if (t == "image") {
        if (vision) return json{{"type", "image"}, {"source", b.contains("source") ? b["source"] : json()}};
        return json{{"type", "text"}, {"text", "[image omitted: this server has no vision tower]"}};
    }
    if (t == "tool_result") {
        json c = b.contains("content") ? b["content"] : json("");
        if (c.is_array()) { json a = json::array(); for (const auto& x : c) a.push_back(anthropic_user_block(x, vision)); c = a; }
        else if (!c.is_string()) c = "";
        // the chat format has no error flag on a tool result; say it in the text the model reads
        if (b.contains("is_error") && b["is_error"].is_boolean() && b["is_error"].get<bool>()) {
            if (c.is_string()) c = "Error: " + c.get<std::string>();
            else c.insert(c.begin(), json{{"type", "text"}, {"text", "Error:"}});
        }
        return json{{"type", "tool_result"}, {"tool_use_id", b.value("tool_use_id", "")}, {"content", c}};
    }
    return b;   // document, search_result, ...: the encoder renders "[Unsupported <type>]"
}

inline json anthropic_assistant_message(const json& m) {
    json o = json::object();
    o["role"] = "assistant";
    const json& c = m.contains("content") ? m["content"] : json("");
    if (c.is_string()) { o["content"] = c; return o; }
    std::string text, reasoning;
    json calls = json::array();
    if (c.is_array())
        for (const auto& b : c) {
            const std::string t = b.is_object() ? b.value("type", "") : "";
            if (t == "text") text += b.value("text", "");
            else if (t == "thinking") reasoning += b.value("thinking", "");
            else if (t == "tool_use") {
                json fn = json::object();
                fn["name"] = b.value("name", "");
                fn["arguments"] = b.contains("input") && b["input"].is_object() ? b["input"] : json::object();
                calls.push_back(json{{"id", b.value("id", "")}, {"type", "function"}, {"function", fn}});
            }   // redacted_thinking and server-tool blocks carry nothing this model can read
        }
    o["content"] = text;
    if (!reasoning.empty()) o["reasoning_content"] = reasoning;
    if (!calls.empty()) o["tool_calls"] = calls;
    return o;
}

// `vision`: the engine has a vision tower. `require_max_tokens`: /v1/messages (count_tokens has none).
inline AnthropicRequest parse_anthropic_request(const json& b, bool vision, bool require_max_tokens) {
    if (!b.is_object()) throw std::invalid_argument("request body must be a JSON object");
    if (!b.contains("messages") || !b["messages"].is_array() || b["messages"].empty())
        throw std::invalid_argument("messages: a non-empty array is required");
    if (require_max_tokens && !(b.contains("max_tokens") && b["max_tokens"].is_number_integer()))
        throw std::invalid_argument("max_tokens: Field required");

    json ob = json::object();
    if (b.contains("model") && b["model"].is_string()) ob["model"] = b["model"];
    json msgs = json::array();
    if (b.contains("system")) {
        const std::string s = anthropic_text_of(b["system"], "\n\n");
        if (!s.empty()) msgs.push_back(json{{"role", "system"}, {"content", s}});
    }
    for (const auto& m : b["messages"]) {
        const std::string role = m.is_object() ? m.value("role", "") : "";
        if (role == "assistant") { msgs.push_back(anthropic_assistant_message(m)); continue; }
        if (role != "user") throw std::invalid_argument("messages: role must be 'user' or 'assistant'");
        const json& c = m.contains("content") ? m["content"] : json("");
        if (c.is_string()) { msgs.push_back(json{{"role", "user"}, {"content", c}}); continue; }
        if (!c.is_array()) throw std::invalid_argument("messages: content must be a string or an array of blocks");
        json blocks = json::array();
        for (const auto& x : c) blocks.push_back(anthropic_user_block(x, vision));
        msgs.push_back(json{{"role", "user"}, {"content", blocks}});
    }

    // tool_choice: auto (default) | any | tool | none. There is no forcing in the chat format, so
    // `none` withholds the schemas and any/tool add a closing system instruction -- a mid-conversation
    // system message is the encoder's own way to open an assistant turn after an instruction.
    std::string choice = "auto", forced;
    if (b.contains("tool_choice") && b["tool_choice"].is_object()) {
        choice = b["tool_choice"].value("type", "auto");
        forced = b["tool_choice"].value("name", "");
    }
    json tools = json::array();
    if (b.contains("tools") && b["tools"].is_array() && choice != "none")
        for (const auto& t : b["tools"]) {
            // server tools (web_search_..., bash_..., text_editor_...) have no input_schema: nothing to render
            if (!t.is_object() || !t.contains("input_schema")) continue;
            json fn = json::object();
            fn["name"] = t.value("name", "");
            if (t.contains("description") && t["description"].is_string()) fn["description"] = t["description"];
            fn["parameters"] = t["input_schema"];
            tools.push_back(json{{"type", "function"}, {"function", fn}});
        }
    if (!tools.empty()) ob["tools"] = tools;

    AnthropicRequest ar;
    if (msgs.back().value("role", "") == "assistant") { msgs.back()["wo_eos"] = true; ar.prefill = true; }
    else if (!tools.empty() && (choice == "any" || choice == "tool"))
        msgs.push_back(json{{"role", "system"}, {"content", choice == "tool" && !forced.empty()
            ? "You must call the `" + forced + "` tool in your response."
            : std::string("You must call at least one of the available tools in your response.")}});
    ob["messages"] = msgs;

    // thinking {type: enabled|adaptive, budget_tokens} -> thinking mode; absent or disabled -> chat
    // mode (Anthropic's default is no thinking). The chat format cannot cap reasoning at a token
    // count, so budget_tokens only steers reasoning_effort: a small budget asks for low effort.
    // output_config.effort (low/medium/high/max) maps onto the V4.1 levels directly.
    std::string tt = "disabled";
    if (b.contains("thinking") && b["thinking"].is_object()) tt = b["thinking"].value("type", "disabled");
    ob["thinking_mode"] = (tt == "enabled" || tt == "adaptive") ? "thinking" : "chat";
    if (tt == "enabled" && b["thinking"].contains("budget_tokens") && b["thinking"]["budget_tokens"].is_number() &&
        b["thinking"]["budget_tokens"].get<double>() <= 4096)
        ob["reasoning_effort"] = "low";
    if (b.contains("output_config") && b["output_config"].is_object() && b["output_config"].contains("effort"))
        ob["reasoning_effort"] = b["output_config"]["effort"];      // "medium" -> default, as for OpenAI
    // local extensions, same spelling as /v1/chat/completions
    if (b.contains("thinking_mode"))    ob["thinking_mode"] = b["thinking_mode"];
    if (b.contains("reasoning_effort")) ob["reasoning_effort"] = b["reasoning_effort"];

    for (const char* k : {"temperature", "top_p", "max_tokens", "seed"}) if (b.contains(k)) ob[k] = b[k];
    if (b.contains("stop_sequences")) ob["stop"] = b["stop_sequences"];
    if (b.contains("stream")) ob["stream"] = b["stream"];
    // top_k: the engine samples with temperature + top_p only; accepted and ignored.

    ar.chat = parse_chat_request(ob);
    return ar;
}

// Parsed DSML arguments -> the tool_use `input` object. The parser emits non-string values as the
// model wrote them, so a malformed value leaves the whole string unparseable; hand it back under
// "arguments" (encode_arguments_to_dsml's own fallback key) and let the client's validator report it.
inline json anthropic_tool_input(const json& args) {
    if (args.is_object()) return args;
    if (args.is_string()) {
        try { json v = json::parse(args.get<std::string>()); if (v.is_object()) return v; } catch (...) {}
    }
    return json{{"arguments", args}};
}

// tool_use blocks from a parsed completion; ids "toolu_<request id>_<i>" are unique per request.
inline json anthropic_tool_uses(const json& parsed, const std::string& id) {
    json out = json::array();
    if (!parsed.contains("tool_calls")) return out;
    int i = 0;
    for (const auto& tc : parsed["tool_calls"]) {
        const json& fn = tc["function"];
        std::string name = fn.value("name", "");
        if (tc.contains("namespace") && tc["namespace"].is_string()) name = tc["namespace"].get<std::string>() + "::" + name;
        out.push_back(json{{"type", "tool_use"}, {"id", "toolu_" + id + "_" + std::to_string(i++)}, {"name", name},
                           {"input", anthropic_tool_input(fn.contains("arguments") ? fn["arguments"] : json())}});
    }
    return out;
}

// Thinking blocks need a signature on the wire; there is nothing to sign locally, and a returned
// signature is ignored on the way back in.
inline constexpr const char* ANTHROPIC_SIGNATURE = "dsv41-local";

inline json anthropic_usage(int prompt_tokens, int cached_tokens, int output_tokens) {
    // Anthropic's input_tokens EXCLUDES cache reads (total = input + cache_read + cache_creation)
    return json{{"input_tokens", prompt_tokens - cached_tokens}, {"cache_creation_input_tokens", 0},
                {"cache_read_input_tokens", cached_tokens}, {"output_tokens", output_tokens}};
}

// stop_reason (gated in tests/gate_api.cpp): a stop string wins, then a calls block that CLOSED -- tool_use
// even when the model ran on past it to max_tokens -- then max_tokens, then tool_use for calls in an
// unclosed block, then end_turn.
inline std::string anthropic_stop_reason(const std::string& raw, const std::string& stop_hit, bool eos,
                                         int completion_tokens, int max_tokens, bool has_tc) {
    if (!stop_hit.empty()) return "stop_sequence";
    if (has_tc && dsv41enc::calls_block_closed(raw)) return "tool_use";
    if (!eos && completion_tokens >= max_tokens) return "max_tokens";
    return has_tc ? "tool_use" : "end_turn";
}

// Non-streaming response. `with_tools`: emit the parsed calls as tool_use blocks. The server passes true
// whenever calls were parsed -- even on a max_tokens / stop_sequence turn, where stop_reason says how the
// turn ended -- because the drifting REAP model can close a valid block and then run on to max_tokens.
inline json anthropic_message_response(const std::string& id, const std::string& model, const json& parsed,
                                       bool with_tools, const std::string& stop_reason, const json& stop_sequence,
                                       const json& usage) {
    json content = json::array();
    const std::string rc = parsed.value("reasoning_content", "");
    if (!rc.empty()) content.push_back(json{{"type", "thinking"}, {"thinking", rc}, {"signature", ANTHROPIC_SIGNATURE}});
    const std::string text = parsed.value("content", "");
    const json tools = with_tools ? anthropic_tool_uses(parsed, id) : json::array();
    // a bare `content[0].text` is what most clients read; keep one text block unless a tool call stands alone
    if (!text.empty() || tools.empty()) content.push_back(json{{"type", "text"}, {"text", text}});
    for (const auto& t : tools) content.push_back(t);
    return json{{"id", "msg_" + id}, {"type", "message"}, {"role", "assistant"}, {"model", model},
                {"content", content}, {"stop_reason", stop_reason}, {"stop_sequence", stop_sequence},
                {"usage", usage}};
}

} // namespace dsv4api
