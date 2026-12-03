//! Inkling 2 output routing over real HTTP (stream and non-stream) against a scripted native engine:
//! thinking text is reasoning_content, answer text is content, also when Inkling opens another
//! thinking message after its answer (explicit thinking_budget 0, or after answering once).
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};

// Test oracle only: native protocol on pipes; the token script is chosen by the first prompt token.
const FAKE: &str = r#"
import struct, sys
def emit(kind, payload):
    sys.stdout.buffer.write(struct.pack('<4sHHQ', b'SPLH', 9, kind, len(payload))+payload); sys.stdout.buffer.flush()
emit(0x100, struct.pack('<IIB',2,4096,0))
# ids: 2 message_model, 3 content_text, 4 content_thinking, 5 end_message, 6 answer, 7 more, 9 again
SCRIPTS = {10: [6,5,2,4,7,7,5],                 # after a thinking_budget 0 prefill: answer, then a new thinking message
           11: [2,4,7,5,2,3,6,5,2,4,9,5],        # thinks, answers, then thinks again
           12: [2,4,7,5,2,3,6,5],                # thinks, answers (no second thinking message)
           15: [6,5,2,4,7,5,2,3,6,5],            # after a thinking_budget 0 prefill: answer, think, answer again
           16: [6,5,2,13,14,5],                  # after a thinking_budget 0 prefill: answer, then a tool call
           17: [6,5,2,4,7,5,2,13,14,5],          # after a thinking_budget 0 prefill: answer, think, then a tool call
           18: [6,5,2,3,9,5],                    # after a thinking_budget 0 prefill: answer, then a second text message
           19: [2,4,7,5,2,4] + [7,9]*150 + [5,2,3,6,5]}  # thinks, then a second thinking message that loops, then answers
while True:
    h = sys.stdin.buffer.read(16)
    if not h: break
    _,_,kind,n = struct.unpack('<4sHHQ',h); p = sys.stdin.buffer.read(n)
    if kind != 1: continue
    count = struct.unpack_from('<I',p,30)[0]; prompt = struct.unpack_from('<%dI'%count,p,94)
    script = SCRIPTS[prompt[0]]
    emit(0x101, p[:8]+bytes(8))
    emit(0x102, p[:8]+struct.pack('<II',0,len(script))+struct.pack('<%dI'%len(script),*script))
    emit(0x104, p[:8]+bytes([0])+struct.pack('<II',count,len(script))+bytes(24)+struct.pack('<I',0))
"#;

struct Server { child: Child, port: u16, dir: PathBuf }
impl Drop for Server { fn drop(&mut self) { let _ = self.child.kill(); let _ = self.child.wait(); let _ = std::fs::remove_dir_all(&self.dir); } }
fn server() -> Server {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let dir = std::env::temp_dir().join(format!("justfit-inkling-reasoning-{}-{}", std::process::id(), NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)));
    let _ = std::fs::remove_dir_all(&dir); std::fs::create_dir(&dir).unwrap();
    let special = |id: u32, content: &str| json!({"id":id,"content":content,"single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true});
    let names = ["[UNK]","hello","<|message_model|>","<|content_text|>","<|content_thinking|>","<|end_message|>","answer","more","<|content_model_end_sampling|>","again","s10","s11","s12","<|content_invoke_tool_json|>","{\"name\":\"f\",\"args\":{\"x\":1}}","s13","s15","s17","s18","s19"];
    let vocab: serde_json::Map<String, Value> = names.iter().enumerate().map(|(i, n)| (n.to_string(), json!(i))).collect();
    let added: Vec<Value> = [2, 3, 4, 5, 8, 13].iter().map(|&i| special(i, names[i as usize])).collect();
    std::fs::write(dir.join("tokenizer.json"), json!({"version":"1.0","truncation":null,"padding":null,"added_tokens":added,
        "normalizer":null,"pre_tokenizer":{"type":"Whitespace"},"post_processor":null,"decoder":null,
        "model":{"type":"WordLevel","vocab":vocab,"unk_token":"[UNK]"}}).to_string()).unwrap();
    std::fs::write(dir.join("tokenizer_config.json"), json!({"justfit_family":"inkling","eos_token":"<|content_model_end_sampling|>"}).to_string()).unwrap();
    std::fs::write(dir.join("chat_template.jinja"), "{% for message in messages %}{{ message.content }} {% endfor %}{# <|content_model_end_sampling|> #}").unwrap();
    let config = json!({"tokenizer":dir,"model":"model","native":["/usr/bin/python3","-c",FAKE],"port":0,"webui":false});
    std::fs::write(dir.join("serve.json"), config.to_string()).unwrap();
    let mut child = Command::new(env!("CARGO_BIN_EXE_justfit-rs")).arg("serve").arg(dir.join("serve.json"))
        .stdout(Stdio::null()).stderr(Stdio::piped()).spawn().unwrap();
    // The ready line ({"rust_http_ready":true,"port":…}) is on stderr.
    let mut lines = BufReader::new(child.stderr.take().unwrap()).lines();
    let port = lines.by_ref().map_while(Result::ok).find_map(|l| serde_json::from_str::<Value>(&l).ok().and_then(|v| v["port"].as_u64())).expect("server ready line") as u16;
    std::thread::spawn(move || lines.for_each(drop));
    Server { child, port, dir }
}
fn post(port: u16, body: &Value) -> String { post_to(port, "/v1/chat/completions", body) }
fn post_to(port: u16, path: &str, body: &Value) -> String {
    let mut stream = std::net::TcpStream::connect(("127.0.0.1", port)).unwrap();
    stream.set_read_timeout(Some(std::time::Duration::from_secs(20))).unwrap();
    let body = body.to_string();
    write!(stream, "POST {path} HTTP/1.0\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}", body.len(), body, path = path).unwrap();
    let mut out = String::new(); let read = stream.read_to_string(&mut out); assert!(read.is_ok(), "no complete response: {read:?} {out:?}");
    out.split_once("\r\n\r\n").unwrap().1.to_string()
}
/// (content, reasoning) from a response, streamed (SSE deltas, chunked transfer) or not.
fn routed(port: u16, mut body: Value, stream: bool) -> (String, String) {
    body["stream"] = json!(stream);
    let text = post(port, &body);
    if !stream {
        let v: Value = serde_json::from_str(text.trim()).unwrap_or_else(|_| panic!("{text}"));
        let m = &v["choices"][0]["message"];
        return (m["content"].as_str().unwrap_or("").into(), m["reasoning_content"].as_str().unwrap_or("").into());
    }
    let (mut content, mut reasoning) = (String::new(), String::new());
    for line in text.lines().filter_map(|l| l.strip_prefix("data: ")) {
        if line == "[DONE]" { break }
        let v: Value = serde_json::from_str(line).unwrap();
        if let Some(d) = v["choices"].get(0).map(|c| &c["delta"]) {
            content.push_str(d["content"].as_str().unwrap_or(""));
            reasoning.push_str(d["reasoning_content"].as_str().unwrap_or(""));
        }
    }
    (content, reasoning)
}

#[test]
fn inkling_thinking_after_the_answer_stays_reasoning_in_stream_and_non_stream() {
    let s = server();
    let ask = |script: &str, extra: Value| { let mut b = json!({"model":"model","messages":[{"role":"user","content":script}],"max_tokens":64,"seed":0}); for (k, v) in extra.as_object().unwrap() { b[k] = v.clone(); } b };
    for stream in [false, true] {
        // Explicit thinking_budget 0: the answer, then a new thinking message the model opened (reasoning).
        let (content, reasoning) = routed(s.port, ask("s10", json!({"thinking_budget":0})), stream);
        assert_eq!(content.trim(), "answer", "stream={stream}");
        assert!(!content.contains("more") && reasoning.contains("more"), "stream={stream}: {content:?} / {reasoning:?}");
        // Thinks, answers, thinks again.
        let (content, reasoning) = routed(s.port, ask("s11", json!({})), stream);
        assert_eq!(content.trim(), "answer", "stream={stream}");
        assert!(reasoning.contains("more") && reasoning.contains("again") && !content.contains("again"), "stream={stream}: {content:?} / {reasoning:?}");
        // No second thinking message: unchanged routing.
        let (content, reasoning) = routed(s.port, ask("s12", json!({})), stream);
        assert_eq!((content.trim(), reasoning.trim()), ("answer", "more"), "stream={stream}");
    }
}

fn sse(text: &str) -> Vec<Value> { text.lines().filter_map(|l| l.strip_prefix("data: ")).filter(|l| *l != "[DONE]").map(|l| serde_json::from_str(l).unwrap()).collect() }
fn trimmed(v: Vec<(&'static str, String)>) -> Vec<(&'static str, String)> { v.into_iter().map(|(k, t)| (k, t.trim().to_string())).collect() }

/// Open WebUI's Instant request: Chat Completions, streamed with usage, thinking_budget 0, Open WebUI tools and history.
#[test]
fn open_webui_instant_shape_streams_only_the_answer_as_content() {
    let s = server();
    let tools = json!([{"type":"function","function":{"name":"render_ui","description":"Show the answer as cards.","parameters":{"type":"object","properties":{"code":{"type":"string"}},"required":["code"]}}}]);
    let body = json!({"model":"model","stream":true,"stream_options":{"include_usage":true},"thinking_budget":0,"temperature":1,"top_p":1,
        "tools":tools,"messages":[{"role":"system","content":"s10 hello"},{"role":"user","content":"hello"},{"role":"assistant","content":"hello"},{"role":"user","content":"hello"}]});
    let text = post(s.port, &body);
    assert!(text.trim_end().ends_with("data: [DONE]"), "{text}");
    let chunks = sse(&text);
    let delta = |k: &str| chunks.iter().filter_map(|c| c["choices"].get(0)).filter_map(|c| c["delta"][k].as_str()).collect::<String>();
    assert_eq!(delta("content").trim(), "answer", "{text}");
    assert!(delta("reasoning_content").trim().is_empty() || delta("reasoning_content").trim() == "more more", "{text}");
    assert!(chunks.iter().all(|c| c["choices"].get(0).map_or(true, |c| c["delta"]["tool_calls"].is_null())));
    let usage = chunks.iter().rev().find(|c| c["usage"].is_object()).expect("usage chunk");
    assert_eq!(usage["usage"]["completion_tokens"], 7);
    assert_eq!(usage["usage"]["prompt_tokens"].as_u64().unwrap() + 7, usage["usage"]["total_tokens"].as_u64().unwrap());
}

/// Responses and Anthropic Messages keep thinking, answer, thinking as separate items/blocks in order; Ollama has one
/// `thinking` field per message, which takes all thinking text (the answer stays in `content`).
#[test]
fn every_api_keeps_thinking_after_the_answer_out_of_the_answer() {
    let s = server();
    let want = vec![("reasoning", "more".to_string()), ("text", "answer".to_string()), ("reasoning", "again".to_string())];
    let want_single = vec![("reasoning", "more".to_string()), ("text", "answer".to_string())];
    for (script, expected) in [("s11", &want), ("s12", &want_single)] {
        // Responses, non-stream: output items.
        let v: Value = serde_json::from_str(post_to(s.port, "/v1/responses", &json!({"model":"model","input":script,"max_output_tokens":64})).trim()).unwrap();
        let items: Vec<_> = v["output"].as_array().unwrap().iter().map(|i| if i["type"] == "reasoning" { ("reasoning", i["summary"][0]["text"].as_str().unwrap().to_string()) } else { ("text", i["content"][0]["text"].as_str().unwrap().to_string()) }).collect();
        assert_eq!(&trimmed(items), expected, "responses {script}");
        // Responses, stream: completed items in order.
        let text = post_to(s.port, "/v1/responses", &json!({"model":"model","input":script,"max_output_tokens":64,"stream":true}));
        let items: Vec<_> = sse(&text).into_iter().filter(|e| e["type"] == "response.output_item.done").map(|e| { let i = &e["item"]; if i["type"] == "reasoning" { ("reasoning", i["summary"][0]["text"].as_str().unwrap().to_string()) } else { ("text", i["content"][0]["text"].as_str().unwrap().to_string()) } }).collect();
        assert_eq!(&trimmed(items), expected, "responses stream {script}");
        // Anthropic Messages, non-stream: content blocks.
        let body = json!({"model":"model","max_tokens":64,"messages":[{"role":"user","content":script}]});
        let v: Value = serde_json::from_str(post_to(s.port, "/v1/messages", &body).trim()).unwrap();
        let blocks: Vec<_> = v["content"].as_array().unwrap().iter().map(|b| if b["type"] == "thinking" { ("reasoning", b["thinking"].as_str().unwrap().to_string()) } else { ("text", b["text"].as_str().unwrap().to_string()) }).collect();
        assert_eq!(&trimmed(blocks), expected, "messages {script}");
        // Anthropic Messages, stream: blocks rebuilt from start/delta events.
        let mut stream_body = body.clone(); stream_body["stream"] = json!(true);
        let mut blocks: Vec<(&'static str, String)> = vec![];
        for e in sse(&post_to(s.port, "/v1/messages", &stream_body)) {
            match e["type"].as_str() {
                Some("content_block_start") => blocks.push((if e["content_block"]["type"] == "thinking" { "reasoning" } else { "text" }, String::new())),
                Some("content_block_delta") => { let d = &e["delta"]; blocks.last_mut().unwrap().1.push_str(d["thinking"].as_str().or(d["text"].as_str()).unwrap_or("")); }
                _ => {}
            }
        }
        assert_eq!(&trimmed(blocks), expected, "messages stream {script}");
        // Ollama /api/chat: thinking vs content, non-stream and NDJSON stream.
        let thinking_all = expected.iter().filter(|(k, _)| *k == "reasoning").map(|(_, t)| t.as_str()).collect::<Vec<_>>().join(" ");
        for stream in [false, true] {
            let text = post_to(s.port, "/api/chat", &json!({"model":"model","messages":[{"role":"user","content":script}],"stream":stream,"options":{"num_predict":64}}));
            let lines: Vec<Value> = text.lines().filter(|l| l.starts_with('{')).map(|l| serde_json::from_str(l).unwrap()).collect();
            let field = |k: &str| lines.iter().filter_map(|l| l["message"][k].as_str()).collect::<String>();
            assert_eq!(field("content").trim(), "answer", "ollama stream={stream} {script}");
            assert_eq!(field("thinking").split_whitespace().collect::<Vec<_>>().join(" "), thinking_all, "ollama stream={stream} {script}");
            assert_eq!(lines.last().unwrap()["done"], true);
        }
    }
}

/// Explicit thinking_budget 0 on Inkling: when the model starts a second answer, the turn ends there; the thinking
/// before it stays reasoning; a tool call after the answer (with or without thinking first) is not affected.
#[test]
fn thinking_budget_zero_ends_the_turn_at_a_second_answer() {
    let s = server();
    for stream in [false, true] {
        let body = json!({"model":"model","messages":[{"role":"user","content":"s13"}],"max_tokens":64,"thinking_budget":0,"stream":stream});
        let text = post(s.port, &body);
        let (content, reasoning, finish) = if stream {
            let chunks = sse(&text);
            let d = |k: &str| chunks.iter().filter_map(|c| c["choices"].get(0)).filter_map(|c| c["delta"][k].as_str()).collect::<String>();
            let finish = chunks.iter().filter_map(|c| c["choices"].get(0)).filter_map(|c| c["finish_reason"].as_str()).last().unwrap_or("").to_string();
            (d("content"), d("reasoning_content"), finish)
        } else {
            let v: Value = serde_json::from_str(text.trim()).unwrap();
            let m = &v["choices"][0]["message"];
            (m["content"].as_str().unwrap_or("").into(), m["reasoning_content"].as_str().unwrap_or("").into(), v["choices"][0]["finish_reason"].as_str().unwrap().into())
        };
        assert_eq!((content.trim(), reasoning.trim(), finish.as_str()), ("answer", "more", "stop"), "stream={stream}: {text}");
    }
}
/// Explicit thinking_budget 0: a second text message that follows the answer directly (no thinking in between) is a
/// continuation the user asked for ("answer, then a follow-up"); measured on M4 (2.8.1 tb0 probe) none of these were
/// repeats, and in one the first message was leaked reasoning and the second the real answer. It is kept as content.
#[test]
fn thinking_budget_zero_keeps_a_second_text_message_without_thinking() {
    let s = server();
    for stream in [false, true] {
        let body = json!({"model":"model","messages":[{"role":"user","content":"s18"}],"max_tokens":64,"thinking_budget":0,"stream":stream});
        let text = post(s.port, &body);
        let (content, reasoning, finish) = if stream {
            let chunks = sse(&text);
            let d = |k: &str| chunks.iter().filter_map(|c| c["choices"].get(0)).filter_map(|c| c["delta"][k].as_str()).collect::<String>();
            let finish = chunks.iter().filter_map(|c| c["choices"].get(0)).filter_map(|c| c["finish_reason"].as_str()).last().unwrap_or("").to_string();
            (d("content"), d("reasoning_content"), finish)
        } else {
            let v: Value = serde_json::from_str(text.trim()).unwrap();
            let m = &v["choices"][0]["message"];
            (m["content"].as_str().unwrap_or("").into(), m["reasoning_content"].as_str().unwrap_or("").into(), v["choices"][0]["finish_reason"].as_str().unwrap().into())
        };
        // The two messages read as two paragraphs, not "answeragain".
        assert!(content.contains("answer\n\n") && content.trim_end().ends_with("again"), "stream={stream}: {content:?}");
        assert_eq!((reasoning.trim(), finish.as_str()), ("", "stop"), "stream={stream}: {text}");
    }
}
/// 2.8.1 loop detection, second stage: the engine watches the first thinking message (and closes it on a loop); a
/// later thinking message is watched here, from a fresh window, and a loop in it ends the turn: finish_reason length,
/// usage.loop_detected. A later thinking message that does not loop is untouched (script 11 above).
#[test]
fn a_looping_second_thinking_message_ends_with_length_and_loop_detected() {
    let s = server();
    for stream in [false, true] {
        let mut body = json!({"model":"model","messages":[{"role":"user","content":"s19"}],"max_tokens":512,"stream":stream});
        if stream { body["stream_options"] = json!({"include_usage":true}); }
        let text = post(s.port, &body);
        let (content, reasoning, finish, usage) = if stream {
            let chunks = sse(&text);
            let d = |k: &str| chunks.iter().filter_map(|c| c["choices"].get(0)).filter_map(|c| c["delta"][k].as_str()).collect::<String>();
            let finish = chunks.iter().filter_map(|c| c["choices"].get(0)).filter_map(|c| c["finish_reason"].as_str()).last().unwrap_or("").to_string();
            let usage = chunks.iter().find_map(|c| c.get("usage").cloned()).unwrap_or(Value::Null);
            (d("content"), d("reasoning_content"), finish, usage)
        } else {
            let v: Value = serde_json::from_str(text.trim()).unwrap();
            let m = &v["choices"][0]["message"];
            (m["content"].as_str().unwrap_or("").into(), m["reasoning_content"].as_str().unwrap_or("").into(),
             v["choices"][0]["finish_reason"].as_str().unwrap().into(), v["usage"].clone())
        };
        assert_eq!(finish, "length", "stream={stream}: {text}");
        assert_eq!(usage["loop_detected"], true, "stream={stream}: {usage}");
        assert!(content.trim().is_empty() && reasoning.contains("more") && reasoning.contains("again"), "stream={stream}: {content:?}");
        assert!(usage["completion_tokens"].as_u64().unwrap() < 300, "cut inside the loop: {usage}");
    }
}
#[test]
fn thinking_budget_zero_keeps_a_tool_call_after_the_answer() {
    let s = server();
    let tools = json!([{"type":"function","function":{"name":"f","description":"f","parameters":{"type":"object","properties":{"x":{"type":"integer"}}}}}]);
    let v: Value = serde_json::from_str(post(s.port, &json!({"model":"model","messages":[{"role":"user","content":"s15"}],"max_tokens":64,"thinking_budget":0,"tools":tools})).trim()).unwrap();
    let m = &v["choices"][0]["message"];
    assert_eq!(m["content"].as_str().unwrap_or("").trim(), "answer", "{v}");
    assert_eq!(m["tool_calls"][0]["function"]["name"], "f", "{v}");
    assert_eq!(serde_json::from_str::<Value>(m["tool_calls"][0]["function"]["arguments"].as_str().unwrap()).unwrap(), json!({"x":1}));
    assert_eq!(v["choices"][0]["finish_reason"], "tool_calls");
}
#[test]
fn thinking_budget_zero_keeps_a_tool_call_after_thinking() {
    let s = server();
    let tools = json!([{"type":"function","function":{"name":"f","description":"f","parameters":{"type":"object","properties":{"x":{"type":"integer"}}}}}]);
    for stream in [false, true] {
        let text = post(s.port, &json!({"model":"model","messages":[{"role":"user","content":"s17"}],"max_tokens":64,"thinking_budget":0,"tools":tools,"stream":stream}));
        let (content, reasoning, name, args, finish) = if stream {
            let chunks = sse(&text);
            let d = |k: &str| chunks.iter().filter_map(|c| c["choices"].get(0)).filter_map(|c| c["delta"][k].as_str()).collect::<String>();
            let calls: Vec<&Value> = chunks.iter().filter_map(|c| c["choices"].get(0)).filter_map(|c| c["delta"]["tool_calls"].as_array()).flatten().collect();
            let name = calls.iter().filter_map(|c| c["function"]["name"].as_str()).collect::<String>();
            let args = calls.iter().filter_map(|c| c["function"]["arguments"].as_str()).collect::<String>();
            let finish = chunks.iter().filter_map(|c| c["choices"].get(0)).filter_map(|c| c["finish_reason"].as_str()).last().unwrap_or("").to_string();
            (d("content"), d("reasoning_content"), name, args, finish)
        } else {
            let v: Value = serde_json::from_str(text.trim()).unwrap();
            let m = &v["choices"][0]["message"];
            (m["content"].as_str().unwrap_or("").into(), m["reasoning_content"].as_str().unwrap_or("").into(),
             m["tool_calls"][0]["function"]["name"].as_str().unwrap_or("").into(), m["tool_calls"][0]["function"]["arguments"].as_str().unwrap_or("").into(),
             v["choices"][0]["finish_reason"].as_str().unwrap_or("").into())
        };
        assert_eq!((content.trim(), reasoning.trim(), name.as_str(), finish.as_str()), ("answer", "more", "f", "tool_calls"), "stream={stream}: {text}");
        assert_eq!(serde_json::from_str::<Value>(&args).unwrap(), json!({"x":1}), "stream={stream}");
    }
}
