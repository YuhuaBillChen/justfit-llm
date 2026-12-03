//! Pins the existing stream heartbeat while a prompt is being prefilled: before the native Start the frontend writes
//! the SSE comment `: justfit-keepalive`, after it an empty-delta chunk, each at most ~2 s apart, so proxies and
//! clients that time out on silent connections keep seeing bytes. (2.8.1: no new heartbeat; this only guards the one
//! 2.8.0 ships.)
use justfit_rust_frontend::http::{serve, Config};
use serde_json::json;
use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::time::{Duration, Instant};

// Test oracle only: speaks native protocol on pipes. A generation waits 3 s before Start (queueing / admission) and
// 5 s after it (a long prefill), then ends with no tokens.
const FAKE: &str = r#"
import json, struct, sys, time
def emit(kind, payload):
    sys.stdout.buffer.write(struct.pack('<4sHHQ', b'SPLH', 9, kind, len(payload))+payload)
    sys.stdout.buffer.flush()
emit(0x100, struct.pack('<IIB',1,4096,0))
status={"schema_version":6,"ready":True}
while True:
    h=sys.stdin.buffer.read(16)
    if not h: break
    _,_,kind,n=struct.unpack('<4sHHQ',h)
    p=sys.stdin.buffer.read(n)
    if kind in (4,5): emit(0x107,p[:8]+json.dumps(status).encode())
    elif kind==1:
        time.sleep(3); emit(0x101,p[:8]+bytes(8))
        time.sleep(5); emit(0x104,p[:8]+bytes(37))
"#;

fn fixture() -> PathBuf {
    let dir = std::env::temp_dir().join(format!("justfit-heartbeat-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir(&dir).unwrap();
    std::fs::write(dir.join("tokenizer.json"), r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":{"type":"Whitespace"},"post_processor":null,"decoder":null,"model":{"type":"WordLevel","vocab":{"[UNK]":0,"hello":1},"unk_token":"[UNK]"}}"#).unwrap();
    std::fs::write(dir.join("chat_template.jinja"), "{% for message in messages %}{{ message.content }}{% endfor %}{% if add_generation_prompt %} hello{% endif %}").unwrap();
    // A non-Qwen family only needs its EOS in the vocabulary (tokenizer_startup::validate).
    std::fs::write(dir.join("tokenizer_config.json"), r#"{"justfit_family":"test","eos_token":"hello"}"#).unwrap();
    dir
}

#[tokio::test(flavor = "multi_thread")]
async fn prefill_keeps_the_stream_alive_with_a_heartbeat_at_most_two_seconds_apart() {
    let dir = fixture();
    let port = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
    let config: Config = serde_json::from_value(json!({
        "model": "model", "tokenizer": dir, "port": port,
        "native": ["/usr/bin/python3", "-c", FAKE],
    })).unwrap();
    let server = tokio::spawn(async move { serve(config).await.map_err(|e| e.to_string()) });
    let healthy = |port: u16| {
        let Ok(mut probe) = TcpStream::connect(("127.0.0.1", port)) else { return false };
        let mut first = String::new();
        write!(probe, "GET /health HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n").is_ok()
            && BufReader::new(probe).read_line(&mut first).is_ok() && first.contains(" 200 ")
    };
    let deadline = Instant::now() + Duration::from_secs(30);
    while !tokio::task::spawn_blocking(move || healthy(port)).await.unwrap() {
        if server.is_finished() { panic!("serve ended before it was healthy: {:?}", server.await); }
        assert!(Instant::now() < deadline, "server did not become healthy");
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    let (lines, raw) = tokio::task::spawn_blocking(move || {
        let mut stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
        let body = json!({"model":"model","messages":[{"role":"user","content":"hello"}],"stream":true,"max_tokens":4}).to_string();
        write!(stream, "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}", body.len(), body).unwrap();
        stream.set_read_timeout(Some(Duration::from_secs(20))).unwrap();
        let started = Instant::now();
        let (mut lines, mut raw) = (Vec::new(), Vec::new());
        for line in BufReader::new(stream).lines() {
            let Ok(line) = line else { break };
            raw.push(line.clone());
            if line.starts_with(':') || line.starts_with("data:") { lines.push((started.elapsed(), line)); }
        }
        (lines, raw)
    }).await.unwrap();
    server.abort();
    let _ = std::fs::remove_dir_all(&dir);
    let text = |l: &(Duration, String)| l.1.clone();
    let start = lines.iter().position(|l| l.1.contains("\"role\":\"assistant\"")).unwrap_or_else(|| panic!("no Start chunk: {raw:?}"));
    assert!(lines[..start].iter().any(|l| l.1 == ": justfit-keepalive"), "no keepalive comment before Start: {:?}", lines.iter().map(text).collect::<Vec<_>>());
    let empty = lines[start + 1..].iter().filter(|l| l.1.contains("\"delta\":{}") && l.1.contains("\"finish_reason\":null")).count();
    assert!(empty >= 2, "fewer than two empty-delta heartbeats during the 5 s prefill: {:?}", lines.iter().map(text).collect::<Vec<_>>());
    assert_eq!(lines.last().map(text).as_deref(), Some("data: [DONE]"));
    let gaps: Vec<f64> = std::iter::once(lines[0].0.as_secs_f64()).chain(lines.windows(2).map(|w| (w[1].0 - w[0].0).as_secs_f64())).collect();
    assert!(gaps.iter().all(|g| *g < 3.0), "a silent gap of 3 s or more: {gaps:?}");
}
