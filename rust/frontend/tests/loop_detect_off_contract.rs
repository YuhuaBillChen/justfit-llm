use justfit_rust_frontend::Frontend;
use serde_json::json;
use std::path::PathBuf;

// An Inkling-shaped template (open generation: no assistant prefix) over a word-level vocabulary.
struct Fixture(PathBuf);
impl Fixture {
    fn new() -> Self {
        let p = std::env::temp_dir().join(format!("justfit-loop-off-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir(&p).unwrap();
        let special = |id: u32, content: &str| json!({"id":id,"content":content,"single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true});
        let tokenizer = json!({"version":"1.0","truncation":null,"padding":null,
            "added_tokens":[special(2,"<|message_model|>"),special(3,"<|content_text|>"),special(4,"<|content_thinking|>"),special(5,"<|end_message|>")],
            "normalizer":null,"pre_tokenizer":{"type":"Whitespace"},"post_processor":null,"decoder":null,
            "model":{"type":"WordLevel","vocab":{"[UNK]":0,"hello":1,"<|message_model|>":2,"<|content_text|>":3,"<|content_thinking|>":4,"<|end_message|>":5},"unk_token":"[UNK]"}});
        std::fs::write(p.join("tokenizer.json"), tokenizer.to_string()).unwrap();
        std::fs::write(p.join("chat_template.jinja"), "{% for message in messages %}{{ message.content }} {% endfor %}{# <|content_model_end_sampling|> #}").unwrap();
        Self(p)
    }
}
impl Drop for Fixture { fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.0); } }

fn u32_at(payload: &[u8], offset: usize) -> u32 { u32::from_le_bytes(payload[offset..offset + 4].try_into().unwrap()) }
fn flags(payload: &[u8]) -> u32 { u32_at(payload, 82) }
const LOOP_DETECT: u32 = 1 << 4;

/// JUSTFIT_LOOP_DETECT=0 turns 2.8.1 thinking-loop detection off: the request frame is 2.8.0's (no flag, no close
/// token without a budget). Its own test binary: the variable is process-wide.
#[test]
fn loop_detection_off_restores_the_2_8_0_frame() {
    std::env::set_var("JUSTFIT_LOOP_DETECT", "0");
    let fixture = Fixture::new();
    let front = Frontend::load(&fixture.0, "model".into(), 1024).unwrap();
    let mut b = json!({"messages":[{"role":"user","content":"hello hello"}],"max_tokens":64,"seed":0});
    let unset = front.generation(&b, 1, false).unwrap();
    assert!(unset.thinking);
    assert_eq!((u32_at(&unset.frame.payload, 86), u32_at(&unset.frame.payload, 90)), (0, 0));
    assert_eq!(flags(&unset.frame.payload) & LOOP_DETECT, 0);
    b["thinking_budget"] = json!(8);
    let positive = front.generation(&b, 1, false).unwrap();
    assert_eq!((u32_at(&positive.frame.payload, 86), u32_at(&positive.frame.payload, 90)), (8, 5));
    assert_eq!(flags(&positive.frame.payload) & LOOP_DETECT, 0);
}
