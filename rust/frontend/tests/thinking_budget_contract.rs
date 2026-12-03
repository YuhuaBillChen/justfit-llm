use justfit_rust_frontend::Frontend;
use serde_json::json;
use std::path::PathBuf;

// An Inkling-shaped template (open generation: no assistant prefix) over a word-level vocabulary.
struct Fixture(PathBuf);
impl Fixture {
    fn new() -> Self {
        let p = std::env::temp_dir().join(format!("justfit-thinking-budget-{}", std::process::id()));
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
fn tokens(payload: &[u8]) -> Vec<u32> { payload[94..].chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect() }

#[test]
fn inkling_thinking_budget_unset_zero_and_positive() {
    let fixture = Fixture::new();
    let front = Frontend::load(&fixture.0, "model".into(), 1024).unwrap();
    let body = |budget: Option<u64>| {
        let mut b = json!({"messages":[{"role":"user","content":"hello hello"}],"max_tokens":64,"seed":0});
        if let Some(n) = budget { b["thinking_budget"] = json!(n); }
        b
    };
    // Unset: the prompt alone, thinking open, no budget; 2.8.1: loop detection (default on) carries the close token.
    let unset = front.generation(&body(None), 1, false).unwrap();
    assert!(unset.thinking);
    assert_eq!(tokens(&unset.frame.payload), vec![1, 1]);
    assert_eq!((u32_at(&unset.frame.payload, 86), u32_at(&unset.frame.payload, 90)), (0, 5));
    assert_ne!(flags(&unset.frame.payload) & LOOP_DETECT, 0);
    // null is the same as unset, byte for byte.
    let mut null = body(None); null["thinking_budget"] = json!(null);
    assert_eq!(front.generation(&null, 1, false).unwrap().frame.payload, unset.frame.payload);
    // Explicit 0: the answer message is opened, thinking closed, still no budget (0,0).
    let zero = front.generation(&body(Some(0)), 1, false).unwrap();
    assert!(!zero.thinking);
    assert_eq!(tokens(&zero.frame.payload), vec![1, 1, 2, 3]);
    assert_eq!((u32_at(&zero.frame.payload, 86), u32_at(&zero.frame.payload, 90)), (0, 0));
    assert_eq!(flags(&zero.frame.payload) & LOOP_DETECT, 0); // no thinking, nothing to watch
    // Positive: prompt unchanged, budget with <|end_message|> as the forced close.
    let positive = front.generation(&body(Some(8)), 1, false).unwrap();
    assert!(positive.thinking);
    assert_eq!(tokens(&positive.frame.payload), vec![1, 1]);
    assert_eq!((u32_at(&positive.frame.payload, 86), u32_at(&positive.frame.payload, 90)), (8, 5));
    assert_ne!(flags(&positive.frame.payload) & LOOP_DETECT, 0);
    // Raw completions never prefill.
    let raw = front.generation(&json!({"prompt":"hello","max_tokens":4,"thinking_budget":0,"seed":0}), 1, true).unwrap();
    assert_eq!(tokens(&raw.frame.payload), vec![1]);
    assert_eq!(flags(&raw.frame.payload) & LOOP_DETECT, 0);
}
