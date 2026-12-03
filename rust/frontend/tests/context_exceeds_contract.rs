use justfit_rust_frontend::engine::Engine;
use justfit_native_client_prototype::{text_request, START};
use std::time::Duration;

// Test oracle only: speaks native protocol on pipes; no HTTP, models or GPU.
// argv[1] = the native error code a lone request ends with after Start: the
// engine's "this request alone does not fit" outcomes.
const FAKE: &str = r#"
import struct, sys
def emit(kind, payload):
    sys.stdout.buffer.write(struct.pack('<4sHHQ', b'SPLH', 9, kind, len(payload))+payload)
    sys.stdout.buffer.flush()
emit(0x100, struct.pack('<IIB',1,262144,0))
code=sys.argv[1].encode()
message=b"the prompt does not fit in the memory this Mac has available: stopped after processing 4,096 of 10,000 prompt tokens"
while True:
    h=sys.stdin.buffer.read(16)
    if not h: break
    _,_,kind,n=struct.unpack('<4sHHQ',h)
    p=sys.stdin.buffer.read(n)
    if kind==1:
        emit(0x101,p[:8]+bytes(8))
        emit(0x105,bytes([1,0])+p[:8]+struct.pack('<II',len(code),len(message))+code+message)
"#;

async fn lone_request_error(code: &str) -> justfit_rust_frontend::ApiError {
    let command = vec!["/usr/bin/python3".into(), "-c".into(), FAKE.into(), code.into()];
    let engine = Engine::spawn(&command, 8).unwrap();
    let pid = engine.owned_pid();
    let prompt = vec![17u32; 10_000];
    let mut ticket = engine.submit(text_request(1, &prompt, 16, 0, 0).unwrap()).unwrap();
    assert_eq!(ticket.next().await.unwrap().kind, START);
    let error = match tokio::time::timeout(Duration::from_secs(5), ticket.next()).await.unwrap() {
        Ok(frame) => {engine.shutdown(); panic!("expected an error, got frame {}", frame.kind)},
        Err(error) => error,
    };
    // Only this request failed: the engine is the same process and still serving.
    assert!(engine.healthy());
    assert_eq!(engine.owned_pid(), pid);
    engine.shutdown();
    error
}

#[tokio::test]
async fn lone_request_that_exceeds_memory_is_a_context_length_error() {
    let error = lone_request_error("context_exceeds_memory").await;
    assert_eq!((error.0, error.2.as_str()), (400, "context_length_exceeded"), "{}", error.1);
    assert!(error.1.contains("4,096 of 10,000 prompt tokens"), "{}", error.1);
    assert_eq!(error.body()["error"]["type"], "invalid_request_error");
}

#[tokio::test]
async fn engine_limit_capacity_exhausted_is_the_same_context_length_error() {
    let error = lone_request_error("capacity_exhausted").await;
    assert_eq!((error.0, error.2.as_str()), (400, "context_length_exceeded"), "{}", error.1);
    assert!(error.1.contains("4,096 of 10,000 prompt tokens"), "{}", error.1);
}
