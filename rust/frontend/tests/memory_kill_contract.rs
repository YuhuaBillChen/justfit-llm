use justfit_rust_frontend::engine::Engine;
use justfit_native_client_prototype::{text_request, PROGRESS, START};
use std::time::Duration;

// Test oracle only: speaks native protocol on pipes; no HTTP, models or GPU.
// argv[1] = the memory_pressure its status reports. A generation gets Start and
// one Progress (4096 prompt tokens processed), then the engine holds until the
// test kills it (SIGKILL, as macOS or an external memory guard would).
const FAKE: &str = r#"
import json, struct, sys, resource
resource.setrlimit(resource.RLIMIT_CORE, (0,0))
def emit(kind, payload):
    sys.stdout.buffer.write(struct.pack('<4sHHQ', b'SPLH', 9, kind, len(payload))+payload)
    sys.stdout.buffer.flush()
emit(0x100, struct.pack('<IIB',1,262144,0))
pressure=sys.argv[1]
short=pressure!='normal'
status={"schema_version":6,"ready":True,"memory_pressure":pressure,
        "memory_governor":{"growth_allowed":not short,"denied_reservations":14 if short else 0},
        "admission":{"suspended":1 if short else 0}}
while True:
    h=sys.stdin.buffer.read(16)
    if not h: break
    _,_,kind,n=struct.unpack('<4sHHQ',h)
    p=sys.stdin.buffer.read(n)
    if kind in (4,5):
        emit(0x107,p[:8]+json.dumps(status).encode())
    elif kind==1:
        emit(0x101,p[:8]+bytes(8))
        emit(0x108,p[:8]+struct.pack('<IQ',4096,1000000))
"#;

async fn killed_mid_prefill(pressure: &str) -> justfit_rust_frontend::ApiError {
    let command = vec!["/usr/bin/python3".into(), "-c".into(), FAKE.into(), pressure.into()];
    let engine = Engine::spawn(&command, 8).unwrap();
    engine.status().await.unwrap();
    let prompt = vec![17u32; 10_000];
    let mut ticket = engine.submit(text_request(1, &prompt, 16, 0, 0).unwrap()).unwrap();
    assert_eq!(ticket.next().await.unwrap().kind, START);
    assert_eq!(ticket.next().await.unwrap().kind, PROGRESS);
    engine.kill_owned();
    let error = match tokio::time::timeout(Duration::from_secs(5), ticket.next()).await.unwrap() {
        Ok(frame) => {engine.shutdown(); panic!("a killed engine produced frame {}", frame.kind)},
        Err(error) => error,
    };
    engine.shutdown();
    error
}

#[tokio::test]
async fn engine_killed_under_memory_pressure_reports_insufficient_memory_and_prompt_position() {
    let error = killed_mid_prefill("warning").await;
    assert_eq!((error.0, error.2.as_str()), (503, "insufficient_memory"), "{}", error.1);
    assert!(error.1.contains("out of memory"), "{}", error.1);
    assert!(error.1.contains("4,096 of 10,000 prompt tokens"), "{}", error.1);
}

#[tokio::test]
async fn engine_killed_without_memory_pressure_keeps_runtime_unavailable() {
    let error = killed_mid_prefill("normal").await;
    assert_eq!((error.0, error.2.as_str()), (503, "runtime_unavailable"), "{}", error.1);
}
