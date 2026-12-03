# JustFit 2.8.1

A maintenance release for 2.8.0: less memory for Inkling, clearer errors when
memory runs out, and a stop for thinking that repeats itself. Inkling 2 Mini is
still the default model on supported Macs with at least 24 GB, and its default
context is still 491,505 tokens.

    python3 -m venv ~/.justfit && ~/.justfit/bin/pip install justfit-llm==2.8.1
    ~/.justfit/bin/justfit serve

Upgrading from 2.8.0:

    ~/.justfit/bin/pip install --upgrade justfit-llm==2.8.1

Then restart JustFit with your existing serve options. JustFit reuses cached
model files that match the required revisions.

Two client-side changes: the server now reports `context_length_exceeded` where
it used to report `capacity_exhausted`, so a client that branches on that code
should handle the new one and shorten the prompt before retrying. For Chat
Completions streams that have already started, the HTTP status stays 200 and
the error arrives in the SSE data. Requirements and supported Macs are in the
[Install section](../README.md#install) of the README.

## What's new since 2.8.0

- Less memory: after four changes to how buffers are laid out, the Inkling
  engine allocates 257,933,312 bytes (about 258 MB) less at the same context.
  With static draft costs and greedy decoding, all 40 comparison requests on
  our M4 Pro matched 2.8.0 byte for byte. This is engine memory, not the peak
  of the whole process.
- Clearer errors when memory runs out:
  - If the inference engine exits under memory pressure, the request reports
    `insufficient_memory` (HTTP 503 for a non-streaming request) and, when
    available, the number of prompt tokens processed.
  - If a request is the only one using engine memory and still cannot fit
    after waiting for memory, that request ends with `context_length_exceeded`
    (HTTP 400 for a non-streaming request) and the engine keeps running. The
    existing capacity check can return the same error without waiting.
- Thinking loops: a model can repeat the same lines while thinking until it
  hits the token limit. JustFit now watches the thinking only. When the latest
  32 tokens have already occurred 16 times in the preceding 4,096, it ends the
  current thinking message the same way an expired `thinking_budget` does. If
  Inkling 2 Mini opens a later thinking message and the detector triggers
  there, JustFit ends the reply (`finish_reason: "length"`,
  `usage.loop_detected: true`). We tested the
  detector with Inkling 2 Mini and Qwen3.8-27B. Answer text and tool arguments
  are not watched. Set `JUSTFIT_LOOP_DETECT=0` to disable the detector. It
  looks for exact token repeats, so a loop that keeps paraphrasing may not be
  caught.
- `"thinking_budget": 0`: with an explicit zero budget, Inkling 2 Mini now
  keeps a second text message that directly follows its first answer, as a new
  paragraph. A second answer that comes after more thinking is still cut, as
  in 2.8.0.
- M4 Pro: Inkling's eight-row verification step took 1.9% less time at 34K
  tokens and 4.8% less at 99K. Scores matched across five task suites. The
  attention setting on M5 Pro and M6 stays the same.
- `justfit build --help` shows the workspace path for the installed version.
- The PyPI page now shows a short description. The full README lives on
  GitHub, so documentation fixes no longer need a new package.

The JustFit-built binaries (the engine and the command-line front end) carry
Developer ID signatures. Bundled third-party components keep their upstream
signatures. The release has no Apple notarization.

## Validated

Checked with the signed 2.8.1 wheel (sha256 03913d07…af24) and its runtime
(efa824e6…184f):

- Release gate: GATE PASS, no failures. Signatures and team ID verified on
  every JustFit-built binary.
- Test suite: 249 passed, 0 failed; 5 of 5 fixture tests ran.
- Clean install on a 24 GB M4 Pro MacBook: new venv, empty HOME, empty model
  cache. `justfit doctor` passed. First start reached ready in 554 s, including
  a 19.3 GiB download. 29 of 29 requests passed: text, `"thinking_budget": 0`,
  an image, a PDF, JSON-schema output, and 24 Open WebUI turns. Context
  491,505. Total 12 minutes 5 seconds.
- First streaming request on a cold 34K-token prefix: first token after 65.8 s.
  With the prefix cached, 0.3 s.

## Known limits

- On a 24 GB MacBook, a full-length 491K request may not fit. Our M4 Pro
  MacBook stopped at about 459K–475K tokens of prompt processing, before the
  first output token, in three tests with Apple Intelligence off (2.8.0 and two
  pre-release memory configurations); our test's memory guard stopped all three
  runs. See [Long context on a 24 GB Mac](../README.md#long-context-on-a-24-gb-mac)
  in the README.
- On a 24 GB Mac, several long (~40K-token) conversations in turn can evict
  each other's cached prompts; returning to one re-reads its prompt.
- With Inkling's default adaptive draft setting, two runs of the same request
  can produce different text, even at temperature 0 with a fixed seed. Also
  true in 2.8.0.
- The `cache_prompt` request parameter is ignored. Also true in 2.8.0.
- With a positive `thinking_budget`, Inkling occasionally starts thinking
  again after the budget closes its thinking.
- `:instant` on Inkling 2 Mini may still write a short thinking segment before
  the answer.
- Repetition in answer text or tool arguments is not detected.
