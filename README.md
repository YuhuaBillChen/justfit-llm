<div align="center">
  <picture>
    <source media="(max-width: 600px)" srcset="docs/assets/justfit-banner-mobile.svg">
    <img src="docs/assets/justfit-banner.svg" alt="JustFit — long-context LLM serving on Apple silicon" width="100%">
  </picture>

  [![Version](https://img.shields.io/badge/version-2.8.1-087f78)](CHANGELOG.md)
  [![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-246a96)](LICENSE)
  [![Apple silicon](https://img.shields.io/badge/platform-Apple%20silicon-526b81)](#install)
</div>

# JustFit 2.8.1

**Half a million tokens of context on a 24 GB Mac.**

JustFit serves Inkling 2 Mini, a language-and-vision model, on Apple silicon
Macs with 24 GB of unified memory or more; `--model` switches back to
Qwen3.8-27B, and 16 GB Macs serve Bonsai 2 27B. The `justfit` command and
everything it starts are native (Rust, C++/Metal, Swift); no Python runs at
inference time.

## Install

```bash
python3 -m venv ~/.justfit && ~/.justfit/bin/pip install justfit-llm==2.8.1
~/.justfit/bin/justfit doctor
~/.justfit/bin/justfit serve
```

pip only places the files: `justfit` is a native executable. The first
`justfit serve` installs the bundled runtime and downloads, from Hugging Face
and pinned to fixed revisions, the Inkling 2 Mini IQ4_NL GGUF
(`ggml-org/Inkling-2-Mini-GGUF`), its DFlash2 draft
(`incoai/Inkling-2-Mini-DFlash2`) and the vision tower from the MLX checkpoint
(`mlx-community/Inkling-2-Mini-4bit`, one shard): about 20.6 GB in all. Later
starts reuse them.

Requirements: macOS 27.0 or later on Apple silicon; presets for M4 Pro, M5 Pro
and M6 (`--node m4|m5|m6`, chosen from the chip; at least 24 GB of memory).

| Memory | Default model | Default context |
| --- | --- | ---: |
| 16 GB (M6, `--node m6-16`) | Bonsai 2 27B | 221,169 |
| 24 GB or more | Inkling 2 Mini | about 491,000 (491,505) |

`--max-context` lowers the default (a token count). For the full context on a
24 GB Mac, see [Long context on a 24 GB Mac](#long-context-on-a-24-gb-mac).
About 21 GB of disk for the model, draft and
vision tower, plus the SSD cache (64 GB quota by default; `--max-cache-disk`
changes it, 0 turns it off). `--language-only` serves text only.

Vision: Inkling 2 Mini encodes images (and PDF pages) on the GPU. It does not
use the Neural Engine, so it downloads no ANE programs, and the ANE options
below do not apply to it.

### Qwen3.8-27B and Bonsai 2

```bash
~/.justfit/bin/justfit serve --model mlx-community/Qwen3.8-27B-4bit   # Qwen3.8-27B as in 2.7.0
~/.justfit/bin/justfit serve --model inkling                          # back to Inkling 2 Mini
```

Qwen3.8-27B downloads the original `mlx-community/Qwen3.8-27B-4bit`
checkpoint and its DFlash2 draft, and the ANE vision programs for this chip
(about 2.8 GB) from a pinned, hash-checked index. These options apply to
Qwen3.8-27B (and Bonsai 2) only: `--no-ane-vision` uses GPU vision and skips
the ANE download. Precompiled ANE programs are published for macOS 27.2.1
(build 26B131); on other macOS builds images run on the GPU, and
`--ane-compile` compiles the ANE programs on this Mac instead (30 minutes to
over an hour of background work in our tests, once; vision stays on the GPU
meanwhile). `--disable-ane` keeps the text prefill FFN on the GPU (Inkling 2
Mini always runs it on the GPU).

On a 16 GB M6, `--node m6-16` (chosen automatically) serves Bonsai 2 27B
(`prism-ml/Ternary-Bonsai-2-27B-gguf`) in a 12.1 GiB budget with up to
221,169 tokens of context; Inkling 2 Mini needs 24 GB, and the other chips
have no 16 GB preset.

## Use it with your tools

`justfit serve` speaks the OpenAI (Chat Completions, Responses), Anthropic
(Messages) and Ollama APIs on one port, so most clients only need its address:

```bash
justfit launch claude          # Claude Code on the local model
justfit launch codex           # Codex CLI on the local model
OLLAMA_HOST=http://127.0.0.1:8000 ollama run Inkling-2-Mini
```

Other clients (Open WebUI, Continue, Cline, Jan, …) use
`http://127.0.0.1:8000/v1` as an OpenAI-compatible endpoint, or the same
address as an Ollama server. Append `:instant` to the model name to answer
without thinking (on Inkling 2 Mini it may still think briefly; see the
release notes), or send `"thinking_budget": 0`. See
[docs/clients.md](docs/clients.md) for per-client settings and what a local
server does with hosted tools such as web search.

## New in 2.8.1

- Less memory: the Inkling engine allocates 257,933,312 bytes (about 258 MB)
  less at the same context. Under static draft costs with greedy decoding, all
  40 comparison requests on our M4 Pro matched 2.8.0 byte for byte.
- Clearer errors when memory runs out: a request now reports
  `insufficient_memory` when the inference engine exits under memory pressure,
  and `context_length_exceeded` when it is the only request using engine memory
  and still cannot fit. Both say how far the prompt got when available; the
  second leaves the engine running.
- Thinking loops: JustFit ends a thinking message that repeats the latest 32
  tokens 16 times within the preceding 4,096. Tested with Inkling 2 Mini and
  Qwen3.8-27B. `JUSTFIT_LOOP_DETECT=0` disables the detector.
- `"thinking_budget": 0`: Inkling now keeps a second text message that follows
  its first answer directly.
- M4 Pro: lower Inkling verification time at 34K and 99K tokens.
- The PyPI page shows a short description; the full documentation is on GitHub
  and can be updated without a new package.

Numbers and limits are in the [2.8.1 release notes](.github/release-notes-2.8.1.md)
and the [changelog](CHANGELOG.md).

## Performance

Measured on 2.8.0: Inkling 2 Mini with the shipped presets on macOS 27.2.1.
Full protocol in [docs/RESULTS.md](docs/RESULTS.md).

| | M4 Pro 24 GB | M5 Pro 24 GB | M6 32 GB¹ |
| --- | ---: | ---: | ---: |
| Decode, one request, 1K / 16K prompt (tok/s) | 82 / 73 | 101 / 85 | 61 / 51 |
| Prefill, 1K / 16K prompt (tok/s) | 535 / 549 | 1,040 / 1,155 | 784 / 829 |
| Time to first token, 1K / 16K prompt | 2.5 s / 40 s | 1.3 s / 19 s | 1.7 s / 27 s |
| Decode, 1 / 2 / 4 requests at 8K (tok/s, total) | 59 / 70 / 78 | 68 / 87 / 106 | 48 / 59 / 75 |
| Decode, chat with tools and history, temperature 1 (tok/s) | 40 | 47 | 32 |
| Peak memory, 2 requests at 8K | 18.2 GiB | 18.2 GiB | 18.1 GiB |
| 16K prefill / decode vs 2.7.0 | 2.9× / 1.6× | 2.3× / 1.5× | 1.8× / 1.5× |

¹ With 8 GB locked so it behaves like a 24 GB Mac.

The first three rows are SPEED-Bench: greedy, 512 output tokens. Everyday chat
is slower than that. At temperature 1, with tool definitions and a long
history, the draft guesses right less often. 2.7.0 served Qwen3.8-27B by
default, so the last row compares the two default models, not one model.

On 24 GB Macs, several long conversations in turn can push each other out of
the prompt cache (see Known limits in the release notes).


## Long context on a 24 GB Mac

A full 491K-token prompt needs nearly all the memory a 24 GB Mac lets you
wire. The default context for Inkling 2 Mini is 491,505 tokens on supported
Macs with at least 24 GB, with no lower cap specific to M4; how far one request
gets depends on how much memory the rest of the system is using at that moment.

- In a 2.8.0 test on our 24 GB M5 Pro Mac mini with no display attached, a
  491,309-token prompt completed. The first token arrived after about 21
  minutes 34 seconds.
- Our 24 GB M4 Pro MacBook did not finish a full-length request. In three
  tests with Apple Intelligence off, prompt processing stopped at about 459K,
  475K and 459K tokens; our test's memory guard stopped each run before the
  first output token. In one 2.8.0 run with Apple Intelligence on, the guard
  stopped the test at about 293K prompt tokens.

On a 24 GB MacBook, whether a full-length request fits depends on how much
memory the rest of the system is using. For long requests, lower
`--max-context` if the Mac is short on memory.

On a MacBook, other parts of the system wire memory while the server runs, and
the amount changes from one run to the next. In our measurements on one M4 Pro
MacBook:

- the display wired about 0.45 GB when the lock-screen clock redrew, and 0.7 GB
  for a moving wallpaper;
- Apple Intelligence, with the screen off, briefly took about 1.6 GB.

For long requests on a 24 GB MacBook, let the display sleep, use a still
wallpaper, close GPU-heavy apps, turn off Apple Intelligence (System Settings →
Apple Intelligence & Siri), or start the server with a lower `--max-context`.

If the inference engine exits under memory pressure, the request reports
`insufficient_memory` and, when available, how far the prompt got (HTTP 503 for
a non-streaming request; in a stream, the error arrives in the SSE data). If
the request was the only one using engine memory and still could not fit after
waiting, it ends with `context_length_exceeded` instead (HTTP 400 for a
non-streaming request), and the engine keeps running.


## What changed since 2.3.1

- All native: the `justfit` command is a native executable and nothing at
  inference time runs Python. pip only places the files; no runtime manifest
  or ANE manifest flags are needed, and `justfit serve` sets up everything on
  first start.
- Original checkpoints from Hugging Face on first start, with their draft
  models: Qwen3.8-27B since 2.6.0, Bonsai 2 since 2.7.0, Inkling 2 Mini since
  2.8.0.
- Draft-tree decode: the draft proposes a small tree of continuations and the
  model checks the whole tree in one pass, for greedy, sampled and JSON-schema
  requests (on Qwen3.8-27B, sampled trees run on M5 Pro and M6).
- Memory safety: a request in service never takes the host's memory reserve,
  so the system keeps room under full load.
- Fewer SSD writes: progress checkpoints taken while decoding stay in memory;
  the long-prompt recovery point is written only when memory runs short.
- Multi-turn reuse: a finished request keeps its exact state for the next turn
  that extends it, so agent and chat turns prefill only the new tail.
- `return_token_ids` (vLLM/SGLang-compatible token-in/token-out), crash-request
  quarantine (`400 request_quarantined`), and a sandbox applied by `justfit`
  itself to the engine and native workers (no outbound network).

The binaries are signed with a Developer ID; they are not notarized.

Draft-tree decoding does not always give byte-identical text to verifying a
single draft chain; sampled requests keep the same distribution. A
multi-turn request that resumes a kept state can likewise differ slightly
from a full recompute.

## Source, results and paper

This repository is the complete 2.8.1 source. `package-manifest.json` is the
published wheel's file list with SHA-256 pins; every source file here matches
it. Documentation is not pinned: the wheel carries a short package README, and
this README can change after a release without a new package. `justfit build`
rebuilds the native runtime from it (Rust/Cargo and Apple's Metal tools
required).
JustFit derives from Splash 1.3.0; see LICENSE, NOTICE and ORIGIN.json.
The DFlash2 draft for Inkling 2 Mini is `incoai/Inkling-2-Mini-DFlash2`
(Apache-2.0).

- 2.8.0 measurements: [Performance](#performance), the
  [release notes](.github/release-notes-2.8.0.md) and
  [docs/RESULTS.md](docs/RESULTS.md) (protocol and all rows, including the
  earlier Qwen3.8-27B 16K baseline).
- [Paper: JustFit v2](paper/README.md)
- [Changelog](CHANGELOG.md)
- 2.3.x (Python package and its documentation) remains at tag
  [`v2.3.1`](https://github.com/YuhuaBillChen/justfit-llm/tree/v2.3.1).

`justfit --help` and `justfit serve --help` list all commands and options.
