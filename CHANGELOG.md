# Changelog

## 2.8.1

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
- See [the release notes](.github/release-notes-2.8.1.md) for measurements and
  known limits.

## 2.8.0

- Inkling 2 Mini is the default model on Macs with 24 GB or more: the IQ4_NL GGUF from
  the Hub with the DFlash2 draft by default (DSpark with
  `--draft-model thinkingmachines/Inkling-2-Mini` as the fallback) and vision.
  `--model mlx-community/Qwen3.8-27B-4bit` serves Qwen3.8-27B as in 2.7;
  the 16 GB preset keeps Bonsai 2.
- Default context: 491,505 tokens (about half a million) on Macs with 24 GB or more;
  on a 24 GB Mac, see the README for keeping the full context within what
  macOS lets a process wire (display asleep, Apple Intelligence off).
- Draft trees for Inkling: several requests verified in one batch, sampled
  requests and JSON-schema constrained output.
- `thinking_budget` caps Inkling's thinking; an explicit `0` answers without
  thinking. Thinking never reaches the answer text on any API.
- First download is about 20.6 GB (model, draft and vision tower).
- Fixes: a first start from the Hub that stopped with "invalid resolved model
  record"; `--offline` after installing Inkling; the tokenizer derived from the GGUF now matches Inkling's own
  tokenizer.json.
- See [the release notes](.github/release-notes-2.8.0.md) for measurements and
  known limits.

## 2.7.0

- 16 GB Macs: `--node m6-16` serves Bonsai 2 (`prism-ml/Ternary-Bonsai-2-27B-gguf`,
  PTQ1_0) from the Hub in a 12.1 GiB budget with up to 221,169 tokens of context.
- GDN state compression based on LeapQuant (INT8 + rank-4 recurrent state),
  with draft-tree verification kept fast: lower peak memory on M5 Pro and M6.
- TQ4 KV cache: the first and the most recent pages stay in BF16 and the
  remaining keys and values store norm-corrected codes, for attention closer
  to BF16.
- Draft trees now also serve requests with repetition, presence or frequency
  penalties and JSON-schema constrained output.
- M4 Pro: the text prefill FFN split on the Neural Engine is back on (it was
  left off in 2.6.0), shortening time to first token on long prompts.
- First download: large files download as 16 MiB ranges over eight parallel
  connections, each resumable (the Hub slows each connection after its first
  ~64 MB); an interrupted
  download no longer surfaces as a missing `config.json`; network errors are
  reported by category and retried for about five minutes.
- ANE vision: on macOS builds without precompiled programs, images run on the
  GPU; `--ane-compile` opts in to compiling them on this Mac.
- Ollama API, `:instant` model names, hosted-tool handling in `/v1/responses`
  and `justfit launch`.

## 2.6.0

- Native distribution: `justfit` is a native executable (Rust, C++/Metal,
  Swift) and nothing at inference time runs Python; `justfit serve` installs
  the bundled runtime, model, draft and ANE programs on first start.
- Serves the original `mlx-community/Qwen3.8-27B-4bit` checkpoint with the
  DFlash2 draft instead of the `incoai/Qwen3.8-27B-Splash` model pack.
- Draft-tree decode (greedy on all presets, sampled on M5 Pro and M6).
- A request in service never takes the host's memory reserve; decode
  checkpoints stay in memory; multi-turn requests reuse the previous turn's
  exact state.
- `return_token_ids`, crash-request quarantine and a self-applied sandbox for
  the engine and native workers.
- ANE vision programs download per chip from a pinned Hugging Face index.
- See [the release notes](.github/release-notes-2.6.0.md) for measurements and
  known limits.

## 2.3.1

- Fix long-context image requests that could not be admitted: an image's vision
  tower, encoder scratch and pixel buffers were held while the engine admitted the
  prompt's whole KV target, so a large image at about 215K context failed with
  `capacity_exhausted` (or waited on host memory) although each part fits on its
  own. When no other request holds a lane, images are now encoded right after
  their admission and the vision resources are released before KV admission; a
  failed early encode falls back to encoding in the prefill chunk as before.
  `JUSTFIT_VISION_ENCODE_FIRST=0` restores the previous order.

## 2.3.0

- Promote the qualified preview to a stable-version release candidate.
- Distribute the native engine and helpers with Developer ID signatures; verify
  Apple notarization and exact installed artifacts before publication.

- Support a separately pinned local or HTTPS-manifest native runtime, validating
  source identity, platform, archive paths and output hashes before installation.
- Add a relocatable native asset builder; ad-hoc assets are for local qualification
  and do not claim Developer ID signing, notarization or public hosting.

- Align all three reference node presets with the tested 22,015 MiB native
  memory budget; document 21,631 MiB as a conservative local alternative.

- Release persistent-state staging memory while retaining immutable buffers
  through asynchronous writes; preserve direct-to-disk recovery when snapshot
  memory admission is denied.
- Isolate serving imports from inherited Python paths and user site-packages.
- Include a native regression covering state IO ownership, cancellation and
  memory-constrained disk recovery.
- Add citation metadata for the JustFit v2 manuscript.
- `justfit serve` with no arguments creates the workspace, finds the Metal
  toolchain and builds once, downloads the qualified model revision, selects the
  preset from chip and memory, and defaults to port 8000. Adds a `justfit` command alias.

- Use neutral source-distribution owner/group metadata.
- Document installation, configuration and validation for standalone users.

## 2.3 features

- Source-bearing wheel/sdist and explicit workspace, build and serve commands.
- Native per-request thinking budgets, including speculative boundaries.
- Conditional 4K/8K ANE vision routing with device-specific phase eligibility.
- CPU/GPU execution references and language-ANE prefill integration.
- Cancellation propagation, worker lifecycle and resource-admission checks.
- Portable ANE export, offline compilation and local profile qualification tools.
- Managed service disk/log protection and restart port checks.
- Optional external broker history-preservation and health-probe locking adapters.
- Management Host/Origin protection, optional bearer key, bounded uploads and
  updated certificate/image-parser dependencies.
- Synthetic image fixtures with frozen expected answers.

See [validation](docs/VALIDATION.md) for test procedures and limitations.
The dated JustFit v2 preprint is linked from the README and citation metadata.

### ANE installation integrity

Revalidate installed graph assets and compiled cache contents against SHA256 before reuse or native prewarm. Missing, changed, extra, linked or special files are refused without overwriting user caches.
