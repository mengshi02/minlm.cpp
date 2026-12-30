# minlm.cpp

[English](README.md) | [简体中文](README.zh-CN.md) | [v1.2.0](CHANGELOG.md)

[Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [Code of conduct](CODE_OF_CONDUCT.md) · [MIT license](LICENSE)

**M**icro **I**nference **N**ode for **L**anguage **M**odels — A single-file, zero-dependency, system-level inference node built for modern agentic and multimodal workflows.

In one **C++20 source file** with no third-party runtime dependencies, `minlm.cpp` packs the core architecture of a modern LLM serving engine into one self-contained codebase:

- **Paged KV Cache & Continuous Batching.** Block-based KV memory management with prefix caching, preemption, and chunked prefill.
- **Native Zero-Conversion Loading.** Direct parsing of Hugging Face weights (including sharded files and built-in INT8 quantization) and `tokenizer.json`.
- **Multimodal & MoE Support.** Pure-CPU vision encoding (Qwen3.5) and Top-K expert routing (`OLMoE`).
- **Agent-Native JSONL Protocol.** Stateful, multiplexed `stdio` IPC supporting multi-turn session caching and native `tool_call` / `tool_result` loops.

## Build

Install CMake 3.16 or newer and a C++20 compiler. Use GCC or Clang on Linux,
Apple Clang on macOS, or the C++ tools from Visual Studio 2022 on Windows.

Run from the project directory on any of the three platforms.

```sh
cmake -S . -B build
cmake --build build --config Release --parallel
```

The executable is `build/bin/minlm` on Linux and macOS, or
`build/bin/minlm.exe` on Windows. Use a UTF-8 terminal for multilingual input
and output. On Windows Command Prompt, run `chcp 65001` before chatting.

## Chat

Point the executable at a local Qwen3-0.6B, OLMoE-1B-7B-0125-Instruct,
Qwen3.5-4B, Qwen3.5-9B, or MiniCPM5 directory. Include `config.json`, `tokenizer.json`, and either
`model.safetensors` or the SafeTensors index and all its shards. The executable
selects the model and chat template from the configuration.

```sh
./build/bin/minlm /path/to/Qwen3-0.6B --temperature 0 --max-tokens 128
./build/bin/minlm /path/to/OLMoE-1B-7B-0125-Instruct --context 256 --temperature 0 --max-tokens 64
./build/bin/minlm /path/to/MiniCPM5 --context 512 --temperature 0 --max-tokens 128
./build/bin/minlm /path/to/MiniCPM5 --temperature 0.7 --top-p 0.9 --top-k 40
```

Enter one message per line. Use `/reset` to clear the conversation and `/quit` to
exit. The default context is 2,048 tokens. Use `--context` to change it and
`--threads` to set the number of CPU threads. Prior complete turns are dropped
when needed to leave room for the reply. By default, Qwen3 chat uses its non-thinking
template. MiniCPM5 defaults to its non-thinking text template for terminal and
JSONL chat. A temperature of zero selects greedy decoding. All model weights
are loaded into RAM. The official OLMoE weights alone take about 13.8 GB.

Sampling defaults to `--temperature 0.6 --top-p 0.95 --top-k 20`. Top-K accepts positive integers. Top-P accepts values in (0, 1] and applies within the top K candidates. Greedy decoding (`--temperature 0`) bypasses both filters.

Use `--ngram --temperature 0` for single-request speculative decoding (batch size 1). It matches 3–12 recent tokens against earlier text and verifies one candidate at a time. Repetitive edits may benefit. Batched floating-point arithmetic can change close token choices. Disabled by default.

Use `--thinking` to enable thinking or `--no-thinking` to disable it (default).
Qwen3, Qwen3.5, and MiniCPM5 support this option. OLMoE rejects it when enabled.
In stdio, a boolean `enable_thinking` on `generate` or `tool_result` overrides the
process default for one request only. Thinking text streams in the same `delta`
events with `<think>` tags. Generated thinking tokens count toward `max_tokens`,
so allow room for the final answer.

Interactive and `--stdio` modes run a short text warmup before the first prompt or `ready`. Use `--no-warmup` to skip it. Batch and one-shot image commands skip warmup unless automatic memory sizing is enabled. Run `python3 tests/warmup.py MODEL_DIR` to compare startup, request-to-first-delta and total latency.

## Image input

Pass an 8-bit binary RGB PPM (P6) file and a question for single-image generation.

```sh
./build/bin/minlm /path/to/Qwen3.5-4B-INT8-Vision \
  --image photo.ppm --prompt "Describe this image." --threads 8 --temperature 0
```

Qwen3.5-4B and 9B use the same image interface. The encoder aligns dimensions to 32 pixels and downsizes large images to at most 512 visual tokens. Leave room in the context for the image, question and answer.

```sh
./build/bin/minlm quantize /path/to/Qwen3.5-4B /path/to/Qwen3.5-4B-INT8-Vision --dtype int8
./build/bin/minlm /path/to/Qwen3.5-4B-INT8-Vision --image photo.ppm --prompt "Describe this image." --context 2048
```

Use JSONL for image follow-up questions.

## JSONL over stdio

Start one `minlm` child process and keep its stdin and stdout open. The model
loads once. Wait for `{"event":"ready","protocol":1}` before sending requests.
Use UTF-8 JSON objects, one per line. Read stdout for protocol messages and
stderr for diagnostics.

```sh
./build/bin/minlm /path/to/Qwen3-0.6B --stdio --batch-size 4 --context 512
```

```jsonl
{"id":"1","method":"generate","session_id":"chat","system_prompt":"Answer briefly.","prompt":"My cat is called Luna.","max_tokens":32}
{"id":"2","method":"generate","session_id":"chat","prompt":"What is my cat called?"}
{"id":"3","method":"reset","session_id":"chat"}
```

Generation emits zero or more `delta` events with a `text` field, followed by
`done` with `finish_reason` (`eos`, `max_tokens`, `context_limit`, or `cancelled`).
Invalid requests return an `error` event with a `message`; requests whose IDs
cannot be recovered return `"id":null`. Responses echo the string or numeric
request `id`. Omit `session_id` for a one-turn request. Reset releases the
session history and returns a `reset` event.

The first `generate` may include a string `system_prompt`. The session reuses its
encoded tokens across turns, including after history trimming. To change it,
send `reset` first. A cancelled first turn does not save the instruction.

Each generation's `done` event includes two top-level counts. `prompt_tokens`
counts the assembled input after trimming, including template, system, tools,
image and cached tokens. `completion_tokens` counts generated tokens excluding
the stop token. A queued cancellation reports two zeros. During prefill,
cancellation reports the full assembled input even if only partly evaluated.

In stdio mode, `--batch-size` defaults to 1. Set it higher to let independent
requests share one scheduler and interleave their events. Use distinct request
IDs to demultiplex stdout. Requests and resets for the same `session_id`
execute in input order. Stdin EOF drains queued work before exit. Fatal
inference errors exit the process. `--stdio` and `--batch` are separate modes.

Send `{"id":"stop","method":"cancel","target_id":1}` to stop a queued or running
`generate` or `tool_result` at the next scheduler boundary, even with a full batch.
Use unique outstanding IDs and match the target ID's type and spelling.
The target emits `{"id":1,"event":"done","finish_reason":"cancelled","prompt_tokens":28,"completion_tokens":3}` before
`{"id":"stop","event":"done","cancelled":true}`. Missing, finished and reset
targets return `cancelled:false`. Already streamed text stays visible but the
cancelled turn is discarded. Prior history and other requests are preserved.

### Tool calls over stdio

On Qwen3.5-4B and 9B, tool definitions precede the system instruction by default.

MiniCPM5 places the instruction and tool definitions in one system message. Tool definitions replace `<tool_def_sep>` in `system_prompt` when present. Otherwise they follow the instruction after two newlines.

Start MiniCPM5 in text mode with enough context for tool definitions and results.

```sh
./build/bin/minlm /path/to/MiniCPM5 --stdio --context 2048 --temperature 0
```

Declare functions on a `generate` request with a session ID. Definitions use
the `type: "function"` and `function` structure shown below. Definitions
remain active for the session and can be replaced on a later `generate`
request when no results are pending.

```jsonl
{"id":1,"method":"generate","session_id":"weather","prompt":"Call get_weather for Paris, then report the result.","tools":[{"type":"function","function":{"name":"get_weather","description":"Look up weather for a city.","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]}
```

The server parses completed Qwen3.5 or MiniCPM5 XML calls and reports them with
server-assigned IDs. Surrounding answer text still streams as `delta`.

```jsonl
{"id":1,"event":"tool_call","call_id":"call-1","name":"get_weather","arguments":{"city":"Paris"}}
{"id":1,"event":"done","finish_reason":"tool_calls","prompt_tokens":240,"completion_tokens":20}
```

Wait for `done`. The caller validates and converts argument strings according
to the schema, runs the functions and sends one result for every pending call
in a single request. Use the IDs returned by the server. Result content can be
a string or JSON value. The server matches IDs and renders results in call order.

```jsonl
{"id":2,"method":"tool_result","session_id":"weather","results":[{"call_id":"call-1","content":{"temperature_c":17,"conditions":"light rain"}}]}
```

The model can then answer or issue more tool calls. Both the calls and their
results are kept in conversation history. An ordinary answer ends with the
usual `done` event. `reset` clears tool definitions and pending calls.
Unknown functions, unknown or missing required parameters, malformed XML,
unexpected result IDs and incomplete result sets return an `error` event.
The caller owns tool execution and full schema validation.

### Image conversations over stdio

Start Qwen3.5 with `--stdio` and pass the local P6 image path in `image_path`
on the first request of a new session. Relative paths resolve from the
minlm process's working directory.

```jsonl
{"id":1,"method":"generate","session_id":"photo","image_path":"/path/to/photo.ppm","prompt":"What is in this image?"}
{"id":2,"method":"generate","session_id":"photo","prompt":"What color is it?"}
{"id":3,"method":"reset","session_id":"photo"}
```

Follow-up requests reuse the image embeddings kept in that
session. The initial image message stays in context as older replies are
trimmed. Reset releases the session's image and history and allows a different image.

With `--stdio --stats`, generation `done` events include `cached_tokens`, `prefill_tokens` (actual work), `ttft_ms` (request parsing through first generated token, including queuing), `prefill_tokens_per_second` (first forward pass through first token), and `decode_tokens_per_second` (first to last token, excluding the first). Unavailable rates are `null`. Measure tool execution in the caller.

Qwen3.5 stdio also saves each session's evaluated prompt prefix with its
paged KV and recurrent state. On the next turn it reuses that state if the
new tokenized prompt starts with the saved prefix. A mismatch after history
trimming causes a fresh prefill. The cache keeps up to four idle sessions
and evicts the oldest entries under KV page pressure. Reset releases the
saved prefix. Use `--no-session-cache` to measure a full-prefill baseline
with the same image features. With `--stats`, `session_reused_tokens` and
`session_cache_evictions` report decoder prefix reuse and eviction.
`image_encodes` counts encoded images across requests. `image_tokens` counts their visual tokens. Follow-up
requests reusing cached embeddings do not increment these counters.

## Single-image benchmark

Benchmark Qwen3.5-4B or 9B with labeled P6 images. The benchmark uses greedy decoding and encodes each image once.

```sh
cmake --build build --config Release --target minlm-vision-bench
./build/bin/minlm-vision-bench /path/to/Qwen3.5-4B-INT8-Vision cases.json 8 2048 32 compare
```

The optional positional settings are threads, context, maximum output tokens
per turn, and session cache mode. Use `on` (default)
for the stdio cache behavior, `off` for full prefill, or `compare` for both.
In compare mode, both sessions consume the same encoded image and the
measured vision time is added to both first-turn timings. The benchmark
checks each answer and finish reason against the cache-off run and exits
with status 2 on a mismatch. A manifest contains an array of cases.
Image paths are relative to the manifest.

```json
[
  {
    "id": "invoice-number",
    "image": "invoice.ppm",
    "turns": [
      {"prompt": "Return only the invoice number.", "expected": "INV-1048"},
      {"prompt": "Read the complete number again.", "expected": "INV-1048"}
    ]
  }
]
```

The output is JSONL. Each turn reports the answer, exact match after trimming
outer ASCII whitespace, time to first streamed text, and separate vision,
decoder prefill, and decoder decode times. Timing excludes model startup
and image file loading. Decoder times measure model forwards; the first
output token comes from prefill. Each row includes the number of session
prefix tokens reused. The final records summarize exact matches and P50/P95
first-text latency by cache setting and turn.

## INT8 weights

Convert a local BF16 or F32 model directory once, then point the usual inference
command at the new directory. The output directory must not already exist.

```sh
./build/bin/minlm quantize /path/to/OLMoE-BF16 /path/to/OLMoE-INT8 --dtype int8
./build/bin/minlm /path/to/OLMoE-INT8 --context 128 --threads 6
```

For Qwen3.5-4B and Qwen3.5-9B, conversion stores text matrices in INT8 and vision weights in BF16. Older text-only INT8 directories still work for text. For images, convert the original multimodal checkpoint into a new directory. Depthwise convolution weights retain their original precision.

The converter writes SafeTensors with symmetric, per-row INT8 matrix weights
and separate F32 scale tensors. It preserves the original precision of
one-dimensional tensors. The loader recognizes the minlm layout automatically.
Conversion reads one tensor at a time. Inference loads the converted weights
directly into memory.

## Batch generation

Pass a UTF-8 file with one independent prompt per line. Use `--batch -` to read
prompts from stdin. Answers are numbered in input order.

```sh
./build/bin/minlm /path/to/Qwen3-0.6B --batch prompts.txt --batch-size 4 \
  --batch-tokens 32 --context 512 --kv-mib 224 --stats
```

- `--batch-size` limits active requests. `--batch-tokens` limits token evaluations
  per scheduling step and must be at least the batch size.
- `--memory-utilization 0.8` sets a process budget of 80% of physical RAM.
  The fraction must be in (0, 1]. It conflicts with `--kv-mib` and `--no-warmup`.
  All modes run a private prefill and decode warmup before sizing the pool.
  The KV budget is 95% of the process budget remaining after subtracting peak
  resident memory. Linux respects a detected cgroup memory limit when sizing
  the process budget. Heavy use can
  cause swapping or exhaust memory. It must fit one full context.
  With `--stats`, stderr shows memory estimates and page size in bytes, plus
  `kv_pages`. Pages remain lazily allocated. This startup estimate cannot
  enforce a hard limit. Qwen3.5 loads available vision weights but does not simulate
  image processing. Leave extra headroom for images and concurrent workloads.
- `--kv-mib` limits the KV tensor storage. By default, the pool has enough pages
  for one sequence at the configured context limit. Pages are allocated as
  needed. Set a larger budget to keep more requests resident.
- `--stats` prints evaluated tokens, reused prefix tokens, preemptions, and peak
  active requests to stderr.

## Implementation

The engine reads BF16 or F32 SafeTensors weights and implements byte-level BPE,
Unicode normalization, CPU transformer forward passes, and sampling.
Qwen3 uses a dense SwiGLU feed-forward block. OLMoE uses top-k routing,
dispatches the selected experts' gate and up projections together, then
dispatches their down projections together. It combines the expert outputs
using their router weights. Chat and
batch generation use the same engine and share complete 16-token prefix pages
across requests.
Inactive pages can be reused until evicted. When the pool fills, the
engine can suspend a newer request, release its pages, and resume it
from its token history after capacity frees up.

Batch generation starts at `LLMEngine::generate`. Streaming chat uses
`LLMEngine::add_request` and `LLMEngine::step` to emit tokens as they arrive.
`LLMEngine` connects the `Scheduler` to the `ModelRunner`. The scheduler
admits, batches and preempts requests. The runner executes the model and
samples tokens. Each `Sequence` holds a `KvBlockTable` backed by the shared
`BlockManager`. The engine interleaves prefill and decode across
active requests. Prefill can reserve multiple KV pages within its scheduling
allowance, up to 64 tokens per forward pass, and falls back to a smaller chunk when fewer pages are available.
Consecutive decode-ready requests with reserved KV space share one projection
and feed-forward batch while attending to their own token histories. The CPU
backend reuses prefill and expert buffers across layers and scheduler steps.
Stats include multi-token prefill chunks, maximum chunk size, and the number
of multi-request decode batches.

## CPU benchmark

```sh
c++ -std=c++20 -O3 -pthread tests/bench.cpp -o minlm-bench
./minlm-bench /path/to/Qwen3-0.6B 4
```

Measures 32- and 256-token prompts with one and four independent requests.
Model loading and tokenization are outside the timer. Prefill includes the
first sampled token per request. Decode throughput counts the next eight
tokens per request. Run repeatedly with the same weights and thread count.


## Verification

```sh
cmake --build build --config Release --target minlm-verify --parallel
./build/bin/minlm-verify /path/to/Qwen3-0.6B tests/qwen3-0.6b-reference.json
./build/bin/minlm-verify /path/to/MiniCPM5-1B tests/minicpm5-1b-reference.json
```

The verifier compares tokenizer IDs, decoded text, chat template tokens and
first-step logits against a fixed Transformers reference. The fixture records
the model and tokenizer SHA-256 hashes and reference package versions. The
logits were computed with CPU float32 and eager attention. The verifier uses
only the C++ standard library and local model files.

It also exercises prefix-page reuse and compares batch output against serial
output under a KV budget small enough to trigger preemption.
