# minlm.cpp v1.2.0

## Highlights

- **Small-batch INT8 inference** shares weight conversions across tokens and avoids padding eligible batches of 5–8 tokens to 16. The kernels use portable C++20 and work with existing INT8 checkpoints.
- **Experimental N-gram speculative decoding** uses the last 3–12 tokens to find one candidate in the request history. The model verifies it alongside the current token. Qwen3.5 can restore its recurrent state after a miss without repeating the forward pass.
- **Regression testing** adds `python3 tests/ngram.py MODEL_DIR` to compare greedy output and decode throughput with speculation off and on.

## Usage

Add `--ngram --temperature 0 --batch-size 1` to try speculative decoding. It is off by default. Repetitive edits and tool calls may benefit, while other workloads can slow down. Floating-point rounding in batched inference can affect close token choices.

## 中文摘要

- **小批量 INT8 推理**在多个 Token 间复用权重转换结果，符合条件的 5～8 Token 批次无需补齐到 16。沿用标准 C++20，已有 INT8 模型无需重新量化。
- **实验性 N-gram 投机解码**在请求历史中匹配最近 3～12 个 Token，每次验证一个候选。预测失败时，Qwen3.5 可恢复循环状态，无需重新计算。
- 使用 `--ngram --temperature 0 --batch-size 1` 开启，默认关闭。重复性代码修改和工具调用可能受益，其他任务可能变慢。批量浮点运算的舍入差异可能影响分数接近的候选排序。

[Build and usage](https://github.com/mengshi02/minlm.cpp/blob/v1.2.0/README.md) · [中文使用说明](https://github.com/mengshi02/minlm.cpp/blob/v1.2.0/README.zh-CN.md)

# minlm.cpp v1.1.0

## Highlights

- **Qwen3.5-4B and 9B** support text, single-image questions, follow-ups and native tool calls. Pass a P6 PPM file with `--image` or use `image_path` on the first turn of a stdio session.
- **Mixed precision** keeps Qwen3.5 vision weights in BF16 and quantizes text matrices to INT8. Existing text-only conversions still work for text. For images, run `quantize` on the original multimodal checkpoint and choose a new output directory.
- **CPU inference** now batches hybrid prefill, fuses Gate/Up/SwiGLU, reuses attention buffers and speeds up INT8 matrix-vector products with portable C++20.
- **Diagnostics** add per-request time to first token, prefill and decode throughput, and cache reuse to `--stdio --stats`. The Qwen3.5 vision benchmark compares answers and timings with and without session caching.

## Migration from v1.0

MiniCPM-V support, `--max-slices` and the `image_crops` counter have been removed. The vision benchmark no longer takes a slice count. MiniCPM5 text and tool support remain available.

## 中文摘要

- **Qwen3.5-4B 和 9B** 支持文本推理、单图理解、多轮追问和原生工具调用。使用 `--image` 传入 P6 PPM 图片，或在 stdio 会话首轮使用 `image_path`。
- **混合精度量化** 将文本矩阵转换为 INT8，视觉权重保留 BF16。已有纯文本量化目录仍可用于文本推理。使用图片时，请从原始多模态权重重新量化到新目录。
- **CPU 优化** 包括混合注意力批量预填充、Gate/Up/SwiGLU 融合、注意力缓冲区复用以及跨平台 INT8 矩阵向量乘法优化。
- **性能诊断** 支持通过 `--stdio --stats` 查看每次请求的首 Token 延迟、预填充和解码吞吐量及缓存复用量。Qwen3.5 视觉基准支持对比会话缓存开关下的答案和耗时。

## 从 v1.0 升级

移除 MiniCPM-V、`--max-slices` 和 `image_crops` 指标。视觉基准命令不再接收切片数量参数。MiniCPM5 的文本推理和工具调用保持可用。

[Build and usage](https://github.com/mengshi02/minlm.cpp/blob/v1.1.0/README.md) · [中文使用说明](https://github.com/mengshi02/minlm.cpp/blob/v1.1.0/README.zh-CN.md) · [Full diff](https://github.com/mengshi02/minlm.cpp/compare/v1.0...v1.1.0)

# minlm.cpp v1.0

The first source release of minlm.cpp runs local language and vision models on CPU from a single C++20 source file. Build with CMake and supply your own model weights.

## Highlights

- **Model support** covers Qwen3-0.6B, OLMoE-1B-7B-0125-Instruct, MiniCPM5 and MiniCPM-V-4.7-1B.
- **Agent sessions** support first-turn `system_prompt`, cancellation by request ID and token counts on generation completion. Cancellation preserves earlier turns and other requests. Outstanding IDs must be unique.
- **MiniCPM5 tools** share a system message with instructions and support `<tool_def_sep>`. Tool parsing is isolated from the stdio loop. Native tool calling remains limited to MiniCPM5.
- **Generation controls** include `--top-p`, `--top-k`, `--thinking` and `--no-thinking`. Thinking defaults to off. Qwen3, MiniCPM5 and MiniCPM-V support per-request `enable_thinking`.
- **Startup and memory** include default warmup for interactive and stdio sessions, `--no-warmup` and optional `--memory-utilization` for sizing the paged KV cache. The estimate uses peak resident memory and leaves 5% of the remaining budget in reserve. It does not cap actual process memory.

## 中文摘要

- **模型支持**覆盖 Qwen3-0.6B、OLMoE-1B-7B-0125-Instruct、MiniCPM5 和 MiniCPM-V-4.7-1B。支持直接加载 SafeTensors、单图对话及文本模型 INT8 量化。
- **会话管理**支持首轮系统指令、按请求 ID 取消，以及在生成结束时返回输入与输出 Token 数。取消保留已有历史和其他请求，未完成的请求 ID 必须唯一。
- **工具调用**将 MiniCPM5 系统指令与工具定义合并为一条消息，支持指定工具定义插入位置。工具解析与通信层分离，本版仅 MiniCPM5 支持原生工具调用。
- **生成控制**新增 Top-P、Top-K 和思考开关。思考默认关闭，支持在单次请求中覆盖启动设置，OLMoE 除外。
- **内存管理**支持启动预热和按进程预算估算 KV 缓存容量。自动模式依赖预热，与手动 KV 预算互斥。页数据按需分配，容量估算无法保证系统始终有足够的可用内存。

[Build and usage](https://github.com/mengshi02/minlm.cpp/blob/v1.0/README.md) · [中文使用说明](https://github.com/mengshi02/minlm.cpp/blob/v1.0/README.zh-CN.md)
