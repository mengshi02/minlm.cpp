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
