# minlm.cpp

[English](README.md) | [简体中文](README.zh-CN.md) | [v1.2.0](CHANGELOG.md)

[贡献指南](CONTRIBUTING.md) · [安全报告](SECURITY.md) · [行为准则](CODE_OF_CONDUCT.md) · [MIT 许可证](LICENSE)

**M**icro **I**nference **N**ode for **L**anguage **M**odels（语言模型微型推理节点）—— 一个面向现代 Agent 与多模态场景的、单文件零依赖系统级推理节点。

使用 **C++20**，无需第三方运行库，`minlm.cpp` 便将现代大模型服务引擎的核心架构浓缩进了一个自包含的代码库中：

- **分页 KV 缓存与连续批处理。** 基于块的 KV 内存管理，支持前缀缓存复用（Prefix Caching）、请求抢占（Preemption）以及分块预填充（Chunked Prefill）。
- **原生零转换权重加载。** 直接解析 Hugging Face 原始权重（支持分片文件与内置 INT8 量化）及 `tokenizer.json`。
- **多模态与 MoE 架构支持。** 内置纯 CPU 视觉编码器（Qwen3.5）以及 Top-K 专家路由分发（`OLMoE`）。
- **Agent 原生 JSONL 协议。** 支持多路并发复用的有状态 `stdio` 进程间通信，内置多轮会话缓存与原生 `tool_call` / `tool_result` 工具调用闭环。


## 构建

安装 CMake 3.16 或更新版本，以及支持 C++20 的编译器：Linux 上使用 GCC 或 Clang，macOS 上使用 Apple Clang，Windows 上使用 Visual Studio 2022 的 C++ 工具链。

在三个平台的项目目录下均执行以下命令。

```sh
cmake -S . -B build
cmake --build build --config Release --parallel
```

可执行文件在 Linux 和 macOS 上为 `build/bin/minlm`，在 Windows 上为 `build/bin/minlm.exe`。多语言输入输出请使用 UTF-8 终端；Windows 命令提示符下请先执行 `chcp 65001`。

## 对话

将可执行文件指向本地的 Qwen3-0.6B、OLMoE-1B-7B-0125-Instruct、Qwen3.5-4B、Qwen3.5-9B 或 MiniCPM5 目录。目录中需包含 `config.json`、`tokenizer.json`，以及 `model.safetensors` 或 SafeTensors 索引文件及其全部分片。程序会根据配置自动选择模型和对话模板。

```sh
./build/bin/minlm /path/to/Qwen3-0.6B --temperature 0 --max-tokens 128
./build/bin/minlm /path/to/OLMoE-1B-7B-0125-Instruct --context 256 --temperature 0 --max-tokens 64
./build/bin/minlm /path/to/MiniCPM5 --context 512 --temperature 0 --max-tokens 128
./build/bin/minlm /path/to/MiniCPM5 --temperature 0.7 --top-p 0.9 --top-k 40
```

每行输入一条消息。使用 `/reset` 清空会话，使用 `/quit` 退出。默认上下文为 2,048 token，可用 `--context` 修改，`--threads` 设置 CPU 线程数。需要为回复腾出空间时，会丢弃较早的完整轮次。`temperature` 为 0 表示贪心解码。所有模型权重都会加载到内存中，官方 OLMoE 权重本身约占 13.8 GB。

采样默认值为 `--temperature 0.6 --top-p 0.95 --top-k 20`。Top-K 接受正整数，Top-P 取值范围为 (0, 1]，在前 K 个候选中按累计概率筛选。`--temperature 0` 使用贪心解码，跳过这两项筛选。

使用 `--ngram --temperature 0` 开启单请求投机解码（批大小为 1），默认关闭。引擎在已有文本中匹配最近 3～12 个 Token，每次验证 1 个候选，适合重复内容较多的代码修改。批量浮点运算的舍入差异可能影响分数非常接近的候选排序。

用 `--thinking` 开启思考，`--no-thinking` 关闭（默认）。支持 Qwen3、Qwen3.5、MiniCPM5，OLMoE 开启时会报错。stdio 的 `generate` 和 `tool_result` 可用布尔字段 `enable_thinking` 仅覆盖本次请求，省略时使用启动参数。思考内容通过原有 `delta` 事件输出，带有 `<think>` 标记。生成的思考 Token 也占用 `max_tokens`，请为最终答案留出空间。

交互模式和 `--stdio` 默认在首次提示或发送 `ready` 前做一次文本预热。可用 `--no-warmup` 关闭。批处理和单次图片推理默认跳过预热，启用自动内存估算时除外。运行 `python3 tests/warmup.py MODEL_DIR` 可对比启动、请求到首个 `delta` 和总耗时。

## 图像输入

传入一张 8 位二进制 RGB PPM（P6）文件和一个问题，即可进行单图生成。

```sh
./build/bin/minlm /path/to/Qwen3.5-4B-INT8-Vision \
  --image photo.ppm --prompt "Describe this image." --threads 8 --temperature 0
```

Qwen3.5-4B 和 9B 使用相同的图片入口。程序按 32 像素对齐尺寸，大图会缩小到最多 512 个视觉 token。请为图片、问题和回答预留上下文。

```sh
./build/bin/minlm quantize /path/to/Qwen3.5-4B /path/to/Qwen3.5-4B-INT8-Vision --dtype int8
./build/bin/minlm /path/to/Qwen3.5-4B-INT8-Vision --image photo.ppm --prompt "描述这张图片" --context 2048
```

## 基于 stdio 的 JSONL

启动一个 `minlm` 子进程，并保持其 stdin 和 stdout 打开。模型只加载一次。发送请求前，先等待 `{"event":"ready","protocol":1}`。使用 UTF-8 编码的 JSON 对象，每行一个。从 stdout 读取协议消息，从 stderr 读取诊断信息。

```sh
./build/bin/minlm /path/to/Qwen3-0.6B --stdio --batch-size 4 --context 512
```

```jsonl
{"id":"1","method":"generate","session_id":"chat","system_prompt":"Answer briefly.","prompt":"My cat is called Luna.","max_tokens":32}
{"id":"2","method":"generate","session_id":"chat","prompt":"What is my cat called?"}
{"id":"3","method":"reset","session_id":"chat"}
```

生成时会先输出零个或多个带 `text` 字段的 `delta` 事件，然后输出 `done`，其中 `finish_reason` 为 `eos`、`max_tokens`、`context_limit` 或 `cancelled`。非法请求会返回带 `message` 的 `error` 事件；无法恢复 ID 的请求返回 `"id":null`。响应会回显请求中的字符串或数字 `id`。单轮请求可省略 `session_id`。`reset` 会释放会话历史并返回 `reset` 事件。

首轮 `generate` 可传入字符串 `system_prompt`。后续轮次自动复用已编码的系统指令，裁剪历史时仍保留。需要更换时先发送 `reset`。取消首轮不会保存系统指令。

每次生成的 `done` 事件都包含两个顶层字段。`prompt_tokens` 统计裁剪后拼装的完整输入，包含模板、系统指令、工具、图片和缓存复用的 Token。`completion_tokens` 统计生成的 Token，不含停止符。排队时取消两项均为零，预填充期间取消仍按已拼装的完整输入计数。

在 stdio 模式下，`--batch-size` 默认为 1。调高后可让相互独立的请求共享一个调度器并交错输出事件，请使用不同的请求 ID 在 stdout 上区分响应。同一 `session_id` 的请求和 `reset` 按输入顺序执行。stdin EOF 会先处理完队列中的工作再退出。推理过程中的致命错误会终止进程。`--stdio` 与 `--batch` 是两种独立的模式。

发送 `{"id":"stop","method":"cancel","target_id":1}` 可取消排队中或运行中的 `generate` 和 `tool_result`。即使批次已满，取消也会在下一次调度间隙处理。未结束的请求 ID 必须唯一，`target_id` 的类型和写法须与原 ID 一致。

取消成功时先返回 `{"id":1,"event":"done","finish_reason":"cancelled","prompt_tokens":28,"completion_tokens":3}`，再返回 `{"id":"stop","event":"done","cancelled":true}`。目标不存在、已结束或为 `reset` 时返回 `"cancelled":false`。已输出的文本仍然可见，本轮不写入历史，之前的对话和其他请求保持不变。

### stdio 上的工具调用

Qwen3.5-4B 和 9B 默认将工具定义放在系统指令之前。

MiniCPM5 将系统指令和工具定义放在同一条 system 消息中。默认在指令后加两个换行再附上工具定义。若 `system_prompt` 包含 `<tool_def_sep>`，则用工具定义替换该标记。

以文本模式启动 MiniCPM5，并给工具定义和结果留足上下文。

```sh
./build/bin/minlm /path/to/MiniCPM5 --stdio --context 2048 --temperature 0
```

在带 session ID 的 `generate` 请求上声明函数。定义使用下面展示的 `type: "function"` 与 `function` 结构。定义在当前会话内持续有效；在没有待处理结果时，可通过后续的 `generate` 请求替换。

```jsonl
{"id":1,"method":"generate","session_id":"weather","prompt":"Call get_weather for Paris, then report the result.","tools":[{"type":"function","function":{"name":"get_weather","description":"Look up weather for a city.","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]}
```

服务端解析完整的 Qwen3.5 或 MiniCPM5 XML 工具调用，并用服务端分配的 ID 上报。调用之外的答案文本仍以 `delta` 事件流式输出。

```jsonl
{"id":1,"event":"tool_call","call_id":"call-1","name":"get_weather","arguments":{"city":"Paris"}}
{"id":1,"event":"done","finish_reason":"tool_calls","prompt_tokens":240,"completion_tokens":20}
```

等待 `done` 事件。调用方按 schema 校验并转换参数字符串、执行函数，并在单个请求中为每个待处理调用各发送一个结果。请使用服务端返回的 ID。结果内容可以是字符串或 JSON 值。服务端按 ID 匹配，并按调用顺序渲染结果。

```jsonl
{"id":2,"method":"tool_result","session_id":"weather","results":[{"call_id":"call-1","content":{"temperature_c":17,"conditions":"light rain"}}]}
```

随后模型可以作答，或继续发起更多工具调用。调用及其结果都会保留在对话历史中。普通回答以常规的 `done` 事件结束。`reset` 会清空工具定义和待处理调用。未知函数、未知或缺失的必填参数、畸形 XML、意外的结果 ID 以及不完整的结果集都会返回 `error` 事件。工具执行和完整的 schema 校验由调用方负责。

### stdio 上的图像对话

使用 `--stdio` 启动 Qwen3.5，并在新会话第一个请求的 `image_path` 中传入本地 P6 图像路径。相对路径相对于 minlm 进程的工作目录解析。

```jsonl
{"id":1,"method":"generate","session_id":"photo","image_path":"/path/to/photo.ppm","prompt":"What is in this image?"}
{"id":2,"method":"generate","session_id":"photo","prompt":"What color is it?"}
{"id":3,"method":"reset","session_id":"photo"}
```

后续请求会复用该会话中保留的图像特征。裁剪较早的回复时，初始图像消息仍会保留在上下文中。`reset` 会释放该会话的图像与历史，并允许换用其他图像。

使用 `--stdio --stats` 时，生成请求的 `done` 事件包含 `cached_tokens`（复用量）、`prefill_tokens`（实际计算量）、`ttft_ms`（开始解析请求到首个生成 token，含排队）、`prefill_tokens_per_second`（首次前向到首个生成 token）和 `decode_tokens_per_second`（首个到最后一个生成 token，不计首个）。无法计算的速率为 `null`。工具执行耗时由调用方记录。

Qwen3.5 的 stdio 模式还会保存每个会话已计算的 prompt 前缀，连同其分页 KV 和循环状态。下一轮若新的 token 化 prompt 以保存的前缀开头，就复用该状态；历史裁剪后若前缀不匹配，则重新做完整 prefill。该缓存最多保留四个空闲会话，并在 KV 页压力下淘汰最旧的条目。`reset` 会释放保存的前缀。使用 `--no-session-cache` 可在相同图像特征下测量完整 prefill 基线。使用 `--stats` 时，`session_reused_tokens` 和 `session_cache_evictions` 分别报告解码器前缀复用和缓存淘汰情况；`image_encodes` 统计跨请求编码的图像数；`image_tokens` 统计它们产生的视觉 token 数。复用缓存嵌入的后续请求不会增加这些计数。

## 单图基准测试

使用带标准答案的 P6 图片测试 Qwen3.5-4B 或 9B。基准程序采用贪心解码，每张图片只编码一次。

```sh
cmake --build build --config Release --target minlm-vision-bench
./build/bin/minlm-vision-bench /path/to/Qwen3.5-4B-INT8-Vision cases.json 8 2048 32 compare
```

可选参数依次为线程数、上下文长度、每轮最大生成 token 数和缓存模式。`on`（默认）复用会话前缀，`off` 重新计算完整输入，`compare` 对比两种模式的答案和结束原因，不一致时返回状态码 2。图片路径相对于 JSON 清单所在目录解析。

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

每轮输出一条 JSONL，记录答案、去除首尾空白后的精确匹配结果、视觉 token 数、会话复用量及各阶段耗时。首轮延迟包含视觉编码，排除模型加载和文件读取。`compare` 模式将同一次视觉编码耗时计入双方首轮。最后按缓存模式和轮次汇总匹配数及首段文本延迟 P50/P95。

## INT8 权重

先将本地 BF16 或 F32 模型目录转换一次，然后让常规推理命令指向新目录。输出目录必须不存在。

```sh
./build/bin/minlm quantize /path/to/OLMoE-BF16 /path/to/OLMoE-INT8 --dtype int8
./build/bin/minlm /path/to/OLMoE-INT8 --context 128 --threads 6
```

Qwen3.5-4B 和 9B 将文本矩阵量化为 INT8，视觉权重保留 BF16，深度卷积权重保持原始精度。旧版纯文本 INT8 目录仍可用于文本推理。图片输入需要从原始多模态模型重新量化到新目录。

转换器会写出 SafeTensors 文件：矩阵权重为对称的逐行 INT8 量化，并附带独立的 F32 scale 张量；一维张量保持原始精度。加载器会自动识别 minlm 的布局。转换时一次读取一个张量；推理时转换后的权重会直接载入内存。

## 批量生成

传入一个 UTF-8 文件，每行一个相互独立的 prompt。使用 `--batch -` 可从 stdin 读取 prompt。答案按输入顺序编号。

```sh
./build/bin/minlm /path/to/Qwen3-0.6B --batch prompts.txt --batch-size 4 \
  --batch-tokens 32 --context 512 --kv-mib 224 --stats
```

- `--batch-size` 限制同时活跃的请求数。`--batch-tokens` 限制每个调度步计算的 token 数，且不得小于 batch size。
- `--memory-utilization 0.8` 将物理内存的 80% 作为进程预算。取值范围为 (0, 1]，与 `--kv-mib`、`--no-warmup` 互斥。启用后所有模式都会在创建正式页池前预热预填充和解码。进程预算扣除峰值驻留内存后，留出 5% 余量，其余按整页计算容量。Linux 下若检测到 cgroup 内存上限，则按该上限与物理内存的较小值计算预算。实际用量过高可能触发交换或内存不足。若不足一个完整上下文则启动失败。加 `--stats` 可查看内存和单页大小（字节）及 `kv_pages`。页数据仍按需分配。启动估算无法强制限制进程内存。Qwen3.5 会加载可用的视觉权重，但不会模拟图片编码，处理图片或高并发时请多留余量。
- `--kv-mib` 限制 KV 张量的存储。默认情况下，页池能为配置上下文上限下的单条序列提供足够的页，页按需分配。设置更大的预算可以让更多请求常驻内存。
- `--stats` 将已计算 token 数、复用的前缀 token 数、抢占次数与峰值活跃请求数打印到 stderr。

## 实现

引擎读取 BF16 或 F32 SafeTensors 权重，实现字节级 BPE、Unicode 归一化、CPU transformer 前向计算和采样。Qwen3 使用稠密的 SwiGLU 前馈块。OLMoE 使用 top-k 路由：先将选中专家的 gate 与 up 投影一起分发，再将其 down 投影一起分发，最后按 router 权重合并专家输出。对话和批量生成使用同一引擎，并在请求之间共享完整的 16 token 前缀页。非活跃页在淘汰前可复用。页池满时，引擎可以挂起较新的请求、释放其页，并在容量释放后依据其 token 历史恢复执行。

批量生成从 `LLMEngine::generate` 开始。流式对话使用 `LLMEngine::add_request` 和 `LLMEngine::step`，在 token 到达时立即输出。`LLMEngine` 负责连接 `Scheduler` 与 `ModelRunner`。调度器负责接纳、组批和抢占请求，runner 执行模型并采样 token。每个 `Sequence` 持有一个由共享 `BlockManager` 支撑的 `KvBlockTable`。引擎会在活跃请求之间交错执行 prefill 和 decode。prefill 可在其调度配额内预留多个 KV 页，每次前向最多处理 64 token；可用页较少时会回退到更小的分块。连续且已就绪的 decode 请求在已预留 KV 空间的情况下，共享同一投影和前馈批处理，同时各自关注自己的 token 历史。CPU 后端会跨层、跨调度步复用 prefill 和专家缓冲区。统计信息包括多 token prefill 分块数、最大分块大小，以及多请求 decode 批次的数量。

## CPU 基准测试

```sh
c++ -std=c++20 -O3 -pthread tests/bench.cpp -o minlm-bench
./minlm-bench /path/to/Qwen3-0.6B 4
```

测量 32 token 和 256 token 的 prompt，分别使用 1 个和 4 个独立请求。模型加载和分词不计入计时。prefill 耗时包含每个请求首个采样 token。decode 吞吐统计每个请求接下来的 8 个 token。请使用相同的权重和线程数反复运行。

## 验证

```sh
cmake --build build --config Release --target minlm-verify --parallel
./build/bin/minlm-verify /path/to/Qwen3-0.6B tests/qwen3-0.6b-reference.json
./build/bin/minlm-verify /path/to/MiniCPM5-1B tests/minicpm5-1b-reference.json
```

验证器会将 tokenizer ID、解码文本、对话模板 token 和首步 logits 与固定的 Transformers 参考结果进行比对。fixture 中记录了模型与 tokenizer 的 SHA-256 哈希以及参考实现的包版本。logits 由 CPU float32 与 eager attention 计算得到。验证器只使用 C++ 标准库和本地模型文件。

它还会测试前缀页复用，并在小到足以触发抢占的 KV 预算下，将批量输出与串行输出进行对比。
