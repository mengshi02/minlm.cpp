# Contributing to minlm.cpp

English and Chinese are both welcome. Please read the [code of conduct](CODE_OF_CONDUCT.md). For suspected vulnerabilities, follow [SECURITY.md](SECURITY.md).

## Report a bug or propose a change

Search [existing issues](https://github.com/mengshi02/minlm.cpp/issues) first. Include the revision, OS, CPU, compiler, model revision, weight format, command and a small example showing expected and actual behavior. For stdio problems, a sanitized JSONL exchange is useful. Keep credentials, private prompts and model weights out of the repository.

## Build and verify

Use CMake 3.16+ and a C++20 compiler. From the repository root, run the commands below, replacing the model path with a local directory.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --target minlm minlm-verify --parallel
./build/bin/minlm-verify /path/to/Qwen3-0.6B tests/qwen3-0.6b-reference.json
```

Match each reference file to its checkpoint. For Qwen3.5 images, use the [vision benchmark](README.md#single-image-benchmark) with cache mode `compare`. For protocol changes, exercise the affected Python scripts in [tests](tests/) and include a minimal regression case.

## Submit a pull request

- Start a branch from `main`. Keep changes focused and preserve the single-file C++20 build and portable CPU path.
- Describe the problem, the change, any compatibility impact and what you verified. Mention unavailable checkpoints or platforms.
- For performance work, compare Release builds with the same model, precision, thread count, batch settings, prompt and generation length. Report warmup and cache settings, repeated timings and output differences. Separate prefill from decode.
- Update both READMEs when flags, model support or JSONL fields change. Run `git diff --check` before submitting.

Contributions are distributed under the project's [MIT license](LICENSE). Only submit material you have the right to share.

## 中文贡献指南

欢迎使用中文或英文。请遵守[行为准则](CODE_OF_CONDUCT.md)，疑似漏洞请按[安全报告流程](SECURITY.md)处理。

1. 先查阅已有 Issue。报告问题时附上版本、系统、CPU、编译器、模型版本和精度、启动命令、最小复现、预期及实际结果。请移除敏感信息和模型权重。
2. 从 `main` 创建分支，保持改动聚焦，保留单文件 C++20 构建和跨平台 CPU 路径。按上方命令构建，参考数据与模型需匹配。视觉改动使用[单图基准](README.zh-CN.md#单图基准测试)的 `compare` 模式验证。
3. 在 PR 中说明改动原因、兼容性、测试结果和未覆盖范围。性能对比请固定模型、精度、线程、批次、输入及生成长度，报告预热与缓存设置、重复测量结果及输出差异，分别列出预填充和解码表现。
4. 涉及参数、模型支持或协议变化时同步更新双语 README，提交前运行 `git diff --check`。请确认有权按项目的 [MIT 许可证](LICENSE)共享所提交的内容。
