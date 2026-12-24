# Security policy

## Reporting a vulnerability

**Do not publish vulnerability details in an issue, pull request or discussion.** This repository currently has no dedicated private reporting channel. To arrange one, open a [public contact request](https://github.com/mengshi02/minlm.cpp/issues/new) titled `Security contact requested` and mention `@mengshi02`. Include only a request to coordinate privately. Do not include technical details, attachments, contact information or credentials. Wait until a private channel is agreed before sharing the report.

In private, provide the affected version or commit, platform, relevant configuration, impact and a minimal sanitized reproduction. Avoid sharing private inputs or full model weights. Coordinate disclosure with the maintainer so users can update before technical details become public.

## Scope and safe use

Include the affected release even if you cannot reproduce on `main`. This project does not promise a fixed response time or backports to older releases.

- Treat checkpoints, tokenizer files and image inputs as untrusted data. Run the process with only the file access it needs.
- Restrict access to stdio. A client can supply a local `image_path` that the process reads.
- Treat model-generated tool calls as proposals. The caller should validate names and arguments, enforce permissions and confirm sensitive actions before execution.

For ordinary bugs, see [CONTRIBUTING.md](CONTRIBUTING.md).

## 中文安全策略

**请勿在公开 Issue、PR 或讨论中披露漏洞细节。** 当前仓库没有专用私密报告渠道。请创建标题为 `Security contact requested` 的[公开联系请求](https://github.com/mengshi02/minlm.cpp/issues/new)，提及 `@mengshi02`，仅请求建立私下沟通渠道。不要公开技术细节、附件、联系方式或凭据。

商定私密渠道后，再提供受影响版本或提交、平台、相关配置、影响及脱敏的最小复现。不要发送私人输入或完整模型权重。请与维护者协调公开时间。项目不承诺固定响应时限或旧版修复回移。

运行时按最小权限授予文件访问权，谨慎处理外部模型、分词器和图片。限制 stdio 客户端访问，因为客户端可通过 `image_path` 指定本地文件。工具调用由调用方校验名称、参数和权限，执行敏感操作前应取得确认。普通问题请参阅[贡献指南](CONTRIBUTING.md)。
