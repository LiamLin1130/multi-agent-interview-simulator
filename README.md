# Multi-Agent Interview Simulator / 多 Agent 面试模拟系统

一个面向秋招和社招准备的多 Agent 应用：读取候选人简历，让技术一面、技术二面、HR 面试官与候选人 Agent 展开多轮对话，并从多组并发模拟中生成结构化评分、薄弱点分析和简历改写建议。

## 为什么不是简单的 Chatbot

- **角色化 Agent**：三类面试官拥有独立人设、Prompt、上下文和评价标准
- **轮次接力**：上一轮总结注入下一轮，使问题逐步深入，而不是三段孤立对话
- **并发对照实验**：通过 `asyncio` 同时运行多组完整面试，降低单次采样的偶然性
- **模型路由**：统一 Provider 抽象按角色选择不同模型，兼顾推理质量和成本
- **结构化评估**：Pydantic 约束评分、优势、短板和录用建议，并输出 JSON/Markdown
- **可观测性**：实时终端展示、完整对话回放、Token 统计和成本估算

## 架构

```text
简历 PDF/Markdown/TXT
        │
        ▼
  Resume Parser ──────> 简历摘要
        │                  │
        ▼                  ▼
┌──────────────────────────────────────┐
│ Dispatcher（并发控制）               │
│  ├─ Group 1: 技术一面 → 二面 → HR   │
│  ├─ Group 2: 技术一面 → 二面 → HR   │
│  └─ Group N: 技术一面 → 二面 → HR   │
└──────────────────────────────────────┘
        │
        ▼
跨组综合报告 + 简历弱点分析 + 成本统计
```

## 快速开始

要求 Python 3.10+。默认配置只使用 DeepSeek。

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
python main.py --resume ./resume.pdf --groups 2
```

`.env` 中至少配置 `DEEPSEEK_API_KEY`。如果需要其他兼容 OpenAI API 的服务，在 `config.yaml` 中添加 Provider 并修改角色映射即可。

## 使用方式

```bash
# 单组面试，实时展示
python main.py --resume ./resume.pdf

# 三组并发面试
python main.py --resume ./resume.pdf --groups 3

# 安静模式，只查看最终结果
python main.py --resume ./resume.pdf --groups 2 --quiet

# 回放某次面试
python main.py --replay ./output/<run>/group_1_<timestamp>

# 基于已有记录重新分析简历
python main.py --analyze ./output/<run> --resume ./resume.pdf
```

## 输出

每次运行会在 `output/<timestamp>/` 生成：

- 每轮完整对话和面试官结构化评价
- 每组综合评价报告
- 跨组一致性与最终录用建议
- 简历弱点、优势及逐条改写建议
- 按 Agent 角色统计的 Token 用量和成本

`output/` 默认被 Git 忽略，避免简历和面试内容被意外公开。

## 模型路由示例

```yaml
role_model_mapping:
  interviewer_round1:
    provider: deepseek
    model: deepseek-reasoner
  candidate:
    provider: deepseek
    model: deepseek-chat
```

## 测试

```bash
pip install -r requirements-dev.txt
pytest -q
```

## 技术栈

Python、asyncio、LLM API、Multi-Agent、Pydantic、Rich、PyYAML、Tenacity、GitHub Actions。

## 项目结构

```text
agents/          # 候选人和面试官 Agent
models/          # Provider 抽象与结构化数据模型
orchestrator/    # 会话编排、并发控制、结果汇总
display/         # 实时展示、回放、弱点分析
utils/           # 简历解析和日志
prompts/         # 各角色 Prompt
```

## 隐私提示

简历内容会发送给你在 `config.yaml` 中配置的模型服务商。请在运行前确认其隐私政策，并避免上传不必要的敏感信息。

## License

MIT

