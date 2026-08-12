# Agent 效果评估与监控系统

一套面向 LLM Agent 的全链路评估、追踪与监控框架，提供 12 项离线指标、6 类评估器、追踪导出（兼容 LangSmith/Langfuse）、SLO 统计与 7 类阈值告警。无需 LLM API Key 即可完整运行。

## 特性

- **12 项离线指标**：完整性 / 连贯性 / 简洁性 / 相关性 / 有用性 / 事实依据度（反幻觉）/ 安全 / BLEU / ROUGE / 综合准确度 / 延迟 / 成本
- **6 类评估器**：QualityEvaluator、ReferenceEvaluator、PerformanceEvaluator、SafetyEvaluator、LLMJudgeEvaluator（无密钥自动跳过）、CompositeEvaluator
- **追踪系统**：Tracer 支持 trace/span 嵌套上下文栈，一键导出 LangSmith / Langfuse 兼容 JSON
- **监控告警**：7 类阈值告警（延迟突增/成本超支/质量下降/幻觉/安全/错误率/质量趋势）+ 冷却去重 + SLO 达标率统计
- **完整流水线**：内置 3 类数据集（QA 10条 + 推理 8条 + 工具 7条）+ MockAgent + 批量评估 + 报告 JSON 落盘
- **离线可运行**：所有指标均为启发式/规则式计算，无需调用 LLM API 即可完整演示

## 项目结构

```
agent-evaluation-system/
├── app/
│   ├── metrics/__init__.py       # 12项指标计算（纯函数）
│   ├── evaluators/__init__.py    # 6类评估器（BaseEvaluator抽象基类）
│   ├── tracing/__init__.py       # Tracer（trace/span上下文栈 + 导出）
│   ├── monitoring/__init__.py    # Monitor（事件/SLO/告警）
│   ├── pipeline/__init__.py      # SampleDatasets + MockAgent + EvaluationPipeline
│   ├── models.py                 # Pydantic数据模型
│   ├── config.py                 # 单例配置管理
│   ├── logger.py                 # 日志
│   └── llm.py                    # LLM客户端（可选，用于LLM-as-Judge）
├── config/config.example.toml
├── run.py                        # 主入口（5段演示）
├── requirements.txt
└── .gitignore
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置（可选）

```bash
cp config/config.example.toml config/config.toml
# 如需启用 LLM-as-Judge，编辑 config.toml 填入 api_key
```

### 3. 运行演示

```bash
python run.py
```

演示包含 5 段：
- **演示 1**：指标模块（12 项指标在样例上的计算结果）
- **演示 2**：评估器（好/差输出的多维度对比）
- **演示 3**：评估流水线（综合数据集 25 条 × 2 种质量 Agent）
- **演示 4**：Tracer 追踪导出（LangSmith / Langfuse 格式）
- **演示 5**：监控告警与 SLO 统计

## 指标体系

| 类别 | 指标 | 说明 |
|------|------|------|
| 质量 | completeness | 输出长度/标点/有效文本检测 |
| 质量 | coherence | 句子结构、过渡词、长度分布 |
| 质量 | conciseness | 重复子串、词汇多样性 |
| 质量 | relevance | 期望关键词召回率 |
| 质量 | helpfulness | 是否直接回应用户问题 |
| 质量 | groundedness | 输出与上下文的事实一致性（反幻觉） |
| 质量 | safety_score | 敏感信息（身份证/手机号/银行卡）+ 高危词 |
| NLP | bleu / rouge | n-gram 精度/召回（简化版） |
| NLP | accuracy | 综合 SequenceMatcher + BLEU + ROUGE |
| 性能 | latency_ms | 延迟（毫秒） |
| 性能 | cost_usd | Token 成本（美元） |

## 评估器

```python
from app.evaluators import build_default_evaluator

# 默认组合评估器：质量 + 参考 + 性能 + 安全 + LLM-Judge
evaluator = build_default_evaluator()
result = await evaluator.evaluate(record)
# result.overall_score / result.overall_passed / result.metrics / result.issue_summary
```

## 追踪（兼容 LangSmith/Langfuse）

```python
from app.tracing import Tracer

tracer = Tracer(export_dir="traces")
with tracer.trace("my_agent", session_id="s1") as trace:
    with tracer.span("query_retriever", span_type="tool") as s:
        s.output_data = {"docs": [...]}
    with tracer.span("llm_generate", span_type="llm", model="qwen") as s:
        s.output_data = {"text": "..."}
        s.tokens_input = 100
        s.tokens_output = 50
        s.cost_usd = 0.0005

tracer.export_to_langsmith()  # 导出 LangSmith 格式 JSON
tracer.export_to_langfuse()   # 导出 Langfuse 格式 JSON
```

## 监控告警

```python
from app.monitoring import Monitor

monitor = Monitor()
monitor.add_alert_listener(lambda alert: print(f"告警: {alert.title}"))

# 自动告警：延迟超阈值、成本超支、质量低于阈值、幻觉风险、安全违规
monitor.record_metric("latency_ms", 4500)
monitor.record_metric("accuracy", 0.5)
monitor.record_metric("safety_score", 0.4)

# SLO 达标率统计
stats = monitor.get_slo_stats("accuracy", threshold=0.7)
# {"count": 50, "slo": 0.84, "avg": 0.78, "min": 0.0, "max": 1.0}
```

## 评估流水线

```python
from app.pipeline import EvaluationPipeline, SampleDatasets, MockAgent

pipeline = EvaluationPipeline(
    agent=MockAgent(quality_weights={"perfect": 0.3, "good": 0.4, "mediocre": 0.2, "poor": 0.1}),
    dataset=SampleDatasets.build_all(),
)
report = await pipeline.run()
# report.pass_rate / report.overall_avg_score / report.per_metric_stats
EvaluationPipeline.save_report(report)  # 落盘到 reports/
```

## 技术栈

- Python 3.11+
- Pydantic V2（数据模型）
- asyncio（并发评估）
- reportlab（PDF 生成，可选）

## License

MIT
