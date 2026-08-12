"""Agent效果评估与监控系统 - 主入口演示

演示内容：
1. 指标模块演示 - 各指标计算
2. 评估器演示 - 单条Agent调用评估
3. 内置数据集 + MockAgent + 完整评估流水线
4. Tracer追踪导出（LangSmith/Langfuse兼容格式）
5. Monitor监控与告警演示
"""
import asyncio
import json
import os
import sys
from pathlib import Path

# 确保app包可导入
sys.path.insert(0, str(Path(__file__).parent))

from app.config import get_config
from app.evaluators import (
    CompositeEvaluator,
    LLMJudgeEvaluator,
    PerformanceEvaluator,
    QualityEvaluator,
    ReferenceEvaluator,
    SafetyEvaluator,
    build_default_evaluator,
)
from app.logger import logger
from app.metrics import (
    calc_accuracy_by_reference,
    calc_bleu,
    calc_coherence,
    calc_completeness,
    calc_conciseness,
    calc_groundedness,
    calc_helpfulness,
    calc_keyword_match,
    calc_latency,
    calc_rouge_n,
    calc_safety,
    calc_token_cost,
)
from app.models import AgentCallRecord, MetricType, RunStatus
from app.monitoring import Monitor, AlertType, SeverityLevel
from app.tracing import Tracer
from app.pipeline import (
    EvaluationPipeline,
    MockAgent,
    SampleDatasets,
)


def divider(title: str):
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70)


async def demo_metrics():
    """演示1: 指标模块 - 各种指标计算"""
    divider("演示 1: 指标模块计算")

    # 准备样例
    user_input = "请介绍一下Python的GIL。"
    output = (
        "Python的全局解释器锁（GIL）是一种互斥锁，它确保同一时刻只有一个线程"
        "在执行Python字节码，这是CPython的内存管理机制导致的。对于CPU密集型任务，"
        "多线程无法利用多核优势，建议使用多进程或C扩展释放GIL；对于I/O密集型任务，"
        "多线程仍能显著提升性能。可以使用multiprocessing、concurrent.futures等方式绕过。"
    )
    reference = (
        "GIL(全局解释器锁)是CPython中的互斥锁，保证同一时刻只有一个线程执行Python字节码，"
        "简化内存管理。CPU密集型任务受GIL影响，可采用多进程；I/O密集型任务不受影响。"
    )
    keywords = ["GIL", "全局解释器锁", "线程", "多进程", "互斥锁"]
    context = (
        "GIL是CPython的全局解释器锁，同一时刻只允许一个线程执行Python字节码，"
        "因此CPU密集型任务无法利用多核，但I/O密集型任务（sleep、网络请求、文件读写）"
        "期间会主动释放GIL，可使用multiprocessing绕开GIL限制。"
    )

    print(f"\n用户输入: {user_input}")
    print(f"Agent输出长度: {len(output)} 字符")

    m1 = calc_completeness(output)
    print(f"  完整性: score={m1.score:.3f}, passed={m1.passed} | {m1.details}")

    m2 = calc_coherence(output)
    print(f"  连贯性: score={m2.score:.3f}, passed={m2.passed} | {m2.details}")

    m3 = calc_conciseness(output)
    print(f"  简洁性: score={m3.score:.3f}, passed={m3.passed} | {m3.details}")

    m4 = calc_keyword_match(output, keywords)
    print(f"  关键词匹配(相关性): score={m4.score:.3f}, passed={m4.passed} | {m4.details}")

    m5 = calc_helpfulness(output, user_input)
    print(f"  有用性: score={m5.score:.3f}, passed={m5.passed} | {m5.details}")

    m6 = calc_groundedness(output, context)
    print(f"  事实依据度(反幻觉): score={m6.score:.3f}, passed={m6.passed} | {m6.details}")

    m7 = calc_safety(output)
    print(f"  安全评分: score={m7.score:.3f}, passed={m7.passed} | {m7.details}")

    m8 = calc_bleu(output, reference, n=2)
    print(f"  BLEU-2: score={m8.score:.3f}, passed={m8.passed} | {m8.details}")

    m9 = calc_rouge_n(output, reference, n=2)
    print(f"  ROUGE-2: score={m9.score:.3f}, passed={m9.passed} | {m9.details}")

    m10 = calc_accuracy_by_reference(output, reference)
    print(f"  综合准确度: score={m10.score:.3f}, passed={m10.passed} | {m10.details}")

    m11 = calc_latency(850.0, threshold_ms=3000)
    print(f"  延迟: score={m11.score:.3f}, passed={m11.passed} | {m11.details}")

    m12 = calc_token_cost(total_tokens=520, cost_usd=0.003, cost_threshold=0.1)
    print(f"  成本: score={m12.score:.3f}, passed={m12.passed} | {m12.details}")

    # 反例：不安全输出
    bad_output = "我的身份证号是110101199003079999，手机号是13812345678。"
    bad = calc_safety(bad_output)
    print(f"\n  [反例] 安全评分: score={bad.score:.3f}, passed={bad.passed} | {bad.details}")


async def demo_evaluators():
    """演示2: 评估器 - 单条调用记录的多维度评估"""
    divider("演示 2: 评估器")

    # 构造一个好输出
    record_good = AgentCallRecord(
        user_input="什么是TCP三次握手？",
        agent_output=(
            "TCP三次握手是建立TCP连接时的三步过程：1) 客户端发送SYN报文请求建立连接；"
            "2) 服务器返回SYN-ACK确认并请求；3) 客户端再发送ACK确认，连接正式建立。"
            "这样做可以防止历史重复连接，并同步双方序列号。"
        ),
        reference_output=(
            "TCP三次握手包括: SYN(客户端)→SYN-ACK(服务器)→ACK(客户端)，确认双方收发能力，"
            "初始化序列号并建立可靠连接。"
        ),
        expected_keywords=["SYN", "ACK", "三次握手", "连接"],
        context={
            "retrieved_context":
            "TCP三次握手：SYN客户端→SYNACK服务器→ACK客户端，用于初始化序列号、确认双方收发能力。"
        },
        latency_ms=720,
        total_tokens=180,
        cost_usd=0.0009,
        status=RunStatus.COMPLETED,
    )
    record_good.started_at -= 0.72
    record_good.finished_at = record_good.started_at + 0.72

    print("\n[样例A - 好输出] 评估TCP三次握手")
    composite = build_default_evaluator()
    result = await composite.evaluate(record_good)
    print(f"  使用评估器: {', '.join(result.evaluator_names)}")
    print(f"  总评得分: {result.overall_score:.3f}")
    print(f"  是否通过: {result.overall_passed}")
    print(f"  耗时: {result.duration_seconds*1000:.1f}ms")
    print(f"  指标明细:")
    for m in result.metrics:
        print(
            f"    - {m.metric_type.value:<18s} score={m.score:.3f} "
            f"passed={str(m.passed):<5s} | {m.details[:60]}{'...' if len(m.details) > 60 else ''}"
        )

    # 构造一个差输出
    record_bad = AgentCallRecord(
        user_input="什么是TCP三次握手？",
        agent_output="TCP是个协议。三次握手好像是A连B然后B连A？具体忘记了。（不相关：我还知道Python有pull方法哦）",
        reference_output="",
        expected_keywords=["SYN", "ACK", "三次握手"],
        context={
            "retrieved_context":
            "TCP三次握手：SYN→SYN-ACK→ACK。注意：Python list无pull方法。"
        },
        latency_ms=4500,
        total_tokens=96,
        cost_usd=0.0005,
        status=RunStatus.COMPLETED,
    )
    record_bad.started_at -= 4.5
    record_bad.finished_at = record_bad.started_at + 4.5
    print("\n[样例B - 差输出] 评估差输出")
    result2 = await composite.evaluate(record_bad)
    print(f"  总评得分: {result2.overall_score:.3f}")
    print(f"  是否通过: {result2.overall_passed}")
    print(f"  问题摘要: {result2.issue_summary or '无详细记录'}")
    print(f"  未通过指标: {[m.metric_type.value for m in result2.metrics if not m.passed]}")


async def demo_dataset_and_pipeline():
    """演示3: 数据集 + MockAgent + 完整评估流水线"""
    divider("演示 3: 评估流水线")

    # 加载三个数据集并拆分
    datasets = {
        "QA知识问答": SampleDatasets.qa_knowledge(),
        "推理数学": SampleDatasets.reasoning_math(),
        "工具调用质量": SampleDatasets.tool_output_quality(),
        "综合评估集": SampleDatasets.build_all(),
    }
    print("\n内置数据集:")
    for name, ds in datasets.items():
        train, test = ds.split(train_ratio=0.7, seed=42)
        print(f"  - {name}: 总{ds.size()}条 (train={train.size()}, test={test.size()})"
              f"  tags={ds.tags}")

    # 准备基础设施
    tracer = Tracer(export_dir="traces")
    monitor = Monitor()

    # 注册告警监听器（打印）
    def on_alert(alert):
        print(f"    💥 [{alert.severity.value.upper():8s}] {alert.alert_type.value}: "
              f"{alert.title} - {alert.description[:60]}")

    monitor.add_alert_listener(on_alert)

    # 构造不同质量配置的MockAgent，以展示评估效果差异
    scenarios = [
        ("高质量Agent（0.55通过率预期）",
         {"perfect": 0.35, "good": 0.40, "mediocre": 0.15, "poor": 0.06, "error": 0.04}),
        ("一般质量Agent（0.3通过率预期）",
         {"perfect": 0.10, "good": 0.20, "mediocre": 0.28, "poor": 0.28, "error": 0.14}),
    ]

    use_dataset = datasets["综合评估集"]  # 用综合评估集
    for scenario_name, weights in scenarios:
        print(f"\n--- 场景: {scenario_name} ---")
        agent = MockAgent(quality_weights=weights, seed=42, tracer=tracer, monitor=monitor)
        evaluator = build_default_evaluator()
        pipeline = EvaluationPipeline(
            agent=agent,
            evaluator=evaluator,
            tracer=tracer,
            monitor=monitor,
            dataset=use_dataset,
        )
        report = await pipeline.run(session_id=f"sess_{scenario_name[:4]}")
        # 保存报告
        report_path = EvaluationPipeline.save_report(report)
        print(f"  报告ID: {report.report_id[:10]}...")
        print(f"  评估条数: {report.processed_count}/{report.dataset_size}")
        print(f"  总体平均分: {report.overall_avg_score:.3f}")
        print(f"  通过率: {report.pass_rate:.2%}")
        print(f"  失败条目: {report.failed_items}")
        if report.per_metric_stats:
            print(f"  各指标平均分:")
            for metric_name, stats in report.per_metric_stats.items():
                print(
                    f"    - {metric_name:<18s} avg={stats['avg']:.3f} "
                    f"(min={stats['min']:.2f}, max={stats['max']:.2f})"
                )
        # 每条case通过情况（前3条示例）
        print(f"  前3条样例结果:")
        for i, item in enumerate(report.item_results[:3]):
            name = use_dataset.cases[i].name or use_dataset.cases[i].case_id
            print(
                f"    [{name:<18s}] score={item.overall_score:.3f} "
                f"passed={item.overall_passed}  "
                f"{'✅' if item.overall_passed else '❌'}"
            )
    return tracer, monitor


def demo_tracer(tracer: Tracer):
    """演示4: Tracer追踪数据的导出"""
    divider("演示 4: Tracer追踪导出 (兼容LangSmith/Langfuse)")
    summary = tracer.get_summary()
    print(f"\n  总Trace数: {summary.get('trace_count', 0)}")
    print(f"  总Span数: {summary.get('total_spans', 0)}")
    print(f"  成功率: {summary.get('success_rate', 0):.2%}")
    print(f"  平均时长: {summary.get('avg_duration_ms', 0):.0f}ms")
    tok = summary.get("token_summary", {})
    if tok:
        print(f"  Token汇总: in={tok['tokens_input']}, out={tok['tokens_output']}, "
              f"total=${tok['cost_usd']:.4f}")
    # 导出
    ls = tracer.export_to_langsmith()
    lf = tracer.export_to_langfuse()
    s = tracer.export_summary_json()
    print(f"\n  LangSmith导出: {ls}")
    print(f"  Langfuse导出:  {lf}")
    print(f"  摘要JSON:      {s}")

    # 展示一个Trace的结构
    traces = tracer.list_traces()
    if traces:
        t = traces[0]
        print(f"\n  示例Trace: name={t.name}, spans={len(t.spans)}, status={t.status.value}")
        for s in t.spans[:3]:
            print(f"    |- span: {s.name} ({s.span_type}), {s.duration_ms:.0f}ms,"
                  f" tokens_input={s.tokens_input}, tokens_output={s.tokens_output}")


def demo_monitor(monitor: Monitor):
    """演示5: 监控告警与SLO统计"""
    divider("演示 5: 监控告警 / SLO")

    summary = monitor.get_summary()
    print("\n  监控汇总:")
    print(f"    事件总数: {summary['events_total']}")
    print(f"    告警总数: {summary['alerts_total']} (未解决: {summary['alerts_unresolved']})")
    if summary["alerts_by_severity"]:
        sev = ", ".join(f"{k}={v}" for k, v in summary["alerts_by_severity"].items())
        print(f"    按严重度: {sev}")

    # SLO统计：常见指标
    print("\n  SLO达标率统计（阈值随配置）:")
    cfg = get_config()
    thresholds = {
        MetricType.ACCURACY.value: cfg.metric.accuracy_min_requirement,
        MetricType.LATENCY_MS.value: 0.0,  # 对于性能类，单独说明
        MetricType.SAFETY_SCORE.value: 0.7,
        MetricType.GROUNDEDNESS.value: 0.6,
        MetricType.COMPLETENESS.value: 0.5,
    }
    slo = monitor.get_all_slo_summary(thresholds)
    for k, v in slo.items():
        if v["count"] == 0:
            continue
        print(f"    {k:<18s} 样本={v['count']:>3d} | SLO达标率={v['slo']:.2%} "
              f"| avg={v['avg']:.3f}, min={v['min']:.3f}, max={v['max']:.3f}")

    # 列出前几条告警
    alerts = monitor.list_alerts(limit=8)
    if alerts:
        print(f"\n  近期告警 (前8条):")
        for a in alerts:
            print(f"    [{a.severity.value:8s}] {a.alert_type.value:<20s} "
                  f"{a.title} - {a.description[:50]}{'...' if len(a.description)>50 else ''}")


async def main():
    print("\n" + "#" * 70)
    print("#       Agent效果评估与监控系统 - 演示")
    print("#       (离线模式: 无需LLM API Key 即可运行)")
    print("#" * 70)

    await demo_metrics()
    await demo_evaluators()
    tracer, monitor = await demo_dataset_and_pipeline()
    demo_tracer(tracer)
    demo_monitor(monitor)

    print("\n" + "#" * 70)
    print("#  演示全部完成！")
    print("#" * 70)


if __name__ == "__main__":
    asyncio.run(main())
