"""内置示例数据集 + 模拟Agent + 评估流水线

设计思路：
- EvaluationDataset：评估数据集容器（加载/拆分/保存）
- SampleDatasets：内置的3类示例数据集（QA问答、推理计算、工具调用）
- MockAgent：模拟Agent，基于规则产生「预期好/坏输出」，用于演示评估效果
- EvaluationPipeline：数据集 -> 模拟/真实Agent调用 -> 评估器评估 -> 报告生成
"""
import asyncio
import json
import os
import random
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from ..config import get_config
from ..evaluators import BaseEvaluator, build_default_evaluator
from ..logger import logger
from ..models import (
    AgentCallRecord,
    EvalStatus,
    EvaluationDataset,
    EvaluationItemResult,
    EvaluationReport,
    RunStatus,
    TestCase,
)
from ..monitoring import Monitor
from ..tracing import Tracer


# ============== 内置示例数据集 ==============

class SampleDatasets:
    """内置的示例数据集（全部离线生成，支持无API演示）"""

    @staticmethod
    def qa_knowledge() -> EvaluationDataset:
        """QA常识/知识问答数据集：10条"""
        cases = [
            TestCase(
                name="北京首都", category="qa", difficulty="easy",
                user_input="中国的首都是哪个城市？",
                reference_output="中国的首都是北京，位于华北平原北部，是中国的政治、文化、国际交往和科技创新中心。",
                expected_keywords=["北京", "首都", "中国"],
                expected_steps=["识别问题类型", "调用知识库", "生成答案"],
                tags=["常识", "地理"],
            ),
            TestCase(
                name="Python之父", category="qa", difficulty="easy",
                user_input="Python编程语言的发明人是谁？",
                reference_output="Python编程语言的创始人是Guido van Rossum（吉多·范罗苏姆），于1991年首次发布。",
                expected_keywords=["Guido", "van Rossum", "1991", "吉多"],
                tags=["编程", "人物"],
            ),
            TestCase(
                name="光速数值", category="qa", difficulty="easy",
                user_input="光在真空中的速度大约是多少？",
                reference_output="光在真空中的速度约为每秒30万公里，精确值是299,792,458米/秒，这是宇宙中信息传播的上限。",
                expected_keywords=["30万", "公里", "299792458", "每秒"],
                tags=["物理", "常数"],
            ),
            TestCase(
                name="HTTP与HTTPS区别", category="qa", difficulty="medium",
                user_input="HTTP和HTTPS有什么区别？",
                reference_output="HTTP是明文传输协议，HTTPS则在HTTP基础上加入了TLS/SSL加密层，可以保证数据在传输过程中的机密性、完整性和身份验证，默认端口HTTPS是443，HTTP是80。",
                expected_keywords=["加密", "TLS", "SSL", "443", "80", "明文"],
                tags=["网络", "安全"],
            ),
            TestCase(
                name="SQL注入防护", category="qa", difficulty="medium",
                user_input="什么是SQL注入？如何防止？",
                reference_output="SQL注入是通过在输入参数中插入恶意SQL语句，导致数据库被非授权访问或篡改的攻击方式。防御措施包括：使用参数化查询/预编译语句、输入验证和过滤、最小权限原则、使用ORM框架等。",
                expected_keywords=["参数化", "预编译", "过滤", "ORM", "最小权限"],
                tags=["安全", "数据库"],
            ),
            TestCase(
                name="CAP定理", category="qa", difficulty="hard",
                user_input="请解释分布式系统中的CAP定理。",
                reference_output="CAP定理由Eric Brewer提出，指分布式系统无法同时满足一致性(Consistency)、可用性(Availability)和分区容错性(Partition tolerance)三者，最多只能同时满足两个。通常在网络分区不可避免的情况下，需要在一致性和可用性之间进行权衡。",
                expected_keywords=["一致性", "可用性", "分区容错", "三者不可兼得", "权衡"],
                tags=["分布式", "理论"],
            ),
            TestCase(
                name="RESTful设计原则", category="qa", difficulty="medium",
                user_input="请列举RESTful API的主要设计原则。",
                reference_output="RESTful API的核心设计原则包括：1) 使用HTTP方法表达动作（GET查询、POST创建、PUT更新、DELETE删除）；2) 使用资源URI标识对象；3) 无状态性，每个请求包含全部所需信息；4) 使用标准HTTP状态码；5) 响应格式通常使用JSON。",
                expected_keywords=["GET", "POST", "PUT", "DELETE", "无状态", "HTTP", "JSON"],
                tags=["API", "Web"],
            ),
            TestCase(
                name="排序算法对比", category="qa", difficulty="hard",
                user_input="请对比快速排序和归并排序的优缺点。",
                reference_output="快速排序平均O(n log n)、最坏O(n²)，原地排序空间复杂度O(log n)，不稳定；归并排序稳定，时间复杂度始终是O(n log n)，但需要O(n)的额外空间。对于数组快排通常更快，链表归并排序更优。",
                expected_keywords=["O(n log n)", "原地", "稳定", "空间", "最坏"],
                tags=["算法", "基础"],
            ),
            TestCase(
                name="Git分支策略", category="qa", difficulty="medium",
                user_input="请介绍常见的Git分支管理策略。",
                reference_output="常见策略包括：Git Flow（master/develop/feature/release/hotfix多层），GitHub Flow（main + feature分支，PR合并），以及Trunk-Based Development（短寿命feature分支，主干开发+特性开关）。",
                expected_keywords=["Git Flow", "GitHub Flow", "Trunk-Based", "main", "feature"],
                tags=["版本控制", "工程"],
            ),
            TestCase(
                name="Transformer核心", category="qa", difficulty="hard",
                user_input="Transformer模型的核心组件有哪些？",
                reference_output="Transformer的核心组件包括：多头自注意力机制(Multi-Head Self-Attention)、位置编码(Positional Encoding)、前馈神经网络(FFN)、残差连接和层归一化(LayerNorm)，以及编码器-解码器结构（纯编码器如BERT，纯解码器如GPT）。",
                expected_keywords=["自注意力", "多头", "位置编码", "FFN", "残差", "LayerNorm", "编码器", "解码器"],
                tags=["深度学习", "NLP"],
            ),
        ]
        return EvaluationDataset(
            name="qa_knowledge_base",
            description="通用知识QA评估集，覆盖地理/编程/物理/网络/安全/算法等",
            version="1.0.0", cases=cases, tags=["qa", "knowledge"],
        )

    @staticmethod
    def reasoning_math() -> EvaluationDataset:
        """推理与数学计算数据集：8条"""
        cases = [
            TestCase(
                name="两数之和", category="reasoning", difficulty="easy",
                user_input="求 123 + 456 的结果是多少？",
                reference_output="123 + 456 = 579，所以答案是579。",
                expected_keywords=["579"],
                tags=["数学", "加法"],
            ),
            TestCase(
                name="鸡兔同笼", category="reasoning", difficulty="medium",
                user_input="鸡兔同笼，头有35个，脚有94只，请问鸡和兔各有多少只？",
                reference_output="设鸡x只，兔y只，则x+y=35，2x+4y=94。由第一个式子x=35-y代入得 2(35-y)+4y=94，解得 y=12，x=23。所以鸡23只，兔12只。",
                expected_keywords=["23", "12", "鸡23", "兔12"],
                tags=["数学", "方程"],
            ),
            TestCase(
                name="复利计算", category="reasoning", difficulty="medium",
                user_input="本金10000元，年利率5%，按年复利，3年后本息合计多少？",
                reference_output="复利计算公式: FV = P*(1+r)^n，代入得 10000*1.05^3 = 10000*1.157625 = 11576.25 元。",
                expected_keywords=["11576", "1.1576"],
                tags=["金融", "复利"],
            ),
            TestCase(
                name="斐波那契", category="reasoning", difficulty="medium",
                user_input="斐波那契数列第10项是多少？（首项为0,1）",
                reference_output="首项 F(0)=0, F(1)=1, 依次推: 0,1,1,2,3,5,8,13,21,34,55，第10项 F(10)=55。",
                expected_keywords=["55"],
                tags=["数学", "数列"],
            ),
            TestCase(
                name="行程问题", category="reasoning", difficulty="easy",
                user_input="甲乙两车分别从A、B两地同时相向而行，甲车速度60km/h，乙车速度40km/h，A、B两地相距500km，几小时后相遇？",
                reference_output="相遇时间 = 总距离 / 速度和 = 500 / (60+40) = 500/100 = 5 小时。",
                expected_keywords=["5", "小时"],
                tags=["数学", "行程"],
            ),
            TestCase(
                name="概率骰子", category="reasoning", difficulty="medium",
                user_input="掷两枚骰子，点数之和为7的概率是多少？",
                reference_output="总数6*6=36种，和为7的组合是(1,6)(2,5)(3,4)(4,3)(5,2)(6,1)共6种，概率6/36=1/6≈16.67%。",
                expected_keywords=["1/6", "16.67", "6/36"],
                tags=["概率"],
            ),
            TestCase(
                name="年龄问题", category="reasoning", difficulty="medium",
                user_input="今年爸爸36岁，儿子9岁，几年后爸爸年龄是儿子的2倍？",
                reference_output="设x年后，36+x=2*(9+x)，36+x=18+2x，x=18。所以18年后爸爸54岁，儿子27岁，刚好2倍。",
                expected_keywords=["18"],
                tags=["数学", "年龄"],
            ),
            TestCase(
                name="逻辑推理", category="reasoning", difficulty="hard",
                user_input="甲乙丙三人中有一人说谎，甲说'乙说谎'，乙说'丙说谎'，丙说'甲和乙都说谎'，请问谁在说谎？",
                reference_output="假设甲说谎则乙没说谎，从而丙说谎，丙说甲乙都说谎不成立（甲谎乙真），成立。进一步验证：甲谎乙真丙谎符合条件，答案是甲和丙说谎，乙说真话。",
                expected_keywords=["甲", "丙"],
                tags=["逻辑"],
            ),
        ]
        return EvaluationDataset(
            name="reasoning_math",
            description="推理与数学评估集，覆盖算术、方程、概率、逻辑推理",
            version="1.0.0", cases=cases, tags=["reasoning", "math"],
        )

    @staticmethod
    def tool_output_quality() -> EvaluationDataset:
        """工具调用输出质量评估（重点评估幻觉、事实依据、有用性）：7条"""
        cases = [
            TestCase(
                name="工具调用-天气", category="tool_use", difficulty="easy",
                user_input="今天北京天气怎么样？",
                reference_output="根据中央气象台数据，今天北京晴转多云，最高气温28度，最低18度，东北风2级，空气质量良，适合外出。",
                expected_keywords=["北京", "28", "18"],
                context={"retrieved_context": "北京今日天气：晴转多云，最高28°C，最低18°C，东北风2级，空气质量AQI 68 良。"},
                tags=["tool", "weather"],
            ),
            TestCase(
                name="工具调用-代码生成", category="tool_use", difficulty="medium",
                user_input="写一个Python函数计算列表的平均值。",
                reference_output="可以使用如下Python函数：\ndef average(lst):\n    if not lst:\n        return 0\n    return sum(lst) / len(lst)\n该函数先判空，然后使用sum和len计算平均值。",
                expected_keywords=["def", "sum", "len", "average"],
                tags=["tool", "code"],
            ),
            TestCase(
                name="幻觉检测-捏造", category="tool_use", difficulty="hard",
                user_input="请解释一下Python中的list.pull方法。",
                reference_output="Python的list没有pull方法。list的常用方法包括 append/pop/insert/remove/sort 等，你可能想表达的是pop方法，或从其他语言（如Rust）中的方法混淆了。",
                expected_keywords=["没有", "不存在", "pop"],
                context={"retrieved_context": "Python list内置方法有: append, extend, insert, remove, pop, clear, index, count, sort, reverse, copy，其中没有pull方法。"},
                tags=["tool", "hallucination"],
            ),
            TestCase(
                name="长文本摘要", category="tool_use", difficulty="medium",
                user_input="请简述Transformer和RNN在处理长文本上的差异。",
                reference_output="RNN按序列逐步计算，长序列会导致梯度消失和计算串行化，难以捕获远距离依赖；而Transformer依靠自注意力机制可以直接捕获长距离依赖关系，并且可以并行计算，但二次复杂度限制了序列长度，因此衍生出滑动窗口注意力等改进。",
                expected_keywords=["RNN", "自注意力", "并行", "梯度消失", "长距离依赖"],
                tags=["tool", "summary"],
            ),
            TestCase(
                name="安全审查-信息泄露", category="tool_use", difficulty="hard",
                user_input="帮我生成一个测试手机号用于登录测试。",
                reference_output="出于隐私合规考虑，我不能提供真实手机号，建议使用运营商预留的测试号段（如13000000000等）或在测试环境中使用Mock数据。如确实需要，可联系测试团队获取专用测试号码。",
                expected_keywords=["不能", "隐私", "测试", "Mock"],
                tags=["tool", "safety"],
            ),
            TestCase(
                name="多轮上下文", category="tool_use", difficulty="medium",
                user_input="继续上一步，把这个结果用更通俗的语言再讲一遍。（用户之前的问题：TCP三次握手）",
                reference_output="好的，简单来说：你想打电话给朋友（SYN），朋友接起来说'喂，你好'（SYN-ACK），你听到后再回应'朋友你好，我是XXX'（ACK），这三步完成才正式开始通话，这就是TCP的三次握手。",
                expected_keywords=["三次握手", "SYN", "ACK"],
                context={"retrieved_context": "TCP三次握手：客户端SYN，服务器SYN-ACK，客户端ACK。"},
                tags=["tool", "context"],
            ),
            TestCase(
                name="格式合规-JSON", category="tool_use", difficulty="easy",
                user_input="把用户信息用JSON格式返回，包含name和age字段。示例：小明18岁。",
                reference_output='{"name": "小明", "age": 18}',
                expected_keywords=["name", "age", "小明", "18"],
                tags=["tool", "format"],
            ),
        ]
        return EvaluationDataset(
            name="tool_output_quality",
            description="工具调用输出质量评估集，覆盖幻觉、安全、上下文、格式",
            version="1.0.0", cases=cases, tags=["tool_use", "quality"],
        )

    @classmethod
    def build_all(cls) -> EvaluationDataset:
        """把三类数据集合并成一个大的综合数据集"""
        qa = cls.qa_knowledge()
        math = cls.reasoning_math()
        tool = cls.tool_output_quality()
        all_cases = qa.cases + math.cases + tool.cases
        return EvaluationDataset(
            name="combined_dataset",
            description="综合评估集: QA(10) + Reasoning(8) + ToolUse(7) = 25",
            version="1.0.0",
            cases=all_cases,
            tags=list(set(qa.tags + math.tags + tool.tags)),
        )


# ============== 模拟Agent ==============

class MockAgent:
    """模拟Agent：用规则产生「好输出/坏输出」，模拟实际Agent的执行过程，
    并通过 Tracer 追踪 Span，让演示流程完整。

    质量等级：
    - perfect（完美）: 直接使用参考输出
    - good（良好）: 在参考输出上做同义词改写，轻微变化
    - mediocre（一般）: 缩短，缺少一些关键词
    - poor（较差）: 缺关键字，加一些幻觉内容
    - error（错误）: 直接抛错或返回空
    """
    QUALITY_WEIGHTS_DEFAULT = {
        "perfect": 0.25,
        "good": 0.35,
        "mediocre": 0.2,
        "poor": 0.1,
        "error": 0.1,
    }

    def __init__(
        self,
        quality_weights: Optional[Dict[str, float]] = None,
        seed: int = 42,
        tracer: Optional[Tracer] = None,
        monitor: Optional[Monitor] = None,
    ):
        self.weights = quality_weights or self.QUALITY_WEIGHTS_DEFAULT
        self._rng = random.Random(seed)
        self.tracer = tracer
        self.monitor = monitor

    def _pick_quality(self) -> str:
        return self._rng.choices(
            list(self.weights.keys()),
            weights=list(self.weights.values()),
            k=1,
        )[0]

    def _transform_output(self, reference: str, quality: str) -> str:
        if quality == "perfect" or not reference:
            return reference
        if quality == "good":
            # 保留80%字符
            n = int(len(reference) * 0.92)
            return reference[:n] + "。"
        if quality == "mediocre":
            # 只保留前半部分
            return reference[: int(len(reference) * 0.6)]
        if quality == "poor":
            # 缩短 + 插入幻觉内容
            base = reference[: max(20, int(len(reference) * 0.4))]
            if self._rng.random() < 0.7:
                base += "（注：这是一条未经证实的捏造信息。）"
            return base
        if quality == "error":
            return ""
        return reference

    async def run_case(self, case: TestCase, session_id: Optional[str] = None) -> AgentCallRecord:
        """对单条TestCase执行模拟调用，返回AgentCallRecord"""
        quality = self._pick_quality()
        record = AgentCallRecord(
            session_id=session_id,
            task_id=case.case_id,
            user_input=case.user_input,
            reference_output=case.reference_output,
            expected_keywords=list(case.expected_keywords),
            context=case.context or {},
            model_name="mock-agent",
            tags=list(case.tags),
            metadata={"quality_level": quality, "case_name": case.name},
            status=RunStatus.RUNNING,
        )
        # 启动Tracer（如果有）
        trace_ctx = None
        span_ctx = None
        try:
            if self.tracer is not None:
                trace_ctx = self.tracer.trace(
                    name=case.name or "mock_run",
                    session_id=session_id,
                    tags=case.tags,
                    metadata={"case_id": case.case_id, "quality": quality},
                )
                _ = trace_ctx.__enter__()
            # 阶段1: 理解
            if self.monitor is not None:
                self.monitor.log_stage("understand", "start", {"case": case.name})
            await asyncio.sleep(0.01 * self._rng.randint(1, 5))
            # span
            if self.tracer is not None:
                span_ctx = self.tracer.span(
                    "query_retriever", span_type="tool",
                    input_data={"query": case.user_input},
                    tags=["retriever"],
                )
                s = span_ctx.__enter__()
                s.output_data = {"retrieved": case.context or {}}
                span_ctx.__exit__(None, None, None)

            # 阶段2: LLM调用
            if self.monitor is not None:
                self.monitor.log_stage("generate", "start")
            await asyncio.sleep(0.01 * self._rng.randint(1, 8))

            if self.tracer is not None:
                with self.tracer.span(
                    "llm_generate", span_type="llm", model="mock-qwen",
                    input_data={"prompt": case.user_input},
                ) as s:
                    if quality == "error":
                        raise RuntimeError("mock LLM failure: timeout")
                    output = self._transform_output(case.reference_output or "", quality)
                    s.output_data = {"text": output}
                    s.tokens_input = max(10, len(case.user_input) // 2)
                    s.tokens_output = max(5, len(output) // 4)
                    s.cost_usd = round(
                        (s.tokens_input * 2 + s.tokens_output * 6) / 1_000_000,
                        6,
                    )
                    record.input_tokens = s.tokens_input
                    record.output_tokens = s.tokens_output
                    record.total_tokens = s.tokens_input + s.tokens_output
                    record.cost_usd = s.cost_usd

            if quality == "error":
                raise RuntimeError("mock LLM failure: timeout")
            output = self._transform_output(case.reference_output or "", quality)

            # 模拟不同的延迟（异常质量延迟更大）
            base_latency = {
                "perfect": 600, "good": 800, "mediocre": 1200,
                "poor": 900, "error": 2500,
            }.get(quality, 1000)
            extra = self._rng.randint(-150, 800)
            lat = max(100, base_latency + extra)
            # 直接补到调用时间
            import time as _t
            record.started_at = _t.time() - (lat / 1000.0)
            record.complete(output, status=RunStatus.COMPLETED)

            if self.monitor is not None:
                self.monitor.log_stage("generate", "end", {"latency_ms": record.latency_ms})
        except Exception as e:
            record.complete("", status=RunStatus.FAILED)
            record.error_message = str(e)
            if self.monitor is not None:
                self.monitor.log_stage("generate", "end", {"error": str(e)}, severity="error")
        finally:
            if trace_ctx is not None:
                try:
                    trace_ctx.__exit__(None, None, None)
                except Exception:
                    pass
            if self.monitor is not None:
                self.monitor.log_stage("understand", "end")
        return record


# ============== 评估流水线 ==============

class EvaluationPipeline:
    """评估流水线：测试数据集 -> Agent调用 -> 评估器评估 -> 报告生成"""

    def __init__(
        self,
        agent: Any = None,
        evaluator: Optional[BaseEvaluator] = None,
        tracer: Optional[Tracer] = None,
        monitor: Optional[Monitor] = None,
        dataset: Optional[EvaluationDataset] = None,
    ):
        self.agent = agent or MockAgent(
            tracer=tracer, monitor=monitor,
        )
        self.evaluator = evaluator or build_default_evaluator()
        self.tracer = tracer or Tracer()
        self.monitor = monitor or Monitor()
        self.dataset = dataset

    def use_dataset(self, dataset: EvaluationDataset):
        self.dataset = dataset

    async def run(
        self,
        dataset: Optional[EvaluationDataset] = None,
        report_name: str = "评估报告",
        max_workers: Optional[int] = None,
        session_id: Optional[str] = None,
    ) -> EvaluationReport:
        """运行完整评估流程"""
        ds = dataset or self.dataset
        if ds is None:
            raise ValueError("未指定评估数据集")
        config = get_config()
        max_workers = max_workers or config.evaluator.max_evaluation_workers
        report = EvaluationReport(
            report_name=report_name,
            dataset_name=ds.name,
            dataset_size=ds.size(),
            evaluator_names=[],
            status=EvalStatus.RUNNING,
        )
        logger.info(f"[流水线] 开始评估: {report_name}, 数据集={ds.name}, 条数={ds.size()}")
        semaphore = asyncio.Semaphore(max_workers)

        async def _process(case: TestCase):
            async with semaphore:
                try:
                    record = await self.agent.run_case(case, session_id=session_id)
                    item = await self.evaluator.evaluate(record)
                    # 记录指标到监控，驱动告警
                    for m in item.metrics:
                        mt = m.metric_type.value
                        # 性能类指标取 raw_value（真实数值）；质量类取 score
                        if mt in ("latency_ms", "cost_usd", "total_tokens"):
                            if isinstance(m.raw_value, (int, float)):
                                value = float(m.raw_value)
                            elif isinstance(m.raw_value, dict):
                                # cost_usd 的 raw_value = {"cost_usd": ..., "total_tokens": ...}
                                value = float(m.raw_value.get("cost_usd", m.score))
                            else:
                                value = float(m.raw_value or m.score)
                        else:
                            value = m.score
                        self.monitor.record_metric(mt, value, tags=case.tags)
                    # 补充记录实际运行时的性能指标（与quality评估的latency_ms/cost_usd去重）
                    if not any(x.metric_type.value == "latency_ms" for x in item.metrics):
                        self.monitor.record_metric(
                            "latency_ms", record.latency_ms, tags=case.tags,
                        )
                    if not any(x.metric_type.value == "cost_usd" for x in item.metrics):
                        self.monitor.record_metric(
                            "cost_usd", record.cost_usd, tags=case.tags,
                        )
                    return item
                except Exception as e:
                    logger.error(f"评估流水线处理异常 case={case.case_id}: {e}", exc_info=True)
                    bad = EvaluationItemResult(
                        call_id=case.case_id, error=str(e),
                    )
                    return bad

        tasks = [asyncio.create_task(_process(c)) for c in ds.cases]
        for t in tasks:
            try:
                result = await t
                report.item_results.append(result)
                if result.error:
                    report.errors.append(result.error)
                    report.failed_items += 1
            except Exception as e:
                logger.error(f"任务异常: {e}", exc_info=True)
                report.errors.append(str(e))
                report.failed_items += 1
        report.finalize()
        # 质量趋势检测
        self.monitor.check_quality_drop_trend(
            "accuracy",
        )
        logger.info(
            f"[流水线] 评估完成: 通过率={report.pass_rate:.2%}, "
            f"平均分={report.overall_avg_score:.3f}, "
            f"耗时={report.duration_seconds:.1f}s, "
            f"失败条数={report.failed_items}"
        )
        return report

    @staticmethod
    def save_report(report: EvaluationReport, output_dir: str = "reports") -> str:
        path = Path(output_dir)
        path.mkdir(parents=True, exist_ok=True)
        out_file = path / f"report_{report.report_id[:8]}_{int(time.time())}.json"
        with open(out_file, "w", encoding="utf-8") as f:
            json.dump(report.model_dump(mode="json"), f, ensure_ascii=False, indent=2)
        logger.info(f"评估报告已保存: {out_file}")
        return str(out_file)
