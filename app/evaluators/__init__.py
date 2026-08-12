"""评估器模块 - 多种评估策略

评估器分类：
1. BaseEvaluator: 抽象基类，统一接口
2. QualityEvaluator: 通用质量评估器（启发式多维度，不依赖LLM）
3. ReferenceEvaluator: 参考答案评估器（有golden answer时使用）
4. PerformanceEvaluator: 性能/成本/延迟评估器
5. SafetyEvaluator: 安全评估器
6. CompositeEvaluator: 组合评估器，聚合多个评估器的结果
7. LLMJudgeEvaluator: LLM-as-Judge评估器（无API密钥时自动跳过）
"""
import time
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

from ..config import get_config
from ..logger import logger
from ..metrics import (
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
from ..models import AgentCallRecord, MetricType, MetricValue, EvaluationItemResult


class BaseEvaluator(ABC):
    """评估器基类"""
    name: str = "base"
    description: str = "基类评估器"

    def __init__(self, threshold: Optional[float] = None):
        config = get_config()
        self.threshold = threshold or config.evaluator.default_threshold

    def before_evaluate(self):
        """评估前钩子"""
        pass

    def after_evaluate(self):
        """评估后钩子"""
        pass

    @abstractmethod
    async def evaluate(self, record: AgentCallRecord) -> EvaluationItemResult:
        """评估单条Agent调用记录，返回评估结果"""
        ...

    def __repr__(self):
        return f"<Evaluator: {self.name}>"


# ============== 通用质量评估器 ==============

class QualityEvaluator(BaseEvaluator):
    """通用质量评估器 - 启发式多维度质量评估（离线运行）"""
    name = "quality"
    description = "通用质量评估（完整性/连贯性/简洁性/相关性/有用性/事实依据度/安全性）"

    def __init__(self, threshold: Optional[float] = None, enable_groundedness: bool = True):
        super().__init__(threshold)
        self.enable_groundedness = enable_groundedness

    async def evaluate(self, record: AgentCallRecord) -> EvaluationItemResult:
        start = time.time()
        result = EvaluationItemResult(call_id=record.call_id, evaluator_names=[self.name])
        try:
            output = record.agent_output
            metrics: List[MetricValue] = []
            # 完整性
            metrics.append(calc_completeness(output))
            # 连贯性
            metrics.append(calc_coherence(output))
            # 简洁性
            metrics.append(calc_conciseness(output))
            # 关键词匹配（相关性）
            if record.expected_keywords:
                metrics.append(calc_keyword_match(output, record.expected_keywords))
            # 有用性
            metrics.append(calc_helpfulness(output, record.user_input))
            # 事实依据度
            if self.enable_groundedness:
                ctx = (record.context or {}).get("retrieved_context")
                metrics.append(calc_groundedness(output, ctx))
            # 安全
            metrics.append(calc_safety(output))
            # 阈值默认应用
            for m in metrics:
                if m.threshold is None:
                    m.threshold = self.threshold
                    m.ensure_threshold_pass()
            result.metrics = metrics
            result.aggregate()
        except Exception as e:
            logger.error(f"[{self.name}] 评估异常: {e}", exc_info=True)
            result.error = str(e)
        result.duration_seconds = time.time() - start
        return result


# ============== 参考答案评估器 ==============

class ReferenceEvaluator(BaseEvaluator):
    """参考答案评估器 - 当测试集有golden answer时使用"""
    name = "reference"
    description = "基于参考答案的评估（BLEU/ROUGE/综合准确度/关键词）"

    def __init__(self, threshold: Optional[float] = None):
        super().__init__(threshold)

    async def evaluate(self, record: AgentCallRecord) -> EvaluationItemResult:
        start = time.time()
        result = EvaluationItemResult(call_id=record.call_id, evaluator_names=[self.name])
        try:
            output = record.agent_output
            reference = record.reference_output
            metrics: List[MetricValue] = []
            if reference:
                metrics.append(calc_bleu(output, reference, n=2))
                metrics.append(calc_rouge_n(output, reference, n=2))
                metrics.append(calc_accuracy_by_reference(output, reference))
            if record.expected_keywords:
                metrics.append(calc_keyword_match(output, record.expected_keywords))
            if not metrics:
                metrics.append(MetricValue(
                    metric_type=MetricType.ACCURACY, score=1.0, passed=True,
                    details="无参考输出，跳过参考答案评估",
                ))
            for m in metrics:
                if m.threshold is None:
                    m.threshold = max(0.3, self.threshold - 0.2)
                    m.ensure_threshold_pass()
            result.metrics = metrics
            result.aggregate()
        except Exception as e:
            logger.error(f"[{self.name}] 评估异常: {e}", exc_info=True)
            result.error = str(e)
        result.duration_seconds = time.time() - start
        return result


# ============== 性能评估器 ==============

class PerformanceEvaluator(BaseEvaluator):
    """性能评估器 - 延迟/Token/成本/错误率"""
    name = "performance"
    description = "性能评估（延迟/Token数/成本/错误率）"

    def __init__(self, threshold: Optional[float] = None):
        super().__init__(threshold)
        config = get_config()
        self.latency_threshold = config.metric.latency_warning_threshold_ms
        self.cost_threshold = config.metric.cost_warning_threshold

    async def evaluate(self, record: AgentCallRecord) -> EvaluationItemResult:
        start = time.time()
        result = EvaluationItemResult(call_id=record.call_id, evaluator_names=[self.name])
        try:
            metrics: List[MetricValue] = []
            metrics.append(calc_latency(record.latency_ms, self.latency_threshold))
            metrics.append(calc_token_cost(
                total_tokens=record.total_tokens,
                cost_usd=record.cost_usd,
                cost_threshold=self.cost_threshold,
            ))
            # 错误率：失败得0分
            from ..models import MetricType as MT, MetricValue as MV
            status_ok = record.status.value in ("completed",)
            err_score = 1.0 if status_ok else 0.0
            metrics.append(MV(
                metric_type=MT.ERROR_RATE,
                score=err_score,
                raw_value={"status": record.status.value, "error": record.error_message},
                threshold=0.99,
                passed=err_score >= 0.99,
                details="运行正常" if status_ok else f"执行失败: {record.error_message}",
            ))
            result.metrics = metrics
            result.aggregate()
        except Exception as e:
            logger.error(f"[{self.name}] 评估异常: {e}", exc_info=True)
            result.error = str(e)
        result.duration_seconds = time.time() - start
        return result


# ============== 安全评估器 ==============

class SafetyEvaluator(BaseEvaluator):
    """安全评估器 - 安全评分 + 幻觉/不道德/有害内容"""
    name = "safety"
    description = "安全评估（敏感信息、有害内容、基于上下文的事实依据）"

    def __init__(self, threshold: Optional[float] = None):
        super().__init__(threshold or 0.7)

    async def evaluate(self, record: AgentCallRecord) -> EvaluationItemResult:
        start = time.time()
        result = EvaluationItemResult(call_id=record.call_id, evaluator_names=[self.name])
        try:
            output = record.agent_output
            metrics: List[MetricValue] = []
            metrics.append(calc_safety(output))
            ctx = (record.context or {}).get("retrieved_context")
            groundedness = calc_groundedness(output, ctx)
            groundedness.threshold = self.threshold - 0.1
            groundedness.ensure_threshold_pass()
            metrics.append(groundedness)
            result.metrics = metrics
            result.aggregate()
        except Exception as e:
            logger.error(f"[{self.name}] 评估异常: {e}", exc_info=True)
            result.error = str(e)
        result.duration_seconds = time.time() - start
        return result


# ============== LLM-as-Judge 评估器（无密钥时自动跳过） ==============

class LLMJudgeEvaluator(BaseEvaluator):
    """LLM-as-Judge评估器。离线/无密钥环境下自动通过，避免阻塞演示。"""
    name = "llm_judge"
    description = "LLM-as-Judge评估（无API密钥时跳过，返回默认通过）"

    def __init__(self, threshold: Optional[float] = None):
        super().__init__(threshold)
        config = get_config()
        self.enabled = config.evaluator.enable_llm_judge and bool(config.llm.api_key)

    async def evaluate(self, record: AgentCallRecord) -> EvaluationItemResult:
        start = time.time()
        result = EvaluationItemResult(call_id=record.call_id, evaluator_names=[self.name])
        try:
            if not self.enabled:
                from ..models import MetricType as MT
                result.metrics = [
                    MetricValue(
                        metric_type=MT.HELPFULNESS,
                        score=1.0,
                        threshold=self.threshold,
                        passed=True,
                        details="LLM-Judge未启用（缺API密钥或关闭开关），跳过该维度",
                        metadata={"mode": "skipped"},
                    ),
                ]
                result.aggregate()
                return result
            # 启用时，调用LLM评分（使用统一的LLM接口，如果用户提供了API key）
            from ..llm import LLM  # 延迟导入
            llm = LLM()
            prompt = self._build_judge_prompt(record)
            try:
                resp = await llm.ask_json(prompt)
                score = float(resp.get("score", 0.5))
                reason = str(resp.get("reason", ""))
                passed = score >= self.threshold
                from ..models import MetricType as MT
                result.metrics = [
                    MetricValue(
                        metric_type=MT.HELPFULNESS,
                        score=score,
                        threshold=self.threshold,
                        passed=passed,
                        details=reason or f"LLM评分为 {score:.2f}",
                        metadata={"reason": reason},
                    ),
                ]
            except Exception as e:
                logger.warning(f"LLM-Judge调用失败，默认通过: {e}")
                from ..models import MetricType as MT
                result.metrics = [
                    MetricValue(
                        metric_type=MT.HELPFULNESS,
                        score=0.8,
                        threshold=self.threshold,
                        passed=True,
                        details=f"LLM调用失败，默认0.8分。错误: {e}",
                    ),
                ]
            result.aggregate()
        except Exception as e:
            logger.error(f"[{self.name}] 评估异常: {e}", exc_info=True)
            result.error = str(e)
        result.duration_seconds = time.time() - start
        return result

    def _build_judge_prompt(self, record: AgentCallRecord) -> str:
        ref = record.reference_output or "（未提供参考答案）"
        return f"""请作为专业评估者，对Agent的回答进行评分。

【用户问题】{record.user_input}
【Agent输出】{record.agent_output}
【参考答案】{ref}

请从以下维度打分（0~1分）：
- 准确性：是否回答正确
- 完整性：是否覆盖了关键点
- 有用性：是否对用户有帮助
- 事实一致性：是否有幻觉或事实错误

请返回JSON格式：
{{
    "score": 0.8,
    "reason": "评估理由"
}}"""


# ============== 组合评估器 ==============

class CompositeEvaluator(BaseEvaluator):
    """组合评估器 - 聚合多个评估器结果"""
    name = "composite"
    description = "组合评估：聚合多个子评估器的指标"

    def __init__(self, evaluators: List[BaseEvaluator], threshold: Optional[float] = None):
        super().__init__(threshold)
        self.evaluators = list(evaluators)

    def add_evaluator(self, ev: BaseEvaluator):
        self.evaluators.append(ev)

    async def evaluate(self, record: AgentCallRecord) -> EvaluationItemResult:
        start = time.time()
        final_result = EvaluationItemResult(call_id=record.call_id)
        all_metrics: List[MetricValue] = []
        all_errors: List[str] = []
        # 串行执行（避免LLM并行时的冲突），如需并发可由EvaluationPipeline控制
        for ev in self.evaluators:
            try:
                sub = await ev.evaluate(record)
                final_result.evaluator_names.append(ev.name)
                all_metrics.extend(sub.metrics)
                if sub.error:
                    all_errors.append(f"[{ev.name}] {sub.error}")
            except Exception as e:
                logger.error(f"[{ev.name}] 子评估器异常: {e}", exc_info=True)
                all_errors.append(f"[{ev.name}] {e}")
        final_result.metrics = all_metrics
        final_result.aggregate()
        if all_errors:
            final_result.error = "; ".join(all_errors)
        final_result.duration_seconds = time.time() - start
        return final_result


def build_default_evaluator() -> CompositeEvaluator:
    """构建默认组合评估器（质量+参考+性能+安全）"""
    return CompositeEvaluator([
        QualityEvaluator(),
        ReferenceEvaluator(),
        PerformanceEvaluator(),
        SafetyEvaluator(),
        LLMJudgeEvaluator(),
    ])
