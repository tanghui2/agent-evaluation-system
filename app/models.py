"""数据模型 - 评估、指标、追踪、告警等所有核心实体"""
import time
import uuid
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field


# ============== 枚举定义 ==============

class MetricType(str, Enum):
    """指标类型"""
    # 质量类指标
    ACCURACY = "accuracy"                # 准确性
    RELEVANCE = "relevance"              # 相关性
    COHERENCE = "coherence"              # 连贯性
    COMPLETENESS = "completeness"        # 完整性
    HELPFULNESS = "helpfulness"          # 有用性
    CONCISENESS = "conciseness"          # 简洁性
    GROUNDEDNESS = "groundedness"        # 事实依据度（反幻觉）
    # NLP指标
    BLEU_SCORE = "bleu"                  # BLEU
    ROUGE_SCORE = "rouge"                # ROUGE
    # 性能类指标
    LATENCY_MS = "latency_ms"            # 延迟（毫秒）
    TOTAL_TOKENS = "total_tokens"        # Token数
    COST_USD = "cost_usd"                # 成本（美元）
    # 系统指标
    ERROR_RATE = "error_rate"            # 错误率
    RETRY_COUNT = "retry_count"          # 重试次数
    SAFETY_SCORE = "safety_score"        # 安全评分


class SeverityLevel(str, Enum):
    """告警/事件严重级别"""
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"


class AlertType(str, Enum):
    """告警类型"""
    METRIC_THRESHOLD = "metric_threshold"
    QUALITY_DROP = "quality_drop"
    LATENCY_SPIKE = "latency_spike"
    ERROR_RISE = "error_rise"
    HALLUCINATION = "hallucination"
    SAFETY_VIOLATION = "safety_violation"
    COST_OVERRUN = "cost_overrun"


class EvalStatus(str, Enum):
    """评估状态"""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    PARTIAL = "partial"


class RunStatus(str, Enum):
    """Agent运行状态"""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    RETRY = "retry"


# ============== 核心数据模型 ==============

class AgentCallRecord(BaseModel):
    """一次Agent调用记录（用于评估和追踪的输入单元）"""
    call_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    session_id: Optional[str] = Field(default=None)
    run_id: Optional[str] = Field(default=None)
    task_id: Optional[str] = Field(default=None)
    # 输入输出
    user_input: str = Field(..., description="用户输入/问题")
    agent_output: str = Field(default="", description="Agent最终输出")
    context: Optional[Dict[str, Any]] = Field(default_factory=dict, description="上下文信息")
    # 参考（可选，用于有答案的数据集评估）
    reference_output: Optional[str] = Field(default=None, description="参考答案")
    expected_keywords: Optional[List[str]] = Field(default=None, description="期望关键词")
    # 调用元数据
    status: RunStatus = Field(default=RunStatus.PENDING)
    error_message: Optional[str] = Field(default=None)
    # 性能数据
    started_at: float = Field(default_factory=time.time)
    finished_at: Optional[float] = Field(default=None)
    latency_ms: float = Field(default=0.0)
    input_tokens: int = Field(default=0)
    output_tokens: int = Field(default=0)
    total_tokens: int = Field(default=0)
    cost_usd: float = Field(default=0.0)
    retry_count: int = Field(default=0)
    # LLM信息
    model_name: Optional[str] = Field(default=None)
    tags: List[str] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)

    def complete(self, output: str, status: RunStatus = RunStatus.COMPLETED):
        """标记调用完成"""
        self.agent_output = output
        self.finished_at = time.time()
        self.latency_ms = (self.finished_at - self.started_at) * 1000
        self.status = status


class MetricValue(BaseModel):
    """单个指标值"""
    metric_type: MetricType = Field(..., description="指标类型")
    score: float = Field(..., ge=0.0, le=1.0, description="指标得分（0~1归一化，性能类指标另行处理）")
    raw_value: Optional[Any] = Field(default=None, description="原始数值")
    threshold: Optional[float] = Field(default=None, description="判定阈值")
    passed: bool = Field(default=True, description="是否通过")
    details: Optional[str] = Field(default=None, description="详细说明")
    metadata: Dict[str, Any] = Field(default_factory=dict)

    def ensure_threshold_pass(self):
        """根据阈值判定 passed"""
        if self.threshold is not None:
            self.passed = self.score >= self.threshold


class EvaluationItemResult(BaseModel):
    """单个条目（单条Agent调用）的评估结果"""
    call_id: str
    evaluator_names: List[str] = Field(default_factory=list)
    metrics: List[MetricValue] = Field(default_factory=list)
    overall_score: float = Field(default=0.0)
    overall_passed: bool = Field(default=True)
    issue_summary: List[str] = Field(default_factory=list)
    duration_seconds: float = Field(default=0.0)
    error: Optional[str] = Field(default=None)

    def aggregate(self, threshold: float = 0.6):
        """汇总多个指标生成总体评分和通过标记

        策略：
        - overall_score = 各指标score的简单平均（已归一化）
        - overall_passed = overall_score >= 阈值
        - issue_summary = 记录所有不通过指标的原因
        """
        if not self.metrics:
            return
        self.overall_score = sum(m.score for m in self.metrics) / len(self.metrics)
        self.overall_passed = self.overall_score >= threshold
        self.issue_summary = [
            f"{m.metric_type.value}: {m.details}"
            for m in self.metrics
            if not m.passed and m.details
        ][:10]


class EvaluationReport(BaseModel):
    """整次评估的总报告（一次批处理评估）"""
    report_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    report_name: str = Field(default="评估报告")
    status: EvalStatus = Field(default=EvalStatus.PENDING)
    evaluator_names: List[str] = Field(default_factory=list)
    # 数据集信息
    dataset_name: Optional[str] = Field(default=None)
    dataset_size: int = Field(default=0)
    processed_count: int = Field(default=0)
    # 聚合指标
    overall_avg_score: float = Field(default=0.0)
    pass_rate: float = Field(default=0.0)
    per_metric_stats: Dict[str, Dict[str, float]] = Field(default_factory=dict)
    # 详细结果
    item_results: List[EvaluationItemResult] = Field(default_factory=list)
    # 失败信息
    failed_items: int = Field(default=0)
    errors: List[str] = Field(default_factory=list)
    # 时间
    started_at: float = Field(default_factory=time.time)
    finished_at: Optional[float] = Field(default=None)
    duration_seconds: float = Field(default=0.0)
    # 元信息
    tags: List[str] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)

    def finalize(self):
        """完成评估并计算统计"""
        self.finished_at = time.time()
        self.duration_seconds = self.finished_at - self.started_at
        self.processed_count = len(self.item_results)
        if self.item_results:
            # 总平均分
            self.overall_avg_score = sum(r.overall_score for r in self.item_results) / self.processed_count
            # 通过率
            self.pass_rate = sum(1 for r in self.item_results if r.overall_passed) / self.processed_count
            # 每个指标的统计
            metric_scores: Dict[str, List[float]] = {}
            for r in self.item_results:
                for m in r.metrics:
                    metric_scores.setdefault(m.metric_type.value, []).append(m.score)
            self.per_metric_stats = {
                key: {
                    "avg": sum(v) / len(v),
                    "min": min(v),
                    "max": max(v),
                    "count": len(v),
                }
                for key, v in metric_scores.items()
            }
        if self.failed_items == 0 and self.processed_count == self.dataset_size:
            self.status = EvalStatus.COMPLETED
        elif self.processed_count > 0:
            self.status = EvalStatus.PARTIAL


# ============== 追踪 / 监控 模型 ==============

class TraceSpan(BaseModel):
    """追踪Span（类似LangSmith/Langfuse Span）"""
    span_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    trace_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    parent_span_id: Optional[str] = Field(default=None)
    name: str = Field(..., description="Span名称，如'query_llm'/'call_tool'")
    span_type: str = Field(default="step", description="类型：step/llm/tool/chain/agent")
    status: RunStatus = Field(default=RunStatus.PENDING)
    started_at: float = Field(default_factory=time.time)
    finished_at: Optional[float] = Field(default=None)
    duration_ms: float = Field(default=0.0)
    input_data: Dict[str, Any] = Field(default_factory=dict)
    output_data: Dict[str, Any] = Field(default_factory=dict)
    metadata: Dict[str, Any] = Field(default_factory=dict)
    error: Optional[str] = Field(default=None)
    tags: List[str] = Field(default_factory=list)
    # LLM调用专用
    tokens_input: int = Field(default=0)
    tokens_output: int = Field(default=0)
    cost_usd: float = Field(default=0.0)
    model: Optional[str] = Field(default=None)

    def end(self, status: RunStatus = RunStatus.COMPLETED, error: str = None):
        """结束Span"""
        self.finished_at = time.time()
        self.duration_ms = (self.finished_at - self.started_at) * 1000
        self.status = status
        if error:
            self.error = error

    def to_langfuse_dict(self) -> Dict[str, Any]:
        """兼容Langfuse格式导出"""
        return {
            "id": self.span_id,
            "trace_id": self.trace_id,
            "parent_observation_id": self.parent_span_id,
            "name": self.name,
            "type": self.span_type,
            "start_time": datetime.fromtimestamp(self.started_at).isoformat(),
            "end_time": datetime.fromtimestamp(self.finished_at).isoformat() if self.finished_at else None,
            "duration": self.duration_ms,
            "input": self.input_data,
            "output": self.output_data,
            "metadata": self.metadata,
            "level": self.status.value,
            "status_message": self.error,
            "usage": {
                "input": self.tokens_input,
                "output": self.tokens_output,
                "total": self.tokens_input + self.tokens_output,
                "cost": self.cost_usd,
            },
            "model": self.model,
        }

    def to_langsmith_dict(self) -> Dict[str, Any]:
        """兼容LangSmith格式导出"""
        return {
            "id": self.span_id,
            "trace_id": self.trace_id,
            "parent_run_id": self.parent_span_id,
            "name": self.name,
            "run_type": self.span_type,
            "start_time": datetime.fromtimestamp(self.started_at).isoformat(),
            "end_time": datetime.fromtimestamp(self.finished_at).isoformat() if self.finished_at else None,
            "inputs": self.input_data,
            "outputs": self.output_data,
            "extra": self.metadata,
            "error": self.error,
            "events": [],
            "tags": self.tags,
            "execution_order": None,
        }


class Trace(BaseModel):
    """一次完整的Agent运行追踪（LangSmith等价于Trace/Run，Langfuse等价于Trace）"""
    trace_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    name: str = Field(default="agent_trace")
    session_id: Optional[str] = Field(default=None)
    user_id: Optional[str] = Field(default=None)
    tags: List[str] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)
    spans: List[TraceSpan] = Field(default_factory=list)
    started_at: float = Field(default_factory=time.time)
    finished_at: Optional[float] = Field(default=None)
    duration_ms: float = Field(default=0.0)
    status: RunStatus = Field(default=RunStatus.PENDING)
    error: Optional[str] = Field(default=None)

    def add_span(self, span: TraceSpan):
        span.trace_id = self.trace_id
        self.spans.append(span)

    def end(self, status: RunStatus = RunStatus.COMPLETED, error: str = None):
        self.finished_at = time.time()
        self.duration_ms = (self.finished_at - self.started_at) * 1000
        self.status = status
        if error:
            self.error = error


class MonitorEvent(BaseModel):
    """监控事件"""
    event_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: float = Field(default_factory=time.time)
    event_type: str = Field(..., description="类型：metric/alert/stage_start/stage_end/decision")
    source: str = Field(default="agent", description="来源：agent/evaluator/monitor/system")
    severity: SeverityLevel = Field(default=SeverityLevel.INFO)
    message: str = Field(...)
    data: Dict[str, Any] = Field(default_factory=dict)
    trace_id: Optional[str] = Field(default=None)
    span_id: Optional[str] = Field(default=None)
    tags: List[str] = Field(default_factory=list)


class AlertRecord(BaseModel):
    """告警记录"""
    alert_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: float = Field(default_factory=time.time)
    alert_type: AlertType
    severity: SeverityLevel
    title: str
    description: str
    metric_name: Optional[str] = Field(default=None)
    metric_value: Optional[float] = Field(default=None)
    threshold: Optional[float] = Field(default=None)
    trace_id: Optional[str] = Field(default=None)
    tags: List[str] = Field(default_factory=list)
    acknowledged: bool = Field(default=False)
    resolved: bool = Field(default=False)
    metadata: Dict[str, Any] = Field(default_factory=dict)


# ============== 数据集 ==============

class TestCase(BaseModel):
    """评估数据集的单条测试用例"""
    case_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    name: Optional[str] = Field(default=None)
    category: Optional[str] = Field(default=None, description="用例分类，如'qa'/'reasoning'/'tool_use'")
    difficulty: str = Field(default="medium", description="easy/medium/hard")
    user_input: str = Field(...)
    reference_output: Optional[str] = Field(default=None)
    expected_keywords: List[str] = Field(default_factory=list)
    expected_steps: List[str] = Field(default_factory=list)
    context: Dict[str, Any] = Field(default_factory=dict)
    tags: List[str] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class EvaluationDataset(BaseModel):
    """评估数据集"""
    dataset_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    name: str = Field(default="dataset")
    description: Optional[str] = Field(default=None)
    version: str = Field(default="1.0.0")
    created_at: float = Field(default_factory=time.time)
    cases: List[TestCase] = Field(default_factory=list)
    tags: List[str] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)

    def size(self) -> int:
        return len(self.cases)

    def split(self, train_ratio: float = 0.8, seed: int = 42) -> Tuple["EvaluationDataset", "EvaluationDataset"]:
        """简单的训练/测试拆分（按固定顺序打乱以确保可复现）"""
        import random
        rng = random.Random(seed)
        indices = list(range(len(self.cases)))
        rng.shuffle(indices)
        split_idx = int(len(indices) * train_ratio)
        train_cases = [self.cases[i] for i in indices[:split_idx]]
        test_cases = [self.cases[i] for i in indices[split_idx:]]
        train = EvaluationDataset(
            name=f"{self.name}_train", description=self.description,
            version=self.version, cases=train_cases, tags=self.tags,
        )
        test = EvaluationDataset(
            name=f"{self.name}_test", description=self.description,
            version=self.version, cases=test_cases, tags=self.tags,
        )
        return train, test
