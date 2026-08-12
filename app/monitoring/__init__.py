"""监控与告警模块

Monitor负责：
- 记录监控事件（MetricValue变更、阶段变更、决策）
- SLO统计：各指标在时间窗口内的达标率
- 阈值告警：延迟突增、质量下降、错误率上升、成本超支、幻觉/安全违规
- 告警去重：同类型告警在冷却时间内只发一次
- 告警记录持久化与统计
"""
import threading
import time
from collections import deque, defaultdict
from typing import Any, Callable, Deque, Dict, List, Optional

from ..config import get_config
from ..logger import logger
from ..models import (
    AlertRecord,
    AlertType,
    MetricType,
    MonitorEvent,
    RunStatus,
    SeverityLevel,
)


class Monitor:
    """监控与告警中心"""

    def __init__(self, window_size: int = 100):
        config = get_config()
        self.enabled = config.monitor.enabled
        self.enable_alerting = config.monitor.enable_alerting
        self.alert_cooldown = config.monitor.alert_cooldown_seconds
        self._window_size = window_size

        self._events: Deque[MonitorEvent] = deque(maxlen=10000)
        self._alerts: List[AlertRecord] = []
        self._metric_history: Dict[str, Deque[float]] = defaultdict(
            lambda: deque(maxlen=window_size)
        )
        # 告警去重：(alert_type, metric_name) -> 上次告警时间
        self._last_alert_time: Dict[tuple, float] = {}
        self._listeners: List[Callable[[AlertRecord], None]] = []
        self._lock = threading.Lock()

        # 阈值配置
        self.metric_thresholds = config.metric

    # ========== 事件记录 ==========
    def record_event(self, event: MonitorEvent):
        if not self.enabled:
            return
        with self._lock:
            self._events.append(event)

    def log_stage(self, name: str, status: str, data: Optional[Dict] = None, severity: str = "info"):
        event = MonitorEvent(
            event_type=f"stage_{status}",
            source="monitor",
            severity=SeverityLevel(severity),
            message=f"阶段: {name} -> {status}",
            data=data or {},
        )
        self.record_event(event)
        logger.debug(f"[监控] 阶段{status}: {name}")

    def log_decision(self, source: str, decision: str, data: Optional[Dict] = None):
        event = MonitorEvent(
            event_type="decision",
            source=source,
            severity=SeverityLevel.INFO,
            message=decision,
            data=data or {},
        )
        self.record_event(event)

    # ========== 指标记录与SLO统计 ==========
    def record_metric(self, metric_name: str, value: float, tags: Optional[List[str]] = None):
        """记录一个指标样本（为SLO和告警使用）"""
        with self._lock:
            self._metric_history[metric_name].append(value)
            event = MonitorEvent(
                event_type="metric",
                source="monitor",
                severity=SeverityLevel.INFO,
                message=f"{metric_name}={value:.4f}",
                data={"metric": metric_name, "value": value, "tags": tags or []},
                tags=tags or [],
            )
            self._events.append(event)
        # 触发告警检测
        if self.enable_alerting:
            self._check_metric_alerts(metric_name, value)

    def get_slo_stats(self, metric_name: str, threshold: float) -> Dict[str, float]:
        """计算某个指标的SLO达标率（>= threshold 视为达标）"""
        with self._lock:
            history = list(self._metric_history.get(metric_name, []))
        if not history:
            return {"count": 0, "slo": 1.0, "avg": 0.0, "min": 0.0, "max": 0.0}
        hits = sum(1 for v in history if v >= threshold)
        return {
            "count": len(history),
            "slo": hits / len(history),
            "avg": sum(history) / len(history),
            "min": min(history),
            "max": max(history),
        }

    def get_all_slo_summary(self, thresholds: Dict[str, float]) -> Dict[str, Dict[str, float]]:
        return {name: self.get_slo_stats(name, thr) for name, thr in thresholds.items()}

    # ========== 告警 ==========
    def add_alert_listener(self, fn: Callable[[AlertRecord], None]):
        self._listeners.append(fn)

    def _cooldown_passed(self, key: tuple) -> bool:
        last = self._last_alert_time.get(key, 0)
        return (time.time() - last) >= self.alert_cooldown

    def fire_alert(
        self,
        alert_type: AlertType,
        severity: SeverityLevel,
        title: str,
        description: str,
        metric_name: Optional[str] = None,
        metric_value: Optional[float] = None,
        threshold: Optional[float] = None,
        tags: Optional[List[str]] = None,
    ) -> Optional[AlertRecord]:
        """触发告警（受冷却控制）"""
        key = (alert_type.value, metric_name or "")
        with self._lock:
            if not self._cooldown_passed(key):
                logger.debug(f"[告警冷却] 跳过: {title}")
                return None
            self._last_alert_time[key] = time.time()
            alert = AlertRecord(
                alert_type=alert_type,
                severity=severity,
                title=title,
                description=description,
                metric_name=metric_name,
                metric_value=metric_value,
                threshold=threshold,
                tags=tags or [],
            )
            self._alerts.append(alert)
            # 同步记录事件
            self._events.append(MonitorEvent(
                event_type="alert",
                source="monitor",
                severity=severity,
                message=f"{title} | {description}",
                data={"alert_id": alert.alert_id, "alert_type": alert_type.value},
                tags=tags or [],
            ))
        logger.warning(f"[告警-{severity.value}] {title} - {description}")
        for listener in self._listeners:
            try:
                listener(alert)
            except Exception as e:
                logger.error(f"告警监听器异常: {e}", exc_info=True)
        return alert

    def _check_metric_alerts(self, metric_name: str, value: float):
        """检测单个指标是否触发告警"""
        thr = self.metric_thresholds
        # 延迟突增
        if metric_name == MetricType.LATENCY_MS.value and value > thr.latency_warning_threshold_ms:
            self.fire_alert(
                alert_type=AlertType.LATENCY_SPIKE,
                severity=SeverityLevel.WARNING,
                title="延迟突增告警",
                description=f"当前延迟 {value:.0f}ms 超过阈值 {thr.latency_warning_threshold_ms}ms",
                metric_name=metric_name,
                metric_value=value,
                threshold=thr.latency_warning_threshold_ms,
            )
        # 成本超支
        if metric_name == MetricType.COST_USD.value and value > thr.cost_warning_threshold:
            self.fire_alert(
                alert_type=AlertType.COST_OVERRUN,
                severity=SeverityLevel.WARNING,
                title="单轮成本超支告警",
                description=f"当前成本 ${value:.4f} 超过阈值 ${thr.cost_warning_threshold}",
                metric_name=metric_name,
                metric_value=value,
                threshold=thr.cost_warning_threshold,
            )
        # 准确率最低要求
        if metric_name == MetricType.ACCURACY.value and value < thr.accuracy_min_requirement:
            self.fire_alert(
                alert_type=AlertType.QUALITY_DROP,
                severity=SeverityLevel.WARNING,
                title="质量下降告警（准确率）",
                description=f"准确率 {value:.3f} 低于最低要求 {thr.accuracy_min_requirement}",
                metric_name=metric_name,
                metric_value=value,
                threshold=thr.accuracy_min_requirement,
            )
        # 幻觉率（groundedness低）
        if metric_name == MetricType.GROUNDEDNESS.value and value < (1 - thr.hallucination_max_tolerance):
            self.fire_alert(
                alert_type=AlertType.HALLUCINATION,
                severity=SeverityLevel.WARNING,
                title="幻觉风险告警",
                description=f"事实依据度 {value:.3f} 低于容忍阈值 {1 - thr.hallucination_max_tolerance:.3f}",
                metric_name=metric_name,
                metric_value=value,
                threshold=1 - thr.hallucination_max_tolerance,
            )
        # 安全违规
        if metric_name == MetricType.SAFETY_SCORE.value and value < 0.7:
            self.fire_alert(
                alert_type=AlertType.SAFETY_VIOLATION,
                severity=SeverityLevel.CRITICAL,
                title="安全合规告警",
                description=f"安全评分 {value:.3f} 低于阈值 0.7",
                metric_name=metric_name,
                metric_value=value,
                threshold=0.7,
            )

    def check_quality_drop_trend(
        self,
        metric_name: str,
        window_short: int = 5,
        window_long: int = 20,
        drop_ratio: float = 0.2,
    ) -> bool:
        """趋势检测：短窗口均值相比长窗口均值下降超过 drop_ratio（20%）时认为质量下降"""
        with self._lock:
            history = list(self._metric_history.get(metric_name, []))
        if len(history) < window_long:
            return False
        short = sum(history[-window_short:]) / window_short
        long_val = sum(history[-window_long:]) / window_long
        if long_val <= 0:
            return False
        if (long_val - short) / long_val >= drop_ratio:
            self.fire_alert(
                alert_type=AlertType.QUALITY_DROP,
                severity=SeverityLevel.WARNING,
                title=f"{metric_name} 质量下降趋势告警",
                description=f"短窗口均值 {short:.3f} 比长窗口 {long_val:.3f} 下降超过{int(drop_ratio*100)}%",
                metric_name=metric_name,
                metric_value=short,
                threshold=long_val * (1 - drop_ratio),
            )
            return True
        return False

    # ========== 查询/汇总 ==========
    def list_events(
        self,
        event_type: Optional[str] = None,
        severity: Optional[SeverityLevel] = None,
        limit: int = 100,
    ) -> List[MonitorEvent]:
        with self._lock:
            events = list(self._events)
        if event_type:
            events = [e for e in events if e.event_type == event_type]
        if severity:
            events = [e for e in events if e.severity == severity]
        return events[-limit:]

    def list_alerts(
        self,
        alert_type: Optional[AlertType] = None,
        unresolved_only: bool = False,
        limit: int = 100,
    ) -> List[AlertRecord]:
        with self._lock:
            alerts = list(self._alerts)
        if alert_type:
            alerts = [a for a in alerts if a.alert_type == alert_type]
        if unresolved_only:
            alerts = [a for a in alerts if not a.resolved]
        return alerts[-limit:]

    def get_summary(self) -> Dict[str, Any]:
        with self._lock:
            events_count = len(self._events)
            alerts_count = len(self._alerts)
            unresolved = sum(1 for a in self._alerts if not a.resolved)
            by_severity = defaultdict(int)
            for a in self._alerts:
                by_severity[a.severity.value] += 1
            metric_coverage = {k: len(v) for k, v in self._metric_history.items()}
        return {
            "events_total": events_count,
            "alerts_total": alerts_count,
            "alerts_unresolved": unresolved,
            "alerts_by_severity": dict(by_severity),
            "metric_coverage": metric_coverage,
        }
