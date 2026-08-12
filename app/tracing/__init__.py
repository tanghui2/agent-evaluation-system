"""追踪模块 - 兼容LangSmith/Langfuse格式

Tracer负责：
- 创建和管理Trace + Span层级结构
- 上下文栈：支持 with tracer.span(...) 嵌套
- 导出为LangSmith/Langfuse兼容格式
- 本地持久化（JSON文件）
"""
import contextlib
import json
import os
import threading
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional

from ..logger import logger
from ..models import RunStatus, Trace, TraceSpan


class _ContextState(threading.local):
    """线程本地上下文栈"""
    def __init__(self):
        super().__init__()
        self.stack: List[TraceSpan] = []
        self.active_trace: Optional[Trace] = None


class Tracer:
    """追踪器

    使用方式：
        tracer = Tracer()
        with tracer.trace("my_agent") as trace:
            with tracer.span("step1", span_type="step") as span1:
                with tracer.span("call_llm", span_type="llm", model="qwen") as llm_span:
                    ...
                    llm_span.output_data = {"text": "..."}
                    llm_span.tokens_output = 50
            result = trace.end(status=RunStatus.COMPLETED)
    """

    def __init__(self, export_dir: Optional[str] = None):
        self._ctx = _ContextState()
        self._traces: List[Trace] = []
        self._lock = threading.Lock()
        self.export_dir = Path(export_dir or "traces")
        self.export_dir.mkdir(parents=True, exist_ok=True)

    # ========== Trace 管理 ==========
    @contextlib.contextmanager
    def trace(
        self,
        name: str = "agent_run",
        session_id: Optional[str] = None,
        user_id: Optional[str] = None,
        tags: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Generator[Trace, None, None]:
        """上下文管理器：开启一次完整Trace"""
        trace = Trace(
            name=name, session_id=session_id, user_id=user_id,
            tags=tags or [], metadata=metadata or {},
        )
        old_trace = self._ctx.active_trace
        old_stack = list(self._ctx.stack)
        self._ctx.active_trace = trace
        self._ctx.stack.clear()
        try:
            yield trace
        except Exception as e:
            trace.end(status=RunStatus.FAILED, error=str(e))
            raise
        finally:
            if trace.finished_at is None:
                trace.end(status=RunStatus.COMPLETED)
            with self._lock:
                self._traces.append(trace)
            self._ctx.active_trace = old_trace
            self._ctx.stack = old_stack

    def start_trace(self, **kwargs) -> Trace:
        """非上下文方式启动Trace（需要手动调用end_trace）"""
        trace = Trace(**kwargs)
        self._ctx.active_trace = trace
        self._ctx.stack.clear()
        return trace

    def end_trace(self, status: RunStatus = RunStatus.COMPLETED, error: Optional[str] = None) -> Optional[Trace]:
        trace = self._ctx.active_trace
        if trace is None:
            return None
        trace.end(status=status, error=error)
        with self._lock:
            self._traces.append(trace)
        self._ctx.active_trace = None
        self._ctx.stack.clear()
        return trace

    # ========== Span 管理 ==========
    @contextlib.contextmanager
    def span(
        self,
        name: str,
        span_type: str = "step",
        model: Optional[str] = None,
        tags: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        input_data: Optional[Dict[str, Any]] = None,
    ) -> Generator[TraceSpan, None, None]:
        """上下文管理器：开启一个Span"""
        trace = self._ctx.active_trace
        if trace is None:
            # 没有活跃Trace时自动创建一个
            trace = Trace(name="auto_trace")
            self._ctx.active_trace = trace
        parent = self._ctx.stack[-1] if self._ctx.stack else None
        span = TraceSpan(
            trace_id=trace.trace_id,
            parent_span_id=parent.span_id if parent else None,
            name=name,
            span_type=span_type,
            model=model,
            tags=tags or [],
            metadata=metadata or {},
            input_data=input_data or {},
            status=RunStatus.RUNNING,
        )
        self._ctx.stack.append(span)
        try:
            yield span
        except Exception as e:
            span.end(status=RunStatus.FAILED, error=str(e))
            trace.add_span(span)
            raise
        finally:
            if span.finished_at is None:
                span.end(status=RunStatus.COMPLETED)
            trace.add_span(span)
            if self._ctx.stack and self._ctx.stack[-1] is span:
                self._ctx.stack.pop()

    # ========== 查询 ==========
    def list_traces(self) -> List[Trace]:
        with self._lock:
            return list(self._traces)

    def get_trace(self, trace_id: str) -> Optional[Trace]:
        with self._lock:
            return next((t for t in self._traces if t.trace_id == trace_id), None)

    def get_total_tokens(self) -> Dict[str, int]:
        """汇总Token消耗"""
        total_in = 0
        total_out = 0
        total_cost = 0.0
        for t in self._traces:
            for s in t.spans:
                total_in += s.tokens_input
                total_out += s.tokens_output
                total_cost += s.cost_usd
        return {
            "tokens_input": total_in,
            "tokens_output": total_out,
            "tokens_total": total_in + total_out,
            "cost_usd": total_cost,
        }

    def get_summary(self) -> Dict[str, Any]:
        traces = self.list_traces()
        traces_count = len(traces)
        if traces_count == 0:
            return {"traces": 0}
        durations = [t.duration_ms for t in traces if t.duration_ms]
        success = sum(1 for t in traces if t.status == RunStatus.COMPLETED)
        return {
            "trace_count": traces_count,
            "success_count": success,
            "success_rate": success / traces_count,
            "avg_duration_ms": sum(durations) / len(durations) if durations else 0,
            "total_spans": sum(len(t.spans) for t in traces),
            "token_summary": self.get_total_tokens(),
        }

    # ========== 导出 ==========
    def export_to_langsmith(self, path: Optional[str] = None) -> str:
        """导出为LangSmith兼容的JSON格式"""
        # Trace在LangSmith中也是Run，加上spans作为children
        full_runs: List[Dict[str, Any]] = []
        for t in self.list_traces():
            run = {
                "id": t.trace_id,
                "name": t.name,
                "run_type": "chain",
                "start_time": t.started_at,
                "end_time": t.finished_at,
                "extra": {"tags": t.tags, "metadata": t.metadata},
                "status": t.status.value,
                "error": t.error,
                "children": [s.to_langsmith_dict() for s in t.spans],
            }
            full_runs.append(run)
        if path is None:
            path = str(self.export_dir / "langsmith_export.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(full_runs, f, ensure_ascii=False, indent=2, default=str)
        logger.info(f"LangSmith格式已导出: {path}")
        return path

    def export_to_langfuse(self, path: Optional[str] = None) -> str:
        """导出为Langfuse兼容的JSON格式"""
        data = []
        for t in self.list_traces():
            trace_doc = {
                "id": t.trace_id,
                "name": t.name,
                "session_id": t.session_id,
                "user_id": t.user_id,
                "tags": t.tags,
                "metadata": t.metadata,
                "release": "1.0.0",
                "version": "1.0.0",
                "public": False,
                "timestamp": t.started_at,
                "observations": [s.to_langfuse_dict() for s in t.spans],
            }
            data.append(trace_doc)
        if path is None:
            path = str(self.export_dir / "langfuse_export.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2, default=str)
        logger.info(f"Langfuse格式已导出: {path}")
        return path

    def export_summary_json(self, path: Optional[str] = None) -> str:
        summary = self.get_summary()
        if path is None:
            path = str(self.export_dir / "traces_summary.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        return path
