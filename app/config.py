"""配置管理模块 - 单例模式"""
import os
import threading
from pathlib import Path
from typing import Optional

import tomllib
from pydantic import BaseModel, Field


class EvaluatorSettings(BaseModel):
    """评估器配置"""
    default_threshold: float = Field(default=0.6, description="默认通过阈值")
    enable_llm_judge: bool = Field(default=False, description="是否启用LLM-as-Judge（默认关闭以支持离线运行）")
    max_evaluation_workers: int = Field(default=4, description="并行评估最大worker数")
    evaluation_timeout: int = Field(default=60, description="单次评估超时秒数")


class MetricSettings(BaseModel):
    """指标配置"""
    latency_warning_threshold_ms: int = Field(default=3000, description="延迟告警阈值（毫秒）")
    cost_warning_threshold: float = Field(default=0.1, description="单轮成本告警阈值（美元）")
    accuracy_min_requirement: float = Field(default=0.7, description="准确率最低要求")
    hallucination_max_tolerance: float = Field(default=0.2, description="幻觉率最大容忍度")


class MonitorSettings(BaseModel):
    """监控配置"""
    enabled: bool = Field(default=True, description="是否启用监控")
    trace_all_calls: bool = Field(default=True, description="是否追踪所有调用")
    enable_alerting: bool = Field(default=True, description="是否启用告警")
    alert_cooldown_seconds: int = Field(default=60, description="同类告警冷却时间")
    data_retention_days: int = Field(default=30, description="追踪数据保留天数")


class LLMSettings(BaseModel):
    """LLM配置（用于LLM-as-Judge，留空可用离线评估）"""
    model: str = Field(default="qwen3.7-plus")
    base_url: str = Field(default="https://dashscope.aliyuncs.com/compatible-mode/v1")
    api_key: str = Field(default="")
    max_tokens: int = Field(default=2048)
    temperature: float = Field(default=0.0)
    timeout: int = Field(default=60)


class AppConfig(BaseModel):
    """应用配置"""
    evaluator: EvaluatorSettings = Field(default_factory=EvaluatorSettings)
    metric: MetricSettings = Field(default_factory=MetricSettings)
    monitor: MonitorSettings = Field(default_factory=MonitorSettings)
    llm: LLMSettings = Field(default_factory=LLMSettings)


class Config:
    """全局配置 - 单例模式"""
    _instance: Optional["Config"] = None
    _lock: threading.Lock = threading.Lock()

    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self._initialized = True
        self._config: Optional[AppConfig] = None

    def load(self, config_path: Optional[str] = None) -> AppConfig:
        """加载配置"""
        if self._config is not None:
            return self._config

        if config_path is None:
            config_path = os.getenv(
                "CONFIG_PATH",
                str(Path(__file__).parent.parent / "config" / "config.toml"),
            )

        config_data = {}
        if os.path.exists(config_path):
            with open(config_path, "rb") as f:
                config_data = tomllib.load(f)

        llm_data = config_data.get("llm", {})
        env_api_key = os.getenv("DASHSCOPE_API_KEY", "")
        if env_api_key:
            llm_data["api_key"] = env_api_key

        self._config = AppConfig(
            evaluator=EvaluatorSettings(**config_data.get("evaluator", {})),
            metric=MetricSettings(**config_data.get("metric", {})),
            monitor=MonitorSettings(**config_data.get("monitor", {})),
            llm=LLMSettings(**llm_data),
        )
        return self._config

    @property
    def evaluator(self) -> EvaluatorSettings:
        if self._config is None:
            self.load()
        return self._config.evaluator

    @property
    def metric(self) -> MetricSettings:
        if self._config is None:
            self.load()
        return self._config.metric

    @property
    def monitor(self) -> MonitorSettings:
        if self._config is None:
            self.load()
        return self._config.monitor

    @property
    def llm(self) -> LLMSettings:
        if self._config is None:
            self.load()
        return self._config.llm


def get_config(config_path: Optional[str] = None) -> AppConfig:
    """获取配置"""
    config = Config()
    return config.load(config_path)
