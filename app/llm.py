"""LLM调用包装（可选，仅在LLM-Judge开启且有API密钥时使用）。

离线环境（无密钥）下所有评估器自动跳过，不阻塞主流程。
"""
import asyncio
import json
from typing import Any, Dict, Optional

from .config import get_config
from .logger import logger


class LLM:
    """轻量LLM客户端，兼容OpenAI协议，用于LLM-as-Judge。"""

    def __init__(self, config_override=None):
        self.cfg = config_override or get_config().llm

    @property
    def available(self) -> bool:
        return bool(self.cfg.api_key)

    async def _call_http(self, messages, **kwargs):
        """基于httpx/aiohttp调用OpenAI兼容接口"""
        try:
            import aiohttp  # type: ignore
        except ImportError:
            aiohttp = None
        if aiohttp is None:
            raise RuntimeError("aiohttp未安装，无法调用LLM API")
        headers = {
            "Authorization": f"Bearer {self.cfg.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": kwargs.get("model", self.cfg.model),
            "messages": messages,
            "max_tokens": kwargs.get("max_tokens", self.cfg.max_tokens),
            "temperature": kwargs.get("temperature", self.cfg.temperature),
        }
        timeout = aiohttp.ClientTimeout(total=kwargs.get("timeout", self.cfg.timeout))
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.post(
                f"{self.cfg.base_url.rstrip('/')}/chat/completions",
                headers=headers,
                json=payload,
            ) as resp:
                if resp.status != 200:
                    text = await resp.text()
                    raise RuntimeError(f"LLM API 失败: {resp.status} - {text}")
                data = await resp.json()
                return data

    async def ask(self, prompt: str, system_prompt: str = "你是一个专业的AI助手。", **kwargs) -> str:
        if not self.available:
            raise RuntimeError("LLM API Key 未配置，无法调用")
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ]
        data = await self._call_http(messages, **kwargs)
        try:
            return data["choices"][0]["message"]["content"]
        except (KeyError, IndexError) as e:
            raise RuntimeError(f"LLM响应格式异常: {data}") from e

    async def ask_json(self, prompt: str, system_prompt: str = "你是一个专业的AI助手，必须严格返回JSON格式。", **kwargs) -> Dict[str, Any]:
        if not self.available:
            raise RuntimeError("LLM API Key 未配置，无法调用")
        text = await self.ask(prompt, system_prompt=system_prompt, **kwargs)
        text = text.strip()
        # 兼容 Markdown 代码块包裹
        if text.startswith("```"):
            text = text.strip("`")
            if text.lower().startswith("json"):
                text = text[4:]
            text = text.strip("`\n")
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            # 尝试提取第一个 {} 块
            start = text.find("{")
            end = text.rfind("}")
            if start != -1 and end != -1 and end > start:
                try:
                    return json.loads(text[start:end + 1])
                except json.JSONDecodeError:
                    pass
            raise
