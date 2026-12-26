# -*- coding: utf-8 -*-
"""会话级策略管理、黑白名单与自适应防抖窗口计算（纯标准库，零依赖）。"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any


def parse_id_set(raw: Any) -> set[str]:
    """将逗号/中文逗号/换行分隔的字符串或集合解析为规范化字符串集合。"""
    if not raw:
        return set()
    if isinstance(raw, (list, set, tuple)):
        return {str(item).strip() for item in raw if str(item).strip()}
    if isinstance(raw, str):
        parts = re.split(r"[,，\r\n]+", raw)
        return {p.strip() for p in parts if p.strip()}
    return set()


def parse_session_overrides(raw: Any) -> dict[str, dict[str, Any]]:
    """安全解析按群/UMO 覆盖配置的 JSON 字典；无效内容静默回退为空字典。"""
    data: Any = raw
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            return {}
        try:
            data = json.loads(stripped)
        except Exception:
            return {}
    if not isinstance(data, dict):
        return {}
    result: dict[str, dict[str, Any]] = {}
    for k, v in data.items():
        key = str(k).strip()
        if key and isinstance(v, dict):
            result[key] = dict(v)
    return result


@dataclass
class EffectivePolicy:
    """某个事件解析后的最终生效策略。"""

    exempt: bool
    gate_enabled: bool
    debounce_enabled: bool
    debounce_timeout: float
    at_threshold: int
    window_seconds: float
    scope_key: str = ""


class PolicyManager:
    """管理全局默认、管理员/用户白名单、群黑白名单及按会话参数覆盖。"""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.exempt_admin: bool = False
        self.whitelist_users: set[str] = set()
        self.group_policy_mode: str = "blacklist"
        self.group_policy_list: set[str] = set()
        self.session_overrides: dict[str, dict[str, Any]] = {}
        self.default_gate_enabled: bool = True
        self.default_debounce_enabled: bool = True
        self.default_debounce_timeout: float = 8.0
        self.default_at_threshold: int = 2
        self.default_window_seconds: float = 30.0
        self.update_config(config or {})

    def update_config(self, config: dict[str, Any]) -> None:
        self.default_gate_enabled = bool(config.get("enabled", True))
        self.default_debounce_enabled = bool(config.get("enable_debounce", True))
        self.default_debounce_timeout = float(config.get("debounce_timeout", 8.0))
        self.default_at_threshold = int(config.get("at_threshold", 2))
        self.default_window_seconds = float(config.get("window_seconds", 30.0))

        self.exempt_admin = bool(config.get("exempt_admin", False))
        self.whitelist_users = parse_id_set(config.get("whitelist_users", ""))
        mode = str(config.get("group_policy_mode", "blacklist") or "blacklist").strip().lower()
        self.group_policy_mode = mode if mode in ("blacklist", "whitelist") else "blacklist"
        self.group_policy_list = parse_id_set(config.get("group_policy_list", ""))
        self.session_overrides = parse_session_overrides(config.get("session_overrides", ""))

    def resolve(
        self,
        *,
        umo: str = "",
        group_id: str = "",
        session_id: str = "",
        sender_id: str = "",
        is_private: bool = False,
        is_admin: bool = False,
    ) -> EffectivePolicy:
        umo_s = str(umo or "").strip()
        group_s = str(group_id or "").strip()
        session_s = str(session_id or "").strip()
        sender_s = str(sender_id or "").strip()

        gate_enabled = self.default_gate_enabled
        debounce_enabled = self.default_debounce_enabled
        debounce_timeout = self.default_debounce_timeout
        at_threshold = self.default_at_threshold
        window_seconds = self.default_window_seconds
        scope_key = ""

        # 1. 管理员免门禁/防抖 或 白名单用户直接豁免
        if (self.exempt_admin and is_admin) or (sender_s and sender_s in self.whitelist_users):
            return EffectivePolicy(
                exempt=True,
                gate_enabled=False,
                debounce_enabled=False,
                debounce_timeout=debounce_timeout,
                at_threshold=at_threshold,
                window_seconds=window_seconds,
                scope_key=scope_key,
            )

        # 2. 群聊黑白名单（私聊不参与群策略筛选）
        if not is_private and self.group_policy_list:
            candidates = {c for c in (group_s, umo_s, session_s) if c}
            matched = bool(candidates & self.group_policy_list)
            if self.group_policy_mode == "blacklist" and matched:
                gate_enabled = False
                debounce_enabled = False
            elif self.group_policy_mode == "whitelist" and not matched:
                gate_enabled = False
                debounce_enabled = False

        # 3. 按会话覆盖：优先级 umo > group_id > session_id
        override: dict[str, Any] | None = None
        for key in (umo_s, group_s, session_s):
            if key and key in self.session_overrides:
                override = self.session_overrides[key]
                scope_key = key
                break

        if override is not None:
            if "enabled" in override:
                gate_enabled = bool(override["enabled"])
            if "enable_debounce" in override:
                debounce_enabled = bool(override["enable_debounce"])
            if "debounce_timeout" in override:
                try:
                    debounce_timeout = float(override["debounce_timeout"])
                except (TypeError, ValueError):
                    pass
            if "at_threshold" in override:
                try:
                    at_threshold = int(override["at_threshold"])
                except (TypeError, ValueError):
                    pass
            if "window_seconds" in override:
                try:
                    window_seconds = float(override["window_seconds"])
                except (TypeError, ValueError):
                    pass

        return EffectivePolicy(
            exempt=False,
            gate_enabled=gate_enabled,
            debounce_enabled=debounce_enabled,
            debounce_timeout=debounce_timeout,
            at_threshold=at_threshold,
            window_seconds=window_seconds,
            scope_key=scope_key,
        )

    def set_session_override(
        self,
        target_key: str,
        *,
        gate_enabled: bool | None = None,
        debounce_enabled: bool | None = None,
    ) -> dict[str, Any]:
        """更新指定群/会话的热开关覆盖并返回完整覆盖字典。"""
        key = str(target_key or "").strip()
        if not key:
            return self.session_overrides
        entry = self.session_overrides.setdefault(key, {})
        if gate_enabled is not None:
            entry["enabled"] = bool(gate_enabled)
        if debounce_enabled is not None:
            entry["enable_debounce"] = bool(debounce_enabled)
        return self.session_overrides

    def export_overrides_json(self) -> str:
        """导出为格式化 JSON 字符串，用于回写 AstrBot 配置。"""
        return json.dumps(self.session_overrides, ensure_ascii=False, indent=2)


def compute_adaptive_wait(
    base_timeout: float,
    score: float,
    threshold: float,
    *,
    max_total_wait: float = 20.0,
    elapsed: float = 0.0,
    adaptive: bool = True,
) -> float:
    """根据完整度分数与累计已等待时长计算自适应防抖等待秒数。"""
    if base_timeout <= 0:
        return 0.0

    wait = float(base_timeout)
    if adaptive and threshold > 0 and 0.0 <= score < threshold:
        ratio = score / threshold
        if ratio >= 0.75:
            wait = min(base_timeout, max(1.5, base_timeout * 0.45))
        elif ratio >= 0.45:
            wait = min(base_timeout, max(2.0, base_timeout * 0.75))

    if max_total_wait > 0:
        remaining = max(0.0, float(max_total_wait) - max(0.0, float(elapsed)))
        wait = min(wait, remaining)

    return max(0.0, wait)
