# -*- coding: utf-8 -*-
"""智能艾特门禁核心判定器（AtGatekeeper）

支持 JEV 语义意图模型决策与纯规则状态机兜底。
"""
from __future__ import annotations

import asyncio
import re
import time
from dataclasses import dataclass, field
from typing import Any

from .jev_client import JevClient


@dataclass
class AtRecord:
    timestamp: float
    text: str
    has_media: bool


_ACTIVE_RUN_TIMEOUT_SEC = 180.0


@dataclass
class Decision:
    should_block: bool
    reason: str
    at_count: int
    is_active_run: bool
    score: float | None = None
    should_send_feedback: bool = False


def is_at_bot(event: Any) -> bool:
    """检查事件是否 @ 了当前机器人（纯鸭子类型，零依赖）"""
    # 1. 私聊事件不存在艾特机器人概念，不纳入艾特门禁
    is_private_fn = getattr(event, "is_private_chat", None)
    if callable(is_private_fn) and is_private_fn():
        return False
    umo = str(getattr(event, "unified_msg_origin", "") or "")
    if ":FriendMessage:" in umo:
        return False

    # 2. 检查唤醒词或 AstrBot 标记（仅群聊有效）
    if getattr(event, "is_at_or_wake_command", False):
        return True
    get_self_id = getattr(event, "get_self_id", None)
    self_id = str(get_self_id() if callable(get_self_id) else getattr(event, "self_id", "") or "")
    message_obj = getattr(event, "message_obj", None)
    message = getattr(message_obj, "message", []) or []
    for comp in message:
        cname = type(comp).__name__
        raw_type = getattr(comp, "type", "")
        comp_type = str(getattr(raw_type, "value", raw_type) or "").lower()
        if cname in ("At", "AtComp", "AtAll") or cname.endswith("At") or comp_type in ("at", "atall"):
            qq = str(getattr(comp, "qq", "") or "")
            if cname == "AtAll" or comp_type == "atall" or qq == "all" or getattr(comp, "all", False):
                return True
            if self_id and qq == self_id:
                return True
    return False


def extract_content(event: Any) -> tuple[str, bool]:
    """提取消息中的纯文本与媒体标识（纯鸭子类型，零依赖）"""
    plain_parts: list[str] = []
    has_media = False
    message_obj = getattr(event, "message_obj", None)
    message = getattr(message_obj, "message", []) or []
    for comp in message:
        cname = type(comp).__name__
        if cname in ("Plain", "PlainComp") or "Plain" in cname or (hasattr(comp, "text") and not hasattr(comp, "qq")):
            text = getattr(comp, "text", "") or ""
            if text:
                plain_parts.append(text)
        elif cname in ("Image", "ImageComp", "Record", "Video") or any(m in cname for m in ("Image", "Record", "Video", "Audio")):
            has_media = True

    full_text = "".join(plain_parts)
    if not full_text:
        full_text = getattr(event, "message_str", "") or ""
    return full_text, has_media


class AtGatekeeper:
    def __init__(
        self,
        config: dict[str, Any] | None = None,
        provider_getter: Any = None,
    ) -> None:
        self.jev_client = JevClient(config or {}, provider_getter=provider_getter)
        self.update_config(config or {})
        # key: (umo, sender_id) -> list[AtRecord]
        self._history: dict[tuple[str, str], list[AtRecord]] = {}
        # key: (umo, sender_id) -> start_timestamp
        self._active_runs: dict[tuple[str, str], float] = {}
        # key: (umo, sender_id) -> text of current in-flight question
        self._active_run_questions: dict[tuple[str, str], str] = {}
        # key: (umo, sender_id) -> blocked count during current active run
        self._active_run_blocked_counts: dict[tuple[str, str], int] = {}
        # key: (umo, sender_id) set where feedback was already sent in current run
        self._active_run_feedback_sent: set[tuple[str, str]] = set()
        # key: (umo, sender_id) -> last_reply_timestamp
        self._last_reply_times: dict[tuple[str, str], float] = {}
        # 拦截与反馈统计
        self.stats_intercepted_total: int = 0
        self.stats_intercepted_by_reason: dict[str, int] = {}
        self.stats_jev_evaluations: int = 0
        self.stats_feedback_sent: int = 0

    def update_config(self, config: dict[str, Any]) -> None:
        self.enabled: bool = bool(config.get("enabled", True))
        self.at_threshold: int = int(config.get("at_threshold", 2))
        self.window_seconds: float = float(config.get("window_seconds", 30))
        self.suppress_empty_at: bool = bool(config.get("suppress_empty_at", True))
        self.suppress_during_active_run: bool = bool(
            config.get("suppress_during_active_run", True)
        )
        self.cooldown_after_reply_sec: float = float(
            config.get("cooldown_after_reply_sec", 5)
        )
        self.allow_distinct_questions: bool = bool(
            config.get("allow_distinct_questions", True)
        )
        self.min_distinct_length: int = int(config.get("min_distinct_length", 3))
        self.log_intercept: bool = bool(config.get("log_intercept", True))

        fb_mode = str(config.get("active_run_feedback_mode", "none") or "none").strip().lower()
        self.active_run_feedback_mode: str = fb_mode if fb_mode in ("none", "reaction", "text") else "none"
        self.active_run_feedback_after: int = max(1, int(config.get("active_run_feedback_after", 2)))
        self.active_run_feedback_emoji: str = str(config.get("active_run_feedback_emoji", "⏳") or "⏳").strip()
        self.active_run_feedback_text: str = str(
            config.get("active_run_feedback_text", "正在处理上一条，请稍等一下~") or "正在处理上一条，请稍等一下~"
        ).strip()

        raw_keywords = config.get(
            "rush_keywords",
            "?,？,??,？？,在吗,在么,人呢,说话,快点,出来,喂,hi,hello,ciallo",
        )
        if isinstance(raw_keywords, str):
            parts = [p.strip().lower() for p in raw_keywords.replace("，", ",").split(",") if p.strip()]
            self.rush_keywords: set[str] = set(parts)
        elif isinstance(raw_keywords, (list, set)):
            self.rush_keywords = {str(k).strip().lower() for k in raw_keywords if str(k).strip()}
        else:
            self.rush_keywords = set()

        self.jev_client.update_config(config)

    def mark_run_begin(
        self,
        umo: str,
        sender_id: str,
        question_text: str = "",
        now: float | None = None,
    ) -> None:
        """记录某个 UMO / 发送者的 Agent 开始执行"""
        ts = now if now is not None else time.time()
        key = (umo, str(sender_id))
        self._active_runs[key] = ts
        if question_text:
            self._active_run_questions[key] = self.clean_text(question_text)
        else:
            self._active_run_questions.pop(key, None)
        self._active_run_blocked_counts.pop(key, None)
        self._active_run_feedback_sent.discard(key)

    def mark_run_done(
        self,
        umo: str,
        sender_id: str,
        now: float | None = None,
        *,
        succeeded: bool = True,
    ) -> None:
        """记录某个 UMO / 发送者的 Agent 执行结束；仅成功完成时启动冷却期"""
        ts = now if now is not None else time.time()
        key = (umo, str(sender_id))
        self._active_runs.pop(key, None)
        self._active_run_questions.pop(key, None)
        self._active_run_blocked_counts.pop(key, None)
        self._active_run_feedback_sent.discard(key)
        if succeeded:
            self._last_reply_times[key] = ts

    def reset_state(
        self,
        *,
        umo: str | None = None,
        sender_id: str | None = None,
    ) -> int:
        """按全局 / 会话 / 用户清理门禁状态，返回清理的记录键数量。"""
        def _match(k: tuple[str, str]) -> bool:
            if umo is not None and k[0] != umo:
                return False
            if sender_id is not None and k[1] != str(sender_id):
                return False
            return True

        removed = 0
        for mapping in (
            self._history,
            self._active_runs,
            self._active_run_questions,
            self._last_reply_times,
            self._active_run_blocked_counts,
        ):
            keys = [k for k in list(mapping.keys()) if _match(k)]
            for k in keys:
                mapping.pop(k, None)
                removed += 1
        sent_keys = [k for k in list(self._active_run_feedback_sent) if _match(k)]
        for k in sent_keys:
            self._active_run_feedback_sent.discard(k)
            removed += 1
        return removed

    def clean_text(self, text: str) -> str:
        """清理纯文本（去除首尾空白、常见 At 标记残留，保留邮箱/装饰器/无空格粘连正文）"""
        if not text:
            return ""
        t = re.sub(r"\[At:[^\]]+\]", "", text)
        t = re.sub(r"\[CQ:at,[^\]]+\]", "", t)
        t = re.sub(r"(?:^|[ \t])@[^\s@]+(?=[ \t])", " ", t)
        return t.strip()

    def is_rush_phrase(self, text: str) -> bool:
        """判断是否为常见催促词或无意义短语（规则兜底用）"""
        cleaned = self.clean_text(text).lower()
        if not cleaned:
            return True
        if cleaned in self.rush_keywords:
            return True
        stripped_punct = re.sub(r"[\s\?？!！\.。…~～、，,\-_/]+", "", cleaned)
        if not stripped_punct:
            return True
        if stripped_punct in self.rush_keywords:
            return True
        return False

    async def evaluate(
        self,
        umo: str,
        sender_id: str,
        is_at_bot: bool,
        raw_text: str,
        has_media: bool = False,
        now: float | None = None,
        *,
        at_threshold: int | None = None,
        window_seconds: float | None = None,
    ) -> Decision:
        """评估一条到达的消息是否应当被智能门禁拦截（支持 JEV 语义模型决策与规则兜底）"""
        ts = now if now is not None else time.time()
        key = (umo, str(sender_id))
        eff_threshold = self.at_threshold if at_threshold is None else int(at_threshold)
        eff_window = self.window_seconds if window_seconds is None else float(window_seconds)

        if not self.enabled:
            return Decision(should_block=False, reason="plugin_disabled", at_count=0, is_active_run=False)

        if not is_at_bot:
            return Decision(should_block=False, reason="not_at_bot", at_count=0, is_active_run=False)

        text = self.clean_text(raw_text)
        is_empty = (not text) and (not has_media)

        # 检查当前是否处于活跃生成中（超时超过 180s 视作孤儿丢弃）
        is_active = False
        in_flight_question = ""
        if key in self._active_runs:
            run_start = self._active_runs[key]
            if ts - run_start < _ACTIVE_RUN_TIMEOUT_SEC:
                is_active = True
                in_flight_question = self._active_run_questions.get(key, "")
            else:
                self._active_runs.pop(key, None)
                self._active_run_questions.pop(key, None)
                self._active_run_blocked_counts.pop(key, None)
                self._active_run_feedback_sent.discard(key)

        last_reply = self._last_reply_times.get(key, 0.0)
        is_within_cooldown = (last_reply > 0.0) and ((ts - last_reply) < self.cooldown_after_reply_sec)

        # 统计滑动时间窗口历史
        records = self._history.setdefault(key, [])
        cutoff = ts - eff_window
        records = [r for r in records if r.timestamp >= cutoff]
        records.append(AtRecord(timestamp=ts, text=text, has_media=has_media))
        self._history[key] = records
        count = len(records)

        # 1. 纯空 @（无任何文本且无媒体）：手抖连发或无意义点按
        # 除非配置了强制将纯空@也交给Jev（jev_judge_all），否则快速规则拦截，0 Token 0 延迟
        if is_empty and self.suppress_empty_at and not self.jev_client.judge_all:
            if is_active and self.suppress_during_active_run:
                return self._intercept("empty_at_during_active_run", key, ts, text, has_media, is_active)
            if is_within_cooldown:
                return self._intercept("empty_at_within_reply_cooldown", key, ts, text, has_media, is_active)
            if count > eff_threshold:
                return self._intercept(f"empty_at_threshold_exceeded(count={count})", key, ts, text, has_media, is_active)

        # 2. 如果启用了 JEV 语义模型，仅在满足门禁触发条件时才交由模型做出概率判定
        needs_jev_judgment = False
        if self.jev_client.is_available:
            if is_active and self.suppress_during_active_run:
                needs_jev_judgment = True
            elif count > eff_threshold:
                needs_jev_judgment = True
            elif is_empty and is_within_cooldown and self.jev_client.judge_all:
                needs_jev_judgment = True

        if needs_jev_judgment:
            self.stats_jev_evaluations += 1
            prev_non_empty = next((r.text for r in reversed(records[:-1]) if r.text), "")
            previous_text = in_flight_question or prev_non_empty
            bot_status = (
                "generating_reply"
                if is_active
                else ("just_replied_cooldown" if is_within_cooldown else "idle")
            )
            status_desc = (
                "正在生成回答"
                if is_active
                else ("刚回复完成（冷却保护期内）" if is_within_cooldown else "空闲")
            )
            context = {
                "bot_status": bot_status,
                "at_count": count,
                "previous_text": previous_text,
                "dialogue_context": f"用户在最近{eff_window:.0f}秒内连续@了{count}次，上一轮状态为{status_desc}。",
            }
            should_respond, score, reason = await self.jev_client.evaluate_should_respond(
                text=raw_text or "（纯艾特，无文字）",
                context=context,
                umo=umo,
            )

            # JEV 给出有效概率分数（score >= 0）
            if score >= 0.0:
                if not should_respond:
                    # Jev 判定不需要回复（催促/多余） -> 拦截
                    return self._intercept(f"jev_rejected(p={score:.3f},count={count})", key, ts, text, has_media, is_active, score=score)
                else:
                    # Jev 判定需要回复（有新需求/新问题） -> 放行
                    return Decision(
                        should_block=False,
                        reason=f"jev_approved(p={score:.3f},count={count})",
                        at_count=count,
                        is_active_run=is_active,
                        score=score,
                    )
            # JEV 网络异常/超时/无可用Provider等导致 score == -1 -> 降级走下面的规则兜底

        # 3. 规则兜底逻辑（JEV未配置或调用降级）
        is_rush = (not is_empty) and self.is_rush_phrase(raw_text) and (not has_media)

        # 3.1 活跃生成中
        if is_active and self.suppress_during_active_run:
            if is_empty and self.suppress_empty_at:
                return self._intercept("empty_at_during_active_run", key, ts, text, has_media, is_active)
            if is_rush:
                return self._intercept("rush_during_active_run", key, ts, text, has_media, is_active)

        # 3.2 回复冷却期内
        if is_within_cooldown:
            if is_empty and self.suppress_empty_at:
                return self._intercept("empty_at_within_reply_cooldown", key, ts, text, has_media, is_active)
            if is_rush:
                return self._intercept("rush_within_reply_cooldown", key, ts, text, has_media, is_active)

        # 3.3 窗口内频次超标
        if count > eff_threshold:
            if is_empty:
                if self.suppress_empty_at:
                    return self._intercept(f"empty_at_threshold_exceeded(count={count})", key, ts, text, has_media, is_active)
                return Decision(should_block=False, reason="empty_at_allowed", at_count=count, is_active_run=is_active)
            if is_rush:
                return self._intercept(f"rush_threshold_exceeded(count={count})", key, ts, text, has_media, is_active)

            if self.allow_distinct_questions and len(text) >= self.min_distinct_length and not is_rush:
                prev_texts = [r.text for r in records[:-1] if r.text]
                if prev_texts and text == prev_texts[-1]:
                    return self._intercept(f"duplicate_text_threshold_exceeded(count={count})", key, ts, text, has_media, is_active)
                return Decision(should_block=False, reason=f"distinct_question_allowed(count={count})", at_count=count, is_active_run=is_active)

            return self._intercept(f"multiple_at_rate_limited(count={count})", key, ts, text, has_media, is_active)

        return Decision(should_block=False, reason="normal", at_count=count, is_active_run=is_active)

    def _intercept(
        self,
        reason: str,
        key: tuple[str, str],
        ts: float,
        text: str,
        has_media: bool,
        is_active: bool,
        score: float | None = None,
    ) -> Decision:
        self.stats_intercepted_total += 1
        bucket = reason.split("(", 1)[0]
        self.stats_intercepted_by_reason[bucket] = (
            self.stats_intercepted_by_reason.get(bucket, 0) + 1
        )
        should_send_feedback = False
        if is_active:
            blocked_cnt = self._active_run_blocked_counts.get(key, 0) + 1
            self._active_run_blocked_counts[key] = blocked_cnt
            if (
                self.active_run_feedback_mode != "none"
                and key not in self._active_run_feedback_sent
                and blocked_cnt >= self.active_run_feedback_after
            ):
                self._active_run_feedback_sent.add(key)
                self.stats_feedback_sent += 1
                should_send_feedback = True
        count = len(self._history.get(key, []))
        return Decision(
            should_block=True,
            reason=reason,
            at_count=count,
            is_active_run=is_active,
            score=score,
            should_send_feedback=should_send_feedback,
        )

    def cleanup_expired(self, now: float | None = None) -> None:
        """定期清理过期历史、冷却记录与超时状态"""
        ts = now if now is not None else time.time()
        cutoff = ts - self.window_seconds

        expired_keys = []
        for key, records in self._history.items():
            valid_records = [r for r in records if r.timestamp >= cutoff]
            if valid_records:
                self._history[key] = valid_records
            else:
                expired_keys.append(key)

        for key in expired_keys:
            self._history.pop(key, None)

        reply_ttl = max(self.window_seconds, self.cooldown_after_reply_sec, 60.0)
        expired_replies = [
            k for k, last_ts in self._last_reply_times.items() if ts - last_ts > reply_ttl
        ]
        for k in expired_replies:
            self._last_reply_times.pop(k, None)

        expired_runs = [
            k for k, start_ts in self._active_runs.items() if ts - start_ts > _ACTIVE_RUN_TIMEOUT_SEC
        ]
        for k in expired_runs:
            self._active_runs.pop(k, None)
            self._active_run_questions.pop(k, None)
            self._active_run_blocked_counts.pop(k, None)
            self._active_run_feedback_sent.discard(k)

        orphan_blocked = [k for k in list(self._active_run_blocked_counts) if k not in self._active_runs]
        for k in orphan_blocked:
            self._active_run_blocked_counts.pop(k, None)
        orphan_sent = [k for k in list(self._active_run_feedback_sent) if k not in self._active_runs]
        for k in orphan_sent:
            self._active_run_feedback_sent.discard(k)
