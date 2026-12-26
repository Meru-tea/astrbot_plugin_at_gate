# -*- coding: utf-8 -*-
"""智能艾特门禁与消息防抖一体化插件（astrbot_plugin_at_gate）

融合两大核心能力：
1. 前置消息防抖（参考并融合 astrbot_plugin_debounce）：
   - 智能识别用户未说完的碎句与条件句，自动进入自适应滑动等待窗口；
   - 连发多条文字、图片与引用/媒体组件自动合并为同一次 LLM 请求，支持累计上限强制刷新。
2. 后置生成期与多艾特门禁（AtGate 独家核心）：
   - 解决用户在模型思考生成期间不耐烦连续连点@、纯空@、催促刷屏导致的后续排队连发多条机械式回复；
   - 支持低打扰一次性反馈（表情回应/短提示）与生成期实质性补充自动汇聚。

模型与兼容性：
- 支持 Gemini / Relay Decisions API（/v1/decisions）
- 支持 TypeSafe / OpenRouter JEV 原生 System One 协议（Noul 概率计算）
- 支持通用第三方大模型（OpenAI Chat Completions 协议）
- 支持 AstrBot 原生配置大模型零配置自动复用
- 离线 0 Token 状态机兜底
"""
from __future__ import annotations

import asyncio
import contextlib
import time
from typing import Any, Dict, Set

from astrbot.api import logger
from astrbot.api.event import AstrMessageEvent, filter
from astrbot.api.provider import LLMResponse, ProviderRequest
from astrbot.api.star import Context, Star, register

from .debounce_buffer import (
    MessageBuffer,
    _is_at_component,
    is_image_component,
    is_plain_component,
)
from .gatekeeper import AtGatekeeper, Decision, extract_content, is_at_bot
from .policy import EffectivePolicy, PolicyManager, compute_adaptive_wait

PLUGIN_NAME = "astrbot_plugin_at_gate"
VERSION = "1.1.0"
DISPLAY_NAME = "智能艾特门禁与消息防抖"
_STATE_TTL_SEC = 180.0

_ONEBOT_EMOJI_MAP: dict[str, str] = {
    "⏳": "128339",
    "⌛": "8987",
    "👀": "128064",
    "🤔": "129300",
    "👌": "128076",
    "👍": "76",
    "🙏": "128591",
}


@register(
    PLUGIN_NAME,
    "Meru",
    "智能自适应消息防抖、生成期催促门禁与补充汇聚，支持分群策略、热管理与 JEV/Decisions/大模型",
    VERSION,
)
class AtGatePlugin(Star):
    def __init__(self, context: Context, config: dict[str, Any] | None = None) -> None:
        super().__init__(context)
        self.config: dict[str, Any] = config if config is not None else {}
        self.policy = PolicyManager(self.config)
        self.gatekeeper = AtGatekeeper(self.config, provider_getter=self._get_provider)

        # 防抖与生成期联动配置
        self.enable_debounce: bool = bool(self.config.get("enable_debounce", True))
        self.debounce_timeout: float = float(self.config.get("debounce_timeout", 8.0))
        self.debounce_max_total_wait: float = max(
            0.0, float(self.config.get("debounce_max_total_wait", 20.0))
        )
        self.debounce_max_messages: int = max(0, int(self.config.get("debounce_max_messages", 6)))
        self.debounce_max_chars: int = max(0, int(self.config.get("debounce_max_chars", 500)))
        self.debounce_adaptive_window: bool = bool(
            self.config.get("debounce_adaptive_window", True)
        )
        self.coalesce_active_run_followups: bool = bool(
            self.config.get("coalesce_active_run_followups", True)
        )
        self.usage_scope: str = str(self.config.get("usage_scope", "both"))

        self.buffers: Dict[str, MessageBuffer] = {}
        self.waiting_sessions: Set[str] = set()
        self.monitor_tasks: Dict[str, asyncio.Task[Any]] = {}
        self.skip_debounce_msg_ids: Dict[str, float] = {}
        self.pending_llm_sessions: Set[str] = set()
        self.discard_next_response: Set[str] = set()
        self.should_cancel_msg_ids: Dict[str, float] = {}
        self.waiting_msg_ids: Dict[str, tuple[str, float]] = {}
        self.pending_followup_buffers: Dict[tuple[str, str], MessageBuffer] = {}
        self._followup_tasks: Set[asyncio.Task[Any]] = set()
        self._replay_seq: int = 0

        # 防抖与汇聚可观测统计
        self.stats_debounce_buffered: int = 0
        self.stats_debounce_merged: int = 0
        self.stats_debounce_timeout_replayed: int = 0
        self.stats_debounce_limit_flushed: int = 0
        self.stats_followup_coalesced: int = 0

        self._cleanup_task: asyncio.Task[None] | None = None
        self._start_cleanup_loop()

        jev = self.gatekeeper.jev_client
        if jev.api_key:
            status_desc = f"独立第三方模型 ({jev.model})"
        elif jev.is_available:
            chosen = self.config.get("astrbot_provider_id") or "AstrBot默认主模型"
            status_desc = f"AstrBot内部模型 ({chosen})"
        else:
            status_desc = "规则兜底模式"

        logger.info(
            f"[{DISPLAY_NAME}] 插件已加载 v{VERSION} (门禁={self.gatekeeper.enabled}, "
            f"防抖={self.enable_debounce}, 决策模式={status_desc})"
        )

    def _get_provider(self, umo: str | None = None) -> Any:
        try:
            pid = str(self.config.get("astrbot_provider_id", "") or "").strip()
            if pid:
                # 1. 尝试直接通过 ID 获取
                prov = self.context.get_provider_by_id(pid)
                if prov is not None:
                    return prov
                # 2. 遍历已加载的所有文本生成提供者进行匹配（兼容 meta() 方法与属性）
                for p in self.context.get_all_providers():
                    meta_attr = getattr(p, "meta", None)
                    meta_obj = meta_attr() if callable(meta_attr) else meta_attr
                    meta_id = getattr(meta_obj, "id", "")
                    curr_model = p.get_model() if callable(getattr(p, "get_model", None)) else ""
                    if pid in (meta_id, curr_model):
                        return p
            if umo:
                try:
                    return self.context.get_using_provider(umo=umo)
                except TypeError:
                    return self.context.get_using_provider()
            return self.context.get_using_provider()
        except Exception:
            return None

    def _start_cleanup_loop(self) -> None:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return

        async def _loop() -> None:
            while True:
                try:
                    await asyncio.sleep(60.0)
                    now = time.time()
                    self.gatekeeper.cleanup_expired(now)
                    self._cleanup_debounce_state(now)
                except asyncio.CancelledError:
                    break
                except Exception as e:
                    logger.warning(f"[{DISPLAY_NAME}] cleanup loop error: {e}")

        self._cleanup_task = asyncio.create_task(_loop())

    def _cleanup_debounce_state(self, now: float | None = None) -> None:
        ts = now if now is not None else time.time()
        ttl = max(self.debounce_timeout * 4.0, _STATE_TTL_SEC)
        for store in (self.skip_debounce_msg_ids, self.should_cancel_msg_ids):
            expired = [mid for mid, seen_ts in store.items() if ts - seen_ts > _STATE_TTL_SEC]
            for mid in expired:
                store.pop(mid, None)

        expired_waiting = [
            key for key, (_, seen_ts) in self.waiting_msg_ids.items() if ts - seen_ts > ttl
        ]
        for key in expired_waiting:
            self.waiting_msg_ids.pop(key, None)

        expired_followups = [
            key
            for key, buf in self.pending_followup_buffers.items()
            if ts - buf.last_update > _STATE_TTL_SEC
        ]
        for key in expired_followups:
            self.pending_followup_buffers.pop(key, None)

        stale_bufs = [
            key
            for key, buf in self.buffers.items()
            if (ts - buf.last_update) > ttl and key not in self.monitor_tasks
        ]
        for key in stale_bufs:
            self.buffers.pop(key, None)
            self.waiting_sessions.discard(key)
            self.pending_llm_sessions.discard(key)
            self.discard_next_response.discard(key)
            self.waiting_msg_ids.pop(key, None)

    async def terminate(self) -> None:
        tasks: list[asyncio.Task[Any]] = []
        if self._cleanup_task and not self._cleanup_task.done():
            self._cleanup_task.cancel()
            tasks.append(self._cleanup_task)
        for task in list(self.monitor_tasks.values()):
            if not task.done():
                task.cancel()
                tasks.append(task)
        for task in list(self._followup_tasks):
            if not task.done():
                task.cancel()
                tasks.append(task)
        for task in tasks:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        self.monitor_tasks.clear()
        self._followup_tasks.clear()
        self.buffers.clear()
        self.waiting_sessions.clear()
        self.skip_debounce_msg_ids.clear()
        self.should_cancel_msg_ids.clear()
        self.waiting_msg_ids.clear()
        self.pending_llm_sessions.clear()
        self.discard_next_response.clear()
        self.pending_followup_buffers.clear()
        await self.gatekeeper.jev_client.close()
        logger.info(f"[{DISPLAY_NAME}] 插件已卸载")

    @staticmethod
    def _event_msg_id(event: AstrMessageEvent, *, fallback_obj_id: bool = False) -> str:
        raw = getattr(getattr(event, "message_obj", None), "message_id", None)
        if raw is not None and str(raw) != "":
            return str(raw)
        if fallback_obj_id:
            return f"__obj_{id(event)}"
        return ""

    @staticmethod
    def _is_private_event(event: AstrMessageEvent) -> bool:
        try:
            is_priv_fn = getattr(event, "is_private_chat", None)
            if callable(is_priv_fn):
                return bool(is_priv_fn())
        except Exception:
            pass
        umo = str(getattr(event, "unified_msg_origin", "") or "")
        return ":FriendMessage:" in umo

    def _debounce_key(self, event: AstrMessageEvent) -> str:
        """群聊按 (session_id, sender_id) 隔离防抖缓冲，避免多人群聊串话与吞回复。"""
        session_id = str(getattr(event, "session_id", "") or "")
        if self._is_private_event(event):
            return session_id
        try:
            sender_id = str(event.get_sender_id() or "")
        except Exception:
            sender_id = ""
        return f"{session_id}:{sender_id}" if sender_id else session_id

    def _resolve_policy(self, event: AstrMessageEvent) -> EffectivePolicy:
        umo = str(getattr(event, "unified_msg_origin", "") or "")
        session_id = str(getattr(event, "session_id", "") or "")
        try:
            group_id = str(event.get_group_id() or "")
        except Exception:
            group_id = ""
        try:
            sender_id = str(event.get_sender_id() or "")
        except Exception:
            sender_id = ""
        is_private = self._is_private_event(event)
        try:
            is_admin = bool(event.is_admin())
        except Exception:
            is_admin = False
        return self.policy.resolve(
            umo=umo,
            group_id=group_id,
            session_id=session_id,
            sender_id=sender_id,
            is_private=is_private,
            is_admin=is_admin,
        )

    def _save_config(self) -> bool:
        saver = getattr(self.config, "save_config", None)
        if not callable(saver):
            return False
        try:
            saver()
            return True
        except Exception as e:
            logger.warning(f"[{DISPLAY_NAME}] 配置持久化失败: {e}")
            return False

    @staticmethod
    def _is_slash_command(event: AstrMessageEvent, raw_text: str) -> bool:
        """判断是否为显式斜杠命令（如 /atgate /投喂 /电费），避免被门禁误拦。"""
        obj = getattr(event, "message_obj", None)
        raw_msg = getattr(obj, "raw_message", None)
        if isinstance(raw_msg, dict):
            for k in ("raw_message", "message"):
                v = raw_msg.get(k)
                if isinstance(v, str) and v.lstrip().startswith("/"):
                    return True
        if str(raw_text or "").lstrip().startswith("/"):
            return True
        msg_str = str(getattr(event, "message_str", "") or "")
        return msg_str.lstrip().startswith("/")

    def _get_buffer(self, session_id: str) -> MessageBuffer:
        if session_id not in self.buffers:
            self.buffers[session_id] = MessageBuffer()
        return self.buffers[session_id]

    def _match_scope(self, event: AstrMessageEvent) -> bool:
        if self.usage_scope == "both":
            return True
        is_private = self._is_private_event(event)
        if self.usage_scope == "group" and is_private:
            return False
        if self.usage_scope == "private" and not is_private:
            return False
        return True

    def _find_platform_adapter(self, platform_id: str, platform_name: str) -> Any:
        try:
            pm = getattr(self.context, "platform_manager", None)
            if pm is None:
                from astrbot.core.star.star_tools import StarTools

                pm = getattr(getattr(StarTools, "_context", None), "platform_manager", None)
            if pm is None or not callable(getattr(pm, "get_insts", None)):
                return None
            platforms = pm.get_insts() or []
            if platform_id:
                for p in platforms:
                    meta_attr = getattr(p, "meta", None)
                    meta_obj = meta_attr() if callable(meta_attr) else meta_attr
                    if getattr(meta_obj, "id", "") == platform_id:
                        return p
            if platform_name:
                for p in platforms:
                    meta_attr = getattr(p, "meta", None)
                    meta_obj = meta_attr() if callable(meta_attr) else meta_attr
                    if getattr(meta_obj, "name", "") == platform_name:
                        return p
        except Exception:
            return None
        return None

    async def _send_active_run_feedback(self, event: AstrMessageEvent) -> None:
        """发送一次性低打扰反馈（优先原生表情回应，不回退吵闹纯文本）。"""
        mode = self.gatekeeper.active_run_feedback_mode
        if mode == "none":
            return
        try:
            if mode == "text":
                await event.send(event.plain_result(self.gatekeeper.active_run_feedback_text))
                return

            # reaction 模式
            emoji = self.gatekeeper.active_run_feedback_emoji
            react_fn = getattr(event, "react", None)
            if callable(react_fn):
                is_base_fallback = False
                try:
                    from astrbot.core.platform.astr_message_event import (
                        AstrMessageEvent as _BaseEvent,
                    )

                    is_base_fallback = (
                        "react" not in getattr(event, "__dict__", {})
                        and getattr(type(event), "react", None) is _BaseEvent.react
                    )
                except Exception:
                    is_base_fallback = False
                if not is_base_fallback:
                    await react_fn(emoji)
                    return

            # OneBot v11 (aiocqhttp) 原生贴表情 API
            bot = getattr(event, "bot", None)
            call_action = getattr(bot, "call_action", None)
            msg_id = self._event_msg_id(event)
            if callable(call_action) and msg_id:
                emoji_id = emoji if emoji.isdigit() else _ONEBOT_EMOJI_MAP.get(emoji, "128339")
                payload_id: Any = int(msg_id) if msg_id.isdigit() else msg_id
                await call_action(
                    "set_msg_emoji_like",
                    message_id=payload_id,
                    emoji_id=emoji_id,
                )
        except Exception as e:
            logger.debug(f"[{DISPLAY_NAME}] active-run feedback failed: {e}")

    async def _flush_coalesced_followup(self, followup_buf: MessageBuffer) -> None:
        task = asyncio.current_task()
        try:
            await asyncio.sleep(0.15)
            full_text = followup_buf.get_full_text()
            saved_event = followup_buf.event
            saved_images = list(followup_buf.images)
            saved_extras = list(followup_buf.extra_components)
            if (full_text or saved_images) and saved_event is not None:
                await self._send_fake_event(
                    saved_event,
                    full_text,
                    images=saved_images,
                    extra_components=saved_extras,
                )
        except asyncio.CancelledError:
            pass
        except Exception as e:
            logger.warning(f"[{DISPLAY_NAME}] 汇聚补充重放失败: {e}")
        finally:
            followup_buf.clear()
            if task is not None:
                self._followup_tasks.discard(task)

    def _schedule_monitor(self, deb_key: str, wait_seconds: float) -> None:
        existing = self.monitor_tasks.pop(deb_key, None)
        if existing is not None and not existing.done():
            existing.cancel()
        self.monitor_tasks[deb_key] = asyncio.create_task(
            self._monitor_session(deb_key, wait_seconds)
        )

    # ==================== 1. 后置生成期与多艾特门禁 (Priority 999) ====================

    @filter.on_agent_begin()
    async def on_agent_begin(self, event: AstrMessageEvent, run_context: Any) -> None:
        """感知会话 Agent 开始执行，登记为活跃状态并记录正在回答的提问文本"""
        try:
            if self._is_private_event(event):
                return
            umo = str(getattr(event, "unified_msg_origin", "") or "")
            sender_id = str(event.get_sender_id() or "")
            raw_text, _ = extract_content(event)
            if umo:
                self.gatekeeper.mark_run_begin(umo, sender_id, question_text=raw_text)
        except Exception as e:
            logger.debug(f"[{DISPLAY_NAME}] on_agent_begin failed: {e}")

    @filter.on_agent_done()
    async def on_agent_done(
        self, event: AstrMessageEvent, run_context: Any, response: Any
    ) -> None:
        """感知会话 Agent 结束执行：清理异常残留防抖状态、启动冷却期并刷新生成期汇聚补充"""
        try:
            deb_key = self._debounce_key(event)
            self.pending_llm_sessions.discard(deb_key)
            if deb_key not in self.waiting_sessions and deb_key not in self.discard_next_response:
                buf = self.buffers.get(deb_key)
                if buf is not None:
                    buf.clear()

            if self._is_private_event(event):
                return

            umo = str(getattr(event, "unified_msg_origin", "") or "")
            sender_id = str(event.get_sender_id() or "")
            if not umo:
                return

            end_reason = getattr(run_context, "run_end_reason", None)
            run_error = getattr(run_context, "run_error", None)
            resp_role = getattr(response, "role", None)
            resp_error = getattr(response, "error", None)
            succeeded = (
                response is not None
                and not resp_error
                and resp_role != "err"
                and not run_error
                and end_reason not in ("error", "cancelled", "max_steps")
            )
            self.gatekeeper.mark_run_done(umo, sender_id, succeeded=succeeded)

            followup_buf = self.pending_followup_buffers.pop((umo, sender_id), None)
            if followup_buf is not None and (followup_buf.get_full_text() or followup_buf.images) and followup_buf.event is not None:
                task = asyncio.create_task(self._flush_coalesced_followup(followup_buf))
                self._followup_tasks.add(task)
        except Exception as e:
            logger.debug(f"[{DISPLAY_NAME}] on_agent_done failed: {e}")

    @filter.event_message_type(filter.EventMessageType.ALL, priority=999)
    async def on_message_gate(self, event: AstrMessageEvent) -> None:
        """最高优先级事件门禁：在进入 LLM 或下游插件前完成冗余 @ 识别、低打扰反馈与补充汇聚"""
        # 放行插件自身重放的合并消息，避免重复计数与自拦丢消息
        msg_id = self._event_msg_id(event)
        if msg_id and msg_id in self.skip_debounce_msg_ids:
            return

        # 私聊直接放行，艾特门禁仅针对群聊
        if self._is_private_event(event):
            return

        if not is_at_bot(event):
            return

        raw_text, has_media = extract_content(event)

        # 斜杠命令（如 /atgate、/投喂、/电费）一律豁免门禁
        if self._is_slash_command(event, raw_text):
            return

        policy = self._resolve_policy(event)
        if policy.exempt or not policy.gate_enabled:
            return

        umo = str(getattr(event, "unified_msg_origin", "") or "")
        sender_id = str(event.get_sender_id() or "")

        decision: Decision = await self.gatekeeper.evaluate(
            umo=umo,
            sender_id=sender_id,
            is_at_bot=True,
            raw_text=raw_text,
            has_media=has_media,
            at_threshold=policy.at_threshold,
            window_seconds=policy.window_seconds,
        )

        if decision.should_block:
            if self.gatekeeper.log_intercept:
                logger.info(
                    f"[{DISPLAY_NAME}] [门禁拦截] 已拦截冗余/催促艾特: reason={decision.reason} "
                    f"sender={sender_id} umo={umo} at_count={decision.at_count} text={raw_text!r}"
                )
            if decision.should_send_feedback:
                await self._send_active_run_feedback(event)
            event.stop_event()
            with contextlib.suppress(Exception):
                event.should_call_llm(True)
            return

        # 生成期内放行的实质性新补充：暂存汇聚，待当前轮完成后合并为一次重放请求
        if decision.is_active_run and self.coalesce_active_run_followups:
            key = (umo, sender_id)
            buf = self.pending_followup_buffers.setdefault(key, MessageBuffer())
            buf.add(self.gatekeeper.clean_text(raw_text), event)
            self.stats_followup_coalesced += 1
            if self.gatekeeper.log_intercept:
                logger.info(
                    f"[{DISPLAY_NAME}] [补充汇聚] 生成期内已暂存实质补充: "
                    f"sender={sender_id} umo={umo} count={buf.message_count} text={raw_text!r}"
                )
            event.stop_event()
            with contextlib.suppress(Exception):
                event.should_call_llm(True)

    # ==================== 2. 前置消息防抖合并 (Debounce) ====================

    @filter.on_waiting_llm_request()
    async def on_waiting_llm_request(self, event: AstrMessageEvent) -> None:
        """即将调用 LLM 时的通知（在 session lock 之前）- 用于检测新消息到达并重置防抖"""
        if not self._match_scope(event):
            return
        policy = self._resolve_policy(event)
        if policy.exempt or not policy.debounce_enabled or policy.debounce_timeout <= 0:
            return

        deb_key = self._debounce_key(event)
        msg_id = self._event_msg_id(event, fallback_obj_id=True)

        if msg_id in self.skip_debounce_msg_ids:
            return

        now = time.time()
        if deb_key in self.waiting_msg_ids:
            old_msg_id, _ = self.waiting_msg_ids[deb_key]
            if old_msg_id != msg_id:
                self.should_cancel_msg_ids[old_msg_id] = now

        self.waiting_msg_ids[deb_key] = (msg_id, now)

        existing = self.monitor_tasks.pop(deb_key, None)
        if existing is not None and not existing.done():
            existing.cancel()

        if deb_key in self.pending_llm_sessions:
            self.discard_next_response.add(deb_key)

    @filter.on_llm_request(priority=100)
    async def on_llm_request(self, event: AstrMessageEvent, req: ProviderRequest) -> None:
        """核心防抖逻辑：检查句子完整度、硬上限与自适应等待窗口，按需合并连发碎句"""
        if not self._match_scope(event):
            return
        policy = self._resolve_policy(event)
        if policy.exempt or not policy.debounce_enabled or policy.debounce_timeout <= 0:
            return

        deb_key = self._debounce_key(event)
        msg_id = self._event_msg_id(event, fallback_obj_id=True)

        # 无论正文是否为空，先消费 waiting_msg_ids，避免滞留卡死
        waiting_entry = self.waiting_msg_ids.get(deb_key)
        if waiting_entry is not None and waiting_entry[0] == msg_id:
            self.waiting_msg_ids.pop(deb_key, None)

        message_text = (getattr(event, "message_str", "") or "").strip()
        if not message_text and not req.image_urls:
            if deb_key in self.waiting_sessions and deb_key not in self.monitor_tasks:
                self._schedule_monitor(deb_key, policy.debounce_timeout)
            return

        # 优先检查取消标记（启动兜底定时器防止后续消息未进 on_llm_request 时永久滞留）
        if msg_id in self.should_cancel_msg_ids:
            self.should_cancel_msg_ids.pop(msg_id, None)
            buffer = self._get_buffer(deb_key)
            buffer.add(message_text, event, req.image_urls)
            self.waiting_sessions.add(deb_key)
            self.stats_debounce_buffered += 1
            event.stop_event()
            if deb_key not in self.monitor_tasks:
                self._schedule_monitor(deb_key, policy.debounce_timeout)
            return

        # 跳过重放的完整消息
        if msg_id in self.skip_debounce_msg_ids:
            self.skip_debounce_msg_ids.pop(msg_id, None)
            self.pending_llm_sessions.add(deb_key)
            return

        buffer = self._get_buffer(deb_key)
        had_prior = (
            (deb_key in self.waiting_sessions)
            or (deb_key in self.pending_llm_sessions)
            or bool(buffer.messages or buffer.images or buffer.image_urls)
        )

        buffer.add(message_text, event, req.image_urls)
        req.image_urls = list(buffer.image_urls)
        full_text = buffer.get_full_text()
        has_images = buffer.has_any_media

        # 累计上限保护：条数 / 字数 / 最大累计等待时长到达时直接放行刷新
        elapsed = buffer.elapsed_seconds()
        limit_hit = (
            (self.debounce_max_messages > 0 and buffer.message_count >= self.debounce_max_messages)
            or (self.debounce_max_chars > 0 and buffer.total_chars >= self.debounce_max_chars)
            or (self.debounce_max_total_wait > 0 and elapsed >= self.debounce_max_total_wait)
        )

        if limit_hit and deb_key not in self.waiting_msg_ids:
            is_complete, score, reason = True, 1.0, "buffer_limit_flush"
            self.stats_debounce_limit_flushed += 1
        else:
            ctx = buffer.build_completeness_context()
            is_complete, score, reason = await self.gatekeeper.jev_client.evaluate_sentence_completeness(
                full_text,
                has_media=has_images,
                context=ctx,
                umo=str(getattr(event, "unified_msg_origin", "") or "") or None,
            )

        if is_complete and deb_key not in self.waiting_msg_ids:
            existing = self.monitor_tasks.pop(deb_key, None)
            if existing is not None and not existing.done():
                existing.cancel()
            self.waiting_sessions.discard(deb_key)
            if had_prior and full_text:
                req.prompt = full_text
            if had_prior:
                self.stats_debounce_merged += 1
            self.discard_next_response.discard(deb_key)
            self.pending_llm_sessions.add(deb_key)
            logger.debug(
                f"[{DISPLAY_NAME}] [防抖放行/合并]: {full_text} "
                f"(merged={had_prior}, score={score:.2f}, reason={reason})"
            )
            return

        # 仍不完整或已有新消息排队 -> 计算自适应等待时间
        wait_sec = compute_adaptive_wait(
            policy.debounce_timeout,
            score,
            self.gatekeeper.jev_client.debounce_threshold,
            max_total_wait=self.debounce_max_total_wait,
            elapsed=buffer.elapsed_seconds(),
            adaptive=self.debounce_adaptive_window,
        )
        if wait_sec <= 0.05 and deb_key not in self.waiting_msg_ids:
            existing = self.monitor_tasks.pop(deb_key, None)
            if existing is not None and not existing.done():
                existing.cancel()
            self.waiting_sessions.discard(deb_key)
            if had_prior and full_text:
                req.prompt = full_text
            self.stats_debounce_limit_flushed += 1
            self.discard_next_response.discard(deb_key)
            self.pending_llm_sessions.add(deb_key)
            logger.debug(f"[{DISPLAY_NAME}] [防抖达最大累计等待，立即放行]: {full_text}")
            return

        event.stop_event()
        self.waiting_sessions.add(deb_key)
        self.stats_debounce_buffered += 1
        logger.debug(
            f"[{DISPLAY_NAME}] [防抖拦截等待]: {full_text} "
            f"(wait={wait_sec:.2f}s, score={score:.2f}, reason={reason})"
        )
        self._schedule_monitor(deb_key, wait_sec)

    @filter.on_llm_response()
    async def on_llm_response(self, event: AstrMessageEvent, resp: LLMResponse) -> None:
        """模型响应完成回调：清理已发送完成的缓冲区；被新消息打断时保留缓冲待合并"""
        deb_key = self._debounce_key(event)
        self.pending_llm_sessions.discard(deb_key)

        if deb_key in self.discard_next_response:
            self.discard_next_response.discard(deb_key)
            self.waiting_sessions.add(deb_key)
            event.stop_event()
            return

        if deb_key in self.buffers:
            self.buffers[deb_key].clear()
        self.waiting_sessions.discard(deb_key)

    async def _monitor_session(self, deb_key: str, timeout_seconds: float) -> None:
        """监控会话超时，超时后自动重放合并后的完整消息"""
        try:
            await asyncio.sleep(timeout_seconds)

            if deb_key not in self.waiting_sessions:
                return

            buffer = self.buffers.get(deb_key)
            if not buffer:
                self.waiting_sessions.discard(deb_key)
                return

            full_text = buffer.get_full_text()
            saved_event = buffer.event
            saved_images = list(buffer.images)
            saved_extras = list(buffer.extra_components)
            snapshot_ts = buffer.last_update

            if (not full_text and not saved_images) or not saved_event:
                return

            logger.debug(f"[{DISPLAY_NAME}] [防抖等待超时，合并触发]: {deb_key} -> {full_text}")

            ok = await self._send_fake_event(
                saved_event,
                full_text,
                images=saved_images,
                extra_components=saved_extras,
            )
            if ok:
                self.stats_debounce_timeout_replayed += 1
            if self.buffers.get(deb_key) is buffer and buffer.last_update == snapshot_ts:
                self.waiting_sessions.discard(deb_key)
                buffer.clear()

        except asyncio.CancelledError:
            pass
        except Exception as e:
            logger.error(f"[{DISPLAY_NAME}] 防抖超时发送失败: {e}")
        finally:
            if self.monitor_tasks.get(deb_key) is asyncio.current_task():
                self.monitor_tasks.pop(deb_key, None)

    async def _send_fake_event(
        self,
        original_event: AstrMessageEvent,
        message_text: str,
        *,
        images: list[Any] | None = None,
        extra_components: list[Any] | None = None,
    ) -> bool:
        """重放合并后的消息事件到对应平台适配器或 EventBus 唤醒模型"""
        replay_id = None
        try:
            from astrbot.core.message.components import Plain
            from astrbot.core.star.star_tools import StarTools

            if extra_components is not None:
                preserved = list(extra_components)
            else:
                original_message = (
                    getattr(getattr(original_event, "message_obj", None), "message", []) or []
                )
                preserved = [
                    component
                    for component in original_message
                    if not is_plain_component(component)
                    and not (images is not None and is_image_component(component))
                ]

            at_comps = [c for c in preserved if _is_at_component(c)]
            other_comps = [c for c in preserved if not _is_at_component(c)]

            new_message_components: list[Any] = []
            new_message_components.extend(at_comps)
            if message_text:
                new_message_components.append(Plain(message_text))
            new_message_components.extend(other_comps)
            if images:
                new_message_components.extend(images)

            if not new_message_components:
                return False

            msg_type = getattr(original_event.message_obj, "type", "")
            msg_type_str = getattr(msg_type, "value", str(msg_type)) if msg_type else "GroupMessage"
            if isinstance(msg_type_str, str) and "." in msg_type_str:
                msg_type_str = msg_type_str.split(".")[-1]
                if msg_type_str == "GROUP_MESSAGE":
                    msg_type_str = "GroupMessage"
                elif msg_type_str == "FRIEND_MESSAGE":
                    msg_type_str = "FriendMessage"

            self_id = str(
                original_event.get_self_id()
                if callable(getattr(original_event, "get_self_id", None))
                else getattr(getattr(original_event, "message_obj", None), "self_id", "") or ""
            )

            orig_id = getattr(getattr(original_event, "message_obj", None), "message_id", 0)
            self._replay_seq += 1
            unique_num = (int(time.time() * 1000) + self._replay_seq) % 2147483647
            if isinstance(orig_id, int) and orig_id > 0:
                new_msg_id: Any = unique_num
            elif isinstance(orig_id, str) and orig_id.isdigit():
                new_msg_id = str(unique_num)
            else:
                new_msg_id = f"{orig_id}_r{unique_num}"

            new_message = await StarTools.create_message(
                type=msg_type_str,
                self_id=self_id,
                session_id=original_event.session_id,
                sender=original_event.message_obj.sender,
                message=new_message_components,
                message_str=message_text,
                group_id=original_event.get_group_id() or "",
                message_id=new_msg_id,
            )

            replay_id = str(new_message.message_id)
            self.skip_debounce_msg_ids[replay_id] = time.time()

            platform_id = ""
            if callable(getattr(original_event, "get_platform_id", None)):
                platform_id = str(original_event.get_platform_id() or "")
            platform_name = str(original_event.get_platform_name() or "")

            adapter = self._find_platform_adapter(platform_id, platform_name)
            if (
                adapter is not None
                and callable(getattr(adapter, "create_event", None))
                and callable(getattr(adapter, "commit_event", None))
            ):
                fake_event = adapter.create_event(new_message)
                fake_event.is_wake = True
                fake_event.is_at_or_wake_command = True
                adapter.commit_event(fake_event)
            else:
                await StarTools.create_event(
                    abm=new_message,
                    platform=platform_id or platform_name,
                    is_wake=True,
                )
            return True

        except Exception as e:
            if replay_id is not None:
                self.skip_debounce_msg_ids.pop(replay_id, None)
            logger.error(f"[{DISPLAY_NAME}] 重放事件失败: {e}")
            return False

    # ==================== 3. 管理、热切换与干跑调参指令 ====================

    @staticmethod
    def _parse_atgate_args(message_str: str) -> tuple[str, str]:
        """解析 /atgate 后的子命令与剩余参数原文。"""
        s = str(message_str or "").strip()
        if s.startswith("/"):
            s = s[1:].strip()
        if s == "atgate":
            return "", ""
        if s.startswith("atgate "):
            s = s[len("atgate ") :].strip()
        if not s:
            return "", ""
        parts = s.split(None, 1)
        cmd = parts[0].lower()
        rest = parts[1].strip() if len(parts) > 1 else ""
        return cmd, rest

    def _reset_runtime_state(
        self,
        *,
        umo: str | None = None,
        session_id: str | None = None,
        sender_id: str | None = None,
    ) -> tuple[int, int]:
        def _match_deb_key(key: str) -> bool:
            if session_id is None and sender_id is None:
                return True
            if session_id is not None:
                if sender_id is not None:
                    return key == f"{session_id}:{sender_id}" or (key == session_id and sender_id == "")
                return key == session_id or key.startswith(f"{session_id}:")
            if sender_id is not None:
                return key.endswith(f":{sender_id}")
            return True

        deb_removed = 0
        for key in [k for k in list(self.buffers) if _match_deb_key(k)]:
            self.buffers.pop(key, None)
            deb_removed += 1
        for key in [k for k in list(self.monitor_tasks) if _match_deb_key(k)]:
            task = self.monitor_tasks.pop(key, None)
            if task is not None and not task.done():
                task.cancel()
            deb_removed += 1
        for s in (self.waiting_sessions, self.pending_llm_sessions, self.discard_next_response):
            for key in [k for k in list(s) if _match_deb_key(k)]:
                s.discard(key)
        for key in [k for k in list(self.waiting_msg_ids) if _match_deb_key(k)]:
            self.waiting_msg_ids.pop(key, None)
        for fkey in list(self.pending_followup_buffers):
            f_umo, f_sender = fkey
            if (umo is None or f_umo == umo) and (sender_id is None or f_sender == str(sender_id)):
                self.pending_followup_buffers.pop(fkey, None)
                deb_removed += 1

        gate_removed = self.gatekeeper.reset_state(umo=umo, sender_id=sender_id)
        return gate_removed, deb_removed

    def _build_status_text(self, event: AstrMessageEvent) -> str:
        jev = self.gatekeeper.jev_client
        if jev.api_key:
            if jev.is_decisions_api:
                proto = "DecisionsAPI"
            elif jev.is_jev_model and not jev.is_chat_completions:
                proto = "SystemOne"
            else:
                proto = "ChatCompletions"
            jev_info = (
                f"独立第三方API ({jev.model}, 协议={proto}, "
                f"决策调用: {self.gatekeeper.stats_jev_evaluations}次)"
            )
        elif jev.is_available:
            chosen = self.config.get("astrbot_provider_id") or "默认主模型"
            jev_info = (
                f"AstrBot内部模型 ({chosen}, 决策调用: {self.gatekeeper.stats_jev_evaluations}次)"
            )
        else:
            jev_info = "纯规则兜底模式"

        eff = self._resolve_policy(event)
        scope_label = eff.scope_key or "全局默认"
        stats = (
            f"🛡️ 【{DISPLAY_NAME} v{VERSION} 运行状态】\n"
            f"• 全局门禁/防抖: {'开' if self.gatekeeper.enabled else '关'} / {'开' if self.enable_debounce else '关'}\n"
            f"• 当前会话策略 ({scope_label}): 门禁={'开' if eff.gate_enabled else '关'} / "
            f"防抖={'开' if eff.debounce_enabled else '关'} (阈值={eff.at_threshold}, 窗口={eff.window_seconds:.0f}s, 超时={eff.debounce_timeout:.1f}s)\n"
            f"• 自适应防抖: {'开' if self.debounce_adaptive_window else '关'} "
            f"(累计上限: {self.debounce_max_total_wait:.0f}s / {self.debounce_max_messages}条 / {self.debounce_max_chars}字)\n"
            f"• 语义决策: {jev_info}\n"
            f"• 阈值配置: 完整度={jev.debounce_threshold} / 艾特放行={jev.threshold}\n"
            f"• 生成期联动: 抑制={'开' if self.gatekeeper.suppress_during_active_run else '关'} / "
            f"反馈={self.gatekeeper.active_run_feedback_mode}(第{self.gatekeeper.active_run_feedback_after}次, 已发{self.gatekeeper.stats_feedback_sent}次) / "
            f"补充汇聚={'开' if self.coalesce_active_run_followups else '关'}(已汇聚{self.stats_followup_coalesced}条)\n"
            f"• 纯空@拦截: {'开启' if self.gatekeeper.suppress_empty_at else '关闭'} | 回复保护期: {self.gatekeeper.cooldown_after_reply_sec:.0f}s\n"
            f"• 防抖统计: 截留 {self.stats_debounce_buffered} / 合并 {self.stats_debounce_merged} / "
            f"超时重放 {self.stats_debounce_timeout_replayed} / 上限刷新 {self.stats_debounce_limit_flushed} / 短路 {jev.stats_fast_path_hits}\n"
            f"• 分类 API: 调用 {jev.stats_api_calls} / 失败 {jev.stats_api_failures} / 平均耗时 {jev.avg_latency_ms:.0f}ms\n"
            f"• 门禁拦截总计: {self.gatekeeper.stats_intercepted_total} 次\n"
        )
        if self.gatekeeper.stats_intercepted_by_reason:
            stats += "• 拦截原因细分:\n"
            for r, count in sorted(
                self.gatekeeper.stats_intercepted_by_reason.items(),
                key=lambda x: -x[1],
            ):
                stats += f"  - {r}: {count} 次\n"
        else:
            stats += "• 拦截原因细分: 暂无拦截记录\n"
        return stats.strip()

    @filter.command("atgate")
    async def atgate_cmd(self, event: AstrMessageEvent) -> None:
        """管理与诊断指令：status / on / off / reset / test / help（仅管理员）"""
        if not event.is_admin():
            await event.send(event.plain_result("权限不足，仅管理员可管理门禁与防抖插件。"))
            return

        subcmd, rest = self._parse_atgate_args(str(getattr(event, "message_str", "") or ""))

        if subcmd in ("", "status"):
            await event.send(event.plain_result(self._build_status_text(event)))
            return

        if subcmd == "help":
            help_text = (
                f"📖 【{DISPLAY_NAME} 管理指令】\n"
                "• /atgate [status] - 查看运行状态、当前会话策略与统计\n"
                "• /atgate on|off [gate|debounce|all] [here|global] - 热开关门禁或防抖\n"
                "• /atgate reset [user_id|all] - 清理卡住的防抖缓冲与活跃锁\n"
                "• /atgate test <文本> - 干跑测试完整度与生成期意图判定\n"
                "• /atgate help - 显示此帮助"
            )
            await event.send(event.plain_result(help_text))
            return

        if subcmd in ("on", "off"):
            enable_flag = subcmd == "on"
            tokens = [t.lower() for t in rest.split()] if rest else []
            feature = "all"
            scope = "global" if self._is_private_event(event) else "here"
            for tok in tokens:
                if tok in ("gate", "debounce", "all"):
                    feature = tok
                elif tok in ("here", "global"):
                    scope = tok
                else:
                    await event.send(
                        event.plain_result(
                            "用法: /atgate on|off [gate|debounce|all] [here|global]"
                        )
                    )
                    return

            gate_val = enable_flag if feature in ("gate", "all") else None
            deb_val = enable_flag if feature in ("debounce", "all") else None

            if scope == "global":
                if gate_val is not None:
                    self.gatekeeper.enabled = gate_val
                    self.config["enabled"] = gate_val
                    self.policy.default_gate_enabled = gate_val
                if deb_val is not None:
                    self.enable_debounce = deb_val
                    self.config["enable_debounce"] = deb_val
                    self.policy.default_debounce_enabled = deb_val
                saved = self._save_config()
                scope_desc = "全局"
            else:
                target_key = str(
                    getattr(event, "unified_msg_origin", "")
                    or (event.get_group_id() if callable(getattr(event, "get_group_id", None)) else "")
                    or getattr(event, "session_id", "")
                    or ""
                )
                self.policy.set_session_override(
                    target_key,
                    gate_enabled=gate_val,
                    debounce_enabled=deb_val,
                )
                self.config["session_overrides"] = self.policy.export_overrides_json()
                saved = self._save_config()
                scope_desc = f"当前会话 ({target_key})"

            feat_desc = {"gate": "艾特门禁", "debounce": "消息防抖", "all": "门禁+防抖"}[feature]
            action_desc = "开启" if enable_flag else "关闭"
            persist_desc = "已保存" if saved else "内存已生效"
            await event.send(
                event.plain_result(f"✅ 已{action_desc} {scope_desc} 的{feat_desc}（{persist_desc}）。")
            )
            return

        if subcmd == "reset":
            arg = rest.strip()
            umo = str(getattr(event, "unified_msg_origin", "") or "")
            session_id = str(getattr(event, "session_id", "") or "")
            if arg.lower() == "all":
                g_cnt, d_cnt = self._reset_runtime_state()
                target_desc = "全部会话"
            elif arg:
                g_cnt, d_cnt = self._reset_runtime_state(
                    umo=umo or None,
                    session_id=session_id or None,
                    sender_id=arg,
                )
                target_desc = f"用户 {arg}"
            else:
                g_cnt, d_cnt = self._reset_runtime_state(
                    umo=umo or None,
                    session_id=session_id or None,
                )
                target_desc = "当前会话"
            await event.send(
                event.plain_result(
                    f"🧹 已重置{target_desc}状态：清理门禁记录 {g_cnt} 项、防抖/补充缓存 {d_cnt} 项。"
                )
            )
            return

        if subcmd == "test":
            if not rest:
                await event.send(event.plain_result("用法: /atgate test <待测试文本>"))
                return
            jev = self.gatekeeper.jev_client
            umo = str(getattr(event, "unified_msg_origin", "") or "") or None
            policy = self._resolve_policy(event)

            t0 = time.monotonic()
            comp_ok, comp_score, comp_reason = await jev.evaluate_sentence_completeness(
                rest,
                has_media=False,
                context={
                    "buffered_count": 1,
                    "elapsed_sec": 0.0,
                    "has_media": False,
                    "media_types": [],
                    "has_reply": False,
                },
                umo=umo,
            )
            comp_ms = (time.monotonic() - t0) * 1000.0
            adaptive_wait = compute_adaptive_wait(
                policy.debounce_timeout,
                comp_score,
                jev.debounce_threshold,
                max_total_wait=self.debounce_max_total_wait,
                elapsed=0.0,
                adaptive=self.debounce_adaptive_window,
            )

            rush_hit = self.gatekeeper.is_rush_phrase(rest)
            if jev.is_available:
                t1 = time.monotonic()
                gate_ok, gate_score, gate_reason = await jev.evaluate_should_respond(
                    rest,
                    context={
                        "bot_status": "generating_reply",
                        "at_count": policy.at_threshold + 1,
                        "previous_text": "",
                        "dialogue_context": "dry-run 模拟生成期评估",
                    },
                    umo=umo,
                )
                gate_ms = (time.monotonic() - t1) * 1000.0
                gate_line = (
                    f"{'放行' if gate_ok else '拦截'} (score={gate_score:.3f}, "
                    f"th={jev.threshold}, {gate_ms:.0f}ms, {gate_reason})"
                )
            else:
                gate_line = f"{'拦截' if rush_hit else '放行'} (纯规则, 命中催促词={rush_hit})"

            report = (
                f"🧪 【干跑模拟结果】（未写入计数与状态）\n"
                f"• 输入文本: {rest!r}\n"
                f"• 防抖完整度: {'完整放行' if comp_ok else '碎句等待'} "
                f"(score={comp_score:.3f}, th={jev.debounce_threshold}, {comp_ms:.0f}ms, {comp_reason})\n"
                f"• 若需等待，自适应窗口: {adaptive_wait:.2f}s (基线={policy.debounce_timeout:.1f}s)\n"
                f"• 规则催促词命中: {'是' if rush_hit else '否'}\n"
                f"• 生成期门禁判定: {gate_line}"
            )
            await event.send(event.plain_result(report))
            return

        await event.send(
            event.plain_result(f"未知子命令: {subcmd}。发送 /atgate help 查看可用命令。")
        )
