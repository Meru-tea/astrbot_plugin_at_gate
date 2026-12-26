# -*- coding: utf-8 -*-
"""v1.1.0 全量 Bug 修复与三大新功能单元测试（含 main.py 运行时链路桩测试）"""
from __future__ import annotations

import asyncio
import sys
import time
import types
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from astrbot_plugin_at_gate.debounce_buffer import MessageBuffer, is_image_component
from astrbot_plugin_at_gate.gatekeeper import AtGatekeeper, is_at_bot
from astrbot_plugin_at_gate.jev_client import JevClient
from astrbot_plugin_at_gate.policy import PolicyManager, compute_adaptive_wait


def _load_main_module():
    """在无 AstrBot 依赖的测试环境中，用最小桩加载 astrbot_plugin_at_gate.main。"""
    def _noop_decorator(*_args, **_kwargs):
        def _wrap(fn):
            return fn
        return _wrap

    class _BaseAstrMessageEvent:
        async def react(self, emoji: str) -> None:
            pass

    class _Star:
        def __init__(self, context) -> None:
            self.context = context

    class _Plain:
        type = "Plain"

        def __init__(self, text: str) -> None:
            self.text = text

    class _StarTools:
        _context = None

        @classmethod
        async def create_message(cls, **kwargs):
            return SimpleNamespace(**kwargs)

        @classmethod
        async def create_event(cls, **kwargs):
            cls.last_create_event_kwargs = kwargs

    fake_modules: dict[str, types.ModuleType] = {}

    def _mod(name: str, **attrs) -> types.ModuleType:
        m = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(m, k, v)
        fake_modules[name] = m
        return m

    fake_logger = SimpleNamespace(
        info=lambda *a, **kw: None,
        debug=lambda *a, **kw: None,
        warning=lambda *a, **kw: None,
        error=lambda *a, **kw: None,
    )
    fake_filter = SimpleNamespace(
        EventMessageType=SimpleNamespace(ALL="ALL"),
        on_agent_begin=_noop_decorator,
        on_agent_done=_noop_decorator,
        event_message_type=_noop_decorator,
        on_waiting_llm_request=_noop_decorator,
        on_llm_request=_noop_decorator,
        on_llm_response=_noop_decorator,
        command=_noop_decorator,
    )

    _mod("astrbot")
    _mod("astrbot.api", logger=fake_logger)
    _mod("astrbot.api.event", AstrMessageEvent=_BaseAstrMessageEvent, filter=fake_filter)
    _mod("astrbot.api.provider", LLMResponse=object, ProviderRequest=object)
    _mod("astrbot.api.star", Context=object, Star=_Star, register=_noop_decorator)
    _mod("astrbot.core")
    _mod("astrbot.core.message")
    _mod("astrbot.core.message.components", Plain=_Plain)
    _mod("astrbot.core.star")
    _mod("astrbot.core.star.star_tools", StarTools=_StarTools)
    _mod("astrbot.core.platform")
    _mod("astrbot.core.platform.astr_message_event", AstrMessageEvent=_BaseAstrMessageEvent)

    saved = {name: sys.modules.get(name) for name in fake_modules}
    saved_main = sys.modules.pop("astrbot_plugin_at_gate.main", None)
    try:
        sys.modules.update(fake_modules)
        import astrbot_plugin_at_gate.main as main_mod

        return main_mod, _Plain, _StarTools, fake_modules
    finally:
        for name, prev in saved.items():
            if prev is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = prev
        if saved_main is not None:
            sys.modules["astrbot_plugin_at_gate.main"] = saved_main


class _MockAt:
    type = "At"

    def __init__(self, qq: str | int) -> None:
        self.qq = qq


class _MockPlain:
    type = "Plain"

    def __init__(self, text: str) -> None:
        self.text = text


class _MockReply:
    type = "Reply"

    def __init__(self, msg_id: str) -> None:
        self.id = msg_id


class _MockImage:
    type = "Image"

    def __init__(self, url: str) -> None:
        self.url = url


class _MockFile:
    type = "File"

    def __init__(self, file: str) -> None:
        self.file = file


class _MockAttachment:
    """类名含 At 但并非艾特组件，用于回归 Bug 10。"""
    type = "Attachment"
    qq = ""


class _FakeConfig(dict):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.saved_count = 0

    def save_config(self) -> None:
        self.saved_count += 1


class _FakeResp:
    def __init__(self, status: int, json_data: dict | None = None, text_data: str = ""):
        self.status = status
        self._json = json_data or {}
        self._text = text_data

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def json(self):
        return self._json

    async def text(self):
        return self._text


class _FakeSession:
    def __init__(self, resp: _FakeResp):
        self._resp = resp
        self.calls: list[dict] = []
        self.closed = False

    def post(self, url, **kwargs):
        self.calls.append({"url": url, **kwargs})
        return self._resp

    async def close(self):
        self.closed = True


class TestV110JevAndGatekeeperFixes(unittest.IsolatedAsyncioTestCase):
    def test_bug1_parse_json_missing_confidence_and_missing_field(self):
        jc = JevClient({})
        # 缺失 confidence 时 false 必须保持低分（不能被翻转为 0.9）
        dec, score, _ = jc._parse_json_result(
            '{"should_respond": false}',
            field_name="should_respond",
            source="chat",
            threshold=0.5,
        )
        self.assertFalse(dec)
        self.assertAlmostEqual(score, 0.1, places=3)

        # 非数字/null confidence 同理
        dec_null, score_null, _ = jc._parse_json_result(
            '{"is_complete": false, "confidence": null}',
            field_name="is_complete",
            source="chat_debounce",
            threshold=0.8,
        )
        self.assertFalse(dec_null)
        self.assertAlmostEqual(score_null, 0.1, places=3)

        # 缺失目标字段必须返回 score=-1.0 触发兜底，而不是静默返回 True
        _, score_missing, reason = jc._parse_json_result(
            '{"complete": false, "confidence": 0.9}',
            field_name="is_complete",
            source="chat_debounce",
            threshold=0.8,
        )
        self.assertLess(score_missing, 0.0)
        self.assertIn("missing_field", reason)

        # 前置干扰 JSON 不含目标字段时，应继续扫描后面的合法 JSON
        dec2, score2, _ = jc._parse_json_result(
            '{"note": "ignore"} {"is_complete": false, "confidence": 0.9}',
            field_name="is_complete",
            source="chat_debounce",
            threshold=0.8,
        )
        self.assertFalse(dec2)
        self.assertAlmostEqual(score2, 0.1, places=3)

    async def test_bug3_no_provider_returns_negative_score_and_falls_back(self):
        gk = AtGatekeeper(
            {
                "enabled": True,
                "use_jev": True,
                "reuse_astrbot_provider": True,
                "rush_keywords": "催催催",
            },
            provider_getter=lambda umo=None: None,
        )
        ok, score, reason = await gk.jev_client.evaluate_should_respond("催催催", umo="g:1")
        self.assertTrue(ok)
        self.assertEqual(score, -1.0)
        self.assertEqual(reason, "no_provider_available")

        gk.mark_run_begin("g:1", "u1", question_text="画猫", now=100.0)
        d = await gk.evaluate("g:1", "u1", is_at_bot=True, raw_text="催催催", now=105.0)
        self.assertTrue(d.should_block)
        self.assertEqual(d.reason, "rush_during_active_run")

    async def test_bug5_suppress_empty_at_false_allows_empty_at(self):
        gk = AtGatekeeper(
            {
                "enabled": True,
                "use_jev": False,
                "suppress_empty_at": False,
                "suppress_during_active_run": True,
                "cooldown_after_reply_sec": 5,
                "at_threshold": 2,
                "window_seconds": 30,
            }
        )
        umo, sender = "P:GroupMessage:1", "u1"
        gk.mark_run_begin(umo, sender, now=100.0)
        d1 = await gk.evaluate(umo, sender, is_at_bot=True, raw_text="", now=101.0)
        self.assertFalse(d1.should_block)

        gk.mark_run_done(umo, sender, now=102.0, succeeded=True)
        d2 = await gk.evaluate(umo, sender, is_at_bot=True, raw_text="", now=103.0)
        self.assertFalse(d2.should_block)

        d3 = await gk.evaluate(umo, sender, is_at_bot=True, raw_text="", now=104.0)
        self.assertFalse(d3.should_block)
        self.assertEqual(d3.reason, "empty_at_allowed")

    def test_bug6_clean_text_preserves_meaningful_at_tokens(self):
        gk = AtGatekeeper({})
        self.assertEqual(gk.clean_text("[At:Bot] 你好"), "你好")
        self.assertEqual(gk.clean_text("[CQ:at,qq=123] 看看"), "看看")
        self.assertEqual(gk.clean_text("@Bot 今天天气"), "今天天气")
        self.assertEqual(gk.clean_text("@机器人今天天气怎么样"), "@机器人今天天气怎么样")
        self.assertEqual(gk.clean_text("admin@example.com"), "admin@example.com")
        self.assertEqual(gk.clean_text("@dataclass\nclass A: pass"), "@dataclass\nclass A: pass")

    def test_bug8_effective_chat_endpoint_rewrites_systemone(self):
        jc = JevClient(
            {
                "jev_api_key": "k",
                "jev_base_url": "https://api.typesafe.ai/v1",
                "jev_model": "gpt-4o-mini",
            }
        )
        self.assertEqual(jc.endpoint, "https://api.typesafe.ai/v1/systemone")
        self.assertEqual(jc._effective_chat_endpoint(), "https://api.typesafe.ai/v1/chat/completions")
        self.assertEqual(jc.timeout, 10.0)

    async def test_bug9_null_content_and_max_tokens(self):
        jc = JevClient(
            {
                "use_jev": True,
                "jev_api_key": "k",
                "jev_base_url": "https://api.openai.com/v1",
                "jev_model": "gpt-4o-mini",
            }
        )
        fake_aiohttp = types.ModuleType("aiohttp")
        fake_aiohttp.ClientTimeout = lambda total=None: total
        fake_session = _FakeSession(_FakeResp(200, {"choices": [{"message": {"content": None}}]}))
        with patch.dict(sys.modules, {"aiohttp": fake_aiohttp}), patch.object(
            jc, "_get_http_session", new_callable=AsyncMock, return_value=fake_session
        ):
            ok, score, reason = await jc._eval_should_respond_via_chat(
                jc._effective_chat_endpoint(), "在吗", {"bot_status": "generating_reply"}
            )
            self.assertTrue(ok)
            self.assertEqual(score, -1.0)
            self.assertIn("invalid_json", reason)
            self.assertGreaterEqual(fake_session.calls[0]["json"]["max_tokens"], 256)

            ok2, _, _ = await jc._eval_completeness_via_chat(
                jc._effective_chat_endpoint(), "我想问一下那个", False, context={"buffered_count": 2, "elapsed_sec": 3.5}
            )
            self.assertFalse(ok2)
            self.assertGreaterEqual(fake_session.calls[1]["json"]["max_tokens"], 256)
            self.assertIn("已累计发送 2 条碎片", fake_session.calls[1]["json"]["messages"][1]["content"])

    async def test_bug10_judge_all_native_stats_fast_path_is_at_bot_prev_text(self):
        # 1. jev_judge_all=True 不误调空闲期第 1 条正常文本 @
        mock_provider = SimpleNamespace(
            text_chat=AsyncMock(
                return_value=SimpleNamespace(
                    completion_text='{"should_respond": true, "confidence": 0.9}'
                )
            )
        )
        gk = AtGatekeeper(
            {
                "enabled": True,
                "use_jev": True,
                "jev_judge_all": True,
                "at_threshold": 2,
                "window_seconds": 30,
                "cooldown_after_reply_sec": 5,
            },
            provider_getter=lambda umo=None: mock_provider,
        )
        d = await gk.evaluate("P:GroupMessage:1", "u1", is_at_bot=True, raw_text="今天天气怎样", now=100.0)
        self.assertFalse(d.should_block)
        mock_provider.text_chat.assert_not_called()

        # 2. 原生 Provider 统计计数累加 + previous_text 跳过空 @
        await gk.evaluate("P:GroupMessage:1", "u1", is_at_bot=True, raw_text="", now=101.0)
        gk.mark_run_begin("P:GroupMessage:1", "u1", question_text="", now=102.0)
        await gk.evaluate("P:GroupMessage:1", "u1", is_at_bot=True, raw_text="还在吗", now=103.0)
        mock_provider.text_chat.assert_called_once()
        self.assertEqual(gk.jev_client.stats_api_calls, 1)
        self.assertIn("今天天气怎样", mock_provider.text_chat.call_args.kwargs["prompt"])

        # 3. 纯标点 "??" 不应短路为完整句
        self.assertIsNone(gk.jev_client._fast_complete_check("??"))
        self.assertIsNone(gk.jev_client._fast_complete_check("！！"))
        self.assertIsNotNone(gk.jev_client._fast_complete_check("你好？"))

        # 4. is_at_bot 不把 Attachment 当成 At，self_id 为空不误判普通 At
        ev_attach = SimpleNamespace(
            is_at_or_wake_command=False,
            get_self_id=lambda: "",
            message_obj=SimpleNamespace(message=[_MockAttachment()]),
        )
        self.assertFalse(is_at_bot(ev_attach))
        ev_empty_self = SimpleNamespace(
            is_at_or_wake_command=False,
            get_self_id=lambda: "",
            message_obj=SimpleNamespace(message=[_MockAt(qq="")]),
        )
        self.assertFalse(is_at_bot(ev_empty_self))

    def test_feature3_buffer_multimodal_and_adaptive_wait(self):
        buf = MessageBuffer()
        ev1 = SimpleNamespace(
            message_obj=SimpleNamespace(
                message=[
                    _MockAt("100"),
                    _MockReply("r1"),
                    _MockImage("https://ex/1.jpg"),
                    _MockPlain("先看这个"),
                ]
            )
        )
        ev2 = SimpleNamespace(
            message_obj=SimpleNamespace(
                message=[
                    _MockAt("100"),
                    _MockReply("r1"),
                    _MockImage("https://ex/1.jpg"),
                    _MockFile("/tmp/a.pdf"),
                    {"type": "image", "url": "https://ex/2.jpg"},
                    _MockPlain("还有附件"),
                ]
            )
        )
        buf.add("先看这个", event=ev1)
        buf.add("还有附件", event=ev2)
        self.assertEqual(buf.message_count, 2)
        self.assertEqual(len(buf.images), 2)
        self.assertEqual(len(buf.extra_components), 3)  # At, Reply, File (deduped)
        self.assertTrue(buf.has_reply)
        self.assertIn("image", buf.media_types)
        self.assertIn("file", buf.media_types)
        self.assertTrue(is_image_component({"type": "image", "url": "x"}))
        ctx = buf.build_completeness_context()
        self.assertEqual(ctx["buffered_count"], 2)
        self.assertTrue(ctx["has_reply"])

        # 自适应等待：接近阈值缩短等待、上限封顶
        self.assertLess(
            compute_adaptive_wait(8.0, 0.7, 0.8, max_total_wait=20.0, elapsed=0.0, adaptive=True),
            8.0,
        )
        self.assertEqual(
            compute_adaptive_wait(8.0, 0.2, 0.8, max_total_wait=20.0, elapsed=18.5, adaptive=True),
            1.5,
        )
        self.assertEqual(
            compute_adaptive_wait(8.0, 0.2, 0.8, max_total_wait=20.0, elapsed=25.0, adaptive=True),
            0.0,
        )

    def test_feature2_policy_manager(self):
        pm = PolicyManager(
            {
                "enabled": True,
                "enable_debounce": True,
                "debounce_timeout": 8.0,
                "at_threshold": 2,
                "window_seconds": 30,
                "exempt_admin": True,
                "whitelist_users": "vip1, vip2",
                "group_policy_mode": "blacklist",
                "group_policy_list": "999",
                "session_overrides": '{"123": {"enabled": false, "debounce_timeout": 3.5, "at_threshold": 4}}',
            }
        )
        self.assertTrue(pm.resolve(umo="p:GroupMessage:1", group_id="1", sender_id="adm", is_admin=True).exempt)
        self.assertTrue(pm.resolve(umo="p:GroupMessage:1", group_id="1", sender_id="vip1").exempt)
        bl = pm.resolve(umo="p:GroupMessage:999", group_id="999", sender_id="u1")
        self.assertFalse(bl.gate_enabled)
        self.assertFalse(bl.debounce_enabled)
        ov = pm.resolve(umo="p:GroupMessage:123", group_id="123", sender_id="u1")
        self.assertFalse(ov.gate_enabled)
        self.assertTrue(ov.debounce_enabled)
        self.assertEqual(ov.debounce_timeout, 3.5)
        self.assertEqual(ov.at_threshold, 4)

        pm.group_policy_mode = "whitelist"
        pm.group_policy_list = {"777"}
        self.assertFalse(pm.resolve(umo="p:GroupMessage:888", group_id="888", sender_id="u1").gate_enabled)
        self.assertTrue(pm.resolve(umo="p:GroupMessage:777", group_id="777", sender_id="u1").gate_enabled)


class TestV110PluginRuntime(unittest.IsolatedAsyncioTestCase):
    def _make_event(
        self,
        *,
        msg_id: str | int = "m1",
        text: str = "",
        umo: str = "inst1:GroupMessage:100",
        session_id: str = "100",
        group_id: str = "100",
        sender_id: str = "u1",
        is_private: bool = False,
        is_admin: bool = False,
        comps: list | None = None,
        platform_id: str = "inst1",
        platform_name: str = "aiocqhttp",
        with_react: bool = False,
    ):
        stopped = {"flag": False}
        call_llm_flags: list[bool] = []
        sent: list[str] = []

        ev = SimpleNamespace(
            message_obj=SimpleNamespace(
                message_id=msg_id,
                message=comps if comps is not None else ([_MockAt("999"), _MockPlain(text)] if text else [_MockAt("999")]),
                type="FriendMessage" if is_private else "GroupMessage",
                sender=SimpleNamespace(user_id=sender_id),
                self_id="999",
            ),
            message_str=text,
            unified_msg_origin=umo,
            session_id=session_id,
            is_at_or_wake_command=not is_private,
            is_private_chat=lambda: is_private,
            get_sender_id=lambda: sender_id,
            get_group_id=lambda: "" if is_private else group_id,
            get_self_id=lambda: "999",
            get_platform_id=lambda: platform_id,
            get_platform_name=lambda: platform_name,
            is_admin=lambda: is_admin,
            stop_event=lambda: stopped.__setitem__("flag", True),
            should_call_llm=lambda val: call_llm_flags.append(val),
            plain_result=lambda s: s,
            send=AsyncMock(side_effect=lambda msg: sent.append(msg)),
            _stopped=stopped,
            _call_llm_flags=call_llm_flags,
            _sent=sent,
        )
        if with_react:
            ev.react = AsyncMock()
        return ev

    async def test_bug2_replay_uses_platform_id_wake_flags_and_not_self_blocked(self):
        main_mod, _Plain, StarTools, fake_modules = _load_main_module()
        committed: list = []

        class _FakeAdapter:
            def __init__(self, pid: str, pname: str):
                self._id = pid
                self._name = pname

            def meta(self):
                return SimpleNamespace(id=self._id, name=self._name)

            def create_event(self, abm):
                return SimpleNamespace(message_obj=abm, is_wake=False, is_at_or_wake_command=False)

            def commit_event(self, ev):
                committed.append((self._id, ev))

        adapter1 = _FakeAdapter("inst1", "aiocqhttp")
        adapter2 = _FakeAdapter("inst2", "aiocqhttp")
        ctx = SimpleNamespace(
            platform_manager=SimpleNamespace(get_insts=lambda: [adapter1, adapter2]),
            get_provider_by_id=lambda _pid: None,
            get_all_providers=lambda: [],
            get_using_provider=lambda umo=None: None,
        )
        plugin = main_mod.AtGatePlugin(ctx, _FakeConfig({"use_jev": False, "enable_debounce": True}))
        try:
            ev = self._make_event(
                msg_id="1001",
                text="如果明天",
                platform_id="inst2",
                platform_name="aiocqhttp",
                comps=[_MockAt("999"), _MockReply("rep42"), _MockPlain("如果明天")],
            )
            with patch.dict(sys.modules, fake_modules):
                ok = await plugin._send_fake_event(
                    ev,
                    "如果明天 下雨怎么办",
                    images=[_MockImage("https://ex/1.jpg")],
                    extra_components=[_MockAt("999"), _MockReply("rep42")],
                )
            self.assertTrue(ok)
            self.assertEqual(len(committed), 1)
            target_id, fake_ev = committed[0]
            self.assertEqual(target_id, "inst2")
            self.assertTrue(fake_ev.is_wake)
            self.assertTrue(fake_ev.is_at_or_wake_command)
            comp_types = [getattr(c, "type", "") for c in fake_ev.message_obj.message]
            self.assertEqual(comp_types, ["At", "Plain", "Reply", "Image"])

            # 重放消息再次经过门禁时不得被自拦或计数
            replay_ev = self._make_event(msg_id=fake_ev.message_obj.message_id, text="如果明天 下雨怎么办")
            await plugin.on_message_gate(replay_ev)
            self.assertFalse(replay_ev._stopped["flag"])
            self.assertEqual(len(plugin.gatekeeper._history), 0)
        finally:
            await plugin.terminate()

    async def test_bug4_discard_merge_and_agent_done_cleanup(self):
        main_mod, _, _, _ = _load_main_module()
        ctx = SimpleNamespace(
            get_provider_by_id=lambda _pid: None,
            get_all_providers=lambda: [],
            get_using_provider=lambda umo=None: None,
        )
        plugin = main_mod.AtGatePlugin(
            ctx,
            _FakeConfig({"use_jev": False, "enable_debounce": True, "debounce_timeout": 5.0}),
        )
        try:
            ev1 = self._make_event(msg_id="m1", text="看这张图是什么？", is_private=True, umo="p:FriendMessage:u1", session_id="u1")
            req1 = SimpleNamespace(prompt="看这张图是什么？", image_urls=["https://ex/1.jpg"])
            await plugin.on_llm_request(ev1, req1)
            self.assertIn("u1", plugin.pending_llm_sessions)

            # 第 2 条消息在生成期间到达并标记 discard_next_response
            ev2 = self._make_event(msg_id="m2", text="顺便分析下风格？", is_private=True, umo="p:FriendMessage:u1", session_id="u1")
            await plugin.on_waiting_llm_request(ev2)
            self.assertIn("u1", plugin.discard_next_response)

            # 第 1 条响应被丢弃但缓冲保留
            await plugin.on_llm_response(ev1, object())
            self.assertIn("u1", plugin.waiting_sessions)

            # 第 2 条进入 on_llm_request 时必须合并 req.prompt 与 req.image_urls
            req2 = SimpleNamespace(prompt="顺便分析下风格？", image_urls=["https://ex/2.jpg"])
            await plugin.on_llm_request(ev2, req2)
            self.assertEqual(req2.prompt, "看这张图是什么？ 顺便分析下风格？")
            self.assertEqual(req2.image_urls, ["https://ex/1.jpg", "https://ex/2.jpg"])

            # Bug 7: on_agent_done 在 run_end_reason="error" / role="err" 时不启动冷却，并清理残留 buffer
            grp_ev = self._make_event(msg_id="m3", text="画图")
            plugin.buffers["100:u1"] = MessageBuffer(messages=["旧问题"])
            plugin.pending_llm_sessions.add("100:u1")
            await plugin.on_agent_begin(grp_ev, SimpleNamespace())
            await plugin.on_agent_done(
                grp_ev,
                SimpleNamespace(run_end_reason="error", run_error="boom"),
                SimpleNamespace(role="err"),
            )
            self.assertNotIn(("inst1:GroupMessage:100", "u1"), plugin.gatekeeper._last_reply_times)
            self.assertNotIn("100:u1", plugin.pending_llm_sessions)
            self.assertEqual(plugin.buffers["100:u1"].get_full_text(), "")
        finally:
            await plugin.terminate()

    async def test_bug4_zero_timeout_and_empty_msg_id(self):
        main_mod, _, _, _ = _load_main_module()
        ctx = SimpleNamespace(
            get_provider_by_id=lambda _pid: None,
            get_all_providers=lambda: [],
            get_using_provider=lambda umo=None: None,
        )
        plugin = main_mod.AtGatePlugin(ctx, _FakeConfig({"use_jev": False, "debounce_timeout": 0.0}))
        try:
            ev = self._make_event(msg_id="", text="那个", is_private=True, umo="p:FriendMessage:u1", session_id="u1")
            req = SimpleNamespace(prompt="那个", image_urls=[])
            await plugin.on_llm_request(ev, req)
            self.assertFalse(ev._stopped["flag"])
        finally:
            await plugin.terminate()

        plugin2 = main_mod.AtGatePlugin(ctx, _FakeConfig({"use_jev": False, "debounce_timeout": 5.0}))
        try:
            # 两个空 message_id 不应碰撞自杀
            ev_a = self._make_event(msg_id="", text="那个", is_private=True, umo="p:FriendMessage:u1", session_id="u1")
            ev_b = self._make_event(msg_id="", text="你好？", is_private=True, umo="p:FriendMessage:u1", session_id="u1")
            await plugin2.on_waiting_llm_request(ev_a)
            await plugin2.on_waiting_llm_request(ev_b)
            self.assertEqual(len(plugin2.should_cancel_msg_ids), 1)
            # ev_b 提前为空返回后，waiting_msg_ids 必须已弹出
            req_empty = SimpleNamespace(prompt="", image_urls=[])
            ev_b_empty = self._make_event(msg_id="m_empty", text="", is_private=True, umo="p:FriendMessage:u1", session_id="u1")
            await plugin2.on_waiting_llm_request(ev_b_empty)
            await plugin2.on_llm_request(ev_b_empty, req_empty)
            self.assertNotIn("u1", plugin2.waiting_msg_ids)
        finally:
            await plugin2.terminate()

    async def test_bug7_get_provider_callable_meta_and_umo(self):
        main_mod, _, _, _ = _load_main_module()
        prov_a = SimpleNamespace(meta=lambda: SimpleNamespace(id="my_prov"), get_model=lambda: "m-a")
        prov_b = SimpleNamespace(meta=lambda: SimpleNamespace(id="other"), get_model=lambda: "m-b")
        seen_umo = []
        ctx = SimpleNamespace(
            get_provider_by_id=lambda _pid: None,
            get_all_providers=lambda: [prov_b, prov_a],
            get_using_provider=lambda umo=None: (seen_umo.append(umo) or prov_b),
        )
        plugin = main_mod.AtGatePlugin(ctx, _FakeConfig({"astrbot_provider_id": "my_prov", "use_jev": False}))
        try:
            self.assertIs(plugin._get_provider("g:1"), prov_a)
            plugin.config["astrbot_provider_id"] = ""
            self.assertIs(plugin._get_provider("g:42"), prov_b)
            self.assertEqual(seen_umo, ["g:42"])
        finally:
            await plugin.terminate()

    async def test_feature1_feedback_and_followup_coalescing(self):
        main_mod, _, _, _ = _load_main_module()
        ctx = SimpleNamespace(
            get_provider_by_id=lambda _pid: None,
            get_all_providers=lambda: [],
            get_using_provider=lambda umo=None: None,
        )
        plugin = main_mod.AtGatePlugin(
            ctx,
            _FakeConfig(
                {
                    "use_jev": False,
                    "active_run_feedback_mode": "reaction",
                    "active_run_feedback_after": 2,
                    "active_run_feedback_emoji": "⏳",
                    "coalesce_active_run_followups": True,
                }
            ),
        )
        try:
            ev0 = self._make_event(msg_id="q0", text="画一只猫")
            await plugin.on_agent_begin(ev0, SimpleNamespace())

            # 第 1、2 次纯空 @ 催促：第 2 次触发一次性 reaction 反馈
            r1 = self._make_event(msg_id="r1", text="", with_react=True)
            r2 = self._make_event(msg_id="r2", text="", with_react=True)
            r3 = self._make_event(msg_id="r3", text="", with_react=True)
            await plugin.on_message_gate(r1)
            await plugin.on_message_gate(r2)
            await plugin.on_message_gate(r3)
            r1.react.assert_not_called()
            r2.react.assert_called_once_with("⏳")
            r3.react.assert_not_called()
            self.assertEqual(plugin.gatekeeper.stats_feedback_sent, 1)

            # 生成期内两条实质性补充自动汇聚，在 on_agent_done 后一次性重放
            f1 = self._make_event(msg_id="f1", text="对了加上霓虹雨伞")
            f2 = self._make_event(msg_id="f2", text="比例改成十六比九")
            await plugin.on_message_gate(f1)
            await plugin.on_message_gate(f2)
            self.assertTrue(f1._stopped["flag"])
            self.assertTrue(f2._stopped["flag"])
            self.assertEqual(plugin.stats_followup_coalesced, 2)

            with patch.object(plugin, "_send_fake_event", new_callable=AsyncMock, return_value=True) as mock_replay:
                await plugin.on_agent_done(
                    ev0,
                    SimpleNamespace(run_end_reason="completed", run_error=None),
                    SimpleNamespace(role="assistant"),
                )
                await asyncio.sleep(0.25)
                mock_replay.assert_called_once()
                self.assertEqual(mock_replay.call_args.args[1], "对了加上霓虹雨伞 比例改成十六比九")
        finally:
            await plugin.terminate()

    async def test_feature2_admin_commands_and_limit_flush(self):
        main_mod, _, _, _ = _load_main_module()
        cfg = _FakeConfig({"use_jev": False, "debounce_max_messages": 2, "debounce_timeout": 5.0})
        ctx = SimpleNamespace(
            get_provider_by_id=lambda _pid: None,
            get_all_providers=lambda: [],
            get_using_provider=lambda umo=None: None,
        )
        plugin = main_mod.AtGatePlugin(ctx, cfg)
        try:
            # 条数上限强制刷新
            e1 = self._make_event(msg_id="l1", text="如果", is_private=True, umo="p:FriendMessage:u1", session_id="u1")
            await plugin.on_llm_request(e1, SimpleNamespace(prompt="如果", image_urls=[]))
            self.assertTrue(e1._stopped["flag"])
            e2 = self._make_event(msg_id="l2", text="那个", is_private=True, umo="p:FriendMessage:u1", session_id="u1")
            req2 = SimpleNamespace(prompt="那个", image_urls=[])
            await plugin.on_llm_request(e2, req2)
            self.assertFalse(e2._stopped["flag"])
            self.assertEqual(req2.prompt, "如果 那个")
            self.assertEqual(plugin.stats_debounce_limit_flushed, 1)

            # /atgate off debounce here
            cmd_off = self._make_event(text="/atgate off debounce here", is_admin=True)
            await plugin.atgate_cmd(cmd_off)
            self.assertEqual(cfg.saved_count, 1)
            eff = plugin._resolve_policy(cmd_off)
            self.assertTrue(eff.gate_enabled)
            self.assertFalse(eff.debounce_enabled)

            # /atgate test <文本>（干跑不污染历史）
            cmd_test = self._make_event(text="/atgate test 如果明天", is_admin=True)
            await plugin.atgate_cmd(cmd_test)
            self.assertIn("干跑模拟结果", cmd_test._sent[0])
            self.assertEqual(len(plugin.gatekeeper._history), 0)

            # /atgate reset
            plugin.buffers["100:u1"] = MessageBuffer(messages=["卡住了"])
            cmd_reset = self._make_event(text="/atgate reset", is_admin=True)
            await plugin.atgate_cmd(cmd_reset)
            self.assertNotIn("100:u1", plugin.buffers)
            self.assertIn("已重置", cmd_reset._sent[0])

            # /atgate status & help
            cmd_status = self._make_event(text="/atgate status", is_admin=True)
            await plugin.atgate_cmd(cmd_status)
            self.assertIn("v1.1.0", cmd_status._sent[0])

            cmd_help = self._make_event(text="/atgate help", is_admin=True)
            await plugin.atgate_cmd(cmd_help)
            self.assertIn("/atgate test", cmd_help._sent[0])
        finally:
            await plugin.terminate()


if __name__ == "__main__":
    unittest.main()
