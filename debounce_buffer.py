# -*- coding: utf-8 -*-
"""消息防抖缓冲区管理（MessageBuffer）

用于前置收集用户分多次发送的碎片消息与图片，并在合适时机合并为完整请求。
参考并兼容 astrbot_plugin_debounce 的缓冲区架构。
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any


def image_source(image: Any) -> str:
    """提取图片或媒体组件的可识别源地址或文件路径"""
    if isinstance(image, str):
        return image
    if isinstance(image, dict):
        data = image.get("data") if isinstance(image.get("data"), dict) else {}
        return str(
            image.get("url")
            or image.get("file")
            or data.get("url")
            or data.get("file")
            or ""
        )
    return str(getattr(image, "url", None) or getattr(image, "file", None) or "")


def _component_type_lower(part: Any) -> str:
    if isinstance(part, dict):
        return str(part.get("type") or "").lower()
    raw_type = getattr(part, "type", "")
    val = getattr(raw_type, "value", raw_type)
    return str(val or "").lower()


def is_image_component(part: Any) -> bool:
    """判断消息段是否为真实图片组件（同时兼容对象与 dict）。"""
    if isinstance(part, dict):
        return _component_type_lower(part) == "image"
    comp_type = _component_type_lower(part)
    cname = type(part).__name__
    return comp_type == "image" or "Image" in cname


def is_plain_component(part: Any) -> bool:
    """判断消息段是否为纯文本组件（同时兼容对象与 dict）。"""
    if isinstance(part, dict):
        return _component_type_lower(part) == "plain"
    comp_type = _component_type_lower(part)
    cname = type(part).__name__
    return comp_type == "plain" or cname in ("Plain", "PlainComp")


def is_reply_component(part: Any) -> bool:
    """判断消息段是否为引用回复组件。"""
    if isinstance(part, dict):
        return _component_type_lower(part) == "reply"
    comp_type = _component_type_lower(part)
    cname = type(part).__name__
    return comp_type == "reply" or cname in ("Reply", "ReplyComp")


def _is_at_component(part: Any) -> bool:
    if isinstance(part, dict):
        return _component_type_lower(part) in ("at", "atall")
    comp_type = _component_type_lower(part)
    cname = type(part).__name__
    return comp_type in ("at", "atall") or cname in ("At", "AtComp", "AtAll") or cname.endswith("At")


def _at_dedup_key(part: Any) -> str:
    if isinstance(part, dict):
        data = part.get("data") if isinstance(part.get("data"), dict) else {}
        qq = data.get("qq") if "qq" in data else part.get("qq", "")
        is_all = bool(part.get("all") or data.get("all") or _component_type_lower(part) == "atall")
        return "all" if is_all else str(qq or "")
    cname = type(part).__name__
    is_all = bool(getattr(part, "all", False) or cname == "AtAll" or _component_type_lower(part) == "atall")
    return "all" if is_all else str(getattr(part, "qq", "") or "")


def _reply_dedup_key(part: Any) -> str:
    if isinstance(part, dict):
        data = part.get("data") if isinstance(part.get("data"), dict) else {}
        return str(part.get("id") or data.get("id") or "")
    return str(getattr(part, "id", "") or "")


def detect_component_media_type(part: Any) -> str | None:
    """识别组件的媒体类别：image / record / video / file，否则返回 None。"""
    if is_image_component(part):
        return "image"
    comp_type = _component_type_lower(part)
    cname = type(part).__name__
    if comp_type in ("record", "audio", "voice") or any(k in cname for k in ("Record", "Audio", "Voice")):
        return "record"
    if comp_type == "video" or "Video" in cname:
        return "video"
    if comp_type == "file" or cname in ("File", "FileComp"):
        return "file"
    return None


def get_image_components(event: Any) -> list[Any]:
    """提取消息中的真实图片组件（纯鸭子类型，避免误抓语音/视频/文件）"""
    message = getattr(getattr(event, "message_obj", None), "message", None) or []
    return [part for part in message if is_image_component(part)]


@dataclass
class MessageBuffer:
    """会话消息缓冲区，按 session 暂存用户尚未说完的碎片消息、图片与非文本组件"""

    messages: list[str] = field(default_factory=list)
    images: list[Any] = field(default_factory=list)
    image_urls: list[str] = field(default_factory=list)
    last_update: float = field(default_factory=time.time)
    event: Any = None
    first_update: float = 0.0
    extra_components: list[Any] = field(default_factory=list)
    media_types: list[str] = field(default_factory=list)
    has_reply: bool = False

    def _record_media_type(self, media_type: str) -> None:
        if media_type and media_type not in self.media_types:
            self.media_types.append(media_type)

    def _add_extra_component(self, part: Any) -> None:
        if _is_at_component(part):
            at_key = _at_dedup_key(part)
            for existing in self.extra_components:
                if _is_at_component(existing) and _at_dedup_key(existing) == at_key:
                    return
            self.extra_components.append(part)
            return

        if is_reply_component(part):
            self.has_reply = True
            rep_key = _reply_dedup_key(part)
            if rep_key:
                for existing in self.extra_components:
                    if is_reply_component(existing) and _reply_dedup_key(existing) == rep_key:
                        return
            elif any(existing is part for existing in self.extra_components):
                return
            self.extra_components.append(part)
            return

        media_type = detect_component_media_type(part)
        if media_type and media_type != "image":
            self._record_media_type(media_type)
            src = image_source(part)
            if src:
                for existing in self.extra_components:
                    if detect_component_media_type(existing) == media_type and image_source(existing) == src:
                        return
            elif any(existing is part for existing in self.extra_components):
                return
            self.extra_components.append(part)
            return

        if not any(existing is part for existing in self.extra_components):
            self.extra_components.append(part)

    def add(
        self,
        message: str,
        event: Any = None,
        image_urls: list[str] | None = None,
    ) -> None:
        now = time.time()
        if self.first_update <= 0.0 and (message or event or image_urls):
            self.first_update = now

        if message:
            # 避免相邻重复完全相同的文本行无意义累加
            if not self.messages or self.messages[-1] != message:
                self.messages.append(message)
        self.last_update = now

        if event:
            self.event = event
            known_images = {image_source(img) for img in self.images if image_source(img)}
            raw_parts = getattr(getattr(event, "message_obj", None), "message", None) or []
            for part in raw_parts:
                if is_plain_component(part):
                    continue
                if is_image_component(part):
                    self._record_media_type("image")
                    src = image_source(part)
                    if src and src not in known_images:
                        self.images.append(part)
                        known_images.add(src)
                    elif not src:
                        self.images.append(part)
                    continue
                self._add_extra_component(part)

        if image_urls:
            self._record_media_type("image")
            for url in image_urls:
                if url not in self.image_urls:
                    self.image_urls.append(url)

    @property
    def message_count(self) -> int:
        return len(self.messages)

    @property
    def total_chars(self) -> int:
        return len(self.get_full_text())

    @property
    def has_any_media(self) -> bool:
        return bool(self.images or self.image_urls or self.media_types)

    def elapsed_seconds(self, now: float | None = None) -> float:
        if self.first_update <= 0.0:
            return 0.0
        ts = now if now is not None else time.time()
        return max(0.0, ts - self.first_update)

    def build_completeness_context(self, now: float | None = None) -> dict[str, Any]:
        return {
            "buffered_count": max(1, len(self.messages)),
            "elapsed_sec": round(self.elapsed_seconds(now), 2),
            "has_media": self.has_any_media,
            "media_types": list(self.media_types),
            "has_reply": self.has_reply,
        }

    def get_full_text(self) -> str:
        """获取合并后的完整文本（以空格拼接）"""
        return " ".join([m for m in self.messages if m.strip()]).strip()

    def clear(self) -> None:
        """清空缓冲区"""
        self.messages.clear()
        self.images.clear()
        self.image_urls.clear()
        self.extra_components.clear()
        self.media_types.clear()
        self.has_reply = False
        self.first_update = 0.0
        self.event = None

    def is_timeout(self, timeout_seconds: float) -> bool:
        """判断是否超过防抖等待时长"""
        return (time.time() - self.last_update) >= timeout_seconds
