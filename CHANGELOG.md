# 更新日志

本文件记录**使用者可见**的变化。版本号遵循 `主.次.修订`。

## [v1.0.6] - 2026-12-24

### 修复与改进

- **修复 `use_jev=false` 关不掉模型调用**：此前只有 `evaluate_should_respond()` 检查 `use_jev` 开关，句子完整度判定仍会按 `api_key` / 原生 Provider 发起真实模型请求（最长阻塞 `jev_timeout_seconds`），与「关闭后 0 API 开销」的承诺不符。现在完整度判定在 `use_jev=false` 时直接走本地规则，不发起任何调用。
- **新增 `reuse_astrbot_provider` 配置项**：此前该开关只存在于代码中且恒为真（`or (not bool(self.api_key))` 使其无法关闭）。现在可在面板中关闭「未填 Key 时复用 AstrBot 主模型」，关闭后完全由本地规则判定。

## [v1.0.5] - 2026-12-20

### 新增

- **原生支持 Gemini Decisions API（`/v1/decisions`）**：当 `jev_model` 包含 `decision` / `decider` 或 `jev_base_url` 以 `/decisions` 结尾时，自动走 `/decisions` 协议（`input` + `true_description`/`false_description` + 校准概率 `noul`，0 输出 token，支持 5xx 单次重试与连接复用）；`/atgate` 状态面板同步显示 `协议=DecisionsAPI`。

## [v1.0.4] - 2026-12-20

### 修复与改进

- **修复 ChatCompletions / 原生 Provider 模式阈值失效与解析失败绕过兜底**：`_parse_json_result()` 现在按 `jev_threshold` / `debounce_threshold` 判定、严格解析 `"true"/"false"` 字符串、先剥离 `<think>` 块并用非贪婪 `raw_decode` 提取 JSON；防抖分支在解析失败（`score < 0`）时正确降级到启发式规则。
- **修复多人群聊防抖缓冲区串话与吞回复**：防抖状态键在群聊下按 `session_id:sender_id` 隔离，不再把不同群友的发言拼成一条。
- **修复重放消息 `message_id` 类型不一致与碰撞**：`skip_debounce_msg_ids` 统一以 `str` 存取，重放 ID 改为时间戳+自增序列避免撞上下一条真实消息。
- **豁免斜杠命令**：`/atgate`、`/投喂`、`/电费` 等显式斜杠命令不再被 `priority=999` 门禁误拦。
- **修复多处内存泄漏与原因字典膨胀**：`stats_intercepted_by_reason` 改为归一化原因码（去掉动态分数/计数后缀）；`cleanup_expired()` 同时清理 `_last_reply_times`；主循环定期清理防抖状态缓存与 `buffers`；`terminate()` 等待后台任务退出并关闭复用连接池。
- **修复 `get_image_components()` 误抓非图片媒体**：移除过宽的 `hasattr(url/file)` 条件，仅匹配图片组件。
- **性能与可观测性**：复用 `aiohttp.ClientSession` 连接池；高确定度完整句/常用问候本地 0ms 短路；缓存 `/systemone` 404 回退；`_eval_completeness_via_chat` 增加 5xx 单次重试；原生 Provider 补传 `max_tokens=120`；`/atgate` 新增防抖与分类 API 耗时/失败率统计；`on_agent_done` 仅在成功回复后启动保护冷却。
