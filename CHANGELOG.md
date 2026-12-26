# 更新日志

本文件记录**使用者可见**的变化。版本号遵循 `主.次.修订`。

## [v1.1.0] - 2026-12-26

### 新增功能

- **生成期低打扰反馈与实质补充汇聚**：
  - 新增 `active_run_feedback_mode`（`none` / `reaction` / `text`）、`active_run_feedback_after`、`active_run_feedback_emoji`、`active_run_feedback_text`：单轮生成期拦截催促达到阈值时最多触发一次轻反馈（优先平台原生 `react()` 或 OneBot `set_msg_emoji_like`，不刷屏）。
  - 新增 `coalesce_active_run_followups`：生成期间放行的多条实质性补充会自动暂存合并，待当前轮 `on_agent_done` 完成后统一重放一次，避免逐条连回。
- **分群/分用户策略与 `/atgate` 热管理命令组**：
  - 新增 `policy.py` 与配置项 `exempt_admin`、`whitelist_users`、`group_policy_mode`、`group_policy_list`、`session_overrides`（JSON 按群/UMO 覆盖 `enabled`、`enable_debounce`、`debounce_timeout`、`at_threshold`、`window_seconds`）。
  - 扩展 `/atgate` 管理员命令组：`/atgate [status]`、`/atgate on|off [gate|debounce|all] [here|global]`（热切换并尝试持久化）、`/atgate reset [user_id|all]`、`/atgate test <文本>`（干跑模拟完整度/意图/自适应窗口与耗时）、`/atgate help`。
- **上下文感知多模态防抖与自适应双窗口**：
  - `MessageBuffer` 全量保留多条碎片中的 `At`、`Reply`、`Image`、`Record`、`Video`、`File` 等非文本组件（并按 `qq` / `id` / 源地址去重），并向全部 4 类语义后端传入缓冲条数、已等待时长、媒体类别与引用信息。
  - 新增 `debounce_max_total_wait`、`debounce_max_messages`、`debounce_max_chars`、`debounce_adaptive_window`：防止持续连发无限重置延迟，并按完整度分值动态缩放等待时长。

### Bug 修复

- **修复 JSON 置信度默认值反转与缺失字段静默放行**：`_parse_json_result()` 扫描所有 JSON 对象并要求包含目标字段（否则返回 `score=-1.0` 触发兜底）；`confidence` 缺失或非法时默认 `0.9`（修复 `{"should_respond": false}` 被翻转为 `0.9` 放行的严重问题）。
- **修复防抖超时重放 3 重链路故障**：`on_message_gate` 跳过 `skip_debounce_msg_ids` 避免自拦与重复计数；重放改为优先调用目标平台适配器 `create_event` / `commit_event` 并同时设置 `is_wake = True` 与 `is_at_or_wake_command = True`（修复 AstrBot 新版无法唤醒 LLM）；路由优先使用 `get_platform_id()` 避免多实例串 Bot。
- **修复无可用原生 Provider 绕过规则兜底**：`evaluate_should_respond()` 在无可用 Provider 时返回 `score = -1.0` 而非 `1.0`。
- **修复防抖并发状态机断链**：打断后下一条消息统一补写 `req.prompt = full_text` 防止图文错配与丢正文；`on_agent_done` 兜底清理异常残留；取消分支补启安全定时器、`waiting_msg_ids` 带时间戳过期且空 `message_id` 不再自杀；`debounce_timeout <= 0` 时不截留消息；`_monitor_session` 基于快照时间戳防竞态清空新到达碎片。
- **修复 `suppress_empty_at = False` 失效**：空 `@` 不再被 `is_rush_phrase("")` 二次拦截，超阈值时显式放行。
- **修复 `clean_text()` 误删正文**：保留无空格 `@机器人今天天气怎么样`、邮箱与 `@dataclass` 装饰器文本，同时清理 `[At:...]`、`[CQ:at,...]` 与空格分隔提及。
- **修复 3 处 AstrBot API 适配缺陷**：`_get_provider` 兼容 callable `p.meta()` 并传递 `umo`；`on_agent_done` 正确读取 `run_context.run_end_reason` / `run_error` / `response.role == "err"` 判断成败；移除已废弃且破坏用户隔离的 `_ACTIVE_AGENT_RUNNERS` 导入。
- **修复默认 TypeSafe 地址配非 JEV 模型错误路由**：`_effective_chat_endpoint()` 始终将末尾 `/systemone` 改写为 `/chat/completions`。
- **修复 `content: null` 崩溃与推理模型截断**：兼容空 `content` 返回并将 `max_tokens` 提升至 `512`。
- **修复配置/统计/边界问题**：`jev_judge_all` 不再误判空闲期第 1 条正常文本 `@`；原生 Provider 补齐 API 调用数/失败数/耗时统计；`jev_timeout_seconds` 默认值统一为 `10.0`；`_fast_complete_check` 拦截纯标点（如 `"??"`）短路；`is_at_bot` 收紧匹配避免 `self_id=""` 误判；`previous_text` 跳过空 `@` 提取真正前序提问；移除死状态 `_active_umo_runs`；修正 `_conf_schema.json` 中 `at_threshold` 提示。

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
