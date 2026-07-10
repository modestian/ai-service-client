# LangChain 智能客服与自动工单生成系统 3.0

这是一个可直接运行的前后端一体化售后客服 Agent：FastAPI 提供会话级 SSE 流式接口，浏览器端实现逐字打字机效果和安全 Markdown 渲染；原有的订单、物流、库存、退款、工单、多轮记忆与审计能力均被保留。

## 已实现功能

1. Prompt Template：用 `ChatPromptTemplate` 约束客服行为、工具使用和 RAG 上下文。
2. Output Parsers：保留 `PydanticOutputParser`，用于结构化会话归档；工单字段仍有 `WorkOrder` Pydantic 模型。
3. Chains：RAG 检索、结构化归档均以 LangChain Runnable/chain 组合实现。
4. Memory：使用 `RunnableWithMessageHistory` 保存多轮对话，可结合上下文继续查物流等省略追问。
5. Tools & Agents：实现 5 个 `@tool` 本地工具，并用 `llm.bind_tools()` + `tool_calls` 执行工具调用。
6. 中间件/回调：`AuditCallbackHandler` 负责后端调用与返回留档，`ToolMiddleware` 负责工单限流拦截。
7. RAG：内置本地售后知识库，按用户问题检索相关政策片段注入 Prompt。
8. Streaming：模型 token 通过 `text/event-stream` 增量传输，前端以字符队列呈现平滑打字机动画。
9. Markdown：前端本地解析标题、列表、引用、链接、表格以及行内/块级代码，原始 HTML 会先转义。
10. Web API：`POST /api/chat/stream` 提供 `session`、`status`、`delta`、`done`、`error` 五类 SSE 事件。

## 本地工具数据

- 查订单状态：至少 5 条模拟订单。
- 查物流轨迹：至少 3 条模拟物流。
- 查商品库存：至少 3 个模拟商品。
- 查退款进度：至少 2 条模拟退款。
- 创建售后工单：根据产品、故障、手机号返回工单号。

## 运行步骤

先激活虚拟环境：

```powershell
.\.venv\Scripts\Activate.ps1
```

安装依赖：

```powershell
python -m pip install -r requirements.txt
```

设置阿里云百炼 API Key：

```powershell
$env:DASHSCOPE_API_KEY="你的阿里云百炼API_KEY"
```

启动 Web 服务：

```powershell
python -m uvicorn api:app --host 127.0.0.1 --port 8000 --reload
```

浏览器访问：

```text
http://127.0.0.1:8000
```

接口文档位于 `http://127.0.0.1:8000/docs`，健康检查为 `GET /api/health`。

如需继续使用原控制台版本：

```powershell
.\.venv\Scripts\python app.py
```

### 流式接口示例

请求：

```http
POST /api/chat/stream
Content-Type: application/json
Accept: text/event-stream

{"message":"帮我查下订单 20241108001","session_id":"demo_session_01"}
```

响应会持续返回 SSE 事件，其中 `delta.data.content` 是新增文本，`done` 表示本轮完成。前端会保存服务端返回的 `session_id`，后续请求携带该值即可保持多轮上下文。

## 可用示例输入

```text
帮我查下订单 20241108001 什么时候发货？
好啊
扫地机 X1 还有货吗？
我上次买的那台开机异响，根本用不了
13812345678
结束
```

## 日志与归档

- 审计日志保存到 `logs/chat_YYYYMMDD.log`。
- 日志会脱敏手机号、订单号和物流号，例如 `138****5678`、`2024****001`、`SF***45`。
- 终端回复不会脱敏，保证用户看到正常信息。
- 默认会在结束时生成结构化会话归档：`outputs/session_archive_<session_id>.json`。
- 如需关闭结构化归档，可设置：

```env
EXPORT_SESSION_ARCHIVE=0
```

## 环境变量

```env
DASHSCOPE_API_KEY=${DASHSCOPE_API_KEY}
DASHSCOPE_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
DASHSCOPE_MODEL=qwen3.5-plus-2026-04-20
DASHSCOPE_TEMPERATURE=0.3
DASHSCOPE_TIMEOUT=60
DASHSCOPE_MAX_RETRIES=1
EXPORT_SESSION_ARCHIVE=1
CORS_ORIGINS=http://localhost:3000,http://localhost:5173
```
