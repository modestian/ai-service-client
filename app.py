from __future__ import annotations

import json
import os
import re
import time
import warnings
import uuid
from collections import defaultdict, deque
from dataclasses import dataclass, field as dc_field
from datetime import datetime
from pathlib import Path
from collections.abc import Iterator
from typing import Any, Deque, Literal

from dotenv import load_dotenv
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.documents import Document
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableConfig, RunnableLambda
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.tools import BaseTool, tool
from langchain_openai import ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel, Field

try:
    from langchain.agents import create_agent as langchain_create_agent
except ImportError:  # LangChain 0.3.x in this project does not expose create_agent.
    langchain_create_agent = None


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"
DEFAULT_LOG_DIR = PROJECT_ROOT / "logs"
SESSION_ID = datetime.now().strftime("%Y%m%d%H%M%S")
END_WORDS = {"结束", "退出", "quit", "exit", "end", "bye"}
RATE_LIMIT_MESSAGE = "检测到工单创建过于频繁，请稍后再试"

ORDER_DATA: dict[str, dict[str, str]] = {
    "20241108001": {
        "order_id": "20241108001",
        "product_name": "扫地机 X1",
        "ordered_at": "2024-11-08 20:15",
        "shipping_status": "已发货",
        "shipped_at": "2024-11-09 09:35",
        "tracking_no": "SF12345",
    },
    "20241108002": {
        "order_id": "20241108002",
        "product_name": "空气净化器 A8",
        "ordered_at": "2024-11-08 21:03",
        "shipping_status": "仓库拣货中",
        "shipped_at": "未发货",
        "tracking_no": "未生成",
    },
    "20241108003": {
        "order_id": "20241108003",
        "product_name": "洗地机 Pro",
        "ordered_at": "2024-11-08 22:41",
        "shipping_status": "已签收",
        "shipped_at": "2024-11-09 14:10",
        "tracking_no": "YD887766",
    },
    "20241109001": {
        "order_id": "20241109001",
        "product_name": "智能门锁 S2",
        "ordered_at": "2024-11-09 10:08",
        "shipping_status": "运输中",
        "shipped_at": "2024-11-09 16:20",
        "tracking_no": "ZT556677",
    },
    "20241109002": {
        "order_id": "20241109002",
        "product_name": "扫地机 X1 配件包",
        "ordered_at": "2024-11-09 13:26",
        "shipping_status": "待付款",
        "shipped_at": "未发货",
        "tracking_no": "未生成",
    },
}

LOGISTICS_DATA: dict[str, dict[str, str]] = {
    "SF12345": {
        "tracking_no": "SF12345",
        "carrier": "顺丰",
        "current_location": "上海转运中心",
        "latest_time": "今天上午 10:23",
        "eta": "预计明天上午送达",
    },
    "YD887766": {
        "tracking_no": "YD887766",
        "carrier": "韵达",
        "current_location": "成都高新区派送站",
        "latest_time": "今天下午 15:12",
        "eta": "已安排派送",
    },
    "ZT556677": {
        "tracking_no": "ZT556677",
        "carrier": "中通",
        "current_location": "武汉分拨中心",
        "latest_time": "今天凌晨 02:40",
        "eta": "预计后天送达",
    },
}

INVENTORY_DATA: dict[str, int] = {
    "扫地机 X1": 15,
    "空气净化器 A8": 0,
    "洗地机 Pro": 8,
    "智能门锁 S2": 23,
}

REFUND_DATA: dict[str, dict[str, str]] = {
    "20241108003": {
        "order_id": "20241108003",
        "refund_status": "退款审核通过",
        "estimated_arrival": "1-3 个工作日内原路退回",
    },
    "20241109002": {
        "order_id": "20241109002",
        "refund_status": "退款处理中",
        "estimated_arrival": "预计 2024-11-12 前到账",
    },
}

CREATED_TICKETS: list[dict[str, str]] = []
TICKET_COUNTER = 2


class WorkOrder(BaseModel):
    product_name: str = Field(description='用户购买的产品名称；没有提供时填"未提供"')
    issue_summary: str = Field(description='用户反馈的故障摘要；没有提供时填"未提供"')
    phone_number: str = Field(description='用户联系电话；没有提供时填"未提供"')
    sentiment: Literal["positive", "neutral", "angry"] = Field(
        description="根据对话判断用户情绪，只能是 positive、neutral、angry"
    )


class SessionArchive(BaseModel):
    summary: str = Field(description="本次会话的简短摘要")
    main_intents: list[str] = Field(description="用户本次会话涉及的主要诉求")
    created_ticket_ids: list[str] = Field(description="本次会话中已创建的售后工单号，没有则为空列表")
    unresolved_items: list[str] = Field(description="仍未解决或还需用户补充的信息，没有则为空列表")
    sentiment: Literal["positive", "neutral", "angry"] = Field(
        description="根据整段对话判断用户总体情绪"
    )


@dataclass
class SessionState:
    last_order_id: str = ""
    last_tracking_no: str = ""
    last_product_name: str = ""
    last_phone_number: str = ""
    created_ticket_ids: list[str] = dc_field(default_factory=list)

    def to_prompt_text(self) -> str:
        items = {
            "最近订单号": self.last_order_id or "暂无",
            "最近物流单号": self.last_tracking_no or "暂无",
            "最近商品": self.last_product_name or "暂无",
            "最近手机号": self.last_phone_number or "暂无",
            "已创建工单": "、".join(self.created_ticket_ids) if self.created_ticket_ids else "暂无",
        }
        return "\n".join(f"- {key}: {value}" for key, value in items.items())


class AuditLogger:
    PHONE_RE = re.compile(r"(?<!\d)(1[3-9]\d{9})(?!\d)")
    ORDER_RE = re.compile(r"(?<![A-Z0-9])(20\d{9})(?!\d)")
    TRACKING_RE = re.compile(r"(?<![A-Z0-9])((?:SF|YD|ZT))(\d{3,})(\d{2})(?![A-Z0-9])")

    def __init__(self, log_dir: Path = DEFAULT_LOG_DIR) -> None:
        self.log_dir = log_dir
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.log_dir / f"chat_{datetime.now():%Y%m%d}.log"
        self.write("SYSTEM", "会话开始")

    @classmethod
    def mask_sensitive(cls, value: Any) -> str:
        if not isinstance(value, str):
            value = json.dumps(value, ensure_ascii=False, default=str)
        value = cls.PHONE_RE.sub(lambda m: f"{m.group(1)[:3]}****{m.group(1)[-4:]}", value)
        value = cls.ORDER_RE.sub(lambda m: f"{m.group(1)[:4]}****{m.group(1)[-3:]}", value)
        value = cls.TRACKING_RE.sub(lambda m: f"{m.group(1)}***{m.group(3)}", value)
        return value

    def write(self, event: str, payload: Any) -> None:
        payload_text = self.mask_sensitive(payload)
        line = f"[{datetime.now():%H:%M:%S}] {event}: {payload_text}\n"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as file:
            file.write(line)


class WorkOrderRateLimiter:
    def __init__(self, max_calls: int = 2, window_seconds: int = 60) -> None:
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self._calls: dict[str, Deque[float]] = defaultdict(deque)

    def allow(self, session_id: str) -> bool:
        now = time.monotonic()
        bucket = self._calls[session_id]
        while bucket and now - bucket[0] > self.window_seconds:
            bucket.popleft()
        if len(bucket) >= self.max_calls:
            return False
        bucket.append(now)
        return True


TOOL_DISPLAY_NAMES = {
    "query_order_status": "查订单",
    "query_logistics_trace": "查物流",
    "query_product_inventory": "查库存",
    "query_refund_status": "查退款",
    "create_after_sales_ticket": "创建售后工单",
}

TOOL_PROGRESS_HINTS = {
    "query_order_status": "[🔍 正在为您查询订单信息...]",
    "query_logistics_trace": "[🚚 正在查询物流轨迹...]",
    "query_product_inventory": "[📦 正在查询商品库存...]",
    "query_refund_status": "[💰 正在查询退款进度...]",
    "create_after_sales_ticket": "[📝 正在为您创建工单...]",
}


class AuditCallbackHandler(BaseCallbackHandler):
    def __init__(self, logger: AuditLogger) -> None:
        self.logger = logger
        self._tool_name = "unknown_tool"

    def on_tool_start(
        self,
        serialized: dict[str, Any],
        input_str: str,
        **kwargs: Any,
    ) -> None:
        self._tool_name = serialized.get("name", "unknown_tool")
        display_name = TOOL_DISPLAY_NAMES.get(self._tool_name, self._tool_name)
        self.logger.write("BACKEND_CALL", f"{display_name}({input_str})")

    def on_tool_end(self, output: Any, **kwargs: Any) -> None:
        self.logger.write("BACKEND_RESP", output)

    def on_tool_error(self, error: BaseException, **kwargs: Any) -> None:
        self.logger.write("BACKEND_ERROR", f"{self._tool_name}: {error}")


class WorkOrderRateLimitMiddleware:
    """拦截售后工单工具调用，统一处理 1 分钟 2 次的风控限流。"""

    def __init__(self, logger: AuditLogger, limiter: WorkOrderRateLimiter) -> None:
        self.logger = logger
        self.limiter = limiter

    def invoke(self, tool_obj: BaseTool, args: dict[str, Any], session_id: str) -> dict[str, Any]:
        if tool_obj.name == "create_after_sales_ticket" and not self.limiter.allow(session_id):
            display_name = TOOL_DISPLAY_NAMES.get(tool_obj.name, tool_obj.name)
            self.logger.write("BACKEND_CALL", f"{display_name}({json.dumps(args, ensure_ascii=False)})")
            self.logger.write("BACKEND_RESP", RATE_LIMIT_MESSAGE)
            return {"created": False, "rate_limited": True, "message": RATE_LIMIT_MESSAGE}

        result = tool_obj.invoke(
            args,
            config={"callbacks": [AuditCallbackHandler(self.logger)]},
        )
        if isinstance(result, dict):
            return result
        return {"result": result}


def _next_ticket_no() -> str:
    global TICKET_COUNTER
    TICKET_COUNTER += 1
    return f"TK{datetime.now():%Y%m%d}{TICKET_COUNTER:03d}"


@tool
def query_order_status(order_id: str) -> dict[str, Any]:
    """根据订单号查询下单时间、发货状态和物流单号。必须提供完整订单号。"""
    print(f"[BACKEND] 查询订单 order_id={order_id}", flush=True)
    record = ORDER_DATA.get(order_id)
    if not record:
        return {"found": False, "order_id": order_id, "message": f"没查到订单 {order_id}"}
    return {"found": True, **record}


@tool
def query_logistics_trace(tracking_no: str) -> dict[str, Any]:
    """根据物流单号查询物流公司、当前位置、最新更新时间和预计送达时间。"""
    print(f"[BACKEND] 查询物流 tracking_no={tracking_no}", flush=True)
    record = LOGISTICS_DATA.get(tracking_no)
    if not record:
        return {"found": False, "tracking_no": tracking_no, "message": f"没查到物流单号 {tracking_no}"}
    return {"found": True, **record}


@tool
def query_product_inventory(product_name: str) -> dict[str, Any]:
    """根据商品名称查询当前库存数量。"""
    print(f"[BACKEND] 查询库存 product_name={product_name}", flush=True)
    normalized = product_name.strip().lower()
    for name, stock in INVENTORY_DATA.items():
        if normalized == name.lower() or normalized in name.lower() or name.lower() in normalized:
            return {"found": True, "product_name": name, "stock": stock}
    return {"found": False, "product_name": product_name, "message": f"没查到商品 {product_name} 的库存"}


@tool
def query_refund_status(order_id: str) -> dict[str, Any]:
    """根据订单号查询退款状态和预计到账时间。必须提供完整订单号。"""
    print(f"[BACKEND] 查询退款 order_id={order_id}", flush=True)
    record = REFUND_DATA.get(order_id)
    if not record:
        return {"found": False, "order_id": order_id, "message": f"没查到订单 {order_id} 的退款记录"}
    return {"found": True, **record}


@tool
def create_after_sales_ticket(product_name: str, issue_summary: str, phone_number: str) -> dict[str, Any]:
    """根据产品名称、故障描述和手机号创建售后工单。三个字段都必须完整提供。"""
    print(
        f"[BACKEND] 创建售后工单 product_name={product_name} phone_number={phone_number}",
        flush=True,
    )
    ticket_no = _next_ticket_no()
    record = {
        "ticket_no": ticket_no,
        "product_name": product_name,
        "issue_summary": issue_summary,
        "phone_number": phone_number,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "status": "已创建",
    }
    CREATED_TICKETS.append(record)
    return {"created": True, **record}


def build_tools() -> list[BaseTool]:
    return [
        query_order_status,
        query_logistics_trace,
        query_product_inventory,
        query_refund_status,
        create_after_sales_ticket,
    ]


RAW_KNOWLEDGE = [
    Document(
        page_content=(
            "售后工单创建规则：用户反馈产品故障时，需要先收集产品名称、故障描述和手机号。"
            "信息齐全后可以创建售后工单，售后专员会在 24 小时内联系用户。"
        ),
        metadata={"keywords": ["工单", "售后", "故障", "手机号", "联系"]},
    ),
    Document(
        page_content=(
            "物流查询规则：只有在拿到订单号或物流单号后才能查询物流。"
            "如果订单查询结果里有物流单号，可以在用户追问“到哪了”“好啊”时继续查询物流轨迹。"
        ),
        metadata={"keywords": ["物流", "快递", "发货", "到哪", "订单"]},
    ),
    Document(
        page_content=(
            "退款规则：退款进度必须通过订单号查询。已审核通过的退款通常 1-3 个工作日内原路退回。"
            "如果没有查到退款记录，需要如实告知用户没查到。"
        ),
        metadata={"keywords": ["退款", "到账", "退钱", "订单"]},
    ),
    Document(
        page_content=(
            "库存规则：商品库存必须通过库存工具查询，不能根据经验猜测。"
            "库存为 0 时应明确告知暂时无货，可以建议用户后续关注补货。"
        ),
        metadata={"keywords": ["库存", "有货", "现货", "买", "商品"]},
    ),
]

TEXT_SPLITTER = RecursiveCharacterTextSplitter(chunk_size=180, chunk_overlap=20)
KNOWLEDGE_DOCS = TEXT_SPLITTER.split_documents(RAW_KNOWLEDGE)


def retrieve_policy_context(query: str, top_k: int = 3) -> str:
    query = query.strip().lower()
    if not query:
        return "暂无相关知识库片段。"

    scored_docs: list[tuple[int, Document]] = []
    for doc in KNOWLEDGE_DOCS:
        keywords = [str(keyword).lower() for keyword in doc.metadata.get("keywords", [])]
        score = sum(2 for keyword in keywords if keyword and keyword in query)
        if score:
            scored_docs.append((score, doc))

    if not scored_docs:
        return "暂无相关知识库片段。"

    scored_docs.sort(key=lambda item: item[0], reverse=True)
    snippets = [f"- {doc.page_content}" for _, doc in scored_docs[:top_k]]
    return "\n".join(snippets)


def build_rag_chain() -> RunnableLambda:
    return RunnableLambda(lambda inputs: retrieve_policy_context(str(inputs.get("input", ""))))


def build_llm() -> ChatOpenAI:
    load_dotenv(override=False)

    api_key = os.getenv("DASHSCOPE_API_KEY", "").strip()
    base_url = os.getenv(
        "DASHSCOPE_BASE_URL",
        "https://dashscope.aliyuncs.com/compatible-mode/v1",
    ).strip()
    model = os.getenv("DASHSCOPE_MODEL", "qwen-plus").strip()
    temperature = float(os.getenv("DASHSCOPE_TEMPERATURE", "0.3"))
    timeout = float(os.getenv("DASHSCOPE_TIMEOUT", "60"))
    max_retries = int(os.getenv("DASHSCOPE_MAX_RETRIES", "1"))

    if not api_key or api_key.startswith("${") or "请在这里填写" in api_key:
        raise RuntimeError("请先设置系统环境变量 DASHSCOPE_API_KEY，再运行程序。")

    return ChatOpenAI(
        api_key=api_key,
        base_url=base_url,
        model=model,
        temperature=temperature,
        streaming=True,
        timeout=timeout,
        max_retries=max_retries,
    )


def build_agent_prompt() -> ChatPromptTemplate:
    create_agent_note = (
        "当前 LangChain 环境支持 create_agent。"
        if langchain_create_agent is not None
        else "当前项目安装的是 LangChain 0.3.x，未暴露 create_agent；本程序使用官方工具调用协议 bind_tools/tool_calls 实现等价 Agent 循环。"
    )
    return ChatPromptTemplate.from_messages(
        [
            (
                "system",
                (
                    "你是 AI 售后服务 2.0，一名专业、温柔、可靠的电商售后客服智能体。"
                    "你必须严格遵守以下规则：\n"
                    "1. 涉及订单、物流、库存、退款、售后工单时，必须调用对应工具查询或创建，严禁凭空编造。\n"
                    "2. 用户没有提供工具所需参数时，先自然反问补充信息，一次只问最关键的一项。\n"
                    "3. 工具返回没查到时，必须如实说明没查到，不要脑补。\n"
                    "4. 结合多轮历史和当前会话状态处理省略表达，例如用户刚查完订单又说“好啊”，可以用最近物流单号查物流。\n"
                    "5. 创建售后工单前必须具备产品名称、故障描述、手机号；缺少任何一项都先追问。\n"
                    "6. 终端给用户看的回复保持原始信息，不要主动脱敏；日志脱敏由审计中间件处理。\n"
                    "7. 回复要简洁、口语化、有同理心。\n\n"
                    f"Agent 构建说明：{create_agent_note}\n\n"
                    "可参考的本地售后知识库片段（RAG）：\n{rag_context}\n\n"
                    "当前会话状态：\n{session_state}"
                ),
            ),
            MessagesPlaceholder(variable_name="history"),
            ("human", "{input}"),
        ]
    )


def build_ticket_parser() -> PydanticOutputParser:
    return PydanticOutputParser(pydantic_object=WorkOrder)


def build_session_archive_parser() -> PydanticOutputParser:
    return PydanticOutputParser(pydantic_object=SessionArchive)


def messages_to_transcript(messages: list[BaseMessage]) -> str:
    role_names = {
        "human": "用户",
        "ai": "AI客服",
        "system": "系统",
        "tool": "工具",
    }
    lines: list[str] = []
    for message in messages:
        role = role_names.get(message.type, message.type)
        lines.append(f"{role}: {message.content}")
    return "\n".join(lines)


def _message_chunk_to_text(chunk: Any) -> str:
    content = getattr(chunk, "content", chunk)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        pieces: list[str] = []
        for item in content:
            if isinstance(item, str):
                pieces.append(item)
            elif isinstance(item, dict):
                pieces.append(str(item.get("text", "")))
        return "".join(pieces)
    return str(content) if content is not None else ""


def _as_json_text(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


def _session_id_from_config(config: RunnableConfig | None) -> str:
    configurable = (config or {}).get("configurable", {})
    return str(configurable.get("session_id", SESSION_ID))


class CustomerServiceAgentRuntime:
    """客服运行时。"""
    def __init__(
        self,
        llm: ChatOpenAI,
        logger: AuditLogger,
        rate_limiter: WorkOrderRateLimiter,
    ) -> None:
        self.llm = llm
        self.logger = logger
        self.tools = build_tools()
        self.tool_map = {tool_obj.name: tool_obj for tool_obj in self.tools}
        self.tool_llm = llm.bind_tools(self.tools)
        self.prompt = build_agent_prompt()
        self.rag_chain = build_rag_chain()
        self.rate_limit_middleware = WorkOrderRateLimitMiddleware(logger, rate_limiter)
        self.session_states: dict[str, SessionState] = defaultdict(SessionState)

    def as_runnable(self) -> RunnableLambda:
        return RunnableLambda(self.run_turn)

    def run_turn(self, inputs: dict[str, Any], config: RunnableConfig | None = None) -> str:
        session_id = _session_id_from_config(config)
        user_input = str(inputs.get("input", "")).strip()
        history = inputs.get("history", [])
        self.logger.write("USER", user_input)

        rag_context = self.rag_chain.invoke({"input": user_input})
        session_state = self.session_states[session_id].to_prompt_text()
        messages = self.prompt.invoke(
            {
                "input": user_input,
                "history": history,
                "rag_context": rag_context,
                "session_state": session_state,
            }
        ).to_messages()

        messages, direct_response = self._resolve_tool_calls(messages, session_id)
        if direct_response:
            print(f"AI 客服: [⚠️ {direct_response}]", flush=True)
            self.logger.write("AI", direct_response)
            return direct_response

        final_text = self._stream_final_response(messages)
        self.logger.write("AI", final_text)
        return final_text

    def stream_turn(self, user_input: str, history: list[BaseMessage], session_id: str) -> Iterator[dict[str, Any]]:
        'Run one web chat turn and expose model output as stream events.'
        user_input = user_input.strip()
        self.logger.write('USER', user_input)
        messages = self.prompt.invoke(
            {
                'input': user_input,
                'history': history,
                'rag_context': self.rag_chain.invoke({'input': user_input}),
                'session_state': self.session_states[session_id].to_prompt_text(),
            }
        ).to_messages()

        messages, direct_response = self._resolve_tool_calls(messages, session_id)
        if direct_response:
            self.logger.write('AI', direct_response)
            yield {'event': 'delta', 'data': {'content': direct_response}}
            yield {'event': 'done', 'data': {'content': direct_response}}
            return

        chunks: list[str] = []
        try:
            for chunk in self.llm.stream(messages):
                text = _message_chunk_to_text(chunk)
                if not text:
                    continue
                chunks.append(text)
                yield {'event': 'delta', 'data': {'content': text}}
        except Exception as exc:
            self.logger.write('MODEL_STREAM_ERROR', f'{type(exc).__name__}: {exc}')
            fallback = self._tool_result_fallback(messages)
            if not fallback:
                raise
            recovered_text = f'\n\n{fallback}' if chunks else fallback
            chunks.append(recovered_text)
            yield {'event': 'delta', 'data': {'content': recovered_text}}

        final_text = ''.join(chunks).strip()
        if not final_text:
            final_text = '我已经记录了您的问题，请问还需要我继续帮您处理什么吗？'
            yield {'event': 'delta', 'data': {'content': final_text}}
        self.logger.write('AI', final_text)
        yield {'event': 'done', 'data': {'content': final_text}}

    def _resolve_tool_calls(
        self,
        messages: list[BaseMessage],
        session_id: str,
        max_rounds: int = 4,
    ) -> tuple[list[BaseMessage], str | None]:
        for _ in range(max_rounds):
            ai_message = self.tool_llm.invoke(messages)
            tool_calls = self._extract_tool_calls(ai_message)
            if not tool_calls:
                return messages, None

            messages.append(ai_message)
            for tool_call in tool_calls:
                tool_name = str(tool_call.get("name", ""))
                args = self._normalize_tool_args(tool_call.get("args", {}))
                tool_call_id = str(tool_call.get("id") or f"call_{uuid.uuid4().hex}")
                tool_obj = self.tool_map.get(tool_name)

                if tool_obj is None:
                    result = {"error": f"未知工具：{tool_name}"}
                else:
                    self._emit_tool_progress(tool_name)
                    result = self.rate_limit_middleware.invoke(tool_obj, args, session_id)
                    self._update_session_state(session_id, tool_name, args, result)

                if result.get("rate_limited"):
                    return messages, RATE_LIMIT_MESSAGE

                messages.append(
                    ToolMessage(
                        content=_as_json_text(result),
                        tool_call_id=tool_call_id,
                        name=tool_name,
                    )
                )

        messages.append(
            AIMessage(content="后台工具调用轮次过多，请向用户说明稍后再试，并避免继续调用工具。")
        )
        return messages, None

    @staticmethod
    def _extract_tool_calls(message: AIMessage) -> list[dict[str, Any]]:
        tool_calls = getattr(message, "tool_calls", None) or []
        return [dict(tool_call) for tool_call in tool_calls]

    @staticmethod
    def _normalize_tool_args(args: Any) -> dict[str, Any]:
        if isinstance(args, dict):
            return args
        if isinstance(args, str):
            try:
                parsed = json.loads(args)
                return parsed if isinstance(parsed, dict) else {"input": parsed}
            except json.JSONDecodeError:
                return {"input": args}
        return {"input": args}

    @staticmethod
    def _emit_tool_progress(tool_name: str) -> None:
        hint = TOOL_PROGRESS_HINTS.get(tool_name, "[正在查询后台系统...]")
        print(f"AI 客服: {hint}", flush=True)

    def _update_session_state(
        self,
        session_id: str,
        tool_name: str,
        args: dict[str, Any],
        result: dict[str, Any],
    ) -> None:
        state = self.session_states[session_id]
        if args.get("order_id"):
            state.last_order_id = str(args["order_id"])
        if args.get("tracking_no"):
            state.last_tracking_no = str(args["tracking_no"])
        if args.get("product_name"):
            state.last_product_name = str(args["product_name"])
        if args.get("phone_number"):
            state.last_phone_number = str(args["phone_number"])

        if result.get("order_id"):
            state.last_order_id = str(result["order_id"])
        if result.get("tracking_no") and result["tracking_no"] != "未生成":
            state.last_tracking_no = str(result["tracking_no"])
        if result.get("product_name"):
            state.last_product_name = str(result["product_name"])
        if result.get("phone_number"):
            state.last_phone_number = str(result["phone_number"])
        if result.get("ticket_no") and result["ticket_no"] not in state.created_ticket_ids:
            state.created_ticket_ids.append(str(result["ticket_no"]))

    @staticmethod
    def _tool_result_fallback(messages: list[BaseMessage]) -> str:
        """Build a user-facing Markdown reply when final model streaming fails."""
        tool_message = next(
            (message for message in reversed(messages) if isinstance(message, ToolMessage)),
            None,
        )
        if tool_message is None:
            return ""

        try:
            result = json.loads(str(tool_message.content))
        except (TypeError, json.JSONDecodeError):
            return ""
        if not isinstance(result, dict):
            return ""

        if result.get("rate_limited"):
            return str(result.get("message", RATE_LIMIT_MESSAGE))
        if result.get("error"):
            return f"后台查询遇到问题：{result['error']}"
        if result.get("found") is False:
            return str(result.get("message", "暂时没有查到相关记录。"))

        tool_name = str(getattr(tool_message, "name", ""))
        if tool_name == "query_order_status":
            return (
                "### 订单查询结果\n\n"
                f"- **订单号**：`{result.get('order_id', '未知')}`\n"
                f"- **商品**：{result.get('product_name', '未知')}\n"
                f"- **发货状态**：{result.get('shipping_status', '未知')}\n"
                f"- **发货时间**：{result.get('shipped_at', '未知')}\n"
                f"- **物流单号**：`{result.get('tracking_no', '未生成')}`"
            )
        if tool_name == "query_logistics_trace":
            return (
                "### 物流查询结果\n\n"
                f"- **物流单号**：`{result.get('tracking_no', '未知')}`\n"
                f"- **承运公司**：{result.get('carrier', '未知')}\n"
                f"- **当前位置**：{result.get('current_location', '未知')}\n"
                f"- **最新更新**：{result.get('latest_time', '未知')}\n"
                f"- **预计送达**：{result.get('eta', '未知')}"
            )
        if tool_name == "query_product_inventory":
            stock = result.get("stock", 0)
            stock_status = "有货" if isinstance(stock, int) and stock > 0 else "暂时无货"
            return (
                "### 库存查询结果\n\n"
                f"- **商品**：{result.get('product_name', '未知')}\n"
                f"- **库存状态**：{stock_status}\n"
                f"- **当前库存**：**{stock} 件**"
            )
        if tool_name == "query_refund_status":
            return (
                "### 退款查询结果\n\n"
                f"- **订单号**：`{result.get('order_id', '未知')}`\n"
                f"- **退款状态**：{result.get('refund_status', '未知')}\n"
                f"- **预计到账**：{result.get('estimated_arrival', '未知')}"
            )
        if tool_name == "create_after_sales_ticket" and result.get("created"):
            return (
                "### 售后工单已创建\n\n"
                f"- **工单号**：`{result.get('ticket_no', '未知')}`\n"
                f"- **商品**：{result.get('product_name', '未知')}\n"
                f"- **问题描述**：{result.get('issue_summary', '未提供')}\n"
                f"- **状态**：{result.get('status', '已创建')}"
            )
        return "后台操作已经完成，请稍后在查询记录中确认结果。"

    def _stream_final_response(self, messages: list[BaseMessage]) -> str:
        print("AI 客服: ", end="", flush=True)
        chunks: list[str] = []
        try:
            for chunk in self.llm.stream(messages):
                text = _message_chunk_to_text(chunk)
                if not text:
                    continue
                print(text, end="", flush=True)
                chunks.append(text)
        except Exception as exc:
            self.logger.write("MODEL_STREAM_ERROR", f"{type(exc).__name__}: {exc}")
            fallback = self._tool_result_fallback(messages)
            if not fallback:
                raise
            recovered_text = f"\n\n{fallback}" if chunks else fallback
            print(recovered_text, end="", flush=True)
            chunks.append(recovered_text)
        print()
        final_text = "".join(chunks).strip()
        if final_text:
            return final_text

        fallback = "我已经记录了您的问题，请问还需要我继续帮您处理什么吗？"
        print(fallback)
        return fallback

    def export_session_archive(self, session_id: str, history: list[BaseMessage]) -> Path | None:
        if os.getenv("EXPORT_SESSION_ARCHIVE", "1").strip().lower() in {"0", "false", "no"}:
            return None

        parser = build_session_archive_parser()
        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    (
                        "你是客服会话归档助手。请把完整对话整理成结构化归档 JSON。"
                        "只输出 JSON，不要输出 Markdown 代码块或解释。\n{format_instructions}"
                    ),
                ),
                ("human", "完整对话如下：\n{transcript}"),
            ]
        )
        chain = prompt | self.llm | StrOutputParser()
        transcript = messages_to_transcript(history)
        raw_output = chain.invoke(
            {
                "transcript": transcript,
                "format_instructions": parser.get_format_instructions(),
            }
        )
        try:
            archive = parser.parse(raw_output)
        except OutputParserException as exc:
            self.logger.write("ARCHIVE_ERROR", f"结构化归档解析失败：{exc}")
            return None

        output_dir = DEFAULT_OUTPUT_DIR
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / f"session_archive_{session_id}.json"
        output_path.write_text(
            json.dumps(archive.model_dump(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        self.logger.write("ARCHIVE", f"结构化归档已保存到 {output_path}")
        return output_path


HISTORY_STORE: dict[str, InMemoryChatMessageHistory] = {}


def get_session_history(session_id: str) -> InMemoryChatMessageHistory:
    if session_id not in HISTORY_STORE:
        HISTORY_STORE[session_id] = InMemoryChatMessageHistory()
    return HISTORY_STORE[session_id]


def build_customer_service_app(runtime: CustomerServiceAgentRuntime) -> RunnableWithMessageHistory:
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*RunnableWithMessageHistory.*")
        return RunnableWithMessageHistory(
            runtime.as_runnable(),
            get_session_history,
            input_messages_key="input",
            history_messages_key="history",
        )


def is_end_input(user_input: str) -> bool:
    return user_input.strip().lower() in END_WORDS


def main() -> None:
    try:
        llm = build_llm()
    except Exception as exc:
        print(f"配置错误：{exc}")
        return

    logger = AuditLogger()
    rate_limiter = WorkOrderRateLimiter(max_calls=2, window_seconds=60)
    runtime = CustomerServiceAgentRuntime(llm, logger, rate_limiter)
    app = build_customer_service_app(runtime)
    session_id = SESSION_ID

    print("================ 欢迎进入 AI 售后服务 2.0 ================")
    greeting = "您好，我是售后小助手，请问有什么可以帮您？"
    print(f"AI 客服: {greeting}")
    logger.write("AI", greeting)
    get_session_history(session_id).add_ai_message(greeting)

    while True:
        try:
            user_input = input("用户输入: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            user_input = "结束"

        if not user_input:
            print("AI 客服: 我还在这里，您可以继续描述问题，或输入“结束”。")
            continue

        if is_end_input(user_input):
            logger.write("USER", user_input)
            history = get_session_history(session_id)
            try:
                runtime.export_session_archive(session_id, history.messages)
            except Exception as exc:
                logger.write("ARCHIVE_ERROR", f"结构化归档生成失败：{exc}")
            farewell = "感谢使用，本次会话已存档"
            logger.write("AI", farewell)
            print("================ 感谢使用，本次会话已存档 ================")
            break

        try:
            app.invoke(
                {"input": user_input},
                config={"configurable": {"session_id": session_id}},
            )
        except Exception as exc:
            logger.write("ERROR", f"模型或工具调用失败：{exc}")
            print(f"系统提示：模型或工具调用失败，请检查 API Key、模型名或网络连接。错误信息：{exc}")
            return


if __name__ == "__main__":
    main()
