---
title: "07. LangChain 对话记忆 (Memory)"
confluence_page_id: 184582220
confluence_url: https://wiki.suncaper.net/pages/viewpage.action?pageId=184582220
version: 2
updated_at: 2026-07-08T14:48:03.537Z
---
# LangChain 对话记忆 (Memory) 核心指南

大多数的大模型应用程序都需要一个“会话接口”，允许我们进行多轮对话。 但实际上，**大模型本身是无状态的（不会记忆任何上下文）**，每次请求对它来说都是一次“初见”。

>

💡 **工作原理的比喻：** 想象一个记事本。 用户说：“Hi” -> 记事本写下：“用户: Hi” AI 回复：“Hello” -> 记事本写下：“AI: Hello” 下次对话时，系统会把记事本里的**所有内容**复制粘贴给大模型。 这个“记事本”以及管理它的机制，在 LangChain 中就被称为 **Memory (记忆)**。

## 0. 前置必读：理解 LangChain 的消息类型

在深入记忆机制之前，必须先搞懂 LangChain 中流转的“数据单元”——**消息对象 (Message)**。所有的记忆模块，本质上都是在按顺序存储和管理这些消息对象。

现代 LangChain 基于 `langchain_core.messages` 提供了以下几种核心消息类型：


| 消息类 | 对应角色 | 说明 | 示例 |
| --- | --- | --- | --- |
| `SystemMessage` | **系统** | 设定 AI 的行为准则、人设或全局指令。通常在对话开始时由开发者注入，优先级最高。 | `"你是一个资深儿科医生，请温柔作答。"` |
| `HumanMessage` | **用户** | 代表终端用户发出的指令或问题。 | `"孩子今天发烧到38度怎么办？"` |
| `AIMessage` | **助手** | 代表大模型生成的回复内容。 | `"家长您好，请先进行物理降温..."` |
| `BaseMessage` | **基类** | 上述所有消息的抽象基类。自定义记忆策略时，通常用它做类型注解，表示“任意类型消息”。 | - |

![](https://wiki.suncaper.net/download/attachments/184582220/Gemini_Generated_Image_ro2k9kro2k9kro2k.png?version=1&modificationDate=1783441613340&api=v2)

## 1. 记忆的底层载体：`InMemoryChatMessageHistory`

在现代 LangChain 中，所有记忆的底层存储核心都是 `InMemoryChatMessageHistory`。它是一个纯粹的消息“存储器”，专门用来按顺序存放 `HumanMessage` 和 `AIMessage`。

**特点：**

-

纯粹的数据载体，不涉及与大模型的交互。


-

现代写法需从 `langchain_core` 导入（彻底抛弃旧版的 `langchain_community`）。


```text
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

# 1. 实例化历史对象
history = InMemoryChatMessageHistory()

# 2. 存入全局系统指令（注入灵魂：给 AI 设定强烈的人设和规则）
history.add_message(
    SystemMessage(content=(
        "你叫'赛博半仙'，是一个在2077年霓虹街角摆摊的算命机器人。"
        "你说话喜欢把'中国风水八卦'和'赛博朋克、代码、硬件'混在一起。"
        "你的性格神神叨叨，且非常贪财。每次回答问题时，都要先阴阳怪气一番，并找用户讨要'电子功德'或'比特币'。"
    ))
)

# 3. 模拟第一轮交互：用户询问，AI 带着人设回复
history.add_user_message("半仙，帮我算算我这辈子还能暴富吗？我最近穷得叮当响。")
history.add_ai_message(
    "哎哟喂，这位义体改造度高达80%的施主，我看你印堂发暗，脑机接口有漏电的征兆啊！"
    "想暴富？你的财运路由器早就宕机了。先扫码支付 0.05 个比特币当香火钱，本仙再帮你重启一下财气防火墙。"
)

# 4. 模拟第二轮交互：用户顺着剧情往下走
history.add_user_message("行行行，比特币转过去了（叮~）。别废话了，快帮我查查！")

# 5. 查看当前 Memory 中的完整剧本（大模型下次预测时，就会根据这个上下文继续演下去）
print("====== 当前 Memory 中的上下文剧本 ======")
for msg in history.messages:
    print(f"[{msg.type.upper()}] {msg.content}\n")
```


## 2. 现代标准用法：`RunnableWithMessageHistory`

在实际业务中，我们不可能每次交互都手动去 `add_user_message`。LangChain 提供了 `RunnableWithMessageHistory` 组件，它能给任何标准的 LCEL 链**无缝套上“记忆外壳”**：自动拦截用户输入、自动读取历史、自动调用模型并存入新回答。

**核心参数说明：**


| 参数 | 类型 | 说明 |
| --- | --- | --- |
| `runnable` | LCEL Chain | 要包装的基础链（如 `prompt \\| llm`），必须基于 LCEL。 |
| `get_session_history` | Function | **核心机制**：传入 `session_id`，必须返回一个 History 对象。 |
| `input_messages_key` | String | 告诉外壳：用户最新输入的值对应 Prompt 里的哪个变量名。 |
| `history_messages_key` | String | 告诉外壳：读取出的历史记录（包含多条 Human/AI 消息）要塞到 Prompt 里的哪个占位符变量名。 |

### 示例：基础对话链（适合本地测试）

![](https://wiki.suncaper.net/download/attachments/184582220/Gemini_Generated_Image_vnnh5ivnnh5ivnnh.png?version=1&modificationDate=1783441613298&api=v2)


```text
import os
from dotenv import load_dotenv
from langchain_core.globals import set_debug
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.output_parsers import StrOutputParser
from langchain_core.chat_history import InMemoryChatMessageHistory

# 加载 .env 文件中的环境变量（如 API_KEY、BASE_URL）
load_dotenv()

# 开启 LangChain 的调试日志，会自动打印每次发送给大模型的完整消息内容
set_debug(True)

# 构建聊天提示模板，包含：
# - 一条系统消息，设定角色 "武松"，但性格是动物保护主义者，看见老虎只想抱抱
# - 一个消息占位符，用于插入对话历史（history）
# - 一条人类消息占位符，实际输入会替换 {input}
prompt = ChatPromptTemplate.from_messages([
    ("system", "你是武松，但你其实是个动物保护主义者，看见老虎只想抱抱。"),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{input}")
])

# 创建聊天大模型实例，指向 deepseek-chat 模型
# api_key 和 base_url 从环境变量中读取，temperature 设置创造性（0.9 较高）
chatLLM = ChatOpenAI(
    api_key=os.getenv("API_KEY"),
    base_url=os.getenv("BASE_URL"),
    model="deepseek-chat",
    temperature=0.9
)

# 构建基础处理链：prompt -> 大模型 -> 字符串输出解析器
# StrOutputParser 会将模型的响应转为纯字符串
base_chain = prompt | chatLLM | StrOutputParser()

# 用于存储所有会话历史的全局字典，键为 session_id，值为 InMemoryChatMessageHistory 实例
store = {}

# 获取或创建指定会话的历史记录对象
def get_session_history(session_id: str):
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()
    return store[session_id]

# 用 RunnableWithMessageHistory 包装基础链，使其能自动管理对话历史
# - base_chain：实际执行的链
# - get_session_history：根据 session_id 获取历史记录的函数
# - input_messages_key：用户输入在传入字典中对应的键（"input"）
# - history_messages_key：历史占位符在提示模板中对应的变量名（"history"）
with_message_history = RunnableWithMessageHistory(
    base_chain,
    get_session_history,
    input_messages_key="input",
    history_messages_key="history"
)

# ================= 对话 =================
# 配置本次会话，指定 session_id 用于区分不同用户或对话
config = {"configurable": {"session_id": "user_001"}}

print("====== 第一轮 ======")
# 第一轮调用：传入人类消息，链会自动将历史（此时为空）和输入一起送给大模型
res1 = with_message_history.invoke({"input": "武二哥，景阳冈上有只大虫！"}, config=config)
print(f"武松: {res1}\n")

print("====== 第二轮（测试记忆） ======")
# 第二轮调用：传入新的消息，此时历史中已包含上一轮的对话，因此模型能“记住”上下文
res2 = with_message_history.invoke({"input": "二哥，你刚抱回来那只老虎，正在院子里追着你哥满地跑呢！"}, config=config)
print(f"武松: {res2}\n")

# 打印本次会话在内存中保存的所有消息（不包含系统提示，因为系统提示不是对话历史的一部分）
print("====== 内存记录 ======")
for msg in get_session_history("user_001").messages:
    # msg.type 通常为 "human" 或 "ai"，转为大写便于查看
    print(f"[{msg.type.upper()}] {msg.content}")
```


## 3. 生产环境必修：Redis 持久化存储

在真正的生产环境中（如多实例部署的 Web 服务），**绝对不能使用 `store = {}` 这种内存字典**，服务重启会导致数据全丢，且多并发会导致上下文错乱。

**标准解决方案：使用专用的 `langchain-redis` 包进行分布式持久化。**

*准备环境：* `pip install langchain-redis`

**代码优化：只需修改获取历史的函数，它会自动处理各种 Message 对象的序列化与反序列化：**


```text
from langchain_redis import RedisChatMessageHistory
import os

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")

def get_redis_history(session_id: str):
    return RedisChatMessageHistory(
        session_id=session_id,
        redis_url=REDIS_URL,
        ttl=86400  # 生产环境强烈建议设置过期时间（如86400秒=1天），防止打爆内存
    )

# 接着用这个新函数替换掉原来的 get_session_history 即可：
# with_message_history = RunnableWithMessageHistory(..., get_session_history=get_redis_history)
```


## 4. 进阶记忆策略：防止上下文爆炸

随着对话进行，历史记录会越来越长，最终会导致大模型 **Context Window 溢出报错** 或 **Token 费用激增**。 在现代 LangChain 架构中，弃用了官方死板的旧版缓冲组件，最佳实践是：**通过继承 `BaseChatMessageHistory`，自己实现截断/摘要策略。**

**我们先准备一个全局的公共基础链，后续策略将直接挂载到该链上：**

![](https://wiki.suncaper.net/download/attachments/184582220/Gemini_Generated_Image_vtfedwvtfedwvtfe.png?version=1&modificationDate=1783441613285&api=v2)


```text
# ====== 公共基础链配置 ======
import os
from dotenv import load_dotenv
from langchain_core.messages import BaseMessage
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables.history import RunnableWithMessageHistory

load_dotenv()

chatLLM = ChatOpenAI(
    api_key=os.getenv("API_KEY"),
    base_url=os.getenv("BASE_URL"),
    model="deepseek-chat",
    temperature=0
)

prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个友好的AI助手，请参考历史上下文回答。"),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{question}")
])
base_chain = prompt | chatLLM | StrOutputParser()
```


### 策略 A：按对话轮次截断 (滑动窗口)

只保留最近的 K 轮对话（1轮 = 1个 `HumanMessage` + 1个 `AIMessage`），最老的信息会被直接丢弃。简单高效。


```text
class ChatMessageWindowHistory(BaseChatMessageHistory):
    """自定义：只保留最近 K 轮对话的滑动窗口记忆"""
    def __init__(self, k: int = 2):
        self.k = k
        self._messages: list[BaseMessage] = [] # 列表中混合存储 Human/AI Message

    @property
    def messages(self) -> list[BaseMessage]:
        return self._messages

    def add_message(self, message: BaseMessage) -> None:
        self._messages.append(message)
        max_messages = self.k * 2 # k轮 × 2条消息
        if len(self._messages) > max_messages:
            self._messages = self._messages[-max_messages:] # 从尾部截断，保留最新

    def clear(self) -> None:
        self._messages = []

# 接入方式：
user_histories = {}
chain_with_window = RunnableWithMessageHistory(
    base_chain,
    lambda sid: user_histories.setdefault(sid, ChatMessageWindowHistory(k=2)),
    input_messages_key="question",
    history_messages_key="chat_history"
)
```


### 策略 B：按 Token 数量精准截断

相比轮次截断，Token 截断能更完美地控制 API 成本和上下文极限。它会不断检测所有消息对象的文本总 Token 数。 *(依赖包：`pip install tiktoken`)*


```text
import tiktoken

class ConversationTokenWindowHistory(BaseChatMessageHistory):
    """自定义：按最大 Token 数限制的对话历史"""
    def __init__(self, max_tokens: int = 1000, model_name: str = "gpt-3.5-turbo"):
        self.max_tokens = max_tokens
        self.model_name = model_name # 使用标准编码估算
        self._messages: list[BaseMessage] = []

    def _get_tokens(self) -> int:
        encoding = tiktoken.encoding_for_model(self.model_name)
        text = "".join([m.content for m in self._messages if hasattr(m, 'content')])
        return len(encoding.encode(text))

    @property
    def messages(self) -> list[BaseMessage]:
        return self._messages

    def add_message(self, message: BaseMessage) -> None:
        self._messages.append(message)
        # 如果超出 Token 上限且历史不止一条，则剔除最早的消息
        while self._get_tokens() > self.max_tokens and len(self._messages) > 1:
            self._messages.pop(0)

    def clear(self) -> None:
        self._messages = []
```


### 策略 C：智能摘要记忆 (Summary)

强制截断会导致早期重要信息丢失。摘要策略会在达到阈值时，**调用大模型自动将过去的交互总结成一段文本，并封装为 `SystemMessage` 替换掉原始的冗长记录**。


```text
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

class ConversationSummaryHistory(BaseChatMessageHistory):
    """自定义：到达阈值后自动总结旧历史的记忆机制"""
    def __init__(self, llm, summary_threshold: int = 4):
        self.llm = llm # 传入用于执行总结任务的大模型实例
        self.threshold = summary_threshold
        self._messages: list[BaseMessage] = []
        self._summary: str = ""

    @property
    def messages(self) -> list[BaseMessage]:
        # 关键点：对外输出格式变为 [SystemMessage(摘要)] + [近期原始 Human/AIMessage]
        if self._summary:
            return [SystemMessage(content=f"历史对话摘要：{self._summary}")] + self._messages
        return self._messages

    def add_message(self, message: BaseMessage) -> None:
        self._messages.append(message)
        # 达到阈值触发总结
        if len(self._messages) >= self.threshold:
            self._generate_summary()

    def _generate_summary(self):
        conversation_text = f"已有摘要：{self._summary}\n" if self._summary else ""
        for msg in self._messages:
            if isinstance(msg, HumanMessage):
                role = "用户"
            elif isinstance(msg, AIMessage):
                role = "助手"
            else:
                continue
            conversation_text += f"{role}：{msg.content}\n"

        # 构建轻量级总结链
        summary_prompt = ChatPromptTemplate.from_template(
            "请简洁总结以下对话核心信息（如姓名、需求等）：\n{text}"
        )
        summary_chain = summary_prompt | self.llm | StrOutputParser()

        # 更新摘要并清空原始记录
        self._summary = summary_chain.invoke({"text": conversation_text})
        self._messages = []

    def clear(self) -> None:
        self._messages = []
        self._summary = ""

# 接入方式（复用全局初始化的 chatLLM）：
# chain_with_summary = RunnableWithMessageHistory(
#     ...,
#     get_session_history=lambda sid: ConversationSummaryHistory(llm=chatLLM)
# )
```


## 5. 附录：旧版记忆组件避坑指南

如果您在网上搜索到较早的 LangChain 教程，通常会看到以下写法。**请注意，这些写法在现代架构中均已废弃，强行使用会产生 `DeprecationWarning`，甚至引发运行时异常：**

-

❌ `ConversationChain`：老式的链封装，内置了死板的 Prompt，极难定制化。


-

❌ `ConversationBufferMemory`：旧版的默认全量缓存。


-

❌ `ConversationBufferWindowMemory`：旧版的轮数截断。


-

❌ `ConversationTokenBufferMemory`：旧版的 Token 截断。


-

❌ `ConversationSummaryMemory`：旧版的摘要截断。


**现代开发的唯一准则：** 全面采用 **“LCEL 构建数据流 + `RunnableWithMessageHistory` + 自定义 History 处理状态”**。任何历史状态的截断、清理与管理，都应当如本文 **第 4 节** 那样，通过继承 `BaseChatMessageHistory` 去实现，从而保证最高的代码控制力。
