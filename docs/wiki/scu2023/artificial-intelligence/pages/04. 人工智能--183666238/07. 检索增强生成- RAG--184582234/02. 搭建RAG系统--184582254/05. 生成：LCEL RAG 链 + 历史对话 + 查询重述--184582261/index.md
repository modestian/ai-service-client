---
title: "05. 生成：LCEL RAG 链 + 历史对话 + 查询重述"
confluence_page_id: 184582261
confluence_url: https://wiki.suncaper.net/pages/viewpage.action?pageId=184582261
version: 1
updated_at: 2026-07-07T16:26:58.205Z
---
前面 2.3 把 chunk 灌进 OpenSearch、2.4 拿到了能返回相关 chunk 的检索器。这一节把最后一环——**生成**——补上，让整个 RAG 系统真正能"给出答案"。

会分三步递进：

-

**最简 RAG 链**——把 `retriever → prompt → llm → parser` 用 LCEL 串起来，跑通单轮问答；


-

**加历史对话**——支持多轮上下文，让模型能记住之前聊过什么；


-

**加查询重述**——用户在多轮对话里的省略、指代、口语化提问，用 LLM 重写成完整的检索查询。


三步各自解决一个问题，加完就是一个能用的对话式 RAG 系统。

### 2.5.1 LCEL 是什么，为什么用它

先花两分钟对齐"LCEL 是什么"。**LCEL（LangChain Expression Language）** 是 LangChain 里用管道符 `|` 把多个组件串起来的声明式语法：


```text
chain = prompt | llm | parser
result = chain.invoke({"query": "..."})
```


每个 `|` 左边的输出作为右边的输入，一路流下来得到最终结果。用它构建 RAG 主链路有几个直接好处：

-

**代码清爽**——一目了然看到"每一步做什么、按什么顺序"；


-

**天然可组合**——任何一个链本身也是 Runnable，可以嵌到更大的链里；


-

**免费拿到 stream / batch / async**——不用自己写流式逻辑；


-

**可插拔调试**——中间任何位置插一个 `RunnableLambda` 打印/记录，不影响链的结构。


**它的边界**：LCEL 擅长**线性、无状态**的流水线（RAG 主链路正是这种）。**循环、状态、条件跳转** 是 LangGraph 的地盘（后续项目章节讲）。本章 RAG 主链路走 LCEL 已经足够。

### 2.5.2 最简 RAG 链：单轮问答

新建 `rag.py`，先跑通最基础的单轮版本：


```text
# rag.py
from operator import itemgetter

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI

from config import settings
from retrieve import get_retriever


# ---------- 1. LLM ----------
def get_llm(temperature: float = 0.2) -> ChatOpenAI:
    """
    生成主链路默认 temperature=0.2——追求"基于检索材料稳定回答"。
    查询重述、多样性场景会用不同温度。
    """
    return ChatOpenAI(
        api_key=settings.api_key,
        base_url=settings.base_url,
        model=settings.llm_model,
        temperature=temperature,
    )


# ---------- 2. Prompt ----------
RAG_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "你是一个基于给定资料回答问题的助手。\n"
     "严格根据提供的资料回答用户问题。资料里没有相关信息时，明确回答\"根据现有资料无法回答\"，不要编造。\n"
     "回答要简洁、准确，必要时引用资料中的原文。"),
    ("human",
     "【参考资料】\n{context}\n\n"
     "【问题】\n{query}\n\n"
     "【回答】"),
])


# ---------- 3. 格式化检索结果 ----------
def format_docs(docs: list[Document]) -> str:
    """把 Document 列表拼成 prompt 里能用的 context 文本"""
    parts = []
    for i, doc in enumerate(docs, 1):
        source = doc.metadata.get("source_file", "未知")
        chunk_idx = doc.metadata.get("chunk_index", "-")
        parts.append(
            f"[片段 {i}] （来源：{source}，chunk#{chunk_idx}）\n{doc.page_content}"
        )
    return "\n\n".join(parts)


# ---------- 4. 拼成 LCEL 链 ----------
def build_rag_chain(k: int = 5):
    """
    最简单轮 RAG 链：
        query → retriever → context, 原 query → prompt → llm → str
    """
    retriever = get_retriever(mode="hybrid", k=k)
    llm = get_llm()

    return (
        {
            "context": retriever | format_docs,   # 拿到检索结果并格式化成文本
            "query": RunnablePassthrough(),        # 原样透传用户 query
        }
        | RAG_PROMPT
        | llm
        | StrOutputParser()
    )


if __name__ == "__main__":
    chain = build_rag_chain(k=5)

    query = "交卷后触发了什么协议，导致脑子瞬间空了？"
    print(f"问：{query}\n")
    answer = chain.invoke(query)
    print(f"答：{answer}")
```


**逐段解释**：

**（1）Prompt 的三个关键约束**

-

**"严格根据资料回答"**——把模型锚定在检索到的上下文里，减少幻觉；


-

**"资料里没有就明确说不知道"**——**负向拒绝**（Negative Rejection），是 RAG 幻觉控制的第一道防线；


-

**"必要时引用原文"**——为溯源、审计留口子。


Prompt 是 RAG 效果的隐形变量。这个模板足够跑通主链路，但生产上要针对具体场景反复迭代（比如客服要更客气、法律要更严谨、技术文档要更精确）。

**（2）`format_docs` 里带上来源和 chunk 编号**

拼 context 时把每个 chunk 的来源文件、chunk 索引一起写进去。**这样 LLM 可以在回答里引用**（"根据 xxx.pdf 第 3 段..."），用户看到答案时能追溯到具体依据。这就是 RAG 相对纯 LLM 的**结构性优势**——可追溯性。

**（3）LCEL 里的 `{"context": ..., "query": ...}` 是什么**

这是 LCEL 里**并行分发**的写法。用户 invoke 时传入的字符串 `"公司出差报销的流程是什么"` 会**同时**送进两个分支：

-

分支一 `context`：先过 `retriever` 拿到 top-k Document 列表，再过 `format_docs` 拼成 context 文本；


-

分支二 `query`：`RunnablePassthrough()` 原样透传，就是这个用户查询本身。


两个分支的输出汇聚成一个 dict `{"context": "...", "query": "..."}`，正好喂给 `RAG_PROMPT`（它有两个占位符）。

**（4）为什么用 `retriever | format_docs`**

`retriever` 是 `BaseRetriever` 子类，本身也是 Runnable，输出是 `list[Document]`。`format_docs` 接收 `list[Document]` 返回 `str`——直接 `|` 起来，`retriever` 的输出会送进 `format_docs`，最终这个分支的输出就是格式化好的 context 文本。

**跑一下**：


```text
python rag.py
```


应该能看到模型基于检索到的资料给出的回答。如果回答是"根据现有资料无法回答"，那可能是：

-

知识库里确实没有这个信息（正常）；


-

或者混合检索没召回到相关 chunk（需要回到 2.4 排查检索质量）。


### 2.5.3 流式输出

上面的 `invoke` 一次性拿到完整答案。**用户体验更好的是流式**——LLM 边生成边返回。LCEL 天然支持，不用改链的结构，只需要换调用方法：


```text
# rag.py（续）
def stream_answer(chain, query: str):
    """流式打印答案"""
    for chunk in chain.stream(query):
        print(chunk, end="", flush=True)
    print()


if __name__ == "__main__":
    chain = build_rag_chain(k=5)
    query = "公司出差报销的流程是什么"
    print(f"问：{query}\n答：", end="")
    stream_answer(chain, query)
```


同一个链——`invoke` 拿完整结果、`stream` 拿逐 token 结果、`batch` 拿批量结果——**零改造成本**。这就是 LCEL 的"免费能力"之一。

### 2.5.4 加历史对话：多轮上下文

单轮问答不够——真实用户会**基于上一轮结果追问**。比如：

-

第一问："报销的流程是什么？"


-

第二问："那**加急**的呢？"


第二问里的"加急的"和"呢"完全依赖上下文才能理解。要让 RAG 支持多轮，得把历史对话喂给 prompt。

**先说数据结构**——用 LangChain 标准的 message 类型：


```text
# rag.py（续）
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage


class ChatHistory:
    """
    简单的内存对话历史管理。
    生产环境应该用 Redis / PostgreSQL 持久化，本章只关注 RAG 主链路。
    """

    def __init__(self, max_turns: int = 5):
        self.messages: list[BaseMessage] = []
        self.max_turns = max_turns

    def add_user(self, text: str):
        self.messages.append(HumanMessage(content=text))
        self._truncate()

    def add_ai(self, text: str):
        self.messages.append(AIMessage(content=text))
        self._truncate()

    def _truncate(self):
        """只保留最近 N 轮，每轮 = 一问一答两条消息"""
        keep = self.max_turns * 2
        if len(self.messages) > keep:
            self.messages = self.messages[-keep:]

    def get_messages(self) -> list[BaseMessage]:
        return list(self.messages)
```


**几个关键点**：

-

**消息类型分明**——`HumanMessage` 表示用户、`AIMessage` 表示模型。这不只是审美问题，**大多数模型对 role 敏感**，正确标注 role 会显著提升多轮效果；


-

**控制历史长度**——只保留最近 N 轮。历史越长，token 越多、成本越高、模型注意力也会分散。**5 轮是个稳妥的默认值**，具体因场景而调；


-

**本章用内存版**——生产要放 Redis 或数据库，能跨请求/跨实例共享。这里保持简单。


**改造 prompt，加进历史**：


```text
# rag.py（续）
from langchain_core.prompts import MessagesPlaceholder


RAG_PROMPT_WITH_HISTORY = ChatPromptTemplate.from_messages([
    ("system",
     "你是一个基于给定资料回答问题的助手。\n"
     "严格根据提供的资料回答用户问题。资料里没有相关信息时，明确回答\"根据现有资料无法回答\"，不要编造。\n"
     "结合历史对话理解用户意图，回答简洁、准确。"),
    MessagesPlaceholder("history"),   # 历史对话按 message 序列插入
    ("human",
     "【参考资料】\n{context}\n\n"
     "【问题】\n{query}\n\n"
     "【回答】"),
])
```


**`MessagesPlaceholder`**——LCEL 里插入一段消息序列的占位符。运行时把 `ChatHistory.get_messages()` 传进去，历史消息会**按 role 展开**成 system → 历史 human → 历史 ai → 历史 human → 历史 ai → 当前 human，这才是模型期望看到的多轮对话格式。

**改造链**：


```text
# rag.py（续）
def build_rag_chain_with_history(k: int = 5):
    """
    带历史的 RAG 链
    输入 dict: {"query": str, "history": list[BaseMessage]}
    """
    retriever = get_retriever(mode="hybrid", k=k)
    llm = get_llm()

    return (
        {
            "context": itemgetter("query") | retriever | format_docs,
            "query":   itemgetter("query"),
            "history": itemgetter("history"),
        }
        | RAG_PROMPT_WITH_HISTORY
        | llm
        | StrOutputParser()
    )
```


**关键改动**：链的输入从"字符串"变成"dict"（包含 `query` 和 `history`）。所以每个分支要用 `itemgetter("query")` 把 query 抠出来传给下游。

**跑一下多轮对话**：


```text
if __name__ == "__main__":
    chain = build_rag_chain_with_history(k=5)
    history = ChatHistory()

    for query in [
        "公司出差报销的流程是什么？",
        "那加急的呢？",
        "需要哪些材料？",
    ]:
        print(f"\n问：{query}\n答：", end="")
        answer = ""
        for chunk in chain.stream({"query": query, "history": history.get_messages()}):
            print(chunk, end="", flush=True)
            answer += chunk
        print()

        history.add_user(query)
        history.add_ai(answer)
```


**这里有个问题** ⚠️——虽然 LLM 端有历史消息帮它理解意图，但**retriever 收到的还是原始 query**。用户第二问"那加急的呢？"里没有任何"报销"信息，检索出来的很可能是不相关的 chunk。

这就引出下一步——查询重述。

### 2.5.5 加查询重述：解决指代和省略

**查询重述（Query Rewriting）** 的思路：在检索之前，先用 LLM 结合历史对话把用户的当前 query 改写成一个**独立可检索**的完整问题。

-

输入：历史对话 + 当前 query "那加急的呢？"


-

输出：改写后的检索 query "公司出差加急报销的流程"


这样 retriever 就能拿到有效信息，检索质量不再受多轮省略的困扰。

**先写 rephrase 子链**：


```text
# rag.py（续）
REPHRASE_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "你的任务是根据历史对话，把用户最新的问题改写成一个独立、完整、明确的检索查询。\n"
     "规则：\n"
     "1. 只输出改写后的问题本身，不要解释、不要引号；\n"
     "2. 补全指代词（"这个"、"那"、"它"）指向的具体对象；\n"
     "3. 如果原问题已经完整、无歧义，直接原样输出即可；\n"
     "4. 保持中文，不要翻译成英文。"),
    MessagesPlaceholder("history"),
    ("human", "最新问题：{query}\n\n改写后："),
])


def build_rephrase_chain():
    """
    查询重述子链。
    temperature=0.3——需要一点灵活性把指代补完整，但不能跑偏。
    """
    llm = get_llm(temperature=0.3)
    return REPHRASE_PROMPT | llm | StrOutputParser()
```


**几个提示词设计要点**：

-

**"直接原样输出"**——如果用户问题本身就完整（比如第一问），别乱改。很多重述系统的坑就是"过度改写"——把好好的问题改坏了；


-

**"不要翻译成英文"**——某些 LLM 有把中文改写成英文的倾向（尤其 DeepSeek 之外的模型），显式禁止；


-

**`temperature=0.3`**——比生成主链路（0.2）稍高，允许一点灵活性补全指代，但也不能太高否则会漂移。


**验证效果**：


```text
if __name__ == "__main__":
    rephrase = build_rephrase_chain()
    history = ChatHistory()

    # 模拟第一轮
    history.add_user("公司出差报销的流程是什么？")
    history.add_ai("需要先提交申请，然后由主管审批...")

    # 第二轮的原始问题
    q = "那加急的呢？"
    rewritten = rephrase.invoke({"query": q, "history": history.get_messages()})
    print(f"原始：{q}")
    print(f"改写：{rewritten}")
```


大概率能看到类似"**公司出差加急报销的流程**"这样的改写结果。

### 2.5.6 完整链：重述 → 检索 → 生成

把重述子链插到主链前面，形成完整的 RAG 链：

```text
用户 query + history
      ↓
   查询重述子链      →  改写后的 query
      ↓                       ↓
      ↓                    retriever  →  检索到的 docs  →  format_docs
      ↓                                                        ↓
   保留原 query + history + context  →  RAG_PROMPT  →  LLM  →  answer
```

用 LCEL 表达：


```text
# rag.py（续）
from langchain_core.runnables import RunnableLambda, RunnableParallel


def build_full_rag_chain(k: int = 5):
    """
    完整 RAG 链：查询重述 → 检索 → 生成

    输入 dict: {"query": str, "history": list[BaseMessage]}
    输出 str: 生成的回答
    """
    retriever = get_retriever(mode="hybrid", k=k)
    llm = get_llm()
    rephrase = build_rephrase_chain()

    # 步骤 1：用 rephrase 得到检索 query（历史为空时跳过，直接用原 query）
    def get_search_query(inputs: dict) -> str:
        history = inputs.get("history", [])
        query = inputs["query"]
        if not history:
            return query
        return rephrase.invoke({"query": query, "history": history})

    # 步骤 2：用检索 query 拿 context，同时保留原始 query 和 history
    def prepare_generation_inputs(inputs: dict) -> dict:
        search_query = get_search_query(inputs)
        docs = retriever.invoke(search_query)
        return {
            "context": format_docs(docs),
            "query": inputs["query"],       # 生成时用原始 query，让 LLM 感知用户口语
            "history": inputs.get("history", []),
        }

    return (
        RunnableLambda(prepare_generation_inputs)
        | RAG_PROMPT_WITH_HISTORY
        | llm
        | StrOutputParser()
    )
```


**几个关键设计**：

**（1）历史为空时跳过重述**

首次提问没有上下文可参考，重述纯属浪费一次 LLM 调用。加个 `if not history: return query` 就能省掉——**这是简单但重要的性能优化**。

**（2）检索用改写后的 query，生成用原 query**

这是一个反直觉但正确的做法。为什么：

-

**检索**需要**独立可检索**的完整问题——用改写后的 query，召回质量更高；


-

**生成**需要**符合用户表达习惯**的原始问题——如果用改写后的问题喂给 LLM，模型可能回答一个"标准的"问题，但用户可能觉得答非所问。


用改写 query 检索、用原 query 生成——**既保证了检索质量，又保留了用户表达的语境**。这是 RAG 主链路里一个不太起眼但很重要的设计。

**（3）为什么用 `RunnableLambda`**

`prepare_generation_inputs` 内部要跑一次 `retriever` 拿到 docs，还要根据 history 决定是否 rephrase——**逻辑不是纯"上一步输出 → 下一步输入"的线性流**。这种带条件、多步的场景用 `RunnableLambda` 包一个普通函数最清爽。

（LCEL 也支持更"函数式"的写法，比如把 rephrase 分支和 identity 分支用 `RunnableBranch` 分派，但会让代码显得更绕。**能用简单 lambda 表达清楚的，就用 lambda**——不必为了 LCEL 而 LCEL。）

**跑一下完整流程**：


```text
if __name__ == "__main__":
    chain = build_full_rag_chain(k=5)
    history = ChatHistory()

    for query in [
        "公司出差报销的流程是什么？",
        "那加急的呢？",
        "需要什么材料？",
    ]:
        print(f"\n问：{query}\n答：", end="")
        answer = ""
        for chunk in chain.stream({"query": query, "history": history.get_messages()}):
            print(chunk, end="", flush=True)
            answer += chunk
        print()

        history.add_user(query)
        history.add_ai(answer)

现在第二问"那加急的呢？"会被内部改写成"公司出差加急报销的流程"，retriever 能拿到相关 chunk，模型给出的回答就靠谱了。

2.5.7 完整的 rag.py

把所有代码整理成完整文件：

# rag.py
from operator import itemgetter

from langchain_core.documents import Document
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_openai import ChatOpenAI

from config import settings
from retrieve import get_retriever


# ------------------ 1. LLM ------------------
def get_llm(temperature: float = 0.2) -> ChatOpenAI:
    """
    默认 temperature=0.2——追求"基于检索材料稳定回答"。
    查询重述用 0.3，多样性场景（Multi Query / HyDE，2.7）用 0.7+。
    """
    return ChatOpenAI(
        api_key=settings.api_key,
        base_url=settings.base_url,
        model=settings.llm_model,
        temperature=temperature,
    )


# ------------------ 2. Prompt ------------------
RAG_PROMPT_WITH_HISTORY = ChatPromptTemplate.from_messages([
    ("system",
     "你是一个基于给定资料回答问题的助手。\n"
     "严格根据提供的资料回答用户问题。资料里没有相关信息时，明确回答\"根据现有资料无法回答\"，不要编造。\n"
     "结合历史对话理解用户意图，回答简洁、准确。"),
    MessagesPlaceholder("history"),
    ("human",
     "【参考资料】\n{context}\n\n"
     "【问题】\n{query}\n\n"
     "【回答】"),
])

REPHRASE_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "你的任务是根据历史对话，把用户最新的问题改写成一个独立、完整、明确的检索查询。\n"
     "规则：\n"
     "1. 只输出改写后的问题本身，不要解释、不要引号；\n"
     "2. 补全指代词（\"这个\"、\"那\"、\"它\"）指向的具体对象；\n"
     "3. 如果原问题已经完整、无歧义，直接原样输出即可；\n"
     "4. 保持中文，不要翻译成英文。"),
    MessagesPlaceholder("history"),
    ("human", "最新问题：{query}\n\n改写后："),
])


# ------------------ 3. 对话历史 ------------------
class ChatHistory:
    def __init__(self, max_turns: int = 5):
        self.messages: list[BaseMessage] = []
        self.max_turns = max_turns

    def add_user(self, text: str):
        self.messages.append(HumanMessage(content=text))
        self._truncate()

    def add_ai(self, text: str):
        self.messages.append(AIMessage(content=text))
        self._truncate()

    def _truncate(self):
        keep = self.max_turns * 2
        if len(self.messages) > keep:
            self.messages = self.messages[-keep:]

    def get_messages(self) -> list[BaseMessage]:
        return list(self.messages)


# ------------------ 4. 工具函数 ------------------
def format_docs(docs: list[Document]) -> str:
    """把 Document 列表拼成 prompt 里能用的 context 文本，带来源标注"""
    parts = []
    for i, doc in enumerate(docs, 1):
        source = doc.metadata.get("source_file", "未知")
        chunk_idx = doc.metadata.get("chunk_index", "-")
        parts.append(
            f"[片段 {i}] （来源：{source}，chunk#{chunk_idx}）\n{doc.page_content}"
        )
    return "\n\n".join(parts)


# ------------------ 5. 子链：查询重述 ------------------
def build_rephrase_chain():
    llm = get_llm(temperature=0.3)
    return REPHRASE_PROMPT | llm | StrOutputParser()


# ------------------ 6. 完整 RAG 链 ------------------
def build_full_rag_chain(k: int = 5):
    """
    完整 RAG 链：查询重述 → 检索 → 生成
    输入 dict: {"query": str, "history": list[BaseMessage]}
    """
    retriever = get_retriever(mode="hybrid", k=k)
    llm = get_llm()
    rephrase = build_rephrase_chain()

    def get_search_query(inputs: dict) -> str:
        history = inputs.get("history", [])
        query = inputs["query"]
        if not history:
            return query
        return rephrase.invoke({"query": query, "history": history})

    def prepare_generation_inputs(inputs: dict) -> dict:
        search_query = get_search_query(inputs)
        # 打印一下调试信息（生产可去掉）
        if search_query != inputs["query"]:
            print(f"[rephrase] {inputs['query']}  →  {search_query}")

        docs = retriever.invoke(search_query)
        return {
            "context": format_docs(docs),
            "query": inputs["query"],       # 生成用原始 query
            "history": inputs.get("history", []),
        }

    return (
        RunnableLambda(prepare_generation_inputs)
        | RAG_PROMPT_WITH_HISTORY
        | llm
        | StrOutputParser()
    )


# ------------------ 7. 简易 CLI 对话入口 ------------------
def run_chat():
    """命令行交互式多轮对话"""
    chain = build_full_rag_chain(k=5)
    history = ChatHistory()

    print("RAG 助手已启动（输入 'quit' 退出，'clear' 清空历史）\n")
    while True:
        query = input("问：").strip()
        if not query:
            continue
        if query.lower() == "quit":
            break
        if query.lower() == "clear":
            history = ChatHistory()
            print("[历史已清空]\n")
            continue

        print("答：", end="", flush=True)
        answer = ""
        for chunk in chain.stream({"query": query, "history": history.get_messages()}):
            print(chunk, end="", flush=True)
            answer += chunk
        print()

        history.add_user(query)
        history.add_ai(answer)


if __name__ == "__main__":
    run_chat()
```


跑一下：

```text
python rag.py
```

进入交互式对话，试几个连贯提问（比如"报销流程是什么"→"那加急的呢"→"需要什么材料"），能看到：

-

`[rephrase]` 提示行显示了改写后的检索 query；


-

每一轮回答基于**当前意图对应的检索结果**，而不是被上一轮的关键词拖偏；


-

流式输出让体验更接近真实产品。


### 2.5.8 关于本节的几个取舍

**（1）为什么没接入观测/tracing**

本章明确讲过：Langfuse 放到项目实战章节接。但如果你想现在就看到每次调用的完整链路（用户 query → 改写 → 检索到什么 → prompt → 输出），可以临时用 LangChain 的 `set_verbose(True)` 或 `set_debug(True)` 看控制台输出：

```text
from langchain.globals import set_verbose
set_verbose(True)
```

——**开发时够用，生产上不够用**。生产还是要专业观测工具。

**（2）为什么没做上下文压缩**

历史消息塞多了会挤占 prompt token。真实场景会做**历史摘要**（每 N 轮把老历史压缩成一段摘要）或**语义筛选**（只保留和当前 query 相关的历史）。这些属于工程化优化，本章跳过。

**（3）为什么没做引用回填**

模型的回答里可以带 `[片段 3]` 这样的引用标记，前端再把它渲染成"点击跳到原文档"。**这是 RAG 产品化的关键体验**，但需要 prompt 精调 + 后处理解析——本章先把主链路跑通，后续项目章节展开。

### 2.5.9 本节小结

-

**LCEL** 是构建 RAG 主链路的自然选择——声明式、可组合、自带 stream/batch/async；


-

**最简 RAG 链**只有四个组件：`retriever | prompt | llm | parser`，用 LCEL 的 `{"context": ..., "query": ...}` 并行分发就能拼起来；


-

**Prompt 的三大约束**：严格基于资料回答、无资料时拒答、必要时引用来源——这是 RAG 幻觉控制的第一道防线；


-

**多轮对话**用 LangChain 标准的 `HumanMessage / AIMessage` 序列，通过 `MessagesPlaceholder` 插入 prompt；简单的滚动窗口（最近 N 轮）够用；


-

**查询重述**解决多轮里的指代和省略：**用改写 query 检索、用原 query 生成**——这个"分工"是本节最关键的一个设计；


-

**首轮跳过重述**——省一次 LLM 调用，小但重要的优化；


-

**不同环节用不同 temperature**：生成 0.2（稳定）、重述 0.3（少量灵活性）、后面 2.7 的 Multi Query/HyDE 会用 0.7+（追求多样性）；


-

**调试建议**：开发时用 `set_verbose(True)` 或直接 print 中间产物；生产上换 Langfuse。


到这里，一个能跑、能多轮、能追溯的 RAG 系统就搭起来了。**但我们完全没有量化过它"到底好不好"**——凭感觉说"答得挺准"是靠不住的。下一节 2.6 就动手接入 Ragas，为整套系统建立**评估基线**，之后每一步优化都能和基线对比，是"真的变好了"还是"心理作用"。
