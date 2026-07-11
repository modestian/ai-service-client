---
title: "09. 中间件-Middleware"
confluence_page_id: 184582232
confluence_url: https://wiki.suncaper.net/pages/viewpage.action?pageId=184582232
version: 1
updated_at: 2026-07-07T16:26:53.607Z
---
## 一、为什么需要 Middleware

`create_agent` 内置的 ReAct 循环——"调用模型 → 让模型选工具 → 执行工具 → 回喂结果 → 直到不再调用工具"——已经能覆盖大部分场景。但生产上你很快会遇到这些需求：

-

对话变长后 token 撑爆窗口，需要**在调用模型前自动摘要**；


-

敏感操作（发邮件、扣款、删数据）不能让模型自己拍板，需要**人工审批**；


-

用户输入里带手机号、身份证，进 LLM 前必须**脱敏**；


-

模型偶发失败，需要**自动重试**或**降级到备用模型**；


-

长对话动态切换模型（简单任务用小模型，复杂任务升级大模型）；


-

记录每一步的推理、tool call、耗时，方便调试和审计。


这些需求的共同点是"**横切关注点**"（cross-cutting concerns）——它们不属于任何单个工具，也不该塞进 prompt，而是需要在 Agent 循环的特定环节被强制、可复用地执行。**Middleware 就是 LangChain 1.0 为这类需求提供的官方抽象**。

一句话概括：**Middleware = Agent 循环的钩子**，让你在模型调用前后、工具调用前后、Agent 启动前和结束后插入自定义逻辑。

## 二、Middleware 能做什么

按用途归类，大致四类：

-

**监控（Monitor）**：日志、tracing、耗时统计、指标上报；


-

**修改（Modify）**：改写 prompt、动态选工具、脱敏输入/输出、注入上下文；


-

**控制（Control）**：重试、降级、提前终止、条件跳转；


-

**强制（Enforce）**：速率限制、护栏（guardrails）、PII 检测、合规策略。


一条准则：**"确定性策略"应该做成 middleware，不要塞进 prompt**。你没法"提示词一下"就通过 HIPAA 合规——PII 脱敏必须每次都跑，这只能靠 middleware 保证。

## 三、Agent 循环与 6 个核心钩子

`create_agent` 编译出的执行循环，加上 middleware 钩子后是这样的：

![](https://wiki.suncaper.net/download/attachments/184582232/Gemini_Generated_Image_vda0jmvda0jmvda0.png?version=1&modificationDate=1783441613638&api=v2)

6 个核心钩子的用途：


| 钩子 | 触发时机 | 典型用途 |
| --- | --- | --- |
| `before_agent` | 会话开始时，只跑一次 | 加载用户记忆、初始化资源、验证输入合法性 |
| `before_model` | 每次调模型前 | 裁剪/摘要对话历史、注入动态上下文、PII 检测 |
| `wrap_model_call` | 包裹模型调用（前后拦截） | 重试、缓存、降级、动态切模型、动态选工具 |
| `after_model` | 每次模型响应后 | 输出合规校验、触发摘要、条件跳转终止 |
| `wrap_tool_call` | 包裹工具调用（前后拦截） | 权限校验、参数验证、失败重试、短路返回 |
| `after_agent` | 会话结束时，只跑一次 | 保存结果、清理资源、写审计日志 |

**Node 式 vs Wrap 式**：`before_*` / `after_*` 是"节点式"——运行前后单向拦截，返回状态更新；`wrap_*` 是"包装式"——你拿到 `handler`，自己决定要不要调、调几次、如何改造请求/响应。**需要重试、缓存、降级就用 wrap；只需要读写状态就用 before/after**。

## 四、快速开始：给 Agent 加 Middleware

Middleware 通过 `create_agent` 的 `middleware=` 参数传入，多个 middleware 按列表顺序生效：


```text
from langchain.agents import create_agent
from langchain.agents.middleware import (
    SummarizationMiddleware,
    HumanInTheLoopMiddleware,
)

agent = create_agent(
    model=llm,
    tools=[...],
    middleware=[
        SummarizationMiddleware(model=llm, max_tokens_before_summary=4000),
        HumanInTheLoopMiddleware(interrupt_on={"send_email_tool": True}),
    ],
)
```


## 五、内置 Middleware

LangChain 内置了一批常见场景的 middleware，直接开箱即用：


| Middleware | 一句话作用 | 触发钩子 |
| --- | --- | --- |
| `SummarizationMiddleware` | 对话历史过长时自动摘要，避免 token 溢出 | `before_model` |
| `HumanInTheLoopMiddleware` | 敏感工具调用前暂停，等人工审批 | `wrap_tool_call` |
| `PIIMiddleware` | 检测并处理敏感信息（脱敏、掩码、阻断） | `before_model` / `after_model` |
| `ModelFallbackMiddleware` | 主模型失败时自动切换备用模型 | `wrap_model_call` |
| `ModelRetryMiddleware` | 模型调用失败时自动重试（含退避） | `wrap_model_call` |
| `TokenBudgetMiddleware` | 控制 token 消耗，超预算时阻断或降级 | `before_model` |
| `LLMToolSelectorMiddleware` | 用小模型预筛工具子集，减少主模型的上下文污染 | `wrap_model_call` |

下面挑最常用的几个详细讲。

### 5.1 SummarizationMiddleware：长对话不撑爆窗口

**触发时机**：`before_model`（模型调用前）。 **核心逻辑**：检查对话历史长度，超过阈值时对早期消息生成摘要，然后把"摘要 + 最新 N 条消息"作为新上下文喂给模型。

**适用于**：

-

长期对话（客服、陪伴、深度调研）；


-

多轮工具调用后 messages 列表膨胀的场景；


-

需要保留完整上下文语义但不能全塞给模型的应用。


```text
from langchain.agents import create_agent
from langchain.agents.middleware import SummarizationMiddleware

agent = create_agent(
    model=llm,
    tools=[weather_tool, calculator_tool],
    middleware=[
        SummarizationMiddleware(
            model=llm,
            max_tokens_before_summary=4000,   # 超过 4000 tokens 触发摘要
            messages_to_keep=20,              # 摘要后保留最近 20 条原始消息
            summary_prompt="请将对话历史总结为简洁摘要，保留用户意图，忽略重复内容",
        ),
    ],
)
```


**配置项**：

-

`model`：生成摘要用的模型（可以和主模型不同，通常用便宜的小模型）；


-

`max_tokens_before_summary`：触发摘要的 token 阈值；


-

`messages_to_keep`：摘要后保留的最新消息数（默认 20）；


-

`token_counter`：自定义 token 计数函数，默认按字符估算；


-

`summary_prompt`：自定义摘要提示词模板；


-

`summary_prefix`：摘要消息前缀（默认 `"## Previous conversation summary:"`）。


### 5.2 HumanInTheLoopMiddleware：敏感操作走人工审批

**触发时机**：`wrap_tool_call`（工具调用前拦截）。 **工作流程**：

1.

模型决定调用敏感工具（如 `send_email`）；


1.

中间件拦截请求，暂停执行，把审批请求抛给外部；


1.

人工选择 **批准 / 编辑参数 / 拒绝**；


1.

根据人工决策继续或终止。


**适用于**：高风险操作（数据库写入、金融交易、外发消息）、合规工作流、需要人工引导的长任务。


```text
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langgraph.checkpoint.memory import InMemorySaver

agent = create_agent(
    model="openai:gpt-4o",
    tools=[read_email_tool, send_email_tool],
    checkpointer=InMemorySaver(),   # ⚠️ HITL 必须配 checkpointer
    middleware=[
        HumanInTheLoopMiddleware(
            interrupt_on={
                "send_email_tool": {
                    "description": "请审核邮件内容后再执行",
                    "allowed_decisions": ["approve", "edit", "reject"],
                },
                "read_email_tool": False,   # 自动放行，不拦截
            }
        ),
    ],
)
```


>

⚠️ **必踩的坑**：HITL 需要 checkpointer 才能持久化"暂停中"的状态，否则运行时会报错。生产环境通常配 `PostgresSaver` 或 `SqliteSaver`，别用 `InMemorySaver`（重启就丢）。

**配置项**：

-

`interrupt_on`（必需）：`{tool_name: config}` 映射。值为 `True`（用默认配置拦截）、`False`（自动放行）、或 `InterruptOnConfig` 对象；


-

`description_prefix`：审批描述前缀（默认 `"Tool execution requires approval"`）；


-

`InterruptOnConfig.allowed_decisions`：允许的决策 `["approve", "edit", "reject"]`；


-

`InterruptOnConfig.description`：可以是字符串或函数（根据具体 tool call 动态生成描述）。


### 5.3 PIIMiddleware：合规护栏

在 `before_model` 和 `after_model` 两侧都能跑，可以**脱敏、掩码、哈希**输入/输出，或者在检测到最敏感的 PII 时直接抛 `PIIDetectionError` 阻断。这类"确定性合规策略"是 middleware 最典型的用武之地——**不能靠提示词，必须每次都跑**。


```text
from langchain.agents.middleware import PIIMiddleware

agent = create_agent(
    model=llm,
    tools=[...],
    middleware=[
        PIIMiddleware(
            # 具体配置项以官方文档为准，通常支持：
            # - 检测类型（邮箱、手机号、身份证、信用卡等）
            # - 处理策略（mask / redact / hash / raise）
            # - 作用范围（输入 / 输出 / 工具结果）
        ),
    ],
)
```


### 5.4 ModelFallbackMiddleware / ModelRetryMiddleware：可靠性

前者在**主模型调用失败**时自动切备用模型（比如 GPT-5 挂了切 Claude）；后者在**同一模型偶发失败**时按退避策略重试。两者都基于 `wrap_model_call`，可以叠加使用（先重试同一模型，重试无果再切换备用）。

### 5.5 TokenBudgetMiddleware：成本控制

在 `before_model` 检查累计 token 消耗，超预算时可以直接阻断请求，或降级到更便宜的模型。C 端产品做用量控制的常见做法。

### 5.6 LLMToolSelectorMiddleware：工具太多时的降噪

工具数量多（>20）时，把全部 schema 都塞给主模型会造成上下文污染，模型选工具的准确率反而下降。这个 middleware 在 `wrap_model_call` 里跑一个**快速小模型**，先从工具库里筛出与当前请求相关的子集，再把子集绑到主模型。适合"工具库特别大"的 agent。

## 六、自定义 Middleware

内置 middleware 覆盖不了的场景，自己写。LangChain 提供两种写法：

-

**基于装饰器**：单钩子、无状态、快速；


-

**基于类**：多钩子、有状态、可复用、支持异步。


### 6.1 基于装饰器（简单场景）

7 个装饰器一一对应各个钩子：`@before_agent`、`@before_model`、`@wrap_model_call`、`@after_model`、`@wrap_tool_call`、`@after_agent`，外加一个 `@dynamic_prompt` 用于动态生成 system prompt。


```text
from typing import Any, Callable
from langchain.agents import create_agent
from langchain.agents.middleware import (
    before_model, after_model, wrap_model_call, dynamic_prompt,
    AgentState, ModelRequest, ModelResponse,
)
from langchain.messages import AIMessage
from langgraph.runtime import Runtime


# ① 节点式：模型调用前打日志
@before_model
def log_before_model(state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
    print(f"[before_model] 当前 messages 数：{len(state['messages'])}")
    return None   # 返回 None 表示不改状态


# ② 节点式：模型输出后做合规校验，命中关键词就终止
@after_model(can_jump_to=["end"])
def validate_output(state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
    last = state["messages"][-1]
    if "BLOCKED" in last.content:
        return {
            "messages": [AIMessage("I cannot respond to that request.")],
            "jump_to": "end",   # 直接跳到结束节点
        }
    return None


# ③ 包装式：模型调用重试（3 次）
@wrap_model_call
def retry_model(request: ModelRequest,
                handler: Callable[[ModelRequest], ModelResponse]) -> ModelResponse:
    for attempt in range(3):
        try:
            return handler(request)
        except Exception as e:
            if attempt == 2:
                raise
            print(f"[retry] 第 {attempt + 1}/3 次失败：{e}")


# ④ 动态 prompt：根据 runtime context 里的 user_id 生成个性化系统提示词
@dynamic_prompt
def personalized_prompt(request: ModelRequest) -> str:
    user_id = request.runtime.context.get("user_id", "guest")
    return f"You are a helpful assistant for user {user_id}. Be concise and friendly."


agent = create_agent(
    model="openai:gpt-4o",
    tools=[...],
    middleware=[log_before_model, validate_output, retry_model, personalized_prompt],
)
```


**关键点**：

-

Node 式钩子（`before_*` / `after_*`）返回 `None` 表示"不改状态"，返回 dict 会**合并**到 Agent state 里；


-

Wrap 式钩子拿到 `handler`，**必须**调用它才能真正触发模型/工具，也可以决定不调（短路返回）；


-

`can_jump_to=[...]` 声明这个钩子可能触发的跳转目标，让编译期能校验流程图。


### 6.2 基于类（多钩子、有状态、异步）

需要在多个钩子间共享数据、带配置参数、或者需要异步版本时，继承 `AgentMiddleware`：


```text
from typing import Any, Callable
from langchain.agents.middleware import (
    AgentMiddleware, AgentState, ModelRequest, ModelResponse,
)
from langgraph.runtime import Runtime


class RetryMiddleware(AgentMiddleware):
    """可配置重试次数的模型重试中间件"""

    def __init__(self, max_retries: int = 3):
        super().__init__()
        self.max_retries = max_retries

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse:
        for attempt in range(self.max_retries):
            try:
                return handler(request)
            except Exception as e:
                if attempt == self.max_retries - 1:
                    raise
                print(f"[retry] {attempt + 1}/{self.max_retries} 失败：{e}")


class LoggingMiddleware(AgentMiddleware):
    """在多个钩子上打日志，共享一个计数器"""

    def __init__(self):
        super().__init__()
        self.model_call_count = 0

    def before_model(self, state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
        self.model_call_count += 1
        print(f"[before_model] 第 {self.model_call_count} 次调用")
        return None

    def after_model(self, state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
        print(f"[after_model] 输出：{state['messages'][-1].content[:50]}")
        return None

    # 异步版本：钩子名加 a 前缀
    async def abefore_model(self, state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
        self.model_call_count += 1
        return None


agent = create_agent(
    model=llm,
    tools=[...],
    middleware=[RetryMiddleware(max_retries=5), LoggingMiddleware()],
)
```


**类的优势**：

-

多个钩子放一起，相关逻辑不散乱；


-

通过 `__init__` 传参，实例可复用；


-

用实例属性在多个钩子间共享状态（比如计数器、外部资源句柄）；


-

每个 sync 钩子都可以加一个 `a` 前缀的 async 版本。


### 6.3 `jump_to`：控制流跳转

`before_model` / `after_model` 可以返回 `{"jump_to": <target>}` 来改变正常流程：

-

`"end"` / `"__end__"`：直接结束 Agent 循环；


-

`"tools"`：跳到工具执行节点（比如强制某种情况必须调工具）；


-

`"model"`：不允许在 `before_model` 里跳回 `model`（会破坏执行顺序保证）。


用装饰器时要在参数里声明 `can_jump_to=["end"]`；用类时同样需要通过 `hook_config` 声明，便于图编译期校验。

## 七、执行顺序：洋葱模型

多个 middleware 的执行顺序**很关键**，尤其是 `wrap_*` 钩子——它们是**洋葱模型**（和 Express/Django 中间件一样）：

```text
middleware=[A, B, C]
```

对于 `wrap_model_call`，实际执行顺序是：

```text
A 进入 → B 进入 → C 进入 → [模型调用] → C 退出 → B 退出 → A 退出
```

也就是说 **A 是最外层，C 是最内层**。这个顺序对下面这些场景很重要：

-

**重试 + 日志**：日志放外层能记录到重试次数；重试放外层则每次重试都会重复打日志；


-

**缓存 + 重试**：缓存放外层能避免重试期间重复调外部；缓存放内层则重试也会命中缓存（可能不是你想要的）；


-

**PII 脱敏 + 摘要**：脱敏必须在摘要**之前**跑，否则摘要模型会看到未脱敏的数据。


对于 `before_*` / `after_*` 节点式钩子，则是**从左到右顺序执行**：`[A, B, C]` 就是 A → B → C。

**实践建议**：把"横切护栏"（PII、限流、审计）放最外层，把"业务逻辑"（重试、摘要、动态选工具）放中间，把"细粒度增强"放最内层。

## 八、常见坑与最佳实践

**⚠️ HITL 忘配 checkpointer**——`HumanInTheLoopMiddleware` 需要持久化"暂停状态"，运行时不给 `checkpointer` 会直接报错。生产上用 `PostgresSaver` / `SqliteSaver`，别用 `InMemorySaver`。

**⚠️ `wrap_tool_call` 里不能用 `yield`**——用了会变成生成器，运行时抛 `NotImplementedError`。就用普通函数 `return`。

**⚠️ 不要在 middleware 里做业务逻辑**——middleware 是"横切关注点"，业务逻辑应该在 tool 里。把订单逻辑写进 middleware，会让代码难以测试和复用。

**⚠️ Middleware 报错会中断整个循环**——middleware 里没捕获的异常会一路冒到 `agent.invoke()`。健壮的做法是"日志类"middleware 用 `try/except` 兜底，别让日志故障拖垮 Agent。

**✅ 优先用内置 middleware**——PII、摘要、重试、HITL、fallback 这些场景，官方版本经过生产验证，比自己写靠谱。

**✅ 单钩子用装饰器，多钩子用类**——不要在装饰器里硬塞状态（比如全局变量共享计数），既难测试也难复用。

**✅ 加 middleware 前问自己：这个逻辑是"每次都必须跑"的吗？**——是，用 middleware；否则考虑放进 tool 或 prompt。

**✅ 生产上必配 tracing**——`LangSmith` 能完整追踪每个 middleware 的执行、耗时、状态变化。2026 年 89% 的生产化 agent 都上了 observability，不加会被同事嫌弃。

进阶方向：如果 middleware 也不够灵活（需要完全自定义的图结构、多 Agent 协作），下一步就该学 LangGraph——`create_agent` 底层就是它。相关内容见《LangGraph 专题》。
