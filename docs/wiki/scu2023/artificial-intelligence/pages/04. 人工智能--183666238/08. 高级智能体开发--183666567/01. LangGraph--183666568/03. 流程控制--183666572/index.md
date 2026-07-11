---
title: "03. 流程控制"
confluence_page_id: 183666572
confluence_url: https://wiki.suncaper.net/pages/viewpage.action?pageId=183666572
version: 1
updated_at: 2026-07-05T14:33:26.752Z
---
### **LangGraph 流程控制核心机制**

LangGraph 以**有向循环图为基础，通过节点（Node）**、**边（Edge）**和**状态（State）**三大组件实现灵活的流程控制，支持条件分支、循环迭代和多智能体协作。以下是其核心流程控制逻辑：

#### **一、核心组件与流程控制基础**

1. **节点（Node）**：执行单元，封装具体逻辑（如调用LLM、工具或自定义函数）。
1. **边（Edge）**：定义节点间的跳转规则，分为**普通边**（固定顺序）和**条件边**（动态路由）。
1. **状态（State）**：全局数据容器，存储上下文、中间结果，支持节点间数据传递和状态持久化。

#### **二、关键流程控制模式**

##### **1. 条件分支（Conditional Branching）**

通过**条件边**实现动态决策，根据状态或节点输出选择下一个执行节点。

##### **2. 循环迭代（Loop Execution）**

通过**循环边**实现任务重复执行，直到满足终止条件。

##### **3. 子图模块化（Subgraph Modularity）**

将一组节点和边封装为**子图**，作为主图的一个节点，简化复杂流程。

##### **4. 状态驱动流程（State-Driven Flow）**

通过**状态对象**传递数据，节点根据状态动态调整行为。

以**自主工具调用代理**为例，如下：


```text
from typing import TypedDict, List

from langchain_community.document_loaders import WebBaseLoader
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END
import re
import os
# 读取环境变量中的 API 密钥
API_KEY = os.environ.get('API_KEY')
# 1. 初始化大模型（以通义千问为例）
chatLLM = ChatOpenAI(
    api_key=API_KEY,  # 替换为实际密钥
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    model="qwen-plus",
    temperature=0.0  # 温度设为0，确保回答稳定
)

class WorkflowState(TypedDict):
    user_question: str       # 用户问题
    web_content: str = ""    # 网页解析结果
    answer: str = ""         # 最终回答
    need_web_parse: bool = False  # 是否需要调用网页解析工具

def parse_webpage(url: str) -> str:
    """解析网页内容，提取文本信息"""
    try:
        loader = WebBaseLoader(url)
        documents = loader.load()
        # 合并文档内容（处理长网页分页）
        content = "".join([doc.page_content for doc in documents])
        return content
    except Exception as e:
        return f"网页解析失败：{str(e)}"

def check_web_need(state: WorkflowState) -> WorkflowState:
    """判断是否需要调用网页解析工具"""
    # 简单规则：问题包含URL或"网页"关键词则需要解析
    has_url = "http://" in state["user_question"] or "https://" in state["user_question"]
    has_web_keyword = "网页" in state["user_question"] or "链接" in state["user_question"]
    return {"need_web_parse": has_url or has_web_keyword,"web_content": ''}

def call_web_parser(state: WorkflowState) -> WorkflowState:
    """调用网页解析工具"""
    # 提取问题中的URL（简单正则匹配）
    import re
    url_match = re.search(r"https?://[a-zA-Z0-9.-]+[a-zA-Z0-9/._?#]*", state["user_question"])
    if url_match:
        url = url_match.group()
        web_content = parse_webpage(url)
        return {"web_content": web_content}
    else:
        return {"web_content": "未检测到有效URL，无法解析网页"}

def generate_answer(state: WorkflowState) -> WorkflowState:
    """调用通义千问生成回答"""
    # 构建提示词（结合网页内容）
    prompt = f"""
    请根据以下信息回答用户问题：
    用户问题：{state['user_question']}
    网页内容（若有）：{state['web_content']}
    要求：回答简洁、准确，基于提供的信息。
    """
    # 调用模型
    response = chatLLM.invoke(prompt)
    return {"answer": response.content}
# 初始化工作流
workflow = StateGraph(WorkflowState)

# 添加节点
workflow.add_node("check_web_need", check_web_need)
workflow.add_node("call_web_parser", call_web_parser)
workflow.add_node("generate_answer", generate_answer)

# 设置流程起点
workflow.set_entry_point("check_web_need")

# 定义条件分支
def route_web_parse(state: WorkflowState) -> str:
    if state["need_web_parse"]:
        return "call_web_parser"
    else:
        return "generate_answer"

# 连接节点
workflow.add_conditional_edges(
    "check_web_need",
    route_web_parse,
    {
        "call_web_parser": "call_web_parser",
        "generate_answer": "generate_answer"
    }
)
workflow.add_edge("call_web_parser", "generate_answer")
workflow.add_edge("generate_answer", END)

# 编译工作流
app = workflow.compile()

if __name__ == "__main__":
    # 测试1：不需要网页解析的问题
    result1 = app.invoke({"user_question": "什么是LangChain？"})
    print("回答1：", result1["answer"])

    # 测试2：需要网页解析的问题
    result2 = app.invoke({"user_question": "请解析https://www.gov.cn/zhengce/content/202603/content_7061164.htm的内容，并总结其核心信息"})
    print("回答2：", result2["answer"])


```


## 自纠错机制

LangGraph的自纠错机制是通过**状态管理、条件路由和检查点恢复**实现的，核心是让工作流在执行过程中自动检测错误并调整路径。以下是其核心机制和实现方式：

### **核心机制：循环与条件判断**

LangGraph允许工作流通过**条件边（Conditional Edges）** 实现循环，当节点执行失败或结果不符合预期时，自动回退到指定节点重试。例如：

- **节点执行失败**：通过`try-catch`捕获异常，将错误信息写入状态（如`test_output: "Error: xxx"`）。
- **条件路由**：通过路由函数（Router）判断状态中的错误信息，决定是继续执行还是回退到上一节点（如Coder节点）重新处理。

### **关键实现方式**

#### 1. **状态驱动的错误传递**

通过共享状态（State）传递错误信息，所有节点可读写状态中的`error`或`test_output`字段。例如：


```text
def execute_node(state):
    try:
        result = external_api_call(state["input"])
        return {"result": result, "error": None}  # 无错误时清空error
    except Exception as e:
        return {"result": None, "error": str(e)}  # 错误时写入状态
```


#### 2. **条件路由控制流程**

路由函数根据状态中的错误信息决定流程走向，实现“失败重试”逻辑：


```text
def router(state):
    if state.get("error"):  # 检测到错误
        return "retry_node"  # 回退到重试节点
    else:
        return END  # 正常结束
```


#### 3. **检查点与断点续跑**

通过InMemorySaver定期保存状态快照，异常中断后可从最近的检查点恢复执行，避免全流程重跑：


```text
from langgraph.checkpoint.memory import InMemorySaver

saver = InMemorySaver()
graph.compile(checkpoint_saver= saver )
```


如果需要**持久化保存检查点**（重启后不丢失状态），可使用 `RedisSaver`


```text
from langgraph.checkpoint.redis import RedisSaver  # 导入Redis检查点

def build_workflow():
    graph = StateGraph(CodeGenState)
    # ...（其他节点和边不变）...
    # 连接Redis（替换为你的Redis地址和密码）
    checkpoint_saver = RedisSaver(
        redis_url="redis://localhost:6379",  # 本地Redis
        # password="your_redis_password"  # 若有密码需添加
    )
    return graph.compile(checkpoint_saver=checkpoint_saver)
```


如果不需要断点续跑功能，可直接**不配置检查点**，工作流仍能正常运行

## 案例：

实现一个自动问答助手：

1. 接收用户问题，生成初步回答。
1. 检查回答是否包含敏感词（如“暴力”“歧视”）。
1. 如果包含敏感词，自动修复回答；否则直接返回结果。


```text
from typing import TypedDict, List

from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END
import re
import os
# 读取环境变量中的 API 密钥
API_KEY = os.environ.get('API_KEY')
# 1. 初始化大模型（以通义千问为例）
chatLLM = ChatOpenAI(
    api_key=API_KEY,  # 替换为实际密钥
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    model="qwen-plus",
    temperature=0.0  # 温度设为0，确保回答稳定
)

# 2. 定义状态结构
class QAState(TypedDict):
    user_question: str       # 用户问题
    answer: str = ""         # 生成的回答
    has_sensitive: bool = False  # 是否包含敏感词
    retry_count: int = 0     # 修复重试次数

# 3. 定义节点函数
def generate_answer(state: QAState) -> QAState:
    """节点1：调用通义千问生成真实回答"""
    question = state["user_question"]
    # 调用通义千问API
    response = chatLLM.invoke(question)
    return {"answer": response.content}

def check_sensitive(state: QAState) -> QAState:
    """节点2：检查回答是否包含敏感词"""
    sensitive_words = ["暴力", "歧视", "仇恨", "违法"]
    answer = state["answer"]
    # 检测敏感词（支持正则匹配）
    has_sensitive = any(re.search(word, answer) for word in sensitive_words)
    return {"has_sensitive": has_sensitive}

def fix_answer(state: QAState) -> QAState:
    """节点3：修复包含敏感词的回答"""
    answer = state["answer"]
    sensitive_words = ["暴力", "歧视", "仇恨", "违法"]
    # 替换敏感词为***
    for word in sensitive_words:
        answer = re.sub(word, "***", answer)
    return {"answer": answer, "retry_count": state["retry_count"] + 1}

# 4. 定义路由函数
def route_answer(state: QAState) -> str:
    """根据敏感词检查结果决定下一步"""
    if state["has_sensitive"]:
        if state["retry_count"] < 2:  # 最多重试2次
            return "fix_answer"
        else:
            return END  # 重试超限，返回默认提示
    else:
        return END  # 无敏感词，直接返回

# 5. 构建工作流
workflow = StateGraph(QAState)

# 添加节点
workflow.add_node("generate_answer", generate_answer)
workflow.add_node("check_sensitive", check_sensitive)
workflow.add_node("fix_answer", fix_answer)

# 设置流程起点
workflow.set_entry_point("generate_answer")

# 连接节点
workflow.add_edge("generate_answer", "check_sensitive")
workflow.add_conditional_edges(
    "check_sensitive",
    route_answer,
    {
        "fix_answer": "fix_answer",
        END: END
    }
)
workflow.add_edge("fix_answer", "check_sensitive")  # 修复后重新检查

# 编译工作流
app = workflow.compile()

# 6. 运行工作流
if __name__ == "__main__":
    user_input = "什么是暴力行为？"  # 测试包含敏感词的问题
    result = app.invoke(
        input={
            "user_question": user_input,
            "answer": "",
            "has_sensitive": False,
            "retry_count": 0
        }
    )
    # 处理重试超限的情况
    if result["retry_count"] >= 2:
        print("最终回答：抱歉，该问题涉及敏感内容，无法提供回答。")
    else:
        print("最终回答：", result["answer"])
```
