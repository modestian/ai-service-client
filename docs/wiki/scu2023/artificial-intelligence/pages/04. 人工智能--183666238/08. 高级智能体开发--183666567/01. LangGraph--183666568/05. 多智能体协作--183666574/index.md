---
title: "05. 多智能体协作"
confluence_page_id: 183666574
confluence_url: https://wiki.suncaper.net/pages/viewpage.action?pageId=183666574
version: 1
updated_at: 2026-07-05T14:33:26.798Z
---
多智能体系统通过**角色分工**和**消息传递**实现复杂任务。每个智能体（Agent）作为独立节点，负责特定功能（如“规划师”“执行者”“总结者”），通过状态共享和条件边（Conditional Edges）实现动态协作。

### **实现步骤**

#### **1. 定义状态（State）**

状态需包含所有智能体共享的信息（如用户输入、中间结果、协作历史）：


```text
from typing import TypedDict, List
from langgraph.graph import StateGraph, END

class MultiAgentState(TypedDict):
    user_input: str          # 用户原始问题
    plan: str                # 规划师生成的任务计划
    execution_result: str    # 执行者返回的结果
    final_answer: str        # 总结者生成的最终回答


```


#### **2. 定义智能体节点（Nodes）**

每个节点对应一个智能体，负责特定任务：


```text
# 智能体1：规划师（生成任务执行计划）
def planner_agent(state: MultiAgentState) -> MultiAgentState:
    plan = f"针对问题 '{state['user_input']}'，需执行以下步骤：1. 分析问题；2. 调用工具获取数据；3. 整理结果。"
    return {"plan": plan}

# 智能体2：执行者（执行计划，调用工具）
def executor_agent(state: MultiAgentState) -> MultiAgentState:
    # 模拟工具调用（实际可替换为LangChain工具或API）
    execution_result = f"已执行计划：{state['plan']}，获取到数据：示例结果"
    return {"execution_result": execution_result}

# 智能体3：总结者（生成最终回答）
def summarizer_agent(state: MultiAgentState) -> MultiAgentState:
    final_answer = f"用户问题：{state['user_input']}\n执行结果：{state['execution_result']}\n最终结论：已完成任务。"
    return {"final_answer": final_answer}


```


#### **3. 构建多智能体图（Graph）**

通过`StateGraph`连接智能体节点，定义协作顺序：


```text
# 初始化图
graph = StateGraph(MultiAgentState)

# 添加智能体节点
graph.add_node("planner", planner_agent)       # 规划师节点
graph.add_node("executor", executor_agent)     # 执行者节点
graph.add_node("summarizer", summarizer_agent) # 总结者节点

# 定义协作流程：planner → executor → summarizer → 结束
graph.set_entry_point("planner")  # 入口为规划师
graph.add_edge("planner", "executor")
graph.add_edge("executor", "summarizer")
graph.add_edge("summarizer", END)

# 编译图
multi_agent_app = graph.compile()


```


#### **4. 运行多智能体系统**

输入初始状态，执行协作流程：


```text
# 运行多智能体工作流
result = multi_agent_app.invoke(initial_state)

# 输出最终结果
print("最终回答：", result["final_answer"])


```


#### **5.条件分支（Conditional Edges）**

根据中间结果动态选择智能体，


```text
# 条件函数：判断是否需要重新规划
def should_replan(state: MultiAgentState) -> str:
    if "错误" in state["execution_result"]:
        return "planner"  # 执行失败，返回规划师重新规划
    else:
        return "summarizer"  # 执行成功，进入总结环节

# 修改边为条件边
graph.add_conditional_edges("executor", should_replan)


```


#### **6.并行执行（Parallel Nodes）**


```text
from langgraph.graph import START

# 新增两个并行执行的智能体
def data_fetcher(state: MultiAgentState) -> MultiAgentState:
    return {"data": "获取到数据A"}

def analysis_agent(state: MultiAgentState) -> MultiAgentState:
    return {"analysis": "分析结果B"}

# 添加并行节点
graph.add_node("data_fetcher", data_fetcher)
graph.add_node("analysis_agent", analysis_agent)

# 从START同时指向两个并行节点
graph.add_edge(START, "data_fetcher")
graph.add_edge(START, "analysis_agent")

# 合并结果到下一步
graph.add_edge("data_fetcher", "executor")
graph.add_edge("analysis_agent", "executor")


```
