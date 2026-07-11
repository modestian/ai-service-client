---
title: "04. Human-in-the-loop(人机交互)"
confluence_page_id: 183666573
confluence_url: https://wiki.suncaper.net/pages/viewpage.action?pageId=183666573
version: 1
updated_at: 2026-07-05T14:33:26.777Z
---
人机交互（或称“在循环中”）工作流将人类输入整合到自动化过程中，在关键阶段允许决策、验证或修正。这在**基于 LLM 的应用**中尤其有用，因为基础模型可能会产生偶尔的不准确性。在合规、决策或内容生成等低误差容忍场景中，人类的参与通过允许审查、修正或覆盖模型输出来确保可靠性。

使用案例

基于 LLM 应用中的人机交互工作流的关键使用案例包括：

- 1.审查工具调用：人类可以在工具执行之前审查、编辑或批准 LLM 请求的工具调用。
- 2.验证 LLM 输出：人类可以审查、编辑或批准 LLM 生成的内容。
- 3.提供上下文：使 LLM 能够明确请求人类输入以进行澄清或提供额外细节，或支持多轮对话。

案例：AI Agent处理用户转账请求，当金额超过 **10万元** 时触发人工审批，避免未经授权的大额操作。


```text
from typing import TypedDict
from langgraph.graph import StateGraph, END

class TransferState(TypedDict):
    amount: float = 0.0
    is_approved: bool = False
    status: str = "pending"

def check_amount(state: TransferState) -> TransferState:
    if state["amount"] > 100000:
        state["status"] = "awaiting_approval"
    else:
        state["status"] = "approved"
    return state

def human_approval(state: TransferState) -> TransferState:
    print(f"检测到大额转账（{state['amount']}元），请人工审批：")
    user_input = input("输入 'approve' 批准，'reject' 拒绝：")
    if user_input.lower() == "approve":
        state["is_approved"] = True
        state["status"] = "approved"
    else:
        state["status"] = "rejected"
    return state

def execute_transfer(state: TransferState) -> TransferState:
    if state["status"] == "approved":
        print(f"转账成功：{state['amount']}元")
    else:
        print(f"转账失败：{state['status']}")
    return state

# 条件判断函数
def decide_next_node(state: TransferState) -> str:
    return "human_approval" if state["status"] == "awaiting_approval" else "execute_transfer"

# 1. 初始化流程
workflow = StateGraph(TransferState)

# 2. 添加节点
workflow.add_node("check_amount", check_amount)
workflow.add_node("human_approval", human_approval)
workflow.add_node("execute_transfer", execute_transfer)

# 3. 定义边（核心优化：条件边替代固定边）
workflow.add_conditional_edges(
    "check_amount",
    decide_next_node,
    {
        "human_approval": "human_approval",
        "execute_transfer": "execute_transfer"
    }
)
workflow.add_edge("human_approval", "execute_transfer")  # 审批后→执行转账

# 4. 设置入口点
workflow.set_entry_point("check_amount")

# 5. 编译流程
app = workflow.compile()

# 测试
app.invoke({"amount": 50000})  # 输出：转账成功：50000元
print('============')
app.invoke({"amount": 150000})  # 触发人工审批（输入approve后转账成功）


```
