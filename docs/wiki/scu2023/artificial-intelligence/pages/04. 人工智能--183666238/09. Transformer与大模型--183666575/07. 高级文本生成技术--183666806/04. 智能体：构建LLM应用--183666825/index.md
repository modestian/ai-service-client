---
title: "04. 智能体：构建LLM应用"
confluence_page_id: 183666825
confluence_url: https://wiki.suncaper.net/pages/viewpage.action?pageId=183666825
version: 1
updated_at: 2026-07-05T14:33:31.136Z
---
目前我们构建的系统均按照预设流程执行操作。LLM最具突破性的发展方向在于其自主决策能力。这类能够自主规划行动及其序列的系统被称为智能体(agent)，其核心在于利用语言模型自主制定行动决策。

智能体系统整合了我们已掌握的各项技术（包括模型输入/输出、链式架构和记忆模块）​，并通过两大核心组件实现功能扩展：

- **工具(tool)**：赋予智能体完成自身无法独立处理的任务的能力。
- **智能体类型(agent type)**：规划行动及工具使用策略的决策框架。

相较于传统链式架构，智能体展现出更强大的行为逻辑：可自主创建目标实现路径，具备自我纠错能力，并能通过工具与现实世界进行交互。这些特性使得智能体能够完成超越单个LLM能力边界的复杂任务。

例如，LLM在数学问题上的表现一直为人诟病，经常连简单的数学任务都无法正确解决。但当我们为其配备计算器工具时，它们的数学能力便得到显著提升。如图7-14所示，智能体的核心原理在于不仅利用LLM理解用户查询，更赋予其自主选择调用工具的能力。

![](https://wiki.suncaper.net/download/attachments/183666825/image-2025-7-11_16-53-4.png?version=1&modificationDate=1783262011204&api=v2)

在此场景中，我们期望LLM在执行数学任务时调用计算器工具。试想，若进一步为LLM集成搜索引擎、天气API等数十种工具，其功能边界将得到革命性拓展。

换言之，基于LLM构建的智能体可发展为强大的通用问题解决平台。虽然工具本身至关重要，但智能体系统的核心驱动力源自名为ReAct（reasoning and acting，推理与行动）的创新框架。

## 一、智能体的核心机制：推进式推理

ReAct框架创造性地融合了行为决策中的两大要素——推理与行动。正如第5章深入探讨的，LLM展现出了卓越的逻辑推理能力。

然而在行动维度，LLM无法像人类般直接与环境交互。为此，我们需要为其配置特定工具（如天气预报API）​，并通过文本指令约定工具调用规范。ReAct的精妙之处在于建立了推理与行动的动态反馈机制：推理指导行动决策，行动结果“反哺”推理进程。在具体实现中，系统通过以下三阶段的循环迭代完成认知闭环：

- 思考(thought)
- 行动(action)
- 观察(observation)

如图7-15所示，系统首先要求LLM根据输入提示词生成思考——即对后续行动方案及其依据的说明。随后基于思考触发行动（通常调用外部工具，如计算器或搜索引擎）​，最终通过观察环节将工具的输出结果提炼后反馈给LLM。

![](https://wiki.suncaper.net/download/attachments/183666825/image-2025-7-11_16-55-20.png?version=1&modificationDate=1783262011194&api=v2)

以实际应用为例，当一名欧洲用户在美国度假期间查询MacBook Pro的价格时，智能体不仅需要获取美元标价，还需将其转换为欧元以满足欧洲用户的认知习惯。

如图7-16所示，智能体首先会通过互联网检索MacBook Pro的当前市场价格。具体检索结果可能因搜索引擎而异，可能得到单个或多个报价信息。在获得美元标价后，假设已知汇率，系统将使用计算器执行美元兑欧元的换算操作。

![](https://wiki.suncaper.net/download/attachments/183666825/image-2025-7-11_16-56-2.png?version=1&modificationDate=1783262011183&api=v2)

该机制的核心在于智能体对思考（决策依据）​、行动（操作指令）及观察（执行结果）的完整记录。这种思考、行动与观察的循环往复，最终生成智能体的输出。

## 二、Langchain的ReAct实现

为演示LangChain框架中智能体的运作机制，我们将搭建一个集成网络信息检索与数学运算能力的处理流程。此类自主决策系统通常需要搭载性能强劲的LLM，方能准确解析并执行复杂的操作指令。

前文所用的LLM尚不足以支撑此类复杂任务。因此我们选用OpenAI的GPT-3.5模型，该模型在遵循多步骤操作指令方面展现出更优异的性能：


```text
import os
from langchain_openai import ChatOpenAI
# 使用LangChain加载OpenAI的LLM
os.environ["OPENAI_API_KEY"] = "MY_KEY"
openai_llm = ChatOpenAI(model_name="gpt-3.5-turbo", temperature=0)
```


虽然本章前文所用的LLM不足以运行此示例，但这并不意味着只有OpenAI的LLM具备这种能力。事实上，实际应用中存在更强大的LLM，但这些模型需要消耗更多的计算资源与更大的显存容量。LLM以本地部署的LLM为例，同一模型系列通常会提供不同参数量级的版本——模型规模的扩大会直接带来性能提升。为将计算资源需求控制在最低限度，本章前文示例中特别选用了参数量较少的模型版本。

值得注意的是，随着生成模型技术的持续演进，较小规模的LLM也在快速进步。当某天这类参数量级的模型能完美运行这里的示例时，我们无须感到意外。

完成智能体模板的定义后，接下来需要明确其应当遵循的ReAct流程步骤：


```text
# 创建ReAct模板
react_template = """Answer the following questions as best you can. You have access to the following tools:
{tools}
Use the following format:
Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question
Begin!
Question: {input}
Thought:{agent_scratchpad}"""
prompt = PromptTemplate(
    template=react_template,
    input_variables=["tools", "tool_names", "input", "agent_scratchpad"]
)
```


该模板展示了如何从问题出发，逐步生成中间思考、行动及观察结果的完整流程。

为实现LLM与外部世界的交互，我们需要明确其可调用的工具列表：


```text
from langchain.agents import load_tools, Tool
from langchain.tools import DuckDuckGoSearchResults
# 你可以创建工具传递给智能体
search = DuckDuckGoSearchResults()
search_tool = Tool(
    name="duckduck",
    description="A web search engine. Use this to as a search engine for general queries.",
    func=search.run,
)
# 准备工具
tools = load_tools(["llm-math"], llm=openai_llm)
tools.append(search_tool)
```


这些工具包括DuckDuckGo搜索引擎，以及一个能够访问基础计算器的数学工具。最后，我们创建ReAct智能体并将其传递给AgentExecutor，该组件将负责执行以下步骤：


```text
from langchain.agents import AgentExecutor, create_react_agent
# 构建ReAct智能体
agent = create_react_agent(openai_llm, tools, prompt)
agent_executor = AgentExecutor(
    agent=agent, tools=tools, verbose=True, handle_parsing_errors=True
)
```


为验证智能体能否正常运行，我们沿用先前的示例，即通过查询MacBook Pro的价格进行测试：


```text
# MacBook Pro的价格是多少？
agent_executor.invoke(
    {
        "input": "What is the current price of a MacBook Pro in USD? How much would it cost in EUR if the exchange rate is 0.85 EUR for 1 USD."
    }
)
```


在执行过程中，模型会生成多个中间步骤，如图7-17所示。

![](https://wiki.suncaper.net/download/attachments/183666825/image-2025-7-11_17-1-15.png?version=1&modificationDate=1783262011174&api=v2)

这些中间步骤揭示了模型处理ReAct模板的具体机制，并列出了其所调用的工具。这使我们能够有效调试问题，同时验证智能体是否正确使用了工具。

完成后，模型给出如下输出：


```text
{'input': 'What is the current price of a MacBook Pro in USD? How much would
it cost in EUR if the exchange rate is 0.85 EUR for 1 USD?',
 'output': 'The current price of a MacBook Pro in USD is $2,249.00. It would
cost approximately 1911.65 EUR with an exchange rate of 0.85 EUR for 1 USD.'}
```


考虑到智能体可使用的工具较为有限，其表现已足够令人惊艳。仅凭搜索引擎与计算器，智能体便能准确输出答案。

但答案的准确性仍需审慎考量。通过赋予智能体这种相对自主的行为，我们并未介入中间步骤的验证环节，这意味着人类并未参与输出质量或推理逻辑的有效性判断。

这种两面性要求我们在系统设计中建立可靠性保障机制。例如，可要求智能体返回查询MacBook Pro价格时引用的网站URL，或在每个操作步骤后增加结果正确性确认环节。
