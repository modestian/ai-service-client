---
title: "04. LangChain"
confluence_page_id: 184582182
confluence_url: https://wiki.suncaper.net/display/scu2023/04.+LangChain
version: 1
updated_at: 2026-07-07T16:26:52.252Z
---
官网地址：[https://www.langchain.com/langchain](https://www.langchain.com/langchain)

官网文档：[https://python.langchain.com/docs/introduction/](https://python.langchain.com/docs/introduction/)

中文文档：[https://langchain-doc.cn/](https://langchain-doc.cn/)

API文档：[https://python.langchain.com/api_reference/](https://python.langchain.com/api_reference/)

github地址：[https://github.com/langchain-ai/langchain](https://github.com/langchain-ai/langchain)

**1、介绍LangChain **

**1.1 什么是LangChain **

LangChain是 **2022年10月 **，由哈佛大学的 **Harrison Chase **（哈里森·蔡斯）发起研发的一个开源框架，用于开发由大语言模型（LLMs）驱动的应用程序。比如，搭建“智能体”（Agent）、问答系统（QA）、对话机器人、文档搜索系统、企业私有知识库等。

LangChain ≠ LLMs

LangChain 之于 LLMs，类似 Spring 之于 Java

LangChain 之于 LLMs，类似 Django、Flask 之于 Python

顾名思义，LangChain中的“Lang”是指language，即⼤语⾔模型，“Chain”即“链”，也就是将⼤模型与外部数据&各种组件连接成链，以此构建AI应⽤程序。

**1.2 有哪些大模型应用开发框架呢？ **

截止到2025年，GitHub统计数据：

![](https://wiki.suncaper.net/download/attachments/184582182/image-2026-2-25_9-33-35.png?version=1&modificationDate=1783441612275&api=v2)

**LangChain **：这些工具里出现最早、最成熟的，适合复杂任务分解和单智能体应用**LlamaIndex **：专注于高效的索引和检索，适合 RAG 场景。（注意不是Meta开发的）

**LangChain4J **：LangChain还出了Java、JavaScript（**LangChain.js**）两个语言的版本，LangChain4j的功能略少于LangChain，但是主要的核心功能都是有的

**SpringAI/SpringAI Alibaba **：有待进一步成熟，此外只是简单的对于一些接口进行了封装

**SemanticKernel **：也称为sk，微软推出的，对于C#同学来说，那就是5颗星

**1.3 为什么需要LangChain？ **

**问题1：LLMs用的好好的，干嘛还需要LangChain？ **

在大语言模型（LLM）如 ChatGPT、Claude、DeepSeek 等快速发展的今天，开发者不仅希望能“使用”这些模型，还希望能 **将它们灵活集成到自己的应用中 **，实现更强大的对话能力、检索增强生成（RAG）、工具调用（Tool Calling）、多轮推理等功能。

![](https://wiki.suncaper.net/download/attachments/184582182/image-2026-2-25_9-34-40.png?version=1&modificationDate=1783441612283&api=v2)

LangChain 为更方便解决这些问题，而生的。比如：大模型默认不能联网，如果需要联网，用

langchain。

**问题2：我们可以使用GPT 或GLM4 等模型的API进行开发，为何需要LangChain这样的框架？ **

不使用LangChain，确实可以使用GPT 或GLM4 等模型的API进行开发。比如，搭建“智能体”（Agent）、问答系统、对话机器人等复杂的 LLM 应用。但使用LangChain的好处：

**简化开发难度**：更简单、更高效、效果更好

**学习成本更低**：不同模型的API不同，调用方式也有区别，切换模型时学习成本高。使用LangChain，可以以统一、规范的方式进行调用，有更好的移植性。

**现成的链式组装**：LangChain提供了一些 **现成的链式组装 **，用于完成特定的高级任务。让复杂的逻辑变得 **结构化、易组合、易扩展**

**![](https://wiki.suncaper.net/download/attachments/184582182/image-2026-2-25_9-35-45.png?version=1&modificationDate=1783441612292&api=v2)**

**问题3：LangChain 提供了哪些功能呢？ **

LangChain 是一个帮助你构建 LLM 应用的 **全套工具集 **。这里涉及到prompt 构建、LLM 接入、记忆管理、工具调用、RAG、智能体开发等模块。

**1.4 LangChain的使用场景 **

学完LangChain，如下类型的项目，大家都可以实现：

![](https://wiki.suncaper.net/download/attachments/184582182/image-2026-2-25_9-36-34.png?version=1&modificationDate=1783441612301&api=v2)
