---
title: "02. 词元（Token）与嵌入（Embedding）"
confluence_page_id: 183666642
confluence_url: https://wiki.suncaper.net/pages/viewpage.action?pageId=183666642
version: 1
updated_at: 2026-07-05T14:33:27.759Z
---
词元（Tokens）和嵌入（Embeddings）是使用大型语言模型（LLM）的两个核心概念。正如我们在第一章中所见，它们不仅对于理解语言 AI 的历史至关重要，而且，如果我们对词元和嵌入没有一个清晰的认识，我们就无法清楚地了解 LLM 是如何工作的、它们是如何构建的，以及它们未来将走向何方，如图 2-1 所示。

![](https://wiki.suncaper.net/download/attachments/183666642/image-2025-7-4_13-18-2.png?version=1&modificationDate=1783262007782&api=v2)

*图 2-1. 语言模型以称为“词元”的小文本块来处理文本。为了让语言模型计算语言，它需要将词元转换为称为“嵌入”的数字表示。*

在本章中，我们将更深入地探讨什么是词元以及用于驱动 LLM 的词元化方法。然后，我们将深入研究在现代 LLM 出现之前著名的 word2vec 嵌入方法，并了解它如何扩展词元嵌入的概念，以构建为我们日常使用的许多应用程序提供支持的商业推荐系统。最后，我们从词元嵌入转向句子或文本嵌入，即整个句子或文档可以用一个向量来表示——这使得本书第二部分中介绍的语义搜索和主题建模等应用成为可能。

- [01. LLM 的词元化（Tokenization）](01. LLM 的词元化（Tokenization）--183666644/index.md)
- [02. 词元嵌入（Embedding）](02. 词元嵌入（Embedding）--183666652/index.md)
