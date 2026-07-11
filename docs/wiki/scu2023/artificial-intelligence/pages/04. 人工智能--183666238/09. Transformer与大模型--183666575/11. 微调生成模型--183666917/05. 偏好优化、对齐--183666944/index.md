---
title: "05. 偏好优化、对齐"
confluence_page_id: 183666944
confluence_url: https://wiki.suncaper.net/pages/viewpage.action?pageId=183666944
version: 1
updated_at: 2026-07-05T14:33:33.206Z
---
尽管模型现在已经能够遵循指令，但我们可以通过最后的训练来进一步改进其行为，使其与我们期望它在不同场景中的表现保持一致。例如，当我们问“什么是LLM”时，我们可能更倾向于得到一个详细描述LLM内部机制的答案，而不是“它是一个LLM”​，不做进一步解释。那么，究竟如何将我们（人类）对一个答案优于另一个答案的偏好与LLM的输出对齐呢？

首先，回想一下LLM接收输入提示词并输出生成内容的情景，如图12-21所示。

![](https://wiki.suncaper.net/download/attachments/183666944/image-2025-7-13_15-52-17.png?version=1&modificationDate=1783262013252&api=v2)

我们可以让一个人（偏好评估者）评估模型生成内容的质量。假设他给出一个特定分数，比如4（见图12-22）​。

![](https://wiki.suncaper.net/download/attachments/183666944/image-2025-7-13_15-52-32.png?version=1&modificationDate=1783262013241&api=v2)

图12-23展示了基于该分数更新模型的偏好调优步骤。

- 如果分数较高，就更新模型，以鼓励它产生更多这类生成内容。
- 如果分数较低，就更新模型，以抑制它产生这类生成内容。

![](https://wiki.suncaper.net/download/attachments/183666944/image-2025-7-13_15-53-4.png?version=1&modificationDate=1783262013234&api=v2)

和之前一样，我们需要大量训练样本。那么我们能否实现偏好评估自动化呢？是的，我们可以通过训练一个叫作奖励模型(reward model)的模型来实现。
