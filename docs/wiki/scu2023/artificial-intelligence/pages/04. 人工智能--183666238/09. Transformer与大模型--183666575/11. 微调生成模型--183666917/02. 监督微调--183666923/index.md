---
title: "02. 监督微调"
confluence_page_id: 183666923
confluence_url: https://wiki.suncaper.net/pages/viewpage.action?pageId=183666923
version: 1
updated_at: 2026-07-05T14:33:32.835Z
---
在大规模数据集上对模型进行预训练的目的是使其理解并生成符合语法和语义的语言。在这个过程中，模型学会补全输入短语，如图12-4所示。

![](https://wiki.suncaper.net/download/attachments/183666923/image-2025-7-13_14-15-44.png?version=1&modificationDate=1783262013016&api=v2)

这个例子也说明模型并未被训练来遵循指令，它会尝试补全问题而不是回答问题（见图12-5）​。

![](https://wiki.suncaper.net/download/attachments/183666923/image-2025-7-13_14-16-23.png?version=1&modificationDate=1783262013006&api=v2)

我们可以通过微调，使这个基座模型适配某些特定用例，比如遵循指令。

## 一、全量微调

最常见的微调方式是全量微调。与预训练LLM类似，全量微调过程涉及更新模型的所有参数，使其符合目标任务的要求。二者的主要区别在于，全量微调使用的是较小但已标注的数据集，而预训练是在没有任何标注的大型数据集上完成的（见图12-6）​。

![](https://wiki.suncaper.net/download/attachments/183666923/image-2025-7-13_14-17-1.png?version=1&modificationDate=1783262012997&api=v2)

你可以使用任何标注数据进行全量微调，这种灵活性使其成为学习领域特定表示的绝佳技术。为了让LLM遵循指令，我们需要问答数据，这是一种指令数据。如图12-7所示，指令数据包含用户的指令和相应的答案。

![](https://wiki.suncaper.net/download/attachments/183666923/image-2025-7-13_14-17-19.png?version=1&modificationDate=1783262012988&api=v2)

在全量微调期间，模型接收输入（指令）并对输出（回复）进行下一个词元预测。这样，模型就不会生成新的问题，而是会遵循指令。

## 二、参数高效微调

更新模型的所有参数虽然可能显著提升模型的性能，但也有一些缺点，如训练成本高、训练时间长，并且需要大量存储空间等。为了解决这些问题，研究人员开始关注参数高效微调(parameter-efficient fine-tuning，PEFT)方法，这种方法旨在以更高的计算效率微调预训练模型。

### 2.1 适配器

适配器(adapter)是许多基于PEFT的技术的核心组件。使用适配器的方案是，在Transformer内部引入一组额外的模块化组件，通过微调这些组件来提升模型在特定任务上的性能，而无须微调模型的所有权重。这节省了大量时间和计算资源。

适配器是在论文“Parameter-Efficient Transfer Learning for NLP”中提出的。该论文表明，仅微调BERT模型的3.6%的参数即可在特定任务上取得与微调全部模型权重相当的性能[插图]。​（这些参数通过适配器模块添加，并基于原始BERT模型进行了压缩处理。​）在GLUE基准测试中，论文展示的性能与全量微调的性能差距不到0.4%。如图12-8所示，在单个Transformer块中，该论文提出的架构将适配器分别放置在自注意力层和前馈神经网络层之后。

![](https://wiki.suncaper.net/download/attachments/183666923/image-2025-7-13_14-19-2.png?version=1&modificationDate=1783262012979&api=v2)

然而，仅仅改变一个Transformer块是不够的，事实上，这些适配器被添加到了模型的每个Transformer块中，如图12-9所示。

通过观察模型中所有适配器组件的分布，我们可以清晰地看到单个适配器的结构，如图12-10所示。每个适配器可以专注于不同的任务，例如适配器1可以专门用于医疗文本分类，而适配器2可以专门用于命名实体识别。你可以从AdapterHub下载领域专用的适配器。

![](https://wiki.suncaper.net/download/attachments/183666923/image-2025-7-13_14-20-20.png?version=1&modificationDate=1783262012970&api=v2)

![](https://wiki.suncaper.net/download/attachments/183666923/image-2025-7-13_14-20-35.png?version=1&modificationDate=1783262012958&api=v2)

论文“AdapterHub: A Framework for Adapting Transformers”提出了AdapterHub这个中央仓库，可以分享适配器。早期的许多适配器专注于BERT架构。近期，适配器已被应用到文本生成Transformer中，比如论文“LLaMA-Adapter: Efficient Fine-tuning of Language Models with Zero-init Attention”中有相关阐述。

### 2.2 低秩适配

作为适配器的替代方案，低秩适配(low-rank adaptation，LoRA)被引入。当前，LoRA是一种应用广泛且有效的参数高效微调技术。与适配器类似，LoRA也只需要更新少量参数。如图12-11所示，它创建了基座模型的一个小型子集来进行微调，而没有向模型添加新层。

![](https://wiki.suncaper.net/download/attachments/183666923/image-2025-7-13_15-27-38.png?version=1&modificationDate=1783262012946&api=v2)

与适配器类似，由于只需要更新基座模型的一小部分，这种子集方法使得微调速度更快。我们通过用较小的矩阵近似原始LLM中的大矩阵来创建这个参数子集。然后，我们可以微调这些较小的矩阵，以替代直接微调原始的大矩阵。下面以图12-12所示的10×10矩阵为例进行介绍。

![](https://wiki.suncaper.net/download/attachments/183666923/image-2025-7-13_15-28-18.png?version=1&modificationDate=1783262012937&api=v2)

我们可以构造两个较小的矩阵，将它们相乘可以重构一个10×10的矩阵。这将显著提高效率，因为我们现在只需使用20（10加10）个权重，而不是100（10乘以10）个权重，如图12-13所示。

![](https://wiki.suncaper.net/download/attachments/183666923/image-2025-7-13_15-28-38.png?version=1&modificationDate=1783262012928&api=v2)

在训练过程中，我们只需要更新这些较小的矩阵，而无须对全部权重进行更新。然后，将更新后的变化矩阵（较小的矩阵）与冻结的全部权重组合在一起，如图12-14所示。

![](https://wiki.suncaper.net/download/attachments/183666923/image-2025-7-13_15-28-55.png?version=1&modificationDate=1783262012918&api=v2)

你可能会怀疑，使用适配器或LoRA方法会导致性能下降。确实如此。那么这种效率与性能的权衡在什么情况下是有意义的呢？

“Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning”等论文证明，语言模型“具有非常低的内在维度”(have a very low intrinsicdimension)[插图]。这意味着我们可以找到能够近似LLM中巨大矩阵的低秩表示。例如，像GPT-3这样具有1750亿个参数的模型，在其96个Transformer块中，每一个Transformer块的内部都有一个12288×12288的权重矩阵，这意味着每个Transformer块有1.5亿个参数。如果我们能成功地将该矩阵适配到秩为8，那么每个块只需要两个12288×8的权重矩阵，也就是9.8万个参数。正如之前引用的论文“LoRA: Low-Rank Adaptation of Large Language Models”所解释的那样，这在速度、存储和计算方面大幅降低了成本。

这种低秩表示具有非常大的灵活性，它允许我们选择基座模型的特定部分进行微调。例如，我们可以只微调每个Transformer块中的查询(query)权重矩阵和值(value)权重矩阵。

### 2.3 压缩模型以实现（更）高效的训练

我们可以通过降低模型原始权重的内存需求来进一步提升LoRA的效率，然后将这些权重投影到较小的矩阵。LLM的权重是具有特定精度的数值，可以用float64或float32等位数来表示。如图12-15所示，如果我们减少表示数值的位数，结果的精度就会降低。然而，减少位数也意味着降低该模型的内存需求。

![](https://wiki.suncaper.net/download/attachments/183666923/image-2025-7-13_15-30-44.png?version=1&modificationDate=1783262012909&api=v2)

我们希望通过量化，在减少表示权重的位数的同时，仍然能够准确表示原始的权重值。然而，如图12-16所示，当直接将高精度值映射为低精度值时，多个高精度值可能被映射为相同的低精度值。

![](https://wiki.suncaper.net/download/attachments/183666923/image-2025-7-13_15-31-1.png?version=1&modificationDate=1783262012897&api=v2)

QLoRA（LoRA的量化版本）的作者发现了一种方法，可以在高位数精度和低位数精度之间进行转换，同时不会与原始权重产生太大差异。

QLoRA使用分块量化的方法将某些高精度值块映射为低精度值。QLoRA并不是直接将高精度值映射为低精度值，而是创建额外的块来量化相似的权重。如图12-17所示，这样可以用低精度准确地表示这些值。

![](https://wiki.suncaper.net/download/attachments/183666923/image-2025-7-13_15-31-55.png?version=1&modificationDate=1783262012888&api=v2)

神经网络的一个良好特性是其值通常在-1和1之间呈正态分布。这个特性允许我们根据权重的相对密度将原始权重分配到较低的位数，如图12-18所示。因为考虑了权重的相对频率，所以权重之间的映射更加高效。这也减少了离群点带来的问题。

![](https://wiki.suncaper.net/download/attachments/183666923/image-2025-7-13_15-32-12.png?version=1&modificationDate=1783262012881&api=v2)

结合分块量化，这种标准化过程能够实现用低精度值准确地表示高精度值，同时LLM的性能只会略微降低。因此，我们可以从16位浮点数表示转换到仅需4位标准化浮点数表示。4位标准化浮点数表示显著降低了LLM在训练过程中的内存需求。请注意，LLM的量化通常对推理也很有帮助，因为量化后的LLM体积更小，所以需要的显存更少。

还有一些更优雅的方法可以进一步优化这一过程，比如双重量化和分页优化器。你可以在前面提到的关于QLoRA的论文“QLoRA: Efficient Finetuning of Quantized LLMs” 中了解更多的相关内容。博客文章“A Visual Guide to Quantization”是关于量化的完整指南，且高度可视化。
