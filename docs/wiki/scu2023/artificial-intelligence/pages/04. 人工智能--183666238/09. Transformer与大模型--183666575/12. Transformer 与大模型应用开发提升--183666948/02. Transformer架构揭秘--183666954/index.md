---
title: "02. Transformer架构揭秘"
confluence_page_id: 183666954
confluence_url: https://wiki.suncaper.net/pages/viewpage.action?pageId=183666954
version: 1
updated_at: 2026-07-05T14:33:33.505Z
---
## 一、从 RNN 的困境到 Transformer 的诞生

### 1.1 RNN（循环神经网络）

#### 1.1.1 seq2seq框架

seq2seq是一种常见的NLP模型结构，全称是：sequence to sequence，翻译为“序列到序列”。顾名思义：从一个文本序列得到一个新的文本序列。典型的任务有：机器翻译任务，文本摘要任务。谷歌翻译在2016年末开始使用seq2seq模型，并发表了2篇开创性的论文：[Sutskever等2014年发表的Sequence to Sequence Learning with Neural Networks](https://papers.nips.cc/paper/5346-sequence-to-sequence-learning-with-neural-networks.pdf)和[Cho等2014年发表的Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation](http://emnlp2014.org/papers/pdf/EMNLP2014179.pdf)，感兴趣的读者可以阅读原文进行学习。

无论读者是否读过上述两篇谷歌的文章，NLP初学者想要充分理解并实现seq2seq模型很不容易。因为，我们需要拆解一系列相关的NLP概念，而这些NLP概念又是是层层递进的，所以想要清晰的对seq2seq模型有一个清晰的认识并不容易。但是，如果能够把这些复杂生涩的NLP概念可视化，理解起来其实就更简单了。因此，本文希望通过一系列图片、动态图帮助NLP初学者学习seq2seq以及attention相关的概念和知识。

首先看seq2seq干了什么事情？seq2seq模型的输入可以是一个（单词、字母或者图像特征）序列，输出是另外一个（单词、字母或者图像特征）序列。一个训练好的seq2seq模型如下图所示（注释：将鼠标放在图上，图就会动起来）：

![](https://wiki.suncaper.net/download/attachments/183666954/1-seq2seq.gif?version=1&modificationDate=1783262025030&api=v2)

如下图所示，以NLP中的机器翻译任务为例，序列指的是一连串的单词，输出也是一连串单词。

![](https://wiki.suncaper.net/download/attachments/183666954/1-2-translation.gif?version=1&modificationDate=1783262025304&api=v2)

#### 2.1.2 seq2seq细节

将上图中蓝色的seq2seq模型进行拆解，如下图所示：seq2seq模型由编码器（Encoder）和解码器（Decoder）组成。绿色的编码器会处理输入序列中的每个元素并获得输入信息，这些信息会被转换成为一个黄色的向量（称为context向量）。当我们处理完整个输入序列后，编码器把 context向量 发送给紫色的解码器，解码器通过context向量中的信息，逐个元素输出新的序列。

![](https://wiki.suncaper.net/download/attachments/183666954/1-3-encoder-decoder.gif?version=1&modificationDate=1783262024784&api=v2)

由于seq2seq模型可以用来解决机器翻译任务，因此机器翻译被任务seq2seq模型解决过程如下图所示，当作seq2seq模型的一个具体例子来学习。

![](https://wiki.suncaper.net/download/attachments/183666954/1-3-mt.gif?version=1&modificationDate=1783262023931&api=v2)

深入学习机器翻译任务中的seq2seq模型，如下图所示。seq2seq模型中的编码器和解码器一般采用的是循环神经网络RNN（Transformer模型还没出现的过去时代）。编码器将输入的法语单词序列编码成context向量（在绿色encoder和紫色decoder中间出现），然后解码器根据context向量解码出英语单词序列。*关于循环神经网络，本文建议阅读 [Luis Serrano写的循环神经网络精彩介绍](https://www.youtube.com/watch?v=UNmqTiOnRfg).*

![](https://wiki.suncaper.net/download/attachments/183666954/image-2025-7-22_20-49-26.png?version=1&modificationDate=1783262023914&api=v2)

图：context向量对应上图中间浮点数向量。在下文中，我们会可视化这些数字向量，使用更明亮的色彩来表示更高的值，如上图右边所示

如上图所示，我们来看一下黄色的context向量是什么？本质上是一组浮点数。而这个context的数组长度是基于编码器RNN的隐藏层神经元数量的。上图展示了长度为4的context向量，但在实际应用中，context向量的长度是自定义的，比如可能是256，512或者1024。

那么RNN是如何具体地处理输入序列的呢？

1.

假设序列输入是一个句子，这个句子可以由$n$个词表示：$sentence = {w_1, w_2,...,w_n}$。


1.

RNN首先将句子中的每一个词映射成为一个向量得到一个向量序列：$X = {x_1, x_2,...,x_n}$，每个单词映射得到的向量通常又叫做：word embedding。


1.

然后在处理第$t \in [1,n]$个时间步的序列输入$x_t$时，RNN网络的输入和输出可以表示为：$h_{t} = RNN(x_t, h_{t-1})$

  - 输入：RNN在时间步$t$的输入之一为单词$w_t$经过映射得到的向量$x_t$。
  - 输入：RNN另一个输入为上一个时间步$t-1$得到的hidden state向量$h_{t-1}$，同样是一个向量。
  - 输出：RNN在时间步$t$的输出为$h_t$ hidden state向量。


![](https://wiki.suncaper.net/download/attachments/183666954/image-2025-7-22_20-49-47.png?version=1&modificationDate=1783262023907&api=v2)

词之前，需要将单词映射成为向量，通常使用 word embedding 算法来完成。一般来说，我们可以使用提前训练好的 word embeddings，或者在自有的数据集上训练word embedding。为了简单起见，上图展示的word embedding维度是4。上图左边每个单词经过word embedding算法之后得到中间一个对应的4维的向量。

让我们来进一步可视化一下基于RNN的seq2seq模型中的编码器在第1个时间步是如何工作：

![](https://wiki.suncaper.net/download/attachments/183666954/1-6-rnn.gif?version=1&modificationDate=1783262023215&api=v2)

动态图：如图所示，RNN在第2个时间步，采用第1个时间步得到hidden state#10（隐藏层状态）和第2个时间步的输入向量input#1，来得到新的输出hidden state#1。

看下面的动态图，让我们详细观察一下编码器如何在每个时间步得到hidden sate，并将最终的hidden state传输给解码器，解码器根据编码器所给予的最后一个hidden state信息解码处输出序列。注意，最后一个 hidden state实际上是我们上文提到的context向量。

![](https://wiki.suncaper.net/download/attachments/183666954/1-6-seq2seq.gif?version=1&modificationDate=1783262021142&api=v2)

动态图：编码器逐步得到hidden state并传输最后一个hidden state给解码器。

接着，结合编码器处理输入序列，一起来看下解码器如何一步步得到输出序列的l。与编码器类似，解码器在每个时间步也会得到 hidden state（隐藏层状态），而且也需要把 hidden state（隐藏层状态）从一个时间步传递到下一个时间步。

![](https://wiki.suncaper.net/download/attachments/183666954/1-6-seq2seq-decoder.gif?version=1&modificationDate=1783262019267&api=v2)

动态图：编码器首先按照时间步依次编码每个法语单词，最终将最后一个hidden state也就是context向量传递给解码器，解码器根据context向量逐步解码得到英文输出。

### 1.2 RNN 的两大“天生缺陷”

#### 缺陷一：并行计算的噩梦 (Slowness)

**问题描述：**

传统RNN的计算流程具有固有的串行性（Sequential Nature）。它的核心在于，当前时间步的隐藏状态的计算，必须依赖于前一个时间步的隐藏状态以及当前时间步的输入也就是说，每个词（或时间步）的处理都必须在前一个词处理完毕之后才能开始。这种“链式结构”形成了一种严格的依赖关系，即：


![](https://wiki.suncaper.net/download/thumbnails/183666954/image-2025-7-22_21-27-13.png?version=1&modificationDate=1783262019252&api=v2)

其中，f是一个非线性激活函数（例如tanh或ReLU）。

**深入分析与比喻的关联：**
在现代深度学习中，我们通常利用强大的图形处理器（GPU）进行模型训练。GPU之所以强大，就在于它们拥有成千上万个计算核心，能够同时执行大量的独立计算任务，实现高度的并行化。

**比喻的体现：** 文中提到的“一块拥有数千个核心的强大 GPU，它就像一个有数千名工人的工厂”，这形象地描绘了GPU的并行处理能力。然而，“RNN 的工作模式却要求这几千个工人排成一队，一个接一个地干活”，这正是RNN串行计算的真实写照。即使你的GPU拥有强大的并行处理能力，RNN的内部结构也无法充分利用这些资源，因为它无法将一个长序列的计算任务拆分成多个独立的、可以同时进行的部分。

**实际影响：**

-

**训练效率低下：** 对于长序列（如长文本、长语音）或大规模数据集，这种串行计算导致训练时间极长，因为整个序列必须逐个时间步地处理，无法并行加速。


-

**资源浪费：** 大量GPU核心在大部分时间处于空闲状态，等待前一个时间步的计算结果，严重浪费了计算资源。


-

**模型扩展性受限：** 这种慢速特性限制了RNN模型在处理超长序列或需要极高吞吐量的实时系统中的应用。


#### 缺陷二：长期依赖的遗忘症 (Forgetting)

**问题描述：**
RNN的另一个严重缺陷是难以有效地捕捉和记住长距离的依赖关系（Long-Range Dependencies）。在处理长序列时，随着信息在时间步上的不断传递，早期输入的信息会逐渐衰减、被稀释，甚至被后续输入的信息覆盖，导致模型“遗忘”了序列开头的关键信息。

**深入分析与比喻的关联：**
“隐藏状态需要像一个背包一样，携带着从句子开头到结尾的所有重要信息。” 这个比喻非常贴切。在RNN中，每个时间步的隐藏状态理论上应该包含从序列开始到当前时间步的所有相关信息。然而，在实际操作中，由于隐藏状态的维度是固定的，并且信息在每一步更新时都会经过非线性变换和权重矩阵的乘法，这就很容易导致：

-

**梯度消失/爆炸问题：** 在反向传播过程中，梯度在链式法则下不断相乘，如果权重过小，梯度会呈指数级下降（消失），导致模型无法学习到早期输入的影响；如果权重过大，梯度会呈指数级上升（爆炸），导致训练不稳定。虽然梯度裁剪可以缓解爆炸问题，但消失问题依然困扰着长距离依赖的学习。


-

**信息稀释/覆盖：** 即使没有梯度问题，有限维度的隐藏状态也难以承载无限量的历史信息。随着序列变长，新输入的信息不断涌入，旧的信息可能会被“挤出”或其重要性被“冲淡”。


**长句子的例子分析：**
**句子：** “The cat, which for years had been quietly living in the old house on the hill that overlooked the river, was finally napping.”

**问题点：** 动词“was”的单复数形式（单数）必须与句子的主语“cat”（单数）保持一致。

**RNN的困境：**

1.

**距离遥远：** 主语“cat”和动词“was”之间被一个非常长的修饰语从句（"which for years had been quietly living in the old house on the hill that overlooked the river"）隔开。


1.

**信息传递负担：** 当RNN处理到“was”时，它需要回溯到句子开头的“cat”来获取其单复数信息。这意味着，在处理这中间的几十个词时，关于“cat”是单数这一关键信息，必须在隐藏状态中被完好地保留下来。


1.

**遗忘风险：** 对于传统的RNN，在经历如此长的信息传递链后，关于“cat”的单数信息很可能在隐藏状态中已经被稀释、覆盖，变得模糊不清，甚至完全丢失。


**实际影响：**
如果RNN“遗忘”了“cat”的单数属性，它可能会错误地预测“were”而不是“was”，导致输出在语法上是错误的。这对于机器翻译、文本摘要、问答系统等需要理解上下文并生成连贯、准确文本的任务来说是致命的缺陷。模型难以理解长句子的整体语义，从而生成不准确或不自然的文本。

### 1.3 Transformer 的诞生：革命性的解决方案

Transformer 最引人注目的特性之一是，与之前语言处理中广泛使用的**循环神经网络（RNN）架构相比，它们更适合并行计算**。理解这一点是理解 Transformer 效率和扩展能力的关键。

**传统 RNNs 的局限性：**
在 RNNs 中，每个词元（或时间步）的计算都**严格依赖于前一个词元的隐藏状态**。这意味着你必须先计算第一个词元，然后是第二个，以此类推，直到序列结束。这种**固有的顺序依赖性**使得 RNNs 在处理长序列时难以利用现代硬件（如 GPU）的并行处理能力，因为无法同时计算多个词元的隐藏状态。训练 RNNs 往往需要较长的时间，并且随着序列长度的增加，计算效率会急剧下降。

**Transformer 如何实现并行：**
Transformer 模型通过引入**自注意力（Self-Attention）机制**，彻底打破了这种顺序依赖。在 Transformer 的一个前向传播中，**所有输入词元（或至少是当前上下文窗口内的所有词元）的表示可以同时计算**。

1.

**独立输入处理：** 首先，每个输入词元都会被转换为其对应的词元嵌入向量，并添加位置信息（我们将在 2.2.1 节讨论位置嵌入）。这些初始向量是独立的，可以并行地送入 Transformer 模块。


1.

**自注意力机制的并行性：** 这是实现并行的核心。在自注意力层中，每个词元的查询（Query）向量会同时与**所有**其他词元（包括它自身，对于解码器是所有先前词元）的键（Key）向量进行交互，计算它们之间的相关性分数。这个“比较”和“加权”的过程，以及随后将值（Value）向量加权求和以生成每个词元的上下文感知表示，都可以通过**高效的矩阵乘法**来完成。现代 GPU 擅长并行执行大量的矩阵乘法运算。


1.

**无顺序计算瓶颈：** 这意味着在计算某个词元 t 的表示时，**无需等待词元 t-1 的完整计算结果**。所有词元（或至少一个批次内的所有词元）的中间表示都可以并行地计算出来。


我们可以在图 中看到这些单独的处理轨道或流：每个词元都通过其自己的计算流进行处理，但这些流之间在注意力步骤中会并行地进行信息交互。

![](https://wiki.suncaper.net/download/attachments/183666954/image-2025-7-4_15-8-50.png?version=1&modificationDate=1783262019243&api=v2)

## 三、自注意力机制（Self-Attention）

“Attention Is All You Need”是 2017 年发表的开创性论文标题，它引入了 Transformer 架构，并证明了仅仅依靠注意力机制，就可以在机器翻译等任务上超越循环神经网络（RNN）和卷积神经网络（CNN）。这篇论文强调了注意力机制在捕获长距离依赖和实现并行计算方面的卓越能力。

注意力机制最精简的版本如图 3-15 所示。它显示了多个词元位置进入注意力层；最后一个是当前正在处理的位置（粉色箭头）。注意力机制作用于该位置的输入向量。它将上下文中的相关信息整合到它为该位置产生的输出向量中。

![](https://wiki.suncaper.net/download/attachments/183666954/image-2025-7-4_15-15-24.png?version=1&modificationDate=1783262019235&api=v2)

*下图. 对注意力的一个简化框架：一个输入序列和一个正在处理的当前位置。由于我们主要关心这个位置，该图展示了一个输入向量和一个根据注意力机制整合了序列中先前元素信息的输出向量。*

注意力机制的核心在于其**动态权重分配**的能力，这主要通过两个主要步骤完成：

1.

**相关性评分（Scoring Relevance）**：计算当前正在处理的词元（我们称之为“查询词元”）与输入序列中所有其他词元（我们称之为“键词元”）之间的相似度或相关性。这个相似度会得到一个分数。


1.

**信息整合（Information Aggregation）**：使用这些相关性分数作为权重，对所有“值词元”的信息进行加权求和。得分越高的词元，其对应的值信息在最终输出向量中所占的权重越大。


下图展示了这两个步骤。

![](https://wiki.suncaper.net/download/attachments/183666954/image-2025-7-4_15-15-42.png?version=1&modificationDate=1783262019227&api=v2)

*图 . 注意力由两个主要步骤组成：为每个位置进行相关性评分，然后根据这些分数整合信息。*

为了赋予 Transformer 更广泛的注意力能力，注意力机制被复制并并行执行多次。这些并行的注意力应用中的每一个都构成一个**注意力头（attention head）**。这增加了模型对输入序列中复杂模式的建模能力，这些模式需要同时关注不同的模式。

下图直观地展示了注意力头如何并行运行，其前有一个信息拆分的步骤，其后有一个整合所有头结果的步骤。

![](https://wiki.suncaper.net/download/attachments/183666954/image-2025-7-4_15-16-7.png?version=1&modificationDate=1783262019218&api=v2)

*图 . 通过并行执行多次注意力，我们获得了更好的 LLM，从而增加了模型关注不同类型信息的能力。*

### 2.1、注意力是如何计算的

让我们深入了解在一个注意力头内部，注意力是如何通过 **查询（Query）、键（Key）和值（Value）** 这三个核心概念进行计算的。

在开始计算之前，我们需要明确以下几点作为起始位置：

-

**目标：** 注意力层（对于一个生成式 LLM）正在为序列中的**当前位置**处理注意力，以生成一个能够融入先前所有上下文信息的新表示。


-

**输入：** 该层的输入是序列中**所有词元的向量表示**。这些向量最初是词元嵌入，但在此之前已经经过了其他 Transformer 模块的处理，因此它们已经包含了丰富的语义信息。


为了实现信息整合，训练过程会为每个注意力头学习三个独立的**线性投影矩阵**（或权重矩阵）。这些矩阵用于将输入的词元表示分别投影到三个不同的子空间，从而产生：

1.

**查询（Query, Q）向量**：可以直观地理解为“**我正在寻找什么信息？**”或者“我（当前词元）在问什么？”。它代表了当前词元对上下文信息的需求。


1.

**键（Key, K）向量**：可以直观地理解为“**我有什么信息可以提供？**”或者“我（某个词元）有什么可以回答的？”。它代表了序列中每个词元所能提供的“索引”或“标签”，用于与查询进行匹配。


1.

**值（Value, V）向量**：可以直观地理解为“**我的信息内容是什么？**”或者“我的实际内容是什么？”。它包含了序列中每个词元实际的、需要被整合的语义信息。


下图显示了在注意力计算开始前所有这些组件的起始位置。为简单起见，我们只看一个注意力头，因为其他头的计算方式相同，只是使用它们各自的投影矩阵。

![](https://wiki.suncaper.net/download/attachments/183666954/image-2025-7-4_15-17-8.png?version=1&modificationDate=1783262019210&api=v2)

*图 3-18. 在开始自注意力计算之前，我们有该层的输入以及用于查询、键和值的投影矩阵。*

注意力计算首先将所有输入词元（X）与这些投影矩阵（WQ, WK, WV）相乘，以创建三个新的矩阵：**查询矩阵（Q），键矩阵（K）和值矩阵（V）**。这些矩阵包含了输入词元的信息，这些信息被投影到三个不同的空间中，以帮助执行注意力的两个步骤：

-

**相关性评分**（Q 与 K 交互）


-

**信息整合**（分数与 V 交互）


图 3-19 展示了这三个新矩阵，以及这三个矩阵的最后一行如何与当前位置相关联，而其上方的行则与先前位置相关联。

![](https://wiki.suncaper.net/download/attachments/183666954/image-2025-7-4_15-18-5.png?version=1&modificationDate=1783262019202&api=v2)

*图 3-19. 注意力是通过查询、键和值矩阵的相互作用来实现的。这些矩阵是通过将层的输入与投影矩阵相乘产生的。*

### 2.2、自注意力：相关性评分

在生成式 Transformer 中，我们一次生成一个词元。这意味着我们一次处理一个位置。因此，这里的注意力机制只关心这一个位置，以及如何从所有先前位置中提取相关信息来丰富当前位置的表示。

**相关性评分**步骤是通过将**当前位置的查询向量（Query）与所有先前位置（包括当前位置，但在解码器中通常通过掩码排除未来位置）的键矩阵（Keys）进行点积运算来完成的。这个点积操作衡量了当前查询与每个键的相似度或“兼容性”**。点积结果越大，表示当前词元与该先前词元越相关。

为了防止点积结果过大（尤其是在高维空间中），通常会将结果除以键向量维度的平方根（sqrt(d_k)），这被称为**缩放点积（Scaled Dot-Product）**。

Score(Query, Key) = Query ⋅ Key / sqrt(d_k)

接下来，这些原始分数会通过一个 **Softmax 操作**。Softmax 函数将所有分数转换为一个概率分布，使得它们的总和为 1。这些归一化后的概率就是我们所说的**注意力权重（Attention Weights）**。这些权重直观地表示了当前词元在生成其自身新表示时，对每个先前词元应给予多少“关注”或“重要性”。

![](https://wiki.suncaper.net/download/attachments/183666954/image-2025-7-4_15-18-38.png?version=1&modificationDate=1783262019193&api=v2)

*图 3-20. 对先前词元的相关性评分是通过将与当前位置关联的查询与键矩阵相乘来完成的。*

### 2.3、自注意力：整合信息

现在我们有了每个先前词元对当前词元的相关性分数（即注意力权重）。在**信息整合**步骤中，我们将与每个词元相关联的**值向量（Value）**乘以它对应的注意力权重。这个乘法操作的意义是，根据该词元的“重要性”（由注意力权重决定）来衡量其“信息内容”（由值向量表示）。

最后，将所有这些**加权后的值向量相加**，就产生了该注意力步骤的最终输出。这个输出向量是当前词元的一个**全新的、上下文感知表示**。它已经融合了来自所有相关先前词元的信息，其中每个先前词元贡献的大小由其注意力权重决定。

Output = ∑ (Attention_Weight_i ⋅ Value_i)

例如，在“The dog chased the squirrel because it”的例子中，当计算“it”的输出表示时：

-

“it”的查询向量会与“dog”的键向量和“squirrel”的键向量都进行相似度计算。


-

如果“squirrel”的键与“it”的查询匹配度更高（分数更高），那么“squirrel”对应的“值”向量就会被赋予更大的权重。


-

最终，“it”的新表示将更多地包含“squirrel”的信息，从而明确“it”指代的是松鼠。


![](https://wiki.suncaper.net/download/attachments/183666954/image-2025-7-4_15-19-12.png?version=1&modificationDate=1783262019184&api=v2)

*图. 注意力通过将先前位置的相关性分数乘以它们各自的值向量来整合相关信息。*

## 三、架构组件剖析

Transformer模型在2017年被google提出，直接基于Self-Attention结构，取代了之前NLP任务中常用的RNN神经网络结构，并在WMT2014 Englishto-German和WMT2014 English-to-French两个机器翻译任务上都取得了当时的SOTA。

与RNN这类神经网络结构相比，Transformer一个巨大的优点是：**模型在处理序列输入时，可以对整个序列输入进行并行计算，不需要按照时间步循环递归处理输入序列。**2.1章节详细介绍了RNN神经网络如何循环递归处理输入序列，欢迎读者复习查阅。

下图先便是Transformer整体结构图，与篇章2.1中介绍的seq2seq模型类似，Transformer模型结构中的左半部分为编码器（encoder），右半部分为解码器（decoder），下面我们来一步步拆解 Transformer。

![](https://wiki.suncaper.net/download/attachments/183666954/image-2025-7-22_21-45-45.png?version=1&modificationDate=1783262019176&api=v2)

### 3.1 Transformer宏观结构

![](https://wiki.suncaper.net/download/attachments/183666954/image-2025-7-22_21-46-52.png?version=1&modificationDate=1783262019168&api=v2)

将上图中的中间部分“THE TRANSFORMER”拆开成seq2seq标准结构，得到下图：左边是编码部分encoders，右边是解码器部分decoders。

![](https://wiki.suncaper.net/download/attachments/183666954/image-2025-7-22_21-47-30.png?version=1&modificationDate=1783262019160&api=v2)

下面，再将上图中的编码器和解码器细节绘出，得到下图。我们可以看到，编码部分（encoders）由多层编码器(Encoder)组成（Transformer论文中使用的是6层编码器，这里的层数6并不是固定的，你也可以根据实验效果来修改层数）。同理，解码部分（decoders）也是由多层的解码器(Decoder)组成（论文里也使用了6层解码器）。每层编码器网络结构是一样的，每层解码器网络结构也是一样的。不同层编码器和解码器网络结构不共享参数。

![](https://wiki.suncaper.net/download/attachments/183666954/image-2025-7-22_21-48-12.png?version=1&modificationDate=1783262019151&api=v2)

接下来，我们看一下单层encoder，单层encoder主要由以下两部分组成，如下图所示

- Self-Attention Layer
- Feed Forward Neural Network（前馈神经网络，缩写为 FFNN）

编码器的输入文本序列$w_1, w_2,...,w_n$最开始需要经过embedding转换，得到每个单词的向量表示$x_1, x_2,...,x_n$，其中$x_i \in \mathbb{R}^{d}$是维度为$d$的向量，然后所有向量经过一个Self-Attention神经网络层进行变换和信息交互得到$h_1, h_2,...h_n$，其中$h_i \in \mathbb{R}^{d}$是维度为$d$的向量。self-attention层处理一个词向量的时候，不仅会使用这个词本身的信息，也会使用句子中其他词的信息（你可以类比为：当我们翻译一个词的时候，不仅会只关注当前的词，也会关注这个词的上下文的其他词的信息）。Self-Attention层的输出会经过前馈神经网络得到新的$x_1, x_2,..,x_n$，依旧是$n$个维度为$d$的向量。这些向量将被送入下一层encoder，继续相同的操作。

![](https://wiki.suncaper.net/download/attachments/183666954/image-2025-7-22_21-48-42.png?version=1&modificationDate=1783262019144&api=v2)

与编码器对应，如下图，解码器在编码器的self-attention和FFNN中间插入了一个Encoder-Decoder Attention层，这个层帮助解码器聚焦于输入序列最相关的部分（类似于seq2seq模型中的 Attention）。

![](https://wiki.suncaper.net/download/attachments/183666954/image-2025-7-22_21-49-16.png?version=1&modificationDate=1783262019136&api=v2)

总结一下，我们基本了解了Transformer由编码部分和解码部分组成，而编码部分和解码部分又由多个网络结构相同的编码层和解码层组成。每个编码层由self-attention和FFNN组成，每个解码层由self-attention、FFN和encoder-decoder attention组成。

以上便是Transformer的宏观结构啦，下面我们开始看宏观结构中的模型细节。

### 3.2 Transformer结构细节

了解了Transformer的宏观结构之后。下面，让我们来看看Transformer如何将输入文本序列转换为向量表示，又如何逐层处理这些向量表示得到最终的输出。

因此本节主要内容依次包含：

- 输入处理

  - 词向量
  - 位置向量


- 编码器
- 解码器

#### 3.2.1 输入处理

**词向量**

和常见的NLP 任务一样，我们首先会使用词嵌入算法（embedding algorithm），将输入文本序列的每个词转换为一个词向量。实际应用中的向量一般是 256 或者 512 维。但为了简化起见，我们这里使用4维的词向量来进行讲解。

如下图所示，假设我们的输入文本是序列包含了3个词，那么每个词可以通过词嵌入算法得到一个4维向量，于是整个输入被转化成为一个向量序列。在实际应用中，我们通常会同时给模型输入多个句子，如果每个句子的长度不一样，我们会选择一个合适的长度，作为输入文本序列的最大长度：如果一个句子达不到这个长度，那么就填充先填充一个特殊的“padding”词；如果句子超出这个长度，则做截断。最大序列长度是一个超参数，通常希望越大越好，但是更长的序列往往会占用更大的训练显存/内存，因此需要在模型训练时候视情况进行决定。

![](https://wiki.suncaper.net/download/attachments/183666954/image-2025-7-22_21-54-51.png?version=1&modificationDate=1783262019117&api=v2)

**位置向量**

如下图所示，Transformer模型对每个输入的词向量都加上了一个位置向量。这些向量有助于确定每个单词的位置特征，或者句子中不同单词之间的距离特征。词向量加上位置向量背后的直觉是：将这些表示位置的向量添加到词向量中，得到的新向量，可以为模型提供更多有意义的信息，比如词的位置，词之间的距离等。

![](https://wiki.suncaper.net/download/attachments/183666954/image-2025-7-22_21-55-37.png?version=1&modificationDate=1783262019107&api=v2)

依旧假设词向量和位置向量的维度是4，我们在下图中展示一种可能的位置向量+词向量：

![](https://wiki.suncaper.net/download/attachments/183666954/image-2025-7-22_21-56-1.png?version=1&modificationDate=1783262019099&api=v2)

那么带有位置编码信息的向量到底遵循什么模式？原始论文中给出的设计表达式为： $$ PE_{(pos,2i)} = sin(pos / 10000^{2i/d_{\text{model}}}) \ PE_{(pos,2i+1)} = cos(pos / 10000^{2i/d_{\text{model}}}) $$ 上面表达式中的$pos$代表词的位置，$d_{model}$代表位置向量的维度，$i \in [0, d_{model})$代表位置$d_{model}$维位置向量第$i$维。于是根据上述公式，我们可以得到第$pos$位置的$d_{model}$维位置向量。在下图中，我们画出了一种位置向量在第4、5、6、7维度、不同位置的的数值大小。横坐标表示位置下标，纵坐标表示数值大小。

![](https://wiki.suncaper.net/download/attachments/183666954/image-2025-7-22_21-56-31.png?version=1&modificationDate=1783262019090&api=v2)

当然，上述公式不是唯一生成位置编码向量的方法。但这种方法的优点是：可以扩展到未知的序列长度。例如：当我们的模型需要翻译一个句子，而这个句子的长度大于训练集中所有句子的长度，这时，这种位置编码的方法也可以生成一样长的位置编码向量。

#### 3.2.2 编码器encoder

编码部分的输入文本序列经过输入处理之后得到了一个向量序列，这个向量序列将被送入第1层编码器，第1层编码器输出的同样是一个向量序列，再接着送入下一层编码器：第1层编码器的输入是融合位置向量的词向量，*更上层编码器的输入则是上一层编码器的输出*。

下图展示了向量序列在单层encoder中的流动：融合位置信息的词向量进入self-attention层，self-attention的输出每个位置的向量再输入FFN神经网络得到每个位置的新向量。

![](https://wiki.suncaper.net/download/attachments/183666954/image-2025-7-22_21-59-41.png?version=1&modificationDate=1783262019082&api=v2)

![](https://wiki.suncaper.net/download/attachments/183666954/image-2025-7-22_22-0-10.png?version=1&modificationDate=1783262019072&api=v2)

#### 3.2.3 [Self-Attention层](https://datawhalechina.github.io/learn-nlp-with-transformers/#/./%E7%AF%87%E7%AB%A02-Transformer%E7%9B%B8%E5%85%B3%E5%8E%9F%E7%90%86/2.2-%E5%9B%BE%E8%A7%A3transformer?id=self-attention%e5%b1%82)

下面来分析一下上图中Self-Attention层的具体机制。

##### 1）[Self-Attention概览](https://datawhalechina.github.io/learn-nlp-with-transformers/#/./%E7%AF%87%E7%AB%A02-Transformer%E7%9B%B8%E5%85%B3%E5%8E%9F%E7%90%86/2.2-%E5%9B%BE%E8%A7%A3transformer?id=self-attention%e6%a6%82%e8%a7%88)

假设我们想要翻译的句子是：

The animal didn't cross the street because it was too tired

这个句子中的 *it* 是一个指代词，那么 *it* 指的是什么呢？它是指 *animal* 还是*street*？这个问题对人来说，是很简单的，但是对模型来说并不是那么容易。但是，如果模型引入了*Self Attention*机制之后，便能够让模型把it和animal关联起来了。同样的，当模型处理句子中其他词时，*Self Attentio*n机制也可以使得模型不仅仅关注当前位置的词，还会关注句子中其他位置的相关的词，进而可以更好地理解当前位置的词。

与2.1章节中提到的RNN对比一下：RNN 在处理序列中的一个词时，会考虑句子前面的词传过来的*hidden state*，而*hidden state*就包含了前面的词的信息；而*Self Attention*机制值得是，当前词会直接关注到自己句子中前后相关的所有词语，如下图 *it*的例子：

![](https://wiki.suncaper.net/download/attachments/183666954/image-2025-7-22_22-6-24.png?version=1&modificationDate=1783262019063&api=v2)

上图所示的*it*是一个真实的例子，是当Transformer在第5层编码器编码“it”时的状态，可视化之后显示*it*有一部分注意力集中在了“The animal”上，并且把这两个词的信息融合到了"it"中。

##### 2）[Self-Attention细节](https://datawhalechina.github.io/learn-nlp-with-transformers/#/./%E7%AF%87%E7%AB%A02-Transformer%E7%9B%B8%E5%85%B3%E5%8E%9F%E7%90%86/2.2-%E5%9B%BE%E8%A7%A3transformer?id=self-attention%e7%bb%86%e8%8a%82)

先通过一个简单的例子来理解一下：什么是“self-attention自注意力机制”？假设一句话包含两个单词：Thinking Machines。自注意力的一种理解是：Thinking-Thinking，Thinking-Machines，Machines-Thinking，Machines-Machines，共$2^2$种两两attention。那么具体如何计算呢？假设Thinking、Machines这两个单词经过词向量算法得到向量是$X_1, X_2$​： $$ 1: q_1 = X_1 W^Q, q_2 = X_2 W^Q; k_1 = X_1 W^K, k_2 = X_2 W^K;v_1 = X_1 W^V, v_2 = X_2 W^V, W^Q, W^K, W^K \in \mathbb{R}^{d_x \times d_k}\ 2-3: score_{11} = \frac{q_1 \cdot q_1}{\sqrt{d_k}} , score_{12} = \frac{q_1 \cdot q_2}{\sqrt{d_k}} ; score_{21} = \frac{q_2 \cdot q_1}{\sqrt{d_k}}, score_{22} = \frac{q_2 \cdot q_2}{\sqrt{d_k}}; \ 4: score_{11} = \frac{e^{score_{11}}}{e^{score_{11}} + e^{score_{12}}},score_{12} = \frac{e^{score_{12}}}{e^{score_{11}} + e^{score_{12}}}; score_{21} = \frac{e^{score_{21}}}{e^{score_{21}} + e^{score_{22}}},score_{22} = \frac{e^{score_{22}}}{e^{score_{21}} + e^{score_{22}}} \ 5-6: z_1 = v_1 \times score_{11} + v_2 \times score_{12}; z_2 = v_1 \times score_{21} + v_2 \times score_{22} $$ 下面，我们将上诉self-attention计算的6个步骤进行可视化。

第1步：对输入编码器的词向量进行线性变换得到：Query向量: $q_1, q_2$，Key向量: $k_1, k_2$，Value向量: $v_1, v_2$。这3个向量是词向量分别和3个参数矩阵相乘得到的，而这个矩阵也是是模型要学习的参数。

![](https://wiki.suncaper.net/download/attachments/183666954/image-2025-7-22_22-7-49.png?version=1&modificationDate=1783262019036&api=v2)

Query 向量，Key 向量，Value 向量是什么含义呢？

其实它们就是 3 个向量，给它们加上一个名称，可以让我们更好地理解 Self-Attention 的计算过程和逻辑。attention计算的逻辑常常可以描述为：**query和key计算相关或者叫attention得分，然后根据attention得分对value进行加权求和。**

第2步：计算Attention Score（注意力分数）。假设我们现在计算第一个词*Thinking* 的Attention Score（注意力分数），需要根据*Thinking* 对应的词向量，对句子中的其他词向量都计算一个分数。这些分数决定了我们在编码*Thinking*这个词时，需要对句子中其他位置的词向量的权重。

Attention score是根据"*Thinking*" 对应的 Query 向量和其他位置的每个词的 Key 向量进行点积得到的。Thinking的第一个Attention Score就是$q_1$和$k_1$的内积，第二个分数就是$q_1$和$k_2$的点积。这个计算过程在下图中进行了展示，下图里的具体得分数据是为了表达方便而自定义的。

![](https://wiki.suncaper.net/download/attachments/183666954/image-2025-7-22_22-8-39.png?version=1&modificationDate=1783262019028&api=v2)

第4步：接着把这些分数经过一个Softmax函数，Softmax可以将分数归一化，这样使得分数都是正数并且加起来等于1， 如下图所示。 这些分数决定了Thinking词向量，对其他所有位置的词向量分别有多少的注意力。

![](https://wiki.suncaper.net/download/attachments/183666954/image-2025-7-22_22-9-21.png?version=1&modificationDate=1783262019017&api=v2)

第5步：得到每个词向量的分数后，将分数分别与对应的Value向量相乘。这种做法背后的直觉理解就是：对于分数高的位置，相乘后的值就越大，我们把更多的注意力放到了它们身上；对于分数低的位置，相乘后的值就越小，这些位置的词可能是相关性不大的。

第6步：把第5步得到的Value向量相加，就得到了Self Attention在当前位置（这里的例子是第1个位置）对应的输出。

最后，在下图展示了 对第一个位置词向量计算Self Attention 的全过程。最终得到的当前位置（这里的例子是第一个位置）词向量会继续输入到前馈神经网络。注意：上面的6个步骤每次只能计算一个位置的输出向量，在实际的代码实现中，Self Attention的计算过程是使用矩阵快速计算的，一次就得到所有位置的输出向量。

![](https://wiki.suncaper.net/download/attachments/183666954/image-2025-7-22_22-9-50.png?version=1&modificationDate=1783262019009&api=v2)

##### 3）[Self-Attention矩阵计算](https://datawhalechina.github.io/learn-nlp-with-transformers/#/./%E7%AF%87%E7%AB%A02-Transformer%E7%9B%B8%E5%85%B3%E5%8E%9F%E7%90%86/2.2-%E5%9B%BE%E8%A7%A3transformer?id=self-attention%e7%9f%a9%e9%98%b5%e8%ae%a1%e7%ae%97)

将self-attention计算6个步骤中的向量放一起，比如$X=[x_1;x_2]$​，便可以进行矩阵计算啦。下面，依旧按步骤展示self-attention的矩阵计算方法。 $$ X = [X_1;X_2] \ Q = X W^Q, K = X W^K, V=X W^V \ Z = softmax(\frac{QK^T}{\sqrt{d_k}}) V $$ 第1步：计算 Query，Key，Value 的矩阵。首先，我们把所有词向量放到一个矩阵X中，然后分别和3个权重矩阵$W^Q, W^K W^V$ 相乘，得到 Q，K，V 矩阵。矩阵X中的每一行，表示句子中的每一个词的词向量。Q，K，V 矩阵中的每一行表示 Query向量，Key向量，Value 向量，向量维度是$d_k$。

![](https://wiki.suncaper.net/download/attachments/183666954/image-2025-7-22_22-10-36.png?version=1&modificationDate=1783262019000&api=v2)

第2步：由于我们使用了矩阵来计算，我们可以把上面的第 2 步到第 6 步压缩为一步，直接得到 Self Attention 的输出。

![](https://wiki.suncaper.net/download/attachments/183666954/image-2025-7-22_22-11-1.png?version=1&modificationDate=1783262018991&api=v2)

#### 3.2.3 解码器decoder

现在我们已经介绍了编码器中的大部分概念，我们也基本知道了编码器的原理。现在让我们来看下， 编码器和解码器是如何协同工作的。

编码器一般有多层，第一个编码器的输入是一个序列文本，最后一个编码器输出是一组序列向量，这组序列向量会作为解码器的K、V输入，其中K=V=解码器输出的序列向量表示。这些注意力向量将会输入到每个解码器的Encoder-Decoder Attention层，这有助于解码器把注意力集中到输入序列的合适位置，如下图所示。

![](https://wiki.suncaper.net/download/attachments/183666954/transformer_decoding_1.gif?version=1&modificationDate=1783262014732&api=v2)

解码（decoding ）阶段的每一个时间步都输出一个翻译后的单词（这里的例子是英语翻译），解码器当前时间步的输出又重新作为输入Q和编码器的输出K、V共同作为下一个时间步解码器的输入。然后重复这个过程，直到输出一个结束符。如下图所示：

![](https://wiki.suncaper.net/download/attachments/183666954/2-decoder.gif?version=1&modificationDate=1783262013672&api=v2)

解码器中的 Self Attention 层，和编码器中的 Self Attention 层的区别：

1. 在解码器里，Self Attention 层只允许关注到输出序列中早于当前位置之前的单词。具体做法是：在 Self Attention 分数经过 Softmax 层之前，屏蔽当前位置之后的那些位置（将attention score设置成-inf）。
1. 解码器 Attention层是使用前一层的输出来构造Query 矩阵，而Key矩阵和 Value矩阵来自于编码器最终的输出。

#### 3.2.4 线性层和softmax

Decoder 最终的输出是一个向量，其中每个元素是浮点数。我们怎么把这个向量转换为单词呢？这是线性层和softmax完成的。

线性层就是一个普通的全连接神经网络，可以把解码器输出的向量，映射到一个更大的向量，这个向量称为 logits 向量：假设我们的模型有 10000 个英语单词（模型的输出词汇表），此 logits 向量便会有 10000 个数字，每个数表示一个单词的分数。

然后，Softmax 层会把这些分数转换为概率（把所有的分数转换为正数，并且加起来等于 1）。然后选择最高概率的那个数字对应的词，就是这个时间步的输出单词。

![](https://wiki.suncaper.net/download/attachments/183666954/image-2025-7-22_22-17-48.png?version=1&modificationDate=1783262013663&api=v2)

#### 3.2.5 损失函数

Transformer训练的时候，需要将解码器的输出和label一同送入损失函数，以获得loss，最终模型根据loss进行方向传播。这一小节，我们用一个简单的例子来说明训练过程的loss计算：把“merci”翻译为“thanks”。

我们希望模型解码器最终输出的概率分布，会指向单词 ”thanks“（在“thanks”这个词的概率最高）。但是，一开始模型还没训练好，它输出的概率分布可能和我们希望的概率分布相差甚远，如下图所示，正确的概率分布应该是“thanks”单词的概率最大。但是，由于模型的参数都是随机初始化的，所示一开始模型预测所有词的概率几乎都是随机的。

![](https://wiki.suncaper.net/download/attachments/183666954/image-2025-7-22_22-18-59.png?version=1&modificationDate=1783262013654&api=v2)

只要Transformer解码器预测了组概率，我们就可以把这组概率和正确的输出概率做对比，然后使用反向传播来调整模型的权重，使得输出的概率分布更加接近整数输出。

那我们要怎么比较两个概率分布呢？：我们可以简单的用两组概率向量的的空间距离作为loss（向量相减，然后求平方和，再开方），当然也可以使用交叉熵(cross-entropy)]和KL 散度(Kullback–Leibler divergence)。读者可以进一步检索阅读相关知识，损失函数的知识不在本小节展开。

由于上面仅有一个单词的例子太简单了，我们可以再看一个复杂一点的句子。句子输入是：“je suis étudiant” ，输出是：“i am a student”。这意味着，我们的transformer模型解码器要多次输出概率分布向量：

- 每次输出的概率分布都是一个向量，长度是 vocab_size（前面约定最大vocab size，也就是向量长度是 6，但实际中的vocab size更可能是 30000 或者 50000）
- 第1次输出的概率分布中，最高概率对应的单词是 “i”
- 第2次输出的概率分布中，最高概率对应的单词是 “am”
- 以此类推，直到第 5 个概率分布中，最高概率对应的单词是 “<eos>”，表示没有下一个单词了

于是我们目标的概率分布长下面这个样子：

![](https://wiki.suncaper.net/download/attachments/183666954/image-2025-7-22_22-19-29.png?version=1&modificationDate=1783262013645&api=v2)

我们用例子中的句子训练模型，希望产生图中所示的概率分布 我们的模型在一个足够大的数据集上，经过足够长时间的训练后，希望输出的概率分布如下图所示：

![](https://wiki.suncaper.net/download/attachments/183666954/image-2025-7-22_22-19-53.png?version=1&modificationDate=1783262013636&api=v2)

我们希望模型经过训练之后可以输出的概率分布也就对应了正确的翻译。当然，如果你要翻译的句子是训练集中的一部分，那输出的结果并不能说明什么。我们希望模型在没见过的句子上也能够准确翻译。

额外提一下greedy decoding和beam search的概念：

- Greedy decoding：由于模型每个时间步只产生一个输出，我们这样看待：模型是从概率分布中选择概率最大的词，并且丢弃其他词。这种方法叫做贪婪解码（greedy decoding）。
- Beam search：每个时间步保留k个最高概率的输出词，然后在下一个时间步，根据上一个时间步保留的k个词来确定当前应该保留哪k个词。假设k=2，第一个位置概率最高的两个输出的词是”I“和”a“，这两个词都保留，然后根据第一个词计算第2个位置的词的概率分布，再取出第2个位置上2个概率最高的词。对于第3个位置和第4个位置，我们也重复这个过程。这种方法称为集束搜索(beam search)。

## 三、三大主流框架

“学会了这些组件，我们就可以像搭乐高一样，拼出不同用途的大模型了。主流的架构有三种。”

在Transformer模型的核心思想——多头自注意力（Multi-Head Self-Attention）和前馈网络（Feed-Forward Network）的基础上，研究者们通过不同的组合方式，构建了适用于不同任务的三大主流模型架构。理解这三种架构的工作原理和优势，是理解当前大模型生态的关键。

### 1. Encoder-Only (编码器-唯一) 架构 - “理解者”

![](https://wiki.suncaper.net/download/thumbnails/183666954/image-2025-7-22_22-25-0.png?version=1&modificationDate=1783262013628&api=v2)

-

**代表模型：** BERT (Bidirectional Encoder Representations from Transformers), RoBERTa, ALBERT, ELECTRA 等。


-

**工作方式：**
这种架构顾名思义，只包含Transformer的编码器（Encoder）部分，通常会堆叠多个Encoder Block。

  -

**输入与上下文：** 当模型接收一个文本序列时，它会同时处理序列中的所有词，而不是像传统的RNN那样一个接一个地处理。


  -

**双向注意力：** 每个Encoder Block内部的自注意力机制是**非掩码的（unmasked）**。这意味着在计算某个词（Token）的表示时，它能够“看到”并考虑到输入序列中所有其他词的信息——无论是它左边的词（前面出现的词），还是它右边的词（后面出现的词）。这种能力使其能够构建真正“双向”的上下文理解。


  -

**输出：** 最终，模型为输入序列中的每个词输出一个高度上下文化的向量表示。这些向量不仅仅是词的含义，更是词在特定句子语境下的“深度理解”。


  -

**预训练目标：** Encoder-Only模型通常通过**掩码语言模型（Masked Language Model, MLM）**进行预训练，即随机遮蔽输入序列中的一些词，然后让模型去预测这些被遮蔽的词。这强制模型必须理解整个句子的上下文才能做出准确的预测。


-

**比喻：**
想象你是一位**语言学家或阅读理解专家**。你拿到一整篇文章（比如一篇新闻报道），你会仔细阅读每个句子，分析每个词在句子中的确切含义，以及它与上下文中其他词的关系。你不会只看前半部分就预测后半部分，而是会通读全文，然后对整篇文章的主题、情感、关键信息等形成一个全面而深入的理解。你擅长的是**分析、理解和提取信息**。


-

**最擅长：** 自然语言理解 (NLU) 任务。
由于其能够双向理解文本并为每个词生成丰富的上下文表示，Encoder-Only 模型在需要深刻理解文本语义的任务上表现卓越：

  -

**文本分类：** 判断一段文本的情感（积极/消极）、主题、类别等。


  -

**情感分析：** 识别文本中表达的情绪倾向。


  -

**命名实体识别 (NER)：** 识别文本中的人名、地名、组织机构名等。


  -

**问答系统 (Extractive QA)：** 从给定文本中提取答案。


  -

**自然语言推断 (NLI)：** 判断两个句子之间的逻辑关系（蕴含、矛盾、中立）。


  -

**语义相似度匹配：** 判断两段文本的含义是否相似。


### 2. Decoder-Only (解码器-唯一) 架构 - “创作者”

![](https://wiki.suncaper.net/download/attachments/183666954/image-2025-7-22_22-26-1.png?version=1&modificationDate=1783262013620&api=v2) ![](https://wiki.suncaper.net/download/attachments/183666954/image-2025-7-22_22-26-49.png?version=1&modificationDate=1783262013611&api=v2)

-

**代表模型：** GPT 系列 (GPT-2, GPT-3, GPT-4, Llama, Gemma, Mistral, Claude 等)。


-

**工作方式：**
这类架构只包含Transformer的解码器（Decoder）部分，通常也堆叠多个Decoder Block。

  -

**单向注意力（掩码注意力）：** 这是其最核心的特征。每个Decoder Block内部的自注意力机制是**被掩码的（masked）**。这意味着在预测序列中的第 N 个词时，模型只能“看到”并关注它自己已经生成的前面 N-1 个词，而不能“偷看”或利用后面未生成的词的信息。这种机制强制模型以一种顺序的、自回归的方式来生成文本。


  -

**生成模式：** 模型在训练时就学会了预测序列中的下一个词。在推理时，它接收一个初始提示（prompt），然后一个词接一个词地生成后续的文本，直到达到停止条件或生成了所需长度的文本。


  -

**预训练目标：** Decoder-Only模型通常通过**因果语言模型（Causal Language Model, CLM）**进行预训练，即给定前面的词，预测下一个词。这种预训练方式天然地使其擅长文本生成。


-

**比喻：**
你可以将其想象成一位**小说家或续写者**。你给他一个引子或一个开头（比如：“从前有座山，山里有座庙...”），他会根据这个开头，以及他自己脑中已经构思出来的部分，一个词、一个词、一句话、一句话地往下创作。他在创作第 N 个字的时候，只会基于前 N-1 个字来思考，而不会预先知道第 N+1 个字会是什么。他的目标是**流畅、连贯地创作出全新的内容**。


-

**最擅长：** 自然语言生成 (NLG) 任务。
由于其自回归的生成特性，Decoder-Only 模型在需要创造新文本的任务上表现卓越，也是当前最流行的大模型架构：

  -

**聊天对话/智能客服：** 生成与用户输入相关的回应。


  -

**文章生成：** 根据主题或大纲生成完整文章、故事、诗歌等。


  -

**代码补全/生成：** 根据代码片段生成后续代码。


  -

**创意写作：** 协助生成


### 3. Encoder-Decoder 架构 - “翻译家”

![](https://wiki.suncaper.net/download/thumbnails/183666954/image-2025-7-22_22-27-46.png?version=1&modificationDate=1783262013605&api=v2)

-

**代表模型：** T5 (Text-to-Text Transfer Transformer), BART, NLLB, 以及原始的 Transformer 论文模型 (Google Brain, 2017)。


-

**工作方式：**
这是最经典的Transformer架构，也是原始Transformer论文中首次提出的结构。它由一个**完整的编码器（Encoder）**和一个**完整的解码器（Decoder）**组成，两者协同工作以完成复杂的序列转换任务。

  -

**Encoder 部分：**

    -

**理解输入：** Encoder 接收输入序列（例如，在机器翻译任务中是源语言句子），其内部包含多层Encoder Block堆叠而成。


    -

**双向上下文：** 像Encoder-Only模型一样，Encoder 的自注意力机制是**非掩码的（unmasked）**。这意味着在处理输入序列时，Encoder 中的每个词都可以同时“看到”并利用其左侧和右侧的所有词的信息，从而对整个输入序列形成一个全面、深刻的双向理解。


    -

**输出：** Encoder的最终输出是一系列高度上下文化的向量表示（通常是每输入一个词对应一个输出向量），这些向量凝聚了对整个输入序列的语义和上下文理解。


  -

**Decoder 部分：**

    -

**生成输出：** Decoder 负责根据Encoder的理解和自己已生成的部分，逐步（一个词一个词地）生成输出序列（例如，目标语言句子）。


    -

**掩码自注意力：** Decoder 内部也包含多层Decoder Block。每个Decoder Block中包含一个**掩码自注意力（masked self-attention）**机制。这意味着在生成当前词时，它只能“看到”并关注自己已经生成的前面所有词，而不能“偷看”或利用后面未生成的词，这保证了其自回归（auto-regressive）的生成特性。


    -

**交叉注意力（Cross-Attention / Encoder-Decoder Attention）：** 这是Encoder-Decoder架构的**核心和独有之处**。在解码器的每个层中，除了自身的掩码自注意力外，还有一个额外的注意力层，称为**交叉注意力**。这个机制允许解码器在生成输出序列的每一步时，能够“关注”并查询编码器对整个输入序列的输出表示。它像一座桥梁，将解码器的生成过程与编码器对输入内容的深刻理解紧密连接起来，确保生成的输出内容与输入高度相关。


  -

**协作模式：** 整个工作流程是：Encoder首先全面“读懂”整个输入序列，将其压缩成一种高层次的语义表示。然后，Decoder开始逐步生成输出，但在生成每一步时，它都会通过交叉注意力机制，**“回顾”并“汲取”Encoder对输入序列的理解**，从而确保生成的内容不仅流畅连贯，而且忠实于原始输入的语义。


-

**比喻：**
想象你是一位**同声传译（Simultaneous Interpreter）**。

  -

他首先会**完整地听完一句德语**（这就像**Encoder**在全面理解整个输入序列）。在听到并消化了这句德语的全部信息后，他的大脑中形成了对这句德语的深刻理解。


  -

然后，他开始**同时说出对应的英语**（这就像**Decoder**在逐步生成输出序列）。


  -

在这个说英语的过程中，他不会只依赖最开始听到的那一点点信息，而是会**不断地在脑中“回味”和“对照”那句德语的整体含义**（这就像**Decoder**通过**交叉注意力**持续地关注**Encoder**对原始德语的输出和理解）。这种持续的对照确保了他翻译出的英语不仅语法正确，而且语义准确、完整，忠实于德语原文。


  -

他的核心能力在于**将一种语言（序列）完美地转化（翻译）成另一种语言（序列）**。


-

**最擅长：** 序列到序列 (Seq2Seq) 任务。
这种架构天生就是为处理“一个序列作为输入，另一个序列作为输出”的任务而设计的，是许多经典NLP应用的基础：

  -

**机器翻译：** 将源语言句子翻译成目标语言句子，如中文译英文，日文译法文。


  -

**文本摘要 (Abstractive Summarization)：** 将一篇长文本（输入序列）概括成一个更短、更简洁的摘要（输出序列），这个摘要可能包含原文中没有直接出现的词语，需要模型进行高级的理解和重组。


  -

**问答系统 (Generative QA)：** 根据用户的问题和提供的上下文，生成一个自然语言的回答。


  -

**代码生成：** 根据自然语言描述生成相应的代码片段。


  -

**语音识别：** 将声学特征序列（语音输入）转换为文本序列（识别出的文字）。


  -

**对话生成：** 在某些复杂对话系统中，也可能用于将对话历史和当前输入转化为模型的回应。
