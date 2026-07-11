---
title: "02. 词元嵌入（Embedding）"
confluence_page_id: 183666652
confluence_url: https://wiki.suncaper.net/pages/viewpage.action?pageId=183666652
version: 1
updated_at: 2026-07-05T14:33:28.039Z
---
现在我们理解了词元化，我们已经解决了向语言模型表示语言问题的一部分。从这个意义上说，语言是一系列词元。如果我们用足够大的词元集训练一个足够好的模型，它就开始捕捉其训练数据集中出现的复杂模式：

-

如果训练数据包含大量英文文本，这种模式就会表现为一个能够表示和生成英语语言的模型。


-

如果训练数据包含事实信息（例如维基百科），模型将有能力生成一些事实信息（见下文注释）。


谜题的下一块是为这些词元找到最佳的数值表示，模型可以用它来计算并正确建模文本中的模式。这些模式以模型在特定语言中的连贯性、编码能力或我们期望语言模型具备的日益增多的能力的形式向我们展示。

正如我们在第一章中所见，这就是嵌入（embeddings）。它们是用于捕捉语言中意义和模式的数值表示空间。

>

**注意**
糟糕：实现良好的语言连贯性和优于平均水平的事实生成，然而，开始出现一个新问题。一些用户开始信任模型的事实生成能力（例如，在 2023 年初，一些语言模型被称为“谷歌杀手”）。高级用户很快就认识到，仅靠生成模型并不可靠作为搜索引擎。这导致了检索增强生成（RAG）的兴起，它结合了搜索和 LLM。我们将在第 8 章更详细地介绍 RAG。

## 一、语言模型为其词元分析器的词汇表持有嵌入

词元分析器在初始化和训练后，被用于其关联语言模型的训练过程。这就是为什么一个预训练的语言模型与其词元分析器绑定，并且未经训练不能使用不同的词元分析器。

语言模型为词元分析器词汇表中的每个词元持有一个嵌入向量，如图 2-7 所示。当我们下载一个预训练的语言模型时，模型的一部分就是这个包含所有这些向量的嵌入矩阵。

在训练过程开始之前，这些向量像模型的其他权重一样被随机初始化，但训练过程会赋予它们能够执行其被训练的有用行为的值。

![](https://wiki.suncaper.net/download/attachments/183666652/image-2025-7-4_14-22-31.png?version=1&modificationDate=1783262008166&api=v2)

*图 2-7. 一个语言模型为其词元分析器中的每个词元持有一个关联的嵌入向量。*

## 二、用语言模型创建上下文相关的词嵌入

现在我们已经介绍了作为语言模型输入的词元嵌入，让我们看看语言模型如何创建更好的词元嵌入。这是使用语言模型进行文本表示的主要方式之一。这为命名实体识别或抽取式文本摘要（通过高亮长文本中最重要的部分来总结，而不是生成新文本作为摘要）等应用提供了支持。

语言模型不是用静态向量来表示每个词元或单词，而是创建上下文相关的词嵌入（如图 2-8 所示），它根据上下文用不同的词元来表示一个单词。这些向量然后可以被其他系统用于各种任务。除了我们上一段提到的文本应用，例如，这些上下文相关的向量是驱动像 DALL·E、Midjourney 和 Stable Diffusion 等 AI 图像生成系统的动力。

![](https://wiki.suncaper.net/download/attachments/183666652/image-2025-7-4_14-23-8.png?version=1&modificationDate=1783262008159&api=v2)

*图 2-8. 语言模型产生上下文相关的词元嵌入，这些嵌入改进了原始的、静态的词元嵌入。*

让我们看看如何生成上下文相关的词嵌入；这段代码的大部分内容你现在应该已经很熟悉了：


```text
from transformers import AutoModel, AutoTokenizer

# 加载一个词元分析器
tokenizer = AutoTokenizer.from_pretrained("microsoft/deberta-base")

# 加载一个语言模型
model = AutoModel.from_pretrained("microsoft/deberta-v3-xsmall")

# 对句子进行词元化
tokens = tokenizer('Hello world', return_tensors='pt')

# 处理词元
output = model(**tokens)[0]
```


我们在这里使用的模型叫做 DeBERTa v3，在撰写本文时，它是词元嵌入性能最好的语言模型之一，同时体积小、效率高。它在论文《DeBERTaV3: Improving DeBERTa using ELECTRA-style pretraining with gradient-disentangled embedding sharing》中有所描述。

这段代码下载了一个预训练的词元分析器和模型，然后用它们来处理字符串“Hello world”。模型的输出然后保存在 output 变量中。让我们通过首先打印它的维度来检查这个变量（我们期望它是一个多维数组）：


```text
output.shape

这会打印出：

torch.Size([1, 4, 384])
```


跳过第一个维度，我们可以将其解读为 4 个词元，每个词元都嵌入在一个包含 384 个值的向量中。第一个维度是批处理（batch）维度，用于当我们想同时向模型发送多个输入句子时（它们被同时处理，这加快了过程），例如在训练中。

但是这四个向量是什么呢？词元分析器是把两个单词分成了四个词元，还是发生了其他事情？我们可以用我们学到的关于词元分析器的知识来检查它们：


```text
for token in tokens['input_ids'][0]:
    print(tokenizer.decode(token))
```


这会打印出：


```text
[CLS]
Hello
world
[SEP]
```


这个特定的词元分析器和模型通过在字符串的开头和结尾添加 [CLS] 和 [SEP] 词元来操作。

我们的语言模型现在已经处理了文本输入。其输出的结果如下：


```text
tensor([[
    [-3.3060, -0.0507, -0.1098, ..., -0.1704, -0.1618,  0.6932],
    [ 0.8918,  0.0740, -0.1583, ...,  0.1869,  1.4760,  0.0751],
    [ 0.0871,  0.6364, -0.3050, ...,  0.4729, -0.1829,  1.0157],
    [-3.1624, -0.1436, -0.0941, ..., -0.0290, -0.1265,  0.7954]
]], grad_fn=<NativeLayerNormBackward0>)
```


这是语言模型的原始输出。大型语言模型的应用就是建立在这样的输出之上的。

我们在图 2-9 中回顾了语言模型的输入词元化和最终输出。从技术上讲，从词元 ID 转换到原始嵌入是语言模型内部发生的第一步。

![](https://wiki.suncaper.net/download/attachments/183666652/image-2025-7-4_14-25-35.png?version=1&modificationDate=1783262008149&api=v2)

*图 2-9. 一个语言模型以原始的、静态的嵌入作为其输入，并产生上下文相关的文本嵌入。*

当我们开始研究基于 Transformer 的 LLM 是如何工作时，像这样的视觉化图对于下一章至关重要。

## 三、文本嵌入（用于句子和整个文档）

虽然词元嵌入是 LLM 运作的关键，但许多 LLM 应用需要对整个句子、段落甚至文本文档进行操作。这催生了专门生成文本嵌入的语言模型——用一个单一的向量来表示一段比单个词元更长的文本。

我们可以将文本嵌入模型看作是接收一段文本并最终产生一个单一向量来表示该文本，并以某种有用的形式捕捉其意义。图 2-10 展示了这个过程。

![](https://wiki.suncaper.net/download/attachments/183666652/image-2025-7-4_14-26-13.png?version=1&modificationDate=1783262008139&api=v2)

图 2-10. 在第 1 步中，我们使用嵌入模型提取特征并将输入文本转换为嵌入。

生成文本嵌入向量有多种方法。最常见的方法之一是平均模型产生的所有词元嵌入的值。然而，高质量的文本嵌入模型往往是专门为文本嵌入任务训练的。

我们可以使用 sentence-transformers 这个流行的包来利用预训练的嵌入模型来生成文本嵌入。这个包，就像上一章的 transformers 一样，可以用来加载公开可用的模型。为了说明创建嵌入的过程，我们使用 all-mpnet-base-v2 模型。注意，在第 4 章，我们将进一步探讨如何为你的任务选择一个嵌入模型。


```text
from sentence_transformers import SentenceTransformer

# 加载模型
model = SentenceTransformer("sentence-transformers/all-mpnet-base-v2")

# 将文本转换为文本嵌入
vector = model.encode("Best movie ever!")
```


嵌入向量的值的数量，或维度，取决于底层的嵌入模型。让我们为我们的模型探索一下：


```text
vector.shape

(768,)
```


这个句子现在被编码在这个维度为 768 个数值的单一向量中。在本书的第二部分，当我们开始看应用时，我们将开始看到这些文本嵌入向量在驱动从分类到语义搜索再到 RAG 的一切方面的巨大用处。

## 四、LLM 之外的词嵌入

嵌入即使在文本和语言生成之外也很有用。嵌入，即将有意义的向量表示赋给对象，在许多领域都很有用，包括推荐引擎和机器人技术。在本节中，我们将看看如何使用预训练的 word2vec 嵌入，并触及该方法如何创建词嵌入。

了解 word2vec 是如何训练的，将为你学习第 10 章的对比学习做好准备。然后在下一节，我们将看到这些嵌入如何用于推荐系统。

### 4.1、使用预训练的词嵌入

让我们看看如何使用 Gensim 库下载预训练的词嵌入（如 word2vec 或 GloVe）：


```text
import gensim.downloader as api

# 下载嵌入（66MB, glove, 在维基百科上训练, 向量大小: 50）
# 其他选项包括 "word2vec-google-news-300"
# 更多选项在 https://github.com/RaRe-Technologies/gensim-data
model = api.load("glove-wiki-gigaword-50")
```


在这里，我们下载了大量在维基百科上训练的单词的嵌入。然后我们可以通过查看特定单词（例如“king”）的最近邻来探索嵌入空间：


```text
model.most_similar([model['king']], topn=11)
```


输出：


```text
[('king', 1.0000001192092896),
 ('prince', 0.8236179351806641),
 ('queen', 0.7839043140411377),
 ('ii', 0.7746230363845825),
 ('emperor', 0.7736247777938843),
 ('son', 0.766719400882721),
 ('uncle', 0.7627150416374207),
 ('kingdom', 0.7542161345481873),
 ('throne', 0.7539914846420288),
 ('brother', 0.7492411136627197),
 ('ruler', 0.7434253692626953)]
```


### 4.2、Word2vec 算法和对比学习

在论文《Efficient estimation of word representations in vector space》中描述的 word2vec 算法，在《图解 Word2vec》（The Illustrated Word2vec）中有详细描述。这里的核心思想被浓缩了，因为我们在下一节讨论创建推荐引擎嵌入的一种方法时会以此为基础。

就像 LLM 一样，word2vec 是在从文本生成的样本上训练的。比方说，我们有来自弗兰克·赫伯特的《沙丘》小说中的文本“Thou shalt not make a machine in the likeness of a human mind”。该算法使用一个滑动窗口来生成训练样本。例如，我们可以有一个大小为 2 的窗口，这意味着我们考虑中心词两边的两个邻居。

嵌入是从一个分类任务中生成的。这个任务被用来训练一个神经网络，以预测单词是否通常出现在相同的上下文中（这里的上下文意味着在我们要建模的训练数据集的许多句子中）。我们可以把它想象成一个神经网络，它接受两个单词，如果它们倾向于出现在相同的上下文中，就输出 1，否则输出 0。

在滑动窗口的第一个位置，我们可以生成四个训练样本，如图 2-11 所示。

![](https://wiki.suncaper.net/download/attachments/183666652/image-2025-7-4_14-30-50.png?version=1&modificationDate=1783262008131&api=v2)

*图 2-11. 使用滑动窗口为 word2vec 算法生成训练样本，以便之后预测两个词是否是邻居。*

在每个产生的训练样本中，中心的词被用作一个输入，它的每个邻居在每个训练样本中都是一个独特的第二个输入。我们期望最终训练好的模型能够分类这种邻居关系，并且如果它接收到的两个输入词确实是邻居，就输出 1。这些训练样本在图 2-12 中可视化。

![](https://wiki.suncaper.net/download/attachments/183666652/image-2025-7-4_14-31-20.png?version=1&modificationDate=1783262008122&api=v2)

*图 2-12. 每个生成的训练样本都显示了一对相邻的词。*

然而，如果我们只有一个目标值为 1 的数据集，那么模型可以通过一直输出 1 来作弊并完美完成任务。为了解决这个问题，我们需要用不通常是邻居的词的例子来丰富我们的训练数据集。这些被称为负样本，如图 2-13 所示。

![](https://wiki.suncaper.net/download/attachments/183666652/image-2025-7-4_14-31-47.png?version=1&modificationDate=1783262008115&api=v2)

*图 2-13. 我们需要向我们的模型展示负样本：通常不是邻居的词。一个更好的模型能够更好地区分正样本和负样本。*

事实证明，我们选择负样本的方式不必太科学。许多有用的模型都源于简单地能够从随机生成的样本中检测出正样本的能力（受一个叫做噪声对比估计的重要思想启发，并在《Noise-contrastive estimation: A new estimation principle for unnormalized statistical models》中描述）。因此，在这种情况下，我们获取随机词并将它们添加到数据集中，并表明它们不是邻居（因此模型在看到它们时应该输出 0）。

至此，我们已经看到了 word2vec 的两个主要概念（图 2-14）：skip-gram，即选择邻近词的方法，和负采样（negative sampling），即通过从数据集中随机采样来添加负样本。

![](https://wiki.suncaper.net/download/attachments/183666652/image-2025-7-4_14-32-15.png?version=1&modificationDate=1783262008107&api=v2)

*图 2-14. Skip-gram 和负采样是 word2vec 算法背后的两个主要思想，并且在许多其他可以被表述为词元序列问题的问题中都很有用。*

我们可以从运行文本中生成数百万甚至数十亿这样的训练样本。在用这个数据集训练神经网络之前，我们需要做一些词元化决策，就像我们看到的 LLM 词元分析器一样，这些决策包括如何处理大小写和标点符号，以及我们希望词汇表中有多少个词元。

然后我们为每个词元创建一个嵌入向量，并随机初始化它们，如图 2-15 所示。在实践中，这是一个维度为 vocab_size x embedding_dimensions 的矩阵。

![](https://wiki.suncaper.net/download/thumbnails/183666652/image-2025-7-4_14-32-38.png?version=1&modificationDate=1783262008100&api=v2)

*图 2-15. 一个单词词汇表及其起始的、随机的、未初始化的嵌入向量。*

然后在一个模型上对每个样本进行训练，使其接收两个嵌入向量并预测它们是否相关。我们可以在图 2-16 中看到这是什么样的。

![](https://wiki.suncaper.net/download/attachments/183666652/image-2025-7-4_14-32-59.png?version=1&modificationDate=1783262008091&api=v2)

图 2-16. 一个神经网络被训练来预测两个词是否是邻居。它在训练过程中更新嵌入，以产生最终的、训练好的嵌入。

根据其预测是否正确，典型的机器学习训练步骤会更新嵌入，以便下次模型看到这两个向量时，它有更好的机会更正确。在训练过程结束时，我们为词汇表中的所有词元都获得了更好的嵌入。

这种一个模型接收两个向量并预测它们是否具有某种关系的想法是机器学习中最强大的思想之一，并且一次又一次地证明与语言模型配合得非常好。这就是为什么我们将第 10 章专门用于这个概念，以及它如何为特定任务（如句子嵌入和检索）优化语言模型。

同样的想法也是连接文本和图像等模态的核心，这对 AI 图像生成模型至关重要，我们将在关于多模态模型的第 9 章中看到。在这种形式中，一个模型被展示一个图像和一个标题，它应该预测该标题是否描述了该图像。

## 五、用于推荐系统的嵌入

正如我们所提到的，嵌入的概念在许多其他领域都很有用。在工业界，它被广泛用于推荐系统，例如。

### 5.1 通过嵌入推荐歌曲

在本节中，我们将使用 word2vec 算法，利用人工制作的音乐播放列表来嵌入歌曲。想象一下，如果我们把每首歌当作一个词或词元，把每个播放列表当作一个句子。然后，这些嵌入可以用来推荐经常一起出现在播放列表中的相似歌曲。

我们将使用的数据集是由康奈尔大学的陈硕（Shuo Chen）收集的。它包含了美国各地数百个广播电台的播放列表。图 2-17 展示了这个数据集。

![](https://wiki.suncaper.net/download/attachments/183666652/image-2025-7-4_14-34-7.png?version=1&modificationDate=1783262008085&api=v2)

*图 2-17. 为了获得能捕捉歌曲相似性的歌曲嵌入，我们将使用一个由多个播放列表集合组成的数据集，每个播放列表都包含一个歌曲列表。*

在看它是如何构建的之前，让我们先展示最终产品。所以让我们给它几首歌，看看它会推荐什么作为回应。

让我们从迈克尔·杰克逊的《Billie Jean》开始，这首歌的 ID 是 3822：


```text
# 我们将在下面详细定义和探索这个函数
print_recommendations(3822)

Use code with caution.PythonGenerated code

id      Title                      artist
4181    Kiss                       Prince & The Revolution
12749   Wanna Be Startin’ Somethin’ Michael Jackson
1506    The Way You Make Me Feel   Michael Jackson
3396    Holiday                    Madonna
500     Don’t Stop ‘Til You Get Enough Michael Jackson
```


这看起来很合理。麦当娜、普林斯和其他迈克尔·杰克逊的歌曲是最近的邻居。

让我们从流行音乐转向说唱，看看 2Pac 的《California Love》的邻居：

```text


```


```text
print_recommendations(842)


id      Title                      artist
413     If I Ruled the World (Imagine That) (w/ Lauryn Hill) Nas
196     I’ll Be Missing You        Puff Daddy & The Family
330     Hate It or Love It (w/ 50 Cent) The Game
211     Hypnotize                  The Notorious B.I.G.
5788    Drop It Like It’s Hot (w/ Pharrell) Snoop Dogg
```


又一个相当合理的列表！现在我们知道它有效，让我们看看如何构建这样一个系统。

### 5.2 训练一个歌曲嵌入模型

我们将从加载包含歌曲播放列表以及每首歌的元数据（如其标题和艺术家）的数据集开始：


```text
import pandas as pd
from urllib import request

# 获取播放列表数据集文件
data = request.urlopen('https://storage.googleapis.com/maps-premium/dataset/yes_complete/train.txt')

# 解析播放列表数据集文件。跳过前两行，因为它们只包含元数据
lines = data.read().decode("utf-8").split('\n')[2:]

# 删除只有一首歌的播放列表
playlists = [s.rstrip().split() for s in lines if len(s.split()) > 1]

# 加载歌曲元数据
songs_file = request.urlopen('https://storage.googleapis.com/maps-premium/dataset/yes_complete/song_hash.txt')
songs_file = songs_file.read().decode("utf-8").split('\n')
songs = [s.rstrip().split('\t') for s in songs_file]
songs_df = pd.DataFrame(data=songs, columns=['id', 'title', 'artist'])
songs_df = songs_df.set_index('id')
```


现在我们已经保存了它们，让我们检查一下 playlists 列表。它里面的每个元素都是一个包含歌曲 ID 列表的播放列表：


```text
print('Playlist #1:\n ', playlists[0], '\n')
print('Playlist #2:\n ', playlists[1])

Use code with caution.PythonGenerated code

Playlist #1:
  ['0', '1', '2', '3', '4', '5', ..., '43']

Playlist #2:
  ['78', '79', '80', '3', '62', ..., '210']
```


让我们训练模型：


```text
from gensim.models import Word2Vec

# 训练我们的 Word2Vec 模型
model = Word2Vec(
    playlists, vector_size=32, window=20, negative=50, min_count=1, workers=4
)
```


这需要一两分钟来训练，并为我们拥有的每首歌计算出嵌入。现在我们可以使用这些嵌入来找到相似的歌曲，就像我们之前对单词所做的那样：


```text
song_id = 2172
# 向模型询问与歌曲 #2172 相似的歌曲
model.wv.most_similar(positive=str(song_id))
```


输出：


```text
[('2976', 0.9977465271949768),
 ('3167', 0.9977430701255798),
 ('3094', 0.9975950717926025),
 ('2640', 0.9966474175453186),
 ('2849', 0.9963167905807495)]
```


这是嵌入与歌曲 2172 最相似的歌曲列表。

在这种情况下，这首歌是：


```text
print(songs_df.iloc[2172])

Use code with caution.PythonGenerated code

title     Fade To Black
artist        Metallica
Name: 2172, dtype: object
```


这导致了所有推荐都属于同一重金属和硬摇滚流派：


```text
import numpy as np

def print_recommendations(song_id):
    similar_songs = np.array(
        model.wv.most_similar(positive=str(song_id), topn=5)
    )[:,0]
    return songs_df.iloc[similar_songs]

# 提取推荐
print_recommendations(2172)

# 推荐结果
id      Title             artist
11473   Little Guitars    Van Halen
3167    Unchained         Van Halen
5586    The Last in Line  Dio
5634    Mr. Brownstone    Guns N’ Roses
3094    Breaking the Law  Judas Priest
```
