---
title: "01. LLM 的词元化（Tokenization）"
confluence_page_id: 183666644
confluence_url: https://wiki.suncaper.net/pages/viewpage.action?pageId=183666644
version: 1
updated_at: 2026-07-05T14:33:27.834Z
---
在撰写本文时，大多数人与语言模型交互的方式是通过一个提供用户与语言模型之间聊天界面的 Web 实验场。你可能会注意到，模型并非一次性生成其全部输出响应；实际上，它是一次生成一个词元。

但词元不仅是模型的输出，它们也是模型看待其输入的方式。发送给模型的文本提示首先被分解为词元，我们接下来将看到这一点。

# 一、词元分析器（Tokenizer）如何为语言模型准备输入

从外部看，生成式 LLM 接受一个输入提示并生成一个响应，如图 2-2 所示。

![](https://wiki.suncaper.net/download/attachments/183666644/image-2025-7-4_13-25-36.png?version=1&modificationDate=1783262007964&api=v2)

*图 2-2. 语言模型及其输入提示的高层视图。*

然而，在提示被呈现给语言模型之前，它首先必须经过一个词元分析器，该分析器将其分解成若干片段。你可以在 OpenAI 平台上找到一个展示 GPT-4 词元分析器的例子。如果我们将输入文本提供给它，它会显示如图 2-3 所示的输出，其中每个词元都用不同的颜色显示。

![](https://wiki.suncaper.net/download/attachments/183666644/image-2025-7-4_13-27-20.png?version=1&modificationDate=1783262007956&api=v2)

*图 2-3. 在模型处理文本之前，词元分析器将文本分解为单词或单词的一部分。它根据特定的方法和训练过程来执行此操作[。](https://www.google.com/url?sa=E&q=https%3A%2F%2Foreil.ly%2FovUWO%EF%BC%89%E3%80%82)*

让我们看一个代码示例，亲手与这些词元进行交互。在这里，我们将下载一个 LLM，并了解如何在用 LLM 生成文本之前对输入进行词元化。

# 二、下载并运行一个 LLM

让我们从加载模型及其词元分析器开始，就像我们在第一章中做的那样：


```text
from transformers import AutoModelForCausalLM, AutoTokenizer

# 加载模型和词元分析器
model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen1.5-0.5B-Chat",
    device_map="cuda",
    torch_dtype="auto",
    trust_remote_code=True,
)
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen1.5-0.5B-Chat")
```


然后我们可以进行实际的生成。我们首先声明我们的提示，然后对其进行词元化，再将这些词元传递给模型，模型将生成其输出。在这种情况下，我们要求模型只生成 20 个新词元：


```text
prompt = "Write an email apologizing to Sarah for the tragic gardening mishap. Explain how it happened.<|assistant|>"

# 对输入提示进行词元化
input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to("cuda")

# 生成文本
generation_output = model.generate(
    input_ids=input_ids,
    max_new_tokens=20
)

# 打印输出
print(tokenizer.decode(generation_output[0]))
```


输出：


```text
Write an email apologizing to Sarah for the tragic gardening mishap. Explain how it happened.<|assistant|>Dear Sarah,
I hope this message finds you well. I wanted to take a moment to express my
```


通过查看代码，我们可以看到模型实际上并未接收文本提示。相反，是词元分析器处理了输入提示，并将模型所需的信息返回到变量 input_ids 中，模型将该变量用作其输入。

让我们打印 input_ids 来看看它内部包含了什么：


```text
tensor([[    1, 14350,   385,  4876, 27746,  5281,   304, 19235,   363,
           278, 25305,   293, 16423,   292,   286,   728,   481, 29889,
         12027,  7420,   920,   372,  9559, 29889, 32001]], device='cuda:0')
```


这揭示了 LLM 响应的输入：一系列整数，如图 2-4 所示。每个整数都是一个特定词元（字符、单词或单词的一部分）的唯一 ID。这些 ID 引用了词元分析器内部的一个表，该表包含其所知的所有词元。

![](https://wiki.suncaper.net/download/attachments/183666644/image-2025-7-4_13-36-36.png?version=1&modificationDate=1783262007947&api=v2)

*图 2-4. 词元分析器处理输入提示，并为语言模型准备实际输入：一个词元 ID 列表。图中的具体词元 ID 仅为示例。*

如果我们想检查这些 ID，我们可以使用词元分析器的 decode 方法将 ID 翻译回我们可以阅读的文本：


```text
for id in input_ids[0]:
    print(tokenizer.decode(id))
```


这将打印（每个词元占一行）：


```text
<s>
Write
 an
 email
 apolog
izing
 to
 Sarah
 for
 the
 tragic
 gardening
 mish
ap
.
 Explain
 how
 it
 happened
.<
|
assistant
|
>
```


这就是词元分析器如何分解我们的输入提示。请注意以下几点：

-

第一个词元是 ID 1 (<s>)，一个表示文本开始的特殊词元。


-

一些词元是完整的单词（例如，Write, an, email）。


-

一些词元是单词的一部分（例如，apolog, izing, trag, ic）。


-

标点符号是它们自己的词元。


-

注意空格字符没有自己的词元。相反，部分词元（如 “izing” 和 “ic”）的开头有一个特殊的隐藏字符，表示它们与文本中前面的词元相连。没有那个特殊字符的词元被假定前面有一个空格。


在输出端，我们也可以通过打印 generation_output 变量来检查模型生成的词元。这显示了输入词元以及输出词元（我们将新词元用粗体标出）：


```text
tensor([[    1, 14350,   385,  4876, 27746,  5281,   304, 19235,   363,
           278, 25305,   293, 16423,   292,   286,   728,   481, 29889,
         12027,  7420,   920,   372,  9559, 29889, 32001,
         **3323,   622, 29901,  1619,   317,   3742,   406,  6225,
         11763,   363,   278, 19906,   292,   341,   728,   481,
            13,    13, 29928,   799**]], device='cuda:0')
```


这显示模型生成了词元 3323，即 'Sub'，然后是词元 622，即 'ject'。它们一起构成了单词 'Subject'。接着是词元 29901，即冒号 ':'...依此类推。

就像在输入端一样，我们在输出端也需要词元分析器将词元 ID 翻译成实际文本。我们使用词元分析器的 decode 方法来做到这一点。我们可以给它传递单个词元 ID 或一个 ID 列表：


```text
print(tokenizer.decode(3323))
print(tokenizer.decode(622))
print(tokenizer.decode([3323, 622]))
print(tokenizer.decode(29901))
```


输出如下：


```text
Sub
ject
Subject
:
```


# 三、词元分析器如何分解文本？

有三个主要因素决定了词元分析器如何分解输入提示。

首先，在模型设计时，模型的创建者选择一种词元化方法。流行的方法包括字节对编码（BPE）（被 GPT 模型广泛使用）和 WordPiece（被 BERT 使用）。这些方法相似之处在于它们都旨在优化一套高效的词元来表示文本数据集，但它们实现的方式不同。

其次，在选择方法之后，我们需要做出一些词元分析器的设计选择，比如词汇表大小和使用哪些特殊词元。更多内容请见“比较经过训练的 LLM 词元分析器”。

第三，词元分析器需要在特定的数据集上进行训练，以建立它能用来表示该数据集的最佳词汇表。即使我们设置了相同的方法和参数，一个在英文文本数据集上训练的词元分析器也会与另一个在代码数据集或多语言文本数据集上训练的词元分析器不同。

除了用于将输入文本处理成语言模型的输入外，词元分析器还用于处理语言模型的输出，将产生的词元 ID 转换为与之关联的输出单词或词元，如图 2-5 所示。

![](https://wiki.suncaper.net/download/attachments/183666644/image-2025-7-4_13-40-27.png?version=1&modificationDate=1783262007939&api=v2)

*图 2-5. 词元分析器也用于处理模型的输出，通过将输出的词元 ID 转换为与该 ID 关联的单词或词元。*

# 四、词、子词、字符与字节词元

我们刚才讨论的词元化方案称为子词（subword）词元化。这是最常用的词元化方案，但不是唯一的。四种值得注意的词元化方式如图 2-6 所示。让我们来逐一了解它们：

**4.1 词（Word）词元**
这种方法在早期的模型如 word2vec 中很常见，但在自然语言处理（NLP）中越来越少使用。然而，它的实用性使其在 NLP 之外的用例中得到应用，例如推荐系统，我们将在本章后面看到。
词词元化的一个挑战是，当新词进入数据集时，词元分析器可能无法处理这些在训练后出现的词。这也会导致词汇表中存在大量只有微小差异的词元（例如，apology, apologize, apologetic, apologist）。
后一个挑战通过子词词元化得到解决，因为它有一个表示 apolog 的词元，然后有后缀词元（如 -y, -ize, -etic, -ist），这些后缀与其他许多词元通用，从而形成一个更具表达力的词汇表。
![](https://wiki.suncaper.net/download/attachments/183666644/image-2025-7-4_13-41-51.png?version=1&modificationDate=1783262007931&api=v2)

*图 2-6. 有多种词元化方法，它们将文本分解成不同大小的组成部分（词、子词、字符和字节）。*

**4.2 子词（Subword）词元**
这种方法包含完整的单词和部分单词。除了前面提到的词汇表表达能力外，这种方法的另一个好处是它能够通过将新词元分解成更小的字符来表示新词，而这些字符往往是词汇表的一部分。

**4.3 字符（Character）词元**
这是另一种可以成功处理新词的方法，因为它有原始字母作为后备。虽然这使得表示更容易进行词元化，但它使建模更加困难。一个使用子词词元化的模型可以将“play”表示为一个词元，而一个使用字符级词元的模型除了要建模序列的其余部分外，还需要建模拼写出“p-l-a-y”的信息。
在 Transformer 模型有限的上下文长度内，子词词元相比字符词元具有能容纳更多文本的优势。因此，对于一个上下文长度为 1,024 的模型，使用子词词元化可能比使用字符词元容纳多大约三倍的文本（子词词元平均每个词元约三个字符）。

**4.5 字节（Byte）词元**
还有一种词元化方法将词元分解为用于表示 Unicode 字符的单个字节。像《CANINE: Pre-training an efficient tokenization-free encoder for language representation》这样的论文概述了这类方法，这也被称为“免词元化编码（tokenization-free encoding）”。其他研究如《ByT5: Towards a token-free future with pre-trained byte-to-byte models》表明，这可以是一种有竞争力的方法，尤其是在多语言场景中。

这里需要强调一个区别：一些子词词元分析器也把字节作为词元包含在它们的词汇表中，作为当它们遇到无法用其他方式表示的字符时的最终回退构件。例如，GPT-2 和 RoBERTa 的词元分析器就是这样做的。但这并不能使它们成为免词元化的字节级词元分析器，因为它们不是用这些字节来表示所有东西，而只是一个子集，我们将在下一节看到。

如果你想更深入地了解词元分析器，可以在《设计大型语言模型应用》（Designing Large Language Model Applications）一书中找到更详细的讨论。

# 五、比较经过训练的 LLM 词元分析器

我们之前指出了决定词元分析器中出现哪些词元的三个主要因素：词元化方法、我们用来初始化词元分析器的参数和特殊词元，以及词元分析器训练所用的数据集。让我们比较和对比一些实际训练过的词元分析器，看看这些选择如何改变它们的行为。这种比较将向我们展示，较新的词元分析器已经改变了它们的行为以提高模型性能，我们还将看到专门化的模型（如代码生成模型）通常需要专门化的词元分析器。

我们将使用多个词元分析器来编码以下文本：


```text
text = """
 English and CAPITALIZATION
 ?
鸟
show_tokens False None elif == >= else: two tabs:"	" Three tabs: "		"
 12.0*50=600
 """
```


这将使我们能够看到每个词元分析器如何处理多种不同类型的词元：

-

**大小写**（Capitalization）。


-

**非英语语言**。


-

**表情符号**（Emojis）。


-

包含关键字和常用于缩进的**空白字符**的**编程代码**（例如在 Python 等语言中）。


-

**数字**。


-

**特殊词元**（Special tokens）。这些是具有除表示文本之外作用的独特词元。它们包括指示文本开始或结束的词元（这是模型向系统发出已完成此代表示例的方式），或其他功能，我们将会看到。


让我们从旧到新的词元分析器来看看它们如何对这段文本进行词元化，以及这可能说明了关于语言模型的什么。我们将对文本进行词元化，然后使用这个函数用彩色背景打印每个词元：


```text
colors_list = [
    '102;194;165', '252;141;98', '141;160;203',
    '231;138;195', '166;216;84', '255;217;47'
]

def show_tokens(sentence, tokenizer_name):
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    token_ids = tokenizer(sentence).input_ids
    for idx, t in enumerate(token_ids):
        print(
            f'\x1b[0;30;48;2;{colors_list[idx % len(colors_list)]}m' +
            tokenizer.decode(t) +
            '\x1b[0m',
            end=' '
```


## 5.1 BERT base model (uncased) (2018)

**词元化方法**：WordPiece，在《Japanese and Korean voice search》中引入。

**词汇表大小**：30,522

**特殊词元**：

-

unk_token [UNK]：一个未知词元，词元分析器没有为其提供特定编码。


-

sep_token [SEP]：一个分隔符，用于支持需要向模型提供两个文本的某些任务（在这种情况下，模型被称为交叉编码器）。一个例子是重排序，我们将在第 8 章看到。


-

pad_token [PAD]：一个填充词元，用于填充模型输入中未使用的位置（因为模型期望特定长度的输入，即其上下文大小）。


-

cls_token [CLS]：用于分类任务的特殊分类词元，我们将在第 4 章看到。


-

mask_token [MASK]：一个掩码词元，用于在训练过程中隐藏词元。


**词元化文本**：
[CLS] english token and capital ##ization ##s false none eli [UNK] [UNK] ##f = = > = else : two show _ tab ##s : " " three tab ##s : " " 12 . 0 * 50 = 600 [SEP]

#### ![](https://wiki.suncaper.net/download/attachments/183666644/image-2025-7-4_14-9-22.png?version=1&modificationDate=1783262007922&api=v2)

BERT 发布了两个主要版本：区分大小写版（cased，保留大小写）和不区分大小写版（uncased，所有大写字母首先被转换为小写字母）。对于不区分大小写（且更受欢迎）的 BERT 词元分析器版本，我们注意到：

-

换行符消失了，这使得模型对编码在换行符中的信息（例如，聊天记录中每一轮对话都在新的一行）视而不见。


-

所有文本都是小写。


-

单词 “capitalization” 被编码为两个子词元：capital 和 ##ization。## 字符用于指示此词元是连接到前一个词元的部分词元。这也是一种指示空格位置的方法，因为假定前面没有 ## 的词元前面有一个空格。


-

表情符号和中文字符消失了，并被替换为表示“未知词元”的 [UNK] 特殊词元。


## 5.2 BERT base model (cased) (2018)

**词元化方法**：WordPiece

**词汇表大小**：28,996

**特殊词元**：与不区分大小写版本相同

**词元化文本**：
[CLS] English [UNK] and CA ##PI ##TA [UNK] show _ token ##L ##I ##s F ##Z ##als ##AT ##ION ##e None el ##if = = > = else : two ta ##bs : " " 600 [SEP] Three ta ##bs : " " 12 . 0 * 50 =

区分大小写的 BERT 词元分析器版本主要区别在于包含了大写词元。

-

注意 “CAPITALIZATION” 现在被表示为八个词元：CA ##PI ##TA ##L ##I ##Z ##AT ##ION。


-

两个 BERT 词元分析器都将输入包裹在一个起始的 [CLS] 词元和一个结束的 [SEP] 词元之间。[CLS] 和 [SEP] 是用于包裹输入文本的实用词元，它们有各自的用途。[CLS] 代表分类（classification），因为它是有时用于句子分类的词元。[SEP] 代表分隔符（separator），因为它用于在某些需要向模型传递两个句子的应用中分隔句子（例如，在第 8 章中，我们将使用 [SEP] 词元来分隔查询文本和候选结果）。


## 5.3 GPT-2 (2019)

**词元化方法**：字节对编码（BPE），在《Neural machine translation of rare words with subword units》中引入。

**词汇表大小**：50,257

**特殊词元**：<|endoftext|>

**词元化文本**：
English and CAP ITAL IZ � � � � � � show _ t ok ens ATION False None el Three tabs : " " 12 . 0 * 50 = 600 if == >= else : two

对于 GPT-2 词元分析器，我们注意到以下几点：

-

换行符在词元分析器中得到了表示。


-

保留了大小写，单词 “CAPITALIZATION” 被表示为四个词元。


-

? 和 鸟 字符现在每个都被表示为多个词元。虽然我们看到这些词元被打印为 � 字符，但它们实际上代表不同的词元。例如，? 表情符号被分解为词元 ID 为 8582、236 和 113 的词元。词元分析器成功地从这些词元重构了原始字符。我们可以通过打印 tokenizer.decode([8582, 236, 113]) 来看到这一点，它会打印出 ?。


-

两个制表符被表示为两个词元（在该词汇表中是词元编号 197），四个空格被表示为三个词元（编号 220），最后一个空格是关闭引号字符词元的一部分。


>

**注意**
空白字符的重要性何在？这些对于模型理解或生成代码非常重要。一个使用单个词元来表示四个连续空白字符的模型更适应 Python 代码数据集。虽然一个模型可以通过将它表示为四个不同的词元来工作，但这确实使建模更加困难，因为模型需要跟踪缩进级别，这通常会导致性能下降。这是一个词元化选择可以帮助模型在特定任务上改进的例子。

## 5. 4 Flan-T5 (2022)

**词元化方法**：Flan-T5 使用一种名为 SentencePiece 的词元分析器实现，该实现在《SentencePiece: A simple and language independent subword tokenizer and detokenizer for neural text processing》中引入，支持 BPE 和 unigram 语言模型（在《Subword regularization: Improving neural network translation models with multiple subword candidates》中描述）。

**词汇表大小**：32,100

**特殊词元**：

-

  -

unk_token <unk>


  -

pad_token <pad>


**词元化文本**：
English and CA PI Fal s e TAL IZ ATION <unk> <unk> None e l if = = > = else : two show _ to ken s tab s : " " Three tab s : " " 12. 0 * 50 = 600 </s>

Flan-T5 系列模型使用 SentencePiece 方法。我们注意到：

-

没有换行符或空白词元；这将使模型难以处理代码。


-

表情符号和中文字符都被替换为 <unk> 词元，使模型完全看不到它们。


## 5.5 GPT-4 (2023)

**词元化方法**：BPE

**词汇表大小**：略超 100,000

**特殊词元**：

-

<|endoftext|>


-

中间填充（Fill in the middle）词元。这三个词元使 LLM 不仅能根据其前面的文本，还能考虑其后面的文本来生成补全。该方法在论文《Efficient training of language models to fill in the middle》中有更详细的解释；其确切细节超出了本书的范围。这些特殊词元是：

  -

<|fim_prefix|>


  -

<|fim_middle|>


  -

<|fim_suffix|>


**词元化文本**：
English and CAPITAL IZATION � � � � � � show _tokens Three False tabs : " " 12 . 0 * 50 = None elif == >= else : two tabs : " " 600

GPT-4 词元分析器的行为与其祖先 GPT-2 词元分析器相似。一些区别是：

-

GPT-4 词元分析器将四个空格表示为单个词元。实际上，它对最多 83 个空白字符的每个序列都有一个特定的词元。


-

Python 关键字 elif 在 GPT-4 中有自己的词元。这一点和前一点都源于该模型除了自然语言外还专注于代码。


-

GPT-4 词元分析器使用更少的词元来表示大多数单词。这里的例子包括 “CAPITALIZATION”（两个词元对四个）和 “tokens”（一个词元对三个）。


-

请回顾我们关于 GPT-2 词元分析器中关于 � 词元的说法。


## 5.6 StarCoder2 (2024)

StarCoder2 是一个 150 亿参数的模型，专注于生成代码，在论文《StarCoder 2 and the stack v2: The next generation》中有所描述，它延续了原始 StarCoder 在《StarCoder: May the source be with you!》中的工作。

**词元化方法**：字节对编码 (BPE)

**词汇表大小**：49,152

**特殊词元示例**：

-

<|endoftext|>


-

中间填充词元：

  -

<fim_prefix>


  -

<fim_middle>


  -

<fim_suffix>


  -

<fim_pad>


-

当表示代码时，管理上下文很重要。一个文件可能会调用在不同文件中定义的函数。因此，模型需要某种方式来识别同一代码仓库中不同文件里的代码，同时区分不同仓库中的代码。这就是为什么 StarCoder2 使用特殊词元来表示仓库名称和文件名：

  -

<filename>


  -

<reponame>


  -

<gh_stars>


**词元化文本**：
English and CAPITAL IZATION � � � � � show _ tokens Three False None tabs : " " 1 2 . 0 * 5 0 = 6 0 0 elif == >= else : two

这是一个专注于代码生成的编码器：

-

与 GPT-4 类似，它将一串空白字符编码为单个词元。


-

与我们迄今所见的所有模型的一个主要区别是，每个数字都被分配了它自己的词元（所以 600 变成了 6 0 0）。这里的假设是，这将导致对数字和数学更好的表示。例如，在 GPT-2 中，数字 870 被表示为单个词元。但 871 被表示为两个词元（8 和 71）。你可以直观地看到这可能会如何混淆模型及其表示数字的方式。


## 5. 7 Galactica

Galactica 模型在《Galactica: A large language model for science》中描述，专注于科学知识，并在许多科学论文、参考资料和知识库上进行训练。它特别关注词元化，使其对所代表数据集的细微差别更加敏感。例如，它包括用于引文、推理、数学、氨基酸序列和 DNA 序列的特殊词元。

**词元化方法**：字节对编码 (BPE)

**词汇表大小**：50,000

**特殊词元**：

-

<s>, <pad>, </s>, <unk>


-

**引用**: 引文被包裹在两个特殊词元之间：

  -

[START_REF]


  -

[END_REF]


  -

论文中的一个用法示例是：Recurrent neural networks, long short-term memory [START_REF]Long Short-Term Memory, Hochreiter[END_REF]


-

**分步推理**:

  -

<work> 是一个有趣的词元，模型用它来进行思维链（chain-of-thought）推理。


**词元化文本**:
English and CAP ITAL � � � � � � � show _ tokens IZATION False None elif == > = Three t abs : " " 1 2 . 0 * 5 0 = 6 0 0 else : two t abs : " "

Galactica 词元分析器的行为与 StarCoder2 类似，因为它也考虑了代码。它也以同样的方式编码空白字符：为不同长度的空白序列分配单个词元。但它的不同之处在于，它对制表符也这样做。因此，在我们迄今见过的所有词元分析器中，它是唯一一个为由两个制表符组成的字符串 ('\t\t') 分配单个词元的。

## 5. 8 Phi-3 (和 Llama 2)

我们在本书中研究的 Phi-3 模型重用了 Llama 2 的词元分析器，但增加了一些特殊词元。

**词元化方法**：字节对编码 (BPE)

**词汇表大小**：32,000

**特殊词元**：

-

<|endoftext|>


-

**聊天词元**: 随着聊天 LLM 在 2023 年的普及，LLM 的对话性质开始成为一个主要用例。词元分析器已通过增加指示对话轮次和每个发言者角色的词元来适应这一方向。这些特殊词元包括：

  -

<|user|>


  -

<|assistant|>


  -

<|system|>


现在，我们可以通过并排查看所有这些示例来回顾我们的考察：

![](https://wiki.suncaper.net/download/attachments/183666644/image-2025-7-4_14-16-23.png?version=1&modificationDate=1783262007910&api=v2)


## 6. 词元分析器属性

前面对训练好的词元分析器的导览展示了实际词元分析器之间存在的多种差异。但究竟是什么决定了它们的词元化行为呢？有三组主要的设计选择决定了词元分析器如何分解文本：词元化方法、初始化参数以及词元分析器目标数据的领域。

-

**词元化方法**
正如我们所见，有多种词元化方法，其中字节对编码（BPE）是比较流行的一种。这些方法中的每一种都概述了一种算法，用于如何选择一套合适的词元来表示一个数据集。你可以在 Hugging Face 总结词元分析器的页面上找到所有这些方法的精彩概述。


-

**词元分析器参数**
在选择词元化方法后，LLM 设计者需要对词元分析器的参数做出一些决定。这些包括：

  -

**词汇表大小**
词元分析器的词汇表中要保留多少个词元？（30K 和 50K 通常被用作词汇表大小，但我们越来越多地看到更大的尺寸，如 100K。）


  -

**特殊词元**
我们希望模型跟踪哪些特殊词元？我们可以根据需要添加任意数量的特殊词元，特别是如果我们想为特殊用例构建 LLM。常见的选择包括：

    -

文本开始词元（例如，<s>）


    -

文本结束词元


    -

填充词元


    -

未知词元


    -

CLS 词元


    -

掩码词元


    -

除此之外，LLM 设计者可以添加有助于更好地建模他们试图关注的问题领域的词元，就像我们看到的 Galactica 的 <work> 和 [START_REF] 词元一样。


  -

**大小写**
在像英语这样的语言中，我们希望如何处理大小写？我们应该把所有东西都转换成小写吗？（名称的大小写通常带有有用的信息，但我们是否想在全大写版本的单词上浪费词元词汇表空间？）


-

**数据领域**
即使我们选择相同的方法和参数，词元分析器的行为也会因其训练的数据集而异（甚至在我们开始模型训练之前）。前面提到的词元化方法通过优化词汇表来表示特定数据集。从我们的导览中，我们已经看到了这对代码和多语言文本等数据集的影响。

例如，对于代码，我们看到一个以文本为中心的词元分析器可能会像这样对缩进空格进行词元化（我们将用颜色高亮显示一些词元）：


```text
def add_numbers(a, b):
...."""Add the two numbers `a` and `b`."""
....return a + b
```


-


这对于一个以代码为中心的模型来说可能不是最优的。以代码为中心的模型通常通过做出不同的词元化选择来改进：


```text
def add_ numbers(a, b):
.... """Add the two numbers `a` and `b`.
.... return a + b
```


这些词元化选择使模型的工作更容易，因此其性能有更高的提升概率。


你可以在 Hugging Face 课程的“词元分析器”部分和《Natural Language Processing with Transformers, Revised Edition》中找到更详细的关于训练词元分析器的教程。
