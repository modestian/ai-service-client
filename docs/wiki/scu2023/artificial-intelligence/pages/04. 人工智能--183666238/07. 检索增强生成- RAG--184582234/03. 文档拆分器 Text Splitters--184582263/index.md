---
title: "03. 文档拆分器 Text Splitters"
confluence_page_id: 184582263
confluence_url: https://wiki.suncaper.net/pages/viewpage.action?pageId=184582263
version: 1
updated_at: 2026-07-07T16:26:58.305Z
---
当拿到统一的一个Document对象后，接下来需要切分成Chunks。如果不切分，而是考虑作为一个整体的Document对象，会存在两点问题：

1. 假设提问的Query的答案出现在某一个Document对象中，那么将检索到的整个Document对象直接放入Prompt中并多，对大模型后续的推理影响越大。
1. 任何一个大模型都存在最大输入的 **Token限制 **，如果一个Document非常大，比如一个几百兆的PDF，那么大模型肯定无法容纳如此多的信息。

基于此，一个有效的解决方案就是将完整的Document对象进行 **分块处理（Chunking) **。无论是在存储还是检索过程中，都将以这些 **块(chunks) **为基本单位，这样有效地避免内容不相关性问题和超出最大输入限制的问题。

### **Chunking拆分的策略**

**方法1：根据句子切分**：这种方法按照自然句子边界进行切分，以保持语义完整性。

**方法2：按照固定字符数来切分**：这种策略根据特定的字符数量来划分文本，但可能会在不适当的位置切断句子。

**方法3：按固定字符数来切分，结合重叠窗口（overlapping windows）**：此方法与按字符数切分相似，但通过重叠窗口技术避免切分关键内容，确保信息连贯性。

**方法4：递归字符切分方法**：通过递归字符方式动态确定切分点，这种方法可以根据文档的复杂性和内容密度来调整块的大小。

**方法5：根据语义内容切分**：这种 **高级策略 **依据文本的语义内容来划分块，旨在保持相关信息的集中和完整，适用于需要高度语义保持的应用场景。

第2种⽅法（按照字符数切分）和第3种⽅法（按固定字符数切分结合重叠窗口）主要基于字符进⾏⽂本的切分，而不考虑⽂章的实际内容和语义。这种⽅式虽简单，但可能会导致 **主题或语义上的断****裂 **。

相对而⾔，第4种递归⽅法更加灵活和⾼效，它结合了固定⻓度切分和语义分析。通常是 **首选策****略 **，因为它能够更好地确保每个段落包含⼀个完整的主题。

而第5种⽅法，基于语义的分割虽然能精确地切分出完整的主题段落，但这种⽅法效率较低。它需要运⾏复杂的分段算法（segmentation algorithm）， **处理速度较慢 **，并且 **段落长度可能极不均****匀 **（有的主题段落可能很⻓，而有的则较短）。因此，尽管它在某些需要⾼精度语义保持的场景下有其应⽤价值，但并 **不适合所有情况 **。

这些方法各有优势和局限，选择适当的分块策略取决于具体的应用需求和预期的检索效果。接下来我们依次尝试用常规手段应该如何实现上述几种方法的文本切分。

几个常用的文档切分器的方法的调用


```text
#方式1：传入的参数类型：字符串; 返回值类型：List[str]
split_text(xxx)

#方式2：传入的参数类型：List[str]; 返回值类型：List[Document]
create_documents(xxx) #底层调用了split_text(xxx)

#方式3：传入的参数类型：List[Document]; 返回值类型：List[Document]
split_documents(xxx) #底层调用了create_documents()
```


## **文档拆分具体实现**

LangChain提供了许多不同类型的文档切分器

官网地址：[https://python.langchain.com/api_reference/text_splitters/index.html](https://python.langchain.com/api_reference/text_splitters/index.html)

### **CharacterTextSplitter-**字符分割器

参数情况说明：

- **chunk_size **：每个切块的最大token数量，默认值为4000。
- **chunk_overlap **：相邻两个切块之间的最大重叠token数量，默认值为200。
- **separator **：分割使用的分隔符，默认值为"\n\n"。
- **length_function **：用于计算切块长度的方法。默认赋值为父类TextSplitter的len函数。

举例1：字符串文本的分割


```text
# 1.导入相关依赖
from langchain_text_splitters import CharacterTextSplitter

# 2.示例文本
text = """
LangChain 是一个用于开发由语言模型驱动的应用程序的框架的。它提供了一套工具和抽象，使开发者
能够更容易地构建复杂的应用程序。
"""
# 3.定义字符分割器
splitter = CharacterTextSplitter(
    chunk_size=50,  # 每块大小
    chunk_overlap=5,  # 块与块之间的重复字符数
    # length_function=len,
    separator=""  # 设置为空字符串时，表示禁用分隔符优先
)
# 4.分割文本
texts = splitter.split_text(text)
# 5.打印结果
for i, chunk in enumerate(texts):
    print(f"块 {i + 1}:长度：{len(chunk)}")
    print(chunk)
    print("-" * 50)
```


说明：若必须禁用分隔符（如处理无空格文本），需**容忍实际块长略小于 ****chunk_size **（尤其对中文）

举例2：指定分割符


```text
# 1.导入相关依赖
from langchain_text_splitters import CharacterTextSplitter

# 2.定义要分割的文本
text = "这是一个示例文本啊。我们将使用CharacterTextSplitter将其分割成小块。分割基于字符数。"
# 3.定义分割器实例
text_splitter = CharacterTextSplitter(
    chunk_size=30,  # 每个块的最大字符数
    chunk_overlap=5,  # 块之间的重叠字符数
    separator="。",  # 按句号分割
)
# 4.开始分割
chunks = text_splitter.split_text(text)
# 5.打印效果
for i, chunk in enumerate(chunks):
    print(f"块 {i + 1}:长度：{len(chunk)}")
    print(chunk)
    print("-" * 50)
```


**separator优先原则**：当设置了 **separator **（如"。"），分割器会首先尝试在分隔符处分割，然后再考虑 chunk_size。这是为了避免在句子中间硬性切断。这种设计是为了：

1. 优先保持语义完整性（不切断句子）
1. 避免产生无意义的碎片（如半个单词/不完整句子）
1. 如果 **chunk_size** 比片段小，无法拆分片段，导致 overlap失效
1. chunk_overlap仅在合并后的片段之间生效（如果 **chunk_size** 足够大）。如果没有合并的片段，则 overlap失效。

### **RecursiveCharacterTextSplitter：****递归字符文本切分器(最常用)**

文档切分器中较常用的是 **RecursiveCharacterTextSplitter (递归字符文本切分器) **，遇到 **特定字符 **时进行分割。默认情况下，它尝试进行切割的字符包括 **["\n\n", "\n", " ", ""] **。

具体为：根据第一个字符进行切块，但如果任何切块太大，则会继续移动到下一个字符继续切块，以此类推。

此外，还可以考虑添加，。等分割字符。

**特点**：

- **保留上下文**：优先在自然语言边界（如段落、句子结尾）处分割， **减少信息碎片化 **。
- **智能分段**：通过递归尝试多种分隔符，将文本分割为大小接近chunk_size的片段。
- **灵活适配**：适用于多种文本类型（代码、Markdown、普通文本等），是LangChain中 **最通用 **的文本拆分器。

参数情况说明：

- **chunk_size **：每个切块的最大字符数量，默认值为4000。
- **chunk_overlap **：相邻两个切块之间的最大重叠字符数量，默认值为200。
-

**add_start_index**：如果为 `True`，则在元数据中包含块的起始索引。默认值为False。


- **length_function **：用于计算切块长度的方法。默认赋值为父类TextSplitter的len函数。

例：切割文本


```text
# 1.导入相关依赖
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 2.定义RecursiveCharacterTextSplitter分割器对象
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=10,
    chunk_overlap=0,
    add_start_index=True,
)
# 3.定义拆分的内容
text = "LangChain框架特性\n\n多模型集成(GPT/Claude)\n记忆管理功能\n链式调用设计。文档分析场景示例：需要处理PDF/Word等格式。"
# 4.拆分器分割
paragraphs = text_splitter.split_text(text)
for para in paragraphs:
    print(para)
    print('-------')


```


例2：使用create_documents()方法演示，传入字符串列表，返回Document对象列表


```text
# 1.导入相关依赖
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 2.定义RecursiveCharacterTextSplitter分割器对象
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=10,
    chunk_overlap=0,
    add_start_index=True,
)
# 3.定义分割的内容
list = [
    "LangChain框架特性\n\n多模型集成(GPT/Claude)\n记忆管理功能\n链式调用设计。文档分析场景示例：需要处理PDF/Word等格式。"]
# 4.分割器分割
# create_documents()：形参是字符串列表，返回值是Document的列表
paragraphs = text_splitter.create_documents(list)
for para in paragraphs:
    print(para)
    print('-------')
```


**分割过程**

**第一阶段：顶级分割（按 ****\n\n ****）**

1. 首次分割：


```text
text.split("\n\n") →
[
"LangChain框架特性",
"多模型集成(GPT/Claude)\n记忆管理功能\n链式调用设计。文档分析场景示例：需要处理
PDF/Word等格式。"
]
```


- 第一部分长度：13字符 > 10 → 需要继续分割
- 第二部分长度：79字符 > 10 → 需要继续分割

**第二阶段：递归分割第一部分 ****"LangChain框架特性"**

1. 尝试 **\n **：无匹配
1. 尝试 （空格）：检查字符串**"LangChain框架特性" **（无空格）
1. 回退到 **"" **（字符级分割）：


```text
list("LangChain框架特性") →
['L','a','n','g','C','h','a','i','n','框','架','特','性'
```


- 前10字符： **"LangChain框" **
- 剩余部分： **"架特性**"

**第三阶段：递归分割第二部分（长段落）**

1.按 **\n **分割：


```text
"多模型集成(GPT/Claude)\n记忆管理功能\n链式调用设计。文档...".split("\n") →
[
"多模型集成(GPT/Claude)", # 17字符
"记忆管理功能", # 6字符
"链式调用设计。文档分析场景示例：需要处理PDF/Word等格式。" # 36字符
]
```


- 第1块：17字符 > 10 → 继续分割
- 第2块：6字符 ≤ 10 → 直接保留
- 第3块：36字符 > 10 → 继续分割

2.分割 **"多模型集成(GPT/Claude)" **：

- 尝试 ：无空格
- 回退到 **"" **：

  - 前10字符： **"多模型集成(GPT" **
  - 剩余7字符： **"/Claude)" **


3.分割 **"链式调用设计。文档分析场景示例：需要处理PDF/Word等格式。" **：

- 尝试 ：无空格
- 回退到 **"" **：

  -

按10字符分段


举例3：使用split_documents()方法演示，利用PDFLoader加载文档，对文档的内容用递归切割器切割


```text
# 1.导入相关依赖
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 2.定义PyPDFLoader加载器
loader = PyPDFLoader("../data/demo.pdf")
# 3.加载和切割文档对象
docs = loader.load()  # 返回Document对象构成的list
# print(f"第0页：\n{docs[0]}")
# 4.定义切割器
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=200,
    chunk_overlap=0,
    length_function=len,
    add_start_index=True,
)
# 5.对pdf内容进行切割得到文档对象
paragraphs = text_splitter.split_documents(docs)
for para in paragraphs:
    print(para.page_content)
    print('-------')


```


举例4：**自定义分隔符 **

有些书写系统没有单词边界，例如中文、日文和泰文。使用默认分隔符列表["\n\n", "\n", " ", ""]分割文本可能导致单词错误的分割。为了保持单词在一起，你可以自定义分割字符，覆盖分隔符列表以包含额外的标点符号。


```text
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=200,
    chunk_overlap=20,  # 增加重叠字符
    separators=["\n\n", "\n", "。", "！", "？", "……", "，", ""],  # 添加中文标点
    length_function=len,
    keep_separator=True  # 保留句尾标点（如 ……），避免切割后丢失语气和逻辑
)
```


效果：算法优先在句号、省略号处切割，保持句子完整性。

### **TokenTextSplitter-****按Token的数量分割**

**什么是Token？ **

对模型而言，Token是文本的最小处理单位。例如：

- 英文： **"hello"** → 1个Token， **"ChatGPT"** → 2个Token（ **"Chat"** + **"GPT" **）。
- 中文： **"人工智能"** → 可能拆分为2-3个Token（取决于分词器）。

**为什么按Token分割？ **

- 语言模型对输入长度的限制是基于Token数（如GPT-4的8k/32k Token上限），直接按字符或单词分割可能导致实际Token数超限。（确保每个文本块不超过模型的Token上限）
- 大语言模型(LLM)通常是以token的数量作为其计量(或收费)的依据，所以采用token分割也有助于我们在使用时更方便的控制成本。

**TokenTextSplitter 使用说明： **

- 核心依据：Token数量 + 自然边界。（TokenTextSplitter 严格按照 token 数量进行分割，但同时会优先在自然边界（如句尾）处切断，以尽量保证语义的完整性。）
- 优点：与LLM的Token计数逻辑一致，能尽量保持语义完整
- 缺点：对非英语或特定领域文本，Token化效果可能不佳
- 典型场景：需要精确控制Token数输入LLM的场景

举例1：使用TokenTextSplitter


```text
# 1.导入相关依赖
from langchain_text_splitters import  TokenTextSplitter

# 2.初始化 TokenTextSplitter
text_splitter = TokenTextSplitter(
    chunk_size=33,  # 最大 token 数为 32
    chunk_overlap=0,  # 重叠 token 数为 0
    encoding_name="cl100k_base",  # 使用 OpenAI 的编码器,将文本转换为 token 序列
)
# 3.定义文本
text = "人工智能是一个强大的开发框架。它支持多种语言模型和工具链。人工智能是指通过计算机程序模拟人类智能的一门科学。自20世纪50年代诞生以来，人工智能经历了多次起伏。"
# 4.开始切割
texts = text_splitter.split_text(text)
# 打印分割结果
print(f"原始文本被分割成了 {len(texts)} 个块:")
for i, chunk in enumerate(texts):
    print(f"块 {i + 1}: 长度：{len(chunk)} 内容：{chunk}")
    print("-" * 50)


```


- **1、第一块 (29字符) **：内容是一个完整的句子，以句号结尾。TokenTextSplitter识别到这是一个自然的语义边界，即使这里的 token 数量可能尚未达到 33，它也选择在此处切割，以保证第一块语义的完整性。
- **2、第二块 (32字符) **：内容包含了另一个完整句子 **“人工智能是指...一门科学。” **以及下一句的开头 **“自 ****20世纪50” **。分割器在处理完第一个句子的 token 后，可能 token 数量已经接近 **chunk_size **，于是
- 在下一个自然边界（这里是句号）之后继续读取了少量 token（“自20世纪50”），直到非常接近 33token 的限制。
- **注意**：“50” 之后被切断，是因为编码器很可能将“50”识别为一个独立的 token，而“年代”是另一个 token。为了保证 token 的完整性，它不会在“50”字符中间切断。
- **3、第三块 (19字符) **：是第二块中断内容的剩余部分，形成了一个较短的块。这是因为剩余内容本身的token 数量就较少。
- 特别注意：**字符长度不等于 Token 数量**。

举例2：使用CharacterTextSplitter


```text
# 1.导入相关依赖
from langchain_text_splitters import CharacterTextSplitter
import tiktoken  # 用于计算Token数量

# 2.定义通过Token切割器
text_splitter = CharacterTextSplitter.from_tiktoken_encoder(
    encoding_name="cl100k_base",  # 使用 OpenAI 的编码器
    chunk_size=18,
    chunk_overlap=0,
    separator="。",  # 指定中文句号为分隔符
    keep_separator=False,  # chunk中是否保留分隔符
)
# 3.定义文本
text = "人工智能是一个强大的开发框架。它支持多种语言模型和工具链。今天天气很好，想出去踏青。但是又比较懒不想出去，怎么办"
# 4.开始切割
texts = text_splitter.split_text(text)
print(f"分割后的块数: {len(texts)}")
# 5.初始化tiktoken编码器（用于Token计数）
encoder = tiktoken.get_encoding("cl100k_base")  # 确保与CharacterTextSplitter的encoding_name一致
# 6.打印每个块的Token数和内容
for i, chunk in enumerate(texts):
    tokens = encoder.encode(chunk)  # 现在encoder已定义
    print(f"块 {i + 1}: {len(tokens)} Token\n内容: {chunk}\n")


```


### **SemanticChunker：语义分块**

SemanticChunking（语义分块）是 LangChain 中一种更高级的文本分割方法，它超越了传统的基于字符或固定大小的分块方式，而是根据 **文本的语义结构 **进行智能分块，使每个分块保持 **语义完整性 **，从而提高检索增强生成(RAG)等应用的效果

（`SemanticChunker` 不是 LangChain 的内置组件，而是属于 langchain-experimental 包，这是一个 实验性功能 的扩展库，包含了一些尚未稳定或官方不推荐生产使用的模块，不建议生产环境使用）

核心逻辑：

- 先将文本拆分为小的 “语义单元”（如句子 / 短句）；
- 用 Embedding 模型将每个单元转为向量；
- 计算相邻单元的**语义相似度**（余弦相似度）；
- 当相似度低于阈值时，判定为 “语义边界”，在此处切分文本块。

**语义分割 vs 传统分割**


| 分块方式 | 核心逻辑 | 缺点 | SemanticChunker 优势 |
| --- | --- | --- | --- |
| RecursiveCharacterTextSplitter | 固定字符数 + 分隔符 | 可能切断完整语义（如拆分完整段落 / 知识点） | 按语义边界切分，保留完整知识点 |
| CharacterTextSplitter | 纯字符数分割 | 完全无视语义，碎片化严重 | 基于语义相似度，分块更贴合人类理解 |
| MarkdownHeaderTextSplitter | 按 Markdown 标题分割 | 仅适配 Markdown 格式 | 适配任意文本格式，通用性更强 |

例子：使用通义千问 Embedding 作为语义计算基础


```text
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_experimental.text_splitter import SemanticChunker

embeddings = DashScopeEmbeddings(
    model="text-embedding-v2"
)
# 3.定义文本
text ="""
建筑行业审标系统是招投标环节的核心工具，主要应用于三个场景：
1. 招投标文件审核：自动校验文件格式、资质文件完整性；
2. 资质验证：对比投标人资质与招标要求的匹配度；
3. 工程量核对：校验投标报价与工程量清单的一致性。

OpenSearch是开源搜索引擎，支持向量检索和关键词检索的混合查询，
在RAG系统中，它可以同时兼顾语义精准度和检索效率，
是企业级RAG系统的主流存储方案之一。
"""
text_splitter = SemanticChunker(
    embeddings=embeddings,
    breakpoint_threshold_type="percentile", # 断点阈值类型：字面值["百分位数", "标准差", "四分位距", "梯度"] 选其一
    breakpoint_threshold_amount=65.0 #断点阈值数量 (极低阈值 → 高分割敏感度)
)
docs = text_splitter.create_documents(texts = [text])
for doc in docs:
    print(doc)
```


**关于参数的说明：**

**breakpoint_threshold_type **（断点阈值类型）

**作用**：定义文本语义边界的检测算法，决定何时分割文本块。

可选值及原理：

![](https://wiki.suncaper.net/download/attachments/184582263/image-2026-2-27_10-5-30.png?version=1&modificationDate=1783441618387&api=v2)

**breakpoint_threshold_amount **（断点阈值量）

**作用**：控制分割的**粒度敏感度**，值越小分割越细（块越多），值越大分割越粗（块越少）。

取值范围与示例：

- **percentile** 模式：0.0~100.0，用户代码设 **65.0** 表示仅当余弦距离 > 所有距离中最低的65.0%值时分割 。默认值是：95.0，兼顾语义完整性与检索效率。值过小（比如0.1），会产生大量小文本块，过度分割可能导致上下文断裂。
- **standard_deviation** 模式：浮点数（如 **1.5** 表示均值+1.5倍标准差）。
- **interquartile** 模式：倍数（如 **1.5** 是IQR标准值）。

### **其它拆分器**

**HTMLHeaderTextSplitter**

HTMLHeaderTextSplitter是一种专门用于处理HTML文档的文本分割方法，它根据HTML的 **标题标签 ****（如<h1>、<h2>等） **将文档划分为逻辑分块，同时保留标题的层级结构信息。

**CodeTextSplitter**

CodeTextSplitter是一个 **专为代码文件 **设计的文本分割器（Text Splitter），支持代码的语言包括['cpp','go', 'java', 'js', 'php', 'proto', 'python', 'rst', 'ruby', 'rust', 'scala', 'swift', 'markdown', 'latex', 'html','sol']。它能够根据编程语言的语法结构（如函数、类、代码块等）智能地拆分代码，保持代码逻辑的完

整性。

与递归文本分割器（如RecursiveCharacterTextSplitter）不同，CodeTextSplitter 针对代码的特性进行了优化， **避免在函数或类的中间截断 **。

**MarkdownTextSplitter**

因为Markdown格式有特定的语法，一般整体内容由 **h1、h2、h3 **等多级标题组织，所以MarkdownHeaderTextSplitter的切分策略就是根据 **标题来分割文本内容 **。
