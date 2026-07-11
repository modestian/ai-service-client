---
title: "02. 文档加载器 Document Loaders"
confluence_page_id: 184582262
confluence_url: https://wiki.suncaper.net/pages/viewpage.action?pageId=184582262
version: 1
updated_at: 2026-07-07T16:26:58.278Z
---
### **加载txt**


```text
# 1.导入相关依赖
from langchain_community.document_loaders import TextLoader
# 2.定义TextLoader对象，file_path=".txt的位置"
text_loader = TextLoader(file_path="../data/deepseek.txt", encoding="utf-8")
# 3.加载
docs = text_loader.load() #返回List列表(Document对象)
# 4.打印
print(docs)
```


### **加载pdf**


```text
# 1.导入相关依赖
from langchain_community.document_loaders import PyMuPDFLoader

loader = PyMuPDFLoader("../data/demo.pdf")
docs = loader.load()
# 4.打印
print(docs)
```


### **加载docx**


```text
# 1.导入相关依赖
from langchain_community.document_loaders import Docx2txtLoader

loader = Docx2txtLoader("../datas/demo.docx")
docs = loader.load()
# 4.打印
print(docs)
```


### 加载网页


```text
# 1.导入相关依赖
from langchain_community.document_loaders import WebBaseLoader

loader = WebBaseLoader("https://www.gov.cn/")
docs = loader.load()
# 4.打印
print(docs)
```


### **加载JSON**

LangChain提供的JSON格式的文档加载器是 **JSONLoader **。在实际应用场景中，JSON格式的数据占有很大比例，而且JSON的形式也是多样的。我们需要特别关注。

JSONLoader 使用指定的 jq结构来解析 JSON 文件。jq是一个轻量级的命令行 JSON 处理器 ，可以对JSON 格式的数据进行各种复杂的处理，包括数据过滤、映射、减少和转换，是处理 JSON 数据的首选工具之一。

pip install jq


```text
# 1.导入相关依赖
from langchain_community.document_loaders import JSONLoader

loader = JSONLoader(
    "../data/demo.json",
    jq_schema=".",#直接提取完整的JSON对象（包括所有字段）
    text_content=False#保持原始 JSON 结构，将提取的数据转换为JSON字符串存入page_content字段中
)
docs = loader.load()
# 4.打印
print(docs)
```


### **BaseLoader源码分析**

LangChain在设计时，要保证Source中多种不同的数据源，在接下来的流程中可以用一种统一的形式读取、调用。

每一个在LangChain中集成的文档加载器，都要继承自 **BaseLoader(文档加载器)** ，BaseLoader提供了一个名为"load"的公开方法，用于从配置的不同 **数据源 **加载数据，全部作为**Document **对象。

BaseLoader类定义了如何从不同的数据源加载文档，每个基于不同数据源实现的loader，都需要继承**BaseLoader **。Baseloader要求不多，对于任何具体实现的loader，最少都要实现 load方法。

**BaseLoader **把数据加载成 **Documents object **，存到 **Documents **类中的 **page_content **中。


```text
"""文档加载器实现的抽象接口。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from langchain_core.runnables import run_in_executor

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterator

    from langchain_text_splitters import TextSplitter

    from langchain_core.documents import Document
    from langchain_core.documents.base import Blob

try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    _HAS_TEXT_SPLITTERS = True
except ImportError:
    _HAS_TEXT_SPLITTERS = False


class BaseLoader(ABC):  # noqa: B024
    """文档加载器的核心接口

    实现类应使用生成器实现懒加载方法，避免一次性将所有文档加载到内存中。

    `load` 方法仅为用户便捷使用而提供，不应被重写。
    """

    # 子类不应直接实现此方法。相反，应实现懒加载（lazy load）方法。
    def load(self) -> list[Document]:
        """将数据加载为 `Document` 对象列表

        返回值:
            加载后的 Document 对象列表
        """
        return list(self.lazy_load())

    async def aload(self) -> list[Document]:
        """异步将数据加载为 `Document` 对象列表

        返回值:
            加载后的 Document 对象列表
        """
        return [document async for document in self.alazy_load()]

    def load_and_split(
        self, text_splitter: TextSplitter | None = None
    ) -> list[Document]:
        """加载 `Document` 并分割为文本块，分割后的结果仍以 `Document` 形式返回

        !!! 警告

            不要重写此方法。该方法应被视为已废弃！

        参数:
            text_splitter: 用于分割文档的 `TextSplitter` 实例
                默认为 `RecursiveCharacterTextSplitter`（递归字符分割器）

        抛出异常:
            ImportError: 若未安装 `langchain-text-splitters` 且未指定自定义 `text_splitter`

        返回值:
            `Document` 对象列表
        """
        if text_splitter is None:
            if not _HAS_TEXT_SPLITTERS:
                msg = (
                    "无法从 langchain_text_splitters 导入模块。请指定自定义的 text_splitter，"
                    "或通过 `pip install -U langchain-text-splitters` 安装该依赖。"
                )
                raise ImportError(msg)

            text_splitter_: TextSplitter = RecursiveCharacterTextSplitter()
        else:
            text_splitter_ = text_splitter
        docs = self.load()
        return text_splitter_.split_documents(docs)

    # 注意：一旦所有现有子类都实现了此方法，它将被升级为抽象方法
    def lazy_load(self) -> Iterator[Document]:
        """`Document` 的懒加载方法

        生成器输出:
            逐个返回 `Document` 对象
        """
        if type(self).load != BaseLoader.load:
            return iter(self.load())
        msg = f"{self.__class__.__name__} 未实现 lazy_load() 方法"
        raise NotImplementedError(msg)

    async def alazy_load(self) -> AsyncIterator[Document]:
        """`Document` 的异步懒加载方法

        生成器输出:
            逐个异步返回 `Document` 对象
        """
        iterator = await run_in_executor(None, self.lazy_load)
        done = object()
        while True:
            doc = await run_in_executor(None, next, iterator, done)
            if doc is done:
                break
            yield doc  # type: ignore[misc]


class BaseBlobParser(ABC):
    """Blob 解析器的抽象接口

    Blob 解析器提供了一种将存储在 Blob 中的原始数据解析为一个或多个
    `Document` 对象的方式。

    该解析器可与 Blob 加载器组合使用，使得解析器的复用与 Blob
    的原始加载方式解耦。
    """

    @abstractmethod
    def lazy_parse(self, blob: Blob) -> Iterator[Document]:
        """懒解析接口（核心方法）

        子类必须实现此方法。

        参数:
            blob: `Blob` 实例（待解析的原始数据块）

        返回值:
            `Document` 对象的生成器
        """

    def parse(self, blob: Blob) -> list[Document]:
        """立即将 Blob 解析为单个/多个 `Document` 对象

        此方法为交互式开发环境提供便捷性，
        生产环境应优先使用 `lazy_parse` 方法。

        子类通常不应重写此 parse 方法。

        参数:
            blob: `Blob` 实例（待解析的原始数据块）

        返回值:
            `Document` 对象列表
        """
        return list(self.lazy_parse(blob))
```


### **Document源码分析**

**Document **允许用户与文档的内容进行交互，可以查看文档内容。

通过 存 + 读的两个基类的抽象，满足不同类型加载器在数据形式上的统一。除此之外，其中的**metadata **会根据loader实现的不同写入不同的数据，同样是一个必要的基础属性。
