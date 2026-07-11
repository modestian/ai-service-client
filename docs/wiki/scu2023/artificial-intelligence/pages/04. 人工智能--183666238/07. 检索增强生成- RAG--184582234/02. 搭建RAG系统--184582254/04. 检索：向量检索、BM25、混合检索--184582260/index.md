---
title: "04. 检索：向量检索、BM25、混合检索"
confluence_page_id: 184582260
confluence_url: https://wiki.suncaper.net/pages/viewpage.action?pageId=184582260
version: 4
updated_at: 2026-07-10T14:27:32.251Z
---
上一节把 chunk 灌进了 OpenSearch。这一节动手写检索——从最简单的向量检索开始，逐步引入 BM25 关键词检索，最后组合成**混合检索**。

这条路径不是"一步到位就上混合检索"——三种检索各有擅长和短板，要都跑一遍、看清各自的行为，才能理解为什么生产上默认要用混合。**每一步都用真实查询对比效果**，最后你会带着"混合检索是当前 RAG 主链路默认选择"的直觉进入下一节。

### 2.4.1 三种检索：本节的路线图

先说清楚这一节要做什么、按什么顺序：


```text
   2.4.2 加载 embedding 模型 + 客户端封装（准备工作）
      ↓
   2.4.3 向量检索（k-NN）              ← 语义强，缺精确匹配能力
      ↓
   2.4.4 BM25 关键词检索                ← 精确匹配强，缺语义泛化能力
      ↓
   2.4.5 观察两者的差异                 ← 用同一批 query 对比，看清短板
      ↓
   2.4.6 混合检索（bool + should + boost）  ← 融合两者
      ↓
   2.4.7 把检索器封装成 Retriever 类     ← 后续 RAG 链路的入口
```


先解释一下混合检索的设计选型。OpenSearch 官方有一个专门的 `hybrid` query 类型（配合 Search Pipeline 用），能做严谨的分数归一化和加权融合。但它配置起来稍复杂，需要额外建一个 Search Pipeline。**本章的做法：先用最直白的 `bool + should + boost` 方式手工混合**，跑通、理解、对比效果；到项目混合检索调优时，再引入 Search Pipeline 版本。

### 2.4.2 准备工作：客户端和 embedding 模型

新建 `retrieve.py`，先把两个基础工具准备好——**OpenSearch 客户端**（2.2 已有）和 **embedding 模型**（2.3 已有，这里复用）：


```text
# retrieve.py
from typing import Any
from config import settings
from opensearch_client import get_opensearch_client
from indexing import get_embedding_model


def embed_query(query: str) -> list[float]:
    """把用户查询转成向量"""
    model = get_embedding_model()
    # 注意：查询用 embed_query，不是 embed_documents
    # bge 模型这两个方法行为一致，但语义上要区分
    return model.embed_query(query)
```


**⚠️ `embed_query` vs `embed_documents`**：入库时用 `embed_documents`（上一节），查询时用 `embed_query`。bge 模型底层行为一样，但**某些 embedding 模型对查询会加特殊前缀**（比如 e5 系列），用错会掉效果。养成"入库/查询分开"的习惯。

### 2.4.3 向量检索（k-NN）

第一种检索：**向量语义检索**。用户查询转成向量，从 OpenSearch 里找最相似的 top-k 个 chunk。


```text
# retrieve.py（续）
def vector_search(
    query: str,
    k: int = 5,
    index_name: str = None,
) -> list[dict]:
    """
    向量检索：把 query embedding 出来，在 OpenSearch 里找最相似的 k 个 chunk

    返回：list of dict，每个 dict 含 chunk_id、text、source_file、score
    """
    client = get_opensearch_client()
    index_name = index_name or settings.opensearch_index

    query_vec = embed_query(query)

    body = {
        "size": k,
        "query": {
            "knn": {
                "embedding": {
                    "vector": query_vec,
                    "k": k,
                }
            }
        },
        # 显式排除 embedding，返回结果里不带向量字段
        "_source": ["chunk_id", "document_id", "source_file", "chunk_index", "text"],
    }

    resp = client.search(index=index_name, body=body)
    return _format_hits(resp)


def _format_hits(resp: dict) -> list[dict]:
    """把 OpenSearch 原始响应格式化成简洁的 dict 列表"""
    hits = []
    for hit in resp["hits"]["hits"]:
        item = dict(hit["_source"])
        item["_score"] = hit["_score"]
        hits.append(item)
    return hits
```


**几个要点**：

-

**`knn` DSL**：OpenSearch 向量检索的专用查询类型，`k` 参数指定返回数量；


-

**`_source` 排除 `embedding`**——向量字段每条几 KB，返回给应用层完全没用，还占带宽。**永远排除**；


-

**返回结果的 `_score`**：向量检索的分数是"距离/相似度"衍生值。因为我们入库时选了 `cosinesimil`，OpenSearch 会返回 `1 - 距离` 作为分数，越大越相似，通常在 0-1 之间。


**试一下**：


```text
if __name__ == "__main__":
    results = vector_search("交卷后为什么马上就忘了？", k=3)
    for r in results:
        print(f"score={r['_score']:.4f}  file={r['source_file']}  idx={r['chunk_index']}")
        print(f"  {r['text'][:100]}...")
        print()
```


大家看屏幕上真实跑出来的这 3 条结果。你只要仔细观察，就会发现向量检索的强大与缺陷，全在这三段代码输出里了。

我们问的是一个非常大白话的问题：**“交卷后为什么马上就忘了？” **系统返回了 3 个片段，分数紧紧咬在一起（0.765, 0.759, 0.756）。这完美地展示了向量检索的特性：

**✅ 擅长“语义泛化”与“模糊理解”：**大家看排在第二名（score=0.7598）的 **idx=5**，**这就是正确答案**！我们的提问里用的是大白话“马上就忘了”，但原文里写的是极其学术的词汇：“海马体的缓存池溢出”、“脱离考试引力场”、“执行物理清零”。原文里连一个“忘”字都没有，但系统偏偏能把它找出来！这就证明了向量模型是真的能“听懂”你的意思，而不是死板地去匹配关键字。

**❌ 死穴一：“逻辑推理”薄弱（导致串台）**但系统为什么把 dx=4（薛定谔的 60 分算式）排在了第一名（score=0.7651）？因为向量模型本质上是在算“距离”，不懂因果逻辑。它看到提问里的“交卷”两个字，立刻联想到了“卷面分”、“算成绩”。在它的高维空间里，“交卷”和“算分数”的关联度，稍微胜过了“交卷”和“记忆清零”的关联度。所以它把算分数的片段顶到了第一名。

**❌ 死穴二：“分数极度内卷”（容易混淆）**大家看这三个分数，0.765 和 0.759 差距连 0.01 都不到。在向量模型眼里，只要是大谈特谈“期末考试”、“大脑”、“焦虑”的段落，长得都差不多。如果涉及到精确的数字（比如 41.2度）或者具体的名词，它更容易脸盲抓错。

### 2.4.4 BM25 关键词检索

第二种检索：**BM25 全文检索**，就是传统搜索引擎的老本行。基于关键词匹配 + IDF 权重，OpenSearch 内置的 `match` query 就是 BM25。


```text
# retrieve.py（续）
def bm25_search(
    query: str,
    k: int = 5,
    index_name: str = None,
) -> list[dict]:
    """
    BM25 关键词检索：走 text 字段的全文匹配（配合 IK 分词器）
    """
    client = get_opensearch_client()
    index_name = index_name or settings.opensearch_index

    body = {
        "size": k,
        "query": {
            "match": {
                "text": {
                    "query": query,
                }
            }
        },
        "_source": ["chunk_id", "document_id", "source_file", "chunk_index", "text"],
    }

    resp = client.search(index=index_name, body=body)
    return _format_hits(resp)
```


**几个要点**：

-

**`match` query**：OpenSearch 全文检索的标准入口，底层就是 BM25 算分；


-

**不需要显式指定分词器**——我们在 2.3 创建 index 时把 `text` 字段的 `analyzer` 和 `search_analyzer` 都设为 `ik_analyzer`，查询时自动用 IK 分词；


-

**返回结果的 `_score`**：BM25 分数是原始 TF-IDF 值，**没有上界**，通常从几 → 几十不等。**这个特性对后面的混合检索很重要**——BM25 和 vector 的分数量纲不同，直接相加会失衡。


**试一下同一个查询**：


```text
if __name__ == "__main__":
    print("=== 向量检索 ===")
    for r in vector_search("交卷后为什么马上就忘了？", k=3):
        print(f"  vec_score={r['_score']:.4f}  {r['text']}...")

    print("\n=== BM25 检索 ===")
    for r in bm25_search("交卷后为什么马上就忘了？", k=3):
        print(f"  bm25_score={r['_score']:.4f}  {r['text']}...")
```


们问的问题是：**‘交卷后为什么马上就忘了？’**

但诡异的事情发生了：无论是向量检索还是 BM25，排在第一名（得分最高）的竟然都是 **‘薛定谔的 60 分算式’**！而真正解释为什么会忘记的‘海马体物理清零’片段，居然委屈地排在第二名。

为什么这两大检索神器会同时‘翻车’？我们来破案：

**1. 为什么 BM25（关键词检索）排错了？**
BM25 是个极其死板的‘数词器’。我们的提问里有‘交卷’两个字，而错误片段里恰好有‘卷面分’这个词，底层分词器提取到了**‘卷’**字，疯狂加分。
那它为什么没识别出正确答案呢？因为我们在提问里用的是**‘交卷’**和**‘忘了’**，但正确原文里写的是**‘收走试卷’**和**‘物理清零’**！字面上根本不重合，BM25 找不到原词，只能给它打低分。这就是**关键词检索的死穴——字面不匹配就抓瞎**。

**2. 为什么向量检索也排错了？**
向量模型虽然懂语义，但它缺乏‘因果推理’能力。在它的高维空间里，‘交卷’这个动作和‘期末卷面分’的距离，稍微近于‘交卷’和‘脑子清零’的距离。它被‘考试、算分’这个强烈的场景给带偏了。

**BM25 擅长什么、不擅长什么**：

- ✅ **精确匹配（死抠字眼）**：如果你直接搜绝密报告编号 EDU-EXAM-2026-X09，或者问‘核心温度是不是 41.2℃’，向量检索可能会找错，但 BM25 一抓一个准！只要字面一模一样，它绝对给你排第一、
- ✅ **专业术语的克星**：像 PEEFP（考后紧急格式化协议）这种极度生僻、用法唯一的专业词汇，用 BM25 搜是最高效的。
- ✅ **绝对的‘可解释性’（死得明白）**：刚才我们问‘交卷’，为什么它把‘60分算式’排在第一？一目了然！因为它看到了原文里有‘卷面分’的**‘卷’**字！你能清清楚楚地知道它是怎么算分的，方便排查 Bug。
- ❌ **毫无‘语义泛化’（彻底的文盲）**：在 BM25 眼里，没有同义词这回事。你说‘忘光了’，文档里写的是‘物理清零’，它就会判定这俩毫无关系，直接给你打零分。
- ❌ **极度恐惧‘口语化查询’**：如果你像平常聊天一样搜‘为什么我考完试脑子就空了？’，BM25 会完全抓瞎，因为原文用的是冷冰冰的学术表达。它听不懂人类的大白话。”

### 2.4.5 用真实查询对比：两者的互补性

这一步是本节最有价值的部分——**用几个典型查询同时跑向量和 BM25，看清各自的短板**。

为了看清向量检索和 BM25 各自的短板，我们准备了一个极其直观的“并排对比脚本”。同一个问题，同时让这两个算法去跑，看看它们交出的答卷有什么区别：


```text
# retrieve.py（续）
def compare_search(query: str, k: int = 5):
    """并排显示向量检索和 BM25 检索的结果，方便对比"""
    vec_hits = vector_search(query, k=k)
    bm25_hits = bm25_search(query, k=k)

    print(f"\n提问：{query}")
    print("=" * 80)
    # 注：由于中文字符宽度问题，控制台对齐可能会稍微错位，但不影响观看前缀
    print(f"{'排名':<4}{'向量检索 (懂语义的文科生)':<35}{'BM25 检索 (抠字眼的理科生)':<35}")
    print("-" * 80)
    for i in range(k):
        # 截取前30个字符方便单行对比
        vec_snippet = vec_hits[i]["text"][:30].replace("\n", "") if i < len(vec_hits) else ""
        bm25_snippet = bm25_hits[i]["text"][:30].replace("\n", "") if i < len(bm25_hits) else ""
        print(f"Top{i+1:<3} {vec_snippet:<35} {bm25_snippet:<35}")
    print()

if __name__ == "__main__":
    # 场景 1：口语化 + 语义泛化（这是向量的主场）
    compare_search("交卷之后为什么脑子瞬间就空了？")

    # 场景 2：精确数字与生僻代号（这是 BM25 的主场）
    compare_search("体温 41.2℃ 与 PEEFP 协议")

    # 场景 3：混合场景（两者会抓取不同的侧重点）
    compare_search("考前搞宿舍卫生")
```


### 🎯 课堂实测观察记录（剧本）：

当你运行上面的代码后，让学生仔细盯着控制台的输出，你会看到以下极其经典的现象：

**场景 1（口语化提问：“交卷之后为什么脑子瞬间就空了？”）**

-

**向量检索**：霸气控场！它瞬间越过了字面的障碍，精准在 Top 1 给出了*“脱离考试引力场...执行物理清零”*的正确片段。


-

**BM25 检索**：完全抓瞎！因为它在文章里死活找不到“脑子”、“空了”这两个词，它只能勉强抓住一个“交卷”，然后给你返回一堆莫名其妙的含“卷”字的片段（比如那段算“卷面分”的数学题）。


**场景 2（精准参数提问：“体温 41.2℃ 与 PEEFP 协议”）**

-

**BM25 检索**：王者归来！面对具体的数字 `41.2℃` 和英文缩写 `PEEFP`，BM25 就像装了雷达一样，一击必中，原汁原味地把报告第三章的硬核参数端了出来。


-

**向量检索**：开始迷糊！数字和生僻缩写在它的高维空间里特征太弱，它可能会给你找回一堆讲“温度”、“发烧”或者“大脑超频”的宽泛段落，排名极不稳定。


**场景 3（混合场景：“考前搞宿舍卫生”）**

-

这下有意思了。两者都能找到第一章的内容，但**重合率很低**！


-

BM25 抓取的是字面包含“宿舍”和“擦洗鞋子”的片段；而向量检索直接把包含“位移代偿行为”和“清理键盘缝隙”的深层动机给揪了出来。它们各自分别漏掉了对方能找到的线索。


### 🌟 终极核心结论：

看完这个对比，我们可以得出一个极其重要的结论： **对于同一个查询，向量和 BM25 返回的 Top-K 结果，重合率通常不到 50%！**

这意味着什么？这意味着这俩兄弟是**天作之合，谁也离不开谁**。向量漏掉的精准数字，BM25 能补上；BM25 听不懂的大白话，向量能补上。 这就自然而然地引出了目前企业级大模型知识库（RAG）的终极答案——**【混合检索（Hybrid Search）】**！

### 2.4.6 混合检索：bool + should + boost

**混合检索 (信息检索)**

混合检索（Hybrid Search）是信息检索（Information Retrieval）与检索增强生成（RAG）系统中常用的一种数据召回范式。该机制通过在搜索引擎底层并行执行基于密集向量的语义检索（Dense Vector Search）与基于稀疏矩阵的词频检索（如 BM25），并将两路的打分结果进行加权融合。其主要目的是克服单一检索模式的短板，在保证语义泛化能力的同时，维持对专有名词、实体编码的精确匹配精度。

### 代码实现

在现代分布式搜索引擎（如 OpenSearch 或 Elasticsearch）中，混合检索通常通过构建布尔查询（Boolean Query）的领域特定语言（DSL）来实现。以下为基于 Python 的典型实现范例：


```text
# retrieve.py（续)
def hybrid_search(
    query: str,
    k: int = 5,
    vector_boost: float = 2.0,
    bm25_boost: float = 1.0,
    index_name: str = None,
) -> list[dict]:
    """
    混合检索：向量 + BM25 并行，分数加权融合
    """
    client = get_opensearch_client()
    index_name = index_name or settings.opensearch_index

    query_vec = embed_query(query)

    body = {
        "size": k,
        "query": {
            "bool": {
                "should": [
                    {
                        "knn": {
                            "embedding": {
                                "vector": query_vec,
                                "k": k * 4,  # 扩大召回池规模以稳定融合结果
                                "boost": vector_boost,
                            }
                        }
                    },
                    {
                        "match": {
                            "text": {
                                "query": query,
                                "boost": bm25_boost,
                            }
                        }
                    }
                ]
            }
        },
        "_source": ["chunk_id", "document_id", "source_file", "chunk_index", "text"],
    }

    resp = client.search(index=index_name, body=body)
    return _format_hits(resp)
```


### 关键架构设计

在上述实现中，混合检索系统依赖以下核心机制来确保融合排序的有效性：

-

**分数融合机制（Should 子句）**：在 OpenSearch 的语法规范中，`should` 子句表示“至少匹配一个条件即可”。当某个文本片段（Chunk）既满足向量近似度，又包含了查询关键词时，搜索引擎会将两个子查询的得分进行线性累加。这是检索底层最直接的分数融合（Score Fusion）方式。


-

**分数量纲对齐（Boost 权重参数）**：向量检索的得分（通常分布在 0 至 1 之间）与 BM25 的得分（绝对数值，理论上无上限）在量纲上存在巨大差异。`boost` 参数用于手动调平这两种分数。在 RAG 的多数应用中，由于语义相似性通常比单纯的字面匹配具有更高的信息价值，系统常赋以向量子查询更高的权重（如 `vector_boost=2.0`），使其能够与 BM25 的原始高分在同一量级内进行对抗。


-

**预召回放大策略（k * 4）**：在向量子查询中，系统获取的候选数量被放大为最终需求的倍数（例如请求 `k*4` 即 Top-20 候选）。由于向量特征与字符特征的分布差异，两路检索各自 Top-K 的重合率往往偏低。通过“宽进严出”的预召回策略，系统能够在更深的候选池中进行分数重排，从而保证融合后最终 Top-K 结果的稳定性。


### 检索性能对比测试

为了直观验证混合检索的互补特性，工程开发中常引入对比测试脚本。该类脚本利用不同维度的查询样例，输出各自的召回清单。


```text
if __name__ == "__main__":
    query = "交卷后触发了什么协议，导致脑子瞬间空了？"
    print(f"查询：{query}")

    print("\n=== 向量检索 ===")
    for r in vector_search(query, k=3):
        print(f"  {r['_score']:.4f}  {r['text'][:60]}...")

    print("\n=== BM25 检索 ===")
    for r in bm25_search(query, k=3):
        print(f"  {r['_score']:.4f}  {r['text'][:60]}...")

    print("\n=== 混合检索 ===")
    for r in hybrid_search(query, k=3):
        print(f"  {r['_score']:.4f}  {r['text'][:60]}...")
```


在典型的测试结果中，**混合检索**的 Top-3 列表将展现出综合优势——既能收录向量检索召回的、表述不同但语义相近的内容（如“差旅费管理办法”），又能囊括 BM25 精确命中相关字眼的内容。

### 权重调优（Boost Tuning）策略

系统检索性能的上限在很大程度上取决于 `vector_boost` 与 `bm25_boost` 的比例配置。该比例不存在全局最优解，需依据具体的数据体裁与查询模式进行动态适配：

1.

**通用文档问答场景**：默认配置通常向向量倾斜（如 `vector=2.0, bm25=1.0`），确立“语义为主、关键词为辅”的基准策略。


1.

**硬核专业查阅场景**：在应对技术文档故障码排查、法律条文检索等需要精确度量数字与专有名词的场景时，权重需向 BM25 倾斜或拉平（如 `vector=1.0, bm25=2.0` 或 `1.5:1.5`），以赋予精确匹配更高的优先级。


1.

**高冗余口语化场景**：在客服系统等面对大量用户口语化、意图模糊输入的场景中，语义的泛化识别起主导作用，此时向量权重常被进一步放大（如 `vector=3.0, bm25=1.0`）。


在严谨的系统工程中，经验值仅作为冷启动的参考起点。系统开发后期须构建专用的评估集（Evaluation Dataset），利用自动化测评工具计算如 NDCG（归一化折损累计增益）或 MRR（平均倒数排名）等指标，进行系统性的超参数调优。

### 2.4.7 把检索器封装成 Retriever 类

前面的 `vector_search / bm25_search / hybrid_search` 是三个独立函数，方便对比测试。**但接入到 RAG 链路时，需要一个统一的接口**——不管底层用哪种检索，对上层来说都是"给我一个 query，返回 top-k chunk"。

封装一个 `Retriever` 类，兼容 LangChain 的 `BaseRetriever` 接口，让 2.5 节的 RAG 链能直接用 LCEL 管道调用：


```text
# retrieve.py（续）
from typing import Literal
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from pydantic import Field


class OpenSearchRetriever(BaseRetriever):
    """
    OpenSearch 检索器，支持向量/BM25/混合三种模式。
    实现了 LangChain BaseRetriever 接口，可以直接用在 LCEL 管道里。
    """

    mode: Literal["vector", "bm25", "hybrid"] = "hybrid"
    k: int = 5
    vector_boost: float = 2.0
    bm25_boost: float = 1.0
    index_name: str | None = None

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
    ) -> list[Document]:
        if self.mode == "vector":
            hits = vector_search(query, k=self.k, index_name=self.index_name)
        elif self.mode == "bm25":
            hits = bm25_search(query, k=self.k, index_name=self.index_name)
        elif self.mode == "hybrid":
            hits = hybrid_search(
                query,
                k=self.k,
                vector_boost=self.vector_boost,
                bm25_boost=self.bm25_boost,
                index_name=self.index_name,
            )
        else:
            raise ValueError(f"unknown mode: {self.mode}")

        return [
            Document(
                page_content=h["text"],
                metadata={
                    "chunk_id": h["chunk_id"],
                    "document_id": h["document_id"],
                    "source_file": h["source_file"],
                    "chunk_index": h["chunk_index"],
                    "score": h["_score"],
                },
            )
            for h in hits
        ]


def get_retriever(
    mode: Literal["vector", "bm25", "hybrid"] = "hybrid",
    k: int = 5,
    **kwargs,
) -> OpenSearchRetriever:
    """便捷工厂"""
    return OpenSearchRetriever(mode=mode, k=k, **kwargs)
```


**几个设计要点**：

-

**继承 `BaseRetriever`**——LangChain 的检索器基类，实现后能自动兼容 `retriever | prompt | llm` 这种 LCEL 管道；


-

**`_get_relevant_documents`**——`BaseRetriever` 的核心方法，返回 `Document` 列表；


-

**元数据放在 `Document.metadata`**——包括 chunk\_id、source\_file、score——2.5 节生成答案时可以拿这些做引用（"本答案来自 xxx.pdf 第 N 段"）；


-

**默认 `mode="hybrid"`**——延续本章的判断：**混合检索是 RAG 主链路的默认选择**。


**使用示例**（后面 2.5 会大量用到）：


```text
if __name__ == "__main__":
    # 用默认混合检索
    retriever = get_retriever()

    docs = retriever.invoke("公司出差报销怎么弄")
    for doc in docs:
        print(f"score={doc.metadata['score']:.4f}  from={doc.metadata['source_file']}")
        print(f"  {doc.page_content[:80]}...\n")

    # 想切成纯向量或纯 BM25 做对比？改个参数就行
    vec_retriever = get_retriever(mode="vector", k=3)
    bm25_retriever = get_retriever(mode="bm25", k=3)
```


### 2.4.8 常见问题排查

搭检索时的几个典型踩坑，提前列出来：

**（1）BM25 搜中文完全没结果或结果很差**

十有八九是分词器问题。回到 2.3 的建索引部分，检查：

-

分词器插件是否装好——`GET _cat/plugins` 里有没有 `analysis-ik`；


-

`text` 字段的 `analyzer` 是不是设成了 `ik_analyzer`；


-

用 `POST rag_kb_v1/_analyze` 验证一段中文能否被正确切词。


如果是**旧数据用默认分词器入库、新改了 mapping**——数据不会自动重新分词，需要**删 index 重建 + 全量重索**。

**（2）向量检索报错 `knn is not enabled`**

创建 index 时 `"knn": true` 没开。删 index 重建 mapping 就行。

**（3）向量检索没结果或结果很差**

检查：

-

入库时的 embedding 模型和查询时的 embedding 模型**是否同一个**——用不同模型的向量在同一个向量空间里没有意义；


-

`normalize_embeddings=True` 是不是入库和查询都开着；


-

Index 的 `space_type` 和 embedding 的归一化状态是否匹配（`cosinesimil` 对应归一化向量）。


**（4）混合检索的分数看起来很怪**

BM25 分数（几到几十）+ vector 分数（0-1）的量纲差异导致的。这在本章 `bool + should + boost` 版本里是正常现象——如果发现某一路完全压过另一路，调 `boost` 就行。2.9 会讲更严谨的分数归一化方案。

### 2.4.9 本节小结

-

**三种检索**各有擅长和短板：

  -

**向量检索**：语义泛化强，精确名词/数字弱；


  -

**BM25**：精确匹配强，语义泛化弱；


  -

**混合检索**：融合两者，是 RAG 主链路的**默认选择**；


-

**对比测试很重要**——用几个真实查询同时跑三种检索，能直观看清各自的行为特征；


-

**混合检索的实现**：本章用 OpenSearch 的 `bool + should + boost` 手工融合，简单直观、可调节；2.9 会引入 Search Pipeline 版本的严谨归一化；


-

**默认 `vector_boost=2.0, bm25_boost=1.0`**——语义为主，关键词为辅，适合大多数场景；实际权重需要用评估集调（2.9）；


-

**`_source` 排除 `embedding` 字段**——所有检索都记得排除，向量字段不应该返回给应用层；


-

**封装 `OpenSearchRetriever`** 兼容 LangChain 的 `BaseRetriever` 接口——为 2.5 节的 LCEL 管道做准备。


到这里，OpenSearch 的检索能力就打通了。**但只做到检索——用户还看不到答案**。下一节 2.5 用 LCEL 把 `retriever → prompt → llm → parser` 串成完整的 RAG 链，加上历史对话和查询重述，让它真正变成一个能用的问答系统。
