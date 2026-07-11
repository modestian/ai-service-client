---
title: "01. 系统架构"
confluence_page_id: 184582255
confluence_url: https://wiki.suncaper.net/pages/viewpage.action?pageId=184582255
version: 2
updated_at: 2026-07-10T13:17:28.373Z
---
# 第 2 章 搭建 RAG 系统

前面第 1 章讲了 RAG 是什么、和微调/长上下文的关系、适用场景、四代范式的演进、以及评估体系。**从这一章起进入工程实践**——把前面所有概念变成一个可以运行、可以评估、可以迭代的完整 RAG 系统。

本章的目标不是"跑通一个 demo"，而是**搭出一个具备生产雏形的 Advanced RAG**：能读真实的 PDF 文档、能做混合检索、能做重排、能记住历史对话、能被评估、能被优化——每一步都对应第 1 章讲过的某个概念，把知识落到代码上。

**范围说明**：本章聚焦 RAG **主链路本身**——PDF 解析、索引入库、检索、生成、评估、优化。至于工程化配套（Web 服务化、任务编排、元数据台账、分布式缓存、观测 tracing、Agent 编排、微调闭环）会在后续的**项目实战章节**里逐步展开。这么切分是有意的：先把 RAG 的核心链路彻底吃透，再谈工程化——**先跑通、再评估、再优化，然后再上工程**。

## 2.1 系统架构总览

在开始动手前，先花一节时间把**系统架构**捋清楚。这一节不写代码，只讲**这个系统由哪些模块组成、模块之间如何配合、每个模块用什么技术**。理解了架构，后面每个章节就是在架构上"填肉"，思路会很清晰。

### 2.1.1 核心模块与数据流

一个聚焦主链路的 RAG 系统，从数据进入到用户拿到答案，涉及**四个核心模块**：

![](https://wiki.suncaper.net/download/attachments/184582255/Gemini_Generated_Image_lxba09lxba09lxba.png?version=1&modificationDate=1783441617994&api=v2)

按功能划分，四个模块的职责如下：

**（1）索引模块（离线）** 负责把 PDF、Markdown、Word 这些原始文档，转换成"可被高效语义检索"的形式，存入 OpenSearch。这一步是一次性投入——做得好不好，直接决定后续检索的上限。本章会用 **MinerU** 做 PDF 结构化解析，因为主流企业文档大多是 PDF，而 PDF 解析质量往往是 RAG 效果的第一个隐形分水岭。

**（2）检索模块（在线）** 每次用户提问都要跑一次。核心任务是"从几万乃至几百万个 chunk 里，找出最相关的少数几个作为参考材料"。这一步覆盖了 Advanced RAG 里的绝大部分优化点——查询重述、多查询扩展、混合检索（向量 + 关键词）、Rerank。

**（3）生成模块（在线）** 拿到检索结果后，组装成结构化的 prompt，交给 LLM 生成答案。看似简单，但在多轮对话、指代消解、答案引用、拒答策略等场景下有很多讲究。用 **LCEL** 声明式管道组装——`retriever | prompt | llm | parser`——写起来干净、可组合、可流式。

**（4）评估模块** 用 **Ragas** 计算 RAG Triad（上下文相关性、真实性、答案相关性）等指标，为每一次优化提供**可量化的对照**。评估在 2.6 节建立基线，之后每一节的优化都会回过头来对比一次——**这是本章方法论的核心：没有基线的优化都是盲改**。

### 2.1.2 技术选型全景

架构画出来后，每个模块具体用什么技术？下面列出本章的选型清单——分组对应架构图里的模块。

**配置层**


| 组件 | 选型 | 用途 |
| --- | --- | --- |
| 数据模型 | `pydantic` | 请求/响应/内部数据结构的类型约束 |
| 配置管理 | `pydantic-settings` + `PyYAML` | 集中管理配置、环境变量覆盖、类型校验 |
| 环境变量 | `python-dotenv` | 开发环境的密钥和配置 |

**文档处理层**


| 组件 | 选型 | 用途 |
| --- | --- | --- |
| PDF 解析 | `mineru[core]` | 主流 PDF 结构化解析，输出可用的 Markdown |
| 文本分块 | `langchain-text-splitters` | RecursiveCharacterTextSplitter 为主 |
| Embedding 模型 | `bge-base-zh-v1.5`（`langchain-huggingface`） | 中文场景经典选择，本地部署 |

**索引与检索层**


| 组件 | 选型 | 用途 |
| --- | --- | --- |
| 向量+全文检索 | `opensearch-py` + **OpenSearch** | 生产级混合检索、元数据过滤、时间加权 |
| Rerank 模型 | `bge-reranker-v2-m3` | 检索后精排（2.8 引入） |

**编排与生成层**


| 组件 | 选型 | 用途 |
| --- | --- | --- |
| LLM 网关 | `langchain-openai` + `langchain-core` | LLM 调用统一接口 |
| 链式编排 | `langchain` | LCEL 声明式管道 |
| HTTP 客户端 | `httpx` | 异步调用 |

**可靠性层**


| 组件 | 选型 | 用途 |
| --- | --- | --- |
| 重试机制 | `tenacity` | 网络请求、模型调用的健壮重试 |
| 进度可视化 | `tqdm` | 长任务进度条 |

**评测层**


| 组件 | 选型 | 用途 |
| --- | --- | --- |
| RAG 自动评测 | `ragas` | RAG Triad + 扩展指标 |
| 数据集 | `datasets` | 评估集统一格式 |

**大模型 LLM**

本章使用 **DeepSeek** 作为生成模型（`deepseek-chat`）。DeepSeek 提供兼容 OpenAI 的接口，`langchain-openai` 的 `ChatOpenAI` 直接可用——只需要传入自定义的 `base_url` 和 API Key。

选它的原因：

-

**兼容 OpenAI 接口**——代码结构和上游生态无缝对接，切换成本几乎为零；


-

**成本极低**——同等能力下，DeepSeek 的价格显著低于 GPT-4 类模型，非常适合本章大量迭代和评估场景；


-

**中文效果好**——对中文问答、结构化输出、指令遵循都很稳；


-

**稳定的国内可用性**——不需要额外的网络配置。


**统一的模型调用方式**（后续所有章节复用）：


```text
import os
from langchain_openai import ChatOpenAI

chat_llm = ChatOpenAI(
    api_key=os.getenv("API_KEY"),
    base_url=os.getenv("BASE_URL"),
    model="deepseek-chat",
    temperature=0.9,
)
```


**关于 temperature**：本章不同环节的建议值不一样——

-

**RAG 主链路生成**（2.5）：0.1 ~ 0.3，追求"基于检索材料稳定回答"，低温更可靠；


-

**Query 重述/扩展**（2.5、2.7）：0.3 ~ 0.5，需要一定灵活性但不要跑偏；


-

**Multi Query 生成多个视角**（2.7）：0.7 ~ 0.9，鼓励多样性；


-

**HyDE 生成假设答案**（2.7）：0.7 ~ 0.9，同样鼓励多样性；


-

**评估用 LLM-as-Judge**（2.6）：0.0，追求判分稳定可复现。


后续章节的代码会按环节使用不同的 `temperature`，本节先展示统一的模板。

**如果你想切换模型**——比如切成 Qwen、Claude、GPT、Kimi——只需要改 `base_url` 和 `model` 参数就行，代码结构完全不用动。本章的所有代码都基于这个原则设计，不绑定具体模型。

### 2.1.3 关键选型的解释：为什么用 OpenSearch

上面清单里绝大部分选型是主流默认值，不需要特别解释。有一个选型例外——**用 OpenSearch 作为索引与检索引擎**，需要单独说说。因为老大纲和绝大多数入门教程用的是 Chroma 这类**纯向量数据库**，本章的选择和它们有明显差异。

选 OpenSearch 的核心原因是：**当搭建目标是"生产级 Advanced RAG"时，OpenSearch 是更合适的选择**。

**（1）Advanced RAG 的关键动作，OpenSearch 都是原生能力**

回顾第 1 章讲过的 Advanced RAG 关键动作——混合检索、元数据过滤、时间加权、Rerank 前的粗召回——OpenSearch 全部是**内置能力**：

-

**混合检索**：原生 `hybrid` query DSL 融合 BM25 和 k-NN 向量检索，不用手写 RRF；


-

**元数据过滤**：`bool` 查询组合 `filter`/`must`/`should` 实现复杂过滤；


-

**时间加权**：`function_score` 按时间衰减，评估新鲜度天然合适；


-

**中文分词**：IK 分析器成熟，BM25 中文效果远好于纯向量。


用 Chroma 时，上面这些几乎都要在**应用层手写**（老大纲里就手写了 BM25Retriever + jieba + RRF 三段代码）。用 OpenSearch，一个 query DSL 搞定。

**（2）生产级基础设施**

-

**持久化**：Chroma 早期版本连持久化都要手动处理，FAISS 完全不支持；OpenSearch 原生分布式、原生持久化、原生高可用；


-

**可扩展**：知识库从几万 chunk 涨到几千万 chunk 时，OpenSearch 分片扩容成熟；


-

**权限与多租户**：企业级 RAG 几乎都要按用户权限过滤文档，OpenSearch 有完整的权限体系；


-

**运维生态**：监控、备份、慢查询分析、集群管理这些运维需求都有成熟工具链。


**（3）复用团队已有基础设施**

大多数有一定规模的团队，日志系统、全文搜索、监控栈里已经在用 Elasticsearch/OpenSearch。**RAG 复用这套栈**，比再引入一个纯向量库更划算——运维不用学新东西、监控告警可以共用、成本可以摊薄。

**（4）诚实的取舍**

OpenSearch 也不是万能：

-

**入门门槛**——Index / Mapping / Analyzer / Query DSL 的概念比 Chroma 多，需要一节篇幅铺垫（就是 2.2 要做的事）；


-

**本地开发略重**——需要 Docker 起服务，不如 Chroma 一行代码嵌入式使用简单；


-

**极致纯向量性能**——大规模纯向量场景下，Milvus、Qdrant 这类专门优化过的向量库延迟更低。


**结论**：**做 demo / 快速验证** → Chroma；**搭生产级 Advanced RAG，尤其涉及混合检索、元数据过滤、权限** → OpenSearch。本章的目标是后者。

### 2.1.4 关于工程化配套：本章不做什么

聚焦 RAG 主链路，意味着**主动不做**一批看起来"应该有"但会稀释核心链路专注度的东西。这里明确列出来，避免你在后续章节里困惑"为什么没讲 XX"：


| 能力 | 本章不做的理由 | 项目实战章节做 |
| --- | --- | --- |
| **PostgreSQL 元数据台账** | 主链路能跑就行，台账是运营需求 | ✅ |
| **Prefect 任务编排** | 单机脚本能跑，编排是批量运营需求 | ✅ |
| **FastAPI Web 服务** | 命令行入口能验证效果，Web 化是接入需求 | ✅ |
| **Redis 分布式缓存** | 单进程验证不需要，缓存是性能需求 | ✅ |
| **Langfuse 观测 tracing** | 单次调用日志够用，tracing 是运营需求 | ✅ |
| **LangGraph Agentic RAG** | 主链路是"线性 RAG"，Agent 是复杂度增量 | ✅ |
| **LoRA 微调闭环** | 优先解决检索质量，微调是效果天花板问题 | ✅ |

这些能力都很重要，但**放在正确的时机学**同样重要。先把 RAG 主链路的每一环都理解透、评估过、优化过，再谈上面这些工程化能力——那时候你会知道"为什么需要它"，而不只是"因为教程里有它"。

### 2.1.5 本章的技术演进路线

本章不是一次性把所有技术都堆上来，而是**分层递进**——每一步都建立在上一步之上，同时**每一步都可以对比评估**（评估基线在 2.6 建立，之后每个优化都对比一次）：


```text
2.2 OpenSearch 基础与常见操作      ← 铺基础设施
    ↓
2.3 索引流水线（MinerU + 分块 + Embedding + 写 OpenSearch）
    ↓
2.4 检索：向量检索 → BM25 → 混合检索
    ↓
2.5 生成：LCEL RAG 链 + 历史对话 + 重述
    ↓
2.6 评估建立基线（Ragas）
    ↓
2.7 检索前优化：Multi Query / HyDE
    ↓
2.8 检索后优化：Rerank
    ↓
2.9 混合检索深入：权重调优、场景选择
    ↓
2.10 本章小结与延伸方向
```


这条线的核心思想是——**先跑通、再评估、再优化**。上线前有可量化的基线，每个优化都有可比较的对照，最后拿到的不只是一个"感觉挺好"的 RAG，而是一个**每一步都有数据支撑**的系统。

### 2.1.6 环境准备

**Python 与虚拟环境**


```text
conda create -n rag python=3.11
conda activate rag
```


**依赖管理：[requirements.in](http://requirements.in) + uv**

本项目采用**分层依赖管理**——只在 `[requirements.in](http://requirements.in)` 里声明**直接 import 的包**，传递依赖交给编译工具自动求解并锁定到 `requirements.txt`。这样能兼顾"顶层清晰"和"版本可复现"两个目标。

`[requirements.in](http://requirements.in)`（直接依赖，按功能分组）：


```text
# ---- 配置 / 数据模型 ----
pydantic>=2.7
pydantic-settings>=2.2
PyYAML>=6.0

# ---- LLM 网关 ----
langchain-openai>=0.1.20
langchain-core>=0.2.30

# ---- 文本处理 & RAG 链路 ----
langchain>=0.2
langchain-text-splitters>=0.2
langchain-huggingface[full]>=1.2

# ---- 向量 & 全文检索 ----
opensearch-py>=2.5

# ---- PDF 解析 ----
mineru[core]>=3.4

# ---- 可靠性 & 运维 ----
tenacity>=8.2
tqdm>=4.66

# ---- 环境配置 ----
python-dotenv>=1.0
httpx>=0.27

# ---- 评测 ----
ragas>=0.2
datasets>=2.20
```


编译并安装：


```text
# 安装工具链
pip install pip-tools
pip install uv

# 提前装好 PyTorch（bge Embedding / Rerank 模型运行时需要）
# CPU 版够本章跑通；有 GPU 环境可按官网指引装 CUDA 版
pip install torch torchvision

# 用 uv 编译锁定版本（uv 比 pip-compile 快一个数量级）
uv pip compile requirements.in -o requirements.txt

# 安装锁定后的依赖
pip install -r requirements.txt
```


**关于 uv**：`uv` 是当前主流的 Python 依赖解析加速工具，兼容 `pip-compile` 的锁文件格式，但依赖求解速度快得多。日常迭代 requirements 的场景下体验提升明显。

**关于单独装 torch**：`langchain-huggingface[full]` 和 `mineru[core]` 都间接依赖 PyTorch。提前用官方指令装好 `torch` / `torchvision`，能确保拿到匹配自己硬件（CPU / CUDA 版本）的正确 wheel，避免被上游依赖拖成默认 CPU 版或版本冲突。

后续新增依赖时，只改 `[requirements.in](http://requirements.in)`，重跑 `uv pip compile`——**永远不要直接手改 `requirements.txt`**。这样团队协作时版本不会漂移。

**外部服务：OpenSearch（Docker 部署）**

本章只依赖一个外部服务——OpenSearch。通过 Docker 启动（本章不展开具体安装步骤，只列端口和访问方式）：


| 服务 | 端口 | 用途 |
| --- | --- | --- |
| **OpenSearch** | `9200` | 向量 + 全文索引 |
| **OpenSearch Dashboards**（可选） | `5601` | 可视化管理与 DSL 调试 |

强烈建议装上 Dashboards——它自带的 Dev Tools 面板，是本章调试 index mapping 和查询 DSL 的利器，比 curl 好用很多。

**MinerU 说明**

MinerU 是本章 PDF 处理的核心工具，虽然已经通过 `mineru[core]` 装了 Python 包，但**首次运行时会自动下载模型权重**（布局识别、公式识别、表格识别几个模型）。第一次跑会慢一些，之后就快了。生产部署时建议把模型打进 Docker 镜像，避免每次启动都下载。

**如果只是想跳过 PDF 快速跑通**，可以用 LangChain 的 `PyPDFLoader` 作为备选——但生产级质量还是 MinerU 更靠谱，尤其对包含表格、公式、多列排版的文档。

**.env 配置**

在项目根目录创建 `.env`：


```text
# LLM API（DeepSeek）
API_KEY=your_deepseek_api_key_here
BASE_URL=https://api.deepseek.com/v1

# OpenSearch 连接
OPENSEARCH_HOST=localhost
OPENSEARCH_PORT=9200
OPENSEARCH_USER=admin
OPENSEARCH_PASSWORD=your_password_here
OPENSEARCH_INDEX=rag_kb_v1
```


生产环境用真实的环境变量或 Kubernetes Secret 注入，不要提交 `.env` 到 Git——记得在 `.gitignore` 里加上 `.env`。

**统一配置类（预览）**

后续章节会用 `pydantic-settings` 统一收敛配置：(config.py)


```text
# config.py
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# 项目根目录（config.py 所在的目录）
PROJECT_ROOT = Path(__file__).resolve().parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # LLM
    api_key: str
    base_url: str = "https://api.deepseek.com/v1"
    llm_model: str = "deepseek-chat"

    # OpenSearch
    opensearch_host: str = "localhost"
    opensearch_port: int = 9200
    opensearch_user: str = "admin"
    opensearch_password: str
    opensearch_use_ssl: bool = True
    opensearch_index: str = "rag_kb_v1"

    # models relative path
    embedding_model_path: str = "models/bge-base-zh-v1.5"
    rerank_model_path: str = "models/bge-reranker-v2-m3"

    # models absolute path
    @property
    def embedding_model_dir(self) -> str:
        p = Path(self.embedding_model_path)
        if p.is_absolute():
            return str(p)
        return str((PROJECT_ROOT / p).resolve())

    @property
    def rerank_model_dir(self) -> str:
        p = Path(self.rerank_model_path)
        if p.is_absolute():
            return str(p)
        return str((PROJECT_ROOT / p).resolve())


settings = Settings()
```


后面所有模块都通过 `from config import settings` 获取配置，而不是散落地读环境变量——这是老教程和实际项目的一个重要差异。

**本地模型下载**

本章用到两个本地模型，提前下载好放在项目目录下：

-

**Embedding 模型**：`bge-base-zh-v1.5`


-

**Rerank 模型**：`bge-reranker-v2-m3`（2.8 引入时用）


从 Hugging Face 或国内镜像modelscope下载，放到项目根目录下的 `./models/bge-base-zh-v1.5/` 和 `./models/bge-reranker-v2-m3/` 里。


```text
pip install modelscope

# 下载Embedding模型
modelscope download --model BAAI/bge-base-zh-v1.5 --local_dir ./models/bge-base-zh-v1.5

# 下载rerank模型
modelscope download --model BAAI/bge-reranker-v2-m3 --local_dir ./models/bge-reranker-v2-m3
```


**项目结构预览**

本章最终会形成大致这样的项目结构，先有个印象：


```text
rag_project/
├── knowledge_base/              # 原始文档
│   ├── sample.pdf
│   ├── sample.md
│   └── sample.docx
├── models/                      # 本地模型
│   ├── bge-base-zh-v1.5/
│   └── bge-reranker-v2-m3/
├── config.py                    # 统一配置（Pydantic Settings）
├── opensearch_client.py         # OpenSearch 客户端封装（2.2）
├── indexing.py                  # 索引流水线（2.3）
├── retrieve.py                  # 检索模块（2.4）
├── rag.py                       # RAG 链（2.5）
├── rag_eval.py                  # 评估脚本（2.6）
├── retrieve_tuning_*.py         # 优化版本（2.7-2.9）
├── .env
├── requirements.in
└── requirements.txt
```


每一节都会明确产出哪个/哪些文件，方便你按章节一步步搭起来。

### 2.1.7 本节小结

-

一个聚焦主链路的 RAG 系统包含**四个核心模块**：索引、检索、生成、评估；


-

索引和查询是**两条流水线**——离线索引一次性投入，在线查询每次都跑；


-

本章的技术选型围绕**"RAG 主链路能跑通、能评估、能优化"**：MinerU 解析 PDF、OpenSearch 做向量+全文索引、bge 模型做 embedding 和 rerank、LCEL 做编排、Ragas 做评估；


-

**LLM 选型 DeepSeek**：通过 OpenAI 兼容接口调用，代码结构不绑定具体模型，切换其他模型只需改 `base_url` 和 `model`；


-

**为什么选 OpenSearch**：Advanced RAG 的关键动作（混合检索、元数据过滤、时间加权）是原生能力，运维成熟，可以复用团队已有基础设施；


-

**本章不做的事**：工程化配套（PG 台账、Prefect 编排、FastAPI Web、Redis 缓存、Langfuse 观测、LangGraph Agent、LoRA 微调）都放在项目实战章节讲——**先跑通主链路，再谈工程化**；


-

**本章的推进路线**：**先跑通 → 建立评估基线 → 逐个优化并对比** —— 每一步优化都有可量化的支撑，而不是"感觉挺好"；


-

**依赖管理**：`[requirements.in](http://requirements.in)` + `pip-compile` 分层锁定版本，团队协作不漂移。
