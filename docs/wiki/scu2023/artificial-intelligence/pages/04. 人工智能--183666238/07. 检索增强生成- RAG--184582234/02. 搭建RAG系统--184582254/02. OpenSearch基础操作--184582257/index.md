---
title: "02. OpenSearch基础操作"
confluence_page_id: 184582257
confluence_url: https://wiki.suncaper.net/pages/viewpage.action?pageId=184582257
version: 1
updated_at: 2026-07-07T16:26:58.043Z
---
# 2.2 OpenSearch 基础与常见操作

这一节的目标只有一个：**把 OpenSearch 用熟到能做 CRUD**。

上一节讲了选它的原因，但要真正用起来，必须先熟悉几个核心概念（Index、Mapping、Document）和最基本的操作（增删改查）。这一节不涉及向量检索、混合检索——那些留到 2.4 讲。**这一节就是最纯粹的"入门操作扫盲"**，之后所有涉及 OpenSearch 的章节都会顺畅得多。

假设你已经通过 Docker 起好了 OpenSearch，本机 `[https://localhost:9200](https://localhost:9200)` 能访问。

## 2.2.1 核心概念速通

用一张表快速对应到熟悉的传统数据库概念：


| OpenSearch 概念 | 类比 | 说明 |
| --- | --- | --- |
| **Cluster** | 一整套数据库服务 | 一个或多个 node 组成的集群 |
| **Index** | 数据库里的一张表 | 逻辑上的数据集合 |
| **Document** | 表里的一行 | JSON 格式的一条数据 |
| **Field** | 表里的一列 | 文档里的一个字段 |
| **Mapping** | 表的 schema | 定义每个字段的类型 |

对本节来说，掌握 **Index、Document、Mapping** 就够了。

## 2.2.2 GUI 工具推荐：先装一个再动手

写命令行代码调试 OpenSearch 效率很低——**强烈建议先装一个可视化工具**。以下几个都能用，选一个顺手的：


| 工具 | 类型 | 特点 |
| --- | --- | --- |
| **OpenSearch Dashboards** | Docker 官方 | 官方出品，自带 Dev Tools 面板可写 DSL；一般和 OpenSearch 一起 Docker 起来 |
| **Kibana**（低版本兼容） | 网页 | Elasticsearch 阵营的老牌工具，能连 OpenSearch 但版本要匹配 |
| **DejaVu** | 网页 | 轻量、专注浏览数据，界面友好 |
| **Elasticvue** | 浏览器插件 / Electron | 免安装（Chrome 插件版），能看 index、看 mapping、执行简单查询 |

**本节推荐用 OpenSearch Dashboards**——如果你在 Docker Compose 里起 OpenSearch，直接把 Dashboards 也加进去，端口 5601 打开就能用。之后调试 DSL 都在 Dev Tools 里写完再翻译到 Python。

Dev Tools 里长这样：

```text
GET _cat/indices?v
```

按 Ctrl+Enter 就执行，右侧出结果。**本章后面所有 DSL 你都可以先在 Dev Tools 里跑通再拷贝到代码里**。

## 2.2.3 连接 OpenSearch

先写一个客户端封装，后续所有章节复用。文件 `opensearch_client.py`：


```text
# opensearch_client.py
from opensearchpy import OpenSearch
from config import settings


def get_opensearch_client() -> OpenSearch:
    """获取 OpenSearch 客户端"""
    return OpenSearch(
        hosts=[{
            "host": settings.opensearch_host,
            "port": settings.opensearch_port,
        }],
        http_auth=(settings.opensearch_user, settings.opensearch_password),
        use_ssl=settings.opensearch_use_ssl,
        verify_certs=False,     # 本地开发跳过证书校验
        ssl_show_warn=False,
    )


if __name__ == "__main__":
    client = get_opensearch_client()
    info = client.info()
    print(f"OpenSearch 版本：{info['version']['number']}")
    print(f"集群名：{info['cluster_name']}")
```


跑一下能看到版本号和集群名，说明连通了。**连不上就先解决它**——常见问题：Docker 没起、端口冲突、密码不对、SSL 配置和实际服务不一致。

## 2.2.4 创建 Index

先在 Elasticvue 的 **REST** 面板里建一个演示用的图书 index。粘贴执行：


```text
PUT books_demo
{
  "settings": {
    "number_of_shards": 1,
    "number_of_replicas": 0
  },
  "mappings": {
    "properties": {
      "title":        { "type": "text" },
      "author":       { "type": "keyword" },
      "category":     { "type": "keyword" },
      "price":        { "type": "float" },
      "stock":        { "type": "integer" },
      "published_at": { "type": "date" },
      "description":  { "type": "text" }
    }
  }
}
```


返回 `"acknowledged": true` 就成功了。这里有两个最常混的类型：

**这里出现了两个最常混的类型**：

-

**`text`**——会被分词，适合全文搜索（如 `title`、`description`）；


-

**`keyword`**——不分词，作为整体精确匹配（如 `author`、`category`）。


后面的过滤、聚合都要用 `keyword` 才好使。这两个类型的区别在实际项目里一直会踩坑，记牢它。

## 2.2.5 造一批测试数据

演示 CRUD 前，先造 15 本图书作为测试数据。这份数据后面所有查询演示都会用到：


```text
POST _bulk
{"index":{"_index":"books_demo","_id":"b001"}}
{"title":"深入理解 Java 虚拟机","author":"周志明","category":"编程","price":129.0,"stock":30,"published_at":"2019-12-01","description":"JVM 权威指南，讲解内存管理、垃圾回收、类加载机制"}
{"index":{"_index":"books_demo","_id":"b002"}}
{"title":"Effective Java","author":"Joshua Bloch","category":"编程","price":99.0,"stock":20,"published_at":"2018-01-06","description":"Java 编程规范与最佳实践，78 条经验法则"}
{"index":{"_index":"books_demo","_id":"b003"}}
{"title":"Python 编程从入门到实践","author":"Eric Matthes","category":"编程","price":89.0,"stock":50,"published_at":"2020-10-01","description":"Python 入门经典，覆盖基础语法与三个实战项目"}
{"index":{"_index":"books_demo","_id":"b004"}}
{"title":"算法导论","author":"Cormen","category":"计算机","price":158.0,"stock":15,"published_at":"2013-01-01","description":"算法领域的百科全书，涵盖各类经典算法"}
{"index":{"_index":"books_demo","_id":"b005"}}
{"title":"计算机网络自顶向下方法","author":"Kurose","category":"计算机","price":89.0,"stock":25,"published_at":"2019-06-01","description":"计算机网络教材，从应用层到物理层"}
{"index":{"_index":"books_demo","_id":"b006"}}
{"title":"深度学习","author":"Ian Goodfellow","category":"人工智能","price":168.0,"stock":18,"published_at":"2017-08-01","description":"深度学习花书，涵盖神经网络的数学基础与主流架构"}
{"index":{"_index":"books_demo","_id":"b007"}}
{"title":"机器学习","author":"周志华","category":"人工智能","price":88.0,"stock":40,"published_at":"2016-01-01","description":"西瓜书，全面介绍机器学习基础理论与经典算法"}
{"index":{"_index":"books_demo","_id":"b008"}}
{"title":"统计学习方法","author":"李航","category":"人工智能","price":78.0,"stock":22,"published_at":"2019-05-01","description":"机器学习中文经典，重点讲统计学习理论"}
{"index":{"_index":"books_demo","_id":"b009"}}
{"title":"三体","author":"刘慈欣","category":"科幻","price":45.0,"stock":100,"published_at":"2008-01-01","description":"科幻小说，宇宙尺度的文明冲突"}
{"index":{"_index":"books_demo","_id":"b010"}}
{"title":"沙丘","author":"弗兰克·赫伯特","category":"科幻","price":68.0,"stock":35,"published_at":"2021-06-01","description":"科幻经典，讲述沙漠星球的政治与生态"}
{"index":{"_index":"books_demo","_id":"b011"}}
{"title":"百年孤独","author":"马尔克斯","category":"文学","price":55.0,"stock":45,"published_at":"2017-06-01","description":"魔幻现实主义代表作，布恩迪亚家族七代人的兴衰"}
{"index":{"_index":"books_demo","_id":"b012"}}
{"title":"活着","author":"余华","category":"文学","price":32.0,"stock":80,"published_at":"2012-08-01","description":"余华代表作，讲述普通人在时代洪流中的命运"}
{"index":{"_index":"books_demo","_id":"b013"}}
{"title":"人类简史","author":"尤瓦尔·赫拉利","category":"历史","price":68.0,"stock":55,"published_at":"2017-02-01","description":"从认知革命到科学革命，重新审视人类历史"}
{"index":{"_index":"books_demo","_id":"b014"}}
{"title":"枪炮、病菌与钢铁","author":"戴蒙德","category":"历史","price":72.0,"stock":25,"published_at":"2016-11-01","description":"从地理环境角度解释文明发展的差异"}
{"index":{"_index":"books_demo","_id":"b015"}}
{"title":"毛泽东选集","author":"毛泽东","category":"历史","price":120.0,"stock":10,"published_at":"1991-06-01","description":"毛泽东著作合集"}
```


⚠️ **`_bulk` API 的格式坑**：

- **每两行一组**：第一行是操作元数据（`{"index": ...}`），第二行是文档内容；
- **每行必须是单行 JSON**，不能换行、不能有额外的空白；
- **最后一行必须有换行符**（结尾的空行不能删）；
- **不要用 `PUT`**，一定是 `POST _bulk`。

执行成功后返回一大坨 JSON，找到顶层的 `"errors": false` 就说明全部成功。

**验证一下**——切换到 Elasticvue 的 **Search** 面板选 `books_demo`，能看到 15 条数据的列表；或者在 REST 面板里执行：


```text
GET books_demo/_count
```


返回 `"count": 15` 就对了。

**几个要点**：

- **用业务 `id` 作为 `_id`**——`{"index":{"_index":"books_demo","_id":"b001"}}` 里指定了 `_id`，重复执行不会造成重复数据（幂等）；
- **`_bulk` 是 OpenSearch 的批量入库标准接口**，Python 侧的 `helpers.bulk` 本质上就是在拼这种格式；

```text


```

## 2.2.6 查询：CRUD 里的 R

**查询一条（by id）**：


```text
res = client.get(index="books_demo", id="b001")
print(res["_source"])
```


**查询所有（match_all）**：


```text
res = client.search(
    index="books_demo",
    body={"size": 5, "query": {"match_all": {}}}
)
for hit in res["hits"]["hits"]:
    print(hit["_source"]["title"])
```


**关键词全文搜索（match）**——搜 title 里含"编程"的书：


```text
res = client.search(
    index="books_demo",
    body={
        "query": {
            "match": {"title": "编程"}
        }
    }
)
```


**精确匹配（term）**——搜作者是"周志明"的书：


```text
res = client.search(
    index="books_demo",
    body={
        "query": {
            "term": {"author": "周志明"}
        }
    }
)
```


⚠️ **`match` 用于 `text` 字段（会分词），`term` 用于 `keyword` 字段（精确匹配）**——用反了要么搜不到，要么结果错乱。这是新手最常见的坑。

**范围查询（range）**——价格在 50~100 之间的书：


```text
res = client.search(
    index="books_demo",
    body={
        "query": {
            "range": {"price": {"gte": 50, "lte": 100}}
        }
    }
)
```


**组合查询（bool）**——分类是"编程"、价格小于 100、库存 > 0 的书：


```text
res = client.search(
    index="books_demo",
    body={
        "query": {
            "bool": {
                "must":   [{"term": {"category": "编程"}}],   # 必须满足
                "filter": [
                    {"range": {"price": {"lte": 100}}},
                    {"range": {"stock": {"gt": 0}}}
                ]
            }
        },
        "sort": [{"price": "asc"}]                             # 按价格升序
    }
)
```


**关键点**：`must` 和 `filter` 都是"必须满足"，区别是——

-

`must` 会**参与打分**（影响 `_score`）；


-

`filter` **不参与打分**（更快，还能被 OpenSearch 缓存）。


分类、库存这类硬过滤条件放 `filter`，全文匹配这类要打分的放 `must`。

## 2.2.7 更新与删除：CRUD 里的 U 和 D

**更新指定字段（update）**：


```text
client.update(
    index="books_demo",
    id="b001",
    body={"doc": {"stock": 25, "price": 119.0}}   # 只更新这两个字段
)
```


**覆盖整条（index）**：


```text
# 用 index() 直接写同一个 id，就是整条覆盖
client.index(
    index="books_demo",
    id="b001",
    body={"title": "深入理解 Java 虚拟机（第 3 版）", ...}
)
```


**按条件批量更新（update_by_query）**——把"编程"类别下的书都涨价 10%：


```text
client.update_by_query(
    index="books_demo",
    body={
        "query": {"term": {"category": "编程"}},
        "script": {
            "source": "ctx._source.price = ctx._source.price * 1.1",
            "lang": "painless"
        }
    }
)
```


**删除一条（delete）**：


```text
client.delete(index="books_demo", id="b001")
```


**按条件批量删除（delete_by_query）**——清空所有科幻类的书：


```text
client.delete_by_query(
    index="books_demo",
    body={"query": {"term": {"category": "科幻"}}}
)
```


## 2.2.8 常用运维操作

**日常观测用 Dashboards 就够了**——打开 Dev Tools 敲 DSL，或者去左边菜单的 Index Management 看：


```text
# Dev Tools 里最常敲的几条

# 看所有 index 及大小
GET _cat/indices?v

# 看某个 index 的文档数
GET books_demo/_count

# 看某个 index 的 mapping
GET books_demo/_mapping

# 看某个 index 的设置
GET books_demo/_settings

# 手动 refresh（写入后立即可查）
POST books_demo/_refresh
```


**Python 里需要用到的运维操作**主要是入库/清理相关的，日常观测不必写代码，都在 Dashboards 里做：


```text
# 手动 refresh（批量入库结束后用，让新数据立即可查）
client.indices.refresh(index="books_demo")

# 清空整个 index（保留 mapping）
client.delete_by_query(
    index="books_demo",
    body={"query": {"match_all": {}}}
)

# 删除整个 index
client.indices.delete(index="books_demo")
```


**开发过程中的常用组合**：调 mapping → 删 index → 重建 → 重跑写入脚本。这是很正常的迭代节奏。
