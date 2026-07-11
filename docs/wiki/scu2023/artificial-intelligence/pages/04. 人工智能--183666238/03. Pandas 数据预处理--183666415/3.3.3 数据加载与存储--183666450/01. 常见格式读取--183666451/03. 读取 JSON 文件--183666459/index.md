---
title: "03. 读取 JSON 文件"
confluence_page_id: 183666459
confluence_url: https://wiki.suncaper.net/pages/viewpage.action?pageId=183666459
version: 1
updated_at: 2026-07-05T14:33:20.397Z
---
## 常规读取

`JSON`(JavaScript Object Notation) 是一种轻量级的数据交换格式，在我们写爬虫或者 `web` 与网页交互时，常常会用到。

读取 `json` 一般使用`pd.read_json()`，例如读取当前目录下 读取用户的订单列表`.json` 文件。


```text
import pandas as pd

data = pd.read_json("用户的订单列表.json")
```


json 数据举例


```text
[
  {
    "order_id": "ORD123",
    "user_id": 1,
    "products": [
      {
        "product_id": 1,
        "name": "Product A",
        "quantity": 2
      },
      {
        "product_id": 2,
        "name": "Product B",
        "quantity": 1
      }
    ],
    "total_price": 100.0
  },
  {
    "order_id": "ORD456",
    "user_id": 1,
    "products": [
      {
        "product_id": 3,
        "name": "Product C",
        "quantity": 3
      }
    ],
    "total_price": 150.0
  }
]
```
