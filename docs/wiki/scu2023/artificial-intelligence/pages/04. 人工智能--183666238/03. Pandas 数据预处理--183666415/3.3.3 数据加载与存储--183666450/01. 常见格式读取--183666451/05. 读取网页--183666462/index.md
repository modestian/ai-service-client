---
title: "05. 读取网页"
confluence_page_id: 183666462
confluence_url: https://wiki.suncaper.net/pages/viewpage.action?pageId=183666462
version: 1
updated_at: 2026-07-05T14:33:20.486Z
---
## 常规读取

有时候我们需要网页上的表格数据，但又不想下载数据再读取，可以试试使用 `pd.read_html` 直接读取！

例如直接从[百度百科 - 东京奥运会](https://baike.baidu.com/item/2020%E5%B9%B4%E4%B8%9C%E4%BA%AC%E5%A5%A5%E8%BF%90%E4%BC%9A/10188878?fromtitle=%E4%B8%9C%E4%BA%AC%E5%A5%A5%E8%BF%90%E4%BC%9A&fromid=3250130&fr=aladdin#5_1)读取奖牌榜数据并查看前 5 名。


```text
import pandas as pd

pd.read_html("https://baike.baidu.com/item/2020%E5%B9%B4%E4%B8%9C%E4%BA%AC%E5%A5%A5%E8%BF%90%E4%BC%9A/10188878?fromtitle=%E4%B8%9C%E4%BA%AC%E5%A5%A5%E8%BF%90%E4%BC%9A&fromid=3250130&fr=aladdin")[6].head(5)
```


![](https://wiki.suncaper.net/download/attachments/183666462/image-2024-6-13_19-9-41.png?version=1&modificationDate=1783262000511&api=v2)

思考：什么类型的表格可以直接读取？


 **** Expand source


```text
目标网站使用 table 渲染的表格可以直接读取


```
