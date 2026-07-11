---
title: "06. 读取剪贴板"
confluence_page_id: 183666464
confluence_url: https://wiki.suncaper.net/pages/viewpage.action?pageId=183666464
version: 1
updated_at: 2026-07-05T14:33:20.537Z
---
## 常规读取

有时，我们想快速读取一些数据，又不想保存数据再读取。

这时可以选中目标数据并复制，之后利用 `pandas` 直接从剪贴板读取

现在，尝试复制一下数据并直接从剪贴板读取！


```text
import pandas as pd

# data = pd.read_clipboard()
```
