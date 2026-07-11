---
title: "04. 读取 SQL"
confluence_page_id: 183666460
confluence_url: https://wiki.suncaper.net/pages/viewpage.action?pageId=183666460
version: 1
updated_at: 2026-07-05T14:33:20.433Z
---
## 常规读取

虽然我们使用 `pandas` 就是看中其相对于 `SQL` 简单一点的操作，但毕竟存数据还需要使用 `SQL`，如果先将数据导出再`pandas`读取并不是一个合适的选择，幸运的是在 `pandas` 中支持直接从 `sql` 中查询并读取。

为了方便统一操作，我们先执行下面的代码创建数据。


```text
from sqlite3 import connect
import pandas as pd
conn = connect(':memory:')
df = pd.DataFrame(data=[[0, '10/11/12'], [1, '12/11/10']],
                  columns=['int_column', 'date_column'])
df.to_sql('test_data', conn)
```


我们还可以读取mysql 等等数据库

下面示例代码即是在 `pandas` 中直接使用 `SQL` 语句操作数据库，并将结果返回为 `dataframe`


```text
pd.read_sql('SELECT int_column, date_column FROM test_data', conn)
```


`![](https://wiki.suncaper.net/download/attachments/183666460/image-2024-6-13_19-7-24.png?version=1&modificationDate=1783262000456&api=v2)`
