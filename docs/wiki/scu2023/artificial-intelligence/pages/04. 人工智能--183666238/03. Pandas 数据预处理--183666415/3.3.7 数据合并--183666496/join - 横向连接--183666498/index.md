---
title: "join - 横向连接"
confluence_page_id: 183666498
confluence_url: https://wiki.suncaper.net/pages/viewpage.action?pageId=183666498
version: 1
updated_at: 2026-07-05T14:33:21.478Z
---
`DataFrame.join`是一种将两个可能具有不同索引的 `DataFrame` 的列组合成单个 `DataFrame` 的便捷方法。

`join` 本质上和 [merge](https://pandas.liuzaoqi.com/doc/chapter5/merge.html) 类似，或者说是 `merge` 的特殊情况，所以也是一种 `SQL` 风格的合并方法。

但和 `merge` 不一样的地方在于，`join` **只能按照行索引去合并数据，因此我翻译成 「横向连接」**。

有关 `join` 的基本用法可以通过下图大致了解，至于 `how` 参数中的 `inner、outer` 可以参考 [merge](https://pandas.liuzaoqi.com/doc/chapter5/merge.html) 中的图解。

![](https://pic.liuzaoqi.com/picgo/202112242051282.png)

需要注意的是 `df2` 与 `df3` 的连接，如果有重复的列名，需要指定合并后左右的列名后缀，否则会报错。

## 默认方法

组合 left 和 right，并按照 left 的索引进行对齐

![](https://pandas.pydata.org/pandas-docs/version/0.20/_images/merging_join.png)

构建数据


 **** Expand source


```text
import pandas as pd
left = pd.DataFrame({'A': ['A0', 'A1', 'A2'],
                     'B': ['B0', 'B1', 'B2']},
                     index=['K0', 'K1', 'K2'])


right = pd.DataFrame({'C': ['C0', 'C2', 'C3'],
                      'D': ['D0', 'D2', 'D3']},
                      index=['K0', 'K2', 'K3'])
```


```text
left.join(right)
```


|  | A | B | C | D |
| --- | --- | --- | --- | --- |
| K0 | A0 | B0 | C0 | D0 |
| K1 | A1 | B1 | NaN | NaN |
| K2 | A2 | B2 | C2 | D2 |

## 取并集

按下图所示进行组合

![](https://pandas.pydata.org/pandas-docs/version/0.20/_images/merging_join_outer.png)


```text
left.join(right, how='outer')
```


|  | A | B | C | D |
| --- | --- | --- | --- | --- |
| K0 | A0 | B0 | C0 | D0 |
| K1 | A1 | B1 | NaN | NaN |
| K2 | A2 | B2 | C2 | D2 |
| K3 | NaN | NaN | C3 | D3 |

## 取交集

按下图所示进行组合

![](https://pandas.pydata.org/pandas-docs/version/0.20/_images/merging_join_inner.png)


```text
left.join(right, how='inner')
```


|  | A | B | C | D |
| --- | --- | --- | --- | --- |
| K0 | A0 | B0 | C0 | D0 |
| K2 | A2 | B2 | C2 | D2 |
