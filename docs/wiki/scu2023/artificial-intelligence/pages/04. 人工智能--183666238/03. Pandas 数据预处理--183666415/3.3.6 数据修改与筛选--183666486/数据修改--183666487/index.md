---
title: "数据修改"
confluence_page_id: 183666487
confluence_url: https://wiki.suncaper.net/pages/viewpage.action?pageId=183666487
version: 1
updated_at: 2026-07-05T14:33:21.095Z
---
为了更好的介绍相关操作，本页面使用 **东京奥运会奖牌数据** 数据进行展开，你应该对数据**字段、数值、类型**等相关信息做一个大致了解！


|  | 排名 | 国家奥委会 | Unnamed: 2 | Unnamed: 3 | Unnamed: 4 | 总分 | 按总数排名 | 国家奥委会代码 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 1 | 美国 | 39 | 41 | 33 | 113 | 1 | USA |
| 1 | 2 | 中国 | 38 | 32 | 18 | 88 | 2 | CHN |
| 2 | 3 | 日本 | 27 | 14 | 17 | 58 | 5 | JPN |
| 3 | 4 | 英国 | 22 | 21 | 22 | 65 | 4 | GBR |
| 4 | 5 | ROC | 20 | 28 | 23 | 71 | 3 | ROC |

读取数据：

[![](https://wiki.suncaper.net/s/4e91tl/9012/1phy4ty/18.5.22/_/download/resources/com.atlassian.confluence.plugins.confluence-view-file-macro:view-file-macro-resources/images/placeholder-medium-file.png)东京奥运会奖牌数据.csv](https://wiki.suncaper.net/download/attachments/183666487/%E4%B8%9C%E4%BA%AC%E5%A5%A5%E8%BF%90%E4%BC%9A%E5%A5%96%E7%89%8C%E6%95%B0%E6%8D%AE.csv?version=1&modificationDate=1783262001127&api=v2)


 **** Expand source


```text
import pandas as pd

df = pd.read_csv("东京奥运会奖牌数据.csv")

df.head()
```


## 数据修改

### 修改列名

将原 `df` 列名 `Unnamed: 2`、`Unnamed: 3`、`Unnamed: 4` 修改为 `金牌数`、`银牌数`、`铜牌数`


```text
df.rename(columns={'Unnamed: 2':'金牌数',
                  'Unnamed: 3':'银牌数',
                  'Unnamed: 4':'铜牌数'},inplace=True)
```


-

df.rename(): 这是修改行/列索引标签的专用函数。


-

columns={...}: 通过一个字典传递要修改的列名，'旧名':'新名'。


-

inplace=True: 直接在原始 df 上进行修改，而不是返回一个新的DataFrame。这是一个节省内存的好习惯，但要小心，因为它会覆盖原始数据。


### 修改行索引

将第一列（排名）设置为索引


```text
df.set_index("排名",inplace=True)
```


### 修改索引名

修改索引名为 金牌排名


```text
df.rename_axis("金牌排名",inplace=True)
```


-

df.set_index(): 将一个或多个列转换成DataFrame的行索引。


-

**好处**: 设置有意义的索引后，可以使用 df.loc[排名] 快速定位数据，例如 df.loc[1] 就能直接获取美国队的数据。这比用默认的0, 1, 2...整数索引更直观。


### 修改值

将 ROC（第一列第五行）修改为 俄奥委会


```text
df.iloc[4,0] = '俄奥委会'

# 这里提供另一种基于标签的方法，可读性更强：
df.loc[5, '国家/地区'] = '俄奥委会'
```


### 替换值（单值）

将金牌数列的数字 `0` 替换为 `无`


```text
df['金牌数'].replace(0,'无',inplace=True)
```


### 修改类型

将 `金牌数` 列类型修改为 `int`


```text
df['金牌数'] = df['金牌数'].fillna('0').astype(int)
```


## 数据增加

### 新增列（固定值）

**新增一列** 比赛地点，值为 巴黎


```text
df['比赛地点'] = '巴黎'
```


### 新增列（计算值）

**新增一列** 金银牌总数列，值为该国家金银牌总数


```text
df = df.replace('None',0)
df['金银牌总数']  = df['金牌数']  + df['银牌数']
```


### 新增列（比较值）

新增一列 最多奖牌数量 列，值为该过金银牌数量种最多的一个奖牌数量。例如美国银牌最多，则为41，中国为38。

-

df[...]: 首先选择需要比较的几列，得到一个子DataFrame。


-

.max(axis=1): max() 函数默认按列（axis=0）计算最大值。通过设置 axis=1，它可以**按行**计算最大值，这正是我们需要的


```text
df['最多奖牌数量'] = df[["金牌数", "银牌数", '铜牌数']].max(axis=1)
```


### 新增列（判断值）

新增一列 金牌大于30，如果一个国家的金牌数大于 30 则值为 是，反之为 否。


```text
df['金牌大于30']  = np.where(df['金牌数'] > 30, '是', '否')
```


-

np.where(condition, x, y): 这是实现条件赋值的**首选方法**。

  -

condition: 一个布尔型的Series或数组（例如 df['金牌数'] > 30）。


  -

x: 当条件为True时，使用的值。


  -

y: 当条件为False时，使用的值。


-

相比于使用 .apply 和 lambda 函数，np.where 的向量化计算**效率更高**。


### 增加多列

新增两列，分别是

-

金铜牌总数（金牌数+铜牌数）


-

银铜牌总数（银牌数+铜牌数）


```text
df = df.assign(金铜牌总数=df.金牌数 + df.铜牌数,
         银铜牌总数=df.银牌数+df.铜牌数)
```


-

df.assign(): 这是一个非常优雅的、用于创建新列的方法，特别适合链式操作。


-

**优点**: 它会返回一个**新的**DataFrame，包含了原始列和所有新创建的列，而不会修改原始 df。这使得代码流程更清晰，不易出错。


-

**语法**: df.assign(新列名1=计算表达式1, 新列名2=计算表达式2, ...)


### 新增列（引用变量）

新增一列金牌占比，为各国金牌数除以总金牌数（gold_sum）


```text
gold_sum = df['金牌数'].sum()
df['金牌占比'] = df['金牌数'] / gold_sum
```


### 新增行（末尾追加）

在 df 末尾追加一行，内容为 0,1,2,3… 一直到 `df` 的列长度


```text
df1 = pd.DataFrame([[i for i in range(len(df.columns))]], columns=df.columns)
df_new = df.append(df1)
```


### 新增行（指定位置）

iloc

### 基本用法：

- **选择单行**：`df.iloc[i]` 将返回第 `i` 行的数据。
- **选择多行**：`df.iloc[i:j]` 将返回从第 `i` 行到第 `j-1` 行的数据。
- **选择单列**：`df.iloc[:, i]` 将返回第 `i` 列的数据。
- **选择多列**：`df.iloc[:, i:j]` 将返回从第 `i` 列到第 `j-1` 列的数据。

在第 2 行新增一行数据，即美国和中国之间。

数据内容同上一题


```text
df1 = df.iloc[:1, :]
df2 = df.iloc[1:, :]
df3 = pd.DataFrame([[i for i in range(len(df.columns))]], columns=df.columns)
df_new = pd.concat([df1, df3, df2], ignore_index=True)
```


## 数据删除

### 删除指定行

删除 `df` 第一行


```text
df.drop(1)
```


| 金牌排名 | 国家奥委会 | 金牌数 | 银牌数 | 铜牌数 | 总分 | 按总数排名 | 国家奥委会代码 | 比赛地点 | 金银牌总数 | 最多奖牌数量 | 金牌大于30 | 金铜牌总数 | 银铜牌总数 | 金牌占比 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | 中国 | 38 | 32 | 18 | 88 | 2 | CHN | 东京 | 70 | 38.0 | 是 | 56 | 50 | 0.111765 |
| 3 | 日本 | 27 | 14 | 17 | 58 | 5 | JPN | 东京 | 41 | 27.0 | 否 | 44 | 31 | 0.079412 |
| 4 | 英国 | 22 | 21 | 22 | 65 | 4 | GBR | 东京 | 43 | 22.0 | 否 | 44 | 43 | 0.064706 |
| 5 | 俄奥委会 | 20 | 28 | 23 | 71 | 3 | ROC | 东京 | 48 | 28.0 | 否 | 43 | 51 | 0.058824 |
| 6 | 澳大利亚 | 17 | 7 | 22 | 46 | 6 | AUS | 东京 | 24 | 22.0 | 否 | 39 | 29 | 0.050000 |
| ... | ... | ... | ... | ... | ... | ... | ... | ... | ... | ... | ... | ... | ... | ... |
| 86 | 加纳 | 0 | 0 | 1 | 1 | 77 | GHA | 东京 | 0 | 1.0 | 否 | 1 | 1 | 0.000000 |
| 86 | 格林纳达 | 0 | 0 | 1 | 1 | 77 | GRN | 东京 | 0 | 1.0 | 否 | 1 | 1 | 0.000000 |
| 86 | 科威特 | 0 | 0 | 1 | 1 | 77 | KUW | 东京 | 0 | 1.0 | 否 | 1 | 1 | 0.000000 |
| 86 | 摩尔多瓦 | 0 | 0 | 1 | 1 | 77 | MDA | 东京 | 0 | 1.0 | 否 | 1 | 1 | 0.000000 |
| 86 | 叙利亚 | 0 | 0 | 1 | 1 | 77 | SYR | 东京 | 0 | 1.0 | 否 | 1 | 1 | 0.000000 |

### 删除条件行


```text
df.drop(df[df.金牌数<20].index)

# 标准做法: 先通过布尔条件 df['金牌数'] < 20 筛选出满足条件的行，然后获取它们的 index，最后将这个索引列表传给 df.drop()。
```


| 金牌排名 | 国家奥委会 | 金牌数 | 银牌数 | 铜牌数 | 总分 | 按总数排名 | 国家奥委会代码 | 比赛地点 | 金银牌总数 | 最多奖牌数量 | 金牌大于30 | 金铜牌总数 | 银铜牌总数 | 金牌占比 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 美国 | 39 | 41 | 33 | 113 | 1 | USA | 东京 | 80 | 41.0 | 是 | 72 | 74 | 0.114706 |
| 2 | 中国 | 38 | 32 | 18 | 88 | 2 | CHN | 东京 | 70 | 38.0 | 是 | 56 | 50 | 0.111765 |
| 3 | 日本 | 27 | 14 | 17 | 58 | 5 | JPN | 东京 | 41 | 27.0 | 否 | 44 | 31 | 0.079412 |
| 4 | 英国 | 22 | 21 | 22 | 65 | 4 | GBR | 东京 | 43 | 22.0 | 否 | 44 | 43 | 0.064706 |
| 5 | 俄奥委会 | 20 | 28 | 23 | 71 | 3 | ROC | 东京 | 48 | 28.0 | 否 | 43 | 51 | 0.058824 |

### 删除列

删除刚刚新增的 比赛地点 列


```text
df.drop(columns=['比赛地点'],inplace=True)
```


### 删除列（按列号）

删除 `df` 的 `7、8、9、10` 列


```text
# 获取要删除的列的名称
cols_to_drop = df.columns[[7, 8, 9, 10]]
# 按名称删除
df.drop(columns=cols_to_drop, inplace=True)
```


[![](https://wiki.suncaper.net/s/4e91tl/9012/1phy4ty/18.5.22/_/download/resources/com.atlassian.confluence.plugins.confluence-view-file-macro:view-file-macro-resources/images/placeholder-medium-file.png)jobs.csv](https://wiki.suncaper.net/download/attachments/183666487/jobs.csv?version=1&modificationDate=1783262001135&api=v2)

### 案例：处理平均薪资


```text
import re
import pandas as pd

def get_salary(salary_str, method):
    """
    从薪资字符串中提取最低薪或最高薪，并正确处理 'K' 单位。

    Args:
        salary_str (str): 原始的薪资范围字符串，如 '15-25K', '8000-12000', '30K·15薪'。
        method (str): 指定返回 'high' (最高值) 还是 'low' (最低值)。

    Returns:
        int or None: 返回整数形式的薪资。如果无法解析，则返回 None。
    """
    # 1. 基础校验和清理
    if not isinstance(salary_str, str) or not method:
        return None

    try:
        # 统一将方法名转为小写，便于比较
        method = method.lower()
        if method not in ['high', 'low']:
            # 如果方法名不是 'high' 或 'low'，则为无效输入
            return None

        # 清理字符串：去除 '·xx薪' 等附加信息
        clean_str = salary_str.split('·')[0]

        # 2. 判断单位并设置乘数
        multiplier = 1
        if 'k' in clean_str.lower():
            multiplier = 1000

        # 3. 提取所有数字
        numbers = re.findall(r'\d+', clean_str)

        if not numbers:
            return None

        numeric_values = [int(n) for n in numbers]

        # 4. 确定最低值和最高值
        low_val, high_val = 0, 0
        if len(numeric_values) == 1:
            low_val = high_val = numeric_values[0]
        elif len(numeric_values) == 2:
            low_val = min(numeric_values)
            high_val = max(numeric_values)
        else:
            # 格式不符
            return None

        # 5. 根据 method 返回最终计算结果
        if method == 'low':
            return low_val * multiplier
        elif method == 'high':
            return high_val * multiplier

    except (ValueError, TypeError):
        # 捕获任何转换或处理过程中的异常
        return None

df['low_salary'] = df['salary'].apply(lambda x: get_salary(x, 'low'))
df['top_salary'] = df['salary'].apply(lambda x: get_salary(x, 'high'))

df['avg_salary'] = df.apply(lambda x: (x.top_salary + x.low_salary) / 2, axis=1)
```


### 练习

1. 新增一列奖牌总数 计算金银铜奖牌的总数
1. 将奖牌总数小于30的数据删除
1. 在原数据中，增加几条数据。
