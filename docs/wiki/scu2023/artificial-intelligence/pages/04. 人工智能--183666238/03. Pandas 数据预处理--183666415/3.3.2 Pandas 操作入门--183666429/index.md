---
title: "3.3.2 Pandas 操作入门"
confluence_page_id: 183666429
confluence_url: https://wiki.suncaper.net/pages/viewpage.action?pageId=183666429
version: 1
updated_at: 2026-07-05T14:33:19.929Z
---
首先导入 Python 数据处理中常用的三个库，如果没有需要提前使用 `pip` 安装

## 一、准备工作


```text
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
```


## 二、核心数据结构

### 2.1 Series

Series 是一个带标签的一维数组，可以存储任何数据类型（整数、字符串、浮点数、Python对象等）。


```text
# 使用列表创建 Series 对象
s = pd.Series([1, 3, 5, np.nan, 6, 8])
print(s)
```


```text
0    1.0
1    3.0
2    5.0
3    NaN
4    6.0
5    8.0
dtype: float64
```


### 2.2 Pandas

DataFrame 是一个带标签的二维数据结构，可以看作是一个 Excel 表格或 SQL 表。它是 Pandas 中最常用的数据结构。

**方法一：通过 NumPy 数组创建 DataFrame**
可以指定索引（index）和列名（columns）。


```text
# 创建一个日期范围作为索引
dates = pd.date_range('20240101', periods=6)

# 创建一个 6x4 的随机数矩阵，并使用日期作为索引，ABCD 作为列名
df = pd.DataFrame(np.random.randn(6, 4), index=dates, columns=list('ABCD'))
print(df)
```


**![](https://wiki.suncaper.net/download/attachments/183666429/image-2024-6-13_17-30-51.png?version=1&modificationDate=1783261999986&api=v2)**

**方法二：通过字典创建 DataFrame**
字典的键（key）会成为列名，值（value）会成为列数据。


```text
df2 = pd.DataFrame({
    'A': 1.,
    'B': pd.Timestamp('20240102'),
    'C': pd.Series(1, index=list(range(4)), dtype='float32'),
    'D': np.array([3] * 4, dtype='int32'),
    'E': pd.Categorical(["test", "train", "test", "train"]),
    'F': 'foo'
})
print(df2)
```


![](https://wiki.suncaper.net/download/attachments/183666429/image-2024-6-13_17-32-4.png?version=1&modificationDate=1783261999993&api=v2)

## 三、检查数据

#### 3.1 查看数据头尾


```text
# 查看顶部5行数据
print("df.head():")
print(df.head())
```


![](https://wiki.suncaper.net/download/attachments/183666429/image-2024-6-13_17-33-34.png?version=1&modificationDate=1783262000001&api=v2)


```text
# 查看尾部3行数据
print("\ndf.tail(3):")
print(df.tail(3))
```


![](https://wiki.suncaper.net/download/attachments/183666429/image-2024-6-13_17-34-43.png?version=1&modificationDate=1783262000008&api=v2)

#### 3.2 查看基本信息


```text
# 查看索引
print("\nIndex:")
print(df.index)
```


```text
DatetimeIndex(['2013-01-01', '2013-01-02', '2013-01-03', '2013-01-04',
               '2013-01-05', '2013-01-06'],
              dtype='datetime64[ns]', freq='D')
```


```text
# 查看列名
print("\nColumns:")
print(df.columns)

 输出
Index(['A', 'B', 'C', 'D'], dtype='object')
 
# 查看底层Numpy数据
print("\nValues:")
print(df.values)
输出
array([[ 0.34227537, -0.33306022, -0.29450173,  1.80831125],
       [-0.01025096, -0.3220833 , -0.99255656, -0.96089093],
       [-0.34407203, -1.18572491,  0.67400852, -0.71605802],
       [-0.2354458 , -1.7217938 , -1.26576668,  0.24225255],
       [ 3.07495472,  1.84887323,  1.81344527, -0.79562727],
       [-0.0399747 ,  1.0907938 , -0.60509926, -1.11145858]])
```


describe() 提供了对数值型列的快速统计汇总，包括计数、均值、标准差、最小值、最大值和四分位数。


```text
df.describe()
```


![](https://wiki.suncaper.net/download/attachments/183666429/image-2024-6-13_17-44-56.png?version=1&modificationDate=1783262000016&api=v2)

数据转置


```text
df.T
```


![](https://wiki.suncaper.net/download/attachments/183666429/image-2024-6-13_17-47-16.png?version=1&modificationDate=1783262000024&api=v2)

### 4. 数据排序

#### 4.1 按轴排序 .sort_index()

可以按行索引或列名进行排序。


```text
# 按列名降序排序 (axis=1 代表列)
print(df.sort_index(axis=1, ascending=False))
```


![](https://wiki.suncaper.net/download/attachments/183666429/image-2024-6-13_17-48-7.png?version=1&modificationDate=1783262000031&api=v2)

#### 4.2 按值排序 .sort_values()

按某一列或多列的值进行排序。


```text
# 按 'B' 列的值升序排序
print(df.sort_values(by='B'))
```


![](https://wiki.suncaper.net/download/attachments/183666429/image-2024-6-13_17-49-7.png?version=1&modificationDate=1783262000039&api=v2)

### 5. 数据选取与切片

这是 Pandas 最强大的功能之一。官方推荐使用 .loc, .iloc 进行精确选取。

#### 5.1 基本选择 []

**选择单列**：返回一个 Series。


```text
df['A']
```


```text
2013-01-01    0.342275
2013-01-02   -0.010251
2013-01-03   -0.344072
2013-01-04   -0.235446
2013-01-05    3.074955
2013-01-06   -0.039975
Freq: D, Name: A, dtype: float64
```


**选择多列**：返回一个 DataFrame。


```text
print(df[['A', 'B']])
```


**按行切片**：


```text
print(df[0:3])       # 选择第0到2行
```


![](https://wiki.suncaper.net/download/attachments/183666429/image-2024-6-13_17-53-32.png?version=1&modificationDate=1783262000048&api=v2)


```text
print(df['20240102':'20240104']) # 使用索引标签进行切片，两端都包含
```


![](https://wiki.suncaper.net/download/attachments/183666429/image-2024-6-13_17-54-27.png?version=1&modificationDate=1783262000055&api=v2)

#### 5.2 标签选择 .loc

.loc 使用**标签（索引名、列名）进行选择，切片时包含结束位置**。


```text
# 选择特定行
print(df.loc[dates[0]])
```


```text
A    0.342275
B   -0.333060
C   -0.294502
D    1.808311
Name: 2013-01-01 00:00:00, dtype: float64
```


获取 A,B列的数据


```text
# 选择所有行的 'A' 和 'B' 列
print(df.loc[:, ['A', 'B']])
```


![](https://wiki.suncaper.net/download/attachments/183666429/image-2024-6-13_17-59-5.png?version=1&modificationDate=1783262000064&api=v2)

获取日期间隔内的数据 A, B列的数据


```text
# 选择指定时间范围内的 'A' 和 'B' 列
print(df.loc['20240102':'20240104', ['A', 'B']])
```


![](https://wiki.suncaper.net/download/attachments/183666429/image-2024-6-13_18-1-13.png?version=1&modificationDate=1783262000080&api=v2)

获取指定日期 ,指定列 A,B 列的数据


```text
df.loc['20130102',['A','B']]
```


```text
A   -0.010251
B   -0.322083
Name: 2013-01-02 00:00:00, dtype: float64
```


获取第一行 A列数据


```text
# 获取一个标量值 (单个数据)
print(df.loc[dates[0], 'A']) # 效果同 df.at[dates[0], 'A']，后者更快
```


```text
0.342275373779928
```


#### 5.3 位置选择 .iloc

.iloc 使用**整数位置**进行选择，切片时**不包含结束位置**（与 Python 列表切片规则相同）。


```text
# 选择第三行 (位置索引为 3)
print(df.iloc[3])
```


```text
A   -0.235446
B   -1.721794
C   -1.265767
D    0.242253
Name: 2013-01-04 00:00:00, dtype: float64
```


获取第3行至5行 （不包括第五行） A,B列的数据


```text
# 选择第 3 到 4 行 (不含第5行)，以及第 0 到 1 列 (不含第2列)
print(df.iloc[3:5, 0:2])
```


![](https://wiki.suncaper.net/download/attachments/183666429/image-2024-6-13_18-18-31.png?version=1&modificationDate=1783262000086&api=v2)

获取第一，二行的数据


```text
df.iloc[1:3]
```


![](https://wiki.suncaper.net/download/attachments/183666429/image-2024-6-13_18-21-30.png?version=1&modificationDate=1783262000100&api=v2)


```text
# 选择不连续的行和列
print(df.iloc[[1, 2, 4], [0, 2]])

# 获取一个标量值 (单个数据)
print(df.iloc[1, 1]) # 效果同 df.iat[1, 1]，后者更快
```


#### 5.4 布尔索引

使用布尔条件进行数据筛选。


```text
# 选择 'A' 列中值大于 0 的所有行
print(df[df.A > 0])

# 复合条件筛选
print(df[(df.A > 0) & (df.B < 0)])
```


![](https://wiki.suncaper.net/download/attachments/183666429/image-2024-6-13_18-23-45.png?version=1&modificationDate=1783262000108&api=v2)

### 6. 处理缺失值

缺失值在 Pandas 中通常表示为 np.nan (Not a Number)。


```text
# 创建一个包含缺失值的新 DataFrame
df1 = df.reindex(index=dates[0:4], columns=list(df.columns) + ['E'])
df1.loc[dates[0]:dates[1], 'E'] = 1
print("DataFrame with NaN:")
print(df1)
```


**![](https://wiki.suncaper.net/download/attachments/183666429/image-2024-6-13_18-26-17.png?version=1&modificationDate=1783262000114&api=v2)**


1.

**index=dates[0:4] (行模板)**

  -

dates 是我们之前创建的包含6个日期的索引 (2024-01-01 到 2024-01-06)。


  -

dates[0:4] 是对这个索引进行切片，意思是“只取前4个日期”（从索引0到3）。


  -

**效果**：新 DataFrame df1 将只包含原 df 中前4行的数据。


1.

**columns=list(df.columns) + ['E'] (列模板)**

  -

df.columns 是原 DataFrame 的列名，即 ['A', 'B', 'C', 'D']。


  -

list(df.columns) 将其转换为一个标准的 Python 列表。


  -

+ ['E'] 在这个列表的末尾追加了一个新的元素 'E'。


  -

**效果**：新 DataFrame df1 将包含所有原始列（'A', 'B', 'C', 'D'）**以及一个全新的列 'E'**。


**reindex 的工作原理：**

-

对于新模板中**存在的行列标签**（即前4行和 'A', 'B', 'C', 'D' 列），Pandas 会从原始 df 中找到对应的数据并复制过来。


-

对于新模板中**不存在的行列标签**，Pandas 会用 NaN (Not a Number) 来填充。在这个例子中，新列 'E' 在原始 df 中不存在，因此 df1 的整个 'E' 列在这一步操作后，初始值全部为 NaN。


### 删除缺失值

舍弃含有NaN的行


```text
# 删除任何包含 NaN 的行
print("\nAfter dropna:")
print(df1.dropna(how='any'))
```


![](https://wiki.suncaper.net/download/attachments/183666429/image-2024-6-13_18-27-59.png?version=1&modificationDate=1783262000122&api=v2)

### 填充缺失值

填充确实数据


```text
# 将所有 NaN 值填充为 5
print("\nAfter fillna:")
print(df1.fillna(value=5))
```


![](https://wiki.suncaper.net/download/attachments/183666429/image-2024-6-13_18-29-15.png?version=1&modificationDate=1783262000131&api=v2)
