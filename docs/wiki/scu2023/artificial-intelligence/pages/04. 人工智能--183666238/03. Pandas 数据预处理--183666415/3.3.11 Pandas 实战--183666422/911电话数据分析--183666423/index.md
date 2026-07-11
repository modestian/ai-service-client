---
title: "911电话数据分析"
confluence_page_id: 183666423
confluence_url: https://wiki.suncaper.net/pages/viewpage.action?pageId=183666423
version: 1
updated_at: 2026-07-05T14:33:19.826Z
---
### 数据下载地址 [https://www.kaggle.com/datasets/mchirico/montcoalert](https://www.kaggle.com/datasets/mchirico/montcoalert)

### 目的

- 统计数据中不同类型的紧急情况的次数
- 统计911数据中不同月份电话次数的变化情况
- 统计911数据中不同月份不同类型的电话次数的变化情况

为了更好的介绍相关操作，本页面使用 911紧急电话数据进行展开，你应该对数据**字段、数值、类型**等相关信息做一个大致了解！

![](https://wiki.suncaper.net/download/attachments/183666423/image-2024-6-17_16-10-22.png?version=1&modificationDate=1783261999853&api=v2)

### 统计数据不同类型的紧急情况次数

思路:

- 读取数据
- 打印前五行看数据是否已经成功读取
- 打印数据的相关信息
- 打印第一条数据分析
- 分析title 的电话类型组成
- 将所有的电话类型进行去重
- 构造 类别全0 的数组


 **1** Expand source


```text
import pandas as pd
import numpy as np

# 读取911 数据

# 1.统计数据中不同类型的紧急情况次数

file_path = 'data/911.csv'
df = pd.read_csv(file_path)
#  打印前五行数据
print(df.head)
print('--------------------------------')
#  打印数据的的数据的相关信息
# print(df.info())

# 打印第一条数据分析

print(df.iloc[0])

#  查分title列表获得电话类型
temp_list = df['title'].str.split(':').tolist()

# 获取所有类别去重
cate_list = list(set(i[0] for i in temp_list))

#  用类别构造全0的数组
zeros_df = pd.DataFrame(np.zeros((df.shape[0], len(cate_list))), columns=cate_list)
# 赋值
for cate in cate_list:
    # df["title"].str.contains(cate)返回全是布尔值的Series
    # 根据布尔索引对相应的数据赋值
    zeros_df[cate][df["title"].str.contains(cate)] = 1
sum_res = zeros_df.sum(axis=0)
print(sum_res)
```


### 思考 : 还有其他方式实现吗

在原始的DataFrame添加种类一列，先获取每个电话的种类放在列表中，根据列表构造DataFrame并添加到原始的DataFrame中，按照列别分组，然后求和


 **** Expand source


```text
import pandas as pd
import  numpy as np

file_path = 'data/911.csv'

df = pd.read_csv(file_path)

temp_list = df['title'].str.split(':').tolist()

cate_list = list(i[0] for i in temp_list)

df['cate'] = pd.DataFrame(np.array(cate_list).reshape((df.shape[0],1)))

result_df = df.groupby('cate').count()['title']

print(result_df)
```


##### 二、 统计911数据中不同月份电话次数的变化情况

有关时间的要求，我们打印一下数据中的时间戳信息


```text
file_path = 'data/911.csv'
df = pd.read_csv(file_path)
#  查看时间戳信息
for i in range(10):
    print(df.iloc[i]['timeStamp'])
```


![](https://wiki.suncaper.net/download/attachments/183666423/image-2024-6-22_14-28-9.png?version=1&modificationDate=1783261999863&api=v2)

分析题目要求后，我们将原始数据中的时间转换成[pandas](https://so.csdn.net/so/search?q=pandas&spm=1001.2101.3001.7020)内部的时间类型，然后将此列设置成索引，以方便我们进行每月采样，采样后就可以得到每月电话的次数


```text
df['timeStamp'] = pd.to_datetime(df['timeStamp'])
df.set_index('timeStamp', inplace=True)
```


按每月进行重采样，并统计每月样本的数量（即每月的电话次数）

在Pandas中，`resample`方法用于对时间序列数据进行重新采样或分组。这在处理时间序列数据时非常有用，比如金融数据、气象数据等，当你需要将数据从更高频（如分钟）转换到较低频（如天或月）时。

以下是一些使用`resample`的基本步骤和示例：

1. **确保数据是时间序列**：首先，你的DataFrame需要有一个时间索引（DatetimeIndex）。

2. **使用`resample`方法**：调用`resample`方法并指定新的采样频率。

3. **选择聚合方法**：选择如何聚合数据，比如求和、平均、最大值或最小值等。

4. **应用聚合函数**：对数据进行聚合操作。

下面是一些示例代码：

```python
import pandas as pd

# 创建一个示例DataFrame
index = pd.date_range('2024-06-01', periods=96, freq='T') # 96分钟数据
df = pd.DataFrame({'value': np.random.randn(96)}, index=index)

# 将数据重新采样为每小时的数据
resampled_df = df.resample('H')

# 计算每小时的平均值
averaged_df = resampled_df.mean()

# 计算每小时的总和
summed_df = resampled_df.sum()

# 打印结果
print(averaged_df)
print(summed_df)
```

### 频率字符串说明：

- `'H'`：每小时
- `'D'`：每天
- `'W'`：每周
- `'M'`：每月
- `'A'`：每年

### 其他参数：

- `how`：指定聚合函数，例如`mean`、`sum`、`max`、`min`等。
- `axis`：默认为0，表示沿着行操作。对于时间序列数据，通常不需要改变这个值。
- `fill_method`：在重采样中处理缺失值的方法。
- `closed`：指定在哪个端点闭合区间，可以是`'right'`或`'left'`。

### 处理不完整的时间段：

- 如果你的数据在边界处不完整，可以使用`closed`参数来决定如何处理这些边界。例如，如果你的数据在月末不完整，可以使用`closed='right'`来包括不完整的最后一个月。

### 填充缺失值：

- 使用`asfreq`方法可以改变频率而不聚合数据，这可以用来填充缺失值。

这些是`resample`方法的一些基本用法。根据你的具体需求，可能还需要调整其他参数或使用更复杂的聚合函数。


```text
count_by_month = df.resample('M')['title'].count()
print(count_by_month)
```


![](https://wiki.suncaper.net/download/attachments/183666423/image-2024-6-22_14-33-16.png?version=1&modificationDate=1783261999871&api=v2)


 **** Expand source


```text
x = [i.strftime("%Y-%m-%d") for i in count_by_month.index]
y = count_by_month.values
plt.figure(figsize=(20, 12))
plt.xticks(range(len(x)), x, rotation=45)
plt.plot(range(len(x)), y)
plt.show()
```


![](https://wiki.suncaper.net/download/attachments/183666423/image-2024-6-22_14-38-9.png?version=1&modificationDate=1783261999882&api=v2)


##### 三、 统计911数据中不同月份不同类型的电话次数的变化情况

这个要求和上面的要求差不多，就是把数据按照类别分组后重采样得到数据，然后分别画出3组数据的图即可

1、添加一列，表示类别


 **** Expand source


```text
file_path = 'data/911.csv'

df = pd.read_csv(file_path)

temp_list = df['title'].str.split(':').tolist()

cate_list = list(i[0] for i in temp_list)

df['cate'] = pd.DataFrame(np.array(cate_list).reshape((df.shape[0], 1)))
```


2、将时间转换为pandas内置时间类型，设置成索引，方便采样


 **** Expand source


```text
	df["timeStamp"] = pd.to_datetime(df["timeStamp"])
    df.set_index("timeStamp", inplace=True)
```


3、按照类别分组


 **** Expand source


```text
result_df = df.groupby('cate')
```


4、对每组数据重采样，并画图


 **** Expand source


```text
plt.figure(figsize=(20, 8))
for name, data in result_df:
    count_by_month = data.resample("ME").count()["title"]
    # 重新设置时间格式，显示时美观
    x = [i.strftime("%Y-%m-%d") for i in count_by_month.index]
    y = count_by_month.values
    plt.plot(range(len(x)), y, label=name)
    plt.xticks(range(len(x)), x, rotation=45)
plt.legend(loc="best")
plt.show()
```


5 画图结果

![](https://wiki.suncaper.net/download/attachments/183666423/image-2024-6-22_14-53-10.png?version=1&modificationDate=1783261999892&api=v2)

```text


```

```text


```
