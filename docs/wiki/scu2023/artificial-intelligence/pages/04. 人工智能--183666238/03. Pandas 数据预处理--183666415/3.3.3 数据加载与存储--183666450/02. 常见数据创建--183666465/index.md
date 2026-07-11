---
title: "02. 常见数据创建"
confluence_page_id: 183666465
confluence_url: https://wiki.suncaper.net/pages/viewpage.action?pageId=183666465
version: 1
updated_at: 2026-07-05T14:33:20.570Z
---
除了学会如何从静态文件中读取数据，有时我们需要直接将接口返回的数据转换为 pandas dataframe 或生成一小段数据用于测试，这时就需要知道如何创建数据。

下面是通过常见的几种数据结构创建数据，你可以点击右侧目录进入对应内容。

## 从列表创建 DataFrame

### 常规方法

将下面的 `list` 转换为 `dataframe`，并指定列名为`"Python实训"`


```text
l = [1,2,3,4,5]
pd.DataFrame(l,columns=['Python实训'])
```


|  | Python实训 |
| --- | --- |
| 0 | 1 |
| 1 | 2 |
| 2 | 3 |
| 3 | 4 |
| 4 | 5 |

### 嵌套列表转换

将下面的 `list` 转换为 `dataframe`，并指定行索引为`"公众号","Python实训"`


```text
l = [[1,2,3],[4,5,6]]
pd.DataFrame(l,index=['公众号','Python实训'])
```


|  | 0 | 1 | 2 |
| --- | --- | --- | --- |
| 公众号 | 1 | 2 | 3 |
| Python实训 | 4 | 5 | 6 |

## 从字典创建 DataFrame

### 常规方法

执行下方代码，并将字典转换为`dataframe`


```text
d = {
    "one": pd.Series([1.0, 2.0, 3.0], index=["a", "b", "c"]),
    "two": pd.Series([1.0, 2.0, 3.0, 4.0], index=["a", "b", "c", "d"]) }
pd.DataFrame(d)
```


`![](https://wiki.suncaper.net/download/thumbnails/183666465/image-2024-6-13_19-19-18.png?version=1&modificationDate=1783262000611&api=v2)`

### 指定索引

还是上一题的字典`d`，将其转换为`dataframe`并指定索引顺序为 `d、b、a`


```text
pd.DataFrame(d, index=["d", "b", "a"])
```


`![](https://wiki.suncaper.net/download/attachments/183666465/image-2024-6-13_19-20-34.png?version=1&modificationDate=1783262000621&api=v2)`

### 指定列名

还是上一题的字典`d`，将其转换为`dataframe`并指定索引顺序为 `d、b、a`，列名为`"two", "three"`


```text
pd.DataFrame(d, index=["d", "b", "a"], columns=["two", "three"])
```


`![](https://wiki.suncaper.net/download/attachments/183666465/image-2024-6-13_19-21-35.png?version=1&modificationDate=1783262000628&api=v2)`

### 字典列表

将下方列表型字典转换为`dataframe`


```text
d = [{"a": 1, "b": 2}, {"a": 5, "b": 10, "c": 20}]
pd.DataFrame(d)
```


`![](https://wiki.suncaper.net/download/attachments/183666465/image-2024-6-13_19-22-52.png?version=1&modificationDate=1783262000638&api=v2)`

思考:如何指定行/列索引？


## 从集合创建 DataFrame

### 常规方法

将下面的元组转换为 dataframe 且行列索引均为 `1,2,3,4`


```text
t =((1,0,0,0,),(2,3,0,0,),(4,5,6,0,),(7,8,9,10,))
pd.DataFrame(t, columns=[1,2,3,4], index=[1,2,3,4])
```


`![](https://wiki.suncaper.net/download/attachments/183666465/image-2024-6-13_19-24-43.png?version=1&modificationDate=1783262000645&api=v2)`


### 练习

1. 使用列表,Numpy 数组,字典创建series


 **** Expand source


```text
# 使用列表创建 Series
s = pd.Series([1, 2, 3, 4])

# 使用 NumPy 数组创建 Series
s = pd.Series(np.array([1, 2, 3, 4]))

# 使用字典创建 Series
s = pd.Series({'a': 1, 'b': 2, 'c': 3, 'd': 4})


```


 2 .使用数字列表[1,2,3,4] 创建Series 后 ，进行以下操作:

- 指定索引创建 Series ，索引为 [a,b,c,d]
- 获取索引为2的值
- 获取索引为1到3的值
- 修改索引标签值 c
- 通过赋值给新的索引元素 添加值。
- 使用del删除指定标签 元素的值


 **** Expand source


```text
# 指定索引创建 Series
s = pd.Series([1, 2, 3, 4], index=['a', 'b', 'c', 'd'])
# 获取值
value = s[2]  # 获取索引为2的值
print(s['a'])  # 返回索引标签 'a' 对应的元素
# 获取多个值
subset = s[1:4]  # 获取索引为1到3的值
# 为特定的索引标签赋值
s['c'] = 10  # 将索引标签 'c' 对应的元素修改为 10
# 使用 del 删除指定索引标签的元素。
del s['a']  # 删除索引标签 'a' 对应的元素
```


 3. 使用列表,字典数据创建DataFrame(列表,字典数据可以任意构造)

 4 .对构造的DataFrame 进行以下操作

-  指定创建的DataFrame 的列名值，然后打印 。
-  获取DataFrame 的 列名并打印。


 **** Expand source


```text
df = pd.DataFrame([[1, 2, 3], [4, 5, 6], [7, 8, 9]],
                  columns=['Column1', 'Column2', 'Column3'])
```
