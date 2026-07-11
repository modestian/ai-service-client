---
title: "02. Ndarray 对象"
confluence_page_id: 183666296
confluence_url: https://wiki.suncaper.net/pages/viewpage.action?pageId=183666296
version: 1
updated_at: 2026-07-05T14:33:17.055Z
---
## 1、Numpy数组与Python列表

在介绍正式内容之前，先让我们先来了解一下Numpy数组与Python列表的区别。

乍一看，NumPy数组类似于Python列表。它们都可以用作容器，具有获取（getting）和设置（setting）元素以及插入和移除元素的功能。

两者有很多相似之处，以下是二者在运算时的一个示例：

![](https://wiki.suncaper.net/download/attachments/183666296/image2023-7-6_17-32-9.png?version=1&modificationDate=1783261997103&api=v2)

和Python列表相比，Numpy数组具有以下特点：

更紧凑，尤其是在一维以上的维度；向量化操作时比Python列表快，但在末尾添加元素比Python列表慢。

![](https://wiki.suncaper.net/download/attachments/183666296/image2023-7-6_17-33-0.png?version=1&modificationDate=1783261997081&api=v2)

NumPy数组在数值运算方面的效率优于Python提供的list容器。使用NumPy可以在代码中省去很多循环语句，因此其代码比等价的Python代码更为简洁。


## 2、 Ndarray 对象

NumPy 中定义的最重要的对象是称为 `ndarray` 的 N 维数组类型。 它描述相同类型的元素集合。 可以使用基于零的索引访问集合中的项目。

`ndarray`中的每个元素在内存中使用相同大小的块。 `ndarray`中的每个元素是数据类型对象的对象(称为 `dtype`)。

从`ndarray`对象提取的任何元素(通过切片)由一个数组标量类型的 Python 对象表示。 下图显示了`ndarray`，数据类型对象(`dtype`)和数组标量类型之间的关系。

![](https://wiki.suncaper.net/download/attachments/183666296/image2022-7-2_15-50-12.png?version=1&modificationDate=1783261997119&api=v2)

NumPy中的ndarray是一个多维数组对象，该对象由两部分组成：

- 实际的数据；
- 描述这些数据的元数据。

大部分的数组操作仅仅修改元数据部分，而不改变底层的实际数据。

NumPy数组一般是同质的（但有一种特殊的数组类型例外，它是异质的），即数组中的所有元素类型必须是一致的。这样有一个好处：如果我们知道数组中的元素均为同一类型，该数组所需的存储空间就很容易确定下来。与Python中一样，NumPy数组的下标也是从0开始的。

`ndarray`类的实例可以通过本教程后面描述的不同的数组创建例程来构造。 基本的`ndarray`是使用 NumPy 中的数组函数创建的，如下所示：

它从任何暴露数组接口的对象，或从返回数组的任何方法创建一个ndarray。


```text
numpy.array(object, dtype = None, copy = True, order = None, subok = False, ndmin = 0)
```


上面的构造器接受以下参数：


| 序号 | 参数及描述 |
| --- | --- |
| 1. | `object` 任何暴露数组接口方法的对象都会返回一个数组或任何(嵌套)序列。 |
| 2. | `dtype` 数组的所需数据类型，可选。 |
| 3. | `copy` 可选，默认为`true`，对象是否被复制。 |
| 4. | `order` `C`(按行)、`F`(按列)或`A`(任意，默认)。 |
| 5. | `subok` 默认情况下，返回的数组被强制为基类数组。 如果为`true`，则返回子类。 |
| 6. | `ndimin` 指定返回数组的最小维数。 |

看看下面的例子来更好地理解。

## 3、动手实践

### 2.1 示例一， 创建一维数组


```text
import numpy as np

a = np.array([1, 2, 3])
print(a)

# [1 2 3]
```


### 2.2 示例二，创建多维数组


```text
# 二维
import numpy as np

a = np.array([[1, 2], [3, 4]])
print(a)
```


### 2.3 示例三


```text
# 最小维度
import numpy as np

a = np.array([1, 2, 3, 4, 5], ndmin=2)
print(a)
```


### 2.3 示例四


```text
# dtype 参数
import numpy as np

a = np.array([1, 2, 3], dtype=complex)
print(a)

# [1.+0.j 2.+0.j 3.+0.j]
```


## 3. 选取数组元素

有时候，我们需要选取数组中的某个特定元素。首先还是创建一个2×2的多维数组


```text
a = np.array([[1, 2], [3, 4]])
a
Out[11]:
array([[1, 2],
       [3, 4]])
```


在创建这个多维数组时，我们给array函数传递的对象是一个嵌套的列表。现在来依次选取该数组中的元素。记住，数组的下标是从0开始的。


```text
a[0, 0]
Out[12]: 1
a[0, 1]
Out[13]: 2
a[1, 0]
Out[14]: 3
a[1, 1]
Out[15]: 4
```


是的，从数组中选取元素就是这么简单。对于数组a，只需要用a[m,n]选取各数组元素，其中m和n为元素下标，对应的位置如下表所示。

![](https://wiki.suncaper.net/download/thumbnails/183666296/image2023-7-5_11-35-51.png?version=1&modificationDate=1783261997111&api=v2)
