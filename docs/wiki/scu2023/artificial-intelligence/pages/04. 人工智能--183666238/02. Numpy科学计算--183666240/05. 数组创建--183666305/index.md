---
title: "05. 数组创建"
confluence_page_id: 183666305
confluence_url: https://wiki.suncaper.net/pages/viewpage.action?pageId=183666305
version: 1
updated_at: 2026-07-05T14:33:17.238Z
---
有几种方法可以创建数组。

## 1.从列表创建

例如，你可以使用array函数从常规Python列表或元组中创建数组。得到的数组的类型是从Python列表中元素的类型推导出来的。

![](https://wiki.suncaper.net/download/attachments/183666305/image2023-7-6_17-35-8.png?version=1&modificationDate=1783261997331&api=v2)


```text
>>> import numpy as np
>>> a = np.array([2,3,4])
>>> a
array([2, 3, 4])
>>> a.dtype
dtype('int64')
>>> b = np.array([1.2, 3.5, 5.1])
>>> b.dtype
dtype('float64')
```


一个常见的错误，就是调用`array`的时候传入多个数字参数，而不是提供单个数字的列表类型作为参数。


```text
>>> a = np.array(1,2,3,4)    # WRONG
>>> a = np.array([1,2,3,4])  # RIGHT
```


`array`还可以将元组的序列转换成二维数组，将序列的序列的序列转换成三维数组，等等。


```text
>>> b = np.array([(1.5,2,3), (4,5,6)])
>>> b
array([[ 1.5,  2. ,  3. ],
       [ 4. ,  5. ,  6. ]])
```


也可以在创建时显式指定数组的类型：


```text
>>> c = np.array( [ [1,2], [3,4] ], dtype=complex )
>>> c
array([[ 1.+0.j,  2.+0.j],
       [ 3.+0.j,  4.+0.j]])
```


通常，数组的元素最初是未知的，但它的大小是已知的。因此，NumPy提供了几个函数来创建具有初始占位符内容的数组。这就减少了数组增长的必要，因为数组增长的操作花费很大。

## 2. 创建的常用函数

1）函数**`zeros`**创建一个由0组成的数组

![](https://wiki.suncaper.net/download/attachments/183666305/image2023-7-6_17-38-14.png?version=1&modificationDate=1783261997323&api=v2)

2）函数 **`ones`**创建一个完整的数组

![](https://wiki.suncaper.net/download/attachments/183666305/image2023-7-6_17-39-29.png?version=1&modificationDate=1783261997311&api=v2)

3）函数**`empty` **创建一个数组，其初始内容是随机的，取决于内存的状态。默认情况下，创建的数组的dtype是 `float64` 类型的。

![](https://wiki.suncaper.net/download/attachments/183666305/image2023-7-6_17-39-59.png?version=1&modificationDate=1783261997300&api=v2)


```text
>>> np.zeros( (3,4) )
array([[ 0.,  0.,  0.,  0.],
       [ 0.,  0.,  0.,  0.],
       [ 0.,  0.,  0.,  0.]])
>>> np.ones( (2,3,4), dtype=np.int16 )                # dtype can also be specified
array([[[ 1, 1, 1, 1],
        [ 1, 1, 1, 1],
        [ 1, 1, 1, 1]],
       [[ 1, 1, 1, 1],
        [ 1, 1, 1, 1],
        [ 1, 1, 1, 1]]], dtype=int16)
>>> np.empty( (2,3) )                                 # uninitialized, output may vary
array([[  3.73603959e-262,   6.02658058e-154,   6.55490914e-260],
       [  5.30498948e-313,   3.14673309e-307,   1.00000000e+000]])
```


4）`**arange函数**。`为了创建数字组成的数组，NumPy提供了一个类似于`range`的函数，该函数返回数组而不是列表。

```text
def arange(start, stop, step=..., dtype=..., *, like=...)
```

![](https://wiki.suncaper.net/download/attachments/183666305/image2023-7-6_17-40-25.png?version=1&modificationDate=1783261997290&api=v2)


```text
>>> np.arange( 10, 30, 5 )
array([10, 15, 20, 25])
>>> np.arange( 0, 2, 0.3 )                 # it accepts float arguments
array([ 0. ,  0.3,  0.6,  0.9,  1.2,  1.5,  1.8])
```


5）**`linspace函数。`**当`arange`与浮点参数一起使用时，由于有限的浮点精度，通常不可能预测所获得的元素的数量。出于这个原因，通常最好使用`linspace`函数来接收我们想要的元素数量的函数，而不是步长（step）：

![](https://wiki.suncaper.net/download/attachments/183666305/image2023-7-6_17-40-44.png?version=1&modificationDate=1783261997281&api=v2)


```text
>>> from numpy import pi
>>> np.linspace( 0, 2, 9 )                 # 9 numbers from 0 to 2
array([ 0.  ,  0.25,  0.5 ,  0.75,  1.  ,  1.25,  1.5 ,  1.75,  2.  ])
>>> x = np.linspace( 0, 2*pi, 100 )        # useful to evaluate function at lots of points
>>> f = np.sin(x)
```


6）**随机数。**出于测试目的，通常需要生成随机数组，NumPy提供随机整数、均匀分布、正态分布等几种随机数形式：

![](https://wiki.suncaper.net/download/attachments/183666305/image2023-7-6_17-41-59.png?version=1&modificationDate=1783261997273&api=v2)

np.random.uniform()作用于从一个[均匀分布](https://so.csdn.net/so/search?q=%E5%9D%87%E5%8C%80%E5%88%86%E5%B8%83&spm=1001.2101.3001.7020)的区域中随机采样。

np.random.uniform(low, high ,size)


其形成的均匀分布区域为[low, high)
1.low：采样区域的下界，float类型或者int类型或者数组类型或者迭代类型，默认值为0
2.high：采样区域的上界，float类型或者int类型或者数组类型或者迭代类型，默认值为1
3.size：输出样本的数目(int类型或者tuple类型或者迭代类型)
4.返回对象：ndarray类型，形状和size中的数值一样


```text
np.random.randint(0, 10, 3)
Out[133]: array([0, 7, 5])

np.random.rand(3)
Out[134]: array([0.32536613, 0.52677064, 0.0429604 ])

np.random.uniform(1, 10, 3)
Out[135]: array([1.68986512, 7.16093058, 2.02806872])
```
