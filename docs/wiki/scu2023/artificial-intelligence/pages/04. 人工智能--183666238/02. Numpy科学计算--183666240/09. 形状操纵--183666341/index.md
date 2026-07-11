---
title: "09. 形状操纵"
confluence_page_id: 183666341
confluence_url: https://wiki.suncaper.net/pages/viewpage.action?pageId=183666341
version: 1
updated_at: 2026-07-05T14:33:17.892Z
---
## 1、改变数组的形状

一个数组的形状是由每个轴的元素数量决定的：


```text
>>> a = np.floor(10*np.random.random((3,4)))
>>> a
array([[ 2.,  8.,  0.,  6.],
       [ 4.,  5.,  1.,  1.],
       [ 8.,  9.,  3.,  6.]])
>>> a.shape
(3, 4)
```


可以使用各种命令更改数组的形状。请注意，以下三个命令都返回一个修改后的数组，但不会更改原始数组：


```text
>>> a.ravel()  # returns the array, flattened
array([ 2.,  8.,  0.,  6.,  4.,  5.,  1.,  1.,  8.,  9.,  3.,  6.])
>>> a.reshape(6,2)  # returns the array with a modified shape
array([[ 2.,  8.],
       [ 0.,  6.],
       [ 4.,  5.],
       [ 1.,  1.],
       [ 8.,  9.],
       [ 3.,  6.]])
>>> a.T  # returns the array, transposed
array([[ 2.,  4.,  8.],
       [ 8.,  5.,  9.],
       [ 0.,  1.,  3.],
       [ 6.,  1.,  6.]])
>>> a.T.shape
(4, 3)
>>> a.shape
(3, 4)
```


由 ravel() 产生的数组中元素的顺序通常是“C风格”，也就是说，最右边的索引“变化最快”，因此[0,0]之后的元素是[0,1] 。如果将数组重新整形为其他形状，则该数组将被视为“C风格”。NumPy通常创建按此顺序存储的数组，因此 ravel() 通常不需要复制其参数，但如果数组是通过获取另一个数组的切片或使用不常见的选项创建的，则可能需要复制它。还可以使用可选参数指示函数 ravel() 和 reshape()，以使用FORTRAN样式的数组，其中最左边的索引变化最快。

该[`reshape`](https://numpy.org/devdocs/reference/generated/numpy.reshape.html#numpy.reshape)函数返回带有修改形状的参数，而该 [`ndarray.resize`](https://numpy.org/devdocs/reference/generated/numpy.ndarray.resize.html#numpy.ndarray.resize)方法会修改数组本身：


```text
>>> a
array([[ 2.,  8.,  0.,  6.],
       [ 4.,  5.,  1.,  1.],
       [ 8.,  9.,  3.,  6.]])
>>> a.resize((2,6))
>>> a
array([[ 2.,  8.,  0.,  6.,  4.,  5.],
       [ 1.,  1.,  8.,  9.,  3.,  6.]])
```


如果在 reshape 操作中将 size 指定为-1，则会自动计算其他的 size 大小：


```text
>>> a.reshape(3,-1)
array([[ 2.,  8.,  0.,  6.],
       [ 4.,  5.,  1.,  1.],
       [ 8.,  9.,  3.,  6.]])
```


## 2、将不同数组堆叠在一起

几个数组可以沿不同的轴堆叠在一起，例如：

连接矩阵有两个主要函数：

![](https://wiki.suncaper.net/download/attachments/183666341/image2023-7-7_23-44-56.png?version=1&modificationDate=1783261998066&api=v2)

**1) 水平组合**

 我们先从水平组合开始练习。将ndarray对象构成的元组作为参数，传给hstack函数。如下所示：


```text
a = np.arange(1, 13).reshape((3, 4))
a
array([[ 1,  2,  3,  4],
       [ 5,  6,  7,  8],
       [ 9, 10, 11, 12]])

c = np.arange(1, 7).reshape((3, 2))
c
array([[1, 2],
       [3, 4],
       [5, 6]])

np.hstack((a, c))
array([[ 1,  2,  3,  4,  1,  2],
       [ 5,  6,  7,  8,  3,  4],
       [ 9, 10, 11, 12,  5,  6]])

# 我们也可以用concatenate函数来实现同样的效果，如下所示：
np.concatenate((a, c), axis=1)
array([[ 1,  2,  3,  4,  1,  2],
       [ 5,  6,  7,  8,  3,  4],
       [ 9, 10, 11, 12,  5,  6]])
```


![](https://wiki.suncaper.net/download/attachments/183666341/image2023-7-5_15-1-56.png?version=1&modificationDate=1783261998083&api=v2)

**2）垂直组合**

垂直组合同样需要构造一个元组作为参数，只不过这次的函数变成了vstack。如下所示：


```text
b = np.arange(1, 9).reshape((2, 4))
b
>>>array([[1, 2, 3, 4],
       [5, 6, 7, 8]])

np.vstack((a, b))
array([[ 1,  2,  3,  4],
       [ 5,  6,  7,  8],
       [ 9, 10, 11, 12],
       [ 1,  2,  3,  4],
       [ 5,  6,  7,  8]])
```


同样，我们将concatenate函数的axis参数设置为0即可实现同样的效果。这也是axis参数的默认值：


```text
np.concatenate((a, b), axis=0)
array([[ 1,  2,  3,  4],
       [ 5,  6,  7,  8],
       [ 9, 10, 11, 12],
       [ 1,  2,  3,  4],
       [ 5,  6,  7,  8]])
```


![](https://wiki.suncaper.net/download/attachments/183666341/image2023-7-5_15-4-11.png?version=1&modificationDate=1783261998075&api=v2)

**3）深度组合**

将相同的元组作为参数传给dstack函数，即可完成数组的深度组合。所谓深度组合，就是将一系列数组沿着纵轴（深度）方向进行层叠组合。举个例子，有若干张二维平面内的图像点阵数据，我们可以将这些图像数据沿纵轴方向层叠在一起，这就形象地解释了什么是深度组合。

![](https://wiki.suncaper.net/download/attachments/183666341/image2023-7-8_17-20-5.png?version=1&modificationDate=1783261997970&api=v2)


```text
a = np.arange(1, 10).reshape((3, 3))
a
Out[49]:
array([[1, 2, 3],
       [4, 5, 6],
       [7, 8, 9]])

b = np.arange(10, 19).reshape((3, 3))
b
Out[52]:
array([[10, 11, 12],
       [13, 14, 15],
       [16, 17, 18]])
np.dstack((a, b))

np.dstack((a, b))
Out[53]:
array([[[ 1, 10],
        [ 2, 11],
        [ 3, 12]],
       [[ 4, 13],
        [ 5, 14],
        [ 6, 15]],
       [[ 7, 16],
        [ 8, 17],
        [ 9, 18]]])
```


**4）列组合**

column_stack函数对于一维数组将按列方向进行组合，如下所示


```text
ones = np.arange(2)
twos = 2 * ones
ones
Out[45]: array([0, 1])
twos
Out[46]: array([0, 2])
np.column_stack((ones, twos))
Out[47]:
array([[0, 0],
       [1, 2]])
```


而对于二维数组，column_stack与hstack的效果是相同的：


```text
a
Out[48]:
array([[8., 0.],
       [2., 4.]])
b
Out[49]:
array([[0., 0.],
       [4., 9.]])
np.column_stack((a, b))
Out[50]:
array([[8., 0., 0., 0.],
       [2., 4., 4., 9.]])
```


**5） 行组合**

当然，NumPy中也有按行方向进行组合的函数，它就是row_stack。对于两
个一维数组，将直接层叠起来组合成一个二维数组


```text
np.row_stack((a, b))
Out[51]:
array([[8., 0.],
       [2., 4.],
       [0., 0.],
       [4., 9.]])
```


对于二维数组，row_stack与vstack的效果是相同的：


```text
np.row_stack((a, b))
Out[52]:
array([[8., 0.],
       [2., 4.],
       [0., 0.],
       [4., 9.]])
```


6）混合堆叠

hstack、vstack这两个函数只堆叠矩阵或只堆叠向量时，都可以正常工作。但是当涉及一维数组与矩阵之间的混合堆叠时，vstack可以正常工作：hstack会出现尺寸不匹配错误。

因为如上所述，一维数组被解释为行向量，而不是列向量。解决方法是将其转换为列向量，或者使用column_stack自动执行：

![](https://wiki.suncaper.net/download/attachments/183666341/image2023-7-7_23-46-47.png?version=1&modificationDate=1783261998054&api=v2)


```text
a = np.arange(1, 13).reshape(3, 4)
a
Out[56]:
array([[ 1,  2,  3,  4],
       [ 5,  6,  7,  8],
       [ 9, 10, 11, 12]])
c = np.array([1, 3, 3])

np.hstack((a, c[:, None]))
Out[61]:
array([[ 1,  2,  3,  4,  1],
       [ 5,  6,  7,  8,  3],
       [ 9, 10, 11, 12,  3]])
```


## 3. 将一个数组拆分成几个较小的数组

堆叠的逆向操作是分裂：

![](https://wiki.suncaper.net/download/attachments/183666341/image2023-7-7_23-47-11.png?version=1&modificationDate=1783261998044&api=v2)

1) 水平分割

下面的代码将把数组沿着水平方向分割为3个相同大小的子数组：


```text
a = np.arange(9).reshape(3, 3)
a
Out[55]:
array([[0, 1, 2],
       [3, 4, 5],
       [6, 7, 8]])

np.hsplit(a, 3)
Out[56]:
[array([[0],
        [3],
        [6]]),
 array([[1],
        [4],
        [7]]),
 array([[2],
        [5],
        [8]])]
```


对同样的数组，调用split函数并在参数中指定参数axis=1，对比一下结果：


```text
np.split(a, 3, axis=1)
Out[57]:
[array([[0],
        [3],
        [6]]),
 array([[1],
        [4],
        [7]]),
 array([[2],
        [5],
        [8]])]
```


2）垂直分割


```text
np.vsplit(a, 3)
Out[58]: [array([[0, 1, 2]]), array([[3, 4, 5]]), array([[6, 7, 8]])]
```


同样，调用split函数并在参数中指定参数axis=0，也可以得到同样的结果：


```text
np.split(a, 3, axis = 0)
Out[59]: [array([[0, 1, 2]]), array([[3, 4, 5]]), array([[6, 7, 8]])]
```


3）深度分割

不出所料，dsplit函数将按深度方向分割数组。我们先创建一个三维数组：


```text
c = np.arange(27).reshape(3, 3, 3)
c
Out[61]:
array([[[ 0,  1,  2],
        [ 3,  4,  5],
        [ 6,  7,  8]],
       [[ 9, 10, 11],
        [12, 13, 14],
        [15, 16, 17]],
       [[18, 19, 20],
        [21, 22, 23],
        [24, 25, 26]]])
np.dsplit(c, 3)
Out[62]:
[array([[[ 0],
         [ 3],
         [ 6]],

        [[ 9],
         [12],
         [15]],

        [[18],
         [21],
         [24]]]),
 array([[[ 1],
         [ 4],
         [ 7]],

        [[10],
         [13],
         [16]],

        [[19],
         [22],
         [25]]]),
 array([[[ 2],
         [ 5],
         [ 8]],

        [[11],
         [14],
         [17]],

        [[20],
         [23],
         [26]]])]
```


## 4. 矩阵复制

矩阵可以通过两种方式完成复制：**tile**类似于复制粘贴，**repeat**类似于分页打印。

![](https://wiki.suncaper.net/download/attachments/183666341/image2023-7-7_23-48-18.png?version=1&modificationDate=1783261998036&api=v2)


```text
a = np.arange(1, 5).reshape(2, 2)
a
Out[65]:
array([[1, 2],
       [3, 4]])
np.tile(a, (2, 3))
Out[66]:
array([[1, 2, 1, 2, 1, 2],
       [3, 4, 3, 4, 3, 4],
       [1, 2, 1, 2, 1, 2],
       [3, 4, 3, 4, 3, 4]])

a.repeat(3, axis = 1)
Out[67]:
array([[1, 1, 1, 2, 2, 2],
       [3, 3, 3, 4, 4, 4]])
```


## 5. 矩阵删除和插入

特定的列和行可以用**delete**进行删除：

![](https://wiki.suncaper.net/download/attachments/183666341/image2023-7-7_23-48-40.png?version=1&modificationDate=1783261998022&api=v2)


```text
a = np.arange(1, 16).reshape(3, 5)
a
Out[69]:
array([[ 1,  2,  3,  4,  5],
       [ 6,  7,  8,  9, 10],
       [11, 12, 13, 14, 15]])

np.delete(a, [1, 3], axis=1)
Out[70]:
array([[ 1,  3,  5],
       [ 6,  8, 10],
       [11, 13, 15]])

np.delete(a, np.s_[1:-1], axis=1)
Out[71]:
array([[ 1,  5],
       [ 6, 10],
       [11, 15]])
```


逆运算为插入：

![](https://wiki.suncaper.net/download/attachments/183666341/image2023-7-7_23-49-13.png?version=1&modificationDate=1783261998008&api=v2)


```text
h = np.array([[1, 3, 5], [6, 8, 10], [11, 13, 15]])
h
Out[74]:
array([[ 1,  3,  5],
       [ 6,  8, 10],
       [11, 13, 15]])

np.insert(h, [1, 2], 0, axis=1)
Out[75]:
array([[ 1,  0,  3,  0,  5],
       [ 6,  0,  8,  0, 10],
       [11,  0, 13,  0, 15]])

u = np.array([[1, 5], [6, 10], [11, 15]])
u
Out[77]:
array([[ 1,  5],
       [ 6, 10],
       [11, 15]])
w = np.array([[2,3,4], [7,8,9], [12,13,14]])
w
Out[79]:
array([[ 2,  3,  4],
       [ 7,  8,  9],
       [12, 13, 14]])
np.insert(u, [1], w, axis=1)
Out[80]:
array([[ 1,  2,  3,  4,  5],
       [ 6,  7,  8,  9, 10],
       [11, 12, 13, 14, 15]])

v = np.array([[1,2,3,4,5], [11,12,13,14,15]])
np.insert(v, 1, 7, axis=0)
Out[82]:
array([[ 1,  2,  3,  4,  5],
       [ 7,  7,  7,  7,  7],
       [11, 12, 13, 14, 15]])
```


append就像hstack一样，该函数无法自动转置一维数组，因此再次需要对向量进行转置或添加长度，或者使用column_stack代替：

![](https://wiki.suncaper.net/download/attachments/183666341/image2023-7-7_23-49-45.png?version=1&modificationDate=1783261997994&api=v2)


```text
a = np.arange(1, 16).reshape(3, 5)
a
Out[84]:
array([[ 1,  2,  3,  4,  5],
       [ 6,  7,  8,  9, 10],
       [11, 12, 13, 14, 15]])
np.append(a, np.zeros(3, 2), axis=1)

np.append(a, np.zeros((3, 2)), axis=1)
Out[87]:
array([[ 1.,  2.,  3.,  4.,  5.,  0.,  0.],
       [ 6.,  7.,  8.,  9., 10.,  0.,  0.],
       [11., 12., 13., 14., 15.,  0.,  0.]])

np.append(a, np.ones(3).reshape((3, 1)), axis=1)
Out[95]:
array([[ 1.,  2.,  3.,  4.,  5.,  1.],
       [ 6.,  7.,  8.,  9., 10.,  1.],
       [11., 12., 13., 14., 15.,  1.]])

np.append(a, np.ones(5).reshape((1, 5)), axis=0)
Out[94]:
array([[ 1.,  2.,  3.,  4.,  5.],
       [ 6.,  7.,  8.,  9., 10.],
       [11., 12., 13., 14., 15.],
       [ 1.,  1.,  1.,  1.,  1.]])
```


实际上，如果我们需要做的就是向数组的边界添加常量值，那么**pad**函数就足够了：

![](https://wiki.suncaper.net/download/attachments/183666341/image2023-7-7_23-50-6.png?version=1&modificationDate=1783261997983&api=v2)


```text
a = np.arange(1, 16).reshape((3, 5))
a
Out[97]:
array([[ 1,  2,  3,  4,  5],
       [ 6,  7,  8,  9, 10],
       [11, 12, 13, 14, 15]])
np.pad(a, ((0, 0), (0, 2)))
Out[98]:
array([[ 1,  2,  3,  4,  5,  0,  0],
       [ 6,  7,  8,  9, 10,  0,  0],
       [11, 12, 13, 14, 15,  0,  0]])

np.pad(a, ((0, 1), (0,0)), constant_values=1)
Out[99]:
array([[ 1,  2,  3,  4,  5],
       [ 6,  7,  8,  9, 10],
       [11, 12, 13, 14, 15],
       [ 1,  1,  1,  1,  1]])

np.pad(a, 1)
Out[100]:
array([[ 0,  0,  0,  0,  0,  0,  0],
       [ 0,  1,  2,  3,  4,  5,  0],
       [ 0,  6,  7,  8,  9, 10,  0],
       [ 0, 11, 12, 13, 14, 15,  0],
       [ 0,  0,  0,  0,  0,  0,  0]])
```
