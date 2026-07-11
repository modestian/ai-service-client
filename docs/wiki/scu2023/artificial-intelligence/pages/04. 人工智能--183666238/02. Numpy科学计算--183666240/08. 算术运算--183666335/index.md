---
title: "08. 算术运算"
confluence_page_id: 183666335
confluence_url: https://wiki.suncaper.net/pages/viewpage.action?pageId=183666335
version: 1
updated_at: 2026-07-05T14:33:17.764Z
---
算术运算是NumPy速度最引入注目的地方之一。NumPy的向量运算符已达到C++级别，避免了Python的慢循环。

1、**NumPy允许像普通数字一样操作整个数组（加减乘除、整除、幂）：**

![](https://wiki.suncaper.net/download/attachments/183666335/image2023-7-7_23-23-31.png?version=1&modificationDate=1783261997823&api=v2)

和Python中一样，a//b表示div b（整除），x**n表示xⁿ


```text
np.array([1, 2]) + np.array([4, 8])
Out[166]: array([ 5, 10])

np.array([1, 2]) - np.array([4, 8])
Out[167]: array([-3, -6])

np.array([4, 8]) * np.array([2, 5])
Out[169]: array([ 8, 40])

np.array([4, 8]) / np.array([2, 5])
Out[170]: array([2. , 1.6])

np.array([4, 8]) // np.array([2, 5])
Out[171]: array([2, 1], dtype=int32)

np.array([3, 4]) ** np.array([2, 3])
Out[172]: array([ 9, 64], dtype=int32)
```


**2、向量还可以与标量进行类似的运算，方法相同：**

**![](https://wiki.suncaper.net/download/attachments/183666335/image2023-7-7_23-27-0.png?version=1&modificationDate=1783261997809&api=v2)**


```text
np.array([1, 2]) + 3
Out[173]: array([4, 5])

np.array([1, 2]) - 3
Out[174]: array([-2, -1])

np.array([1, 2]) * 3
Out[175]: array([3, 6])

np.array([1, 2]) / 3
Out[176]: array([0.33333333, 0.66666667])

np.array([1, 2]) // 2
Out[178]: array([0, 1], dtype=int32)

np.array([3,4]) ** 2
Out[179]: array([ 9, 16], dtype=int32)
```


**3、大多数的数学函数都有NumPy对应项用于处理向量：**

![](https://wiki.suncaper.net/download/attachments/183666335/image2023-7-7_23-29-16.png?version=1&modificationDate=1783261997802&api=v2)


```text
np.array([2, 3]) ** 2
Out[180]: array([4, 9], dtype=int32)

np.sqrt([4, 9])
Out[181]: array([2., 3.])

np.exp([1, 2])
Out[182]: array([2.71828183, 7.3890561 ])

np.log(np.array([np.e, np.e ** 2]))
Out[184]: array([1., 2.])
```


**4、向量的点积、叉积也有运算符：**

**[https://zhuanlan.zhihu.com/p/359975221](https://zhuanlan.zhihu.com/p/359975221)**

![](https://wiki.suncaper.net/download/attachments/183666335/image2023-7-7_23-32-5.png?version=1&modificationDate=1783261997792&api=v2)

![](https://wiki.suncaper.net/download/attachments/183666335/%E5%BE%AE%E4%BF%A1%E6%88%AA%E5%9B%BE_20240620131441.png?version=1&modificationDate=1783261997833&api=v2)


```text
np.dot(np.array([1, 2]), np.array([3, 4]))
Out[185]: 11

np.cross(np.array([2, 0, 0]), np.array([0, 3, 0]))
Out[186]: array([0, 0, 6])
```
