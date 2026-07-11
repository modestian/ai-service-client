---
title: "练习-Numpy100题（无答案）"
confluence_page_id: 183666413
confluence_url: https://wiki.suncaper.net/pages/viewpage.action?pageId=183666413
version: 1
updated_at: 2026-07-05T14:33:19.464Z
---
Numpy练习的目标仅作为学习numpy的参考，并让你脱离基础性的NumPy使用。这些问题有4个级别的难度，其中L1是最容易的，L4是最难的。

如果你想快速进阶你的numpy知识，那么[numpy基础知识](https://www.machinelearningplus.com/numpy-tutorial-part1-array-python-examples)和[高级numpy教程](https://www.machinelearningplus.com/numpy-tutorial-python-part2)可能就是你要寻找的内容。

## NumPy数据分析问答

### [#](https://www.numpy.org.cn/article/advanced/numpy_exercises_for_data_analysis.html#_1%E3%80%81%E5%AF%BC%E5%85%A5numpy%E4%BD%9C%E4%B8%BAnp%EF%BC%8C%E5%B9%B6%E6%9F%A5%E7%9C%8B%E7%89%88%E6%9C%AC)1、导入numpy作为np，并查看版本

**难度等级：**L1 **问题：**将numpy导入为 `np` 并打印版本号。 **答案：**

```text
import numpy as np
print(np.__version__)
# > 1.13.3

```

你必须将numpy导入np，才能使本练习中的其余代码正常工作。

### [#](https://www.numpy.org.cn/article/advanced/numpy_exercises_for_data_analysis.html#_2%E3%80%81%E5%A6%82%E4%BD%95%E5%88%9B%E5%BB%BA%E4%B8%80%E7%BB%B4%E6%95%B0%E7%BB%84%EF%BC%9F)2、如何创建一维数组？

**难度等级：**L1 **问题：**创建从0到9的一维数字数组

**期望输出：**

```text
# > array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])

```

### [#](https://www.numpy.org.cn/article/advanced/numpy_exercises_for_data_analysis.html#_3-%E5%A6%82%E4%BD%95%E5%88%9B%E5%BB%BA%E4%B8%80%E4%B8%AA%E5%B8%83%E5%B0%94%E6%95%B0%E7%BB%84%EF%BC%9F)3. 如何创建一个布尔数组？

**难度等级：**L1

**问题：**创建一个numpy 3X3数组元素值全为True（真）的数组

**答案：**

```text

# > array([[ True,  True,  True],
# >        [ True,  True,  True],
# >        [ True,  True,  True]], dtype=bool)


```

### [#](https://www.numpy.org.cn/article/advanced/numpy_exercises_for_data_analysis.html#_4-%E5%A6%82%E4%BD%95%E4%BB%8E%E4%B8%80%E7%BB%B4%E6%95%B0%E7%BB%84%E4%B8%AD%E6%8F%90%E5%8F%96%E6%BB%A1%E8%B6%B3%E6%8C%87%E5%AE%9A%E6%9D%A1%E4%BB%B6%E7%9A%84%E5%85%83%E7%B4%A0%EF%BC%9F)4. 如何从一维数组中提取满足指定条件的元素？

**难度等级：**L1

**问题：**从 arr 中提取所有的奇数

**给定：**

```text
arr = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])

```

**期望的输出：**

```text
# > array([1, 3, 5, 7, 9])

```

### [#](https://www.numpy.org.cn/article/advanced/numpy_exercises_for_data_analysis.html#_5-%E5%A6%82%E4%BD%95%E7%94%A8numpy%E6%95%B0%E7%BB%84%E4%B8%AD%E7%9A%84%E5%8F%A6%E4%B8%80%E4%B8%AA%E5%80%BC%E6%9B%BF%E6%8D%A2%E6%BB%A1%E8%B6%B3%E6%9D%A1%E4%BB%B6%E7%9A%84%E5%85%83%E7%B4%A0%E9%A1%B9%EF%BC%9F)5. 如何用numpy数组中的另一个值替换满足条件的元素项？

**难度等级：**L1

**问题：**将arr中的所有奇数替换为-1。

**给定：**

```text
arr = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])

```

**期望的输出：**

```text
# >  array([ 0, -1,  2, -1,  4, -1,  6, -1,  8, -1])

```

### [#](https://www.numpy.org.cn/article/advanced/numpy_exercises_for_data_analysis.html#_6-%E5%A6%82%E4%BD%95%E5%9C%A8%E4%B8%8D%E5%BD%B1%E5%93%8D%E5%8E%9F%E5%A7%8B%E6%95%B0%E7%BB%84%E7%9A%84%E6%83%85%E5%86%B5%E4%B8%8B%E6%9B%BF%E6%8D%A2%E6%BB%A1%E8%B6%B3%E6%9D%A1%E4%BB%B6%E7%9A%84%E5%85%83%E7%B4%A0%E9%A1%B9%EF%BC%9F)6. 如何在不影响原始数组的情况下替换满足条件的元素项？

**难度等级：**L2

**问题：**将arr中的所有奇数替换为-1，而不改变arr。

**给定：**

```text
arr = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])

```

**期望的输出：**

```text
out
# >  array([ 0, -1,  2, -1,  4, -1,  6, -1,  8, -1])
arr
# >  array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])

```

### [#](https://www.numpy.org.cn/article/advanced/numpy_exercises_for_data_analysis.html#_7-%E5%A6%82%E4%BD%95%E6%94%B9%E5%8F%98%E6%95%B0%E7%BB%84%E7%9A%84%E5%BD%A2%E7%8A%B6%EF%BC%9F)7. 如何改变数组的形状？

**难度等级：**L1

**问题：**将一维数组转换为2行的2维数组

**给定：**

```text
np.arange(10)

# > array([ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9])

```

**期望的输出：**

```text
# > array([[0, 1, 2, 3, 4],
# >        [5, 6, 7, 8, 9]])

```

### [#](https://www.numpy.org.cn/article/advanced/numpy_exercises_for_data_analysis.html#_8-%E5%A6%82%E4%BD%95%E5%9E%82%E7%9B%B4%E5%8F%A0%E5%8A%A0%E4%B8%A4%E4%B8%AA%E6%95%B0%E7%BB%84%EF%BC%9F)8. 如何垂直叠加两个数组？

**难度等级：**L2

**问题：**垂直堆叠数组a和数组b

**给定：**

```text
a = np.arange(10).reshape(2,-1)
b = np.repeat(1, 10).reshape(2,-1)

```

**期望的输出：**

```text
# > array([[0, 1, 2, 3, 4],
# >        [5, 6, 7, 8, 9],
# >        [1, 1, 1, 1, 1],
# >        [1, 1, 1, 1, 1]])

```

### [#](https://www.numpy.org.cn/article/advanced/numpy_exercises_for_data_analysis.html#_9-%E5%A6%82%E4%BD%95%E6%B0%B4%E5%B9%B3%E5%8F%A0%E5%8A%A0%E4%B8%A4%E4%B8%AA%E6%95%B0%E7%BB%84%EF%BC%9F)9. 如何水平叠加两个数组？

**难度等级：**L2

**问题：**将数组a和数组b水平堆叠。

**给定：**

```text
a = np.arange(10).reshape(2,-1)

b = np.repeat(1, 10).reshape(2,-1)

```

**期望的输出：**

```text
# > array([[0, 1, 2, 3, 4, 1, 1, 1, 1, 1],
# >        [5, 6, 7, 8, 9, 1, 1, 1, 1, 1]])

```

### [#](https://www.numpy.org.cn/article/advanced/numpy_exercises_for_data_analysis.html#_10-%E5%A6%82%E4%BD%95%E5%9C%A8%E6%97%A0%E7%A1%AC%E7%BC%96%E7%A0%81%E7%9A%84%E6%83%85%E5%86%B5%E4%B8%8B%E7%94%9F%E6%88%90numpy%E4%B8%AD%E7%9A%84%E8%87%AA%E5%AE%9A%E4%B9%89%E5%BA%8F%E5%88%97%EF%BC%9F)10. 如何在无硬编码的情况下生成numpy中的自定义序列？

**难度等级：**L2

**问题：**创建以下模式而不使用硬编码。只使用numpy函数和下面的输入数组a。

**给定：**

```text
a = np.array([1,2,3])`

```

**期望的输出：**

```text
# > array([1, 1, 1, 2, 2, 2, 3, 3, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3])

```

### [#](https://www.numpy.org.cn/article/advanced/numpy_exercises_for_data_analysis.html#_11-%E5%A6%82%E4%BD%95%E8%8E%B7%E5%8F%96%E4%B8%A4%E4%B8%AAnumpy%E6%95%B0%E7%BB%84%E4%B9%8B%E9%97%B4%E7%9A%84%E5%85%AC%E5%85%B1%E9%A1%B9%EF%BC%9F)11. 如何获取两个numpy数组之间的公共项？

**难度等级：**L2

**问题：**获取数组a和数组b之间的公共项。

**给定：**

```text
a = np.array([1,2,3,2,3,4,3,4,5,6])
b = np.array([7,2,10,2,7,4,9,4,9,8])

```

**期望的输出：**

```text
array([2, 4])

```

### [#](https://www.numpy.org.cn/article/advanced/numpy_exercises_for_data_analysis.html#_12-%E5%A6%82%E4%BD%95%E4%BB%8E%E4%B8%80%E4%B8%AA%E6%95%B0%E7%BB%84%E4%B8%AD%E5%88%A0%E9%99%A4%E5%AD%98%E5%9C%A8%E4%BA%8E%E5%8F%A6%E4%B8%80%E4%B8%AA%E6%95%B0%E7%BB%84%E4%B8%AD%E7%9A%84%E9%A1%B9%EF%BC%9F)12. 如何从一个数组中删除存在于另一个数组中的项？

**难度等级：**L2

**问题：**从数组a中删除数组b中的所有项。

**给定：**

```text
a = np.array([1,2,3,4,5])
b = np.array([5,6,7,8,9])

```

**期望的输出：**

```text
array([1,2,3,4])

```

### [#](https://www.numpy.org.cn/article/advanced/numpy_exercises_for_data_analysis.html#_13-%E5%A6%82%E4%BD%95%E5%BE%97%E5%88%B0%E4%B8%A4%E4%B8%AA%E6%95%B0%E7%BB%84%E5%85%83%E7%B4%A0%E5%8C%B9%E9%85%8D%E7%9A%84%E4%BD%8D%E7%BD%AE%EF%BC%9F)13. 如何得到两个数组元素匹配的位置？

**难度等级：**L2

**问题：**获取a和b元素匹配的位置。

**给定：**

```text
a = np.array([1,2,3,2,3,4,3,4,5,6])
b = np.array([7,2,10,2,7,4,9,4,9,8])

```

**期望的输出：**

```text
# > (array([1, 3, 5, 7]),)

```

### [#](https://www.numpy.org.cn/article/advanced/numpy_exercises_for_data_analysis.html#_14-%E5%A6%82%E4%BD%95%E4%BB%8Enumpy%E6%95%B0%E7%BB%84%E4%B8%AD%E6%8F%90%E5%8F%96%E7%BB%99%E5%AE%9A%E8%8C%83%E5%9B%B4%E5%86%85%E7%9A%84%E6%89%80%E6%9C%89%E6%95%B0%E5%AD%97%EF%BC%9F)14. 如何从numpy数组中提取给定范围内的所有数字？

**难度等级：**L2

**问题：**获取5到10之间的所有项目。

**给定：**

```text
a = np.array([2, 6, 1, 9, 10, 3, 27])

```

**期望的输出：**

```text
(array([6, 9, 10]),)

```

### [#](https://www.numpy.org.cn/article/advanced/numpy_exercises_for_data_analysis.html#_15-%E5%A6%82%E4%BD%95%E5%88%9B%E5%BB%BA%E4%B8%80%E4%B8%AApython%E5%87%BD%E6%95%B0%E6%9D%A5%E5%A4%84%E7%90%86scalars%E5%B9%B6%E5%9C%A8numpy%E6%95%B0%E7%BB%84%E4%B8%8A%E5%B7%A5%E4%BD%9C%EF%BC%9F)15. 如何创建一个python函数来处理scalars并在numpy数组上工作？

**难度等级：**L2

**问题：**转换适用于两个标量的函数maxx，以处理两个数组。

**给定：**

```text
def maxx(x, y):
    """Get the maximum of two items"""
    if x >= y:
        return x
    else:
        return y

maxx(1, 5)
# > 5

```

**期望的输出：**

```text
a = np.array([5, 7, 9, 8, 6, 4, 5])
b = np.array([6, 3, 4, 8, 9, 7, 1])
pair_max(a, b)
# > array([ 6.,  7.,  9.,  8.,  9.,  7.,  5.])

```

### [#](https://www.numpy.org.cn/article/advanced/numpy_exercises_for_data_analysis.html#_16-%E5%A6%82%E4%BD%95%E4%BA%A4%E6%8D%A2%E4%BA%8C%E7%BB%B4numpy%E6%95%B0%E7%BB%84%E4%B8%AD%E7%9A%84%E4%B8%A4%E5%88%97%EF%BC%9F)16. 如何交换二维numpy数组中的两列？

**难度等级：**L2

**问题：**在数组arr中交换列1和2。

**给定：**

```text
arr = np.arange(9).reshape(3,3)
arr

```

### [#](https://www.numpy.org.cn/article/advanced/numpy_exercises_for_data_analysis.html#_17-%E5%A6%82%E4%BD%95%E4%BA%A4%E6%8D%A2%E4%BA%8C%E7%BB%B4numpy%E6%95%B0%E7%BB%84%E4%B8%AD%E7%9A%84%E4%B8%A4%E8%A1%8C%EF%BC%9F)17. 如何交换二维numpy数组中的两行？

**难度等级：**L2

**问题：**交换数组arr中的第1和第2行：

**给定：**

```text
arr = np.arange(9).reshape(3,3)
arr

```

### [#](https://www.numpy.org.cn/article/advanced/numpy_exercises_for_data_analysis.html#_18-%E5%A6%82%E4%BD%95%E5%8F%8D%E8%BD%AC%E4%BA%8C%E7%BB%B4%E6%95%B0%E7%BB%84%E7%9A%84%E8%A1%8C%EF%BC%9F)18. 如何反转二维数组的行？

**难度等级：**L2

**问题：**反转二维数组arr的行。

**给定：**

```text
# Input
arr = np.arange(9).reshape(3,3)

```

### [#](https://www.numpy.org.cn/article/advanced/numpy_exercises_for_data_analysis.html#_19-%E5%A6%82%E4%BD%95%E5%8F%8D%E8%BD%AC%E4%BA%8C%E7%BB%B4%E6%95%B0%E7%BB%84%E7%9A%84%E5%88%97%EF%BC%9F)19. 如何反转二维数组的列？

**难度等级：**L2

**问题：**反转二维数组arr的列。

**给定：**

```text
# Input
arr = np.arange(9).reshape(3,3)

```

### [#](https://www.numpy.org.cn/article/advanced/numpy_exercises_for_data_analysis.html#_20-%E5%A6%82%E4%BD%95%E5%88%9B%E5%BB%BA%E5%8C%85%E5%90%AB5%E5%88%B010%E4%B9%8B%E9%97%B4%E9%9A%8F%E6%9C%BA%E6%B5%AE%E5%8A%A8%E7%9A%84%E4%BA%8C%E7%BB%B4%E6%95%B0%E7%BB%84%EF%BC%9F)20. 如何创建包含5到10之间随机浮动的二维数组？

**难度等级：**L2

**问题：**创建一个形状为5x3的二维数组，以包含5到10之间的随机十进制数。` `

### [#](https://www.numpy.org.cn/article/advanced/numpy_exercises_for_data_analysis.html#_21-%E5%A6%82%E4%BD%95%E5%9C%A8numpy%E6%95%B0%E7%BB%84%E4%B8%AD%E5%8F%AA%E6%89%93%E5%8D%B0%E5%B0%8F%E6%95%B0%E7%82%B9%E5%90%8E%E4%B8%89%E4%BD%8D%EF%BC%9F)21. 如何在numpy数组中只打印小数点后三位？

**难度等级：**L1

**问题：**只打印或显示numpy数组rand_arr的小数点后3位。

**给定：**

```text
rand_arr = np.random.random((5,3))

```

### [#](https://www.numpy.org.cn/article/advanced/numpy_exercises_for_data_analysis.html#_22-%E5%A6%82%E4%BD%95%E9%80%9A%E8%BF%87e%E5%BC%8F%E7%A7%91%E5%AD%A6%E8%AE%B0%E6%95%B0%E6%B3%95%EF%BC%88%E5%A6%821e10%EF%BC%89%E6%9D%A5%E6%89%93%E5%8D%B0%E4%B8%80%E4%B8%AAnumpy%E6%95%B0%E7%BB%84%EF%BC%9F)22. 如何通过e式科学记数法（如1e10）来打印一个numpy数组？

**难度等级：**L1

**问题：**通过e式科学记数法来打印rand_arr（如1e10）

**给定：**

```text
# Create the random array
np.random.seed(100)
rand_arr = np.random.random([3,3])/1e3
rand_arr

# > array([[  5.434049e-04,   2.783694e-04,   4.245176e-04],
# >        [  8.447761e-04,   4.718856e-06,   1.215691e-04],
# >        [  6.707491e-04,   8.258528e-04,   1.367066e-04]])

```

**期望的输出：**

```text
# > array([[ 0.000543,  0.000278,  0.000425],
# >        [ 0.000845,  0.000005,  0.000122],
# >        [ 0.000671,  0.000826,  0.000137]])

```

### [#](https://www.numpy.org.cn/article/advanced/numpy_exercises_for_data_analysis.html#_23-%E5%A6%82%E4%BD%95%E9%99%90%E5%88%B6numpy%E6%95%B0%E7%BB%84%E8%BE%93%E5%87%BA%E4%B8%AD%E6%89%93%E5%8D%B0%E7%9A%84%E9%A1%B9%E7%9B%AE%E6%95%B0%EF%BC%9F)23. 如何限制numpy数组输出中打印的项目数？

**难度等级：**L1

**问题：**将numpy数组a中打印的项数限制为最多6个元素。

**给定：**

```text
a = np.arange(15)
# > array([ 0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14])

```

**期望的输出：**

```text
# > array([ 0,  1,  2, ..., 12, 13, 14])

```

### [#](https://www.numpy.org.cn/article/advanced/numpy_exercises_for_data_analysis.html#_24-%E5%A6%82%E4%BD%95%E6%89%93%E5%8D%B0%E5%AE%8C%E6%95%B4%E7%9A%84numpy%E6%95%B0%E7%BB%84%E8%80%8C%E4%B8%8D%E6%88%AA%E6%96%AD)24. 如何打印完整的numpy数组而不截断

**难度等级：**L1

**问题：**打印完整的numpy数组a而不截断。

**给定：**

```text
np.set_printoptions(threshold=6)
a = np.arange(15)
a
# > array([ 0,  1,  2, ..., 12, 13, 14])

```

**期望的输出：**

```text
a
# > array([ 0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14])

```

### [#](https://www.numpy.org.cn/article/advanced/numpy_exercises_for_data_analysis.html#_25-%E5%A6%82%E4%BD%95%E5%AF%BC%E5%85%A5%E6%95%B0%E5%AD%97%E5%92%8C%E6%96%87%E6%9C%AC%E7%9A%84%E6%95%B0%E6%8D%AE%E9%9B%86%E4%BF%9D%E6%8C%81%E6%96%87%E6%9C%AC%E5%9C%A8numpy%E6%95%B0%E7%BB%84%E4%B8%AD%E5%AE%8C%E5%A5%BD%E6%97%A0%E6%8D%9F%EF%BC%9F)25. 如何导入数字和文本的数据集保持文本在numpy数组中完好无损？

**难度等级：**L2

**问题：**导入鸢尾属植物数据集，保持文本不变。

**答案：**

```text
# Solution
url = 'https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data'
iris = np.genfromtxt(url, delimiter=',', dtype='object')
names = ('sepallength', 'sepalwidth', 'petallength', 'petalwidth', 'species')

# Print the first 3 rows
iris[:3]
# > array([[b'5.1', b'3.5', b'1.4', b'0.2', b'Iris-setosa'],
# >        [b'4.9', b'3.0', b'1.4', b'0.2', b'Iris-setosa'],
# >        [b'4.7', b'3.2', b'1.3', b'0.2', b'Iris-setosa']], dtype=object)

```

### [#](https://www.numpy.org.cn/article/advanced/numpy_exercises_for_data_analysis.html#_26-%E5%A6%82%E4%BD%95%E4%BB%8E1%E7%BB%B4%E5%85%83%E7%BB%84%E6%95%B0%E7%BB%84%E4%B8%AD%E6%8F%90%E5%8F%96%E7%89%B9%E5%AE%9A%E5%88%97%EF%BC%9F)26. 如何从1维元组数组中提取特定列？

**难度等级：**L2

**问题：**从前面问题中导入的一维鸢尾属植物数据集中提取文本列的物种。

**给定：**

```text
url = 'https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data'
iris_1d = np.genfromtxt(url, delimiter=',', dtype=None)


```

### [#](https://www.numpy.org.cn/article/advanced/numpy_exercises_for_data_analysis.html#_27-%E5%A6%82%E4%BD%95%E5%B0%861%E7%BB%B4%E5%85%83%E7%BB%84%E6%95%B0%E7%BB%84%E8%BD%AC%E6%8D%A2%E4%B8%BA2%E7%BB%B4numpy%E6%95%B0%E7%BB%84%EF%BC%9F)27. 如何将1维元组数组转换为2维numpy数组？

**难度等级：**L2

**问题：**通过省略鸢尾属植物数据集种类的文本字段，将一维鸢尾属植物数据集转换为二维数组iris_2d。

**给定：**

```text
url = 'https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data'
iris_1d = np.genfromtxt(url, delimiter=',', dtype=None)

```

### [#](https://www.numpy.org.cn/article/advanced/numpy_exercises_for_data_analysis.html#_28-%E5%A6%82%E4%BD%95%E8%AE%A1%E7%AE%97numpy%E6%95%B0%E7%BB%84%E7%9A%84%E5%9D%87%E5%80%BC%EF%BC%8C%E4%B8%AD%E4%BD%8D%E6%95%B0%EF%BC%8C%E6%A0%87%E5%87%86%E5%B7%AE%EF%BC%9F)28. 如何计算numpy数组的均值，中位数，标准差？

**难度等级：**L1

**问题：**求出鸢尾属植物萼片长度的平均值、中位数和标准差(第1列)

**给定：**

```text
url = 'https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data'
iris = np.genfromtxt(url, delimiter=',', dtype='object')


```

### [#](https://www.numpy.org.cn/article/advanced/numpy_exercises_for_data_analysis.html#_29-%E5%A6%82%E4%BD%95%E8%A7%84%E8%8C%83%E5%8C%96%E6%95%B0%E7%BB%84%EF%BC%8C%E4%BD%BF%E6%95%B0%E7%BB%84%E7%9A%84%E5%80%BC%E6%AD%A3%E5%A5%BD%E4%BB%8B%E4%BA%8E0%E5%92%8C1%E4%B9%8B%E9%97%B4%EF%BC%9F)29. 如何规范化数组，使数组的值正好介于0和1之间？

**难度等级：**L2

**问题：**创建一种标准化形式的鸢尾属植物间隔长度，其值正好介于0和1之间，这样最小值为0，最大值为1。

**给定：**

```text
url = 'https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data'
sepallength = np.genfromtxt(url, delimiter=',', dtype='float', usecols=[0])

```

### [#](https://www.numpy.org.cn/article/advanced/numpy_exercises_for_data_analysis.html#_30-%E5%A6%82%E4%BD%95%E8%AE%A1%E7%AE%97softmax%E5%BE%97%E5%88%86%EF%BC%9F)30. 如何计算Softmax得分？

**难度等级：**L3

**问题：**计算sepallength的softmax分数。

**给定：**

```text
url = 'https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data'
sepallength = np.genfromtxt(url, delimiter=',', dtype='float', usecols=[0])


```

### [#](https://www.numpy.org.cn/article/advanced/numpy_exercises_for_data_analysis.html#_31-%E5%A6%82%E4%BD%95%E6%89%BE%E5%88%B0numpy%E6%95%B0%E7%BB%84%E7%9A%84%E7%99%BE%E5%88%86%E4%BD%8D%E6%95%B0%EF%BC%9F)31. 如何找到numpy数组的百分位数？

**难度等级：**L1

**问题：**找到鸢尾属植物数据集的第5和第95百分位数

**给定：**

```text
url = 'https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data'
sepallength = np.genfromtxt(url, delimiter=',', dtype='float', usecols=[0])


```

### [#](https://www.numpy.org.cn/article/advanced/numpy_exercises_for_data_analysis.html#_32-%E5%A6%82%E4%BD%95%E5%9C%A8%E6%95%B0%E7%BB%84%E4%B8%AD%E7%9A%84%E9%9A%8F%E6%9C%BA%E4%BD%8D%E7%BD%AE%E6%8F%92%E5%85%A5%E5%80%BC%EF%BC%9F)32. 如何在数组中的随机位置插入值？

**难度等级：**L2

**问题：**在iris_2d数据集中的20个随机位置插入np.nan值

**给定：**

```text
# Input
url = 'https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data'
iris_2d = np.genfromtxt(url, delimiter=',', dtype='object')

```

### [#](https://www.numpy.org.cn/article/advanced/numpy_exercises_for_data_analysis.html#_33-%E5%A6%82%E4%BD%95%E5%9C%A8numpy%E6%95%B0%E7%BB%84%E4%B8%AD%E6%89%BE%E5%88%B0%E7%BC%BA%E5%A4%B1%E5%80%BC%E7%9A%84%E4%BD%8D%E7%BD%AE%EF%BC%9F)33. 如何在numpy数组中找到缺失值的位置？

**难度等级：**L2

**问题：**在iris_2d的sepallength中查找缺失值的数量和位置（第1列）

**给定：**

```text
# Input
url = 'https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data'
iris_2d = np.genfromtxt(url, delimiter=',', dtype='float')
iris_2d[np.random.randint(150, size=20), np.random.randint(4, size=20)] = np.nan

```

### [#](https://www.numpy.org.cn/article/advanced/numpy_exercises_for_data_analysis.html#_34-%E5%A6%82%E4%BD%95%E6%A0%B9%E6%8D%AE%E4%B8%A4%E4%B8%AA%E6%88%96%E5%A4%9A%E4%B8%AA%E6%9D%A1%E4%BB%B6%E8%BF%87%E6%BB%A4numpy%E6%95%B0%E7%BB%84%EF%BC%9F)34. 如何根据两个或多个条件过滤numpy数组？

**难度等级：**L3

**问题：**过滤具有petallength（第3列）> 1.5 和 sepallength（第1列）< 5.0 的iris_2d行

**给定：**

```text
# Input
url = 'https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data'
iris_2d = np.genfromtxt(url, delimiter=',', dtype='float', usecols=[0,1,2,3])

```

### [#](https://www.numpy.org.cn/article/advanced/numpy_exercises_for_data_analysis.html#_35-%E5%A6%82%E4%BD%95%E4%BB%8Enumpy%E6%95%B0%E7%BB%84%E4%B8%AD%E5%88%A0%E9%99%A4%E5%8C%85%E5%90%AB%E7%BC%BA%E5%A4%B1%E5%80%BC%E7%9A%84%E8%A1%8C%EF%BC%9F)35. 如何从numpy数组中删除包含缺失值的行？

**难度等级：**L3:

**问题：**选择没有任何nan值的iris_2d行。

**给定：**

```text
# Input
url = 'https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data'
iris_2d = np.genfromtxt(url, delimiter=',', dtype='float', usecols=[0,1,2,3])

```

### [#](https://www.numpy.org.cn/article/advanced/numpy_exercises_for_data_analysis.html#_36-%E5%A6%82%E4%BD%95%E6%89%BE%E5%88%B0numpy%E6%95%B0%E7%BB%84%E7%9A%84%E4%B8%A4%E5%88%97%E4%B9%8B%E9%97%B4%E7%9A%84%E7%9B%B8%E5%85%B3%E6%80%A7%EF%BC%9F)36. 如何找到numpy数组的两列之间的相关性？

**难度等级：**L2

**问题：**在iris_2d中找出SepalLength（第1列）和PetalLength（第3列）之间的相关性

**给定：**

```text
# Input
url = 'https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data'
iris_2d = np.genfromtxt(url, delimiter=',', dtype='float', usecols=[0,1,2,3])

```

### [#](https://www.numpy.org.cn/article/advanced/numpy_exercises_for_data_analysis.html#_37-%E5%A6%82%E4%BD%95%E6%9F%A5%E6%89%BE%E7%BB%99%E5%AE%9A%E6%95%B0%E7%BB%84%E6%98%AF%E5%90%A6%E5%85%B7%E6%9C%89%E4%BB%BB%E4%BD%95%E7%A9%BA%E5%80%BC%EF%BC%9F)37. 如何查找给定数组是否具有任何空值？

**难度等级：**L2

**问题：**找出iris_2d是否有任何缺失值。

**给定：**

```text
# Input
url = 'https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data'
iris_2d = np.genfromtxt(url, delimiter=',', dtype='float', usecols=[0,1,2,3])

```

### [#](https://www.numpy.org.cn/article/advanced/numpy_exercises_for_data_analysis.html#_38-%E5%A6%82%E4%BD%95%E5%9C%A8numpy%E6%95%B0%E7%BB%84%E4%B8%AD%E7%94%A80%E6%9B%BF%E6%8D%A2%E6%89%80%E6%9C%89%E7%BC%BA%E5%A4%B1%E5%80%BC%EF%BC%9F)38. 如何在numpy数组中用0替换所有缺失值？

**难度等级：**L2

**问题：**在numpy数组中将所有出现的nan替换为0

**给定：**

```text
# Input
url = 'https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data'
iris_2d = np.genfromtxt(url, delimiter=',', dtype='float', usecols=[0,1,2,3])
iris_2d[np.random.randint(150, size=20), np.random.randint(4, size=20)] = np.nan

```

### [#](https://www.numpy.org.cn/article/advanced/numpy_exercises_for_data_analysis.html#_39-%E5%A6%82%E4%BD%95%E5%9C%A8numpy%E6%95%B0%E7%BB%84%E4%B8%AD%E6%9F%A5%E6%89%BE%E5%94%AF%E4%B8%80%E5%80%BC%E7%9A%84%E8%AE%A1%E6%95%B0%EF%BC%9F)39. 如何在numpy数组中查找唯一值的计数？

**难度等级：**L2

**问题：**找出鸢尾属植物物种中的独特值和独特值的数量

**给定：**

```text
# Input
url = 'https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data'
iris = np.genfromtxt(url, delimiter=',', dtype='object')
names = ('sepallength', 'sepalwidth', 'petallength', 'petalwidth', 'species')

```

### [#](https://www.numpy.org.cn/article/advanced/numpy_exercises_for_data_analysis.html#_40-%E5%A6%82%E4%BD%95%E5%B0%86%E6%95%B0%E5%AD%97%E8%BD%AC%E6%8D%A2%E4%B8%BA%E5%88%86%E7%B1%BB%EF%BC%88%E6%96%87%E6%9C%AC%EF%BC%89%E6%95%B0%E7%BB%84%EF%BC%9F)40. 如何将数字转换为分类（文本）数组？

**难度等级：**L2

**问题：**将iris_2d的花瓣长度（第3列）加入以形成文本数组，这样如果花瓣长度为：

- Less than 3 --> 'small'
- 3-5 --> 'medium'
- '>=5 --> 'large'

**给定：**

```text
# Input
url = 'https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data'
iris = np.genfromtxt(url, delimiter=',', dtype='object')
names = ('sepallength', 'sepalwidth', 'petallength', 'petalwidth', 'species')

```

### [#](https://www.numpy.org.cn/article/advanced/numpy_exercises_for_data_analysis.html#_41-%E5%A6%82%E4%BD%95%E4%BB%8Enumpy%E6%95%B0%E7%BB%84%E7%9A%84%E7%8E%B0%E6%9C%89%E5%88%97%E5%88%9B%E5%BB%BA%E6%96%B0%E5%88%97%EF%BC%9F)41. 如何从numpy数组的现有列创建新列？

**难度等级：**L2

**问题：**在iris_2d中为卷创建一个新列，其中volume是`（pi x petallength x sepal_length ^ 2）/ 3`

**给定：**

```text
# Input
url = 'https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data'
iris_2d = np.genfromtxt(url, delimiter=',', dtype='object')
names = ('sepallength', 'sepalwidth', 'petallength', 'petalwidth', 'species')

```

### [#](https://www.numpy.org.cn/article/advanced/numpy_exercises_for_data_analysis.html#_42-%E5%A6%82%E4%BD%95%E5%9C%A8numpy%E4%B8%AD%E8%BF%9B%E8%A1%8C%E6%A6%82%E7%8E%87%E6%8A%BD%E6%A0%B7%EF%BC%9F)42. 如何在numpy中进行概率抽样？

**难度等级：**L3

**问题：**随机抽鸢尾属植物的种类，使得刚毛的数量是云芝和维吉尼亚的两倍

**给定：**

```text
# Import iris keeping the text column intact
url = 'https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data'
iris = np.genfromtxt(url, delimiter=',', dtype='object')

```

### [#](https://www.numpy.org.cn/article/advanced/numpy_exercises_for_data_analysis.html#_43-%E5%A6%82%E4%BD%95%E5%9C%A8%E6%8C%89%E5%8F%A6%E4%B8%80%E4%B8%AA%E6%95%B0%E7%BB%84%E5%88%86%E7%BB%84%E6%97%B6%E8%8E%B7%E5%8F%96%E6%95%B0%E7%BB%84%E7%9A%84%E7%AC%AC%E4%BA%8C%E5%A4%A7%E5%80%BC%EF%BC%9F)43. 如何在按另一个数组分组时获取数组的第二大值？

**难度等级：**L2

**问题：**第二长的物种setosa的价值是多少

**给定：**

```text
# Input
url = 'https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data'
iris = np.genfromtxt(url, delimiter=',', dtype='object')
names = ('sepallength', 'sepalwidth', 'petallength', 'petalwidth', 'species')

```

### [#](https://www.numpy.org.cn/article/advanced/numpy_exercises_for_data_analysis.html#_44-%E5%A6%82%E4%BD%95%E6%8C%89%E5%88%97%E5%AF%B92d%E6%95%B0%E7%BB%84%E8%BF%9B%E8%A1%8C%E6%8E%92%E5%BA%8F)44. 如何按列对2D数组进行排序

**难度等级：**L2

**问题：**根据sepallength列对虹膜数据集进行排序。

**给定：**

```text
url = 'https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data'
iris = np.genfromtxt(url, delimiter=',', dtype='object')
names = ('sepallength', 'sepalwidth', 'petallength', 'petalwidth', 'species')

```

### [#](https://www.numpy.org.cn/article/advanced/numpy_exercises_for_data_analysis.html#_45-%E5%A6%82%E4%BD%95%E5%9C%A8numpy%E6%95%B0%E7%BB%84%E4%B8%AD%E6%89%BE%E5%88%B0%E6%9C%80%E5%B8%B8%E8%A7%81%E7%9A%84%E5%80%BC%EF%BC%9F)45. 如何在numpy数组中找到最常见的值？

**难度等级：**L1

**问题：**在鸢尾属植物数据集中找到最常见的花瓣长度值（第3列）。

**给定：**

```text
url = 'https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data'
iris = np.genfromtxt(url, delimiter=',', dtype='object')
names = ('sepallength', 'sepalwidth', 'petallength', 'petalwidth', 'species')

```

### [#](https://www.numpy.org.cn/article/advanced/numpy_exercises_for_data_analysis.html#_46-%E5%A6%82%E4%BD%95%E6%89%BE%E5%88%B0%E7%AC%AC%E4%B8%80%E6%AC%A1%E5%87%BA%E7%8E%B0%E7%9A%84%E5%80%BC%E5%A4%A7%E4%BA%8E%E7%BB%99%E5%AE%9A%E5%80%BC%E7%9A%84%E4%BD%8D%E7%BD%AE%EF%BC%9F)46. 如何找到第一次出现的值大于给定值的位置？

**难度等级：**L2

**问题：**在虹膜数据集的petalwidth第4列中查找第一次出现的值大于1.0的位置。

```text
# **给定：**
url = 'https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data'
iris = np.genfromtxt(url, delimiter=',', dtype='object')

```

### [#](https://www.numpy.org.cn/article/advanced/numpy_exercises_for_data_analysis.html#_47-%E5%A6%82%E4%BD%95%E5%B0%86%E5%A4%A7%E4%BA%8E%E7%BB%99%E5%AE%9A%E5%80%BC%E7%9A%84%E6%89%80%E6%9C%89%E5%80%BC%E6%9B%BF%E6%8D%A2%E4%B8%BA%E7%BB%99%E5%AE%9A%E7%9A%84%E6%88%AA%E6%AD%A2%E5%80%BC%EF%BC%9F)47. 如何将大于给定值的所有值替换为给定的截止值？

**难度等级：**L2

**问题：**从数组a中，替换所有大于30到30和小于10到10的值。

**给定：**

```text
np.random.seed(100)
a = np.random.uniform(1,50, 20)

```

### [#](https://www.numpy.org.cn/article/advanced/numpy_exercises_for_data_analysis.html#_48-%E5%A6%82%E4%BD%95%E4%BB%8Enumpy%E6%95%B0%E7%BB%84%E4%B8%AD%E8%8E%B7%E5%8F%96%E6%9C%80%E5%A4%A7n%E5%80%BC%E7%9A%84%E4%BD%8D%E7%BD%AE%EF%BC%9F)48. 如何从numpy数组中获取最大n值的位置？

**难度等级：**L2

**问题：**获取给定数组a中前5个最大值的位置。

```text
np.random.seed(100)
a = np.random.uniform(1,50, 20)

```

### [#](https://www.numpy.org.cn/article/advanced/numpy_exercises_for_data_analysis.html#_49-%E5%A6%82%E4%BD%95%E8%AE%A1%E7%AE%97%E6%95%B0%E7%BB%84%E4%B8%AD%E6%89%80%E6%9C%89%E5%8F%AF%E8%83%BD%E5%80%BC%E7%9A%84%E8%A1%8C%E6%95%B0%EF%BC%9F)49. 如何计算数组中所有可能值的行数？

**难度等级：**L4

**问题：**按行计算唯一值的计数。

**给定：**

```text
np.random.seed(100)
arr = np.random.randint(1,11,size=(6, 10))
arr
> array([[ 9,  9,  4,  8,  8,  1,  5,  3,  6,  3],
>        [ 3,  3,  2,  1,  9,  5,  1, 10,  7,  3],
>        [ 5,  2,  6,  4,  5,  5,  4,  8,  2,  2],
>        [ 8,  8,  1,  3, 10, 10,  4,  3,  6,  9],
>        [ 2,  1,  8,  7,  3,  1,  9,  3,  6,  2],
>        [ 9,  2,  6,  5,  3,  9,  4,  6,  1, 10]])

```

**期望的输出：**

```text
> [[1, 0, 2, 1, 1, 1, 0, 2, 2, 0],
>  [2, 1, 3, 0, 1, 0, 1, 0, 1, 1],
>  [0, 3, 0, 2, 3, 1, 0, 1, 0, 0],
>  [1, 0, 2, 1, 0, 1, 0, 2, 1, 2],
>  [2, 2, 2, 0, 0, 1, 1, 1, 1, 0],
>  [1, 1, 1, 1, 1, 2, 0, 0, 2, 1]]

```

输出包含10列，表示从1到10的数字。这些值是各行中数字的计数。 例如，cell(0，2)的值为2，这意味着数字3在第一行中恰好出现了2次。` `

### [#](https://www.numpy.org.cn/article/advanced/numpy_exercises_for_data_analysis.html#_50-%E5%A6%82%E4%BD%95%E5%B0%86%E6%95%B0%E7%BB%84%E8%BD%AC%E6%8D%A2%E4%B8%BA%E5%B9%B3%E9%9D%A2%E4%B8%80%E7%BB%B4%E6%95%B0%E7%BB%84%EF%BC%9F)50. 如何将数组转换为平面一维数组？

**难度等级：**L2

**问题：**将array_of_arrays转换为扁平线性1d数组。

**给定：**

```text
# **给定：**
arr1 = np.arange(3)
arr2 = np.arange(3,7)
arr3 = np.arange(7,10)

array_of_arrays = np.array([arr1, arr2, arr3])
array_of_arrays
# > array([array([0, 1, 2]), array([3, 4, 5, 6]), array([7, 8, 9])], dtype=object)

```

**期望的输出：**

```text
# > array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])


```

### [#](https://www.numpy.org.cn/article/advanced/numpy_exercises_for_data_analysis.html#_51-%E5%A6%82%E4%BD%95%E5%9C%A8numpy%E4%B8%AD%E4%B8%BA%E6%95%B0%E7%BB%84%E7%94%9F%E6%88%90%E5%8D%95%E7%83%AD%E7%BC%96%E7%A0%81%EF%BC%9F)51. 如何在numpy中为数组生成单热编码？

**难度等级：**L4

**问题：**计算一次性编码(数组中每个唯一值的虚拟二进制变量)

**给定：**

```text
np.random.seed(101)
arr = np.random.randint(1,4, size=6)
arr
# > array([2, 3, 2, 2, 2, 1])

```

**期望输出：**

```text
# > array([[ 0.,  1.,  0.],
# >        [ 0.,  0.,  1.],
# >        [ 0.,  1.,  0.],
# >        [ 0.,  1.,  0.],
# >        [ 0.,  1.,  0.],
# >        [ 1.,  0.,  0.]])

```

### [#](https://www.numpy.org.cn/article/advanced/numpy_exercises_for_data_analysis.html#_52-%E5%A6%82%E4%BD%95%E5%88%9B%E5%BB%BA%E6%8C%89%E5%88%86%E7%B1%BB%E5%8F%98%E9%87%8F%E5%88%86%E7%BB%84%E7%9A%84%E8%A1%8C%E5%8F%B7%EF%BC%9F)52. 如何创建按分类变量分组的行号？

**难度等级：**L3

**问题：**创建按分类变量分组的行号。使用以下来自鸢尾属植物物种的样本作为输入。

**给定：**

```text
url = 'https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data'
species = np.genfromtxt(url, delimiter=',', dtype='str', usecols=4)
species_small = np.sort(np.random.choice(species, size=20))
species_small
# > array(['Iris-setosa', 'Iris-setosa', 'Iris-setosa', 'Iris-setosa',
# >        'Iris-setosa', 'Iris-setosa', 'Iris-versicolor', 'Iris-versicolor',
# >        'Iris-versicolor', 'Iris-versicolor', 'Iris-versicolor',
# >        'Iris-versicolor', 'Iris-virginica', 'Iris-virginica',
# >        'Iris-virginica', 'Iris-virginica', 'Iris-virginica',
# >        'Iris-virginica', 'Iris-virginica', 'Iris-virginica'],
# >       dtype='<U15')

```

**期望的输出：**

```text
# > [0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 6, 7]

```

### [#](https://www.numpy.org.cn/article/advanced/numpy_exercises_for_data_analysis.html#_53-%E5%A6%82%E4%BD%95%E6%A0%B9%E6%8D%AE%E7%BB%99%E5%AE%9A%E7%9A%84%E5%88%86%E7%B1%BB%E5%8F%98%E9%87%8F%E5%88%9B%E5%BB%BA%E7%BB%84id%EF%BC%9F)53. 如何根据给定的分类变量创建组ID？

**难度等级：**L4

**问题：**根据给定的分类变量创建组ID。使用以下来自鸢尾属植物物种的样本作为输入。

**给定：**

```text
url = 'https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data'
species = np.genfromtxt(url, delimiter=',', dtype='str', usecols=4)
species_small = np.sort(np.random.choice(species, size=20))
species_small
# > array(['Iris-setosa', 'Iris-setosa', 'Iris-setosa', 'Iris-setosa',
# >        'Iris-setosa', 'Iris-setosa', 'Iris-versicolor', 'Iris-versicolor',
# >        'Iris-versicolor', 'Iris-versicolor', 'Iris-versicolor',
# >        'Iris-versicolor', 'Iris-virginica', 'Iris-virginica',
# >        'Iris-virginica', 'Iris-virginica', 'Iris-virginica',
# >        'Iris-virginica', 'Iris-virginica', 'Iris-virginica'],
# >       dtype='<U15')

```

**期望的输出：**

```text
# > [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2]

```

### [#](https://www.numpy.org.cn/article/advanced/numpy_exercises_for_data_analysis.html#_54-%E5%A6%82%E4%BD%95%E4%BD%BF%E7%94%A8numpy%E5%AF%B9%E6%95%B0%E7%BB%84%E4%B8%AD%E7%9A%84%E9%A1%B9%E8%BF%9B%E8%A1%8C%E6%8E%92%E5%90%8D%EF%BC%9F)54. 如何使用numpy对数组中的项进行排名？

**难度等级：**L2

**问题：**为给定的数字数组a创建排名。

**给定：**

```text
np.random.seed(10)
a = np.random.randint(20, size=10)
print(a)
# > [ 9  4 15  0 17 16 17  8  9  0]

```

**期望输出：**

```text
[4 2 6 0 8 7 9 3 5 1]

```

### [#](https://www.numpy.org.cn/article/advanced/numpy_exercises_for_data_analysis.html#_55-%E5%A6%82%E4%BD%95%E4%BD%BF%E7%94%A8numpy%E5%AF%B9%E5%A4%9A%E7%BB%B4%E6%95%B0%E7%BB%84%E4%B8%AD%E7%9A%84%E9%A1%B9%E8%BF%9B%E8%A1%8C%E6%8E%92%E5%90%8D%EF%BC%9F)55. 如何使用numpy对多维数组中的项进行排名？

**难度等级：**L3

**问题：**创建与给定数字数组a相同形状的排名数组。

**给定：**

```text
np.random.seed(10)
a = np.random.randint(20, size=[2,5])
print(a)
# > [[ 9  4 15  0 17]
# >  [16 17  8  9  0]]

```

**期望输出：**

```text
# > [[4 2 6 0 8]
# >  [7 9 3 5 1]]

```

### [#](https://www.numpy.org.cn/article/advanced/numpy_exercises_for_data_analysis.html#_56-%E5%A6%82%E4%BD%95%E5%9C%A8%E4%BA%8C%E7%BB%B4numpy%E6%95%B0%E7%BB%84%E7%9A%84%E6%AF%8F%E4%B8%80%E8%A1%8C%E4%B8%AD%E6%89%BE%E5%88%B0%E6%9C%80%E5%A4%A7%E5%80%BC%EF%BC%9F)56. 如何在二维numpy数组的每一行中找到最大值？

**难度等级：**L2

**问题：**计算给定数组中每行的最大值。

**给定：**

```text
np.random.seed(100)
a = np.random.randint(1,10, [5,3])
a
# > array([[9, 9, 4],
# >        [8, 8, 1],
# >        [5, 3, 6],
# >        [3, 3, 3],
# >        [2, 1, 9]])

```

### [#](https://www.numpy.org.cn/article/advanced/numpy_exercises_for_data_analysis.html#_57-%E5%A6%82%E4%BD%95%E8%AE%A1%E7%AE%97%E4%BA%8C%E7%BB%B4numpy%E6%95%B0%E7%BB%84%E6%AF%8F%E8%A1%8C%E7%9A%84%E6%9C%80%E5%B0%8F%E5%80%BC%EF%BC%9F)57. 如何计算二维numpy数组每行的最小值？

**难度等级：**L3

**问题：**为给定的二维numpy数组计算每行的最小值。

**给定：**

```text
np.random.seed(100)
a = np.random.randint(1,10, [5,3])
a
# > array([[9, 9, 4],
# >        [8, 8, 1],
# >        [5, 3, 6],
# >        [3, 3, 3],
# >        [2, 1, 9]])

```

### [#](https://www.numpy.org.cn/article/advanced/numpy_exercises_for_data_analysis.html#_58-%E5%A6%82%E4%BD%95%E5%9C%A8numpy%E6%95%B0%E7%BB%84%E4%B8%AD%E6%89%BE%E5%88%B0%E9%87%8D%E5%A4%8D%E7%9A%84%E8%AE%B0%E5%BD%95%EF%BC%9F)58. 如何在numpy数组中找到重复的记录？

**难度等级：**L3

**问题：**在给定的numpy数组中找到重复的条目(第二次出现以后)，并将它们标记为True。第一次出现应该是False的。

**给定：**

```text
# Input
np.random.seed(100)
a = np.random.randint(0, 5, 10)
print('Array: ', a)
# > Array: [0 0 3 0 2 4 2 2 2 2]

```

**期望的输出：**

```text
# > [False  True False  True False False  True  True  True  True]

```

### [#](https://www.numpy.org.cn/article/advanced/numpy_exercises_for_data_analysis.html#_59-%E5%A6%82%E4%BD%95%E6%89%BE%E5%87%BA%E6%95%B0%E5%AD%97%E7%9A%84%E5%88%86%E7%BB%84%E5%9D%87%E5%80%BC%EF%BC%9F)59. 如何找出数字的分组均值？

**难度等级：**L3

**问题：**在二维数字数组中查找按分类列分组的数值列的平均值

**给定：**

```text
url = 'https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data'
iris = np.genfromtxt(url, delimiter=',', dtype='object')
names = ('sepallength', 'sepalwidth', 'petallength', 'petalwidth', 'species')

```

**理想的输出：**

```text
# > [[b'Iris-setosa', 3.418],
# >  [b'Iris-versicolor', 2.770],
# >  [b'Iris-virginica', 2.974]]

```

### [#](https://www.numpy.org.cn/article/advanced/numpy_exercises_for_data_analysis.html#_60-%E5%A6%82%E4%BD%95%E5%B0%86pil%E5%9B%BE%E5%83%8F%E8%BD%AC%E6%8D%A2%E4%B8%BAnumpy%E6%95%B0%E7%BB%84%EF%BC%9F)60. 如何将PIL图像转换为numpy数组？

**难度等级：**L3

**问题：**从以下URL导入图像并将其转换为numpy数组。

```text
URL = 'https://upload.wikimedia.org/wikipedia/commons/8/8b/Denali_Mt_McKinley.jpg'

```

### [#](https://www.numpy.org.cn/article/advanced/numpy_exercises_for_data_analysis.html#_61-%E5%A6%82%E4%BD%95%E5%88%A0%E9%99%A4numpy%E6%95%B0%E7%BB%84%E4%B8%AD%E6%89%80%E6%9C%89%E7%BC%BA%E5%B0%91%E7%9A%84%E5%80%BC%EF%BC%9F)61. 如何删除numpy数组中所有缺少的值？

**难度等级：**L2

**问题：**从一维numpy数组中删除所有NaN值

**给定：**

```text
np.array([1,2,3,np.nan,5,6,7,np.nan])

```

**期望的输出：**

```text
array([ 1.,  2.,  3.,  5.,  6.,  7.])

```

### [#](https://www.numpy.org.cn/article/advanced/numpy_exercises_for_data_analysis.html#_62-%E5%A6%82%E4%BD%95%E8%AE%A1%E7%AE%97%E4%B8%A4%E4%B8%AA%E6%95%B0%E7%BB%84%E4%B9%8B%E9%97%B4%E7%9A%84%E6%AC%A7%E6%B0%8F%E8%B7%9D%E7%A6%BB%EF%BC%9F)62. 如何计算两个数组之间的欧氏距离？

**难度等级：**L3

**问题：**计算两个数组a和数组b之间的欧氏距离。

**给定：**

```text
a = np.array([1,2,3,4,5])
b = np.array([4,5,6,7,8])

```

### [#](https://www.numpy.org.cn/article/advanced/numpy_exercises_for_data_analysis.html#_63-%E5%A6%82%E4%BD%95%E5%9C%A8%E4%B8%80%E7%BB%B4%E6%95%B0%E7%BB%84%E4%B8%AD%E6%89%BE%E5%88%B0%E6%89%80%E6%9C%89%E7%9A%84%E5%B1%80%E9%83%A8%E6%9E%81%E5%A4%A7%E5%80%BC-%E6%88%96%E5%B3%B0%E5%80%BC-%EF%BC%9F)63. 如何在一维数组中找到所有的局部极大值(或峰值)？

**难度等级：**L4

**问题：**找到一个一维数字数组a中的所有峰值。峰顶是两边被较小数值包围的点。

**给定：**

```text
a = np.array([1, 3, 7, 1, 2, 6, 0, 1])

```

**期望的输出：**

```text
# > array([2, 5])

```

其中，2和5是峰值7和6的位置。` `

### [#](https://www.numpy.org.cn/article/advanced/numpy_exercises_for_data_analysis.html#_64-%E5%A6%82%E4%BD%95%E4%BB%8E%E4%BA%8C%E7%BB%B4%E6%95%B0%E7%BB%84%E4%B8%AD%E5%87%8F%E5%8E%BB%E4%B8%80%E7%BB%B4%E6%95%B0%E7%BB%84%EF%BC%8C%E5%85%B6%E4%B8%AD%E4%B8%80%E7%BB%B4%E6%95%B0%E7%BB%84%E7%9A%84%E6%AF%8F%E4%B8%80%E9%A1%B9%E4%BB%8E%E5%90%84%E8%87%AA%E7%9A%84%E8%A1%8C%E4%B8%AD%E5%87%8F%E5%8E%BB%EF%BC%9F)64. 如何从二维数组中减去一维数组，其中一维数组的每一项从各自的行中减去？

**难度等级：**L2

**问题：**从2d数组a_2d中减去一维数组b_1D，使得b_1D的每一项从a_2d的相应行中减去。

```text
a_2d = np.array([[3,3,3],[4,4,4],[5,5,5]])
b_1d = np.array([1,2,3])

```

**期望的输出：**

```text
# > [[2 2 2]
# >  [2 2 2]
# >  [2 2 2]]

```

### [#](https://www.numpy.org.cn/article/advanced/numpy_exercises_for_data_analysis.html#_65-%E5%A6%82%E4%BD%95%E6%9F%A5%E6%89%BE%E6%95%B0%E7%BB%84%E4%B8%AD%E9%A1%B9%E7%9A%84%E7%AC%ACn%E6%AC%A1%E9%87%8D%E5%A4%8D%E7%B4%A2%E5%BC%95%EF%BC%9F)65. 如何查找数组中项的第n次重复索引？

**难度等级：**L2

**问题：**找出x中数字1的第5次重复的索引。

```text
x = np.array([1, 2, 1, 1, 3, 4, 3, 1, 1, 2, 1, 1, 2])

```

### [#](https://www.numpy.org.cn/article/advanced/numpy_exercises_for_data_analysis.html#_66-%E5%A6%82%E4%BD%95%E5%B0%86numpy%E7%9A%84datetime-64%E5%AF%B9%E8%B1%A1%E8%BD%AC%E6%8D%A2%E4%B8%BAdatetime%E7%9A%84datetime%E5%AF%B9%E8%B1%A1%EF%BC%9F)66. 如何将numpy的datetime 64对象转换为datetime的datetime对象？

**难度等级：**L2

**问题：**将numpy的`datetime64`对象转换为datetime的datetime对象

```text
# **给定：** a numpy datetime64 object
dt64 = np.datetime64('2018-02-25 22:10:10')

```

### [#](https://www.numpy.org.cn/article/advanced/numpy_exercises_for_data_analysis.html#_67-%E5%A6%82%E4%BD%95%E8%AE%A1%E7%AE%97numpy%E6%95%B0%E7%BB%84%E7%9A%84%E7%A7%BB%E5%8A%A8%E5%B9%B3%E5%9D%87%E5%80%BC%EF%BC%9F)67. 如何计算numpy数组的移动平均值？

**难度等级：**L3

**问题：**对于给定的一维数组，计算窗口大小为3的移动平均值。

**给定：**

```text
np.random.seed(100)
Z = np.random.randint(10, size=10)

```

### [#](https://www.numpy.org.cn/article/advanced/numpy_exercises_for_data_analysis.html#_68-%E5%A6%82%E4%BD%95%E5%9C%A8%E7%BB%99%E5%AE%9A%E8%B5%B7%E5%A7%8B%E7%82%B9%E3%80%81%E9%95%BF%E5%BA%A6%E5%92%8C%E6%AD%A5%E9%AA%A4%E7%9A%84%E6%83%85%E5%86%B5%E4%B8%8B%E5%88%9B%E5%BB%BA%E4%B8%80%E4%B8%AAnumpy%E6%95%B0%E7%BB%84%E5%BA%8F%E5%88%97%EF%BC%9F)68. 如何在给定起始点、长度和步骤的情况下创建一个numpy数组序列？

**难度等级：**L2

**问题：**创建长度为10的numpy数组，从5开始，在连续的数字之间的步长为3。

**答案：**

```text
length = 10
start = 5
step = 3

def seq(start, length, step):
    end = start + (step*length)
    return np.arange(start, end, step)

seq(start, length, step)
# > array([ 5,  8, 11, 14, 17, 20, 23, 26, 29, 32])

```

### [#](https://www.numpy.org.cn/article/advanced/numpy_exercises_for_data_analysis.html#_69-%E5%A6%82%E4%BD%95%E5%A1%AB%E5%86%99%E4%B8%8D%E8%A7%84%E5%88%99%E7%B3%BB%E5%88%97%E7%9A%84numpy%E6%97%A5%E6%9C%9F%E4%B8%AD%E7%9A%84%E7%BC%BA%E5%A4%B1%E6%97%A5%E6%9C%9F%EF%BC%9F)69. 如何填写不规则系列的numpy日期中的缺失日期？

**难度等级：**L3

**问题：**给定一系列不连续的日期序列。填写缺失的日期，使其成为连续的日期序列。

**给定：**

```text
# Input
dates = np.arange(np.datetime64('2018-02-01'), np.datetime64('2018-02-25'), 2)
print(dates)
# > ['2018-02-01' '2018-02-03' '2018-02-05' '2018-02-07' '2018-02-09'
# >  '2018-02-11' '2018-02-13' '2018-02-15' '2018-02-17' '2018-02-19'
# >  '2018-02-21' '2018-02-23']

```

### [#](https://www.numpy.org.cn/article/advanced/numpy_exercises_for_data_analysis.html#_70-%E5%A6%82%E4%BD%95%E4%BB%8E%E7%BB%99%E5%AE%9A%E7%9A%84%E4%B8%80%E7%BB%B4%E6%95%B0%E7%BB%84%E5%88%9B%E5%BB%BA%E6%AD%A5%E9%95%BF%EF%BC%9F)70. 如何从给定的一维数组创建步长？

**难度等级：**L4

**问题：**从给定的一维数组arr中，利用步进生成一个二维矩阵，窗口长度为4，步距为2，类似于 `[[0,1,2,3], [2,3,4,5], [4,5,6,7]..]`

**给定：**

```text
arr = np.arange(15)
arr
# > array([ 0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14])

```

**期望的输出：**

```text
# > [[ 0  1  2  3]
# >  [ 2  3  4  5]
# >  [ 4  5  6  7]
# >  [ 6  7  8  9]
# >  [ 8  9 10 11]
# >  [10 11 12 13]]

```
