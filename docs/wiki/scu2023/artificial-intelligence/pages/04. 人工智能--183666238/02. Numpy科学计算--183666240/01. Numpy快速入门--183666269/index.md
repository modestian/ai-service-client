---
title: "01. Numpy快速入门"
confluence_page_id: 183666269
confluence_url: https://wiki.suncaper.net/pages/viewpage.action?pageId=183666269
version: 1
updated_at: 2026-07-05T14:33:16.746Z
---
### 1、创建数组

我们可以通过传递一个 python 列表，使用方法 “np.array()” 创建一个 NumPy 数组。如下图，python创建了一个如右图所示的数组：

![](https://wiki.suncaper.net/download/attachments/183666269/image2022-6-30_12-59-48.png?version=1&modificationDate=1783261996790&api=v2)

在很多场景下，我们希望 NumPy 能够帮我们初始化数组。 NumPy 提供了一些方法，比如 `ones()`, `zeros()` 和 `random.random()`。 我们只需要提供数组大小，如图：

![](https://wiki.suncaper.net/download/attachments/183666269/image2022-6-30_13-0-24.png?version=1&modificationDate=1783261996795&api=v2)

一旦创建好数组后，就可以自由地操纵他们了。

### 2、数组运算

我们首先创建两个 NumPy 数组，一个是 `data `数组，一个是 `ones`数组：

![](https://wiki.suncaper.net/download/attachments/183666269/image2022-6-30_13-0-58.png?version=1&modificationDate=1783261996808&api=v2)

将他们按照位置顺序（比如每行的值）相加，`data + ones`:

![](https://wiki.suncaper.net/download/attachments/183666269/image2022-6-30_13-8-46.png?version=1&modificationDate=1783261996816&api=v2)

当我学这些的时候我意识到这可以让我不需要在代码中使用循环来计算这些。这种抽象能让你站在更高的角度去考虑问题。并且，不只有加法，我们还可以以如下方式去计算：

![](https://wiki.suncaper.net/download/attachments/183666269/image2022-6-30_13-9-13.png?version=1&modificationDate=1783261996825&api=v2)

有一些经常需要计算一个数组和一个数字的操作（也称作对向量和标量的操作）。比如，我们的数组用英里表示距离，我们想转换成公里（ 1**英里**(mi) = 1.60934千米(**公里**) ），可以使用：`data * 1.6`:

![](https://wiki.suncaper.net/download/attachments/183666269/image2022-6-30_13-9-48.png?version=1&modificationDate=1783261996845&api=v2)

可以看到 NumPy 的乘法机制是对每一个单元都进行计算，这是称作 广播（broadcast）的一种机制，是非常有用的。

### 3、索引

我们可以对 NumPy 数组进行索引或者切片就像对 python 列表一样的操作：

![](https://wiki.suncaper.net/download/attachments/183666269/image2022-6-30_13-11-50.png?version=1&modificationDate=1783261996855&api=v2)

### 4、聚合

NumPy 提供的另外一个优点是聚合功能：

![](https://wiki.suncaper.net/download/attachments/183666269/image2022-6-30_13-12-20.png?version=1&modificationDate=1783261996863&api=v2)

除了 `min`, `max` 和 `sum`, 还有 `mean `可以获取平均值，`prod `可以获取所有元素相乘的结果， `std `可以获取标准差，等等


| Function Name | NaN-safe Version | Description |
| --- | --- | --- |
| `np.sum` | `np.nansum` | Compute sum of elements |
| `np.prod` | `np.nanprod` | Compute product of elements |
| `np.mean` | `np.nanmean` | Compute mean of elements |
| `np.std` | `np.nanstd` | Compute standard deviation |
| `np.var` | `np.nanvar` | Compute variance |
| `np.min` | `np.nanmin` | Find minimum value |
| `np.max` | `np.nanmax` | Find maximum value |
| `np.argmin` | `np.nanargmin` | Find index of minimum value |
| `np.argmax` | `np.nanargmax` | Find index of maximum value |
| `np.median` | `np.nanmedian` | Compute median of elements |
| `np.percentile` | `np.nanpercentile` | Compute rank-based statistics of elements |
| `np.any` | N/A | Evaluate whether any elements are true |
| `np.all` | N/A | Evaluate whether all elements are true |

### 5、多维

目前我们看到的例子都是一维向量。 NumPy 一个优雅的特性就是能将我们目前看到的所有特性扩展到任何维度。

**1）创建矩阵**

我们可以传递一个 python 列表（多维列表），如下图，使用 NumPy 去创建一个矩阵来表示他们：


```text
np.array([[1,2],[3,4]])
```


![](https://wiki.suncaper.net/download/attachments/183666269/image2022-6-30_13-13-35.png?version=1&modificationDate=1783261996873&api=v2)

还可以使用上面提到的方法（ `ones()`, `zeros()`, 和 `random.random()` ）只要提供一个元组来描述矩阵的维度信息，如下图：

![](https://wiki.suncaper.net/download/attachments/183666269/image2022-6-30_13-13-56.png?version=1&modificationDate=1783261996882&api=v2)

**2) 矩阵运算**

如果两个矩阵的行列数相同，我们可以使用运算符（`+ - * /`）对矩阵进行运算。NumPy 也是基于位置来进行操作：

![](https://wiki.suncaper.net/download/attachments/183666269/image2022-6-30_13-14-29.png?version=1&modificationDate=1783261996890&api=v2)

这些运算符也可以在不同的行列数的矩阵上使用只要不同维度的矩阵是一个一维矩阵（例如，只有一行或一列），在这种形式上， NumPy 使用了 broadcast 规则来进行计算：

![](https://wiki.suncaper.net/download/attachments/183666269/image2022-6-30_13-15-12.png?version=1&modificationDate=1783261996897&api=v2)


### 6、点积（Dot Product）

和前面的算术运算的一个关键区别是在对矩阵进行[这类乘法](https://www.mathsisfun.com/algebra/matrix-multiplying.html)（传统意义的矩阵相乘）时使用点积操作时，NumPy 为矩阵提供了一个 `dot()` 方法，可以计算出矩阵的点积：

![](https://wiki.suncaper.net/download/attachments/183666269/image2022-6-30_13-15-38.png?version=1&modificationDate=1783261996905&api=v2)

我已经在图片的底部加入了矩阵的维度信息，强调了不同维度的矩阵，在点乘时相邻的维度必须相同（就是 1×3 的矩阵和 3×2的矩阵相乘，前者的列维度和后者的行维度相同（译者注））。你可以想象是进行了如下的操作：

![](https://wiki.suncaper.net/download/attachments/183666269/image2022-6-30_13-16-4.png?version=1&modificationDate=1783261996912&api=v2)

### 7、矩阵索引

当我们使用矩阵的时候索引和切片功能将更加有用：

![](https://wiki.suncaper.net/download/attachments/183666269/image2022-6-30_13-16-26.png?version=1&modificationDate=1783261996920&api=v2)

### 8、矩阵聚合

与向量（数组）相同，可以对矩阵进行类似的聚合操作：

![](https://wiki.suncaper.net/download/attachments/183666269/image2022-6-30_13-17-2.png?version=1&modificationDate=1783261996927&api=v2)

而且不仅可以对矩阵中的所有值进行聚合，还能对行或列进行单独的聚合操作，使用 `axis `参数进行指定（axis是轴的意思）：

![](https://wiki.suncaper.net/download/attachments/183666269/image2022-6-30_13-17-24.png?version=1&modificationDate=1783261996937&api=v2)

### 9、置换和变形

当处理矩阵时一个共用功能就是矩阵的变换。比如当需要计算两个矩阵的点积的时候可能需要对齐矩阵相邻的维度（使矩阵能够进行点积运算）。NumPy 的数组有一个很方便的属性` T `可以获取矩阵的转置：

![](https://wiki.suncaper.net/download/attachments/183666269/image2022-6-30_13-18-17.png?version=1&modificationDate=1783261996943&api=v2)

在更高级的场合，你可能发现需要变换矩阵的维度。这在机器学习中时经常常见的，比如当一个特定的模型需要一个一个特定维度的矩阵，而你的数据集的输入数据维度不一样的时候。NumPy 的 `reshape()` 函数就变得有用了。你只需指定你需要的新的矩阵的维度即可。你还可以通过将维度指定为 `-1`，NumPy 可以依据矩阵推断出正确的维度：


![](https://wiki.suncaper.net/download/attachments/183666269/image2022-6-30_13-18-49.png?version=1&modificationDate=1783261996951&api=v2)


### 10、更高维度

在更高的维度，前面提及的，NumPy 都可以做到。其中一个主要原因就是被称为 `ndarray(N-Dimensional Array)`的数据结构。

![](https://wiki.suncaper.net/download/attachments/183666269/image2022-6-30_13-19-14.png?version=1&modificationDate=1783261996960&api=v2)

在大部分场合，处理一个新的维度只需要在 NumPy 的函数上参数上增加一个维度：

![](https://wiki.suncaper.net/download/attachments/183666269/image2022-6-30_13-19-40.png?version=1&modificationDate=1783261996967&api=v2)

注意：需要记住的是，当你打印一个3维的 NumPy 数组时，文本的输出和这里展示的不一样。NumPy 对多维数组的打印顺序是最后一个轴是最快打印的，而第一个是最后的。比如， np.ones((4, 3, 2)) 将会打印如下：


```text
array([[[1., 1.],
        [1., 1.],
        [1., 1.]],

       [[1., 1.],
        [1., 1.],
        [1., 1.]],

       [[1., 1.],
        [1., 1.],
        [1., 1.]],

       [[1., 1.],
        [1., 1.],
        [1., 1.]]])
```


### 11、实际使用

现在是获取成果的时候了，下面是一些 NumPy 将会帮助你的一些例子。

### 公式

实现在矩阵和向量上的数学公式是NumPy的一个关键用处，这也是为什么 NumPy 是python 科学计算领域的宠儿。例如， 均方误差公式是解决回归问题的有监督机器学习模型的一个关键。

![](https://wiki.suncaper.net/download/attachments/183666269/image2022-6-30_13-20-27.png?version=1&modificationDate=1783261996975&api=v2)

用 NumPy 来实现是一件轻而易举的事：

![](https://wiki.suncaper.net/download/attachments/183666269/image2022-6-30_13-20-50.png?version=1&modificationDate=1783261996983&api=v2)

优雅之处在于 numpy 不关心 `predictions `和 `labels `的容量是` 1 `还是几百个值（只要它们有同样的容量）。我们可以通过如下四个步骤来对这行代码进行一个序列走读：


![](https://wiki.suncaper.net/download/attachments/183666269/image2022-6-30_13-21-32.png?version=1&modificationDate=1783261996988&api=v2)

然后对这个向量求平方操作：

![](https://wiki.suncaper.net/download/attachments/183666269/image2022-6-30_13-22-21.png?version=1&modificationDate=1783261996997&api=v2)

现在，我们对三个数进行求和：

![](https://wiki.suncaper.net/download/thumbnails/183666269/image2022-6-30_13-22-42.png?version=1&modificationDate=1783261997006&api=v2)

error 中的值就是模型预测的质量
