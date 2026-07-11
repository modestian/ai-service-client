---
title: "03. Numpy - 数据类型"
confluence_page_id: 183666303
confluence_url: https://wiki.suncaper.net/pages/viewpage.action?pageId=183666303
version: 1
updated_at: 2026-07-05T14:33:17.168Z
---
## 1. Numpy-数据类型

Python支持的数据类型有整型、浮点型以及复数型，但这些类型不足以满足科学计算的需求，因此NumPy添加了很多其他的数据类型。在实际应用中，我们需要不同精度的数据类型，它们占用的内存空间也是不同的。在NumPy中，大部分数据类型名是以数字结尾的，这个数字表示其在内存中占用的位数。

NumPy支持比Python更多种类的数字类型。本节显示了哪些可用，以及如何修改数组的数据类型。

支持的原始类型与 C 中的原始类型紧密相关：


| Numpy 的类型 | C 的类型 | 描述 |
| --- | --- | --- |
| np.bool | bool | 存储为字节的布尔值（True或False） |
| np.byte | signed char | 平台定义 |
| np.ubyte | unsigned char | 平台定义 |
| np.short | short | 平台定义 |
| np.ushort | unsigned short | 平台定义 |
| np.intc | int | 平台定义 |
| np.uintc | unsigned int | 平台定义 |
| np.int_ | long | 平台定义 |
| np.uint | unsigned long | 平台定义 |
| np.longlong | long long | 平台定义 |
| np.ulonglong | unsigned long long | 平台定义 |
| np.half / np.float16 |  | 半精度浮点数：符号位，5位指数，10位尾数 |
| np.single | float | 平台定义的单精度浮点数：通常为符号位，8位指数，23位尾数 |
| np.double | double | 平台定义的双精度浮点数：通常为符号位，11位指数，52位尾数。 |
| np.longdouble | long double | 平台定义的扩展精度浮点数 |
| np.csingle | float complex | 复数，由两个单精度浮点数（实部和虚部）表示 |
| np.cdouble | double complex | 复数，由两个双精度浮点数（实部和虚部）表示。 |
| np.clongdouble | long double complex | 复数，由两个扩展精度浮点数（实部和虚部）表示。 |

由于其中许多都具有依赖于平台的定义，因此提供了一组固定大小的别名：


| Numpy 的类型 | C 的类型 | 描述 |
| --- | --- | --- |
| np.int8 | int8_t | 字节（-128到127） |
| np.int16 | int16_t | 整数（-32768至32767） |
| np.int32 | int32_t | 整数（-2147483648至2147483647） |
| np.int64 | int64_t | 整数（-9223372036854775808至9223372036854775807） |
| np.uint8 | uint8_t | 无符号整数（0到255） |
| np.uint16 | uint16_t | 无符号整数（0到65535） |
| np.uint32 | uint32_t | 无符号整数（0到4294967295） |
| np.uint64 | uint64_t | 无符号整数（0到18446744073709551615） |
| np.intp | intptr_t | 用于索引的整数，通常与索引相同 ssize_t |
| np.uintp | uintptr_t | 整数大到足以容纳指针 |
| np.float32 | float |  |
| np.float64 / np.float_ | double | 请注意，这与内置python float的精度相匹配。 |
| np.complex64 | float complex | 复数，由两个32位浮点数（实数和虚数组件）表示 |
| np.complex128 / np.complex_ | double complex | 请注意，这与内置python 复合体的精度相匹配。 |

NumPy 数字类型是dtype(数据类型)对象的实例，每个对象具有唯一的特征。 这些类型可以是np.bool_，np.float32等。

## 数据类型对象 (dtype)

数据类型对象描述了对应于数组的固定内存块的解释，取决于以下方面：

-

数据类型(整数、浮点或者 Python 对象)


-

数据大小


-

字节序(小端或大端)


-

在结构化类型的情况下，字段的名称，每个字段的数据类型，和每个字段占用的内存块部分。


-

如果数据类型是子序列，它的形状和数据类型。


字节顺序取决于数据类型的前缀<或>。<意味着编码是小端(最小有效字节存储在最小地址中)。>意味着编码是大端(最大有效字节存储在最小地址中)。

dtype可由一下语法构造：


```text
numpy.dtype(object, align, copy)
```


参数为：

-

Object：被转换为数据类型的对象。


-

Align：如果为true，则向字段添加间隔，使其类似 C 的结构体。


-

Copy? 生成dtype对象的新副本，如果为flase，结果是内建数据类型对象的引用。


## 2. 动手实践


```text
>>> import numpy as np
>>> x = np.float32(1.0)
>>> x
1.0
>>> y = np.int_([1,2,4])
>>> y
array([1, 2, 4])
>>> z = np.arange(3, dtype=np.uint8)
>>> z
array([0, 1, 2], dtype=uint8)
```


要转换数组的类型，请使用 .astype() 方法（首选）或类型本身作为函数。例如：


```text
>>> z.astype(float)
array([  0.,  1.,  2.])
>>> np.int8(z)
array([0, 1, 2], dtype=int8)
```


注意，在上面，我们使用 *Python* 的 float对象作为dtype。NumPy的人都知道`int`是指`np.int_`，`bool`意味着`np.bool_`，这`float`是`np.float_`和`complex`是`np.complex_`。其他数据类型没有Python等价物。

要确定数组的类型，请查看dtype属性：


```text
>>> z.dtype
dtype('uint8')
```


dtype对象还包含有关类型的信息，例如其位宽和字节顺序。数据类型也可以间接用于查询类型的属性，例如它是否为整数：


```text
>>> d = np.dtype(int)
>>> d
dtype('int32')

>>> np.issubdtype(d, np.integer)
True

>>> np.issubdtype(d, np.floating)
False
```
