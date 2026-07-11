---
title: "07. 数组元素值的替换"
confluence_page_id: 183666323
confluence_url: https://wiki.suncaper.net/pages/viewpage.action?pageId=183666323
version: 1
updated_at: 2026-07-05T14:33:17.554Z
---
可使用以下的方式对数组的元素值进行替换

### 方式一：索引


```text
#利用索引可以做值的替换，把满足条件的位置的值替换成其他值
#创建数组元素值为[0,10)随机数的3行5列数组
a3 = np.random.randint(0,10,size=(3,5))
a3
Out[137]:
array([[1, 7, 1, 6, 4],
       [2, 0, 4, 4, 7],
       [0, 5, 2, 2, 9]])

#将a3数组第一行数据全部更换为0
a3[1]=0
a3
Out[140]:
array([[1, 7, 1, 6, 4],
       [0, 0, 0, 0, 0],
       [0, 5, 2, 2, 9]])

#将a3数组第一行数据更换为[1,2,3,4,5] -- 数据个数要对应
a3[1] = np.array([1,2,3,4,5])
a3
Out[142]:
array([[1, 7, 1, 6, 4],
       [1, 2, 3, 4, 5],
       [0, 5, 2, 2, 9]])
```


方式二：条件索引


![](https://wiki.suncaper.net/download/attachments/183666323/image2023-7-6_17-59-8.png?version=1&modificationDate=1783261997660&api=v2)


```text
#数组中值大于5的元素全部替换为1
a = np.array([1, 2, 3, 4, 5, 6, 7, 6, 5, 4, 3, 2, 1])
a[a > 5] = 0
a
Out[146]: array([1, 2, 3, 4, 5, 0, 0, 0, 5, 4, 3, 2, 1])

# 数组中>=3并且<=5的元素替换为0
a = np.array([1, 2, 3, 4, 5, 6, 7, 6, 5, 4, 3, 2, 1])
a[(a >= 3) & (a <= 5)] = 0
a
Out[149]: array([1, 2, 0, 0, 0, 6, 7, 6, 0, 0, 0, 2, 1])
```


注意：Python中的三元比较3<=a<=5在NumPy数组中不起作用。

### 方式三：函数

**1）np.where函数**

np.where(condition, x=None, y=None)

其中参数

- condition : numpy数组，数组元素为布尔值。
- x, y: numpy数组，其中x，y，condition必须有相同的维度。
- 函数返回值：numpy数组，满足条件返回索引对应的x的值，不满足则返回y的值。

**2) np.clip函数**

np.clip(a, a_min, a_max, out=None)

- 作用：将一个nd.array的值限制在给定的上下界, 如果元素值小于下界则将值改为下界值a_min, 同理如果大于上界，则将值改为上界值a_max
- a: 输入的nd.array
- a_min/a_max: 设定的下界/上界
- out: [可选项] 将处理后的矩阵存放在out中指定的矩阵中， 注意存放的矩阵尺寸要相同

![](https://wiki.suncaper.net/download/attachments/183666323/image2023-7-6_18-5-16.png?version=1&modificationDate=1783261997651&api=v2)


```text
# 将数组中大于5的输出1， 其他为0
a = np.array([1, 2, 3, 4, 5, 6, 7, 6, 5, 4, 3, 2, 1])
result = np.where(a >=5 , 1, 0)
result
Out[153]: array([0, 0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0])

# 将数组中<3的替换成3，>5的替换成5
a = np.array([1, 2, 3, 4, 5, 6, 7, 6, 5, 4, 3, 2, 1])
result = np.clip(a, 3, 5)
result
Out[156]: array([3, 3, 3, 4, 5, 5, 5, 5, 5, 4, 3, 3, 3])
```


#### 补充：np.where的用法

numpy.where()分两种调用方式：

1、三个参数np.where(cond,x,y)：满足条件（cond）输出x，不满足输出y

2、一个参数np.where(arry)：输出arry中‘真’值的坐标(‘真’也可以理解为非零）

1）np.where 三个参数


![](https://wiki.suncaper.net/download/attachments/183666323/image2023-7-7_23-18-32.png?version=1&modificationDate=1783261997640&api=v2)


```text
a = np.where([[True, False], [True, False]],
         [[1111, 22222], [3333, 44444]],
         [[5555, 66666], [777777, 888888]])
print(a)


b = np.where([[True, False], [True, False]],
         [[1111, 22222], [3333, 44444]],
         5)

print(b)
```


![](https://wiki.suncaper.net/download/attachments/183666323/image2023-7-7_23-18-44.png?version=1&modificationDate=1783261997632&api=v2)

同理：

![](https://wiki.suncaper.net/download/attachments/183666323/image2023-7-7_23-19-5.png?version=1&modificationDate=1783261997623&api=v2)


```text
x = np.arange(0, 9).reshape((3, 3))
d = np.where(x > 5, x, 0)
print(d)
```


2) np.where 一个参数

![](https://wiki.suncaper.net/download/attachments/183666323/image2023-7-7_23-19-50.png?version=1&modificationDate=1783261997613&api=v2)


```text
x = np.arange(0, 9).reshape((3, 3))
print(np.where(x))
```


np.where(x)输出的是八个不为0的数(为'真'的数)的坐标，第一个array[ ]是横坐标，第二个array是纵坐标，如下图所示：

![](https://wiki.suncaper.net/download/attachments/183666323/image2023-7-7_23-20-52.png?version=1&modificationDate=1783261997605&api=v2)


```text
print(x[np.where(x)])
```


同理：

![](https://wiki.suncaper.net/download/attachments/183666323/image2023-7-7_23-21-13.png?version=1&modificationDate=1783261997590&api=v2)
