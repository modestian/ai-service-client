---
title: "作业三 Numpy图像处理与压缩"
confluence_page_id: 183666374
confluence_url: https://wiki.suncaper.net/pages/viewpage.action?pageId=183666374
version: 1
updated_at: 2026-07-05T14:33:18.744Z
---
在这个项目中，我们将使用numpy将图片读成ndarray，并进行多种图片操作。

通过操作ndarray，我们可以完成图片切片、图片整合、图片压缩、而不需要使用OpenCV、PILLOW等专业图形库。

（后面4、5星的选做）

注意：此项目核心功能/算法只能使用numpy库完成

![](https://wiki.suncaper.net/download/attachments/183666374/face.png?version=1&modificationDate=1783261998811&api=v2)

具体需求如下：

## 1. 读取文件成为ndarray


```text
import numpy as np
from PIL import Image

face = Image.open('face.png')
im = np.array(face)

print(type(im))
# <class 'numpy.ndarray'>

print(im.dtype)
# uint8

print(im.shape)
# (768, 1024, 3)

plt.imshow(im)
plt.show()
# 使用plt展示图片

# 保存到本地
Image.fromarray(np.uint8(im_G)).save('numpy_red.png')
```


![](https://wiki.suncaper.net/download/attachments/183666374/image2022-6-30_17-43-53.png?version=1&modificationDate=1783261998946&api=v2)


读取的图片分辨率是768x1024, 三通道（红、绿、蓝），同样我们可以使用 convert('L')将图片转成灰度图片


```text
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

face = Image.open('face.png')
im = np.array(face)

im_gray = np.array(face.convert('L'))

print(type(im_gray))
# <class 'numpy.ndarray'>

print(im_gray.dtype)
# uint8

print(im_gray.shape)
# (768, 1024)

# plt.imshow() 函数被设计用于可视化二维数组数据，而不仅仅是图片。对于一个二维数组 im_gray，其中每个元素代表一个强度值，imshow 会：# 找到数组中的最小值和最大值。
# 将这个从最小到最大的范围映射到一个色彩梯度上（即 Colormap）。
# 默认的 Colormap 是 viridis，它将低值映射为深紫色，中间值映射为绿色，高值映射为亮黄色。
# 所以，你看到的彩色图像实际上是你的灰度值被 viridis Colormap “着色”后的结果。

plt.imshow(im_gray, cmap='grey')
plt.show()
# 使用plt展示图片

```


![](https://wiki.suncaper.net/download/attachments/183666374/image2022-6-30_17-43-38.png?version=1&modificationDate=1783261998957&api=v2)

## 2. 修改像素点(pixel)的值

通过（x,y）可以取得或者修改对应像素点的值


```text
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

face = Image.open('face.png')
im = np.array(face)

print(im[200, 300])
# [180 172 187]

print(type(im[200, 300]))
# <class 'numpy.ndarray'>
```


通过unpacking获得R、G、B三通道的值


```text
R, G, B = im[200, 300]

print(R)
# 180

print(G)
# 172

print(B)
# 187
```


修改R、G、B三通道的值


```text
# 通过元组
im[200, 300] = (0, 0, 0)

# 分别设置
im[100, 150, 0] = 0
im[100, 150, 1] = 0
im[100, 150, 2] = 0
```


## 3. 单通道图片生成

单通道图片即使只有R、G、B三颜色输出

## ![](https://wiki.suncaper.net/download/attachments/183666374/image2022-6-30_18-45-36.png?version=1&modificationDate=1783261998936&api=v2)

## 4. 像素反转

图像是由一个一个的像素组成的，每个像素又是由一个个不同的颜色值（OpenCV中为bgr模式）组成，其中每个颜色通道的值均为0-255。

所谓图像的颜色反转，就是将每个颜色通道值用255减去原通道值，得到一个新的颜色通道值，再重新组合成新的bgr颜色通道产生新像素而形成新的图像。举个极端的例子，比如一个纯白色像素点的值为（255，255，255），它经过颜色反转变换后形成的新的像素点为（0，0，0），也就是变成了纯黑色像素点。

![](https://wiki.suncaper.net/download/attachments/183666374/image2022-6-30_18-46-57.png?version=1&modificationDate=1783261998925&api=v2)

## 5. 减色算法

RGB图像每个颜色通道有256个色阶，所以RGB颜色空间最多可以有16777216(即256^3)种颜色。这是一个巨大的空间，一个显而易见的事实是对于大多数图像而言，这个颜色空间太大了——一千六百多万种颜色，几乎可以给全高清画质(1080p)的图像每个像素点分配一种颜色！大多数情况下，一个图像里面只有远远少得多的颜色，RGB颜色空间大量的颜色并没有利用上。也就是说，我们往往可以用少得多的颜色（几十到几百之间）完全描述一幅图像。

为什么要用更少的颜色描述同一幅图像？答案是其实很简单，更少的颜色意味着可以用更少的空间存储同一幅图像，在传输图像的时候也可以在不影响内容的前提下节省流量/带宽。举个简单的例子，如果我们可以用256种颜色来描述一副图像的话，那么每个像素只需要用1个字节存储；相比之下，RGB图像每个像素需要3个字节来存储。256色的图像可以节省66%的存储空间！当然，这个假设成立的前提是我们能够找到一组颜色来很好地代表原图像里的色彩，而这并不是一个简单的事情。

根据给定的图像计算出最优颜色组合的算法称为减色算法——顾名思义，就是减少描述图像所需要的颜色数量的算法。这类算法在计算机图形学发展的早起以及互联网兴起的时候曾引起研究人员的极大兴趣，因为它们可以帮助人们利用有限的硬件、网络资源获得最好的效果或最大的收益。在计算机图形学技术日趋成熟、互联网高度发达的今天，这些算法依然在不同的应用场合发挥着重要的作用。

提示：使用 "//" 运算符


![](https://wiki.suncaper.net/download/attachments/183666374/image2022-6-30_18-51-2.png?version=1&modificationDate=1783261998913&api=v2)

## 6. 图像二值化

图像二值化（ Image Binarization）就是将图像上的[像素](https://baike.baidu.com/item/%E5%83%8F%E7%B4%A0/95084)点的[灰度值](https://baike.baidu.com/item/%E7%81%B0%E5%BA%A6%E5%80%BC/10259111)设置为0或255，也就是将整个图像呈现出明显的黑白效果的过程。在[数字图像处理](https://baike.baidu.com/item/%E6%95%B0%E5%AD%97%E5%9B%BE%E5%83%8F%E5%A4%84%E7%90%86/5199259)中，二值图像占有非常重要的地位，图像的二值化使图像中数据量大为减少，从而能凸显出目标的轮廓。

### 灰度图：

思路：将大于128的值显示为255，小于128的值转为0

![](https://wiki.suncaper.net/download/attachments/183666374/image2022-6-30_19-0-14.png?version=1&modificationDate=1783261998903&api=v2)

另一种做法，如果值大于128，保留原来的值，如果小于128则为0

![](https://wiki.suncaper.net/download/attachments/183666374/image2022-6-30_19-3-42.png?version=1&modificationDate=1783261998892&api=v2)

### 彩色图：

设定一组RGB（58,234,55）值，打印二值化的图像

![](https://wiki.suncaper.net/download/attachments/183666374/image2022-6-30_21-30-42.png?version=1&modificationDate=1783261998882&api=v2)

## 6. 伽马矫正

伽马值（Gamma）描述了显示器在显示图像时输入信号（如数字图像文件）与其亮度输出之间的非线性关系。伽马值是一个数值，通常在 1.8 到 2.6 之间。伽马值的主要作用是校准显示器的亮度和对比度，以实现更自然、更真实的图像显示效果。

![](https://wiki.suncaper.net/download/attachments/183666374/370651573_1689047243568_thumb.png?version=1&modificationDate=1783261998804&api=v2)

伽玛在早期的 CRT 和 LCD 显示器中，与电压直接关连，是在显示器上准确重现影像的重要因素。在现今的 LCD 显示器中，就色彩亮度而言，可将伽玛视为在观看显示器时撷取数据的亮度 (输入) 与如何影响人类整体的色彩视觉 (输出) 之间的关系调节器。以技术层面来说，它是通过像素值中的色彩阴影平衡来校正影像色彩的亮度。像素值范围在 0 (黑色) 到 255 (白色) 之间，其中包含各种程度的灰色。人类的正常视力 (在非极度黑暗或极度光亮的情况下) 对于暗色调变化更为敏锐。在捕捉影像的过程中，容易错误呈现色彩，这是因为我们在捕捉原始影像时对亮度和辉度的感知产生了差异。

当将此范围应用于RGB色彩时，可在不影响色调的情况下，产生各种亮度的颜色。亮度192的红色像素为所有亮度阶级中前四分之一，而亮度10的红色像素则非常晦暗。为了产生真正的色彩，需要伽玛校正调整影像以符合人类视觉。我们的眼睛捕捉亮度的方式是不成比例的，举例来说，如果相机在极为光亮的环境中捕捉影像，人类的眼睛却只能感觉到一小部分较为明亮。处理影像时，如果未经过伽玛校正就显示于桌面上，用户会感觉此影像泛白或过亮。由于亮度不平衡的缘故，伽玛用于平衡输入的关系值符合桌面输出的成果，以建立逼真的色彩。具备各种等级的伽玛值可以平衡色彩，并能造成不同程度的成功效果。伽玛等级调整渐渐成为生产专业显示器的新兴标准，而伽玛等级 1.8 和伽玛等级 2.2 (分别用于 Mac OS 和 Windows OS) 实际上已经行之有年。

![](https://wiki.suncaper.net/download/attachments/183666374/image2022-6-30_21-39-52.png?version=1&modificationDate=1783261998872&api=v2)

[准确的伽玛 2.2 及预设 5 种伽玛值设定 (colortell.com)](https://www.colortell.com/10050.html)

使用伽马2.2或者1/2.2来处理图片

![](https://wiki.suncaper.net/download/attachments/183666374/image2022-6-30_21-41-11.png?version=1&modificationDate=1783261998851&api=v2)

## 7. 截取

使用numpy截取racoon的头

![](https://wiki.suncaper.net/download/attachments/183666374/image2022-6-30_21-47-52.png?version=1&modificationDate=1783261998838&api=v2)

## 8. 替换图像中部分

![](https://wiki.suncaper.net/download/attachments/183666374/image2022-6-30_21-59-33.png?version=1&modificationDate=1783261998823&api=v2)

## 9. α混合(alpha blending)

一幅彩色图像的每个[像素](https://so.csdn.net/so/search?q=%E5%83%8F%E7%B4%A0&spm=1001.2101.3001.7020)用**R，G，B**三个分量表示，若每个分量用8位，那么一个像素共用3X8=24位表示。
在用32位表示一个像素时，若R，G，B分别用8位表示，剩下的8位常称为α[通道](https://so.csdn.net/so/search?q=%E9%80%9A%E9%81%93&spm=1001.2101.3001.7020)(alpha channel)位。它用来表示该像素如何产生特技效果，即通常我们说的半透明。

alpha的取值一般为0到255。
为0时，表示是全透明的，即图片是看不见的。为255时，表示图片是显示原始图的。中间值即为半透明状态。
计算alpha blending时，通常的方法是将源像素的RGB值，分别与目标像素（如背景）的RGB按比例混合，最后得到一个混合后的RGB值。
方法：


```text
 ( R_src * alpha + R_dest * （256 - alpha) )/256;
```


![](https://wiki.suncaper.net/download/attachments/183666374/image2022-7-1_18-44-28.png?version=1&modificationDate=1783261999049&api=v2)

## 10. 图像反转

反转90度

## ![](https://wiki.suncaper.net/download/attachments/183666374/image2022-7-1_18-50-10.png?version=1&modificationDate=1783261999038&api=v2)

反转180度

![](https://wiki.suncaper.net/download/attachments/183666374/image2022-7-1_18-50-40.png?version=1&modificationDate=1783261999022&api=v2)

反转270度

![](https://wiki.suncaper.net/download/attachments/183666374/image2022-7-1_18-51-10.png?version=1&modificationDate=1783261999005&api=v2)

## 12. 蓝噪音采样

难度：4星


蓝噪声是指均匀分布的随机无偏噪声，在图像领域有广泛的应用，题图为梵高的名画“繁星点点The Starry Night”进行蓝噪声采样后得到的图像。生成蓝噪声的方法有很多，其中最简单的要数DART方法。

所谓**图像采样**，即在图像内选取若干个点作为采样点，用这些采样点的情况（色彩，透明度）描述该点对应的周围一个区域的整体色彩情况。

那么所谓**蓝噪声采样**，就是生成n维空间内符合蓝噪声标准的均匀分布的一系列点，对图像（n维空间数据）进行采样，以使得采样尽可能的均匀。（这里的采样不是简单的按均匀分布随机生成n维坐标值，因为这样得到的分布其均匀性并不好）

### DART方法

DART是最早的图像采样方法，通过不断生成随机点，并检测该点与所有已经接受的点之间的距离，若该点与所有已接受的点之间的距离都大于某个阈值，则将该点也加入已接受点的列表中，否则放弃该点。从DART的方法中可以推断，当已接受的点越来越多时，会导致算法运行速度变得异常缓慢，因为生成的点需要计算和所有已经接受的点之间的距离。

考虑单位面积的平面，以及距离阈值$r$,已知在平面内堆叠圆的最佳方案时类似蜂巢的正六边形摆放法，得到的最大密度为$d=\frac{1}{6} \pi \sqrt{3}$。那么理论上，单位面积内可以摆放的点的个数即 $\frac{d}{\pi r^{2}}=\frac{\sqrt{3}}{6 r^{2}}=\frac{1}{2 r^{2} \sqrt{3}}$。

考虑到已接受的点越多，增加新的点就越困难，额外设置失败计数，当连续多次生成的点都不符合要求时，终止算法。

## 11. 使用SVD奇异值图像压缩

难度：5星

利用SVD算法进行彩色图片压缩。

压缩率分别是 （50%， 25%， 10%， 1%）的效果，可以看到即使是10%，图像效果都没有明显变化。

![](https://wiki.suncaper.net/download/attachments/183666374/svd_result.png?version=1&modificationDate=1783261999063&api=v2)
