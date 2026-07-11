---
title: "01. SVD(奇异值分解)简述"
confluence_page_id: 183666397
confluence_url: https://wiki.suncaper.net/pages/viewpage.action?pageId=183666397
version: 1
updated_at: 2026-07-05T14:33:19.146Z
---
## **奇异值分解就是在低维空间中寻找最接近原矩阵**![](https://www.zhihu.com/equation?tex=A)**的低维矩阵**![](https://www.zhihu.com/equation?tex=M) ,说白了就是数据降维。

奇异值分解是一种十分重要但又难以理解的矩阵处理技术，据人工智能的大牛吴恩达老师所说，在机器学习中是最重要的分解没有之一的存在。那么，奇异值分解到底是在干什么呢？

矩阵 A 表示的是高维数据，通常情况下高维数据分布并不是雨露均沾的，而往往是厚此薄彼，集中分布在某些维度上，如下图

![](https://wiki.suncaper.net/download/attachments/183666397/image2022-7-9_10-37-4.png?version=1&modificationDate=1783261999341&api=v2)

虽然原始数据的的确确是二维数据，但是其实主要集中分布在直线 L (一维空间)附近，在这里，SVD(奇异值分解)其实就是在寻找直线 L，然后将数据映射到直线 L上，实现数据降维的过程，即如下图

![](https://wiki.suncaper.net/download/attachments/183666397/image2022-7-9_10-37-51.png?version=1&modificationDate=1783261999320&api=v2)

于是，通过SVD(奇异值分解)，就可以利用降维后的数据近似地替代原始数据。所以，**SVD(奇异值分解)其实就是在寻找数据分布的主要维度，将原始的高维数据映射到低维子空间中实现数据降维。**

数学上来说，若一 ![](https://www.zhihu.com/equation?tex=m%5Ctimes%7Bn%7D) 矩阵 A,其秩为 ![](https://www.zhihu.com/equation?tex=r) ,通过奇异值分解可求一个低秩矩阵![](https://wiki.suncaper.net/download/thumbnails/183666397/image2022-7-9_10-38-44.png?version=1&modificationDate=1783261999304&api=v2)![](https://wiki.suncaper.net/download/attachments/183666397/image2022-7-9_10-39-3.png?version=1&modificationDate=1783261999298&api=v2) ，在弗罗贝尼乌斯范数意义下最接近原矩阵 A。弗罗贝尼乌斯范数定义如下：

![](https://wiki.suncaper.net/download/attachments/183666397/image2022-7-9_10-39-31.png?version=1&modificationDate=1783261999292&api=v2)

显然，两个矩阵各个元素越接近，弗罗贝尼乌斯范数就越接近，而矩阵的秩 ![](https://www.zhihu.com/equation?tex=r) 表示矩阵的维度，所以通俗来讲，截断**奇异值分解就是在低维空间中寻找最接近原矩阵** A **的低维矩阵** M。

奇异值分解定义为

![](https://wiki.suncaper.net/download/attachments/183666397/image2022-7-9_10-39-52.png?version=1&modificationDate=1783261999284&api=v2)

其中，矩阵 ![](https://www.zhihu.com/equation?tex=U) 中列向量 ![](https://www.zhihu.com/equation?tex=u_j) 为左奇异向量；矩阵 ![](https://www.zhihu.com/equation?tex=S) 为奇异值矩阵，是对角阵， ![](https://www.zhihu.com/equation?tex=s_j) 为第 ![](https://www.zhihu.com/equation?tex=j) 个奇异值；矩阵 ![](https://www.zhihu.com/equation?tex=V) 中列向量 ![](https://www.zhihu.com/equation?tex=v_j) 为右奇异向量。于是矩阵 ![](https://www.zhihu.com/equation?tex=A) 可以展开成

![](https://wiki.suncaper.net/download/attachments/183666397/image2022-7-9_10-40-16.png?version=1&modificationDate=1783261999260&api=v2)

**重点来了，截断奇异值分解就是通过保留(3)式中前** ![](https://www.zhihu.com/equation?tex=k) **项，即截留前** ![](https://www.zhihu.com/equation?tex=k+) **个奇异值，在** ![](https://www.zhihu.com/equation?tex=k) **维空间中寻找最接近原矩阵** ![](https://www.zhihu.com/equation?tex=A) **的低维矩阵** ![](https://www.zhihu.com/equation?tex=M) ，即

![](https://wiki.suncaper.net/download/attachments/183666397/image2022-7-9_10-40-39.png?version=1&modificationDate=1783261999240&api=v2)

SVD(奇异值分解)一个重要的应用就是图像压缩存储，因为数字图像本身就是个矩阵，通过一个近似的低秩矩阵替代原矩阵，可以大大减少存储量，如下例子所示：

![](https://wiki.suncaper.net/download/attachments/183666397/image2022-7-9_10-41-5.png?version=1&modificationDate=1783261999224&api=v2)

于是，原图可以用低秩矩阵替代：

![](https://wiki.suncaper.net/download/attachments/183666397/image2022-7-9_10-41-17.png?version=1&modificationDate=1783261999213&api=v2)

可以看到，只需保留10个秩，图像大致轮廓基本呈现，那增加截留的秩数,则

![](https://wiki.suncaper.net/download/attachments/183666397/image2022-7-9_10-41-30.png?version=1&modificationDate=1783261999202&api=v2)

可以看到，截留50个秩原图基本复现，那继续增大秩数,则

![](https://wiki.suncaper.net/download/attachments/183666397/image2022-7-9_10-41-43.png?version=1&modificationDate=1783261999194&api=v2)

此时， ![](https://www.zhihu.com/equation?tex=k%3D80) ,跟原图已经几乎没有差别，但是存储消耗只有原图的一半。

当然，图像压缩存储并不是直接由于近似替代矩阵 ![](https://www.zhihu.com/equation?tex=M) 是低秩的。因为矩阵 ![](https://www.zhihu.com/equation?tex=M) 跟原矩阵 ![](https://www.zhihu.com/equation?tex=A) 大小是相同的，直接存储 ![](https://www.zhihu.com/equation?tex=M) 并没有节省存储。但是低秩矩阵 ![](https://www.zhihu.com/equation?tex=M) 只需要少量 ![](https://www.zhihu.com/equation?tex=u_j) 和 ![](https://www.zhihu.com/equation?tex=v_j) ,所以实际上是通过存储少量 ![](https://www.zhihu.com/equation?tex=u_j) 和 ![](https://www.zhihu.com/equation?tex=v_j)来替代原矩阵 ![](https://www.zhihu.com/equation?tex=A) 来节省存储。

### 示例代码：


```text
def image_compress(channel, percent):
    U, sigma, V_T = np.linalg.svd(channel)
    m = U.shape[0]
    n = V_T.shape[0]

    new_channel = np.zeros((m, n))

    for k in range(len(sigma)):
        new_channel = new_channel + sigma[k] * np.dot(U[:, k].reshape(m, 1), V_T[k, :].reshape(1, n))
        if float(k) / len(sigma) > percent:
            new_channel[new_channel < 0] = 0
            new_channel[new_channel > 255] = 255
            break

    return np.rint(new_channel).astype('uint8')
```
