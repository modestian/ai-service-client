---
title: "01. 读取 Excel 文件"
confluence_page_id: 183666452
confluence_url: https://wiki.suncaper.net/pages/viewpage.action?pageId=183666452
version: 1
updated_at: 2026-07-05T14:33:20.262Z
---
## 默认读取

默认读取是最简单的方式，使用 `pd.read_csv('xxxx.csv')` 即可读取对应文件

现在尝试使用 `pandas` 读取当前目录下 `某招聘网站数据.csv`

[某招聘网站数据.csv](https://wiki.suncaper.net/download/attachments/183666452/%E6%9F%90%E6%8B%9B%E8%81%98%E7%BD%91%E7%AB%99%E6%95%B0%E6%8D%AE.csv?version=1&modificationDate=1783262000292&api=v2)


```text
import pandas as pd
data = pd.read_csv("某招聘网站数据.csv")
```


## 读取前 n 行

读取当前目录下 `某招聘网站数据.csv` 文件的 **前20行**


```text
data = pd.read_csv("某招聘网站数据.csv",nrows = 20)
```


## 跳过前 n 行

读取当前目录下 `某招聘网站数据.csv` 文件并 **跳过前20行**


```text
data = pd.read_csv("某招聘网站数据.csv",skiprows = [i for i in range(1,21)])
```


## 指定行读取

读取当前目录下 `某招聘网站数据.csv` 文件中全部**偶数行**


```text
data = pd.read_csv('某招聘网站数据.csv', skiprows=lambda x: (x != 0) and not x % 2)
```


思考: 如果是读取全部奇数行，或者更多满足指定条件的行呢？


 **** Expand source


```text
data = pd.read_csv('某招聘网站数据.csv', skiprows=lambda x: x % 2) #读取奇数行
```


## 指定列号读取

读取当前目录下 `某招聘网站数据.csv` 文件的第 `1、3、5` 列


```text
data = pd.read_csv("某招聘网站数据.csv",usecols = [0,2,4])
```


## 指定列名读取

读取当前目录下 `某招聘网站数据.csv` 文件的 `positionId、positionName、salary` 列


```text
data = pd.read_csv("某招聘网站数据.csv",usecols = ['positionId','positionName','salary'])
```


## 指定列匹配读取

让我们来个更难一点的，还是读取 `某招聘网站数据.csv` 文件，但现在有一个 list 中包含多个字段?

`usecols = ['positionId','test','positionName', 'test1','salary']`

如果 `usecols` 中的列名存在于 `某招聘网站数据.csv` 中，则读取。


```text
usecols = ['positionId', 'test', 'positionName', 'test1', 'salary']

data = pd.read_csv('某招聘网站数据.csv', usecols=lambda c: c in set(usecols))
```


## 读取时设置索引

读取当前目录下 `某招聘网站数据.csv` 文件，并在读取时将 `positionId` 设置为索引列


```text
data = pd.read_csv('某招聘网站数据.csv',index_col=['positionId'])
```


## 读取时设置标题

读取当前目录下 `某招聘网站数据.csv` 文件的 `positionId、positionName、salary` 列，并将标题设置为 `ID、岗位名称、薪资`


```text
data = pd.read_csv('某招聘网站数据.csv', usecols=[0,1,17],header = 0,names=['ID','岗位名称','薪资'])
```


## 读取并处理缺失值

-

读取当前目录下 `某招聘网站数据.csv` 文件，**并不将缺失值标记为 `NA`**


-

读取当前目录下 `某招聘网站数据.csv` 文件，**并将`[]`标记为缺失值**


-

读取当前目录下 `某招聘网站数据.csv` 文件，**但不处理缺失值**


```text
data = pd.read_csv('某招聘网站数据.csv', keep_default_na=False)

data = pd.read_csv('某招聘网站数据.csv',na_values=['[]'])

data = pd.read_csv("某招聘网站数据.csv",na_filter=False)
```


## 读取时设置格式

-

读取当前目录下 `某招聘网站数据.csv` 文件，并将 `positionId,companyId` 设置为字符串格式


-

读取当前目录下 `某招聘网站数据.csv` 文件，并将 `createTime` 列设置为时间


```text
data = pd.read_csv("某招聘网站数据.csv", dtype={'positionId': str,'companyId':str}) #指定字符串格式

data = pd.read_csv("某招聘网站数据.csv",parse_dates=['createTime']) #指定时间格式
```


## 分块读取

读取当前目录下 `某招聘网站数据.csv` 文件，要求返回一个可迭代对象，每次读取 10 行


```text
data = pd.read_csv("某招聘网站数据.csv", chunksize= 10)
```


思考： 为什么这么做呢，这么做有什么好处？

### 练习

1. 读取文件的最后20行数据 。
1. 读取文件的奇数行数据。
1. 读取指定字段职位id,职位名称,工作年限，学历，工作类型字段数据。
