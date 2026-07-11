---
title: "02. 读取 TXT 文件"
confluence_page_id: 183666455
confluence_url: https://wiki.suncaper.net/pages/viewpage.action?pageId=183666455
version: 1
updated_at: 2026-07-05T14:33:20.323Z
---
## 常规读取

注意： 在接下来的几种格式文件读取中，对于在 [读取 Excel 文件](https://pandas.liuzaoqi.com/doc/chapter1/%E8%AF%BB%E5%8F%96Excel%E6%96%87%E4%BB%B6.html) 中重复的参数/功能将不再整理，仅介绍常规读取功能

读取当前目录下 `Titanic.txt` 文件。

源文件：[![](https://wiki.suncaper.net/rest/documentConversion/latest/conversion/thumbnail/183666458/1)](https://wiki.suncaper.net/download/attachments/183666455/Titanic.txt?version=1&modificationDate=1783262000365&api=v2)


```text
import pandas as pd

data = pd.read_table("Titanic.txt")
```


## 含中文读取

对于 `txt` 格式，更多是带有中文的文本文件，如果直接默认读取，有可能会产生报错，因此需要读取时设置编码。

例如，读取当前目录下 `TOP250.txt` 文件。

源文件:[![](https://wiki.suncaper.net/rest/documentConversion/latest/conversion/thumbnail/183666456/1)](https://wiki.suncaper.net/download/attachments/183666455/TOP250.txt?version=1&modificationDate=1783262000347&api=v2)


```text
data = pd.read_table("TOP250.txt",encoding='gb18030')

# data = pd.read_csv("TOP250.txt",encoding='gb18030',sep = '\t') # 使用 read_csv 也可
```


## 练习

自定义一些txt 文件，读取到程序中并打印。
