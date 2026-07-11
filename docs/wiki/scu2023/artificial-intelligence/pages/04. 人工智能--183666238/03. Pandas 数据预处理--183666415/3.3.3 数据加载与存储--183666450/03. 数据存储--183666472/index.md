---
title: "03. 数据存储"
confluence_page_id: 183666472
confluence_url: https://wiki.suncaper.net/pages/viewpage.action?pageId=183666472
version: 1
updated_at: 2026-07-05T14:33:20.684Z
---
## 保存为 CSV

### 默认保存

将数据保存为 `csv` 格式至当前目录下（文件名任意）


```text
data.to_csv("out.csv",encoding = 'utf_8_sig')
```


### 指定列保存

将 [读取 Excel 文件](https://pandas.liuzaoqi.com/doc/chapter1/%E8%AF%BB%E5%8F%96Excel%E6%96%87%E4%BB%B6.html) 中读取到的数据保存为 `csv` 格式至当前目录下（文件名任意），且只保留`positionName、salary`两列


```text
data.to_csv("out.csv",encoding = 'utf_8_sig',columns=['positionName','salary'])
```


### 取消索引

将 [读取 Excel 文件](https://pandas.liuzaoqi.com/doc/chapter1/%E8%AF%BB%E5%8F%96Excel%E6%96%87%E4%BB%B6.html) 中读取到的数据保存为 `csv` 格式至当前目录下（文件名任意），且取消每一行的索引


```text
data.to_csv("out.csv",encoding = 'utf_8_sig',index = False)
```


### 标记缺失值

在上面的基础上，在保存的同时，将缺失值标记为`'数据缺失'`


```text
data.to_csv("out.csv",encoding = 'utf_8_sig',index = False,na_rep = '数据缺失')
```


## 练习

1 自己构建数据，筛选指定列数据保存为.csv 文件

## 存为 ZIP

将上面的数据保存至 `zip` 文件，解压后出现 `out.csv`


```text
compression_opts = dict(method='zip',
                        archive_name='out.csv')
data.to_csv('out.zip', index=False,
          compression=compression_opts)
```


## 保存为 Excel

将数据保存为 `xlsx` 格式至当前目录下（文件名任意）


```text
data.to_excel("test.xlsx")
```


## 保存为 JSON

将数据保存为 `json` 格式至当前目录下（文件名任意）


```text
data.to_json("out.json")
```


## 保存为 Markdown

将数据转换为 `markdown` 形式表格，这样可以直接复制进 `.md` 文件中使用


```text
data.head().to_markdown(index = None)
```


## 保存为 Html

将数据保存为 `html` 格式至当前目录下（文件名任意），并进行如下设置

-

取消行索引


- 标题居中对齐
- 列宽100
