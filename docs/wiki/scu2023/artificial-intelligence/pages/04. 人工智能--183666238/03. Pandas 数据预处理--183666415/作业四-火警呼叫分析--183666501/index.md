---
title: "作业四-火警呼叫分析"
confluence_page_id: 183666501
confluence_url: https://wiki.suncaper.net/pages/viewpage.action?pageId=183666501
version: 1
updated_at: 2026-07-05T14:33:21.582Z
---
## 1）准备数据集

[![](https://wiki.suncaper.net/rest/documentConversion/latest/conversion/thumbnail/183666502/1)](https://wiki.suncaper.net/download/attachments/183666501/sf-fire-calls.txt?version=1&modificationDate=1783262001600&api=v2)

## 2) 数据分析

完成以下的数据分析。


1）过滤CallType == 'Medical Incident', 并只打印"IncidentNumber", "AvailableDtTm", "CallType" 三个字段

2）过滤掉CallType为空的数据，并统计唯一CallType的个数

3）过滤掉CallType为空的数据，显示所有的CallType并去重

4）重命名Delay为ResponseDelayedinMins，并过滤出延误大于5分钟的记录，只打印ResponseDelayedinMins字段

5）转换CallDate->IncidentDate、WatchDate->OnWatchDate、AvailableDtTm->AvailableDtTS为日期格式，并删除掉行AvailableDtTm

6）显示所有有事故的年份，并按照年份从小到到排序

7）过滤CallType为空的记录，并统计每种CallType的类型总数并按照顺序倒排

8) 打印2018年份所有的CallType，并去重

9) 2018年的哪个月份有最高的火警

10) San Francisco的哪个neighborhood在2018年发生的火灾次数最多？

11) San Francisco的哪个neighborhood在2018年响应最慢？

12) 2018年的哪一周的火警次数最多

13) 数据集中任意值之间有关联（correlation）吗（考虑非数字字段如何处理）？
