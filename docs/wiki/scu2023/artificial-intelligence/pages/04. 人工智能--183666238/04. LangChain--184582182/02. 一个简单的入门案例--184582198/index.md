---
title: "02. 一个简单的入门案例"
confluence_page_id: 184582198
confluence_url: https://wiki.suncaper.net/pages/viewpage.action?pageId=184582198
version: 1
updated_at: 2026-07-07T16:26:52.518Z
---
想象一下，如果每次与LLM对话，你都得手动组装复杂的请求格式，就像手工艺人重复打磨零件。做简单样品还行，但要建一座“LLM应用大厦”，你需要一条工业化生产线。LangChain 就是这条生产线。本章，我们将搭建这条生产线上的第一个工作站，并让它流畅地运转起来。

![](https://wiki.suncaper.net/download/attachments/184582198/Gemini_Generated_Image_fcaff8fcaff8fcaf.png?version=1&modificationDate=1783441612564&api=v2)

## 2.1 获取并安全保管你的“钥匙”：API Key

要和LLM（我们的超级实习生）对话，你需要一个专属的“身份凭证”，也就是 API Key。你可以把它想象成进入实习生物联网办公区的“门禁卡”。

### 一步步获取 API Key（以阿里云百炼/通义千问为例）

1. **前往官方平台**：访问[百炼控制台](https://bailian.console.aliyun.com/)（这是开发者平台，不是聊天界面）。
1. **注册/登录**：完成账号注册和登录。
1. **创建密钥**：在左侧菜单选择“API-KEY管理”，点击“创建API Key”。
1. **复制并妥善保管**：系统会生成一串字符。**【极其重要】** 这个Key只会出现一次，请立即复制并保存到安全的地方。

### 🛡️ 最佳实践：使用 `.env` 文件加载 Key

**千万不要直接把Key写在代码里！** 如果你把带有Key的代码上传到GitHub，机器人会在几分钟内扫描到并耗尽你的账户额度。 在开发中，我们通常使用 `.env` 文件来管理环境变量。 **第一步：安装 dotenv 库**


```text
pip install python-dotenv
```


**第二步：在你的项目根目录下创建一个名为 `.env` 的文件** 在文件中写入你的密钥和接口地址（注意：等号两边不要加空格，不要加引号）


```text
API_KEY=sk-你的真实密钥在这里
BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
```


*(提醒：如果你使用Git，请务必将 `.env` 添加到 `.gitignore` 文件中，防止它被上传。)*

**第三步：在代码中安全读取**


```text
import os
from dotenv import load_dotenv
# 加载 .env 文件中的环境变量
load_dotenv()
# 读取环境变量
api_key = os.getenv("API_KEY")
base_url = os.getenv("BASE_URL")
```


这样做的好处是：你的代码可以安全分享，别人只需要自己建一个 `.env` 文件填入自己的Key就能运行。

## 2.2 搭建你的“LangChain 工作室”

只需安装几个核心包，就能搭建好基础环境：


```text
pip install langchain langchain-openai
```


- `langchain`：核心框架，定义了所有“工作站”的标准接口。
- `langchain-openai`：专门对接 OpenAI 兼容接口（如通义千问、DeepSeek等）的适配器。

## 2.3 你的第一个 LangChain 程序

让我们把第一个程序放到显微镜下，理解每一行背后的“为什么”。


```text
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

# 1. 加载环境变量中的 API Key 和 Base URL
load_dotenv()

# 2. 初始化大模型对象（相当于雇佣实习生并登记信息）
chatLLM = ChatOpenAI(
    api_key=os.getenv("API_KEY"),             # 身份凭证
    base_url=os.getenv("BASE_URL"),           # 实习生物联网办公区地址
    model="qwen-plus",                        # 指定雇佣哪位实习生（模型名称）
    temperature=0.7,                          # 实习生的“发散思维”程度
    max_tokens=1000                           # 实习生最多能写多少字
)

# 3. 定义你的问题
question = "你好啊，请用一句话介绍你自己。"

# 4. 调用模型并获取回复
# invoke() 是 LangChain 中统一的执行方法，意思是“把这个问题丢给模型处理”
response = chatLLM.invoke(question)

# 5. 打印结果（response 是一个复杂对象，.content 包含了纯文本回复）
print(response.content)
```


运行这段代码，如果一切顺利，你会在控制台看到实习生的回复，比如：“你好！我是一个大型语言模型，致力于为你提供信息和帮助。”

## 2.4 核心参数速查

![](https://wiki.suncaper.net/download/attachments/184582198/Gemini_Generated_Image_f6jwsrf6jwsrf6jw.png?version=1&modificationDate=1783441612539&api=v2)

在初始化 `ChatOpenAI` 时，有几个关键参数控制着模型的行为：


| 参数 | 作用 | 建议值与说明 |
| --- | --- | --- |
| `model` | 指定要调用的具体大模型名称 | 如 `qwen-plus`, `gpt-4o`, `deepseek-chat` 等 |
| `temperature` | 控制生成文本的“随机性/创意度” | **0.0 - 0.3**：适合事实问答、代码生成（严谨稳定） **0.7 - 1.0**：适合创意写作、头脑风暴（发散活跃） |
| `max_tokens` | 限制模型单次回复的最大长度 | 根据任务定：短回复设 256，长文章设 2048。太短会导致话没说完被截断。 |

**恭喜你！** 你已经成功搭建了第一个 LangChain 工作站，并完成了与超级实习生的第一次正式对话。在下一章，我们将深入探讨 LangChain 的核心组件，看看如何把简单的对话升级为复杂的自动化流水线。
