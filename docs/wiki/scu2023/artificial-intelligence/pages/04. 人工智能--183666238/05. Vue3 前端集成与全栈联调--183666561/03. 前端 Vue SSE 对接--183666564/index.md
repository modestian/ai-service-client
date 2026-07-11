---
title: "03. 前端 Vue SSE 对接"
confluence_page_id: 183666564
confluence_url: https://wiki.suncaper.net/pages/viewpage.action?pageId=183666564
version: 3
updated_at: 2026-07-09T15:17:08.715Z
---
后端流式接口已经就位，前端只做一件事：**把 SSE 流读出来，渲染成 Markdown 打字机**。

## 一、起项目


```text
npm create vite@latest agent-web -- --template vue
cd agent-web
npm install markdown-it dompurify
npm run dev
```


浏览器打开 `[http://localhost:5173/](http://localhost:5173/)`，能看到 Vite 默认页就行。

-

`markdown-it`：Markdown 渲染


-

`dompurify`：XSS 消毒（`v-html` 必配）


后端地址不要硬编码，根目录新建 `.env.development`：

```text
VITE_API_BASE=http://127.0.0.1:8000
```

>

Vite 只暴露 `VITE_` 开头的变量，通过 `import.meta.env.VITE_API_BASE` 读取。改完 `.env` 要重启 `npm run dev`，它不热重载环境变量。

最终新增两个文件：

```text
src/
├── utils/sse.js           # SSE 解析器
└── components/ChatBox.vue # 对话组件
```

## 二、为什么用 fetch 而不是 EventSource

浏览器自带的 `EventSource` 是 SSE 的官方客户端，两行就能用，但三个硬伤：只支持 GET（长文本、多轮历史没法传）、不支持自定义 header（`Authorization` 塞不进去）、不能优雅中断（只有 `close()`）。

所以真实项目都用 `fetch` + 手动读流。上一章后端已经准备好 POST 版本的 `/api/chat/stream/agent`。

## 三、读流：核心逻辑

后端推过来的每条消息都是 JSON：


```text
event: tool_call
data: {"text":"调用 query_weather，入参 {'city': '北京'}"}

event: message
data: {"text":"## 北"}

event: message
data: {"text":"京天气\n\n- 晴"}

event: done
data: {"text":""}
```


**为什么 data 是 JSON 而不是裸文本？** 因为 Markdown 里全是换行，而 SSE 的消息分隔符恰好也是 `\n\n`。裸文本推送会把流截断。JSON 编码后 `\n` 变成字面量 `\\n`，天然安全，前端 `JSON.parse` 自动还原。OpenAI 的流式接口也是这么做的。

前端拿到的不是完整消息，而是**任意切开的二进制碎片** —— 一次 `read()` 可能给你半条消息，也可能给你三条。所以要：

1.

用 buffer 攒着，按 `\n\n` 切出完整消息


1.

每条消息解析出 `event` 和 `data`


```text
src/utils/sse.js：

/** 解析单条 SSE 消息 → { event, data } */
function parseMessage(raw) {
  const lines = raw.split('\n');
  let event = 'message';
  const dataLines = [];

  for (const line of lines) {
    if (line.startsWith('event:')) {
      event = line.slice(6).trim();
    } else if (line.startsWith('data:')) {
      dataLines.push(line.slice(5).replace(/^ /, ''));
    }
  }

  return { event, data: dataLines.join('\n') };
}

/** 读取 SSE 流，逐条回调 */
export async function readSSE(response, onMessage) {
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';

  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });

      const parts = buffer.split('\n\n');
      buffer = parts.pop();          // 最后一段可能残缺，留到下一轮

      for (const part of parts) {
        if (part.trim()) onMessage(parseMessage(part));
      }
    }
  } finally {
    reader.releaseLock();
  }
}
```


两个不能省的细节：

-

**`{ stream: true }`** —— 一个中文字 3 字节，被切在两个 chunk 之间会解成 `�`。加上它，`TextDecoder` 会留着半个字符等下一块。


-

**`buffer = parts.pop()`** —— `split('\n\n')` 的最后一段大概率是下一条消息的开头，不能当完整消息处理。


## 四、Markdown 渲染

#### 四、渲染：Markdown 才是模型的真实输出

模型回复长这样：


```text
上海当前的天气情况如下：
- **天气状况**：多云
- **温度**：22°C
```


直接 `{{ answer }}` 就是一堆 `-` 和 `**`。必须渲染。


```text
import MarkdownIt from 'markdown-it';
import DOMPurify from 'dompurify';

const md = new MarkdownIt({ breaks: true, linkify: true });

const rendered = computed(() => {
  if (!answer.value) return '';
  // 模型常常在列表/标题前漏掉空行，markdown-it 不认，补上
  const fixed = answer.value
    .replace(/([^\n])\n(\s*[-*+]\s)/g, '$1\n\n$2')   // 列表
    .replace(/([^\n])\n(#{1,6}\s)/g, '$1\n\n$2');    // 标题
  return DOMPurify.sanitize(md.render(fixed));
});
```


**三个必配项**：

-

**`breaks: true`** —— 单个 `\n` 渲染成 `<br>`。LLM 常用单换行分行，不开会全挤成一段。


-

**正则补空行** —— Markdown 规范要求列表和上一段之间有空行。模型输出经常没有，`markdown-it` 就当普通文本处理，`-` 和 `**` 全部原样显示。这是最容易踩的坑。


-

**`DOMPurify.sanitize()`** —— `v-html` 有 XSS 风险，模型输出可能被 prompt injection 污染。


流式下每来一片就重新 `md.render()` 一次。听起来浪费，但 Markdown 解析是毫秒级，实测完全够用。渲染中途的 Markdown 可能残缺（比如代码块没闭合），`markdown-it` 会容错，不会崩。

## 五、Vue 组件


```text
<template>
  <div class="chat">
    <h1>AI 智能对话</h1>

    <div class="box" ref="boxRef">
      <!-- 工具调用过程 -->
      <div v-for="(log, i) in toolLogs" :key="i" class="tool" :class="log.type">
        {{ log.type === 'call' ? '🔧' : '✅' }} {{ log.text }}
      </div>

      <!-- 模型回答（Markdown 渲染） -->
      <div v-if="answer" class="answer markdown" v-html="rendered"></div>
      <span v-if="streaming" class="cursor">▋</span>

      <div v-if="error" class="error">{{ error }}</div>
      <div v-if="!answer && !toolLogs.length && !error" class="hint">
        试试问：北京天气怎么样
      </div>
    </div>

    <div class="input-area">
      <input v-model="question" :disabled="streaming" @keyup.enter="send" placeholder="请输入问题...">
      <button v-if="!streaming" @click="send">发送</button>
      <button v-else class="stop" @click="stop">停止</button>
    </div>
  </div>
</template>

<script setup>
import { ref, computed, nextTick, onUnmounted } from 'vue';
import MarkdownIt from 'markdown-it';
import DOMPurify from 'dompurify';
import { readSSE } from '../utils/sse';

const API_BASE = import.meta.env.VITE_API_BASE;
const md = new MarkdownIt({ breaks: true, linkify: true });

const question = ref('');
const answer = ref('');
const toolLogs = ref([]);
const error = ref('');
const streaming = ref(false);
const boxRef = ref(null);

// Markdown 渲染 + XSS 消毒
const rendered = computed(() => DOMPurify.sanitize(md.render(answer.value)));

let controller = null;

const scrollDown = async () => {
  await nextTick();
  if (boxRef.value) boxRef.value.scrollTop = boxRef.value.scrollHeight;
};

const send = async () => {
  const q = question.value.trim();
  if (!q || streaming.value) return;

  answer.value = '';
  toolLogs.value = [];
  error.value = '';
  streaming.value = true;
  controller = new AbortController();

  try {
    const res = await fetch(`${API_BASE}/api/chat/stream/agent`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question: q }),
      signal: controller.signal,
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);

    await readSSE(res, ({ event, data }) => {
      const { text } = JSON.parse(data);   // 统一 parse，换行自动还原

      if (event === 'message') {
        answer.value += text;
        scrollDown();
      } else if (event === 'tool_call') {
        toolLogs.value.push({ type: 'call', text });
        scrollDown();
      } else if (event === 'tool_result') {
        toolLogs.value.push({ type: 'result', text });
        scrollDown();
      } else if (event === 'error') {
        error.value = text;
      }
    });
  } catch (e) {
    if (e.name !== 'AbortError') error.value = `对话出错：${e.message}`;
  } finally {
    streaming.value = false;
    controller = null;
  }
};

const stop = () => controller?.abort();

onUnmounted(() => controller?.abort());
</script>

<style scoped>
.chat { max-width: 800px; margin: 50px auto; padding: 0 20px; font-family: system-ui, sans-serif; }
h1 { font-size: 22px; margin-bottom: 16px; color: #303133; }

.box {
  height: 460px; padding: 20px; margin-bottom: 16px;
  border: 1px solid #e0e0e0; border-radius: 8px;
  background: #fff; overflow-y: auto; line-height: 1.6; font-size: 14px;
}

.cursor { color: #409eff; animation: blink 1s step-end infinite; }
@keyframes blink { 50% { opacity: 0; } }

.tool {
  padding: 8px 12px; margin-bottom: 8px; border-radius: 6px;
  font-size: 13px; font-family: Consolas, monospace;
}
.tool.call { background: #fff7e6; border-left: 3px solid #faad14; color: #874d00; }
.tool.result { background: #f6ffed; border-left: 3px solid #52c41a; color: #135200; }

.error {
  padding: 12px; border-radius: 6px; font-size: 13px;
  background: #fff2f0; border-left: 3px solid #ff4d4f; color: #a8071a;
}

.hint { color: #999; text-align: center; line-height: 420px; user-select: none; }

.input-area { display: flex; gap: 10px; }
.input-area input {
  flex: 1; padding: 12px 16px; font-size: 14px; outline: none;
  border: 1px solid #e0e0e0; border-radius: 6px; transition: border-color .2s;
}
.input-area input:focus { border-color: #409eff; }
.input-area input:disabled { background: #f5f5f5; }

.input-area button {
  padding: 12px 24px; font-size: 14px; color: #fff; cursor: pointer;
  background: #409eff; border: none; border-radius: 6px;
}
.input-area button:hover { background: #337ecc; }
.input-area .stop { background: #ff4d4f; }
.input-area .stop:hover { background: #d9363e; }
</style>

<!-- Markdown 样式不能用 scoped，v-html 生成的元素没有 scope 属性 -->
<style>
.markdown {
  color: #333;
  text-align: left;
}
.markdown ul, .markdown ol {
  margin: 8px 0;
  padding-left: 24px;
  list-style: disc;
}
.markdown h1, .markdown h2, .markdown h3 { margin: 16px 0 8px; font-weight: 600; }
.markdown h1 { font-size: 20px; }
.markdown h2 { font-size: 18px; }
.markdown h3 { font-size: 16px; }
.markdown p { margin: 8px 0; }
.markdown ul, .markdown ol { margin: 8px 0; padding-left: 24px; }
.markdown li { margin: 4px 0; }
.markdown strong { font-weight: 600; color: #000; }
.markdown code {
  padding: 2px 6px; border-radius: 3px; font-size: 13px;
  background: #f5f5f5; font-family: Consolas, monospace; color: #d63200;
}
.markdown pre {
  padding: 12px; margin: 12px 0; border-radius: 6px;
  background: #282c34; color: #abb2bf; overflow-x: auto;
}
.markdown pre code { background: none; color: inherit; padding: 0; }
.markdown table { border-collapse: collapse; margin: 12px 0; width: 100%; }
.markdown th, .markdown td { border: 1px solid #e0e0e0; padding: 8px 12px; text-align: left; }
.markdown th { background: #fafafa; font-weight: 600; }
.markdown blockquote {
  margin: 12px 0; padding: 8px 16px;
  border-left: 4px solid #409eff; background: #f0f7ff; color: #666;
}
</style>
```


`src/App.vue` 换成：


```text
<template>
  <ChatBox />
</template>

<script setup>
import ChatBox from './components/ChatBox.vue';
</script>

<style>
* { margin: 0; padding: 0; box-sizing: border-box; }
body { background: #f5f7fa; }
</style>
```


顺手删掉 `src/style.css` 和 `src/components/HelloWorld.vue`，`main.js` 里的 `import './style.css'` 也一并删掉。

### 组件里的四个关键点

**事件分流** —— `message` 追加到答案，`tool_call` / `tool_result` 推进工具日志数组，界面自然分成两块。上一章后端定义的事件类型，前端一一对应。

**`JSON.parse(data)`** —— 后端用 `json.dumps` 编码，前端 `JSON.parse` 解码。换行、引号、特殊符号全都不用操心，也不用手动 `replace`。

**中断** —— `fetch` 传 `signal: controller.signal`，点"停止"就 `controller.abort()`。被中断时 `fetch` 会 reject 一个 `AbortError`，catch 里必须过滤掉，不然会误报错误。组件卸载时也要 abort，否则用户切走了流还挂着。

**Markdown 样式不能写在 `<style scoped>` 里** —— `v-html` 生成的 DOM 没有 Vue 的 `data-v-xxx` 属性，scoped 选择器匹配不上。所以单独开一个非 scoped 的 `<style>` 块。

## 六、跑起来

两个终端：


```text
# 后端
cd agent_api && uvicorn main:app --reload --port 8000

# 前端
cd agent-web && npm run dev
```


打开 `[http://localhost:5173/](http://localhost:5173/)`，输入"北京天气怎么样"：


```text
🔧 调用 query_weather，入参 {'city': '北京'}      ← 黄卡片
✅ query_weather 返回 晴,25°C,微风                 ← 绿卡片

北京天气                                          ← 渲染成 <h2>

· 天气状况：晴                                    ← 渲染成 <ul>
· 温度：25°C
· 风力：微风

适合外出活动。▋                                   ← 逐字冒出
```


Markdown 实时渲染，工具调用过程可见，用户不再对着 loading 干等。
