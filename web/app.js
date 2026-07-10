(function () {
  "use strict";

  const conversation = document.querySelector("#conversation");
  const chatForm = document.querySelector("#chatForm");
  const messageInput = document.querySelector("#messageInput");
  const sendButton = document.querySelector("#sendButton");
  const messageTemplate = document.querySelector("#messageTemplate");
  const connectionStatus = document.querySelector("#connectionStatus");
  const quickPrompts = document.querySelector("#quickPrompts");
  const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  let sessionId = localStorage.getItem("afterSalesSessionId") || null;
  let activeController = null;
  let isStreaming = false;

  if (sessionId && !/^[A-Za-z0-9_-]{8,64}$/.test(sessionId)) {
    sessionId = null;
    localStorage.removeItem("afterSalesSessionId");
  }

  function scrollToLatest() {
    requestAnimationFrame(() => {
      conversation.scrollTop = conversation.scrollHeight;
    });
  }

  function autoSizeInput() {
    messageInput.style.height = "auto";
    messageInput.style.height = `${Math.min(messageInput.scrollHeight, 140)}px`;
  }

  function setStreaming(value) {
    isStreaming = value;
    sendButton.classList.toggle("streaming", value);
    sendButton.setAttribute("aria-label", value ? "停止生成" : "发送消息");
    messageInput.disabled = value;
  }

  function createMessage(role, text = "") {
    const article = messageTemplate.content.firstElementChild.cloneNode(true);
    const avatar = article.querySelector(".avatar");
    const meta = article.querySelector(".message-meta");
    const bubble = article.querySelector(".bubble");
    const status = article.querySelector(".message-status");

    article.classList.add(`${role}-message`);
    avatar.classList.add(`${role}-avatar`);
    bubble.classList.add(`${role}-bubble`);

    if (role === "assistant") {
      avatar.textContent = "AI";
      meta.textContent = "售后小助手";
      bubble.classList.add("markdown-body");
      bubble.innerHTML = window.safeMarkdown.render(text);
    } else {
      avatar.textContent = "我";
      meta.textContent = "你";
      bubble.textContent = text;
    }

    conversation.appendChild(article);
    scrollToLatest();
    return { article, bubble, status };
  }

  function createTypewriter(element) {
    const queue = [];
    const waiters = [];
    let renderedText = "";
    let timer = null;

    const resolveWaiters = () => {
      while (waiters.length) waiters.shift()();
    };

    const paint = () => {
      if (!queue.length) {
        if (timer) window.clearInterval(timer);
        timer = null;
        resolveWaiters();
        return;
      }
      const batchSize = reducedMotion ? queue.length : Math.max(1, Math.ceil(queue.length / 45));
      renderedText += queue.splice(0, batchSize).join("");
      element.innerHTML = window.safeMarkdown.render(renderedText);
      scrollToLatest();
    };

    return {
      push(chunk) {
        queue.push(...Array.from(chunk));
        if (!timer) timer = window.setInterval(paint, reducedMotion ? 1 : 14);
      },
      finish() {
        if (!queue.length) return Promise.resolve();
        return new Promise((resolve) => waiters.push(resolve));
      },
      flush() {
        renderedText += queue.splice(0).join("");
        element.innerHTML = window.safeMarkdown.render(renderedText);
        if (timer) window.clearInterval(timer);
        timer = null;
        resolveWaiters();
      },
      get text() {
        return renderedText + queue.join("");
      },
    };
  }

  function parseEventBlock(block) {
    let event = "message";
    const dataLines = [];
    block.split(/\r?\n/).forEach((line) => {
      if (line.startsWith("event:")) event = line.slice(6).trim();
      if (line.startsWith("data:")) dataLines.push(line.slice(5).trimStart());
    });
    if (!dataLines.length) return null;
    try {
      return { event, data: JSON.parse(dataLines.join("\n")) };
    } catch (_) {
      return { event: "error", data: { message: "服务返回了无法解析的数据。" } };
    }
  }

  async function consumeEventStream(response, onEvent) {
    const reader = response.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      buffer += decoder.decode(value || new Uint8Array(), { stream: !done });
      let separator = buffer.match(/\r?\n\r?\n/);
      while (separator && separator.index !== undefined) {
        const block = buffer.slice(0, separator.index);
        buffer = buffer.slice(separator.index + separator[0].length);
        const parsed = parseEventBlock(block);
        if (parsed) await onEvent(parsed.event, parsed.data);
        separator = buffer.match(/\r?\n\r?\n/);
      }
      if (done) break;
    }

    if (buffer.trim()) {
      const parsed = parseEventBlock(buffer);
      if (parsed) await onEvent(parsed.event, parsed.data);
    }
  }

  async function sendMessage(message) {
    if (isStreaming) {
      activeController?.abort();
      return;
    }

    quickPrompts.classList.add("hidden");
    createMessage("user", message);
    const assistant = createMessage("assistant");
    const writer = createTypewriter(assistant.bubble);
    assistant.bubble.classList.add("typing-cursor");
    assistant.status.textContent = "正在思考";
    assistant.status.classList.add("thinking");
    activeController = new AbortController();
    setStreaming(true);

    try {
      const response = await fetch("/api/chat/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
        body: JSON.stringify({ message, session_id: sessionId }),
        signal: activeController.signal,
      });

      if (!response.ok || !response.body) {
        let reason = `请求失败（${response.status}）`;
        try {
          const body = await response.json();
          reason = body.detail?.[0]?.msg || body.detail || reason;
        } catch (_) {
          // Keep the HTTP status message when the response is not JSON.
        }
        throw new Error(reason);
      }

      let receivedDelta = false;
      let doneText = "";
      await consumeEventStream(response, async (event, data) => {
        if (event === "session" && data.session_id) {
          sessionId = data.session_id;
          localStorage.setItem("afterSalesSessionId", sessionId);
        } else if (event === "status") {
          assistant.status.textContent = String(data.message || "正在处理").replace(/\.{3}$/, "");
          assistant.status.classList.add("thinking");
        } else if (event === "delta") {
          receivedDelta = true;
          assistant.status.textContent = "";
          assistant.status.classList.remove("thinking");
          writer.push(String(data.content || ""));
        } else if (event === "done") {
          doneText = String(data.content || "");
        } else if (event === "error") {
          throw new Error(data.message || "服务暂时不可用，请稍后重试。");
        }
      });

      if (!receivedDelta && doneText) writer.push(doneText);
      await writer.finish();
      assistant.bubble.classList.remove("typing-cursor");
      assistant.status.classList.remove("thinking");
      assistant.status.textContent = "回复完成";
      window.setTimeout(() => { assistant.status.textContent = ""; }, 1200);
    } catch (error) {
      writer.flush();
      assistant.bubble.classList.remove("typing-cursor");
      assistant.status.classList.remove("thinking");
      if (error.name === "AbortError") {
        assistant.status.textContent = "已停止生成";
        if (!writer.text) assistant.bubble.textContent = "已停止本次回复。";
      } else {
        const messageText = error instanceof Error ? error.message : "网络异常，请稍后重试。";
        if (writer.text) {
          assistant.status.textContent = messageText;
        } else {
          assistant.bubble.classList.add("error-bubble");
          assistant.bubble.textContent = messageText;
          assistant.status.textContent = "";
        }
      }
    } finally {
      setStreaming(false);
      activeController = null;
      messageInput.focus();
      scrollToLatest();
    }
  }

  async function checkHealth() {
    try {
      const response = await fetch("/api/health", { headers: { Accept: "application/json" } });
      if (!response.ok) throw new Error("health check failed");
      const data = await response.json();
      connectionStatus.className = data.model_configured ? "connection-status online" : "connection-status offline";
      connectionStatus.lastElementChild.textContent = data.model_configured ? "服务在线" : "需配置 API Key";
    } catch (_) {
      connectionStatus.className = "connection-status offline";
      connectionStatus.lastElementChild.textContent = "服务未连接";
    }
  }

  chatForm.addEventListener("submit", (event) => {
    event.preventDefault();
    if (isStreaming) {
      activeController?.abort();
      return;
    }
    const message = messageInput.value.trim();
    if (!message) {
      messageInput.focus();
      return;
    }
    messageInput.value = "";
    autoSizeInput();
    void sendMessage(message);
  });

  messageInput.addEventListener("input", autoSizeInput);
  messageInput.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      chatForm.requestSubmit();
    }
  });

  quickPrompts.addEventListener("click", (event) => {
    const button = event.target.closest("button[data-prompt]");
    if (!button || isStreaming) return;
    messageInput.value = button.dataset.prompt;
    chatForm.requestSubmit();
  });

  autoSizeInput();
  messageInput.focus();
  void checkHealth();
})();
