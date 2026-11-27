export const config = {
  maxDuration: 300,
};

export default async function handler(req, res) {
  res.setHeader("Access-Control-Allow-Origin", "*");
  res.setHeader("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
  res.setHeader("Access-Control-Allow-Headers", "Content-Type, Authorization");

  if (req.method === "OPTIONS") {
    return res.status(204).end();
  }

  if (req.method !== "POST") {
    return res.status(405).json({
      error: { message: "Method not allowed", type: "invalid_request_error" },
    });
  }

  try {
    const body = typeof req.body === "string" ? JSON.parse(req.body) : req.body || {};

    const authHeader = req.headers["authorization"] || "";
    const apiKey =
      String(authHeader).replace(/^Bearer\s+/i, "").trim() || process.env.NVIDIA_API_KEY;

    if (!apiKey) {
      return res.status(401).json({
        error: { message: "Missing NVIDIA NIM API key", type: "authentication_error" },
      });
    }

    const nimBaseUrl = (process.env.NIM_BASE_URL || "https://integrate.api.nvidia.com/v1").replace(
      /\/+$/,
      ""
    );
    const model = body.model || process.env.DEFAULT_MODEL || "meta/llama-3.1-70b-instruct";
    const stream = Boolean(body.stream);

    const nimPayload = {
      model,
      messages: sanitizeMessages(body.messages || []),
      stream,
    };

    if (typeof body.temperature === "number") nimPayload.temperature = body.temperature;
    if (typeof body.top_p === "number") nimPayload.top_p = body.top_p;
    if (typeof body.max_tokens === "number") nimPayload.max_tokens = body.max_tokens;
    if (Array.isArray(body.stop) && body.stop.length > 0) nimPayload.stop = body.stop;
    if (typeof body.presence_penalty === "number") nimPayload.presence_penalty = body.presence_penalty;
    if (typeof body.frequency_penalty === "number") nimPayload.frequency_penalty = body.frequency_penalty;

    applyThinkingConfig(body, nimPayload, model);

    const nimResponse = await fetch(`${nimBaseUrl}/chat/completions`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "Authorization": `Bearer ${apiKey}`,
        "Accept": stream ? "text/event-stream" : "application/json",
      },
      body: JSON.stringify(nimPayload),
    });

    if (!nimResponse.ok) {
      const errorText = await nimResponse.text();
      return res.status(nimResponse.status).json({
        error: {
          message: `NVIDIA NIM error (${nimResponse.status}): ${errorText}`,
          type: "upstream_error",
          code: nimResponse.status,
        },
      });
    }

    const completionId = `chatcmpl-${crypto.randomUUID().replace(/-/g, "")}`;
    const created = Math.floor(Date.now() / 1000);

    if (stream && nimResponse.body) {
      res.writeHead(200, {
        "Content-Type": "text/event-stream; charset=utf-8",
        "Cache-Control": "no-cache, no-transform",
        "Connection": "keep-alive",
      });

      const keepAlive = setInterval(() => {
        try {
          res.write(": keep-alive\n\n");
        } catch {}
      }, 10000);

      const reader = nimResponse.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      let sentRole = false;
      let isThinking = false;

      try {
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;

          buffer += decoder.decode(value, { stream: true });
          const lines = buffer.split("\n");
          buffer = lines.pop() || "";

          for (const rawLine of lines) {
            const line = rawLine.trim();
            if (!line || !line.startsWith("data:")) continue;
            const dataStr = line.slice(5).trim();

            if (dataStr === "[DONE]") {
              if (isThinking) {
                res.write(
                  `data: ${JSON.stringify(
                    makeChunk(completionId, created, model, 0, { content: "\n</think>\n\n" }, null)
                  )}\n\n`
                );
                isThinking = false;
              }
              res.write("data: [DONE]\n\n");
              clearInterval(keepAlive);
              res.end();
              return;
            }

            let parsed;
            try {
              parsed = JSON.parse(dataStr);
            } catch {
              continue;
            }

            const choice = parsed?.choices?.[0];
            if (!choice) continue;

            const delta = choice.delta || {};
            const chunkId = parsed.id || completionId;
            const chunkCreated = parsed.created || created;
            const chunkModel = parsed.model || model;
            const idx = choice.index ?? 0;

            const reasoningPiece =
              typeof delta.reasoning_content === "string"
                ? delta.reasoning_content
                : typeof delta.reasoning === "string"
                ? delta.reasoning
                : null;
            const contentPiece = typeof delta.content === "string" ? delta.content : null;

            if (reasoningPiece !== null && reasoningPiece.length > 0) {
              const outDelta = {};
              if (!sentRole) {
                outDelta.role = delta.role || "assistant";
                sentRole = true;
              }
              outDelta.content = (!isThinking ? "<think>\n" : "") + reasoningPiece;
              outDelta.reasoning_content = reasoningPiece;
              isThinking = true;
              res.write(
                `data: ${JSON.stringify(makeChunk(chunkId, chunkCreated, chunkModel, idx, outDelta, null))}\n\n`
              );
            }

            if (contentPiece !== null) {
              const outDelta = {};
              if (!sentRole) {
                outDelta.role = delta.role || "assistant";
                sentRole = true;
              } else if (delta.role) {
                outDelta.role = delta.role;
              }
              outDelta.content = (isThinking ? "\n</think>\n\n" : "") + contentPiece;
              isThinking = false;
              res.write(
                `data: ${JSON.stringify(
                  makeChunk(chunkId, chunkCreated, chunkModel, idx, outDelta, choice.finish_reason ?? null)
                )}\n\n`
              );
            } else if (choice.finish_reason) {
              if (isThinking) {
                res.write(
                  `data: ${JSON.stringify(
                    makeChunk(chunkId, chunkCreated, chunkModel, idx, { content: "\n</think>\n\n" }, null)
                  )}\n\n`
                );
                isThinking = false;
              }
              res.write(
                `data: ${JSON.stringify(
                  makeChunk(chunkId, chunkCreated, chunkModel, idx, {}, choice.finish_reason)
                )}\n\n`
              );
            }
          }
        }

        clearInterval(keepAlive);
        res.write("data: [DONE]\n\n");
        res.end();
      } catch {
        clearInterval(keepAlive);
        res.end();
      }
      return;
    }

    const nimData = await nimResponse.json();
    return res.status(200).json(normalizeChatCompletion(nimData, completionId, created, model));
  } catch (err) {
    return res.status(500).json({
      error: { message: err?.message || "Internal proxy error", type: "proxy_error" },
    });
  }
}

function applyThinkingConfig(body, nimPayload, model) {
  let rawLevel =
    body.reasoning_effort ??
    body.thinking_level ??
    body.thinking?.level ??
    body.thinking?.effort ??
    body.reasoning?.effort ??
    (typeof body.thinking === "string" ? body.thinking : null);

  if (rawLevel === null && body.thinking && typeof body.thinking === "object") {
    if (body.thinking.type === "disabled" || body.thinking.enabled === false) rawLevel = "off";
    else if (body.thinking.type === "enabled" || body.thinking.enabled === true) rawLevel = "medium";
  } else if (typeof body.thinking === "boolean") {
    rawLevel = body.thinking ? "medium" : "off";
  }

  if (!rawLevel) return;
  const normalized = String(rawLevel).toLowerCase().trim().replace(/[_-]+/g, " ");

  const levelMap = {
    off: { enabled: false, effort: "none", budget: 0 },
    none: { enabled: false, effort: "none", budget: 0 },
    disabled: { enabled: false, effort: "none", budget: 0 },
    minimal: { enabled: true, effort: "low", budget: 1024 },
    low: { enabled: true, effort: "low", budget: 2048 },
    medium: { enabled: true, effort: "medium", budget: 4096 },
    high: { enabled: true, effort: "high", budget: 8192 },
    "extra high": { enabled: true, effort: "high", budget: 16384 },
    extrahigh: { enabled: true, effort: "high", budget: 16384 },
    xhigh: { enabled: true, effort: "high", budget: 16384 },
    max: { enabled: true, effort: "high", budget: 32768 },
  };

  const cfg = levelMap[normalized];
  if (!cfg) return;

  if (!cfg.enabled) {
    nimPayload.chat_template_kwargs = { thinking: false, enable_thinking: false };
    return;
  }

  nimPayload.reasoning_effort = cfg.effort;
  const lowerModel = model.toLowerCase();
  if (
    lowerModel.includes("qwen") ||
    lowerModel.includes("deepseek") ||
    lowerModel.includes("nemotron") ||
    lowerModel.includes("glm")
  ) {
    nimPayload.chat_template_kwargs = {
      thinking: true,
      enable_thinking: true,
      thinking_budget: cfg.budget,
    };
  }
}

function sanitizeMessages(messages) {
  return messages.map((msg) => {
    let content = msg.content;
    if (Array.isArray(content)) {
      content = content.map((p) => (typeof p === "string" ? p : p?.text || "")).join("\n");
    }
    return { role: msg.role || "user", content: content ?? "" };
  });
}

function normalizeChatCompletion(nimData, id, created, fallbackModel) {
  const choice = nimData?.choices?.[0] || {};
  const msg = choice.message || {};
  const reasoning =
    typeof msg.reasoning_content === "string"
      ? msg.reasoning_content
      : typeof msg.reasoning === "string"
      ? msg.reasoning
      : "";
  const mainContent = typeof msg.content === "string" ? msg.content : "";

  let content = mainContent;
  if (reasoning && mainContent) content = `<think>\n${reasoning}\n</think>\n\n${mainContent}`;
  else if (reasoning) content = reasoning;

  const usage = nimData?.usage || {};
  return {
    id,
    object: "chat.completion",
    created,
    model: nimData?.model || fallbackModel,
    choices: [
      {
        index: 0,
        message: {
          role: msg.role || "assistant",
          content,
          ...(reasoning ? { reasoning_content: reasoning } : {}),
        },
        finish_reason: choice.finish_reason ?? "stop",
      },
    ],
    usage: {
      prompt_tokens: usage.prompt_tokens ?? 0,
      completion_tokens: usage.completion_tokens ?? 0,
      total_tokens: usage.total_tokens ?? 0,
    },
  };
}

function makeChunk(id, created, model, index, delta, finishReason) {
  return {
    id,
    object: "chat.completion.chunk",
    created,
    model,
    choices: [{ index, delta, finish_reason: finishReason }],
  };
}
