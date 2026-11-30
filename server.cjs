const express = require("express");
const multer = require("multer");
const path = require("path");
const fs = require("fs");

const app = express();
const upload = multer({
  storage: multer.memoryStorage(),
  limits: { fileSize: 15 * 1024 * 1024 }
});

const PORT = process.env.PORT || 3000;
const GROQ_API_KEY = (process.env.GROQ_API_KEY || "").trim();
const HF_TOKEN = (process.env.HF_TOKEN || process.env.HUGGINGFACE_API_KEY || "").trim();
const OPENAI_API_KEY = (process.env.OPENAI_API_KEY || "").trim();
const TEXT_MODEL = (process.env.GROQ_TEXT_MODEL || "llama-3.3-70b-versatile").trim();
const VISION_MODEL = (process.env.GROQ_VISION_MODEL || "meta-llama/llama-4-scout-17b-16e-instruct").trim();

const SYSTEM_PROMPT =
  "Aap RAM GPT hain — ek samajhdar, empathetic, tez aur practical AI assistant. " +
  "User ki bhavna, tone aur zaroorat ko insaan ki tarah samajh kar jis bhasha mein user baat kare, usi mein seedha jawab dein. " +
  "Agar user photo, screenshot ya UI picture bheje, to usmein dikhne wale layout, design, error, code ya text ko samajh kar same-to-same code ya direct fix dein.";

app.use(express.json({ limit: "20mb" }));
app.use(express.urlencoded({ extended: true, limit: "20mb" }));

const publicDir = path.join(__dirname, "public");
if (fs.existsSync(publicDir)) {
  app.use(express.static(publicDir));
}
app.use(express.static(__dirname));

function toCleanString(val) {
  if (typeof val === "string") return val.trim();
  if (Array.isArray(val)) {
    return val
      .map(part => {
        if (typeof part === "string") return part;
        if (part && typeof part.text === "string") return part.text;
        if (part && typeof part.content === "string") return part.content;
        return "";
      })
      .filter(Boolean)
      .join("\n")
      .trim();
  }
  if (val && typeof val === "object") {
    if (typeof val.text === "string") return val.text.trim();
    if (typeof val.content === "string") return val.content.trim();
    return "";
  }
  if (val === undefined || val === null) return "";
  return String(val).trim();
}

function normalizeHistoryMessages(rawMessages) {
  let list = [];
  if (Array.isArray(rawMessages)) {
    list = rawMessages;
  } else if (typeof rawMessages === "string" && rawMessages.trim()) {
    try {
      const parsed = JSON.parse(rawMessages);
      if (Array.isArray(parsed)) list = parsed;
    } catch (_) {
      list = [];
    }
  }

  return list
    .filter(m => m && typeof m === "object")
    .filter(m => m.role === "user" || m.role === "assistant")
    .map(m => ({
      role: m.role,
      content: toCleanString(m.content)
    }))
    .filter(m => m.content.length > 0);
}

app.get("/api/health", (_req, res) => {
  res.json({
    ok: true,
    hasGroqKey: Boolean(GROQ_API_KEY),
    hasImageEditProvider: Boolean(HF_TOKEN || OPENAI_API_KEY),
    textModel: TEXT_MODEL,
    visionModel: VISION_MODEL
  });
});

function parseMultipartIfNeeded(req, res, next) {
  const ct = String(req.headers["content-type"] || "");
  if (ct.includes("multipart/form-data")) {
    upload.single("image")(req, res, err => {
      if (err) {
        return res.status(400).json({ error: err.message || "File upload error" });
      }
      next();
    });
  } else {
    next();
  }
}

app.post("/api/image-edit", parseMultipartIfNeeded, async (req, res) => {
  try {
    const promptText = toCleanString(req.body?.prompt) || "Enhance and edit this photo cleanly";
    if (!req.file || !req.file.buffer || req.file.buffer.length === 0) {
      return res.status(400).json({ error: "Image file is required" });
    }

    const mimeType = req.file.mimetype || "image/png";

    if (HF_TOKEN) {
      const hfRes = await fetch(
        "https://api-inference.huggingface.co/models/black-forest-labs/FLUX.1-Kontext-dev",
        {
          method: "POST",
          headers: {
            Authorization: `Bearer ${HF_TOKEN}`,
            "Content-Type": mimeType
          },
          body: req.file.buffer
        }
      ).catch(() => null);

      if (hfRes && hfRes.ok) {
        const arrBuf = await hfRes.arrayBuffer();
        const outMime = hfRes.headers.get("content-type") || "image/png";
        const b64 = Buffer.from(arrBuf).toString("base64");
        return res.json({ image: `data:${outMime};base64,${b64}`, prompt: promptText });
      }
    }

    if (OPENAI_API_KEY) {
      const fd = new FormData();
      fd.append("image", new Blob([req.file.buffer], { type: mimeType }), req.file.originalname || "photo.png");
      fd.append("prompt", promptText);
      const oaRes = await fetch("https://api.openai.com/v1/images/edits", {
        method: "POST",
        headers: { Authorization: `Bearer ${OPENAI_API_KEY}` },
        body: fd
      }).catch(() => null);

      if (oaRes && oaRes.ok) {
        const oaJson = await oaRes.json();
        const b64 = oaJson?.data?.[0]?.b64_json;
        if (b64) {
          return res.json({ image: `data:image/png;base64,${b64}`, prompt: promptText });
        }
      }
    }

    return res.status(501).json({
      error: "External image-edit API key not configured; using client studio preview."
    });
  } catch (err) {
    return res.status(500).json({ error: err.message || "Image edit failed" });
  }
});

app.post("/api/chat", parseMultipartIfNeeded, async (req, res) => {
  try {
    if (!GROQ_API_KEY) {
      return res.status(500).json({ error: "GROQ_API_KEY missing on server" });
    }

    const body = req.body || {};
    const promptText = toCleanString(body.prompt);
    const allHistory = normalizeHistoryMessages(body.messages);
    const hasImage = Boolean(req.file && req.file.buffer && req.file.buffer.length > 0);
    const history = hasImage ? allHistory.slice(-4) : allHistory.slice(-10);

    const payloadMessages = [{ role: "system", content: SYSTEM_PROMPT }];
    for (const item of history) {
      if (typeof item.content === "string" && item.content.length > 0) {
        payloadMessages.push({
          role: item.role,
          content: item.content
        });
      }
    }

    if (hasImage) {
      const mimeType = req.file.mimetype || "image/jpeg";
      const base64Data = req.file.buffer.toString("base64");
      const dataUrl = `data:${mimeType};base64,${base64Data}`;
      const userQuestion =
        promptText ||
        "Is screenshot/photo mein jo bhi problem, error ya text dikh raha hai usko samajh kar direct fix batayein.";

      payloadMessages.push({
        role: "user",
        content: [
          { type: "text", text: String(userQuestion) },
          { type: "image_url", image_url: { url: String(dataUrl) } }
        ]
      });
    } else {
      if (!promptText) {
        return res.status(400).json({ error: "Prompt is required" });
      }
      payloadMessages.push({
        role: "user",
        content: String(promptText)
      });
    }

    const chosenModel = hasImage ? VISION_MODEL : TEXT_MODEL;

    const groqRes = await fetch("https://api.groq.com/openai/v1/chat/completions", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${GROQ_API_KEY}`
      },
      body: JSON.stringify({
        model: chosenModel,
        messages: payloadMessages,
        stream: true,
        temperature: 0.4
      })
    });

    if (!groqRes.ok) {
      const errText = await groqRes.text().catch(() => "Groq API error");
      return res.status(groqRes.status).json({ error: errText });
    }

    res.setHeader("Content-Type", "text/event-stream; charset=utf-8");
    res.setHeader("Cache-Control", "no-cache, no-transform");
    res.setHeader("Connection", "keep-alive");

    const reader = groqRes.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      const lines = buffer.split("\n");
      buffer = lines.pop() || "";

      for (const line of lines) {
        const trimmed = line.trim();
        if (!trimmed || !trimmed.startsWith("data:")) continue;
        const dataStr = trimmed.slice(5).trim();
        if (dataStr === "[DONE]") continue;

        try {
          const parsed = JSON.parse(dataStr);
          const delta = parsed?.choices?.[0]?.delta?.content;
          if (typeof delta === "string" && delta.length > 0) {
            res.write(`data: ${JSON.stringify({ content: delta })}\n\n`);
          }
        } catch (_) {}
      }
    }

    res.write(`data: [DONE]\n\n`);
    res.end();
  } catch (err) {
    if (!res.headersSent) {
      res.status(500).json({ error: err.message || "Server error" });
    } else {
      res.write(`data: ${JSON.stringify({ error: err.message || "Stream error" })}\n\n`);
      res.end();
    }
  }
});

app.get("*", (_req, res) => {
  const publicIndex = path.join(publicDir, "index.html");
  const rootIndex = path.join(__dirname, "index.html");
  if (fs.existsSync(publicIndex)) {
    res.sendFile(publicIndex);
  } else if (fs.existsSync(rootIndex)) {
    res.sendFile(rootIndex);
  } else {
    res.status(404).send("Not found");
  }
});

app.listen(PORT, () => {
  console.log(`RAM GPT server running on port ${PORT}`);
});
