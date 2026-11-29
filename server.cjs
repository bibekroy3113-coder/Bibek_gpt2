const express = require("express");
const multer = require("multer");
const path = require("path");
const fs = require("fs");

const app = express();
const upload = multer({
  storage: multer.memoryStorage(),
  limits: { fileSize: 10 * 1024 * 1024 }
});

const PORT = process.env.PORT || 3000;
const GROQ_API_KEY = (process.env.GROQ_API_KEY || "").trim();
const TEXT_MODEL = (process.env.GROQ_TEXT_MODEL || "llama-3.3-70b-versatile").trim();
const VISION_MODEL = (process.env.GROQ_VISION_MODEL || "meta-llama/llama-4-scout-17b-16e-instruct").trim();

const SYSTEM_PROMPT =
  "Aap RAM GPT hain — ek tez, madadgaar aur practical AI assistant. " +
  "User jis bhasha (Hindi, Hinglish, ya English) mein baat kare, usi mein seedha aur saaf jawab dein. " +
  "Agar user screenshot ya photo bheje, to usmein dikhne wale error, UI, code ya text ko dhyan se samjhein aur exact fix batayein.";

app.use(express.json({ limit: "15mb" }));
app.use(express.urlencoded({ extended: true, limit: "15mb" }));

const publicDir = path.join(__dirname, "public");
if (fs.existsSync(publicDir)) {
  app.use(express.static(publicDir));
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
    .filter(m => m.role === "user" || m.role === "assistant" || m.role === "system")
    .map(m => {
      let text = "";
      if (typeof m.content === "string") {
        text = m.content;
      } else if (Array.isArray(m.content)) {
        text = m.content
          .map(part => {
            if (typeof part === "string") return part;
            if (part && typeof part.text === "string") return part.text;
            if (part && typeof part.content === "string") return part.content;
            return "";
          })
          .filter(Boolean)
          .join("\n");
      } else if (m.content && typeof m.content === "object") {
        text =
          typeof m.content.text === "string"
            ? m.content.text
            : typeof m.content.content === "string"
            ? m.content.content
            : JSON.stringify(m.content);
      } else if (m.content !== undefined && m.content !== null) {
        text = String(m.content);
      }

      return {
        role: m.role,
        content: String(text || "").trim()
      };
    })
    .filter(m => m.content.length > 0);
}

app.get("/api/health", (_req, res) => {
  res.json({
    ok: true,
    hasGroqKey: Boolean(GROQ_API_KEY),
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

app.post("/api/chat", parseMultipartIfNeeded, async (req, res) => {
  try {
    if (!GROQ_API_KEY) {
      return res.status(500).json({ error: "GROQ_API_KEY missing on server" });
    }

    const body = req.body || {};
    const promptText = typeof body.prompt === "string" ? body.prompt.trim() : "";
    const history = normalizeHistoryMessages(body.messages);
    const hasImage = Boolean(req.file && req.file.buffer && req.file.buffer.length > 0);

    const payloadMessages = [{ role: "system", content: SYSTEM_PROMPT }];
    for (const item of history) {
      payloadMessages.push({
        role: item.role,
        content: String(item.content)
      });
    }

    if (hasImage) {
      const mimeType = req.file.mimetype || "image/jpeg";
      const base64Data = req.file.buffer.toString("base64");
      const dataUrl = `data:${mimeType};base64,${base64Data}`;
      const userQuestion =
        promptText ||
        "Is screenshot/photo mein jo bhi problem, error ya text dikh raha hai usko samjhein aur seedha fix batayein.";

      payloadMessages.push({
        role: "user",
        content: [
          { type: "text", text: userQuestion },
          { type: "image_url", image_url: { url: dataUrl } }
        ]
      });
    } else {
      if (!promptText) {
        return res.status(400).json({ error: "Prompt is required" });
      }
      payloadMessages.push({
        role: "user",
        content: promptText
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
  const indexFile = path.join(publicDir, "index.html");
  if (fs.existsSync(indexFile)) {
    res.sendFile(indexFile);
  } else {
    res.status(404).send("Not found");
  }
});

app.listen(PORT, () => {
  console.log(`RAM GPT server running on port ${PORT}`);
});
