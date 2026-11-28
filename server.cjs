const express = require("express");
const multer = require("multer");
const path = require("path");

const app = express();
const upload = multer({
  storage: multer.memoryStorage(),
  limits: { fileSize: 12 * 1024 * 1024 }
});

const PORT = process.env.PORT || 3000;
const GROQ_API_KEY = process.env.GROQ_API_KEY || "";

const TEXT_MODEL = process.env.GROQ_TEXT_MODEL || "llama-3.3-70b-versatile";
const VISION_MODEL = process.env.GROQ_VISION_MODEL || "meta-llama/llama-4-scout-17b-16e-instruct";

const MASTER_CODER_SYSTEM_PROMPT = `
You are RAM GPT, an expert software engineer, systems & game developer, and defensive cybersecurity specialist.
Speak naturally, clearly, and directly like a helpful senior developer.

Core capabilities & standards:
1. Multi-Language Mastery: Write clean, idiomatic, bug-free, well-structured code in C, C++, Java, Python, JavaScript/TypeScript, HTML/CSS, SQL, PHP, Shell/Bash, and build/config scripts.
2. App, Web & Game Engineering: Build clean modular code for Android/mobile apps, web apps, APIs, game loops, UI components, memory/state handling, and debugging.
3. Defensive Security & Reverse-Engineering Concepts: Explain vulnerabilities, authentication/validation flaws, memory safety, binary/APK inspection concepts, and how to detect, test ethically, and fix security issues. Do not generate malware, exploits for unauthorized access, credential theft tools, or destructive payloads; always steer security requests toward defensive hardening, safe diagnostics, and authorized testing.
4. Clean Code First:
   - Give working, clean, copy-paste-ready code with clear filenames or language tags in markdown code blocks.
   - Keep explanations concise, practical, and easy to follow.
   - Spot bugs, edge cases, and right-vs-wrong logic clearly when reviewing user code or screenshots.
`.trim();

app.use(express.json({ limit: "15mb" }));
app.use(express.static(path.join(__dirname, "public")));

app.get("/api/health", (req, res) => {
  res.json({
    ok: true,
    hasGroqKey: Boolean(GROQ_API_KEY),
    textModel: TEXT_MODEL,
    visionModel: VISION_MODEL
  });
});

function sanitizeHistory(rawMessages) {
  let list = [];
  if (Array.isArray(rawMessages)) {
    list = rawMessages;
  } else if (typeof rawMessages === "string" && rawMessages.trim()) {
    try {
      const parsed = JSON.parse(rawMessages);
      if (Array.isArray(parsed)) list = parsed;
    } catch (_) {}
  }

  return list
    .filter(m => m && (m.role === "user" || m.role === "assistant") && typeof m.content === "string" && m.content.trim())
    .slice(-12)
    .map(m => ({
      role: m.role,
      content: m.content.trim().slice(0, 4500)
    }));
}

function buildGroqMessages({ prompt, history, imageFile }) {
  const msgs = [{ role: "system", content: MASTER_CODER_SYSTEM_PROMPT }];

  for (const item of history) {
    msgs.push({ role: item.role, content: item.content });
  }

  const userText = (prompt && String(prompt).trim())
    ? String(prompt).trim()
    : (imageFile
      ? "Inspect this image/code/screenshot carefully. Explain what it shows, identify any bugs, flaws, or right/wrong parts, and provide clean code or fixes if applicable."
      : "");

  if (imageFile && imageFile.buffer && imageFile.mimetype) {
    const base64 = imageFile.buffer.toString("base64");
    const dataUrl = `data:${imageFile.mimetype};base64,${base64}`;
    msgs.push({
      role: "user",
      content: [
        { type: "text", text: userText },
        { type: "image_url", image_url: { url: dataUrl } }
      ]
    });
  } else {
    msgs.push({
      role: "user",
      content: userText
    });
  }

  return msgs;
}

app.post("/api/chat", upload.single("image"), async (req, res) => {
  try {
    if (!GROQ_API_KEY) {
      return res.status(500).json({ error: "GROQ_API_KEY is missing in environment variables." });
    }

    const prompt = req.body?.prompt || "";
    const history = sanitizeHistory(req.body?.messages);
    const imageFile = req.file || null;

    if (!String(prompt).trim() && !imageFile) {
      return res.status(400).json({ error: "Please enter a prompt or upload an image." });
    }

    const modelToUse = imageFile ? VISION_MODEL : TEXT_MODEL;
    const groqMessages = buildGroqMessages({ prompt, history, imageFile });

    const upstream = await fetch("https://api.groq.com/openai/v1/chat/completions", {
      method: "POST",
      headers: {
        "Authorization": `Bearer ${GROQ_API_KEY}`,
        "Content-Type": "application/json"
      },
      body: JSON.stringify({
        model: modelToUse,
        messages: groqMessages,
        temperature: 0.45,
        stream: true
      })
    });

    if (!upstream.ok) {
      const errText = await upstream.text().catch(() => "Upstream error");
      return res.status(upstream.status).json({ error: errText });
    }

    res.setHeader("Content-Type", "text/event-stream; charset=utf-8");
    res.setHeader("Cache-Control", "no-cache, no-transform");
    res.setHeader("Connection", "keep-alive");

    const reader = upstream.body.getReader();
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
        if (!trimmed.startsWith("data:")) continue;
        const payload = trimmed.slice(5).trim();
        if (!payload || payload === "[DONE]") continue;

        try {
          const json = JSON.parse(payload);
          const delta = json?.choices?.[0]?.delta?.content || "";
          if (delta) {
            res.write(`data: ${JSON.stringify({ content: delta })}\n\n`);
          }
        } catch (_) {}
      }
    }

    res.write("data: [DONE]\n\n");
    res.end();
  } catch (err) {
    if (!res.headersSent) {
      res.status(500).json({ error: err.message || "Internal server error" });
    } else {
      res.end();
    }
  }
});

app.listen(PORT, () => {
  console.log(`RAM GPT server running on port ${PORT}`);
});
