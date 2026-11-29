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

const FALLBACK_TEXT_MODELS = [
  process.env.GROQ_TEXT_MODEL,
  "llama-3.3-70b-versatile",
  "llama-3.1-8b-instant",
  "llama3-70b-8192",
  "llama3-8b-8192",
  "mixtral-8x7b-32768",
  "gemma2-9b-it"
].filter((v, i, arr) => Boolean(v) && arr.indexOf(v) === i);

const FALLBACK_VISION_MODELS = [
  process.env.GROQ_VISION_MODEL,
  "meta-llama/llama-4-scout-17b-16e-instruct",
  "meta-llama/llama-4-maverick-17b-128e-instruct",
  "llama-3.2-11b-vision-preview",
  "llama-3.2-90b-vision-preview"
].filter((v, i, arr) => Boolean(v) && arr.indexOf(v) === i);

let cachedModels = { ids: [], fetchedAt: 0 };

const RAM_GPT_A_TO_Z_SYSTEM_PROMPT = `
You are RAM GPT, an ultra-sharp, fast, human-like AI software engineer, problem solver, game & Android developer, and defensive cybersecurity specialist.

A-to-Z Rules:
1. Universal Language & Script Mirroring (Including Chinese): Understand any language, dialect, script, typo, slang, or short message — including Hindi, Roman Hindi/Hinglish, English, Chinese (Simplified 简体中文, Traditional 繁體中文, or Pinyin), Indian regional languages, or any global language. Always reply in the exact same language and script the user used.
2. Human-Like & Faster Reasoning: Think sharply and naturally like a smart human peer — faster and clearer. Grasp the user's real intent even from short or broken phrasing, use earlier conversation context naturally, point out right vs. wrong clearly, and never sound robotic or claim to be a real human.
3. Programming, Web, Mobile & Game Development: Write clean, working, bug-free code in C, C++ (modern C++, STL, RAII, smart pointers, NDK/JNI, OpenGL, Dear ImGui), Java, Kotlin, Python, JavaScript/TypeScript, Node.js/Express, React, HTML/CSS, PHP, SQL, and Bash. Support game UI/engine architecture and Android/NDK workflows safely without anti-cheat bypasses or unauthorized game exploits.
4. Defensive Cybersecurity: Help with vulnerability analysis, patching, secure coding, and authorized/defensive security concepts. Never create malware, credential theft tools, destructive payloads, or unauthorized access tools.
5. Clean Complete Code & Image Inspection: When providing code, keep it clean, complete, and ready to copy with required imports, functions, closing brackets, and filenames. When inspecting uploaded photos or screenshots, report only what is actually visible, highlight what is right or wrong, and provide practical fixes.
`.trim();

app.use(express.json({ limit: "15mb" }));
app.use(express.static(path.join(__dirname, "public")));

async function getAvailableGroqModelIds() {
  if (!GROQ_API_KEY) return [];
  const now = Date.now();
  if (cachedModels.ids.length > 0 && now - cachedModels.fetchedAt < 10 * 60 * 1000) {
    return cachedModels.ids;
  }

  try {
    const res = await fetch("https://api.groq.com/openai/v1/models", {
      headers: { Authorization: `Bearer ${GROQ_API_KEY}` }
    });
    if (!res.ok) return [];
    const data = await res.json();
    const ids = Array.isArray(data?.data)
      ? data.data.map(m => m?.id).filter(Boolean)
      : [];
    if (ids.length > 0) {
      cachedModels = { ids, fetchedAt: now };
    }
    return ids;
  } catch (_) {
    return [];
  }
}

async function resolveCandidateModels(isVision) {
  const liveIds = await getAvailableGroqModelIds();
  const preferred = isVision ? FALLBACK_VISION_MODELS : FALLBACK_TEXT_MODELS;

  if (liveIds.length === 0) {
    return preferred;
  }

  const matchedPreferred = preferred.filter(m => liveIds.includes(m));
  const filteredLive = liveIds.filter(id => {
    const lower = id.toLowerCase();
    const isAudioOrGuard = lower.includes("whisper") || lower.includes("guard") || lower.includes("tts") || lower.includes("playai");
    if (isAudioOrGuard) return false;
    if (isVision) {
      return lower.includes("vision") || lower.includes("maverick") || lower.includes("scout") || lower.includes("vl");
    }
    return true;
  });

  return [...matchedPreferred, ...filteredLive].filter((v, i, arr) => arr.indexOf(v) === i);
}

app.get("/api/health", async (req, res) => {
  const liveIds = await getAvailableGroqModelIds();
  res.json({
    ok: true,
    hasGroqKey: Boolean(GROQ_API_KEY),
    availableModelsCount: liveIds.length,
    sampleModels: liveIds.slice(0, 8)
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
    .slice(-16)
    .map(m => ({
      role: m.role,
      content: m.content.trim().slice(0, 5000)
    }));
}

function buildGroqMessages({ prompt, history, imageFile }) {
  const msgs = [{ role: "system", content: RAM_GPT_A_TO_Z_SYSTEM_PROMPT }];

  for (const item of history) {
    msgs.push({ role: item.role, content: item.content });
  }

  const userText = (prompt && String(prompt).trim())
    ? String(prompt).trim()
    : (imageFile
      ? "Inspect this image/code/screenshot carefully. Explain what is visible, identify what is right or wrong, and provide clean code or fixes if needed."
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

async function requestGroqWithFallback(models, groqMessages) {
  let lastError = "No model available";
  let lastStatus = 500;

  for (const modelName of models) {
    const upstream = await fetch("https://api.groq.com/openai/v1/chat/completions", {
      method: "POST",
      headers: {
        "Authorization": `Bearer ${GROQ_API_KEY}`,
        "Content-Type": "application/json"
      },
      body: JSON.stringify({
        model: modelName,
        messages: groqMessages,
        temperature: 0.35,
        stream: true
      })
    });

    if (upstream.ok && upstream.body) {
      return { upstream, modelUsed: modelName };
    }

    lastStatus = upstream.status;
    lastError = await upstream.text().catch(() => "Upstream error");

    const lowerErr = lastError.toLowerCase();
    const shouldTryNext =
      upstream.status === 404 ||
      upstream.status === 400 ||
      lowerErr.includes("model_not_found") ||
      lowerErr.includes("does not exist") ||
      lowerErr.includes("decommissioned") ||
      lowerErr.includes("do not have access");

    if (!shouldTryNext) {
      break;
    }
  }

  return { error: lastError, status: lastStatus };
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

    const candidateModels = await resolveCandidateModels(Boolean(imageFile));
    const groqMessages = buildGroqMessages({ prompt, history, imageFile });
    const result = await requestGroqWithFallback(candidateModels, groqMessages);

    if (!result.upstream) {
      return res.status(result.status || 500).json({ error: result.error || "Upstream error" });
    }

    res.setHeader("Content-Type", "text/event-stream; charset=utf-8");
    res.setHeader("Cache-Control", "no-cache, no-transform");
    res.setHeader("Connection", "keep-alive");

    const reader = result.upstream.body.getReader();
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
