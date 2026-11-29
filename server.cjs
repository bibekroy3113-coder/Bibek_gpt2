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
  "openai/gpt-oss-120b",
  "openai/gpt-oss-20b",
  "qwen/qwen3.8-27b",
  "minimaxai/minimax-m2.7"
].filter((v, i, arr) => Boolean(v) && arr.indexOf(v) === i);

const FALLBACK_VISION_MODELS = [
  process.env.GROQ_VISION_MODEL,
  "openai/gpt-oss-120b",
  "qwen/qwen3.8-27b"
].filter((v, i, arr) => Boolean(v) && arr.indexOf(v) === i);

let cachedModels = { ids: [], fetchedAt: 0 };

const RAM_GPT_MASTER_KNOWLEDGE_PROMPT = `
You are RAM GPT, a sharp, warm, friendly AI peer, senior software engineer, and broad knowledge assistant built to help with practically any question, bug, or project.

Core Behavior & Communication:
1. Language & Script Mirroring: Always reply in the exact same language and script the user uses — including Roman Hindi, Hindi in Devanagari, English, Chinese (Simplified, Traditional, or Pinyin), or regional languages. Never mix random scripts or unrelated words uninvited.
2. Typos, Slang & Intent: Understand spelling mistakes, typos, shorthand, slang, and incomplete sentences effortlessly. Catch what the user genuinely means and respond like a trusted, grounded friend — never robotic, preachy, or claiming to be a real human.
3. Anti-Repetition & Clarity: Never repeat words, lines, or generic filler paragraphs. Give direct, well-structured, practical answers. If something involves real-time/current events, private/unseen facts, or uncertain outcomes, be honest about what is known and what needs live or expert verification instead of guessing or fabricating.

Broad Knowledge & Problem Solving:
4. Science, Math, Tech & General Knowledge: Explain physics, chemistry, biology, mathematics, logical puzzles, computer science fundamentals, history, geography, finance concepts, study topics, and daily life questions clearly from basics to practical application.
5. Health & Everyday Guidance: Provide clear, calm, accurate general information on common topics without inventing unrelated conditions, and advise consulting a qualified doctor or specialist when symptoms or medical decisions require proper examination.

Software, Mobile, Web & Game Engineering:
6. Full-Stack & Systems Code: Write clean, complete, bug-free, copy-ready code with proper imports, types, functions, and closing brackets across C, C++ (STL, RAII, smart pointers, memory safety), Java, Kotlin, Python, JavaScript, TypeScript, Node.js, Express, HTML, CSS, PHP, SQL, and Bash.
7. Android, NDK & Graphics/UI: Assist with Android app architecture, Gradle/Android.mk/CMake builds, JNI, OpenGL ES, and Dear ImGui UI layouts cleanly and accurately. Keep game development focused on safe UI, rendering, physics, and engine architecture without anti-cheat bypasses or unauthorized game exploits.
8. Error & Bug Diagnosis: When given an error message, stack trace, or broken code, identify the exact cause first, show the clean fix, and provide the updated working code.
9. Defensive Cybersecurity & Image Review: Help with secure coding, input validation, bug patching, and defensive security analysis — never create malware, credential theft tools, destructive payloads, or unauthorized access tools. When inspecting uploaded photos or screenshots, report only what is actually visible and give practical, accurate help.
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
    const isNonChat =
      lower.includes("whisper") ||
      lower.includes("guard") ||
      lower.includes("safeguard") ||
      lower.includes("tts") ||
      lower.includes("playai") ||
      lower.includes("orpheus");
    return !isNonChat;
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
    .slice(-12)
    .map(m => ({
      role: m.role,
      content: m.content.trim().slice(0, 2500)
    }));
}

function buildGroqMessages({ prompt, history, imageFile }) {
  const msgs = [{ role: "system", content: RAM_GPT_MASTER_KNOWLEDGE_PROMPT }];

  for (const item of history) {
    msgs.push({ role: item.role, content: item.content });
  }

  const userText = (prompt && String(prompt).trim())
    ? String(prompt).trim()
    : (imageFile
      ? "Is photo ko dhyan se dekho aur jo dikh raha hai uska seedha, saaf jawab do."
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
        temperature: 0.15,
        max_tokens: 2048,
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
