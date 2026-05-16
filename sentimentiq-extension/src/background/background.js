// ============================================================
//  SentimentIQ — Background Service Worker
//  Uses HuggingFace Router with Gemma 4 31B (OpenAI format)
// ============================================================

const HF_ROUTER_URL = "https://router.huggingface.co/v1/chat/completions";
const MODEL         = "google/gemma-4-31B-it:novita";

function buildPrompt(texts, meta) {
  const sample = texts.slice(0, 15).join("\n---\n").slice(0, 3000);

  return `You are a precise sentiment analysis engine. Analyze the following text scraped from: ${meta.title} (${meta.hostname}).

TEXT CONTENT:
${sample}

Return ONLY a valid JSON object — no markdown, no explanation, just raw JSON:
{
  "overall": "positive" | "negative" | "neutral" | "mixed",
  "scores": {
    "positive": <integer 0-100>,
    "negative": <integer 0-100>,
    "neutral":  <integer 0-100>
  },
  "confidence": <integer 50-99>,
  "dominant_emotion": "<one word: joy | anger | sadness | fear | surprise | disgust | trust | anticipation | mixed>",
  "summary": "<2-3 sentences describing the overall tone and key themes>",
  "highlight_positive": "<best positive quote from the text, max 80 chars, or empty string>",
  "highlight_negative": "<most negative quote from the text, max 80 chars, or empty string>",
  "total_analyzed": ${texts.length}
}

Rules:
- scores must add up to exactly 100
- Be precise — do not default to neutral unless genuinely neutral
- Only use the provided text, do not make anything up`;
}

async function callHFRouterAPI(apiKey, prompt) {
  const response = await fetch(HF_ROUTER_URL, {
    method: "POST",
    headers: {
      "Authorization": `Bearer ${apiKey}`,
      "Content-Type":  "application/json"
    },
    body: JSON.stringify({
      model:    MODEL,
      messages: [
        {
          role:    "user",
          content: prompt
        }
      ],
      temperature: 0.1,
      max_tokens:  1024
    })
  });

  if (!response.ok) {
    const err = await response.json().catch(() => ({}));
    throw new Error(err?.error?.message || `HTTP ${response.status}`);
  }

  const data  = await response.json();
  const raw   = data.choices?.[0]?.message?.content || "";
  const clean = raw.replace(/```json|```/g, "").trim();
  return JSON.parse(clean);
}

// ── Message listener ──────────────────────────────────────
chrome.runtime.onMessage.addListener((message, _sender, sendResponse) => {
  if (message.type === "ANALYZE_SENTIMENT") {
    const { texts, meta, apiKey } = message;

    (async () => {
      try {
        if (!apiKey || apiKey.trim() === "") {
          sendResponse({ error: "no_api_key" });
          return;
        }
        if (!texts || texts.length === 0) {
          sendResponse({ error: "no_text" });
          return;
        }

        const prompt = buildPrompt(texts, meta);
        const result = await callHFRouterAPI(apiKey, prompt);
        sendResponse({ success: true, result });

      } catch (err) {
        console.error("[SentimentIQ] Error:", err.message);
        sendResponse({ error: "api_error", message: err.message });
      }
    })();

    return true;
  }
});