// ============================================================
//  SentimentIQ — Popup Script
// ============================================================

const settingsToggle  = document.getElementById("settings-toggle");
const settingsPanel   = document.getElementById("settings-panel");
const apiKeyInput     = document.getElementById("api-key-input");
const saveKeyBtn      = document.getElementById("save-key-btn");
const keyStatus       = document.getElementById("key-status");
const noKeyWarning    = document.getElementById("no-key-warning");
const analyzeBtn      = document.getElementById("analyze-btn");
const analyzeAgainBtn = document.getElementById("analyze-again-btn");
const errorBackBtn    = document.getElementById("error-back-btn");
const loadingSub      = document.getElementById("loading-sub");

const views = {
  idle:    document.getElementById("view-idle"),
  loading: document.getElementById("view-loading"),
  results: document.getElementById("view-results"),
  error:   document.getElementById("view-error")
};

function showView(name) {
  Object.entries(views).forEach(([key, el]) => {
    el.classList.toggle("hidden", key !== name);
    el.classList.toggle("active", key === name);
  });
}

const COLORS = {
  positive: "#4ecca3",
  negative: "#ff6584",
  neutral:  "#6c63ff",
  mixed:    "#ffc107"
};

const EMOJIS = {
  positive: "😊",
  negative: "😞",
  neutral:  "😐",
  mixed:    "🤔"
};

// ============================================================
//  SETTINGS
// ============================================================

settingsToggle.addEventListener("click", () => {
  settingsPanel.classList.toggle("hidden");
});

chrome.storage.local.get(["apiKey", "model"], ({ apiKey, model }) => {
  if (apiKey) {
    apiKeyInput.value = apiKey;
    noKeyWarning.classList.add("hidden");
  } else {
    noKeyWarning.classList.remove("hidden");
  }
  if (model) {
    const modelSelect = document.getElementById("model-select");
    if (modelSelect) modelSelect.value = model;
  }
});

saveKeyBtn.addEventListener("click", () => {
  const key = apiKeyInput.value.trim();

  if (!key || key.trim() === "") {
    showKeyStatus("❌ Please enter a valid API key", "error");
    return;
  }

  const modelSelect = document.getElementById("model-select");
  const model = modelSelect ? modelSelect.value : "";

  chrome.storage.local.set({ apiKey: key, model: model }, () => {
    showKeyStatus("✅ Key saved!", "success");
    noKeyWarning.classList.add("hidden");
    setTimeout(() => settingsPanel.classList.add("hidden"), 1200);
  });
});

function showKeyStatus(msg, type) {
  keyStatus.textContent = msg;
  keyStatus.className   = type;
  keyStatus.classList.remove("hidden");
  setTimeout(() => keyStatus.classList.add("hidden"), 3000);
}

// ============================================================
//  MAIN FLOW
// ============================================================

analyzeBtn.addEventListener("click", startAnalysis);
analyzeAgainBtn.addEventListener("click", () => showView("idle"));
errorBackBtn.addEventListener("click", () => showView("idle"));

async function startAnalysis() {
  const { apiKey, model } = await chrome.storage.local.get(["apiKey", "model"]);

  if (!apiKey) {
    noKeyWarning.classList.remove("hidden");
    settingsPanel.classList.remove("hidden");
    return;
  }

  showView("loading");
  loadingSub.textContent = "Scraping page content…";

  try {
    // 1. Get active tab
    const [tab] = await chrome.tabs.query({
      active: true,
      currentWindow: true
    });

    // 2. Inject content script manually
    await chrome.scripting.executeScript({
      target: { tabId: tab.id },
      files:  ["src/content/content.js"]
    });

    // 3. Small delay to let content script load
    await new Promise(resolve => setTimeout(resolve, 500));

    // 4. Scrape the page
    loadingSub.textContent = "Reading reviews and comments…";
    const scrapeResult = await chrome.tabs.sendMessage(tab.id, {
      type: "SCRAPE_PAGE"
    });

    if (!scrapeResult || scrapeResult.texts.length === 0) {
      showError("No readable text found. Try scrolling down to load reviews first.");
      return;
    }

    // 5. Call AI API
    loadingSub.textContent = `Analyzing ${scrapeResult.count} text chunks…`;
    const analysisResult = await chrome.runtime.sendMessage({
      type:   "ANALYZE_SENTIMENT",
      texts:  scrapeResult.texts,
      meta:   scrapeResult.meta,
      apiKey: apiKey,
      model:  model || "gemini-2.0-flash"
    });

    if (analysisResult.error) {
      handleError(analysisResult);
      return;
    }

    displayResults(analysisResult.result, scrapeResult);

  } catch (err) {
    console.error("[SentimentIQ] Error:", err);
    showError("Something went wrong. Try refreshing the page first then analyze again.");
  }
}

// ============================================================
//  DISPLAY RESULTS
// ============================================================

function displayResults(result, scrapeResult) {
  const overall = result.overall || "neutral";
  const color   = COLORS[overall];
  const emoji   = EMOJIS[overall];

  document.getElementById("result-badge").innerHTML =
    `<span class="badge ${overall}">${emoji} ${overall}</span>`;

  document.getElementById("result-confidence").textContent =
    `Confidence: ${result.confidence}%`;

  const bars = [
    { label: "😊 Positive", key: "positive", color: COLORS.positive },
    { label: "😞 Negative", key: "negative", color: COLORS.negative },
    { label: "😐 Neutral",  key: "neutral",  color: COLORS.neutral  }
  ];

  document.getElementById("result-bars").innerHTML = bars.map(b => `
    <div class="bar-row">
      <span class="bar-label">${b.label}</span>
      <div class="bar-track">
        <div class="bar-fill"
             style="width:${result.scores[b.key]}%;background:${b.color}">
        </div>
      </div>
      <span class="bar-pct">${result.scores[b.key]}%</span>
    </div>
  `).join("");

  document.getElementById("result-emotion").textContent =
    `Dominant emotion: ${result.dominant_emotion}`;

  document.getElementById("result-summary").textContent =
    result.summary;

  let highlightsHTML = "";
  if (result.highlight_positive) {
    highlightsHTML += `
      <div class="highlight-item pos">
        "${result.highlight_positive}"
      </div>`;
  }
  if (result.highlight_negative) {
    highlightsHTML += `
      <div class="highlight-item neg">
        "${result.highlight_negative}"
      </div>`;
  }
  document.getElementById("result-highlights").innerHTML = highlightsHTML;

  document.getElementById("result-meta").textContent =
    `Analyzed ${result.total_analyzed} snippets • ${scrapeResult.meta.hostname}`;

  showView("results");
}

// ============================================================
//  ERROR HANDLING
// ============================================================

function handleError(result) {
  const messages = {
    no_api_key: "No API key found. Click ⚙️ to add your Gemini API key.",
    no_text:    "No readable text found. Try scrolling to load content first.",
    api_error:  `API error: ${result.message}`
  };
  showError(messages[result.error] || "An unexpected error occurred.");
}

function showError(msg) {
  document.getElementById("error-msg").textContent = msg;
  showView("error");
}