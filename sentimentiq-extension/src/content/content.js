// ============================================================
//  SentimentIQ — Content Script
//  Runs on every page. Scrapes visible text content.
//  Listens for messages from the popup.
// ============================================================

/**
 * Site-specific selectors for known platforms.
 * Falls back to generic selectors for unknown sites.
 */
const SITE_SELECTORS = {

  "amazon.com": [
    "[data-hook='review-body']",
    "[data-hook='review-title']"
  ],

  "reddit.com": [
    "[data-testid='comment']",
    "shreddit-comment",
    "[slot='comment']"
  ],

  "youtube.com": [
    "ytd-comment-renderer #content-text",
    "#description-text"
  ],

  "twitter.com": ["[data-testid='tweetText']"],
  "x.com":       ["[data-testid='tweetText']"],

  "instagram.com": [
    "article span",
    "div[role='button'] span"
  ],

  "facebook.com": [
    "[data-ad-preview='message']",
    "[data-testid='post_message']"
  ],

  // fallback for any other site
  "default": [
    ".review", ".reviews",
    ".comment", ".comments",
    "[class*='review']",
    "[class*='comment']",
    "[class*='testimonial']",
    "article p",
    "main p"
  ]
};

/**
 * Pick the right selectors based on current hostname.
 */
function getSelectors(hostname) {
  for (const [domain, selectors] of Object.entries(SITE_SELECTORS)) {
    if (domain !== "default" && hostname.includes(domain)) {
      // combine site-specific + generic for better coverage
      return [...selectors, ...SITE_SELECTORS.default];
    }
  }
  return SITE_SELECTORS.default;
}

/**
 * Main scraper — extracts visible text from the page.
 * Returns an array of clean text strings.
 */
function scrapeText() {
  const hostname  = window.location.hostname;
  const selectors = getSelectors(hostname);

  const seen   = new Set();  // avoid duplicates
  const chunks = [];

  // 1. Try targeted selectors first
  for (const selector of selectors) {
    try {
      document.querySelectorAll(selector).forEach(el => {
        const text = el.innerText?.trim();
        if (text && text.length >= 20 && !seen.has(text)) {
          seen.add(text);
          chunks.push(text);
        }
      });
    } catch (_) {
      // invalid selector — skip silently
    }
  }

  // 2. If we didn't find enough, walk the DOM manually
  if (chunks.length < 5) {
    const walker = document.createTreeWalker(
      document.body,
      NodeFilter.SHOW_TEXT,
      {
        acceptNode(node) {
          const parent = node.parentElement;
          if (!parent) return NodeFilter.FILTER_REJECT;

          // skip scripts, styles, nav, header, footer
          const tag = parent.tagName.toUpperCase();
          if (["SCRIPT","STYLE","NOSCRIPT","NAV","FOOTER","HEADER"].includes(tag))
            return NodeFilter.FILTER_REJECT;

          // skip hidden elements
          const style = window.getComputedStyle(parent);
          if (style.display === "none" || style.visibility === "hidden")
            return NodeFilter.FILTER_REJECT;

          return NodeFilter.FILTER_ACCEPT;
        }
      }
    );

    let node;
    while ((node = walker.nextNode())) {
      const text = node.textContent.trim();
      if (text.length >= 40 && !seen.has(text)) {
        seen.add(text);
        chunks.push(text);
      }
    }
  }

  // 3. Cap at 120 chunks to keep API payload reasonable
  return chunks.slice(0, 120);
}

/**
 * Grab basic page metadata for context.
 */
function getPageMeta() {
  return {
    title:    document.title || "",
    url:      window.location.href,
    hostname: window.location.hostname
  };
}

// ── Message listener ─────────────────────────────────────
// Popup sends "SCRAPE_PAGE" → we respond with scraped text
chrome.runtime.onMessage.addListener((message, _sender, sendResponse) => {
  if (message.type === "SCRAPE_PAGE") {
    const texts = scrapeText();
    const meta  = getPageMeta();
    sendResponse({ texts, meta, count: texts.length });
  }
  return true; // keeps channel open for async response
});