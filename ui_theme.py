"""Obsidian Studio CSS design tokens, data-URI SVG marks, and interactive DAG HTML builders.

Contains zero top-level Streamlit calls so syntax checks and unit tests can import
this module cleanly without Streamlit installed.
"""

import base64
import html
import json
from typing import Any, Sequence


AGENT_META: list[tuple[str, str, str, str]] = [
    ("router", "ROUTER", "#22D3EE", "Plans intent & sub-queries"),
    ("retriever", "RETRIEVER", "#38BDF8", "FAISS + MMR evidence search"),
    ("analyst", "ANALYST", "#818CF8", "Drafts cited synthesis"),
    ("verifier", "VERIFIER", "#34D399", "Audits claims & [Sx] tags"),
    ("synthesizer", "SYNTHESIZER", "#A78BFA", "Polishes brief & follow-ups"),
]

# Map agents.py internal names to pipeline UI node IDs
AGENT_ROLE_TO_NODE: dict[str, str] = {
    "manager": "router",
    "researcher": "retriever",
    "analyst": "analyst",
    "reviewer": "verifier",
    "formatter": "synthesizer",
}

LIVE_DEMO_URL = "https://docs-mind-ai.streamlit.app/"
GITHUB_REPO_URL = "https://github.com/parveenxkashyap/docs-mind-ai"

_LOGO_SVG_SIDEBAR = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="28" height="28" viewBox="0 0 28 28" fill="none">'
    '<defs><linearGradient id="sbGrad" x1="2" y1="2" x2="26" y2="26" gradientUnits="userSpaceOnUse">'
    '<stop stop-color="#22D3EE"/><stop offset="1" stop-color="#818CF8"/>'
    '</linearGradient></defs>'
    '<rect x="1" y="1" width="26" height="26" rx="8" fill="#0F172A" stroke="url(#sbGrad)" stroke-width="1.5"/>'
    '<path d="M14 5L22 9.5V18.5L14 23L6 18.5V9.5L14 5Z" stroke="url(#sbGrad)" stroke-width="1.7" stroke-linejoin="round"/>'
    '<circle cx="14" cy="14" r="3.2" fill="#22D3EE"/>'
    '<path d="M14 5V10.5M22 9.5L16.8 12.4M6 9.5L11.2 12.4M14 23V17.5" stroke="#22D3EE" stroke-width="1.1" opacity="0.65"/>'
    '</svg>'
)

_LOGO_SVG_HEADER = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="32" height="32" viewBox="0 0 32 32" fill="none">'
    '<defs><linearGradient id="hdGrad" x1="3" y1="2" x2="29" y2="30" gradientUnits="userSpaceOnUse">'
    '<stop stop-color="#22D3EE"/><stop offset="0.55" stop-color="#818CF8"/><stop offset="1" stop-color="#A78BFA"/>'
    '</linearGradient></defs>'
    '<path d="M16 3L27.2 9.5V22.5L16 29L4.8 22.5V9.5L16 3Z" stroke="url(#hdGrad)" stroke-width="2" stroke-linejoin="round"/>'
    '<path d="M16 3V12.2M27.2 9.5L19.4 14M4.8 9.5L12.6 14M16 29V19.8" stroke="url(#hdGrad)" stroke-width="1.4" opacity="0.8"/>'
    '<circle cx="16" cy="16" r="4" fill="#22D3EE"/>'
    '<circle cx="16" cy="16" r="7" stroke="#A78BFA" stroke-width="1" opacity="0.45" stroke-dasharray="2 2"/>'
    '</svg>'
)


def _svg_data_uri(svg_markup: str) -> str:
    """Encode an SVG string as a base64 data URI so Streamlit's st.html() preserves it."""
    encoded = base64.b64encode(svg_markup.encode("utf-8")).decode("ascii")
    return f"data:image/svg+xml;base64,{encoded}"


SIDEBAR_LOGO_URI = _svg_data_uri(_LOGO_SVG_SIDEBAR)
HEADER_LOGO_URI = _svg_data_uri(_LOGO_SVG_HEADER)

STUDIO_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500;600&family=Space+Grotesk:wght@500;600;700&display=swap');

:root {
  --dm-bg-canvas: #080A0F;
  --dm-bg-sidebar: #0C0F16;
  --dm-bg-surface: #10141D;
  --dm-bg-elevated: #151B27;
  --dm-bg-glass: rgba(16, 20, 29, 0.78);
  --dm-bg-hover: rgba(34, 211, 238, 0.08);

  --dm-border-subtle: rgba(148, 163, 184, 0.14);
  --dm-border-default: rgba(148, 163, 184, 0.22);
  --dm-border-strong: rgba(148, 163, 184, 0.34);
  --dm-border-accent: rgba(34, 211, 238, 0.48);

  --dm-text-primary: #F8FAFC;
  --dm-text-secondary: #B4C0D2;
  --dm-text-muted: #8899AE;
  --dm-text-inverse: #080A0F;

  --dm-cyan: #22D3EE;
  --dm-sky: #38BDF8;
  --dm-indigo: #818CF8;
  --dm-violet: #A78BFA;
  --dm-emerald: #34D399;
  --dm-amber: #FBBF24;
  --dm-rose: #FB7185;

  --dm-grad-brand: linear-gradient(135deg, #22D3EE 0%, #818CF8 55%, #A78BFA 100%);
  --dm-grad-cta: linear-gradient(135deg, #06B6D4 0%, #4F46E5 100%);
  --dm-grad-surface: linear-gradient(180deg, rgba(255,255,255,0.035) 0%, rgba(255,255,255,0) 100%);
  --dm-grad-ambient:
    radial-gradient(720px circle at 10% 0%, rgba(34, 211, 238, 0.10), transparent 46%),
    radial-gradient(600px circle at 92% 4%, rgba(129, 140, 248, 0.11), transparent 48%);

  --dm-shadow-card: 0 6px 24px rgba(0, 0, 0, 0.36), inset 0 1px 0 rgba(255, 255, 255, 0.05);
  --dm-glow-cyan: 0 0 20px rgba(34, 211, 238, 0.24);
  --dm-glow-emerald: 0 0 16px rgba(52, 211, 153, 0.24);

  --dm-font-display: 'Space Grotesk', sans-serif;
  --dm-font-sans: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
  --dm-font-mono: 'JetBrains Mono', ui-monospace, monospace;

  --dm-radius-sm: 6px;
  --dm-radius-md: 10px;
  --dm-radius-lg: 14px;
  --dm-radius-pill: 999px;

  --dm-ease: cubic-bezier(0.22, 1, 0.36, 1);
  --dm-dur-fast: 150ms;
}

.stApp {
  background-color: var(--dm-bg-canvas);
  background-image:
    var(--dm-grad-ambient),
    radial-gradient(rgba(148, 163, 184, 0.055) 1px, transparent 1px);
  background-size: 100% 100%, 26px 26px;
  color: var(--dm-text-primary);
  font-family: var(--dm-font-sans);
}

.block-container {
  max-width: 1420px !important;
  padding: 0.9rem 1.75rem 6rem 1.75rem !important;
}

section[data-testid="stSidebar"] {
  background-color: var(--dm-bg-sidebar) !important;
  border-right: 1px solid var(--dm-border-subtle);
}

#MainMenu, footer { visibility: hidden; }
header[data-testid="stHeader"] {
  background: transparent !important;
  height: 2.2rem;
}

/* Bottom-pinned composer container */
div[data-testid="stBottom"] {
  background: linear-gradient(180deg, rgba(8, 10, 15, 0) 0%, rgba(8, 10, 15, 0.92) 28%, #080A0F 100%) !important;
  border-top: 1px solid rgba(148, 163, 184, 0.10);
  padding-top: 0.65rem;
}
div[data-testid="stBottom"] > div {
  background: transparent !important;
  max-width: 1420px !important;
}

::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb {
  background: rgba(148, 163, 184, 0.24);
  border-radius: 999px;
}
::-webkit-scrollbar-thumb:hover { background: rgba(34, 211, 238, 0.5); }

/* Studio Header */
.dm-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
  padding: 12px 18px;
  margin-bottom: 10px;
  background: var(--dm-bg-glass);
  backdrop-filter: blur(14px);
  border: 1px solid var(--dm-border-subtle);
  border-radius: var(--dm-radius-lg);
  box-shadow: var(--dm-shadow-card);
}
.dm-brand { display: flex; align-items: center; gap: 13px; }
.dm-logo-box {
  width: 42px; height: 42px;
  display: grid; place-items: center;
  border-radius: 11px;
  background: rgba(34, 211, 238, 0.08);
  border: 1px solid rgba(34, 211, 238, 0.30);
  box-shadow: var(--dm-glow-cyan);
  flex-shrink: 0;
}
.dm-logo-img {
  width: 28px;
  height: 28px;
  display: block;
}
.dm-title {
  margin: 0;
  font-family: var(--dm-font-display);
  font-size: 1.32rem;
  font-weight: 700;
  letter-spacing: -0.025em;
  color: var(--dm-text-primary);
  line-height: 1.15;
}
.dm-title-accent {
  background: var(--dm-grad-brand);
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
}
.dm-subtitle {
  margin: 2px 0 0 0;
  font-size: 0.79rem;
  color: var(--dm-text-secondary);
}
.dm-header-pills {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
}
.dm-status-pill {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  padding: 5px 11px;
  border-radius: var(--dm-radius-pill);
  font-family: var(--dm-font-mono);
  font-size: 0.67rem;
  font-weight: 600;
  letter-spacing: 0.06em;
  border: 1px solid var(--dm-border-subtle);
  white-space: nowrap;
}
.dm-status-ready {
  color: var(--dm-emerald);
  background: rgba(52, 211, 153, 0.09);
  border-color: rgba(52, 211, 153, 0.32);
}
.dm-status-demo {
  color: var(--dm-cyan);
  background: rgba(34, 211, 238, 0.09);
  border-color: rgba(34, 211, 238, 0.34);
}
.dm-status-idle {
  color: var(--dm-amber);
  background: rgba(251, 191, 36, 0.09);
  border-color: rgba(251, 191, 36, 0.32);
}
.dm-pulse-dot {
  width: 7px; height: 7px;
  border-radius: 50%;
  background: currentColor;
  animation: dm-pulse 2s infinite ease-in-out;
}
@keyframes dm-pulse {
  0%, 100% { opacity: 1; transform: scale(1); }
  50% { opacity: 0.42; transform: scale(0.8); }
}

/* Demo Hero Card (shown on zero-key first arrival) */
.dm-hero-card {
  display: flex;
  flex-direction: column;
  gap: 8px;
  padding: 18px 20px;
  margin-bottom: 10px;
  border-radius: var(--dm-radius-lg);
  background:
    radial-gradient(500px circle at 0% 0%, rgba(34, 211, 238, 0.14), transparent 55%),
    radial-gradient(460px circle at 100% 100%, rgba(167, 139, 250, 0.14), transparent 58%),
    var(--dm-bg-surface);
  border: 1px solid rgba(34, 211, 238, 0.28);
  box-shadow: var(--dm-shadow-card);
}
.dm-hero-kicker {
  font-family: var(--dm-font-mono);
  font-size: 0.67rem;
  font-weight: 600;
  letter-spacing: 0.09em;
  text-transform: uppercase;
  color: var(--dm-cyan);
}
.dm-hero-title {
  margin: 0;
  font-family: var(--dm-font-display);
  font-size: 1.38rem;
  font-weight: 700;
  letter-spacing: -0.02em;
  color: var(--dm-text-primary);
  line-height: 1.2;
}
.dm-hero-body {
  margin: 0;
  font-size: 0.87rem;
  line-height: 1.55;
  color: var(--dm-text-secondary);
  max-width: 72ch;
}

/* KPI Strip */
.dm-kpi-strip {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 10px;
  margin: 8px 0 12px 0;
}
.dm-kpi-tile {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 9px 14px;
  background: var(--dm-grad-surface), var(--dm-bg-surface);
  border: 1px solid var(--dm-border-subtle);
  border-radius: var(--dm-radius-md);
  box-shadow: var(--dm-shadow-card);
}
.dm-kpi-label {
  font-family: var(--dm-font-mono);
  font-size: 0.66rem;
  font-weight: 600;
  letter-spacing: 0.07em;
  text-transform: uppercase;
  color: var(--dm-text-muted);
}
.dm-kpi-value {
  font-family: var(--dm-font-display);
  font-size: 1.04rem;
  font-weight: 700;
  color: var(--dm-text-primary);
  font-variant-numeric: tabular-nums;
}

/* Bento Cards */
.dm-bento-card {
  background: var(--dm-grad-surface), var(--dm-bg-surface);
  border: 1px solid var(--dm-border-subtle);
  border-radius: var(--dm-radius-lg);
  padding: 14px 16px;
  box-shadow: var(--dm-shadow-card);
  margin-bottom: 10px;
  transition: border-color var(--dm-dur-fast) var(--dm-ease),
              transform var(--dm-dur-fast) var(--dm-ease);
}
.dm-bento-card:hover {
  border-color: var(--dm-border-accent);
}
.dm-empty-card {
  background:
    radial-gradient(420px circle at 50% 0%, rgba(34, 211, 238, 0.09), transparent 60%),
    var(--dm-bg-surface);
  border: 1px dashed rgba(148, 163, 184, 0.28);
  border-radius: var(--dm-radius-lg);
  padding: 28px 24px;
  text-align: center;
  margin: 10px 0 14px 0;
}
.dm-empty-badge {
  display: inline-flex;
  padding: 3px 10px;
  border-radius: var(--dm-radius-pill);
  font-family: var(--dm-font-mono);
  font-size: 0.66rem;
  font-weight: 600;
  letter-spacing: 0.07em;
  text-transform: uppercase;
  color: var(--dm-cyan);
  background: rgba(34, 211, 238, 0.10);
  border: 1px solid rgba(34, 211, 238, 0.30);
  margin-bottom: 10px;
}
.dm-empty-title {
  font-family: var(--dm-font-display);
  font-size: 1.15rem;
  font-weight: 700;
  color: var(--dm-text-primary);
  margin: 0 0 6px 0;
}
.dm-empty-body {
  font-size: 0.86rem;
  color: var(--dm-text-secondary);
  max-width: 56ch;
  margin: 0 auto;
  line-height: 1.55;
}
.dm-metric-label {
  font-family: var(--dm-font-mono);
  font-size: 0.66rem;
  font-weight: 600;
  letter-spacing: 0.07em;
  text-transform: uppercase;
  color: var(--dm-text-muted);
}
.dm-metric-value {
  font-family: var(--dm-font-display);
  font-size: 1.42rem;
  font-weight: 700;
  color: var(--dm-text-primary);
  font-variant-numeric: tabular-nums;
  margin-top: 4px;
}
.dm-metric-sub {
  font-size: 0.76rem;
  color: var(--dm-text-secondary);
  margin-top: 3px;
  line-height: 1.45;
}
.dm-file-row {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 8px;
  margin-bottom: 8px;
}
.dm-file-name {
  font-size: 0.85rem;
  font-weight: 600;
  color: var(--dm-text-primary);
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.dm-file-badge {
  display: inline-flex;
  padding: 2px 7px;
  border-radius: var(--dm-radius-sm);
  font-family: var(--dm-font-mono);
  font-size: 0.64rem;
  font-weight: 600;
  letter-spacing: 0.05em;
  text-transform: uppercase;
  flex-shrink: 0;
}
.dm-badge-pdf { color: #22D3EE; background: rgba(34,211,238,0.12); border: 1px solid rgba(34,211,238,0.30); }
.dm-badge-md  { color: #A78BFA; background: rgba(167,139,250,0.12); border: 1px solid rgba(167,139,250,0.30); }
.dm-badge-txt { color: #34D399; background: rgba(52,211,153,0.12); border: 1px solid rgba(52,211,153,0.30); }
.dm-progress-track {
  height: 4px;
  border-radius: 999px;
  background: rgba(148, 163, 184, 0.16);
  overflow: hidden;
  margin-top: 10px;
}
.dm-progress-fill {
  height: 100%;
  border-radius: 999px;
  background: var(--dm-grad-brand);
}

/* Citation Cards, Inline Pills & Term Highlights */
.dm-cite-card {
  background: var(--dm-bg-elevated);
  border: 1px solid var(--dm-border-subtle);
  border-left: 3px solid var(--dm-cyan);
  border-radius: var(--dm-radius-md);
  padding: 13px 15px;
  margin-bottom: 10px;
}
.dm-cite-label {
  font-family: var(--dm-font-mono);
  font-size: 0.71rem;
  font-weight: 600;
  color: var(--dm-cyan);
  margin-bottom: 6px;
}
.dm-cite-excerpt {
  font-size: 0.83rem;
  line-height: 1.6;
  color: var(--dm-text-secondary);
}
mark.dm-hl {
  background: rgba(34, 211, 238, 0.22);
  color: #E0F2FE;
  border-bottom: 1px solid rgba(34, 211, 238, 0.65);
  border-radius: 3px;
  padding: 0 2px;
}
.dm-cite-pill {
  display: inline-block;
  padding: 0 6px;
  margin: 0 2px;
  border-radius: 5px;
  font-family: var(--dm-font-mono);
  font-size: 0.71rem;
  font-weight: 600;
  text-decoration: none !important;
  color: var(--dm-cyan) !important;
  background: rgba(34, 211, 238, 0.12);
  border: 1px solid rgba(34, 211, 238, 0.34);
}
.dm-cite-invalid {
  color: var(--dm-rose) !important;
  background: rgba(251, 113, 133, 0.12);
  border-color: rgba(251, 113, 133, 0.38);
}

/* Chunk Explorer Cards */
.dm-chunk-card {
  background: var(--dm-bg-surface);
  border: 1px solid var(--dm-border-subtle);
  border-radius: var(--dm-radius-md);
  padding: 12px 14px;
  margin-bottom: 8px;
}
.dm-chunk-head {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 8px;
  margin-bottom: 6px;
}
.dm-chunk-id {
  font-family: var(--dm-font-mono);
  font-size: 0.71rem;
  font-weight: 600;
  color: var(--dm-cyan);
}
.dm-chunk-meta {
  font-family: var(--dm-font-mono);
  font-size: 0.67rem;
  color: var(--dm-text-muted);
}
.dm-chunk-body {
  font-size: 0.82rem;
  line-height: 1.55;
  color: var(--dm-text-secondary);
}

/* Verification Bar */
.dm-verdict-bar {
  display: flex;
  flex-wrap: wrap;
  gap: 7px;
  align-items: center;
  margin: 4px 0 10px 0;
}
.dm-chip {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 3px 9px;
  border-radius: var(--dm-radius-pill);
  font-family: var(--dm-font-mono);
  font-size: 0.66rem;
  font-weight: 600;
  border: 1px solid var(--dm-border-subtle);
  background: var(--dm-bg-elevated);
  color: var(--dm-text-secondary);
}
.dm-chip-emerald { color: var(--dm-emerald); border-color: rgba(52,211,153,0.34); background: rgba(52,211,153,0.09); }
.dm-chip-amber   { color: var(--dm-amber);   border-color: rgba(251,191,36,0.34); background: rgba(251,191,36,0.09); }
.dm-chip-cyan    { color: var(--dm-cyan);    border-color: rgba(34,211,238,0.34); background: rgba(34,211,238,0.09); }
.dm-chip-violet  { color: var(--dm-violet);  border-color: rgba(167,139,250,0.34); background: rgba(167,139,250,0.09); }

/* Live Agent Activity Feed */
.dm-feed-item {
  position: relative;
  padding: 9px 12px 9px 13px;
  border-left: 2px solid var(--node-color, var(--dm-border-default));
  background: rgba(21, 27, 39, 0.72);
  border-radius: 0 var(--dm-radius-md) var(--dm-radius-md) 0;
  margin-bottom: 7px;
}
.dm-feed-top {
  display: flex;
  justify-content: space-between;
  align-items: center;
  font-family: var(--dm-font-mono);
  font-size: 0.67rem;
}
.dm-feed-agent { color: var(--node-color, var(--dm-cyan)); font-weight: 600; }
.dm-feed-time  { color: var(--dm-text-muted); }
.dm-feed-body  { font-size: 0.79rem; color: var(--dm-text-secondary); margin-top: 3px; line-height: 1.45; }

/* Sidebar Mini Brand & Links */
.dm-sidebar-brand {
  display: flex; align-items: center; gap: 10px;
  padding: 2px 0 12px 0;
  border-bottom: 1px solid var(--dm-border-subtle);
  margin-bottom: 12px;
}
.dm-sidebar-logo { width: 28px; height: 28px; display: block; flex-shrink: 0; }
.dm-sidebar-title {
  font-family: var(--dm-font-display);
  font-size: 1.04rem; font-weight: 700;
  color: var(--dm-text-primary); line-height: 1.1;
}
.dm-sidebar-tag {
  font-family: var(--dm-font-mono);
  font-size: 0.63rem; color: var(--dm-cyan);
  letter-spacing: 0.06em;
}
.dm-sidebar-links {
  display: flex;
  gap: 8px;
  margin-top: 10px;
}
.dm-sidebar-link {
  flex: 1;
  text-align: center;
  padding: 6px 8px;
  border-radius: var(--dm-radius-sm);
  font-family: var(--dm-font-mono);
  font-size: 0.66rem;
  font-weight: 600;
  text-decoration: none !important;
  color: var(--dm-text-secondary) !important;
  background: var(--dm-bg-elevated);
  border: 1px solid var(--dm-border-subtle);
}
.dm-sidebar-link:hover {
  color: var(--dm-cyan) !important;
  border-color: var(--dm-border-accent);
}

/* Native Alert Card */
.dm-alert {
  padding: 10px 14px;
  border-radius: var(--dm-radius-md);
  font-size: 0.83rem;
  border: 1px solid rgba(251, 191, 36, 0.35);
  background: rgba(251, 191, 36, 0.09);
  color: var(--dm-amber);
  margin: 8px 0;
}
.dm-alert-error {
  border-color: rgba(251, 113, 133, 0.40);
  background: rgba(251, 113, 133, 0.09);
  color: var(--dm-rose);
}

/* Native Streamlit Widget Overrides */
div[data-testid="stChatMessage"] {
  background: var(--dm-bg-surface);
  border: 1px solid var(--dm-border-subtle);
  border-radius: var(--dm-radius-lg);
  padding: 13px 17px;
  margin-bottom: 11px;
  box-shadow: var(--dm-shadow-card);
}
div[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
  background: rgba(34, 211, 238, 0.05);
  border-color: rgba(34, 211, 238, 0.24);
}

/* Primary button: exclude :disabled so disabled buttons never glow */
button[kind="primary"]:not(:disabled) {
  background: var(--dm-grad-cta) !important;
  border: none !important;
  color: #FFFFFF !important;
  font-weight: 600 !important;
  border-radius: var(--dm-radius-md) !important;
  box-shadow: var(--dm-glow-cyan) !important;
  transition: transform var(--dm-dur-fast) var(--dm-ease), filter var(--dm-dur-fast) var(--dm-ease);
}
button[kind="primary"]:not(:disabled):hover {
  transform: translateY(-1px);
  filter: brightness(1.09);
}
button[kind="primary"]:disabled,
button[kind="secondary"]:disabled,
button[disabled] {
  background: #1B2230 !important;
  background-image: none !important;
  border: 1px solid rgba(148, 163, 184, 0.16) !important;
  color: #64748B !important;
  box-shadow: none !important;
  filter: none !important;
  opacity: 0.62 !important;
  cursor: not-allowed !important;
  transform: none !important;
}

button[kind="secondary"]:not(:disabled) {
  background: var(--dm-bg-elevated) !important;
  border: 1px solid var(--dm-border-subtle) !important;
  color: var(--dm-text-primary) !important;
  border-radius: var(--dm-radius-md) !important;
  transition: border-color var(--dm-dur-fast) var(--dm-ease),
              background-color var(--dm-dur-fast) var(--dm-ease),
              transform var(--dm-dur-fast) var(--dm-ease);
}
button[kind="secondary"]:not(:disabled):hover {
  border-color: var(--dm-border-accent) !important;
  background: var(--dm-bg-hover) !important;
  transform: translateY(-1px);
}

/* Popover trigger button */
div[data-testid="stPopover"] > button {
  background: var(--dm-bg-elevated) !important;
  border: 1px solid var(--dm-border-default) !important;
  border-radius: var(--dm-radius-md) !important;
  color: var(--dm-text-primary) !important;
  font-weight: 500 !important;
}
div[data-testid="stPopover"] > button:hover {
  border-color: var(--dm-cyan) !important;
  background: var(--dm-bg-hover) !important;
}

div[data-testid="stChatInput"] textarea {
  background: var(--dm-bg-elevated) !important;
  border: 1px solid var(--dm-border-default) !important;
  border-radius: var(--dm-radius-lg) !important;
  color: var(--dm-text-primary) !important;
  font-family: var(--dm-font-sans) !important;
}
div[data-testid="stChatInput"] textarea:focus {
  border-color: var(--dm-cyan) !important;
  box-shadow: 0 0 0 2px rgba(34, 211, 238, 0.20) !important;
}
button[data-baseweb="tab"] {
  font-family: var(--dm-font-display) !important;
  font-weight: 600 !important;
  color: var(--dm-text-secondary) !important;
}
button[data-baseweb="tab"][aria-selected="true"] {
  color: var(--dm-cyan) !important;
}
section[data-testid="stFileUploaderDropzone"] {
  background: var(--dm-bg-elevated) !important;
  border: 1.5px dashed var(--dm-border-default) !important;
  border-radius: var(--dm-radius-lg) !important;
}
section[data-testid="stFileUploaderDropzone"]:hover {
  border-color: var(--dm-cyan) !important;
}

@media (max-width: 960px) {
  .block-container { padding: 0.75rem 0.9rem 6rem 0.9rem !important; }
  .dm-header { flex-direction: column; align-items: flex-start; gap: 10px; }
  .dm-kpi-strip { grid-template-columns: repeat(2, 1fr); }
  .dm-hero-title { font-size: 1.18rem; }
}
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after {
    animation-duration: 0.01ms !important;
    animation-iteration-count: 1 !important;
    transition-duration: 0.01ms !important;
  }
}
</style>
"""


def default_pipeline_state() -> dict[str, dict[str, str]]:
    """Return initial idle state for the 5-node agent pipeline."""
    return {
        "router": {"status": "idle", "meta": "Ready"},
        "retriever": {"status": "idle", "meta": "Awaiting query"},
        "analyst": {"status": "idle", "meta": "Standby"},
        "verifier": {"status": "idle", "meta": "Standby"},
        "synthesizer": {"status": "idle", "meta": "Standby"},
    }


def render_sidebar_brand() -> str:
    return (
        '<div class="dm-sidebar-brand">'
        f'<img class="dm-sidebar-logo" src="{SIDEBAR_LOGO_URI}" alt="DocMind logo" width="28" height="28" />'
        '<div>'
        '<div class="dm-sidebar-title">DocMind</div>'
        '<div class="dm-sidebar-tag">V2 · RAG STUDIO</div>'
        '</div>'
        '</div>'
    )


def render_sidebar_links() -> str:
    return (
        '<div class="dm-sidebar-links">'
        f'<a class="dm-sidebar-link" href="{LIVE_DEMO_URL}" target="_blank" rel="noopener">Live App ↗</a>'
        f'<a class="dm-sidebar-link" href="{GITHUB_REPO_URL}" target="_blank" rel="noopener">GitHub ↗</a>'
        '</div>'
    )


def render_header(indexed: bool = False, file_count: int = 0, demo_mode: bool = False) -> str:
    if demo_mode:
        pill_class = "dm-status-demo"
        pill_text = f"DEMO WORKSPACE · {int(file_count)} DOCS"
    elif indexed:
        pill_class = "dm-status-ready"
        pill_text = f"INDEX READY · {int(file_count)}"
    else:
        pill_class = "dm-status-idle"
        pill_text = "AWAITING DOCS"

    return (
        '<div class="dm-header">'
        '<div class="dm-brand">'
        '<div class="dm-logo-box">'
        f'<img class="dm-logo-img" src="{HEADER_LOGO_URI}" alt="DocMind Studio logo" width="28" height="28" />'
        '</div>'
        '<div>'
        '<h1 class="dm-title">DocMind <span class="dm-title-accent">Studio</span></h1>'
        '<p class="dm-subtitle">Grounded RAG &amp; 5-agent verification workbench over your documents</p>'
        '</div>'
        '</div>'
        '<div class="dm-header-pills">'
        f'<div class="dm-status-pill {pill_class}"><span class="dm-pulse-dot"></span>{html.escape(pill_text)}</div>'
        '</div>'
        '</div>'
    )


def render_demo_hero() -> str:
    return (
        '<div class="dm-hero-card">'
        '<div class="dm-hero-kicker">Zero-Key Interactive Studio</div>'
        '<h2 class="dm-hero-title">Watch 5 agents retrieve, verify, and cite real technical docs.</h2>'
        '<p class="dm-hero-body">'
        'Launch the pre-indexed <strong>FastAPI &amp; RAG Architecture Pack</strong> to explore clickable '
        '<code>[S1]</code>–<code>[S7]</code> citations, query-highlighted passages, Knowledge Base analytics, '
        'and an animated <strong>Analyst &harr; Verifier</strong> revision loop—no API key required.'
        '</p>'
        '</div>'
    )


def render_kpi_strip(files: int, sections: int, chunks: int, top_k: int) -> str:
    tiles = [
        ("Files", str(files)),
        ("Sections", str(sections)),
        ("Chunks", str(chunks)),
        ("Top-K", str(top_k)),
    ]
    inner = "".join(
        f'<div class="dm-kpi-tile"><span class="dm-kpi-label">{html.escape(lbl)}</span>'
        f'<span class="dm-kpi-value">{html.escape(val)}</span></div>'
        for lbl, val in tiles
    )
    return f'<div class="dm-kpi-strip">{inner}</div>'


def render_empty_state(title: str, body: str, badge: str = "EMPTY STATE") -> str:
    return (
        '<div class="dm-empty-card">'
        f'<div class="dm-empty-badge">{html.escape(badge)}</div>'
        f'<h3 class="dm-empty-title">{html.escape(title)}</h3>'
        f'<p class="dm-empty-body">{html.escape(body)}</p>'
        '</div>'
    )


def render_agent_dag_html(
    state: dict[str, dict[str, str]] | None = None,
    overall_status: str = "READY",
    elapsed_ms: int | None = None,
    revisions_used: int = 0,
) -> str:
    """Build a self-contained animated SVG 5-Agent DAG for st.components.v1.html().

    Includes curved bezier connectors, travelling pulse packets, a visible
    Analyst <-> Verifier revision-loop arc, and click-to-inspect node details.
    """
    current = state or default_pipeline_state()
    elapsed_txt = f"{elapsed_ms / 1000:.2f}s" if isinstance(elapsed_ms, (int, float)) else "—"
    status_upper = str(overall_status or "READY").upper()

    if status_upper == "RUNNING":
        badge_bg, badge_fg, badge_bd = "rgba(34,211,238,0.14)", "#22D3EE", "rgba(34,211,238,0.45)"
    elif status_upper in {"PASS", "VERIFIED"}:
        badge_bg, badge_fg, badge_bd = "rgba(52,211,153,0.14)", "#34D399", "rgba(52,211,153,0.45)"
    elif status_upper in {"REVISE", "WARN", "ERROR"}:
        badge_bg, badge_fg, badge_bd = "rgba(251,191,36,0.14)", "#FBBF24", "rgba(251,191,36,0.45)"
    else:
        badge_bg, badge_fg, badge_bd = "rgba(148,163,184,0.12)", "#CBD5E1", "rgba(148,163,184,0.28)"

    nodes_payload = []
    xs = [18, 224, 430, 636, 842]
    node_w = 160
    node_h = 72
    node_y = 26

    svg_nodes = []
    svg_edges = []

    def _state_colors(st_name: str, base_color: str) -> tuple[str, str]:
        if st_name == "running":
            return base_color, base_color
        if st_name in {"ok", "done", "revised"}:
            return "rgba(52,211,153,0.58)", "#34D399"
        if st_name == "warn":
            return "rgba(251,191,36,0.68)", "#FBBF24"
        if st_name == "error":
            return "rgba(251,113,133,0.72)", "#FB7185"
        return "rgba(148,163,184,0.24)", "#64748B"

    # Forward curved bezier edges between consecutive nodes
    for i in range(4):
        x1 = xs[i] + node_w
        y1 = node_y + node_h / 2
        x2 = xs[i + 1]
        y2 = y1
        cx = (x1 + x2) / 2
        arc_y = y1 - 14 if i % 2 == 0 else y1 + 14
        src_st = str(current.get(AGENT_META[i][0], {}).get("status", "idle"))
        dst_st = str(current.get(AGENT_META[i + 1][0], {}).get("status", "idle"))
        is_active = src_st == "running" or dst_st == "running"
        is_done = src_st in {"ok", "done", "revised"}
        stroke = "#22D3EE" if is_active else ("rgba(52,211,153,0.65)" if is_done else "rgba(148,163,184,0.28)")
        dash = 'stroke-dasharray="5 4" class="edge-flow"' if is_active else ""
        path_id = f"edge-{i}"
        path_d = f"M {x1} {y1} Q {cx} {arc_y} {x2} {y2}"
        svg_edges.append(
            f'<path id="{path_id}" d="{path_d}" fill="none" stroke="{stroke}" stroke-width="2" {dash} marker-end="url(#arrow)" />'
        )
        if is_active or is_done:
            dur = "1.1s" if is_active else "2.4s"
            dot_col = "#22D3EE" if is_active else "#34D399"
            svg_edges.append(
                f'<circle r="3.2" fill="{dot_col}" opacity="0.95">'
                f'<animateMotion dur="{dur}" repeatCount="indefinite" path="{path_d}" />'
                '</circle>'
            )

    # Revision loop arc: Verifier (index 3) -> Analyst (index 2)
    rev_active = revisions_used > 0 or str(current.get("verifier", {}).get("status", "")) == "warn"
    rev_stroke = "#FBBF24" if rev_active else "rgba(167,139,250,0.42)"
    rev_label = f"REVISE LOOP · {revisions_used} RETRY" if revisions_used > 0 else "ANALYST ↔ VERIFIER · MAX 1 RETRY"
    rev_text_fill = "#FBBF24" if rev_active else "#A78BFA"
    rev_x1 = xs[3] + node_w / 2
    rev_x2 = xs[2] + node_w / 2
    rev_y_start = node_y + node_h
    rev_path = f"M {rev_x1} {rev_y_start} C {rev_x1} {rev_y_start + 54}, {rev_x2} {rev_y_start + 54}, {rev_x2} {rev_y_start + 4}"
    rev_class = "edge-flow" if rev_active else ""
    svg_edges.append(
        f'<path d="{rev_path}" fill="none" stroke="{rev_stroke}" stroke-width="1.8" stroke-dasharray="6 4" class="{rev_class}" marker-end="url(#arrowRev)" />'
    )
    if rev_active:
        svg_edges.append(
            f'<circle r="3" fill="#FBBF24">'
            f'<animateMotion dur="1.8s" repeatCount="indefinite" path="{rev_path}" />'
            '</circle>'
        )
    mid_rev_x = (rev_x1 + rev_x2) / 2
    svg_edges.append(
        f'<rect x="{mid_rev_x - 102}" y="{rev_y_start + 30}" width="204" height="20" rx="10" fill="#10141D" stroke="{rev_stroke}" stroke-width="1" />'
        f'<text x="{mid_rev_x}" y="{rev_y_start + 43.5}" text-anchor="middle" fill="{rev_text_fill}" font-family="JetBrains Mono, monospace" font-size="9.5" font-weight="600" letter-spacing="0.06em">{html.escape(rev_label)}</text>'
    )

    for idx, (node_id, label, color, desc) in enumerate(AGENT_META):
        info = current.get(node_id, {"status": "idle", "meta": "Standby"})
        node_status = str(info.get("status", "idle"))
        node_meta = str(info.get("meta", "Standby"))
        short_meta = node_meta if len(node_meta) <= 23 else node_meta[:22].rstrip() + "…"
        border_col, dot_col = _state_colors(node_status, color)
        glow_attr = 'filter="url(#nodeGlow)"' if node_status == "running" else ""
        pulse_cls = "dot-pulse" if node_status == "running" else ""

        nodes_payload.append({
            "id": node_id,
            "label": label,
            "color": color,
            "status": node_status.upper(),
            "meta": node_meta,
            "desc": desc,
        })

        nx = xs[idx]
        svg_nodes.append(
            f'<g class="dag-node" data-idx="{idx}" style="cursor:pointer" {glow_attr}>'
            f'<rect x="{nx}" y="{node_y}" width="{node_w}" height="{node_h}" rx="12" fill="#151B27" stroke="{border_col}" stroke-width="1.6" />'
            f'<rect x="{nx + 1}" y="{node_y + 1}" width="{node_w - 2}" height="3" rx="1.5" fill="{color}" opacity="0.72" />'
            f'<text x="{nx + 14}" y="{node_y + 27}" fill="{color}" font-family="JetBrains Mono, monospace" font-size="10.8" font-weight="700" letter-spacing="0.06em">{html.escape(label)}</text>'
            f'<circle class="{pulse_cls}" cx="{nx + node_w - 16}" cy="{node_y + 23}" r="4.2" fill="{dot_col}" />'
            f'<text x="{nx + 14}" y="{node_y + 50}" fill="#CBD5E1" font-family="Inter, sans-serif" font-size="11.2">{html.escape(short_meta)}</text>'
            '</g>'
        )

    nodes_json = json.dumps(nodes_payload).replace("</", "<\\/")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    background: transparent;
    color: #F8FAFC;
    font-family: Inter, -apple-system, BlinkMacSystemFont, sans-serif;
    overflow: hidden;
  }}
  .wrap {{
    background:
      radial-gradient(480px circle at 10% 0%, rgba(34,211,238,0.09), transparent 55%),
      radial-gradient(420px circle at 90% 100%, rgba(167,139,250,0.09), transparent 55%),
      #10141D;
    border: 1px solid rgba(148,163,184,0.16);
    border-radius: 14px;
    padding: 12px 16px 10px 16px;
    box-shadow: 0 6px 24px rgba(0,0,0,0.36);
  }}
  .head {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    margin-bottom: 6px;
  }}
  .head-title {{
    font-family: "JetBrains Mono", ui-monospace, monospace;
    font-size: 10.5px;
    font-weight: 600;
    letter-spacing: 0.08em;
    color: #94A3B8;
    text-transform: uppercase;
  }}
  .head-right {{
    display: flex;
    align-items: center;
    gap: 8px;
  }}
  .pill {{
    padding: 2px 9px;
    border-radius: 999px;
    font-family: "JetBrains Mono", ui-monospace, monospace;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 0.06em;
    background: {badge_bg};
    color: {badge_fg};
    border: 1px solid {badge_bd};
  }}
  .time {{
    font-family: "JetBrains Mono", ui-monospace, monospace;
    font-size: 10px;
    color: #8899AE;
  }}
  svg.dag {{
    width: 100%;
    height: auto;
    display: block;
  }}
  .edge-flow {{
    animation: dash 1.2s linear infinite;
  }}
  @keyframes dash {{
    from {{ stroke-dashoffset: 18; }}
    to {{ stroke-dashoffset: 0; }}
  }}
  .dot-pulse {{
    animation: pulse 1.1s ease-in-out infinite;
    transform-box: fill-box;
    transform-origin: center;
  }}
  @keyframes pulse {{
    0%, 100% {{ transform: scale(1); opacity: 1; }}
    50% {{ transform: scale(1.45); opacity: 0.55; }}
  }}
  .dag-node rect:first-child {{
    transition: stroke 160ms ease, fill 160ms ease;
  }}
  .dag-node:hover rect:first-child {{
    fill: #1A2233;
    stroke: #22D3EE;
  }}
  .detail-bar {{
    margin-top: 6px;
    padding-top: 7px;
    border-top: 1px solid rgba(148,163,184,0.12);
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    font-size: 11.5px;
    color: #B4C0D2;
    min-height: 22px;
  }}
  .detail-left {{
    display: flex;
    align-items: center;
    gap: 8px;
    min-width: 0;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }}
  .detail-tag {{
    font-family: "JetBrains Mono", ui-monospace, monospace;
    font-size: 10px;
    font-weight: 700;
    color: #22D3EE;
  }}
  .detail-hint {{
    font-family: "JetBrains Mono", ui-monospace, monospace;
    font-size: 9.5px;
    color: #8899AE;
    white-space: nowrap;
  }}
</style>
</head>
<body>
  <div class="wrap">
    <div class="head">
      <div class="head-title">5-Agent Orchestration Graph</div>
      <div class="head-right">
        <span class="time">Latency: {html.escape(elapsed_txt)}</span>
        <span class="pill">{html.escape(status_upper)}</span>
      </div>
    </div>
    <svg class="dag" viewBox="0 0 1020 156" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="5-Agent Orchestration DAG">
      <defs>
        <marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="#64748B" />
        </marker>
        <marker id="arrowRev" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="{rev_stroke}" />
        </marker>
        <filter id="nodeGlow" x="-20%" y="-20%" width="140%" height="140%">
          <feDropShadow dx="0" dy="0" stdDeviation="4" flood-color="#22D3EE" flood-opacity="0.45" />
        </filter>
      </defs>
      {"".join(svg_edges)}
      {"".join(svg_nodes)}
    </svg>
    <div class="detail-bar">
      <div class="detail-left">
        <span class="detail-tag" id="d-tag">TOPOLOGY</span>
        <span id="d-text">Click any agent node to inspect its role, status, and latest output summary.</span>
      </div>
      <span class="detail-hint" id="d-status">INTERACTIVE SVG</span>
    </div>
  </div>
  <script>
    const nodes = {nodes_json};
    const tagEl = document.getElementById("d-tag");
    const textEl = document.getElementById("d-text");
    const statusEl = document.getElementById("d-status");
    document.querySelectorAll(".dag-node").forEach((el) => {{
      el.addEventListener("click", () => {{
        const n = nodes[Number(el.dataset.idx)];
        if (!n) return;
        tagEl.textContent = n.label;
        tagEl.style.color = n.color;
        textEl.textContent = n.desc + " — " + n.meta;
        statusEl.textContent = n.status;
      }});
    }});
  </script>
</body>
</html>"""


def render_activity_feed(entries: Sequence[dict[str, Any]]) -> str:
    if not entries:
        return (
            '<div class="dm-bento-card">'
            '<div class="dm-metric-label">Agent Activity Feed</div>'
            '<div class="dm-metric-sub" style="margin-top:6px;">'
            'Launch a Demo Replay or run a query to inspect live handoffs, timings, and verification verdicts.'
            '</div></div>'
        )
    html_items = []
    for entry in entries[-14:]:
        color = html.escape(str(entry.get("color", "#22D3EE")))
        agent = html.escape(str(entry.get("agent", "AGENT")).upper())
        ts = html.escape(str(entry.get("time", "")))
        dur = entry.get("duration_ms")
        dur_txt = f" · +{int(dur)}ms" if isinstance(dur, (int, float)) else ""
        summary = html.escape(str(entry.get("summary", "")))
        html_items.append(
            f'<div class="dm-feed-item" style="--node-color:{color}">'
            f'<div class="dm-feed-top">'
            f'<span class="dm-feed-agent">{agent}</span>'
            f'<span class="dm-feed-time">{ts}{dur_txt}</span>'
            f'</div>'
            f'<div class="dm-feed-body">{summary}</div>'
            f'</div>'
        )
    return "".join(html_items)


def render_metric_card(label: str, value: str, sub: str = "") -> str:
    return (
        '<div class="dm-bento-card">'
        f'<div class="dm-metric-label">{html.escape(label)}</div>'
        f'<div class="dm-metric-value">{html.escape(value)}</div>'
        f'<div class="dm-metric-sub">{html.escape(sub)}</div>'
        '</div>'
    )


def render_doc_card(doc: dict[str, Any], total_chunks: int) -> str:
    name = str(doc.get("name", "document"))
    ext = str(doc.get("ext", "txt")).lower().lstrip(".")
    pages = int(doc.get("pages", 0))
    chunks = int(doc.get("chunks", 0))
    chars = int(doc.get("chars", 0))
    tokens = int(round(chars / 4)) if chars else 0
    size_kb = float(doc.get("size_kb", 0.0))
    pct = min(100, int(round((chunks / total_chunks) * 100))) if total_chunks > 0 else 0

    badge_cls = "dm-badge-pdf" if ext == "pdf" else ("dm-badge-md" if ext == "md" else "dm-badge-txt")
    return (
        '<div class="dm-bento-card">'
        '<div class="dm-file-row">'
        f'<span class="dm-file-name" title="{html.escape(name)}">{html.escape(name)}</span>'
        f'<span class="dm-file-badge {badge_cls}">{html.escape(ext)}</span>'
        '</div>'
        f'<div class="dm-metric-sub">{pages} section(s) · {chunks} chunks · ~{tokens:,} tokens · {size_kb:.1f} KB</div>'
        f'<div class="dm-progress-track"><div class="dm-progress-fill" style="width:{pct}%"></div></div>'
        '</div>'
    )


def render_citation_card(
    label: str,
    excerpt: str,
    score: float | None = None,
    anchor_id: str | None = None,
    query: str | None = None,
) -> str:
    id_attr = f' id="{html.escape(anchor_id)}"' if anchor_id else ""
    score_txt = f" · relevance {score:.2f}" if isinstance(score, (int, float)) else ""
    # Highlight matched query terms safely if query is provided
    if query:
        import rag_utils
        body_html = rag_utils.highlight_query_terms(excerpt, query)
    else:
        body_html = html.escape(excerpt)
    return (
        f'<div class="dm-cite-card"{id_attr}>'
        f'<div class="dm-cite-label">{html.escape(label)}{html.escape(score_txt)}</div>'
        f'<div class="dm-cite-excerpt">{body_html}</div>'
        '</div>'
    )


def render_chunk_card(row: dict[str, Any], highlight_query: str = "") -> str:
    import rag_utils
    chunk_id = str(row.get("chunk_id") or "")
    doc_name = str(row.get("doc_name") or "Document")
    ext = str(row.get("file_type") or "txt").lower().lstrip(".")
    page = row.get("page")
    section = row.get("section")
    tokens = int(row.get("token_estimate") or 0)
    text = str(row.get("text") or "")

    meta_parts = [doc_name]
    if isinstance(page, int):
        meta_parts.append(f"p.{page}")
    if section:
        meta_parts.append(str(section))
    meta_parts.append(f"~{tokens} tok")
    badge_cls = "dm-badge-pdf" if ext == "pdf" else ("dm-badge-md" if ext == "md" else "dm-badge-txt")
    body_html = rag_utils.highlight_query_terms(text, highlight_query) if highlight_query else html.escape(text)
    return (
        '<div class="dm-chunk-card">'
        '<div class="dm-chunk-head">'
        f'<span class="dm-chunk-id">{html.escape(chunk_id)}</span>'
        f'<span class="dm-file-badge {badge_cls}">{html.escape(ext)}</span>'
        '</div>'
        f'<div class="dm-chunk-meta" style="margin-bottom:6px;">{html.escape(" · ".join(meta_parts))}</div>'
        f'<div class="dm-chunk-body">{body_html}</div>'
        '</div>'
    )


def render_verdict_bar(verdict: str, grounding_score: float, evidence_count: int, revisions: int, total_ms: int) -> str:
    pct = int(round(grounding_score * 100))
    v_cls = "dm-chip-emerald" if verdict == "PASS" and pct >= 70 else "dm-chip-amber"
    v_text = "VERIFIED" if verdict == "PASS" else "NEEDS REVIEW"
    rev_cls = "dm-chip-violet" if revisions > 0 else ""
    return (
        '<div class="dm-verdict-bar">'
        f'<span class="dm-chip {v_cls}">{html.escape(v_text)} · {pct}% GROUNDING</span>'
        f'<span class="dm-chip dm-chip-cyan">{int(evidence_count)} SOURCES</span>'
        f'<span class="dm-chip {rev_cls}">REVISIONS {int(revisions)}</span>'
        f'<span class="dm-chip">{int(total_ms)} ms</span>'
        '</div>'
    )


def render_alert(message: str, level: str = "warn") -> str:
    cls = "dm-alert dm-alert-error" if level == "error" else "dm-alert"
    return f'<div class="{cls}">{html.escape(message)}</div>'
