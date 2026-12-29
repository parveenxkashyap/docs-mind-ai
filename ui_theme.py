"""Linear / NotebookLM / Perplexity inspired design system for DocMind.

Contains zero top-level Streamlit calls so syntax checks and unit tests can import
this module cleanly without Streamlit installed.
"""

import base64
import html
import json
from typing import Any, Sequence


AGENT_META: list[tuple[str, str, str, str]] = [
    ("router", "ROUTER", "#5e6ad2", "Plans intent & sub-queries"),
    ("retriever", "RETRIEVER", "#8a8f98", "FAISS + MMR evidence search"),
    ("analyst", "ANALYST", "#8a8f98", "Drafts cited synthesis"),
    ("verifier", "VERIFIER", "#8a8f98", "Audits claims & [Sx] tags"),
    ("synthesizer", "SYNTHESIZER", "#8a8f98", "Polishes brief & follow-ups"),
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

# Crisp monochrome geometric marks (no gradients, no glow)
_LOGO_SVG_SIDEBAR = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="22" height="22" viewBox="0 0 24 24" fill="none">'
    '<rect x="1.5" y="1.5" width="21" height="21" rx="5" fill="#161718" stroke="rgba(255,255,255,0.14)" stroke-width="1.2"/>'
    '<path d="M7.5 7.5H12.5C15 7.5 16.5 9.2 16.5 12C16.5 14.8 15 16.5 12.5 16.5H7.5V7.5Z" stroke="#f7f8f8" stroke-width="1.6" stroke-linejoin="round"/>'
    '<circle cx="11.5" cy="12" r="1.4" fill="#5e6ad2"/>'
    '</svg>'
)

_LOGO_SVG_HEADER = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="22" height="22" viewBox="0 0 24 24" fill="none">'
    '<rect x="1.5" y="1.5" width="21" height="21" rx="5" fill="#161718" stroke="rgba(255,255,255,0.14)" stroke-width="1.2"/>'
    '<path d="M7.5 7.5H12.5C15 7.5 16.5 9.2 16.5 12C16.5 14.8 15 16.5 12.5 16.5H7.5V7.5Z" stroke="#f7f8f8" stroke-width="1.6" stroke-linejoin="round"/>'
    '<circle cx="11.5" cy="12" r="1.4" fill="#5e6ad2"/>'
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
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500;600&display=swap');

:root {
  --dm-canvas: #08090a;
  --dm-surface-1: #0f1011;
  --dm-surface-2: #161718;
  --dm-surface-3: #1b1c1d;

  --dm-border: rgba(255, 255, 255, 0.07);
  --dm-border-hover: rgba(255, 255, 255, 0.13);
  --dm-border-focus: #5e6ad2;

  --dm-text-primary: #f7f8f8;
  --dm-text-secondary: #8a8f98;
  --dm-text-muted: #62666d;

  --dm-accent: #5e6ad2;
  --dm-accent-hover: #6c77dc;
  --dm-accent-subtle: rgba(94, 106, 210, 0.14);
  --dm-accent-border: rgba(94, 106, 210, 0.35);

  --dm-status-ok: #4cb782;
  --dm-status-warn: #d49b4b;
  --dm-status-err: #d96b6b;

  --dm-font-sans: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
  --dm-font-mono: 'JetBrains Mono', ui-monospace, SFMono-Regular, monospace;

  --dm-radius-sm: 4px;
  --dm-radius: 6px;
  --dm-radius-lg: 8px;
}

/* Base Canvas */
.stApp {
  background-color: var(--dm-canvas) !important;
  background-image: none !important;
  color: var(--dm-text-primary);
  font-family: var(--dm-font-sans);
}

.block-container {
  max-width: 1400px !important;
  padding: 0.5rem 1.5rem 5.5rem 1.5rem !important;
}

/* Hide Streamlit chrome without breaking layout */
#MainMenu, footer { visibility: hidden; }
header[data-testid="stHeader"] {
  background: transparent !important;
  height: 1.5rem !important;
  min-height: 1.5rem !important;
}

/* Sidebar — Surface 1 (NotebookLM Sources Panel feel) */
section[data-testid="stSidebar"] {
  background-color: var(--dm-surface-1) !important;
  border-right: 1px solid var(--dm-border) !important;
}
section[data-testid="stSidebar"] > div:first-child {
  padding-top: 1rem !important;
}

/* Bottom-pinned chat composer */
div[data-testid="stBottom"] {
  background: var(--dm-canvas) !important;
  border-top: 1px solid var(--dm-border) !important;
  padding: 0.65rem 0 0.75rem 0 !important;
}
div[data-testid="stBottom"] > div {
  background: transparent !important;
  max-width: 1400px !important;
  padding-left: 1.5rem !important;
  padding-right: 1.5rem !important;
}

/* Scrollbars */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb {
  background: rgba(255, 255, 255, 0.12);
  border-radius: 3px;
}
::-webkit-scrollbar-thumb:hover { background: rgba(255, 255, 255, 0.22); }

/* Ultra-slim Top Bar (~48px) */
.dm-topbar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  height: 44px;
  gap: 12px;
}
.dm-brand {
  display: flex;
  align-items: center;
  gap: 9px;
}
.dm-logo-img {
  width: 22px;
  height: 22px;
  display: block;
  flex-shrink: 0;
}
.dm-wordmark {
  margin: 0;
  font-family: var(--dm-font-sans);
  font-size: 0.95rem;
  font-weight: 600;
  letter-spacing: -0.02em;
  color: var(--dm-text-primary);
  line-height: 1;
}
.dm-topbar-badge {
  font-family: var(--dm-font-mono);
  font-size: 0.65rem;
  font-weight: 500;
  letter-spacing: 0.04em;
  color: var(--dm-text-secondary);
  padding: 2px 7px;
  border-radius: var(--dm-radius-sm);
  border: 1px solid var(--dm-border);
  background: var(--dm-surface-2);
  white-space: nowrap;
}
.dm-topbar-divider {
  height: 1px;
  background: var(--dm-border);
  margin: 0 0 10px 0;
}

/* Sidebar Brand & Section Headers */
.dm-sidebar-brand {
  display: flex;
  align-items: center;
  gap: 9px;
  padding: 0 0 12px 0;
  border-bottom: 1px solid var(--dm-border);
  margin-bottom: 12px;
}
.dm-sidebar-logo {
  width: 22px;
  height: 22px;
  display: block;
  flex-shrink: 0;
}
.dm-sidebar-title {
  font-family: var(--dm-font-sans);
  font-size: 0.95rem;
  font-weight: 600;
  letter-spacing: -0.02em;
  color: var(--dm-text-primary);
  line-height: 1.1;
}
.dm-sidebar-section {
  font-family: var(--dm-font-mono);
  font-size: 0.65rem;
  font-weight: 500;
  letter-spacing: 0.07em;
  text-transform: uppercase;
  color: var(--dm-text-muted);
  margin: 12px 0 6px 0;
}
.dm-source-item {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  padding: 6px 8px;
  margin-bottom: 4px;
  background: var(--dm-surface-2);
  border: 1px solid var(--dm-border);
  border-radius: var(--dm-radius);
}
.dm-source-name {
  font-size: 0.78rem;
  color: var(--dm-text-primary);
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.dm-source-meta {
  font-family: var(--dm-font-mono);
  font-size: 0.64rem;
  color: var(--dm-text-muted);
  flex-shrink: 0;
}
.dm-sidebar-links {
  display: flex;
  gap: 6px;
  margin-top: 10px;
}
.dm-sidebar-link {
  flex: 1;
  text-align: center;
  padding: 5px 8px;
  border-radius: var(--dm-radius);
  font-family: var(--dm-font-sans);
  font-size: 0.72rem;
  font-weight: 500;
  text-decoration: none !important;
  color: var(--dm-text-secondary) !important;
  background: transparent;
  border: 1px solid var(--dm-border);
}
.dm-sidebar-link:hover {
  color: var(--dm-text-primary) !important;
  background: var(--dm-surface-3);
  border-color: var(--dm-border-hover);
}

/* Corpus Summary Strip (compact, flat, monochrome) */
.dm-kpi-strip {
  display: flex;
  align-items: center;
  gap: 18px;
  padding: 6px 0 10px 0;
  border-bottom: 1px solid var(--dm-border);
  margin-bottom: 14px;
  flex-wrap: wrap;
}
.dm-kpi-tile {
  display: inline-flex;
  align-items: baseline;
  gap: 6px;
}
.dm-kpi-label {
  font-family: var(--dm-font-mono);
  font-size: 0.65rem;
  letter-spacing: 0.05em;
  text-transform: uppercase;
  color: var(--dm-text-muted);
}
.dm-kpi-value {
  font-family: var(--dm-font-mono);
  font-size: 0.78rem;
  font-weight: 500;
  color: var(--dm-text-primary);
  font-variant-numeric: tabular-nums;
}

/* Flat Surface Cards (no nested card-inside-card chrome, no shadows) */
.dm-surface-card {
  background: var(--dm-surface-2);
  border: 1px solid var(--dm-border);
  border-radius: var(--dm-radius-lg);
  padding: 13px 15px;
  margin-bottom: 10px;
}
.dm-surface-card:hover {
  border-color: var(--dm-border-hover);
}

/* Empty State — quiet, centered, Perplexity/Linear tone */
.dm-empty-card {
  background: transparent;
  border: 1px dashed rgba(255, 255, 255, 0.11);
  border-radius: var(--dm-radius-lg);
  padding: 28px 22px;
  text-align: center;
  margin: 8px 0 14px 0;
}
.dm-empty-badge {
  display: inline-block;
  font-family: var(--dm-font-mono);
  font-size: 0.64rem;
  font-weight: 500;
  letter-spacing: 0.07em;
  text-transform: uppercase;
  color: var(--dm-text-muted);
  margin-bottom: 8px;
}
.dm-empty-title {
  font-family: var(--dm-font-sans);
  font-size: 0.98rem;
  font-weight: 500;
  color: var(--dm-text-primary);
  margin: 0 0 6px 0;
}
.dm-empty-body {
  font-size: 0.83rem;
  color: var(--dm-text-secondary);
  max-width: 52ch;
  margin: 0 auto;
  line-height: 1.55;
}

/* Metrics */
.dm-metric-label {
  font-family: var(--dm-font-mono);
  font-size: 0.65rem;
  font-weight: 500;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  color: var(--dm-text-muted);
}
.dm-metric-value {
  font-family: var(--dm-font-sans);
  font-size: 1.35rem;
  font-weight: 600;
  letter-spacing: -0.02em;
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

/* Document Cards */
.dm-file-row {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 8px;
  margin-bottom: 6px;
}
.dm-file-name {
  font-size: 0.84rem;
  font-weight: 500;
  color: var(--dm-text-primary);
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.dm-file-badge {
  display: inline-flex;
  padding: 1px 6px;
  border-radius: var(--dm-radius-sm);
  font-family: var(--dm-font-mono);
  font-size: 0.62rem;
  font-weight: 500;
  letter-spacing: 0.04em;
  text-transform: uppercase;
  color: var(--dm-text-secondary);
  background: var(--dm-surface-3);
  border: 1px solid var(--dm-border);
  flex-shrink: 0;
}
.dm-progress-track {
  height: 3px;
  border-radius: 2px;
  background: rgba(255, 255, 255, 0.07);
  overflow: hidden;
  margin-top: 10px;
}
.dm-progress-fill {
  height: 100%;
  border-radius: 2px;
  background: var(--dm-accent);
}

/* Citation Cards, Inline Pills & Highlighting */
.dm-cite-card {
  background: var(--dm-surface-2);
  border: 1px solid var(--dm-border);
  border-left: 2px solid var(--dm-accent);
  border-radius: var(--dm-radius);
  padding: 12px 14px;
  margin-bottom: 10px;
}
.dm-cite-label {
  font-family: var(--dm-font-mono);
  font-size: 0.69rem;
  font-weight: 500;
  color: var(--dm-text-primary);
  margin-bottom: 6px;
}
.dm-cite-excerpt {
  font-size: 0.82rem;
  line-height: 1.6;
  color: var(--dm-text-secondary);
}
mark.dm-hl {
  background: var(--dm-accent-subtle);
  color: var(--dm-text-primary);
  border-bottom: 1px solid var(--dm-accent);
  border-radius: 2px;
  padding: 0 2px;
}
.dm-cite-pill {
  display: inline-block;
  padding: 0 5px;
  margin: 0 1px;
  border-radius: var(--dm-radius-sm);
  font-family: var(--dm-font-mono);
  font-size: 0.7rem;
  font-weight: 500;
  text-decoration: none !important;
  color: var(--dm-text-primary) !important;
  background: var(--dm-surface-3);
  border: 1px solid var(--dm-border-hover);
}
.dm-cite-pill:hover {
  border-color: var(--dm-accent);
  color: #ffffff !important;
}
.dm-cite-invalid {
  color: var(--dm-status-err) !important;
  background: rgba(217, 107, 107, 0.1);
  border-color: rgba(217, 107, 107, 0.35);
}

/* Chunk Explorer Cards */
.dm-chunk-card {
  background: var(--dm-surface-2);
  border: 1px solid var(--dm-border);
  border-radius: var(--dm-radius);
  padding: 11px 13px;
  margin-bottom: 8px;
}
.dm-chunk-head {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 8px;
  margin-bottom: 4px;
}
.dm-chunk-id {
  font-family: var(--dm-font-mono);
  font-size: 0.69rem;
  font-weight: 500;
  color: var(--dm-text-primary);
}
.dm-chunk-meta {
  font-family: var(--dm-font-mono);
  font-size: 0.65rem;
  color: var(--dm-text-muted);
}
.dm-chunk-body {
  font-size: 0.81rem;
  line-height: 1.55;
  color: var(--dm-text-secondary);
}

/* Verification Bar */
.dm-verdict-bar {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  align-items: center;
  margin: 0 0 10px 0;
}
.dm-chip {
  display: inline-flex;
  align-items: center;
  padding: 2px 8px;
  border-radius: var(--dm-radius-sm);
  font-family: var(--dm-font-mono);
  font-size: 0.64rem;
  font-weight: 500;
  border: 1px solid var(--dm-border);
  background: var(--dm-surface-3);
  color: var(--dm-text-secondary);
}
.dm-chip-ok {
  color: var(--dm-status-ok);
  border-color: rgba(76, 183, 130, 0.28);
  background: rgba(76, 183, 130, 0.08);
}
.dm-chip-warn {
  color: var(--dm-status-warn);
  border-color: rgba(212, 155, 75, 0.28);
  background: rgba(212, 155, 75, 0.08);
}
.dm-chip-accent {
  color: #c5cbf7;
  border-color: var(--dm-accent-border);
  background: var(--dm-accent-subtle);
}

/* Agent Trace Feed */
.dm-feed-item {
  padding: 8px 11px;
  border-left: 2px solid var(--dm-border-hover);
  background: var(--dm-surface-2);
  border-radius: 0 var(--dm-radius) var(--dm-radius) 0;
  margin-bottom: 6px;
}
.dm-feed-top {
  display: flex;
  justify-content: space-between;
  align-items: center;
  font-family: var(--dm-font-mono);
  font-size: 0.65rem;
}
.dm-feed-agent {
  color: var(--dm-text-primary);
  font-weight: 500;
}
.dm-feed-time {
  color: var(--dm-text-muted);
}
.dm-feed-body {
  font-size: 0.78rem;
  color: var(--dm-text-secondary);
  margin-top: 3px;
  line-height: 1.45;
}

/* Alert Card */
.dm-alert {
  padding: 9px 13px;
  border-radius: var(--dm-radius);
  font-size: 0.81rem;
  border: 1px solid rgba(212, 155, 75, 0.28);
  background: rgba(212, 155, 75, 0.08);
  color: var(--dm-status-warn);
  margin: 8px 0;
}
.dm-alert-error {
  border-color: rgba(217, 107, 107, 0.32);
  background: rgba(217, 107, 107, 0.08);
  color: var(--dm-status-err);
}

/* Quiet Welcome Heading (zero-doc state) */
.dm-welcome {
  padding: 36px 8px 20px 8px;
}
.dm-welcome-title {
  margin: 0 0 8px 0;
  font-family: var(--dm-font-sans);
  font-size: 1.4rem;
  font-weight: 500;
  letter-spacing: -0.025em;
  color: var(--dm-text-primary);
}
.dm-welcome-body {
  margin: 0;
  font-size: 0.88rem;
  line-height: 1.6;
  color: var(--dm-text-secondary);
  max-width: 56ch;
}

/* Native Streamlit Widget Overrides — Solid #5e6ad2, 6px radius, ZERO gradients/glow */
div[data-testid="stChatMessage"] {
  background: var(--dm-surface-2) !important;
  border: 1px solid var(--dm-border) !important;
  border-radius: var(--dm-radius-lg) !important;
  padding: 13px 16px !important;
  margin-bottom: 10px !important;
  box-shadow: none !important;
}
div[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
  background: var(--dm-surface-1) !important;
  border-color: var(--dm-border) !important;
}

button[kind="primary"]:not(:disabled) {
  background: #5e6ad2 !important;
  background-image: none !important;
  border: 1px solid #5e6ad2 !important;
  color: #f7f8f8 !important;
  font-weight: 500 !important;
  font-size: 0.82rem !important;
  border-radius: 6px !important;
  box-shadow: none !important;
  transition: background-color 120ms ease, border-color 120ms ease;
}
button[kind="primary"]:not(:disabled):hover {
  background: #6c77dc !important;
  border-color: #6c77dc !important;
  transform: none !important;
  filter: none !important;
}
button[kind="primary"]:disabled,
button[kind="secondary"]:disabled,
button[disabled] {
  background: var(--dm-surface-2) !important;
  background-image: none !important;
  border: 1px solid var(--dm-border) !important;
  color: var(--dm-text-muted) !important;
  box-shadow: none !important;
  filter: none !important;
  opacity: 0.65 !important;
  cursor: not-allowed !important;
  transform: none !important;
}

button[kind="secondary"]:not(:disabled) {
  background: var(--dm-surface-2) !important;
  border: 1px solid var(--dm-border) !important;
  color: var(--dm-text-primary) !important;
  font-weight: 500 !important;
  font-size: 0.8rem !important;
  border-radius: 6px !important;
  box-shadow: none !important;
  transition: background-color 120ms ease, border-color 120ms ease;
}
button[kind="secondary"]:not(:disabled):hover {
  background: var(--dm-surface-3) !important;
  border-color: var(--dm-border-hover) !important;
  transform: none !important;
}

/* Segmented Control (top-bar mode switch) */
div[data-testid="stSegmentedControl"] {
  display: flex;
  justify-content: flex-end;
}
div[data-testid="stSegmentedControl"] button {
  font-family: var(--dm-font-sans) !important;
  font-size: 0.78rem !important;
  font-weight: 500 !important;
  border-radius: 6px !important;
  border: 1px solid var(--dm-border) !important;
  background: transparent !important;
  color: var(--dm-text-secondary) !important;
  box-shadow: none !important;
  padding: 0.25rem 0.7rem !important;
}
div[data-testid="stSegmentedControl"] button[aria-checked="true"],
div[data-testid="stSegmentedControl"] button[aria-pressed="true"] {
  background: var(--dm-surface-3) !important;
  border-color: var(--dm-border-hover) !important;
  color: var(--dm-text-primary) !important;
}

/* Chat Input — single crisp Linear/Perplexity border */
div[data-testid="stChatInput"] > div {
  background: var(--dm-surface-2) !important;
  border: 1px solid var(--dm-border-hover) !important;
  border-radius: var(--dm-radius-lg) !important;
  box-shadow: none !important;
}
div[data-testid="stChatInput"] > div:focus-within {
  border-color: var(--dm-accent) !important;
  box-shadow: 0 0 0 1px var(--dm-accent) !important;
}
div[data-testid="stChatInput"] textarea {
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
  color: var(--dm-text-primary) !important;
  font-family: var(--dm-font-sans) !important;
  font-size: 0.86rem !important;
}
div[data-testid="stChatInput"] textarea:focus {
  border: none !important;
  box-shadow: none !important;
}

/* Inline code inside answers — restrained monochrome instead of default green */
div[data-testid="stChatMessage"] code,
.stMarkdown code {
  color: #e2e4e8 !important;
  background: rgba(255, 255, 255, 0.06) !important;
  border: 1px solid rgba(255, 255, 255, 0.08) !important;
  border-radius: 4px !important;
  padding: 0.08em 0.35em !important;
  font-family: var(--dm-font-mono) !important;
  font-size: 0.82em !important;
}

/* Tabs */
button[data-baseweb="tab"] {
  font-family: var(--dm-font-sans) !important;
  font-size: 0.8rem !important;
  font-weight: 500 !important;
  color: var(--dm-text-secondary) !important;
}
button[data-baseweb="tab"][aria-selected="true"] {
  color: var(--dm-text-primary) !important;
}
div[data-baseweb="tab-highlight"] {
  background-color: var(--dm-accent) !important;
}

/* File Uploader in Sidebar */
section[data-testid="stFileUploaderDropzone"] {
  background: var(--dm-surface-2) !important;
  border: 1px dashed rgba(255, 255, 255, 0.14) !important;
  border-radius: var(--dm-radius) !important;
  padding: 0.65rem !important;
}
section[data-testid="stFileUploaderDropzone"]:hover {
  border-color: var(--dm-accent) !important;
}

/* Inputs & Selectboxes */
div[data-baseweb="input"] > div,
div[data-baseweb="select"] > div {
  background-color: var(--dm-surface-2) !important;
  border-color: var(--dm-border) !important;
  border-radius: var(--dm-radius) !important;
}

/* Expander */
div[data-testid="stExpander"] {
  background: var(--dm-surface-1) !important;
  border: 1px solid var(--dm-border) !important;
  border-radius: var(--dm-radius) !important;
}

/* Responsive adjustments */
@media (max-width: 960px) {
  .block-container { padding: 0.45rem 0.9rem 5.5rem 0.9rem !important; }
  .dm-welcome { padding: 18px 4px 12px 4px; }
  .dm-welcome-title { font-size: 1.18rem; }
  .dm-kpi-strip { gap: 12px; }
  div[data-testid="stBottom"] > div {
    padding-left: 0.9rem !important;
    padding-right: 0.9rem !important;
  }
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
        f'<img class="dm-sidebar-logo" src="{SIDEBAR_LOGO_URI}" alt="DocMind logo" width="22" height="22" />'
        '<div class="dm-sidebar-title">DocMind</div>'
        '</div>'
    )


def render_sidebar_sources(doc_details: Sequence[dict[str, Any]]) -> str:
    """Render a compact NotebookLM-style sources list inside the left sidebar."""
    items = []
    for doc in doc_details:
        name = html.escape(str(doc.get("name", "document")))
        chunks = int(doc.get("chunks", 0))
        items.append(
            '<div class="dm-source-item">'
            f'<span class="dm-source-name" title="{name}">{name}</span>'
            f'<span class="dm-source-meta">{chunks}ch</span>'
            '</div>'
        )
    return "".join(items)


def render_sidebar_links() -> str:
    return (
        '<div class="dm-sidebar-links">'
        f'<a class="dm-sidebar-link" href="{LIVE_DEMO_URL}" target="_blank" rel="noopener">Live App</a>'
        f'<a class="dm-sidebar-link" href="{GITHUB_REPO_URL}" target="_blank" rel="noopener">GitHub</a>'
        '</div>'
    )


def render_header(indexed: bool = False, file_count: int = 0, demo_mode: bool = False) -> str:
    """Render an ultra-slim single-row wordmark header (no yellow pills, no neon)."""
    badge_html = ""
    if demo_mode:
        badge_html = (
            f'<span class="dm-topbar-badge">SAMPLE WORKSPACE · {int(file_count)} DOCS</span>'
        )
    elif indexed:
        badge_html = (
            f'<span class="dm-topbar-badge">{int(file_count)} SOURCE{"S" if file_count != 1 else ""}</span>'
        )

    return (
        '<div class="dm-topbar">'
        '<div class="dm-brand">'
        f'<img class="dm-logo-img" src="{HEADER_LOGO_URI}" alt="DocMind logo" width="22" height="22" />'
        '<span class="dm-wordmark">DocMind</span>'
        f'{badge_html}'
        '</div>'
        '</div>'
    )


def render_welcome_state() -> str:
    """Quiet Perplexity/NotebookLM empty workspace prompt."""
    return (
        '<div class="dm-welcome">'
        '<h1 class="dm-welcome-title">Ask across your documents</h1>'
        '<p class="dm-welcome-body">'
        'Add PDF, Markdown, or text files from the Sources panel on the left, '
        'or load the sample workspace to inspect a verified 5-agent analysis with inline citations.'
        '</p>'
        '</div>'
    )


def render_kpi_strip(files: int, sections: int, chunks: int, top_k: int) -> str:
    tiles = [
        ("Sources", str(files)),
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
    """Build a restrained monochrome-slate 5-agent SVG pipeline with subtle #5e6ad2 active state."""
    current = state or default_pipeline_state()
    elapsed_txt = f"{elapsed_ms / 1000:.2f}s" if isinstance(elapsed_ms, (int, float)) else "—"
    status_upper = str(overall_status or "READY").upper()

    if status_upper == "RUNNING":
        badge_bg, badge_fg, badge_bd = "rgba(94,106,210,0.16)", "#c5cbf7", "rgba(94,106,210,0.40)"
    elif status_upper in {"PASS", "VERIFIED"}:
        badge_bg, badge_fg, badge_bd = "rgba(76,183,130,0.10)", "#4cb782", "rgba(76,183,130,0.30)"
    elif status_upper in {"REVISE", "WARN", "ERROR"}:
        badge_bg, badge_fg, badge_bd = "rgba(212,155,75,0.10)", "#d49b4b", "rgba(212,155,75,0.30)"
    else:
        badge_bg, badge_fg, badge_bd = "rgba(255,255,255,0.04)", "#8a8f98", "rgba(255,255,255,0.08)"

    nodes_payload = []
    xs = [12, 214, 416, 618, 820]
    node_w = 186
    node_h = 58
    node_y = 14

    svg_nodes = []
    svg_edges = []

    def _state_colors(st_name: str) -> tuple[str, str, str]:
        if st_name == "running":
            return "#5e6ad2", "#5e6ad2", "#f7f8f8"
        if st_name in {"ok", "done", "revised"}:
            return "rgba(255,255,255,0.13)", "#4cb782", "#f7f8f8"
        if st_name == "warn":
            return "rgba(212,155,75,0.45)", "#d49b4b", "#f7f8f8"
        if st_name == "error":
            return "rgba(217,107,107,0.48)", "#d96b6b", "#f7f8f8"
        return "rgba(255,255,255,0.07)", "#62666d", "#8a8f98"

    # Straight, crisp connecting edges
    for i in range(4):
        x1 = xs[i] + node_w
        y1 = node_y + node_h / 2
        x2 = xs[i + 1]
        y2 = y1
        src_st = str(current.get(AGENT_META[i][0], {}).get("status", "idle"))
        dst_st = str(current.get(AGENT_META[i + 1][0], {}).get("status", "idle"))
        is_active = src_st == "running" or dst_st == "running"
        is_done = src_st in {"ok", "done", "revised"}
        stroke = "#5e6ad2" if is_active else ("rgba(255,255,255,0.22)" if is_done else "rgba(255,255,255,0.09)")
        dash = 'stroke-dasharray="4 3" class="edge-flow"' if is_active else ""
        path_d = f"M {x1} {y1} L {x2} {y2}"
        svg_edges.append(
            f'<path d="{path_d}" fill="none" stroke="{stroke}" stroke-width="1.25" {dash} marker-end="url(#arrow)" />'
        )
        if is_active:
            svg_edges.append(
                f'<circle r="2.4" fill="#5e6ad2">'
                f'<animateMotion dur="1.2s" repeatCount="indefinite" path="{path_d}" />'
                '</circle>'
            )

    # Restrained Verifier -> Analyst revision loop arc
    rev_active = revisions_used > 0 or str(current.get("verifier", {}).get("status", "")) == "warn"
    rev_stroke = "#5e6ad2" if rev_active else "rgba(255,255,255,0.12)"
    rev_label = f"REVISE LOOP · {revisions_used} RETRY" if revisions_used > 0 else "ANALYST ↔ VERIFIER · MAX 1 RETRY"
    rev_text_fill = "#c5cbf7" if rev_active else "#62666d"
    rev_x1 = xs[3] + node_w / 2
    rev_x2 = xs[2] + node_w / 2
    rev_y_start = node_y + node_h
    rev_path = f"M {rev_x1} {rev_y_start} C {rev_x1} {rev_y_start + 34}, {rev_x2} {rev_y_start + 34}, {rev_x2} {rev_y_start + 3}"
    rev_class = "edge-flow" if rev_active else ""
    svg_edges.append(
        f'<path d="{rev_path}" fill="none" stroke="{rev_stroke}" stroke-width="1.2" stroke-dasharray="4 3" class="{rev_class}" marker-end="url(#arrowRev)" />'
    )
    if rev_active:
        svg_edges.append(
            f'<circle r="2.2" fill="#5e6ad2">'
            f'<animateMotion dur="1.9s" repeatCount="indefinite" path="{rev_path}" />'
            '</circle>'
        )
    mid_rev_x = (rev_x1 + rev_x2) / 2
    svg_edges.append(
        f'<rect x="{mid_rev_x - 98}" y="{rev_y_start + 17}" width="196" height="17" rx="4" fill="#0f1011" stroke="{rev_stroke}" stroke-width="1" />'
        f'<text x="{mid_rev_x}" y="{rev_y_start + 28.5}" text-anchor="middle" fill="{rev_text_fill}" font-family="JetBrains Mono, monospace" font-size="8.5" font-weight="500" letter-spacing="0.05em">{html.escape(rev_label)}</text>'
    )

    for idx, (node_id, label, _color, desc) in enumerate(AGENT_META):
        info = current.get(node_id, {"status": "idle", "meta": "Standby"})
        node_status = str(info.get("status", "idle"))
        node_meta = str(info.get("meta", "Standby"))
        short_meta = node_meta if len(node_meta) <= 25 else node_meta[:24].rstrip() + "…"
        border_col, dot_col, label_col = _state_colors(node_status)
        pulse_cls = "dot-pulse" if node_status == "running" else ""
        accent_color = "#5e6ad2" if node_status == "running" else dot_col

        nodes_payload.append({
            "id": node_id,
            "label": label,
            "color": accent_color,
            "status": node_status.upper(),
            "meta": node_meta,
            "desc": desc,
        })

        nx = xs[idx]
        svg_nodes.append(
            f'<g class="dag-node" data-idx="{idx}" style="cursor:pointer">'
            f'<rect x="{nx}" y="{node_y}" width="{node_w}" height="{node_h}" rx="6" fill="#161718" stroke="{border_col}" stroke-width="1.2" />'
            f'<circle class="{pulse_cls}" cx="{nx + 14}" cy="{node_y + 20}" r="3" fill="{dot_col}" />'
            f'<text x="{nx + 24}" y="{node_y + 23.5}" fill="{label_col}" font-family="JetBrains Mono, monospace" font-size="10" font-weight="500" letter-spacing="0.05em">{html.escape(label)}</text>'
            f'<text x="{nx + 14}" y="{node_y + 42}" fill="#8a8f98" font-family="Inter, sans-serif" font-size="10.5">{html.escape(short_meta)}</text>'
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
    color: #f7f8f8;
    font-family: Inter, -apple-system, BlinkMacSystemFont, sans-serif;
    overflow: hidden;
  }}
  .wrap {{
    background: #0f1011;
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 8px;
    padding: 10px 12px 8px 12px;
  }}
  .head {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    margin-bottom: 4px;
  }}
  .head-title {{
    font-family: "JetBrains Mono", ui-monospace, monospace;
    font-size: 9.5px;
    font-weight: 500;
    letter-spacing: 0.07em;
    color: #62666d;
    text-transform: uppercase;
  }}
  .head-right {{
    display: flex;
    align-items: center;
    gap: 8px;
  }}
  .pill {{
    padding: 1px 7px;
    border-radius: 4px;
    font-family: "JetBrains Mono", ui-monospace, monospace;
    font-size: 9px;
    font-weight: 500;
    letter-spacing: 0.05em;
    background: {badge_bg};
    color: {badge_fg};
    border: 1px solid {badge_bd};
  }}
  .time {{
    font-family: "JetBrains Mono", ui-monospace, monospace;
    font-size: 9.5px;
    color: #62666d;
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
    from {{ stroke-dashoffset: 14; }}
    to {{ stroke-dashoffset: 0; }}
  }}
  .dot-pulse {{
    animation: pulse 1.2s ease-in-out infinite;
    transform-box: fill-box;
    transform-origin: center;
  }}
  @keyframes pulse {{
    0%, 100% {{ transform: scale(1); opacity: 1; }}
    50% {{ transform: scale(1.4); opacity: 0.55; }}
  }}
  .dag-node rect:first-child {{
    transition: stroke 120ms ease, fill 120ms ease;
  }}
  .dag-node:hover rect:first-child {{
    fill: #1b1c1d;
    stroke: rgba(255,255,255,0.22);
  }}
  .detail-bar {{
    margin-top: 4px;
    padding-top: 6px;
    border-top: 1px solid rgba(255,255,255,0.06);
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    font-size: 11px;
    color: #8a8f98;
    min-height: 18px;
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
    font-size: 9.5px;
    font-weight: 500;
    color: #f7f8f8;
  }}
  .detail-hint {{
    font-family: "JetBrains Mono", ui-monospace, monospace;
    font-size: 9px;
    color: #62666d;
    white-space: nowrap;
  }}
</style>
</head>
<body>
  <div class="wrap">
    <div class="head">
      <div class="head-title">Pipeline</div>
      <div class="head-right">
        <span class="time">{html.escape(elapsed_txt)}</span>
        <span class="pill">{html.escape(status_upper)}</span>
      </div>
    </div>
    <svg class="dag" viewBox="0 0 1018 112" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="5-Agent Orchestration Pipeline">
      <defs>
        <marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="#62666d" />
        </marker>
        <marker id="arrowRev" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="{rev_stroke}" />
        </marker>
      </defs>
      {"".join(svg_edges)}
      {"".join(svg_nodes)}
    </svg>
    <div class="detail-bar">
      <div class="detail-left">
        <span class="detail-tag" id="d-tag">PIPELINE</span>
        <span id="d-text">Select a stage to inspect its role and latest output summary.</span>
      </div>
      <span class="detail-hint" id="d-status">Click a stage</span>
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
        tagEl.style.color = n.status === "RUNNING" ? "#5e6ad2" : "#f7f8f8";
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
            '<div class="dm-surface-card">'
            '<div class="dm-metric-label">Trace</div>'
            '<div class="dm-metric-sub" style="margin-top:6px;">'
            'Load sample documents or ask a question to inspect step timings and verification results.'
            '</div></div>'
        )
    html_items = []
    for entry in entries[-14:]:
        agent = html.escape(str(entry.get("agent", "AGENT")).upper())
        ts = html.escape(str(entry.get("time", "")))
        dur = entry.get("duration_ms")
        dur_txt = f" · {int(dur)}ms" if isinstance(dur, (int, float)) else ""
        summary = html.escape(str(entry.get("summary", "")))
        html_items.append(
            '<div class="dm-feed-item">'
            '<div class="dm-feed-top">'
            f'<span class="dm-feed-agent">{agent}</span>'
            f'<span class="dm-feed-time">{ts}{dur_txt}</span>'
            '</div>'
            f'<div class="dm-feed-body">{summary}</div>'
            '</div>'
        )
    return "".join(html_items)


def render_metric_card(label: str, value: str, sub: str = "") -> str:
    return (
        '<div class="dm-surface-card">'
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

    return (
        '<div class="dm-surface-card">'
        '<div class="dm-file-row">'
        f'<span class="dm-file-name" title="{html.escape(name)}">{html.escape(name)}</span>'
        f'<span class="dm-file-badge">{html.escape(ext)}</span>'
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
    score_txt = f" · {score:.2f}" if isinstance(score, (int, float)) else ""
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
    body_html = rag_utils.highlight_query_terms(text, highlight_query) if highlight_query else html.escape(text)
    return (
        '<div class="dm-chunk-card">'
        '<div class="dm-chunk-head">'
        f'<span class="dm-chunk-id">{html.escape(chunk_id)}</span>'
        f'<span class="dm-file-badge">{html.escape(ext)}</span>'
        '</div>'
        f'<div class="dm-chunk-meta" style="margin-bottom:5px;">{html.escape(" · ".join(meta_parts))}</div>'
        f'<div class="dm-chunk-body">{body_html}</div>'
        '</div>'
    )


def render_verdict_bar(verdict: str, grounding_score: float, evidence_count: int, revisions: int, total_ms: int) -> str:
    pct = int(round(grounding_score * 100))
    v_cls = "dm-chip-ok" if verdict == "PASS" and pct >= 70 else "dm-chip-warn"
    v_text = "Verified" if verdict == "PASS" else "Needs review"
    rev_cls = "dm-chip-accent" if revisions > 0 else ""
    return (
        '<div class="dm-verdict-bar">'
        f'<span class="dm-chip {v_cls}">{html.escape(v_text)} · {pct}%</span>'
        f'<span class="dm-chip">{int(evidence_count)} sources</span>'
        f'<span class="dm-chip {rev_cls}">Revisions {int(revisions)}</span>'
        f'<span class="dm-chip">{int(total_ms)} ms</span>'
        '</div>'
    )


def render_alert(message: str, level: str = "warn") -> str:
    cls = "dm-alert dm-alert-error" if level == "error" else "dm-alert"
    return f'<div class="{cls}">{html.escape(message)}</div>'
