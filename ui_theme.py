"""Obsidian Studio CSS design tokens and XSS-safe HTML component builders.

Contains zero top-level Streamlit calls so syntax checks and unit tests can import
this module cleanly without Streamlit installed.
"""

import html
from typing import Any, Sequence


AGENT_META: list[tuple[str, str, str]] = [
    ("router", "ROUTER", "#22D3EE"),
    ("retriever", "RETRIEVER", "#38BDF8"),
    ("analyst", "ANALYST", "#818CF8"),
    ("verifier", "VERIFIER", "#34D399"),
    ("synthesizer", "SYNTHESIZER", "#A78BFA"),
]

# Map agents.py internal names to pipeline UI node IDs
AGENT_ROLE_TO_NODE: dict[str, str] = {
    "manager": "router",
    "researcher": "retriever",
    "analyst": "analyst",
    "reviewer": "verifier",
    "formatter": "synthesizer",
}

STUDIO_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500;600&family=Space+Grotesk:wght@500;600;700&display=swap');

:root {
  --dm-bg-canvas: #090B10;
  --dm-bg-sidebar: #0D1017;
  --dm-bg-surface: #11151E;
  --dm-bg-elevated: #161B26;
  --dm-bg-glass: rgba(17, 21, 30, 0.72);
  --dm-bg-hover: rgba(34, 211, 238, 0.06);

  --dm-border-subtle: rgba(148, 163, 184, 0.12);
  --dm-border-default: rgba(148, 163, 184, 0.20);
  --dm-border-strong: rgba(148, 163, 184, 0.32);
  --dm-border-accent: rgba(34, 211, 238, 0.45);

  --dm-text-primary: #F1F5F9;
  --dm-text-secondary: #94A3B8;
  --dm-text-muted: #64748B;
  --dm-text-inverse: #090B10;

  --dm-cyan: #22D3EE;
  --dm-sky: #38BDF8;
  --dm-indigo: #818CF8;
  --dm-violet: #A78BFA;
  --dm-emerald: #34D399;
  --dm-amber: #FBBF24;
  --dm-rose: #FB7185;

  --dm-grad-brand: linear-gradient(135deg, #22D3EE 0%, #818CF8 55%, #A78BFA 100%);
  --dm-grad-cta: linear-gradient(135deg, #06B6D4 0%, #4F46E5 100%);
  --dm-grad-surface: linear-gradient(180deg, rgba(255,255,255,0.03) 0%, rgba(255,255,255,0) 100%);
  --dm-grad-ambient:
    radial-gradient(650px circle at 12% 0%, rgba(34, 211, 238, 0.08), transparent 45%),
    radial-gradient(550px circle at 88% 8%, rgba(129, 140, 248, 0.09), transparent 45%);

  --dm-shadow-card: 0 4px 20px rgba(0, 0, 0, 0.32), inset 0 1px 0 rgba(255, 255, 255, 0.04);
  --dm-shadow-float: 0 12px 32px rgba(0, 0, 0, 0.45);
  --dm-glow-cyan: 0 0 20px rgba(34, 211, 238, 0.22);
  --dm-glow-emerald: 0 0 16px rgba(52, 211, 153, 0.24);
  --dm-glow-indigo: 0 0 18px rgba(129, 140, 248, 0.24);

  --dm-font-display: 'Space Grotesk', sans-serif;
  --dm-font-sans: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
  --dm-font-mono: 'JetBrains Mono', ui-monospace, monospace;

  --dm-radius-sm: 6px;
  --dm-radius-md: 10px;
  --dm-radius-lg: 14px;
  --dm-radius-xl: 18px;
  --dm-radius-pill: 999px;

  --dm-ease: cubic-bezier(0.22, 1, 0.36, 1);
  --dm-dur-fast: 150ms;
  --dm-dur-med: 260ms;
}

.stApp {
  background-color: var(--dm-bg-canvas);
  background-image:
    var(--dm-grad-ambient),
    radial-gradient(rgba(148, 163, 184, 0.06) 1px, transparent 1px);
  background-size: 100% 100%, 28px 28px;
  color: var(--dm-text-primary);
  font-family: var(--dm-font-sans);
}

.block-container {
  max-width: 1380px !important;
  padding: 1.25rem 2rem 3rem 2rem !important;
}

section[data-testid="stSidebar"] {
  background-color: var(--dm-bg-sidebar) !important;
  border-right: 1px solid var(--dm-border-subtle);
}

#MainMenu, footer { visibility: hidden; }
header[data-testid="stHeader"] {
  background: transparent !important;
  height: 2.5rem;
}

::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb {
  background: rgba(148, 163, 184, 0.22);
  border-radius: 999px;
}
::-webkit-scrollbar-thumb:hover { background: rgba(34, 211, 238, 0.45); }

/* Studio Header */
.dm-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
  padding: 12px 18px;
  margin-bottom: 14px;
  background: var(--dm-bg-glass);
  backdrop-filter: blur(12px);
  border: 1px solid var(--dm-border-subtle);
  border-radius: var(--dm-radius-lg);
  box-shadow: var(--dm-shadow-card);
}
.dm-brand { display: flex; align-items: center; gap: 14px; }
.dm-logo-box {
  width: 40px; height: 40px;
  display: grid; place-items: center;
  border-radius: 10px;
  background: rgba(34, 211, 238, 0.08);
  border: 1px solid rgba(34, 211, 238, 0.25);
  box-shadow: var(--dm-glow-cyan);
  flex-shrink: 0;
}
.dm-title {
  margin: 0;
  font-family: var(--dm-font-display);
  font-size: 1.35rem;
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
  font-size: 0.8rem;
  color: var(--dm-text-secondary);
}
.dm-status-pill {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  padding: 6px 12px;
  border-radius: var(--dm-radius-pill);
  font-family: var(--dm-font-mono);
  font-size: 0.68rem;
  font-weight: 600;
  letter-spacing: 0.06em;
  border: 1px solid var(--dm-border-subtle);
  white-space: nowrap;
}
.dm-status-ready {
  color: var(--dm-emerald);
  background: rgba(52, 211, 153, 0.08);
  border-color: rgba(52, 211, 153, 0.28);
}
.dm-status-idle {
  color: var(--dm-amber);
  background: rgba(251, 191, 36, 0.08);
  border-color: rgba(251, 191, 36, 0.28);
}
.dm-pulse-dot {
  width: 7px; height: 7px;
  border-radius: 50%;
  background: currentColor;
  animation: dm-pulse 2s infinite ease-in-out;
}
@keyframes dm-pulse {
  0%, 100% { opacity: 1; transform: scale(1); }
  50% { opacity: 0.4; transform: scale(0.8); }
}

/* KPI Strip */
.dm-kpi-strip {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 10px;
  margin-bottom: 14px;
}
.dm-kpi-tile {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 10px 14px;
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
  font-size: 1.05rem;
  font-weight: 700;
  color: var(--dm-text-primary);
  font-variant-numeric: tabular-nums;
}

/* Animated 5-Node Agent Pipeline */
.dm-pipeline-wrap {
  background: var(--dm-bg-surface);
  border: 1px solid var(--dm-border-subtle);
  border-radius: var(--dm-radius-lg);
  box-shadow: var(--dm-shadow-card);
  padding: 14px 18px 16px 18px;
  margin-bottom: 14px;
}
.dm-pipeline-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 12px;
  font-family: var(--dm-font-mono);
  font-size: 0.68rem;
  letter-spacing: 0.06em;
  color: var(--dm-text-muted);
  text-transform: uppercase;
}
.dm-pipeline {
  display: grid;
  grid-template-columns: 1fr 24px 1fr 24px 1fr 24px 1fr 24px 1fr;
  align-items: center;
}
.dm-agent-node {
  position: relative;
  padding: 11px 12px;
  border-radius: var(--dm-radius-md);
  background: var(--dm-bg-elevated);
  border: 1px solid var(--dm-border-subtle);
  min-width: 0;
  transition: transform var(--dm-dur-fast) var(--dm-ease),
              border-color var(--dm-dur-fast) var(--dm-ease);
}
.dm-agent-node[data-state="running"] {
  border-color: var(--node-color, var(--dm-cyan));
  box-shadow: 0 0 0 1px color-mix(in srgb, var(--node-color, #22D3EE) 35%, transparent),
              0 0 22px color-mix(in srgb, var(--node-color, #22D3EE) 22%, transparent);
  animation: dm-node-breathe 1.6s infinite ease-in-out;
}
.dm-agent-node[data-state="done"],
.dm-agent-node[data-state="ok"],
.dm-agent-node[data-state="revised"] {
  border-color: rgba(52, 211, 153, 0.35);
}
.dm-agent-node[data-state="warn"] {
  border-color: rgba(251, 191, 36, 0.42);
}
.dm-agent-node[data-state="error"] {
  border-color: rgba(251, 113, 133, 0.48);
}
.dm-node-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
  margin-bottom: 4px;
}
.dm-node-name {
  font-family: var(--dm-font-mono);
  font-size: 0.69rem;
  font-weight: 600;
  letter-spacing: 0.05em;
  color: var(--node-color, var(--dm-text-primary));
  white-space: nowrap;
}
.dm-node-dot {
  width: 7px; height: 7px;
  border-radius: 50%;
  background: var(--dm-text-muted);
  flex-shrink: 0;
}
.dm-agent-node[data-state="running"] .dm-node-dot {
  background: var(--node-color, var(--dm-cyan));
  animation: dm-pulse 1.1s infinite ease-in-out;
}
.dm-agent-node[data-state="done"] .dm-node-dot,
.dm-agent-node[data-state="ok"] .dm-node-dot,
.dm-agent-node[data-state="revised"] .dm-node-dot { background: var(--dm-emerald); }
.dm-agent-node[data-state="warn"] .dm-node-dot { background: var(--dm-amber); }
.dm-agent-node[data-state="error"] .dm-node-dot { background: var(--dm-rose); }
.dm-node-meta {
  font-size: 0.72rem;
  color: var(--dm-text-secondary);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.dm-connector {
  width: 24px;
  height: 2px;
  background: linear-gradient(90deg, var(--dm-border-subtle), var(--dm-border-default));
  position: relative;
  overflow: hidden;
}
.dm-connector.is-active::after {
  content: "";
  position: absolute;
  inset: 0;
  background: linear-gradient(90deg, transparent, var(--dm-cyan), transparent);
  animation: dm-flow 1.1s linear infinite;
}
.dm-connector.is-done {
  background: linear-gradient(90deg, rgba(52, 211, 153, 0.45), rgba(34, 211, 238, 0.45));
}
@keyframes dm-flow {
  from { transform: translateX(-100%); }
  to { transform: translateX(100%); }
}
@keyframes dm-node-breathe {
  0%, 100% { transform: translateY(0); }
  50% { transform: translateY(-2px); }
}

/* Bento Cards */
.dm-bento-card {
  background: var(--dm-grad-surface), var(--dm-bg-surface);
  border: 1px solid var(--dm-border-subtle);
  border-radius: var(--dm-radius-lg);
  padding: 15px 17px;
  box-shadow: var(--dm-shadow-card);
  margin-bottom: 10px;
  transition: border-color var(--dm-dur-fast) var(--dm-ease),
              transform var(--dm-dur-fast) var(--dm-ease);
}
.dm-bento-card:hover {
  border-color: var(--dm-border-accent);
  transform: translateY(-1px);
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
  font-size: 1.48rem;
  font-weight: 700;
  color: var(--dm-text-primary);
  font-variant-numeric: tabular-nums;
  margin-top: 4px;
}
.dm-metric-sub {
  font-size: 0.74rem;
  color: var(--dm-text-secondary);
  margin-top: 2px;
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
.dm-badge-pdf { color: #22D3EE; background: rgba(34,211,238,0.12); border: 1px solid rgba(34,211,238,0.28); }
.dm-badge-md  { color: #A78BFA; background: rgba(167,139,250,0.12); border: 1px solid rgba(167,139,250,0.28); }
.dm-badge-txt { color: #34D399; background: rgba(52,211,153,0.12); border: 1px solid rgba(52,211,153,0.28); }
.dm-progress-track {
  height: 4px;
  border-radius: 999px;
  background: rgba(148, 163, 184, 0.14);
  overflow: hidden;
  margin-top: 10px;
}
.dm-progress-fill {
  height: 100%;
  border-radius: 999px;
  background: var(--dm-grad-brand);
}

/* Citation Cards & Inline Pills */
.dm-cite-card {
  background: var(--dm-bg-elevated);
  border: 1px solid var(--dm-border-subtle);
  border-left: 3px solid var(--dm-cyan);
  border-radius: var(--dm-radius-md);
  padding: 12px 14px;
  margin-bottom: 10px;
}
.dm-cite-label {
  font-family: var(--dm-font-mono);
  font-size: 0.72rem;
  font-weight: 600;
  color: var(--dm-cyan);
  margin-bottom: 6px;
}
.dm-cite-excerpt {
  font-size: 0.82rem;
  line-height: 1.55;
  color: var(--dm-text-secondary);
}
.dm-cite-pill {
  display: inline-block;
  padding: 0 6px;
  margin: 0 2px;
  border-radius: 5px;
  font-family: var(--dm-font-mono);
  font-size: 0.7rem;
  font-weight: 600;
  text-decoration: none !important;
  color: var(--dm-cyan) !important;
  background: rgba(34, 211, 238, 0.12);
  border: 1px solid rgba(34, 211, 238, 0.30);
}
.dm-cite-invalid {
  color: var(--dm-rose) !important;
  background: rgba(251, 113, 133, 0.12);
  border-color: rgba(251, 113, 133, 0.35);
}

/* Verification Bar */
.dm-verdict-bar {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  align-items: center;
  margin: 6px 0 10px 0;
}
.dm-chip {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 3px 9px;
  border-radius: var(--dm-radius-pill);
  font-family: var(--dm-font-mono);
  font-size: 0.67rem;
  font-weight: 600;
  border: 1px solid var(--dm-border-subtle);
  background: var(--dm-bg-elevated);
  color: var(--dm-text-secondary);
}
.dm-chip-emerald { color: var(--dm-emerald); border-color: rgba(52,211,153,0.32); background: rgba(52,211,153,0.08); }
.dm-chip-amber   { color: var(--dm-amber);   border-color: rgba(251,191,36,0.32); background: rgba(251,191,36,0.08); }
.dm-chip-cyan    { color: var(--dm-cyan);    border-color: rgba(34,211,238,0.32); background: rgba(34,211,238,0.08); }

/* Live Agent Activity Feed */
.dm-feed-item {
  position: relative;
  padding: 10px 12px 10px 14px;
  border-left: 2px solid var(--node-color, var(--dm-border-default));
  background: rgba(22, 27, 38, 0.68);
  border-radius: 0 var(--dm-radius-md) var(--dm-radius-md) 0;
  margin-bottom: 8px;
}
.dm-feed-top {
  display: flex;
  justify-content: space-between;
  align-items: center;
  font-family: var(--dm-font-mono);
  font-size: 0.69rem;
}
.dm-feed-agent { color: var(--node-color, var(--dm-cyan)); font-weight: 600; }
.dm-feed-time  { color: var(--dm-text-muted); }
.dm-feed-body  { font-size: 0.79rem; color: var(--dm-text-secondary); margin-top: 3px; line-height: 1.45; }

/* Onboarding Progress Strip */
.dm-steps-strip {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 10px;
  margin-bottom: 16px;
}
.dm-step-box {
  padding: 12px 14px;
  border-radius: var(--dm-radius-md);
  background: var(--dm-bg-surface);
  border: 1px solid var(--dm-border-subtle);
  display: flex;
  align-items: center;
  gap: 10px;
}
.dm-step-box.is-done {
  border-color: rgba(52, 211, 153, 0.35);
  background: rgba(52, 211, 153, 0.06);
}
.dm-step-num {
  width: 24px; height: 24px;
  border-radius: 50%;
  display: grid; place-items: center;
  font-family: var(--dm-font-mono);
  font-size: 0.72rem; font-weight: 700;
  background: var(--dm-bg-elevated);
  color: var(--dm-text-secondary);
  border: 1px solid var(--dm-border-default);
  flex-shrink: 0;
}
.dm-step-box.is-done .dm-step-num {
  background: rgba(52, 211, 153, 0.16);
  color: var(--dm-emerald);
  border-color: rgba(52, 211, 153, 0.4);
}
.dm-step-title { font-size: 0.82rem; font-weight: 600; color: var(--dm-text-primary); }
.dm-step-desc  { font-size: 0.72rem; color: var(--dm-text-secondary); }

/* Sidebar Mini Brand */
.dm-sidebar-brand {
  display: flex; align-items: center; gap: 10px;
  padding: 4px 0 12px 0;
  border-bottom: 1px solid var(--dm-border-subtle);
  margin-bottom: 12px;
}
.dm-sidebar-title {
  font-family: var(--dm-font-display);
  font-size: 1.02rem; font-weight: 700;
  color: var(--dm-text-primary); line-height: 1.1;
}
.dm-sidebar-tag {
  font-family: var(--dm-font-mono);
  font-size: 0.64rem; color: var(--dm-cyan);
  letter-spacing: 0.05em;
}

/* Native Alert Card */
.dm-alert {
  padding: 11px 14px;
  border-radius: var(--dm-radius-md);
  font-size: 0.84rem;
  border: 1px solid rgba(251, 191, 36, 0.35);
  background: rgba(251, 191, 36, 0.08);
  color: var(--dm-amber);
  margin: 8px 0;
}
.dm-alert-error {
  border-color: rgba(251, 113, 133, 0.38);
  background: rgba(251, 113, 133, 0.08);
  color: var(--dm-rose);
}

/* Native Streamlit Widget Overrides */
div[data-testid="stChatMessage"] {
  background: var(--dm-bg-surface);
  border: 1px solid var(--dm-border-subtle);
  border-radius: var(--dm-radius-lg);
  padding: 14px 18px;
  margin-bottom: 12px;
  box-shadow: var(--dm-shadow-card);
}
div[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
  background: rgba(34, 211, 238, 0.05);
  border-color: rgba(34, 211, 238, 0.22);
}
button[kind="primary"] {
  background: var(--dm-grad-cta) !important;
  border: none !important;
  color: #FFFFFF !important;
  font-weight: 600 !important;
  border-radius: var(--dm-radius-md) !important;
  box-shadow: var(--dm-glow-cyan);
  transition: transform var(--dm-dur-fast) var(--dm-ease), filter var(--dm-dur-fast) var(--dm-ease);
}
button[kind="primary"]:hover {
  transform: translateY(-1px);
  filter: brightness(1.08);
}
button[kind="secondary"] {
  background: var(--dm-bg-elevated) !important;
  border: 1px solid var(--dm-border-subtle) !important;
  color: var(--dm-text-primary) !important;
  border-radius: var(--dm-radius-md) !important;
  transition: border-color var(--dm-dur-fast) var(--dm-ease),
              background-color var(--dm-dur-fast) var(--dm-ease),
              transform var(--dm-dur-fast) var(--dm-ease);
}
button[kind="secondary"]:hover {
  border-color: var(--dm-border-accent) !important;
  background: var(--dm-bg-hover) !important;
  transform: translateY(-1px);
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
  box-shadow: 0 0 0 2px rgba(34, 211, 238, 0.18) !important;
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
  .dm-pipeline { grid-template-columns: repeat(2, 1fr); gap: 8px; }
  .dm-connector { display: none; }
  .dm-kpi-strip { grid-template-columns: repeat(2, 1fr); }
  .dm-steps-strip { grid-template-columns: 1fr; }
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
        '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" aria-hidden="true">'
        '<path d="M12 2L20.5 7V17L12 22L3.5 17V7L12 2Z" stroke="#22D3EE" stroke-width="1.8" stroke-linejoin="round"/>'
        '<circle cx="12" cy="12" r="3" fill="#22D3EE"/>'
        '</svg>'
        '<div>'
        '<div class="dm-sidebar-title">DocMind</div>'
        '<div class="dm-sidebar-tag">V2 · RAG STUDIO</div>'
        '</div>'
        '</div>'
    )


def render_header(indexed: bool = False, file_count: int = 0) -> str:
    pill_class = "dm-status-ready" if indexed else "dm-status-idle"
    pill_text = f"INDEX READY · {int(file_count)}" if indexed else "AWAITING DOCS"
    return (
        '<div class="dm-header">'
        '<div class="dm-brand">'
        '<div class="dm-logo-box">'
        '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" aria-hidden="true">'
        '<path d="M12 2L20.5 7V17L12 22L3.5 17V7L12 2Z" stroke="url(#dmGrad)" stroke-width="1.8" stroke-linejoin="round"/>'
        '<circle cx="12" cy="12" r="3" fill="#22D3EE"/>'
        '<path d="M12 2V9M20.5 7L14.6 10.5M3.5 7L9.4 10.5M12 22V15" stroke="url(#dmGrad)" stroke-width="1.3" opacity="0.75"/>'
        '<defs><linearGradient id="dmGrad" x1="3" y1="2" x2="21" y2="22">'
        '<stop stop-color="#22D3EE"/><stop offset="1" stop-color="#A78BFA"/>'
        '</linearGradient></defs></svg>'
        '</div>'
        '<div>'
        '<h1 class="dm-title">DocMind <span class="dm-title-accent">Studio</span></h1>'
        '<p class="dm-subtitle">Grounded RAG &amp; multi-agent intelligence over your documents</p>'
        '</div>'
        '</div>'
        f'<div class="dm-status-pill {pill_class}"><span class="dm-pulse-dot"></span>{html.escape(pill_text)}</div>'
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


def render_onboarding_steps(has_key: bool, has_docs: bool, has_chat: bool) -> str:
    steps = [
        ("1", "API Key", "Add Gemini key in sidebar", has_key),
        ("2", "Upload Docs", "Index PDF, MD, or TXT files", has_docs),
        ("3", "Analyze", "Ask in Q&A or Agent Studio", has_chat),
    ]
    cards = []
    for num, title, desc, done in steps:
        cls = "dm-step-box is-done" if done else "dm-step-box"
        badge = "✓" if done else num
        cards.append(
            f'<div class="{cls}">'
            f'<div class="dm-step-num">{html.escape(badge)}</div>'
            f'<div><div class="dm-step-title">{html.escape(title)}</div>'
            f'<div class="dm-step-desc">{html.escape(desc)}</div></div>'
            f'</div>'
        )
    return f'<div class="dm-steps-strip">{"".join(cards)}</div>'


def render_pipeline(
    state: dict[str, dict[str, str]] | None = None,
    overall_status: str = "READY",
    elapsed_ms: int | None = None,
) -> str:
    current = state or default_pipeline_state()
    elapsed_txt = f" · {elapsed_ms / 1000:.2f}s" if isinstance(elapsed_ms, (int, float)) else ""
    parts = []
    for idx, (node_id, label, color) in enumerate(AGENT_META):
        info = current.get(node_id, {"status": "idle", "meta": "Standby"})
        node_status = str(info.get("status", "idle"))
        node_meta = html.escape(str(info.get("meta", "")))
        parts.append(
            f'<div class="dm-agent-node" data-state="{html.escape(node_status)}" style="--node-color:{color}">'
            f'<div class="dm-node-head">'
            f'<span class="dm-node-name">{html.escape(label)}</span>'
            f'<span class="dm-node-dot"></span>'
            f'</div>'
            f'<div class="dm-node-meta">{node_meta}</div>'
            f'</div>'
        )
        if idx < len(AGENT_META) - 1:
            next_id = AGENT_META[idx + 1][0]
            next_state = current.get(next_id, {}).get("status", "idle")
            conn_cls = "dm-connector"
            if node_status == "running" or next_state == "running":
                conn_cls += " is-active"
            elif node_status in {"done", "ok", "revised"}:
                conn_cls += " is-done"
            parts.append(f'<div class="{conn_cls}"></div>')

    return (
        '<div class="dm-pipeline-wrap">'
        '<div class="dm-pipeline-header">'
        '<span>5-Agent Orchestration Pipeline</span>'
        f'<span>Status: {html.escape(overall_status)}{html.escape(elapsed_txt)}</span>'
        '</div>'
        f'<div class="dm-pipeline">{"".join(parts)}</div>'
        '</div>'
    )


def render_activity_feed(entries: Sequence[dict[str, Any]]) -> str:
    if not entries:
        return (
            '<div class="dm-bento-card">'
            '<div class="dm-metric-label">Agent Activity Feed</div>'
            '<div class="dm-metric-sub" style="margin-top:6px;">'
            'Run a query in Multi-Agent Studio to watch live handoffs, timings, and verification notes.'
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


def render_citation_card(label: str, excerpt: str, score: float | None = None, anchor_id: str | None = None) -> str:
    id_attr = f' id="{html.escape(anchor_id)}"' if anchor_id else ""
    score_txt = f" · relevance {score:.2f}" if isinstance(score, (int, float)) else ""
    return (
        f'<div class="dm-cite-card"{id_attr}>'
        f'<div class="dm-cite-label">{html.escape(label)}{html.escape(score_txt)}</div>'
        f'<div class="dm-cite-excerpt">{html.escape(excerpt)}</div>'
        '</div>'
    )


def render_verdict_bar(verdict: str, grounding_score: float, evidence_count: int, revisions: int, total_ms: int) -> str:
    pct = int(round(grounding_score * 100))
    v_cls = "dm-chip-emerald" if verdict == "PASS" and pct >= 70 else "dm-chip-amber"
    v_text = "VERIFIED" if verdict == "PASS" else "NEEDS REVIEW"
    return (
        '<div class="dm-verdict-bar">'
        f'<span class="dm-chip {v_cls}">{html.escape(v_text)} · {pct}% GROUNDING</span>'
        f'<span class="dm-chip dm-chip-cyan">{int(evidence_count)} SOURCES</span>'
        f'<span class="dm-chip">REVISIONS {int(revisions)}</span>'
        f'<span class="dm-chip">{int(total_ms)} ms</span>'
        '</div>'
    )


def render_alert(message: str, level: str = "warn") -> str:
    cls = "dm-alert dm-alert-error" if level == "error" else "dm-alert"
    return f'<div class="{cls}">{html.escape(message)}</div>'
