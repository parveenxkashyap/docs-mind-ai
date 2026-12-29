# Security Policy

## Reporting a Vulnerability

If you discover a security vulnerability in DocMind, please report it privately instead of opening a public issue.

- Use **GitHub Security Advisories** ("Report a vulnerability") on [`parveenxkashyap/docs-mind-ai`](https://github.com/parveenxkashyap/docs-mind-ai/security/advisories).
- Include reproduction steps, affected files or endpoints, and potential impact.

You can expect an acknowledgment within 72 hours and a fix or mitigation plan once the issue is verified.

## Security Model

- **Session-only API keys:** Provider API keys submitted through the UI are passed per request and kept in browser/session memory. They are never written to `os.environ`, disk, or application logs.
- **No secrets in git:** Keep credentials in your local `.env` (gitignored). Use `.env.example` for placeholder names only.
- **Custom endpoints:** When connecting to a Custom OpenAI-compatible URL, only use endpoints you trust.
- **Client-side standalone mode:** On GitHub Pages, uploaded documents are chunked and queried locally in the browser and sent only to the LLM provider you select.
- **Anthropic CORS:** Anthropic requests require the local FastAPI backend (`server.py`) so browser CORS restrictions are respected without exposing keys to third-party proxies.
