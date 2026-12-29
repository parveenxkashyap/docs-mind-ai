import type {
  ChatResponse,
  ChunkRecord,
  ProviderSpec,
  QueryMode,
  SourceDoc,
  SourcesResponse,
  UploadResponse,
} from '../types/docmind';
import {
  DEFAULT_PROVIDERS,
  standaloneChat,
  standaloneDeleteSource,
  standaloneGetChunks,
  standaloneListSources,
  standaloneLoadSample,
  standaloneToggleSource,
  standaloneUploadFiles,
} from './standalone';

const SESSION_ID = 'docmind-web';

let backendAvailable: boolean | null = null;
let healthPromise: Promise<boolean> | null = null;

export async function detectBackend(): Promise<boolean> {
  if (backendAvailable !== null) return backendAvailable;
  if (healthPromise) return healthPromise;

  healthPromise = (async () => {
    try {
      const controller = new AbortController();
      const timeout = window.setTimeout(() => controller.abort(), 1800);
      const res = await fetch('/api/health', { signal: controller.signal });
      window.clearTimeout(timeout);
      if (!res.ok) {
        backendAvailable = false;
        return false;
      }
      const data = await res.json().catch(() => null);
      backendAvailable = Boolean(data && data.status === 'ok');
      return backendAvailable;
    } catch {
      backendAvailable = false;
      return false;
    }
  })();

  return healthPromise;
}

export function isBackendConnected(): boolean {
  return backendAvailable === true;
}

function headers(extra?: Record<string, string>): Record<string, string> {
  return {
    'X-DocMind-Session': SESSION_ID,
    ...extra,
  };
}

export async function fetchProviders(): Promise<ProviderSpec[]> {
  const hasApi = await detectBackend();
  if (!hasApi) return DEFAULT_PROVIDERS;
  try {
    const res = await fetch('/api/providers', { headers: headers() });
    if (!res.ok) return DEFAULT_PROVIDERS;
    const data = await res.json();
    return Array.isArray(data.providers) && data.providers.length > 0
      ? data.providers
      : DEFAULT_PROVIDERS;
  } catch {
    return DEFAULT_PROVIDERS;
  }
}

export async function fetchSources(): Promise<SourcesResponse> {
  const hasApi = await detectBackend();
  if (!hasApi) return standaloneListSources();
  const res = await fetch('/api/sources', { headers: headers() });
  if (!res.ok) throw new Error('Failed to load sources.');
  return res.json();
}

export async function loadSampleWorkspace(): Promise<SourcesResponse> {
  const hasApi = await detectBackend();
  if (!hasApi) return standaloneLoadSample();
  const res = await fetch('/api/sources/sample', { method: 'POST', headers: headers() });
  if (!res.ok) throw new Error('Failed to load sample workspace.');
  return res.json();
}

export async function uploadSourceFiles(files: File[]): Promise<UploadResponse> {
  const hasApi = await detectBackend();
  if (!hasApi) return standaloneUploadFiles(files);
  const form = new FormData();
  for (const file of files) form.append('files', file);
  const res = await fetch('/api/sources', {
    method: 'POST',
    headers: headers(),
    body: form,
  });
  if (!res.ok) {
    const data = await res.json().catch(() => ({}));
    throw new Error(data.detail || 'Upload failed.');
  }
  return res.json();
}

export async function toggleSourceActive(docHash: string, active: boolean): Promise<SourcesResponse> {
  const hasApi = await detectBackend();
  if (!hasApi) return standaloneToggleSource(docHash, active);
  const res = await fetch(`/api/sources/${encodeURIComponent(docHash)}`, {
    method: 'PATCH',
    headers: headers({ 'Content-Type': 'application/json' }),
    body: JSON.stringify({ active }),
  });
  if (!res.ok) throw new Error('Failed to update source.');
  return res.json();
}

export async function deleteSourceDoc(docHash: string): Promise<SourcesResponse> {
  const hasApi = await detectBackend();
  if (!hasApi) return standaloneDeleteSource(docHash);
  const res = await fetch(`/api/sources/${encodeURIComponent(docHash)}`, {
    method: 'DELETE',
    headers: headers(),
  });
  if (!res.ok) throw new Error('Failed to remove source.');
  return res.json();
}

export async function fetchSourceChunks(
  docHash: string
): Promise<{ source: SourceDoc; chunks: ChunkRecord[] }> {
  const hasApi = await detectBackend();
  if (!hasApi) return standaloneGetChunks(docHash);
  const res = await fetch(`/api/sources/${encodeURIComponent(docHash)}/chunks`, {
    headers: headers(),
  });
  if (!res.ok) throw new Error('Failed to load document chunks.');
  return res.json();
}

export async function sendChatQuery(params: {
  question: string;
  mode: QueryMode;
  provider: string;
  model: string;
  apiKey?: string;
  baseUrl?: string;
  docFilter?: string[];
  topK?: number;
}): Promise<ChatResponse> {
  const hasApi = await detectBackend();
  if (!hasApi) return standaloneChat(params);
  const res = await fetch('/api/chat', {
    method: 'POST',
    headers: headers({ 'Content-Type': 'application/json' }),
    body: JSON.stringify({
      question: params.question,
      mode: params.mode,
      provider: params.provider,
      model: params.model,
      api_key: params.apiKey || undefined,
      base_url: params.baseUrl || undefined,
      doc_filter: params.docFilter,
      top_k: params.topK ?? 5,
    }),
  });
  if (!res.ok) {
    const data = await res.json().catch(() => ({}));
    throw new Error(data.detail || `Request failed (HTTP ${res.status}).`);
  }
  return res.json();
}

export async function validateProviderKey(params: {
  provider: string;
  apiKey?: string;
  baseUrl?: string;
}): Promise<{ ok: boolean; level: string; message: string; models?: string[] }> {
  const hasApi = await detectBackend();
  if (!hasApi) {
    if (params.provider === 'ollama') {
      const root = (params.baseUrl || 'http://localhost:11434').replace(/\/$/, '');
      try {
        const res = await fetch(`${root}/api/tags`);
        if (!res.ok) return { ok: false, level: 'error', message: `Ollama returned HTTP ${res.status}.` };
        const data = await res.json();
        const models = Array.isArray(data.models)
          ? data.models.map((m: { name?: string }) => m.name).filter(Boolean)
          : [];
        return {
          ok: true,
          level: 'ok',
          message: `Connected to Ollama (${models.length} local model${models.length === 1 ? '' : 's'}).`,
          models,
        };
      } catch {
        return {
          ok: false,
          level: 'error',
          message: 'Could not reach local Ollama. Start Ollama with CORS enabled.',
        };
      }
    }
    if (params.provider === 'custom') {
      const root = (params.baseUrl || '').trim();
      if (!root) return { ok: false, level: 'info', message: 'Enter an OpenAI-compatible Base URL (e.g. http://localhost:1234/v1).' };
      if (!/^https?:\/\/.+/.test(root)) {
        return { ok: false, level: 'error', message: 'Base URL must start with http:// or https://.' };
      }
      return { ok: true, level: 'ok', message: 'Custom endpoint saved for this session.' };
    }
    if (params.provider === 'anthropic') {
      return {
        ok: true,
        level: 'warn',
        message: 'Key noted. Anthropic requires the local FastAPI backend (`uvicorn server:app`) for live calls due to browser CORS.',
      };
    }
    const key = (params.apiKey || '').trim();
    if (!key) return { ok: false, level: 'info', message: 'Enter an API key to enable live queries.' };
    if (key.length < 16) return { ok: false, level: 'error', message: 'API key looks too short.' };
    return { ok: true, level: 'ok', message: 'Key saved for this browser session.' };
  }

  const res = await fetch('/api/providers/validate', {
    method: 'POST',
    headers: headers({ 'Content-Type': 'application/json' }),
    body: JSON.stringify({
      provider: params.provider,
      api_key: params.apiKey || undefined,
      base_url: params.baseUrl || undefined,
    }),
  });
  if (!res.ok) {
    const data = await res.json().catch(() => ({}));
    return { ok: false, level: 'error', message: data.detail || 'Validation failed.' };
  }
  return res.json();
}
