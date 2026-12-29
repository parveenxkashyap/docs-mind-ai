import { useEffect, useState } from 'react';
import { Eye, EyeOff, X } from 'lucide-react';
import type { ProviderSpec } from '../types/docmind';
import { validateProviderKey } from '../api/client';

interface ApiKeyModalProps {
  open: boolean;
  providers: ProviderSpec[];
  initialProviderId: string;
  apiKeys: Record<string, string>;
  ollamaUrl: string;
  customBaseUrl: string;
  customModel: string;
  notice?: string | null;
  onSaveKey: (providerId: string, key: string) => void;
  onClearKey: (providerId: string) => void;
  onSaveOllamaUrl: (url: string) => void;
  onSaveCustomConfig: (config: { baseUrl: string; model: string; apiKey: string }) => void;
  onClose: () => void;
}

export function ApiKeyModal({
  open,
  providers,
  initialProviderId,
  apiKeys,
  ollamaUrl,
  customBaseUrl,
  customModel,
  notice,
  onSaveKey,
  onClearKey,
  onSaveOllamaUrl,
  onSaveCustomConfig,
  onClose,
}: ApiKeyModalProps) {
  const [selectedId, setSelectedId] = useState(initialProviderId);
  const [draftKey, setDraftKey] = useState('');
  const [draftUrl, setDraftUrl] = useState(ollamaUrl);
  const [draftCustomBaseUrl, setDraftCustomBaseUrl] = useState(customBaseUrl);
  const [draftCustomModel, setDraftCustomModel] = useState(customModel);
  const [showKey, setShowKey] = useState(false);
  const [status, setStatus] = useState<{ level: string; message: string } | null>(null);
  const [checking, setChecking] = useState(false);

  useEffect(() => {
    if (open) {
      setSelectedId(initialProviderId);
      setDraftKey(apiKeys[initialProviderId] ?? '');
      setDraftUrl(ollamaUrl);
      setDraftCustomBaseUrl(customBaseUrl);
      setDraftCustomModel(customModel);
      setStatus(null);
      setShowKey(false);
    }
  }, [open, initialProviderId, apiKeys, ollamaUrl, customBaseUrl, customModel]);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, onClose]);

  if (!open) return null;

  const spec = providers.find((p) => p.id === selectedId) ?? providers[0];

  const handleSelectProvider = (pid: string) => {
    setSelectedId(pid);
    setDraftKey(apiKeys[pid] ?? '');
    setStatus(null);
    setShowKey(false);
  };

  const handleSave = async () => {
    setChecking(true);
    try {
      if (spec.auth_type === 'local') {
        const cleanUrl = draftUrl.trim() || 'http://localhost:11434';
        const res = await validateProviderKey({ provider: spec.id, baseUrl: cleanUrl });
        onSaveOllamaUrl(cleanUrl);
        setStatus({ level: res.level, message: res.message });
      } else if (spec.auth_type === 'custom') {
        const cleanUrl = draftCustomBaseUrl.trim();
        const cleanModel = draftCustomModel.trim();
        const cleanKey = draftKey.trim();
        const res = await validateProviderKey({
          provider: spec.id,
          baseUrl: cleanUrl,
          apiKey: cleanKey || undefined,
        });
        if (!cleanModel) {
          setStatus({ level: 'error', message: 'Enter a Model ID (e.g. deepseek-chat, llama3.2).' });
          return;
        }
        if (res.ok) {
          onSaveCustomConfig({ baseUrl: cleanUrl, model: cleanModel, apiKey: cleanKey });
        }
        setStatus({ level: res.level, message: res.message });
      } else {
        const clean = draftKey.trim();
        const res = await validateProviderKey({ provider: spec.id, apiKey: clean });
        if (clean) onSaveKey(spec.id, clean);
        setStatus({ level: res.level, message: res.message });
      }
    } finally {
      setChecking(false);
    }
  };

  const handleClear = () => {
    if (spec.auth_type === 'custom') {
      onSaveCustomConfig({ baseUrl: '', model: '', apiKey: '' });
      setDraftCustomBaseUrl('');
      setDraftCustomModel('');
      setDraftKey('');
      setStatus({ level: 'info', message: 'Custom endpoint cleared from session.' });
      return;
    }
    onClearKey(spec.id);
    setDraftKey('');
    setStatus({ level: 'info', message: `${spec.short_label} key cleared from session.` });
  };

  const statusColor =
    status?.level === 'ok'
      ? 'text-[#3f9b6c]'
      : status?.level === 'warn'
        ? 'text-[#c48a2d]'
        : status?.level === 'error'
          ? 'text-[#d15656]'
          : 'text-[#8a8f98]';

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 p-4"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="w-full max-w-[440px] rounded-[8px] bg-[#161718] border border-[rgba(255,255,255,0.12)] popover-shadow overflow-hidden">
        <div className="h-[48px] px-4 border-b border-[rgba(255,255,255,0.07)] flex items-center justify-between">
          <h2 className="text-[13.5px] font-semibold text-[#f7f8f8]">Connect a Model / API Key</h2>
          <button
            type="button"
            onClick={onClose}
            className="w-7 h-7 rounded-[6px] flex items-center justify-center text-[#8a8f98] hover:text-[#f7f8f8] hover:bg-[#1b1c1d] transition-crisp"
            aria-label="Close modal"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="p-4 space-y-4">
          {notice && (
            <p className="text-[12px] leading-[17px] text-[#f7f8f8] bg-[rgba(94,106,210,0.12)] border border-[rgba(94,106,210,0.35)] rounded-[6px] px-3 py-2">
              {notice}
            </p>
          )}

          <div className="grid grid-cols-3 sm:grid-cols-4 gap-1.5">
            {providers.map((p) => {
              const active = p.id === spec.id;
              return (
                <button
                  key={p.id}
                  type="button"
                  onClick={() => handleSelectProvider(p.id)}
                  className={`h-[32px] px-2 rounded-[6px] text-[12px] font-medium border transition-crisp truncate ${
                    active
                      ? 'bg-[#222326] border-[rgba(94,106,210,0.45)] text-[#f7f8f8]'
                      : 'bg-[#0f1011] border-[rgba(255,255,255,0.07)] text-[#8a8f98] hover:text-[#f7f8f8] hover:bg-[#1b1c1d]'
                  }`}
                >
                  {p.short_label}
                </button>
              );
            })}
          </div>

          {spec.auth_type === 'local' ? (
            <div className="space-y-1.5">
              <label className="block text-[12px] font-medium text-[#8a8f98]">
                Ollama base URL
              </label>
              <input
                type="text"
                value={draftUrl}
                onChange={(e) => setDraftUrl(e.target.value)}
                placeholder="http://localhost:11434"
                className="w-full h-[36px] px-3 rounded-[6px] bg-[#0f1011] border border-[rgba(255,255,255,0.09)] focus:border-[rgba(94,106,210,0.45)] focus:outline-none text-[13px] font-mono text-[#f7f8f8] placeholder:text-[#62666d]"
              />
              <p className="text-[11.5px] text-[#62666d]">
                Local inference on your machine. No API key required.
              </p>
            </div>
          ) : spec.auth_type === 'custom' ? (
            <div className="space-y-3">
              <div className="space-y-1.5">
                <label className="block text-[12px] font-medium text-[#8a8f98]">
                  Base URL
                </label>
                <input
                  type="text"
                  value={draftCustomBaseUrl}
                  onChange={(e) => setDraftCustomBaseUrl(e.target.value)}
                  placeholder="https://api.deepseek.com/v1 or http://localhost:1234/v1"
                  className="w-full h-[36px] px-3 rounded-[6px] bg-[#0f1011] border border-[rgba(255,255,255,0.09)] focus:border-[rgba(94,106,210,0.45)] focus:outline-none text-[13px] font-mono text-[#f7f8f8] placeholder:text-[#62666d]"
                />
              </div>

              <div className="space-y-1.5">
                <label className="block text-[12px] font-medium text-[#8a8f98]">
                  Model ID
                </label>
                <input
                  type="text"
                  value={draftCustomModel}
                  onChange={(e) => setDraftCustomModel(e.target.value)}
                  placeholder="deepseek-chat, mistral-small-latest, llama-3.2..."
                  className="w-full h-[36px] px-3 rounded-[6px] bg-[#0f1011] border border-[rgba(255,255,255,0.09)] focus:border-[rgba(94,106,210,0.45)] focus:outline-none text-[13px] font-mono text-[#f7f8f8] placeholder:text-[#62666d]"
                />
              </div>

              <div className="space-y-1.5">
                <label className="block text-[12px] font-medium text-[#8a8f98]">
                  API key (optional)
                </label>
                <div className="relative">
                  <input
                    type={showKey ? 'text' : 'password'}
                    value={draftKey}
                    onChange={(e) => setDraftKey(e.target.value)}
                    placeholder="Leave blank for local servers like LM Studio / vLLM"
                    autoComplete="off"
                    className="w-full h-[36px] pl-3 pr-9 rounded-[6px] bg-[#0f1011] border border-[rgba(255,255,255,0.09)] focus:border-[rgba(94,106,210,0.45)] focus:outline-none text-[13px] font-mono text-[#f7f8f8] placeholder:text-[#62666d]"
                  />
                  <button
                    type="button"
                    onClick={() => setShowKey((v) => !v)}
                    className="absolute right-2 top-1/2 -translate-y-1/2 text-[#62666d] hover:text-[#f7f8f8]"
                    aria-label={showKey ? 'Hide key' : 'Show key'}
                  >
                    {showKey ? <EyeOff className="w-3.5 h-3.5" /> : <Eye className="w-3.5 h-3.5" />}
                  </button>
                </div>
              </div>
            </div>
          ) : (
            <div className="space-y-1.5">
              <label className="block text-[12px] font-medium text-[#8a8f98]">
                {spec.label} API key
              </label>
              <div className="relative">
                <input
                  type={showKey ? 'text' : 'password'}
                  value={draftKey}
                  onChange={(e) => setDraftKey(e.target.value)}
                  placeholder={spec.key_prefix_hint || 'Paste API key'}
                  autoComplete="off"
                  className="w-full h-[36px] pl-3 pr-9 rounded-[6px] bg-[#0f1011] border border-[rgba(255,255,255,0.09)] focus:border-[rgba(94,106,210,0.45)] focus:outline-none text-[13px] font-mono text-[#f7f8f8] placeholder:text-[#62666d]"
                />
                <button
                  type="button"
                  onClick={() => setShowKey((v) => !v)}
                  className="absolute right-2 top-1/2 -translate-y-1/2 text-[#62666d] hover:text-[#f7f8f8]"
                  aria-label={showKey ? 'Hide key' : 'Show key'}
                >
                  {showKey ? <EyeOff className="w-3.5 h-3.5" /> : <Eye className="w-3.5 h-3.5" />}
                </button>
              </div>
              <p className="text-[11.5px] text-[#62666d]">
                Stored in memory for this session only. Never written to environment variables or logs.
              </p>
            </div>
          )}

          {spec.browser_note && (
            <p className="text-[11.5px] text-[#8a8f98] leading-[17px]">{spec.browser_note}</p>
          )}

          {status && <p className={`text-[12px] leading-[17px] ${statusColor}`}>{status.message}</p>}

          <div className="flex items-center justify-between pt-1">
            {spec.auth_type === 'api_key' || spec.auth_type === 'custom' ? (
              <button
                type="button"
                onClick={handleClear}
                className="h-[32px] px-3 rounded-[6px] text-[12px] font-medium text-[#8a8f98] hover:text-[#f7f8f8] hover:bg-[#1b1c1d] transition-crisp"
              >
                Clear
              </button>
            ) : (
              <span />
            )}
            <button
              type="button"
              onClick={handleSave}
              disabled={checking}
              className="h-[32px] px-3.5 rounded-[6px] bg-[#5e6ad2] hover:bg-[#6b77de] disabled:opacity-60 text-[12px] font-medium text-[#f7f8f8] transition-crisp"
            >
              {checking
                ? 'Checking…'
                : spec.auth_type === 'local'
                  ? 'Test connection'
                  : 'Save for session'}
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
