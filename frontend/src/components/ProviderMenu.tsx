import { useEffect, useRef, useState } from 'react';
import { Check, ChevronDown, KeyRound } from 'lucide-react';
import type { ProviderSpec } from '../types/docmind';

interface ProviderMenuProps {
  providers: ProviderSpec[];
  providerId: string;
  modelId: string;
  customModel: string;
  isReady: (providerId: string) => boolean;
  onSelect: (providerId: string, modelId: string) => void;
  onOpenKeys: (providerId?: string) => void;
}

export function ProviderMenu({
  providers,
  providerId,
  modelId,
  customModel,
  isReady,
  onSelect,
  onOpenKeys,
}: ProviderMenuProps) {
  const [open, setOpen] = useState(false);
  const [expanded, setExpanded] = useState<string>(providerId);
  const ref = useRef<HTMLDivElement>(null);

  useEffect(() => {
    setExpanded(providerId);
  }, [providerId]);

  useEffect(() => {
    if (!open) return;
    const onDocClick = (e: MouseEvent) => {
      if (ref.current && !ref.current.contains(e.target as Node)) setOpen(false);
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setOpen(false);
    };
    document.addEventListener('mousedown', onDocClick);
    document.addEventListener('keydown', onKey);
    return () => {
      document.removeEventListener('mousedown', onDocClick);
      document.removeEventListener('keydown', onKey);
    };
  }, [open]);

  const currentProvider = providers.find((p) => p.id === providerId) ?? providers[0];
  const currentModelLabel =
    providerId === 'custom'
      ? customModel.trim() || 'Configure endpoint'
      : currentProvider?.models.find((m) => m.id === modelId)?.label ??
        currentProvider?.models[0]?.label ??
        '2.5 Flash';

  return (
    <div ref={ref} className="relative">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        className="h-[30px] px-2.5 rounded-[6px] border border-[rgba(255,255,255,0.07)] bg-[#161718] hover:bg-[#1b1c1d] text-[12px] font-medium text-[#f7f8f8] flex items-center gap-1.5 transition-crisp whitespace-nowrap"
        aria-haspopup="listbox"
        aria-expanded={open}
      >
        <span className="truncate max-w-[160px] sm:max-w-[220px]">
          {currentProvider?.short_label ?? 'Gemini'} · {currentModelLabel}
        </span>
        <ChevronDown className="w-3.5 h-3.5 text-[#8a8f98] shrink-0" />
      </button>

      {open && (
        <div className="absolute right-0 mt-1.5 w-[264px] rounded-[8px] bg-[#161718] border border-[rgba(255,255,255,0.12)] popover-shadow z-50 overflow-hidden">
          <div className="max-h-[340px] overflow-y-auto p-1.5 space-y-0.5">
            {providers.map((p) => {
              const isExpanded = expanded === p.id;
              const ready = isReady(p.id);
              return (
                <div key={p.id}>
                  <button
                    type="button"
                    onClick={() => {
                      if (p.auth_type === 'custom') {
                        onSelect(p.id, customModel.trim() || 'custom-model');
                        setOpen(false);
                        if (!ready) onOpenKeys(p.id);
                        return;
                      }
                      setExpanded(isExpanded ? '' : p.id);
                    }}
                    className="w-full px-2.5 py-1.5 rounded-[6px] hover:bg-[#1b1c1d] flex items-center justify-between text-left transition-crisp"
                  >
                    <span className="text-[12.5px] font-medium text-[#f7f8f8] truncate">
                      {p.auth_type === 'custom' ? 'Custom (OpenAI-Compatible)' : p.short_label}
                    </span>
                    <span
                      className={`text-[11px] shrink-0 ml-2 ${
                        ready ? 'text-[#3f9b6c]' : 'text-[#62666d]'
                      }`}
                    >
                      {ready ? 'Ready' : 'Add key'}
                    </span>
                  </button>

                  {p.auth_type !== 'custom' && isExpanded && (
                    <div className="pl-2 pr-1 pb-1 space-y-0.5">
                      {p.models.map((m) => {
                        const selected = p.id === providerId && m.id === modelId;
                        return (
                          <button
                            key={m.id}
                            type="button"
                            onClick={() => {
                              onSelect(p.id, m.id);
                              setOpen(false);
                            }}
                            className={`w-full px-2.5 py-1.5 rounded-[5px] flex items-center justify-between text-[12px] transition-crisp ${
                              selected
                                ? 'bg-[#222326] text-[#f7f8f8]'
                                : 'text-[#8a8f98] hover:text-[#f7f8f8] hover:bg-[#1b1c1d]'
                            }`}
                          >
                            <span className="truncate">{m.label}</span>
                            {selected && <Check className="w-3.5 h-3.5 text-[#5e6ad2] shrink-0" />}
                          </button>
                        );
                      })}
                    </div>
                  )}
                </div>
              );
            })}
          </div>

          <div className="border-t border-[rgba(255,255,255,0.07)] p-1.5">
            <button
              type="button"
              onClick={() => {
                setOpen(false);
                onOpenKeys(providerId);
              }}
              className="w-full px-2.5 py-1.5 rounded-[6px] hover:bg-[#1b1c1d] text-[12px] font-medium text-[#8a8f98] hover:text-[#f7f8f8] flex items-center gap-2 transition-crisp"
            >
              <KeyRound className="w-3.5 h-3.5" />
              <span>API keys &amp; settings…</span>
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
