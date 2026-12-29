import { useEffect, useRef } from 'react';
import { ArrowUp, Square } from 'lucide-react';
import type { QueryMode } from '../types/docmind';

interface ComposerProps {
  value: string;
  onChange: (value: string) => void;
  onSubmit: () => void;
  mode: QueryMode;
  onModeChange: (mode: QueryMode) => void;
  activeCount: number;
  loading: boolean;
  disabled: boolean;
}

export function Composer({
  value,
  onChange,
  onSubmit,
  mode,
  onModeChange,
  activeCount,
  loading,
  disabled,
}: ComposerProps) {
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = 'auto';
    el.style.height = `${Math.min(180, Math.max(46, el.scrollHeight))}px`;
  }, [value]);

  const canSend = !loading && !disabled && value.trim().length > 0;

  return (
    <div className="sticky bottom-0 pb-4 pt-3 bg-gradient-to-t from-[#08090a] via-[#08090a] to-transparent shrink-0">
      <div className="max-w-[720px] mx-auto px-4 sm:px-6">
        <div className="bg-[#161718] border border-[rgba(255,255,255,0.09)] rounded-[8px] focus-within:border-[rgba(94,106,210,0.45)] transition-crisp">
          <textarea
            ref={textareaRef}
            rows={1}
            value={value}
            onChange={(e) => onChange(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault();
                if (canSend) onSubmit();
              }
            }}
            placeholder={
              activeCount === 0
                ? 'Add a source to ask questions…'
                : 'Ask a question about your sources…'
            }
            disabled={disabled && activeCount === 0}
            className="w-full min-h-[46px] max-h-[180px] resize-none bg-transparent px-3.5 pt-3 pb-1 text-[14px] leading-[21px] text-[#f7f8f8] placeholder:text-[#62666d] focus:outline-none disabled:opacity-60"
          />

          <div className="h-[40px] px-2.5 pb-1.5 flex items-center justify-between gap-2">
            <div
              className="bg-[#0f1011] border border-[rgba(255,255,255,0.07)] rounded-[6px] p-0.5 flex items-center"
              role="group"
              aria-label="Answer mode"
            >
              <button
                type="button"
                onClick={() => onModeChange('fast')}
                title="Direct single-pass grounded answer"
                className={`h-[26px] px-2.5 rounded-[4px] text-[12px] font-medium transition-crisp whitespace-nowrap ${
                  mode === 'fast'
                    ? 'bg-[#222326] text-[#f7f8f8]'
                    : 'text-[#8a8f98] hover:text-[#f7f8f8]'
                }`}
              >
                Fast Answer
              </button>
              <button
                type="button"
                onClick={() => onModeChange('deep')}
                title="Multi-step research with citation verification"
                className={`h-[26px] px-2.5 rounded-[4px] text-[12px] font-medium transition-crisp whitespace-nowrap ${
                  mode === 'deep'
                    ? 'bg-[#222326] text-[#f7f8f8]'
                    : 'text-[#8a8f98] hover:text-[#f7f8f8]'
                }`}
              >
                Deep Analysis
              </button>
            </div>

            <div className="flex items-center gap-2.5 shrink-0">
              <span className="hidden sm:inline text-[12px] text-[#62666d] font-mono tabular-nums whitespace-nowrap">
                {activeCount} {activeCount === 1 ? 'source' : 'sources'}
              </span>
              <button
                type="button"
                onClick={onSubmit}
                disabled={!canSend && !loading}
                aria-label={loading ? 'Analyzing' : 'Send message'}
                className="w-[28px] h-[28px] rounded-[6px] bg-[#5e6ad2] hover:bg-[#6b77de] disabled:bg-[#222326] disabled:text-[#62666d] text-[#f7f8f8] flex items-center justify-center transition-crisp"
              >
                {loading ? (
                  <Square className="w-3 h-3 fill-current" />
                ) : (
                  <ArrowUp className="w-3.5 h-3.5 stroke-[2.2]" />
                )}
              </button>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
