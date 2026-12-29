import { useEffect, useMemo, useState } from 'react';
import { ChevronDown, ChevronLeft, ChevronRight, FileText, Search, X } from 'lucide-react';
import type { SourceViewerState } from '../types/docmind';

interface SourceViewerDrawerProps {
  state: SourceViewerState;
  onClose: () => void;
  onNavigateCitation: (index: number) => void;
}

const STOPWORDS = new Set([
  'the', 'and', 'for', 'with', 'that', 'this', 'from', 'how', 'does', 'what',
  'when', 'why', 'are', 'was', 'were', 'into', 'during', 'between', 'your',
]);

function escapeHtml(text: string): string {
  return text
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function highlightTerms(text: string, query: string): string {
  const safe = escapeHtml(text);
  const terms = Array.from(
    new Set(
      (query || '')
        .toLowerCase()
        .match(/[a-z0-9]{3,}/g)
        ?.filter((t) => !STOPWORDS.has(t)) ?? []
    )
  ).slice(0, 8);
  if (terms.length === 0) return safe;
  const escaped = terms.map((t) => t.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'));
  const re = new RegExp(`\\b(${escaped.join('|')})\\b`, 'gi');
  return safe.replace(re, '<mark class="docmind-mark">$1</mark>');
}

export function SourceViewerDrawer({
  state,
  onClose,
  onNavigateCitation,
}: SourceViewerDrawerProps) {
  const [showPrev, setShowPrev] = useState(false);
  const [showNext, setShowNext] = useState(false);
  const [findQuery, setFindQuery] = useState('');

  useEffect(() => {
    setShowPrev(false);
    setShowNext(false);
    setFindQuery('');
  }, [state]);

  useEffect(() => {
    if (!state.open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [state.open, onClose]);

  const filteredChunks = useMemo(() => {
    if (!state.open || state.mode !== 'document') return [];
    const q = findQuery.trim().toLowerCase();
    if (!q) return state.chunks;
    return state.chunks.filter(
      (c) =>
        c.text.toLowerCase().includes(q) ||
        (c.section ?? '').toLowerCase().includes(q)
    );
  }, [state, findQuery]);

  if (!state.open) return null;

  const isCitation = state.mode === 'citation';
  const activeItem = isCitation ? state.citations[state.activeIndex] : null;
  const title = isCitation ? activeItem?.doc_name ?? 'Source' : state.doc.name;
  const subtitle = isCitation
    ? [
        activeItem?.page ? `Page ${activeItem.page}` : null,
        activeItem?.section ?? null,
      ]
        .filter(Boolean)
        .join(' · ') || 'Source excerpt'
    : `${state.doc.chunk_count} chunks · ${state.doc.ext.toUpperCase()}`;

  const content = (
    <aside className="w-full md:w-[380px] h-full bg-[#0f1011] md:border-l border-[rgba(255,255,255,0.07)] flex flex-col shrink-0">
      <div className="h-[48px] px-4 border-b border-[rgba(255,255,255,0.07)] flex items-center justify-between gap-2 shrink-0">
        <div className="flex items-center gap-2 min-w-0">
          <FileText className="w-4 h-4 text-[#8a8f98] shrink-0" />
          <div className="min-w-0">
            <p className="text-[13px] font-medium text-[#f7f8f8] truncate leading-[16px]">
              {title}
            </p>
            <p className="text-[11.5px] text-[#62666d] truncate leading-[15px]">
              {subtitle}
            </p>
          </div>
        </div>
        <button
          type="button"
          onClick={onClose}
          className="w-7 h-7 rounded-[6px] flex items-center justify-center text-[#8a8f98] hover:text-[#f7f8f8] hover:bg-[#1b1c1d] transition-crisp shrink-0"
          aria-label="Close source viewer"
        >
          <X className="w-4 h-4" />
        </button>
      </div>

      {isCitation && activeItem ? (
        <div className="flex-1 flex flex-col min-h-0">
          <div className="px-4 py-2.5 border-b border-[rgba(255,255,255,0.07)] flex items-center justify-between shrink-0">
            <div className="flex items-center gap-1.5">
              <span className="text-[12px] font-medium text-[#f7f8f8] font-mono tabular-nums">
                [{activeItem.index}]
              </span>
              <span className="text-[12px] text-[#8a8f98] tabular-nums">
                of {state.citations.length}
              </span>
              <div className="ml-1 flex items-center gap-0.5">
                <button
                  type="button"
                  disabled={state.activeIndex <= 0}
                  onClick={() => onNavigateCitation(state.activeIndex - 1)}
                  className="w-6 h-6 rounded-[4px] flex items-center justify-center text-[#8a8f98] hover:text-[#f7f8f8] hover:bg-[#1b1c1d] disabled:opacity-30 transition-crisp"
                  aria-label="Previous citation"
                >
                  <ChevronLeft className="w-3.5 h-3.5" />
                </button>
                <button
                  type="button"
                  disabled={state.activeIndex >= state.citations.length - 1}
                  onClick={() => onNavigateCitation(state.activeIndex + 1)}
                  className="w-6 h-6 rounded-[4px] flex items-center justify-center text-[#8a8f98] hover:text-[#f7f8f8] hover:bg-[#1b1c1d] disabled:opacity-30 transition-crisp"
                  aria-label="Next citation"
                >
                  <ChevronRight className="w-3.5 h-3.5" />
                </button>
              </div>
            </div>
            <span className="text-[11px] font-mono text-[#8a8f98] tabular-nums">
              Relevance {activeItem.score.toFixed(2)}
            </span>
          </div>

          <div className="flex-1 overflow-y-auto p-4 space-y-3">
            {activeItem.prev_context && (
              <div>
                <button
                  type="button"
                  onClick={() => setShowPrev((v) => !v)}
                  className="flex items-center gap-1 text-[11.5px] text-[#62666d] hover:text-[#8a8f98] transition-crisp"
                >
                  <ChevronDown
                    className={`w-3.5 h-3.5 transition-crisp ${showPrev ? '' : '-rotate-90'}`}
                  />
                  <span>Previous context</span>
                </button>
                {showPrev && (
                  <p className="mt-1.5 text-[12.5px] leading-[20px] text-[#62666d] pl-2 border-l border-[rgba(255,255,255,0.07)]">
                    {activeItem.prev_context}
                  </p>
                )}
              </div>
            )}

            <div className="border-l-2 border-[#5e6ad2] pl-3 py-2 bg-[rgba(94,106,210,0.06)] rounded-r-[4px]">
              <p
                className="text-[13.5px] leading-[22px] text-[#f7f8f8]"
                dangerouslySetInnerHTML={{
                  __html: highlightTerms(activeItem.text, activeItem.matched_query),
                }}
              />
            </div>

            {activeItem.next_context && (
              <div>
                <button
                  type="button"
                  onClick={() => setShowNext((v) => !v)}
                  className="flex items-center gap-1 text-[11.5px] text-[#62666d] hover:text-[#8a8f98] transition-crisp"
                >
                  <ChevronDown
                    className={`w-3.5 h-3.5 transition-crisp ${showNext ? '' : '-rotate-90'}`}
                  />
                  <span>Next context</span>
                </button>
                {showNext && (
                  <p className="mt-1.5 text-[12.5px] leading-[20px] text-[#62666d] pl-2 border-l border-[rgba(255,255,255,0.07)]">
                    {activeItem.next_context}
                  </p>
                )}
              </div>
            )}
          </div>

          <div className="border-t border-[rgba(255,255,255,0.07)] px-4 py-2.5 space-y-0.5 shrink-0">
            <p className="text-[11px] font-mono text-[#62666d] truncate">
              {activeItem.chunk_id}
            </p>
            <p className="text-[11px] text-[#62666d] truncate">
              Matched: {activeItem.matched_query}
            </p>
          </div>
        </div>
      ) : (
        <div className="flex-1 flex flex-col min-h-0">
          <div className="px-4 py-2.5 border-b border-[rgba(255,255,255,0.07)] shrink-0">
            <div className="relative">
              <Search className="w-3.5 h-3.5 text-[#62666d] absolute left-2.5 top-1/2 -translate-y-1/2" />
              <input
                type="text"
                value={findQuery}
                onChange={(e) => setFindQuery(e.target.value)}
                placeholder="Find in document…"
                className="w-full h-[32px] pl-8 pr-3 rounded-[6px] bg-[#161718] border border-[rgba(255,255,255,0.07)] focus:border-[rgba(94,106,210,0.45)] focus:outline-none text-[12.5px] text-[#f7f8f8] placeholder:text-[#62666d]"
              />
            </div>
          </div>

          <div className="flex-1 overflow-y-auto p-4 space-y-4">
            {state.mode === 'document' && state.loading ? (
              <p className="text-[12.5px] text-[#62666d]">Loading chunks…</p>
            ) : filteredChunks.length === 0 ? (
              <p className="text-[12.5px] text-[#62666d]">No matching passages.</p>
            ) : (
              filteredChunks.map((chunk) => (
                <div
                  key={chunk.chunk_id}
                  className="pb-4 border-b border-[rgba(255,255,255,0.07)] last:border-b-0 space-y-1.5"
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[11px] font-mono text-[#8a8f98] truncate">
                      {chunk.page ? `p.${chunk.page} · ` : ''}
                      {chunk.section || `Chunk ${chunk.chunk_index + 1}`}
                    </span>
                    <span className="text-[10.5px] font-mono text-[#62666d] tabular-nums shrink-0">
                      #{chunk.chunk_index + 1}
                    </span>
                  </div>
                  <p
                    className="text-[13px] leading-[21px] text-[#f7f8f8]"
                    dangerouslySetInnerHTML={{
                      __html: findQuery.trim()
                        ? highlightTerms(chunk.text, findQuery)
                        : escapeHtml(chunk.text),
                    }}
                  />
                </div>
              ))
            )}
          </div>
        </div>
      )}
    </aside>
  );

  return (
    <>
      <div className="hidden md:flex h-full shrink-0">{content}</div>
      <div className="fixed inset-0 z-50 md:hidden flex flex-col justify-end">
        <div
          className="flex-1 bg-black/60"
          onClick={onClose}
          aria-hidden="true"
        />
        <div className="h-[75vh] rounded-t-[12px] overflow-hidden border-t border-[rgba(255,255,255,0.12)] bg-[#0f1011]">
          {content}
        </div>
      </div>
    </>
  );
}
