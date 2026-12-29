import { useEffect, useRef, useState } from 'react';
import { ArrowUpRight, Check, Copy, Download, Loader2 } from 'lucide-react';
import type { ChatMessage, EvidenceItem, QueryMode } from '../types/docmind';
import { Composer } from './Composer';
import { MarkdownWithCitations } from './MarkdownWithCitations';
import { SourcesStepsDisclosure } from './SourcesStepsDisclosure';

interface WorkspaceProps {
  messages: ChatMessage[];
  activeCount: number;
  hasSources: boolean;
  input: string;
  onInputChange: (val: string) => void;
  mode: QueryMode;
  onModeChange: (mode: QueryMode) => void;
  loading: boolean;
  onSend: (questionOverride?: string) => void;
  onLoadSample: () => void;
  onOpenKeys: () => void;
  activeCitation: { messageId: string; index: number } | null;
  onCitationClick: (messageId: string, citations: EvidenceItem[], index: number) => void;
}

const STARTER_PROMPTS = [
  'How does FastAPI validate requests and return 422 errors?',
  'Compare MMR retrieval against standard similarity search.',
  'When does verification trigger a revision loop?',
];

export function Workspace({
  messages,
  activeCount,
  hasSources,
  input,
  onInputChange,
  mode,
  onModeChange,
  loading,
  onSend,
  onLoadSample,
  onOpenKeys,
  activeCitation,
  onCitationClick,
}: WorkspaceProps) {
  const scrollRef = useRef<HTMLDivElement>(null);
  const [copiedId, setCopiedId] = useState<string | null>(null);

  useEffect(() => {
    if (scrollRef.current) {
      scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
    }
  }, [messages.length, loading]);

  const handleCopy = async (msg: ChatMessage) => {
    try {
      await navigator.clipboard.writeText(msg.content);
      setCopiedId(msg.id);
      window.setTimeout(() => setCopiedId(null), 1600);
    } catch {
      // Clipboard unavailable in some headless contexts
    }
  };

  const handleExportMd = (msg: ChatMessage) => {
    const lines = [msg.content];
    if (msg.citations && msg.citations.length > 0) {
      lines.push('', '## Sources');
      for (const c of msg.citations) {
        const page = c.page ? ` · p.${c.page}` : '';
        lines.push(`- [${c.index}] ${c.doc_name}${page}`);
      }
    }
    const blob = new Blob([lines.join('\n')], { type: 'text/markdown;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'docmind-answer.md';
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <main className="flex-1 min-w-0 h-full bg-[#08090a] flex flex-col">
      <div ref={scrollRef} className="flex-1 overflow-y-auto">
        {messages.length === 0 ? (
          <div className="min-h-full flex flex-col items-center justify-center px-4 sm:px-6 py-12">
            <div className="w-full max-w-[560px] text-center space-y-2">
              <h1 className="text-[26px] leading-[34px] font-medium tracking-[-0.025em] text-[#f7f8f8]">
                Ask your documents anything
              </h1>
              <p className="text-[13.5px] leading-[20px] text-[#8a8f98]">
                {hasSources
                  ? 'Every answer is grounded in your selected sources with inline citations.'
                  : 'Upload a file or load the sample workspace to begin.'}
              </p>

              {!hasSources && (
                <div className="pt-4">
                  <button
                    type="button"
                    onClick={onLoadSample}
                    className="h-[34px] px-3.5 rounded-[6px] border border-[rgba(255,255,255,0.09)] bg-[#0f1011] hover:bg-[#161718] text-[12.5px] font-medium text-[#f7f8f8] transition-crisp"
                  >
                    Load sample workspace
                  </button>
                </div>
              )}

              {hasSources && (
                <div className="pt-6 space-y-2 text-left">
                  {STARTER_PROMPTS.map((prompt) => (
                    <button
                      key={prompt}
                      type="button"
                      onClick={() => onSend(prompt)}
                      className="w-full min-h-[42px] px-3.5 py-2 rounded-[6px] border border-[rgba(255,255,255,0.07)] bg-[#0f1011] hover:bg-[#161718] flex items-center justify-between gap-3 text-[13px] text-[#f7f8f8] transition-crisp"
                    >
                      <span className="truncate">{prompt}</span>
                      <ArrowUpRight className="w-3.5 h-3.5 text-[#62666d] shrink-0" />
                    </button>
                  ))}
                </div>
              )}
            </div>
          </div>
        ) : (
          <div className="max-w-[720px] mx-auto px-4 sm:px-6 pt-6 pb-8 space-y-7">
            {messages.map((msg) => {
              if (msg.role === 'user') {
                return (
                  <div key={msg.id} className="flex justify-end">
                    <div className="bg-[#161718] border border-[rgba(255,255,255,0.07)] rounded-[8px] px-3.5 py-2.5 text-[14px] leading-[21px] text-[#f7f8f8] max-w-[82%]">
                      {msg.content}
                    </div>
                  </div>
                );
              }

              if (msg.error) {
                return (
                  <div
                    key={msg.id}
                    className="rounded-[8px] bg-[#0f1011] border border-[rgba(209,86,86,0.35)] px-3.5 py-3 space-y-2 max-w-[68ch]"
                  >
                    <p className="text-[13px] text-[#d15656] leading-[20px]">{msg.error}</p>
                    <div className="flex items-center gap-2">
                      <button
                        type="button"
                        onClick={onOpenKeys}
                        className="h-[26px] px-2.5 rounded-[5px] border border-[rgba(255,255,255,0.09)] text-[11.5px] font-medium text-[#f7f8f8] hover:bg-[#1b1c1d] transition-crisp"
                      >
                        Configure key
                      </button>
                    </div>
                  </div>
                );
              }

              const citations = msg.citations ?? [];
              const activeIdx =
                activeCitation && activeCitation.messageId === msg.id
                  ? activeCitation.index
                  : null;

              return (
                <article key={msg.id} className="space-y-1">
                  <MarkdownWithCitations
                    content={msg.content}
                    citations={citations}
                    activeCitationIndex={activeIdx}
                    onCitationClick={(idx) => onCitationClick(msg.id, citations, idx)}
                  />

                  {msg.mode === 'deep' && msg.analysis && (
                    <SourcesStepsDisclosure
                      analysis={msg.analysis}
                      citations={citations}
                      onCitationClick={(idx) => onCitationClick(msg.id, citations, idx)}
                    />
                  )}

                  <div className="pt-2 flex items-center gap-3 text-[12px] text-[#62666d]">
                    <button
                      type="button"
                      onClick={() => handleCopy(msg)}
                      className="inline-flex items-center gap-1 hover:text-[#f7f8f8] transition-crisp"
                    >
                      {copiedId === msg.id ? (
                        <Check className="w-3 h-3 text-[#3f9b6c]" />
                      ) : (
                        <Copy className="w-3 h-3" />
                      )}
                      <span>{copiedId === msg.id ? 'Copied' : 'Copy'}</span>
                    </button>
                    <button
                      type="button"
                      onClick={() => handleExportMd(msg)}
                      className="inline-flex items-center gap-1 hover:text-[#f7f8f8] transition-crisp"
                    >
                      <Download className="w-3 h-3" />
                      <span>Export (.md)</span>
                    </button>
                  </div>

                  {msg.follow_ups && msg.follow_ups.length > 0 && (
                    <div className="pt-2.5 flex flex-wrap gap-1.5">
                      {msg.follow_ups.slice(0, 3).map((q) => (
                        <button
                          key={q}
                          type="button"
                          onClick={() => onSend(q)}
                          className="h-[30px] px-2.5 rounded-[6px] border border-[rgba(255,255,255,0.07)] text-[12px] text-[#8a8f98] hover:text-[#f7f8f8] hover:bg-[#161718] transition-crisp max-w-full truncate"
                        >
                          {q}
                        </button>
                      ))}
                    </div>
                  )}
                </article>
              );
            })}

            {loading && (
              <div className="flex items-center gap-2 text-[12.5px] text-[#8a8f98]">
                <Loader2 className="w-3.5 h-3.5 animate-spin text-[#5e6ad2]" />
                <span>
                  {mode === 'deep'
                    ? `Analyzing ${activeCount} ${activeCount === 1 ? 'source' : 'sources'} · Checking citations…`
                    : 'Searching sources…'}
                </span>
              </div>
            )}
          </div>
        )}
      </div>

      <Composer
        value={input}
        onChange={onInputChange}
        onSubmit={() => onSend()}
        mode={mode}
        onModeChange={onModeChange}
        activeCount={activeCount}
        loading={loading}
        disabled={activeCount === 0}
      />
    </main>
  );
}
