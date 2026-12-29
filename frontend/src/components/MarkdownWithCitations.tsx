import React from 'react';
import type { EvidenceItem } from '../types/docmind';

interface MarkdownWithCitationsProps {
  content: string;
  citations: EvidenceItem[];
  activeCitationIndex: number | null;
  onCitationClick: (index: number) => void;
}

function renderInline(
  text: string,
  citations: EvidenceItem[],
  activeCitationIndex: number | null,
  onCitationClick: (index: number) => void,
  keyPrefix: string
): React.ReactNode[] {
  const tokenRe = /(\*\*[^*]+\*\*|`[^`]+`|\[\d+\])/g;
  const parts = text.split(tokenRe);
  return parts.map((part, idx) => {
    const key = `${keyPrefix}-${idx}`;
    if (part.startsWith('**') && part.endsWith('**')) {
      return (
        <strong key={key} className="font-semibold text-[#f7f8f8]">
          {part.slice(2, -2)}
        </strong>
      );
    }
    if (part.startsWith('`') && part.endsWith('`')) {
      return (
        <code
          key={key}
          className="px-1 py-0.5 rounded-[4px] bg-[#161718] border border-[rgba(255,255,255,0.07)] font-mono text-[12.5px] text-[#f7f8f8]"
        >
          {part.slice(1, -1)}
        </code>
      );
    }
    const citeMatch = part.match(/^\[(\d+)\]$/);
    if (citeMatch) {
      const num = parseInt(citeMatch[1], 10);
      const evIdx = citations.findIndex((c) => c.index === num);
      if (evIdx !== -1) {
        const isActive = activeCitationIndex === evIdx;
        return (
          <button
            key={key}
            type="button"
            onClick={() => onCitationClick(evIdx)}
            title={citations[evIdx].doc_name}
            className={`inline-flex items-center justify-center min-w-[18px] h-[17px] px-1 mx-0.5 rounded-[4px] border text-[10.5px] font-mono tabular-nums align-baseline transition-crisp ${
              isActive
                ? 'bg-[rgba(94,106,210,0.14)] border-[rgba(94,106,210,0.40)] text-[#f7f8f8]'
                : 'bg-[#161718] border-[rgba(255,255,255,0.07)] text-[#8a8f98] hover:text-[#f7f8f8] hover:bg-[#1b1c1d]'
            }`}
          >
            {num}
          </button>
        );
      }
    }
    return <React.Fragment key={key}>{part}</React.Fragment>;
  });
}

export function MarkdownWithCitations({
  content,
  citations,
  activeCitationIndex,
  onCitationClick,
}: MarkdownWithCitationsProps) {
  const blocks = content.split(/\n{2,}/).filter((b) => b.trim().length > 0);

  return (
    <div className="space-y-3 text-[14.5px] leading-[24px] tracking-[-0.005em] text-[#f7f8f8] max-w-[68ch]">
      {blocks.map((block, bIdx) => {
        const trimmed = block.trim();
        if (trimmed.startsWith('### ') || trimmed.startsWith('## ')) {
          const text = trimmed.replace(/^#{2,3}\s+/, '');
          return (
            <h3
              key={`h-${bIdx}`}
              className="text-[15px] leading-[22px] font-semibold tracking-[-0.02em] text-[#f7f8f8] pt-1"
            >
              {renderInline(text, citations, activeCitationIndex, onCitationClick, `h-${bIdx}`)}
            </h3>
          );
        }
        const lines = trimmed.split('\n');
        if (lines.every((l) => /^[-*]\s+/.test(l.trim()))) {
          return (
            <ul key={`ul-${bIdx}`} className="list-disc pl-5 space-y-1.5">
              {lines.map((line, lIdx) => (
                <li key={`li-${bIdx}-${lIdx}`}>
                  {renderInline(
                    line.trim().replace(/^[-*]\s+/, ''),
                    citations,
                    activeCitationIndex,
                    onCitationClick,
                    `li-${bIdx}-${lIdx}`
                  )}
                </li>
              ))}
            </ul>
          );
        }
        return (
          <p key={`p-${bIdx}`} className="whitespace-pre-line">
            {renderInline(trimmed, citations, activeCitationIndex, onCitationClick, `p-${bIdx}`)}
          </p>
        );
      })}
    </div>
  );
}
