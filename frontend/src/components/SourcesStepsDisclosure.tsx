import { useState } from 'react';
import { ChevronRight } from 'lucide-react';
import type { AnalysisSummary, EvidenceItem } from '../types/docmind';

interface SourcesStepsDisclosureProps {
  analysis: AnalysisSummary;
  citations: EvidenceItem[];
  onCitationClick: (index: number) => void;
}

export function SourcesStepsDisclosure({
  analysis,
  citations,
  onCitationClick,
}: SourcesStepsDisclosureProps) {
  const [expanded, setExpanded] = useState(false);
  const seconds = (analysis.total_duration_ms / 1000).toFixed(1);
  const revised = analysis.revisions_used > 0;

  return (
    <div className="mt-3">
      <button
        type="button"
        onClick={() => setExpanded((v) => !v)}
        className="inline-flex items-center gap-1.5 text-[12px] text-[#8a8f98] hover:text-[#f7f8f8] transition-crisp"
        aria-expanded={expanded}
      >
        <ChevronRight
          className={`w-3.5 h-3.5 transition-crisp ${expanded ? 'rotate-90' : ''}`}
        />
        <span>{citations.length} sources ·</span>
        {revised ? (
          <span className="text-[#c48a2d]">
            Revised {analysis.revisions_used}× · Verified
          </span>
        ) : (
          <span className="text-[#3f9b6c]">Verified</span>
        )}
        <span className="text-[#62666d] font-mono tabular-nums">in {seconds}s</span>
      </button>

      {expanded && (
        <div className="mt-2 rounded-[8px] bg-[#0f1011] border border-[rgba(255,255,255,0.07)] p-3 space-y-3 max-w-[68ch]">
          {citations.length > 0 && (
            <div className="space-y-1.5">
              <p className="text-[11px] font-medium text-[#62666d] uppercase tracking-[0.04em]">
                Cited sources
              </p>
              <ul className="space-y-1">
                {citations.map((c, idx) => (
                  <li key={`${c.chunk_id}-${idx}`}>
                    <button
                      type="button"
                      onClick={() => onCitationClick(idx)}
                      className="w-full px-2 py-1 rounded-[5px] hover:bg-[#1b1c1d] flex items-center justify-between gap-2 text-left transition-crisp"
                    >
                      <span className="text-[12px] text-[#f7f8f8] truncate">
                        <span className="font-mono text-[#8a8f98] mr-1.5">[{c.index}]</span>
                        {c.doc_name}
                        {c.page ? ` · p.${c.page}` : ''}
                      </span>
                      <span className="text-[11px] font-mono text-[#62666d] tabular-nums shrink-0">
                        {c.score.toFixed(2)}
                      </span>
                    </button>
                  </li>
                ))}
              </ul>
            </div>
          )}

          {analysis.steps.length > 0 && (
            <div className="space-y-1.5 pt-1 border-t border-[rgba(255,255,255,0.07)]">
              <p className="text-[11px] font-medium text-[#62666d] uppercase tracking-[0.04em]">
                Reasoning steps
              </p>
              <ul className="space-y-1">
                {analysis.steps.map((step, idx) => (
                  <li
                    key={`${step.agent}-${idx}`}
                    className="flex items-center justify-between gap-3 text-[12px] py-0.5"
                  >
                    <span className="text-[#8a8f98] truncate">
                      <span className="text-[#f7f8f8] font-medium mr-1.5">{step.agent}</span>
                      {step.label}
                    </span>
                    <span className="text-[11px] font-mono text-[#62666d] tabular-nums shrink-0">
                      {step.duration_ms}ms
                    </span>
                  </li>
                ))}
              </ul>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
