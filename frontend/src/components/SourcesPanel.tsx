import { useRef, useState } from 'react';
import { Check, FileCode, FileText, Plus, Trash2, X } from 'lucide-react';
import type { SourceDoc } from '../types/docmind';

interface SourcesPanelProps {
  sources: SourceDoc[];
  totalChunks: number;
  activeCount: number;
  uploading: boolean;
  uploadErrors: Array<{ file: string; error: string }>;
  onDismissError: (index: number) => void;
  onUpload: (files: File[]) => void;
  onLoadSample: () => void;
  onToggleSource: (hash: string, active: boolean) => void;
  onToggleAll: (active: boolean) => void;
  onDeleteSource: (hash: string) => void;
  onOpenDocument: (doc: SourceDoc) => void;
  mobileOpen: boolean;
  onCloseMobile: () => void;
}

export function SourcesPanel({
  sources,
  totalChunks,
  activeCount,
  uploading,
  uploadErrors,
  onDismissError,
  onUpload,
  onLoadSample,
  onToggleSource,
  onToggleAll,
  onDeleteSource,
  onOpenDocument,
  mobileOpen,
  onCloseMobile,
}: SourcesPanelProps) {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);

  const handleFiles = (fileList: FileList | null) => {
    if (!fileList || fileList.length === 0) return;
    onUpload(Array.from(fileList));
  };

  const allSelected = sources.length > 0 && activeCount === sources.length;

  const panelBody = (
    <aside
      className={`w-[260px] h-full bg-[#0f1011] border-r flex flex-col shrink-0 select-none transition-crisp ${
        dragging ? 'border-[#5e6ad2]' : 'border-[rgba(255,255,255,0.07)]'
      }`}
      onDragOver={(e) => {
        e.preventDefault();
        setDragging(true);
      }}
      onDragLeave={(e) => {
        if (e.currentTarget === e.target) setDragging(false);
      }}
      onDrop={(e) => {
        e.preventDefault();
        setDragging(false);
        handleFiles(e.dataTransfer.files);
      }}
    >
      <div className="h-[44px] px-3.5 flex items-center justify-between shrink-0">
        <div className="flex items-center gap-1.5 min-w-0">
          <span className="text-[13px] font-medium text-[#f7f8f8]">Sources</span>
          <span className="text-[11.5px] font-mono text-[#62666d] tabular-nums">
            {sources.length}
          </span>
        </div>
        <div className="flex items-center gap-2">
          {sources.length > 1 && (
            <button
              type="button"
              onClick={() => onToggleAll(!allSelected)}
              className="text-[11.5px] text-[#8a8f98] hover:text-[#f7f8f8] transition-crisp whitespace-nowrap"
            >
              {allSelected ? 'None' : 'Select all'}
            </button>
          )}
          <button
            type="button"
            onClick={onCloseMobile}
            className="md:hidden w-6 h-6 rounded-[4px] flex items-center justify-center text-[#8a8f98] hover:text-[#f7f8f8]"
            aria-label="Close sources"
          >
            <X className="w-4 h-4" />
          </button>
        </div>
      </div>

      <div className="px-3 pb-2 shrink-0">
        <input
          ref={fileInputRef}
          type="file"
          accept=".pdf,.md,.markdown,.txt"
          multiple
          className="hidden"
          onChange={(e) => {
            handleFiles(e.target.files);
            e.target.value = '';
          }}
        />
        <button
          type="button"
          onClick={() => fileInputRef.current?.click()}
          className="w-full h-[40px] rounded-[6px] border border-dashed border-[rgba(255,255,255,0.12)] hover:border-[#5e6ad2] hover:bg-[rgba(94,106,210,0.05)] flex items-center justify-center gap-2 text-[12.5px] font-medium text-[#f7f8f8] transition-crisp"
        >
          <Plus className="w-3.5 h-3.5 text-[#8a8f98]" />
          <span>{uploading ? 'Indexing…' : 'Add sources'}</span>
        </button>
        {uploading && (
          <div className="mt-1.5 h-[2px] w-full bg-[rgba(255,255,255,0.07)] overflow-hidden rounded-full">
            <div className="h-full w-2/3 bg-[#5e6ad2] animate-pulse" />
          </div>
        )}
      </div>

      {uploadErrors.length > 0 && (
        <div className="px-3 pb-2 space-y-1.5 shrink-0">
          {uploadErrors.map((err, idx) => (
            <div
              key={`${err.file}-${idx}`}
              className="rounded-[6px] bg-[#161718] border border-[rgba(209,86,86,0.35)] px-2.5 py-2 flex items-start justify-between gap-2"
            >
              <div className="min-w-0">
                <p className="text-[11.5px] font-medium text-[#f7f8f8] truncate">{err.file}</p>
                <p className="text-[11px] text-[#d15656] leading-[15px]">{err.error}</p>
              </div>
              <button
                type="button"
                onClick={() => onDismissError(idx)}
                className="text-[#62666d] hover:text-[#f7f8f8] shrink-0"
                aria-label="Dismiss error"
              >
                <X className="w-3 h-3" />
              </button>
            </div>
          ))}
        </div>
      )}

      <div className="flex-1 overflow-y-auto px-2 py-1">
        {sources.length === 0 ? (
          <div className="px-2.5 pt-4 space-y-3">
            <p className="text-[12px] leading-[18px] text-[#62666d]">
              Add PDF, Markdown, or text files to ground your answers.
            </p>
            <button
              type="button"
              onClick={onLoadSample}
              className="h-[30px] px-3 rounded-[6px] border border-[rgba(255,255,255,0.07)] text-[12px] font-medium text-[#f7f8f8] hover:bg-[#1b1c1d] transition-crisp whitespace-nowrap"
            >
              Load sample workspace
            </button>
          </div>
        ) : (
          <ul className="space-y-0.5">
            {sources.map((doc) => {
              const Icon = doc.ext === 'md' ? FileCode : FileText;
              return (
                <li
                  key={doc.hash}
                  className="group h-[38px] px-2 rounded-[6px] flex items-center gap-2 hover:bg-[#1b1c1d] transition-crisp"
                >
                  <button
                    type="button"
                    role="checkbox"
                    aria-checked={doc.active}
                    aria-label={`Include ${doc.name}`}
                    onClick={() => onToggleSource(doc.hash, !doc.active)}
                    className={`w-[14px] h-[14px] rounded-[4px] border flex items-center justify-center shrink-0 transition-crisp ${
                      doc.active
                        ? 'bg-[#5e6ad2] border-[#5e6ad2] text-[#f7f8f8]'
                        : 'bg-transparent border-[rgba(255,255,255,0.18)] hover:border-[rgba(255,255,255,0.35)]'
                    }`}
                  >
                    {doc.active && <Check className="w-2.5 h-2.5 stroke-[3]" />}
                  </button>

                  <Icon className="w-3.5 h-3.5 text-[#8a8f98] shrink-0" />

                  <button
                    type="button"
                    onClick={() => {
                      onOpenDocument(doc);
                      onCloseMobile();
                    }}
                    className="flex-1 min-w-0 text-left text-[13px] font-normal text-[#f7f8f8] truncate hover:underline decoration-[rgba(255,255,255,0.25)] underline-offset-2"
                    title={doc.name}
                  >
                    {doc.name}
                  </button>

                  <div className="shrink-0 flex items-center">
                    <span className="text-[11px] font-mono text-[#62666d] tabular-nums group-hover:hidden">
                      {doc.chunk_count}
                    </span>
                    <button
                      type="button"
                      onClick={() => onDeleteSource(doc.hash)}
                      className="hidden group-hover:flex w-6 h-6 rounded-[4px] items-center justify-center text-[#62666d] hover:text-[#d15656] hover:bg-[#222326] transition-crisp"
                      aria-label={`Remove ${doc.name}`}
                      title="Remove source"
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                    </button>
                  </div>
                </li>
              );
            })}
          </ul>
        )}
      </div>

      <div className="border-t border-[rgba(255,255,255,0.07)] px-3.5 py-2.5 shrink-0">
        <p className="text-[11.5px] font-mono text-[#62666d] tabular-nums truncate">
          {activeCount} of {sources.length} selected · {totalChunks} chunks
        </p>
      </div>
    </aside>
  );

  return (
    <>
      <div className="hidden md:flex h-full shrink-0">{panelBody}</div>
      {mobileOpen && (
        <div className="fixed inset-0 z-40 md:hidden flex">
          <div className="h-full z-50">{panelBody}</div>
          <div
            className="flex-1 bg-black/60"
            onClick={onCloseMobile}
            aria-hidden="true"
          />
        </div>
      )}
    </>
  );
}
