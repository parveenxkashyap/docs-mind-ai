import { useEffect, useRef, useState } from 'react';
import { FileText, Upload, X } from 'lucide-react';

interface AddSourcesModalProps {
  open: boolean;
  uploading: boolean;
  onUploadFiles: (files: File[]) => void;
  onAddPastedText: (title: string, text: string) => void;
  onClose: () => void;
}

export function AddSourcesModal({
  open,
  uploading,
  onUploadFiles,
  onAddPastedText,
  onClose,
}: AddSourcesModalProps) {
  const [tab, setTab] = useState<'upload' | 'paste'>('upload');
  const [dragging, setDragging] = useState(false);
  const [title, setTitle] = useState('');
  const [text, setText] = useState('');
  const [pasteError, setPasteError] = useState('');
  const fileInputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (!open) return;
    setPasteError('');
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, onClose]);

  if (!open) return null;

  const handleFiles = (fileList: FileList | null) => {
    if (!fileList || fileList.length === 0) return;
    onUploadFiles(Array.from(fileList));
    onClose();
  };

  const handleAddNote = () => {
    const cleanText = text.trim();
    if (!cleanText) {
      setPasteError('Paste some text or notes to add as a source.');
      return;
    }
    const cleanTitle = title.trim() || 'Pasted notes';
    onAddPastedText(cleanTitle, cleanText);
    setTitle('');
    setText('');
    setPasteError('');
    onClose();
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 p-4"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="w-full max-w-[460px] rounded-[8px] bg-[#161718] border border-[rgba(255,255,255,0.12)] popover-shadow overflow-hidden">
        <div className="h-[48px] px-4 border-b border-[rgba(255,255,255,0.07)] flex items-center justify-between">
          <h2 className="text-[13.5px] font-semibold text-[#f7f8f8]">Add sources</h2>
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
          <div className="grid grid-cols-2 gap-1.5 bg-[#0f1011] border border-[rgba(255,255,255,0.07)] rounded-[6px] p-1">
            <button
              type="button"
              onClick={() => setTab('upload')}
              className={`h-[30px] rounded-[5px] text-[12px] font-medium flex items-center justify-center gap-1.5 transition-crisp ${
                tab === 'upload'
                  ? 'bg-[#222326] text-[#f7f8f8]'
                  : 'text-[#8a8f98] hover:text-[#f7f8f8]'
              }`}
            >
              <Upload className="w-3.5 h-3.5" />
              <span>Upload files</span>
            </button>
            <button
              type="button"
              onClick={() => setTab('paste')}
              className={`h-[30px] rounded-[5px] text-[12px] font-medium flex items-center justify-center gap-1.5 transition-crisp ${
                tab === 'paste'
                  ? 'bg-[#222326] text-[#f7f8f8]'
                  : 'text-[#8a8f98] hover:text-[#f7f8f8]'
              }`}
            >
              <FileText className="w-3.5 h-3.5" />
              <span>Paste text</span>
            </button>
          </div>

          {tab === 'upload' ? (
            <div>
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
                onDragOver={(e) => {
                  e.preventDefault();
                  setDragging(true);
                }}
                onDragLeave={() => setDragging(false)}
                onDrop={(e) => {
                  e.preventDefault();
                  setDragging(false);
                  handleFiles(e.dataTransfer.files);
                }}
                disabled={uploading}
                className={`w-full min-h-[168px] rounded-[8px] border border-dashed flex flex-col items-center justify-center gap-2 px-4 text-center transition-crisp ${
                  dragging
                    ? 'border-[#5e6ad2] bg-[rgba(94,106,210,0.08)]'
                    : 'border-[rgba(255,255,255,0.14)] bg-[#0f1011] hover:border-[#5e6ad2] hover:bg-[rgba(94,106,210,0.04)]'
                }`}
              >
                <div className="w-9 h-9 rounded-[8px] bg-[#161718] border border-[rgba(255,255,255,0.08)] flex items-center justify-center">
                  <Upload className="w-4 h-4 text-[#8a8f98]" />
                </div>
                <p className="text-[13px] font-medium text-[#f7f8f8]">
                  {uploading ? 'Indexing files…' : 'Drop PDF, Markdown, or TXT files here'}
                </p>
                <p className="text-[11.5px] text-[#62666d]">or click to browse from your computer</p>
              </button>
            </div>
          ) : (
            <div className="space-y-3">
              <div className="space-y-1.5">
                <label className="block text-[12px] font-medium text-[#8a8f98]">
                  Title (optional)
                </label>
                <input
                  type="text"
                  value={title}
                  onChange={(e) => setTitle(e.target.value)}
                  placeholder="Meeting notes, article excerpt…"
                  className="w-full h-[36px] px-3 rounded-[6px] bg-[#0f1011] border border-[rgba(255,255,255,0.09)] focus:border-[rgba(94,106,210,0.45)] focus:outline-none text-[13px] text-[#f7f8f8] placeholder:text-[#62666d]"
                />
              </div>

              <div className="space-y-1.5">
                <label className="block text-[12px] font-medium text-[#8a8f98]">
                  Text or notes
                </label>
                <textarea
                  rows={6}
                  value={text}
                  onChange={(e) => {
                    setText(e.target.value);
                    if (pasteError) setPasteError('');
                  }}
                  placeholder="Paste any text, article, or notes to ground your answers…"
                  className="w-full rounded-[6px] bg-[#0f1011] border border-[rgba(255,255,255,0.09)] focus:border-[rgba(94,106,210,0.45)] focus:outline-none p-3 text-[13px] leading-[19px] text-[#f7f8f8] placeholder:text-[#62666d] resize-y"
                />
              </div>

              {pasteError && <p className="text-[12px] text-[#d15656]">{pasteError}</p>}

              <div className="flex justify-end gap-2 pt-1">
                <button
                  type="button"
                  onClick={onClose}
                  className="h-[32px] px-3 rounded-[6px] text-[12px] font-medium text-[#8a8f98] hover:text-[#f7f8f8] hover:bg-[#1b1c1d] transition-crisp"
                >
                  Cancel
                </button>
                <button
                  type="button"
                  onClick={handleAddNote}
                  disabled={uploading}
                  className="h-[32px] px-3.5 rounded-[6px] bg-[#5e6ad2] hover:bg-[#6b77de] disabled:opacity-60 text-[12px] font-medium text-[#f7f8f8] transition-crisp"
                >
                  Add note
                </button>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
