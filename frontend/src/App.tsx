import { useCallback, useEffect, useState } from 'react';
import {
  deleteSourceDoc,
  fetchProviders,
  fetchSourceChunks,
  fetchSources,
  loadSampleWorkspace,
  sendChatQuery,
  toggleSourceActive,
  uploadSourceFiles,
} from './api/client';
import { DEFAULT_PROVIDERS } from './api/standalone';
import { ApiKeyModal } from './components/ApiKeyModal';
import { SourcesPanel } from './components/SourcesPanel';
import { SourceViewerDrawer } from './components/SourceViewerDrawer';
import { TopBar } from './components/TopBar';
import { Workspace } from './components/Workspace';
import type {
  ChatMessage,
  EvidenceItem,
  ProviderSpec,
  QueryMode,
  SourceDoc,
  SourceViewerState,
} from './types/docmind';

function makeId(): string {
  return `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
}

export default function App() {
  const [providers, setProviders] = useState<ProviderSpec[]>(DEFAULT_PROVIDERS);
  const [providerId, setProviderId] = useState<string>('gemini');
  const [modelId, setModelId] = useState<string>('gemini-2.5-flash');
  const [apiKeys, setApiKeys] = useState<Record<string, string>>({});
  const [ollamaUrl, setOllamaUrl] = useState<string>('http://localhost:11434');
  const [keyModalOpen, setKeyModalOpen] = useState(false);
  const [keyModalProvider, setKeyModalProvider] = useState<string>('gemini');

  const [sources, setSources] = useState<SourceDoc[]>([]);
  const [totalChunks, setTotalChunks] = useState(0);
  const [activeCount, setActiveCount] = useState(0);
  const [uploading, setUploading] = useState(false);
  const [uploadErrors, setUploadErrors] = useState<Array<{ file: string; error: string }>>([]);

  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [mobileSidebarOpen, setMobileSidebarOpen] = useState(false);

  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState('');
  const [mode, setMode] = useState<QueryMode>('fast');
  const [loading, setLoading] = useState(false);

  const [viewer, setViewer] = useState<SourceViewerState>({ open: false });

  useEffect(() => {
    fetchProviders().then(setProviders).catch(() => {});
    fetchSources()
      .then((res) => {
        setSources(res.sources);
        setTotalChunks(res.total_chunks);
        setActiveCount(res.active_count);
      })
      .catch(() => {});
  }, []);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'b') {
        e.preventDefault();
        setSidebarOpen((v) => !v);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, []);

  const applySources = (res: { sources: SourceDoc[]; total_chunks: number; active_count: number }) => {
    setSources(res.sources);
    setTotalChunks(res.total_chunks);
    setActiveCount(res.active_count);
  };

  const handleLoadSample = useCallback(async () => {
    const res = await loadSampleWorkspace();
    applySources(res);
  }, []);

  const handleUpload = useCallback(async (files: File[]) => {
    setUploading(true);
    try {
      const res = await uploadSourceFiles(files);
      applySources(res);
      if (res.errors.length > 0) {
        setUploadErrors((prev) => [...res.errors, ...prev].slice(0, 4));
      }
    } catch (err) {
      setUploadErrors((prev) => [
        { file: 'Upload', error: err instanceof Error ? err.message : 'Upload failed.' },
        ...prev,
      ]);
    } finally {
      setUploading(false);
    }
  }, []);

  const handleToggleSource = useCallback(async (hash: string, active: boolean) => {
    const res = await toggleSourceActive(hash, active);
    applySources(res);
  }, []);

  const handleToggleAll = useCallback(
    async (active: boolean) => {
      let latest = { sources, total_chunks: totalChunks, active_count: activeCount };
      for (const s of sources) {
        if (s.active !== active) {
          latest = await toggleSourceActive(s.hash, active);
        }
      }
      applySources(latest);
    },
    [sources, totalChunks, activeCount]
  );

  const handleDeleteSource = useCallback(
    async (hash: string) => {
      const res = await deleteSourceDoc(hash);
      applySources(res);
      if (viewer.open && viewer.mode === 'document' && viewer.doc.hash === hash) {
        setViewer({ open: false });
      }
    },
    [viewer]
  );

  const handleOpenDocument = useCallback(async (doc: SourceDoc) => {
    setViewer({ open: true, mode: 'document', doc, chunks: [], loading: true });
    try {
      const res = await fetchSourceChunks(doc.hash);
      setViewer({ open: true, mode: 'document', doc: res.source, chunks: res.chunks, loading: false });
    } catch {
      setViewer({ open: true, mode: 'document', doc, chunks: [], loading: false });
    }
  }, []);

  const handleCitationClick = useCallback(
    (messageId: string, citations: EvidenceItem[], index: number) => {
      setViewer({
        open: true,
        mode: 'citation',
        citations,
        activeIndex: index,
        messageId,
      });
    },
    []
  );

  const handleSend = useCallback(
    async (questionOverride?: string) => {
      const question = (questionOverride ?? input).trim();
      if (!question || loading) return;
      if (!questionOverride) setInput('');

      const userMsg: ChatMessage = {
        id: makeId(),
        role: 'user',
        content: question,
        timestamp: Date.now(),
      };
      setMessages((prev) => [...prev, userMsg]);
      setLoading(true);

      try {
        const res = await sendChatQuery({
          question,
          mode,
          provider: providerId,
          model: modelId,
          apiKey: apiKeys[providerId],
          baseUrl: providerId === 'ollama' ? ollamaUrl : undefined,
        });
        const assistantMsg: ChatMessage = {
          id: makeId(),
          role: 'assistant',
          content: res.answer,
          mode: res.mode,
          citations: res.citations,
          follow_ups: res.follow_ups,
          analysis: res.analysis,
          used_llm: res.used_llm,
          timestamp: Date.now(),
        };
        setMessages((prev) => [...prev, assistantMsg]);
      } catch (err) {
        const errMsg: ChatMessage = {
          id: makeId(),
          role: 'assistant',
          content: '',
          error: err instanceof Error ? err.message : 'Something went wrong. Please try again.',
          timestamp: Date.now(),
        };
        setMessages((prev) => [...prev, errMsg]);
      } finally {
        setLoading(false);
      }
    },
    [input, loading, mode, providerId, modelId, apiKeys, ollamaUrl]
  );

  const handleNewChat = useCallback(() => {
    setMessages([]);
    setInput('');
    setViewer({ open: false });
  }, []);

  const handleToggleSidebar = useCallback(() => {
    if (window.innerWidth < 768) {
      setMobileSidebarOpen((v) => !v);
    } else {
      setSidebarOpen((v) => !v);
    }
  }, []);

  const activeCitation =
    viewer.open && viewer.mode === 'citation'
      ? { messageId: viewer.messageId, index: viewer.activeIndex }
      : null;

  return (
    <div className="h-screen w-screen overflow-hidden flex flex-col bg-[#08090a] text-[#f7f8f8]">
      <TopBar
        providers={providers}
        providerId={providerId}
        modelId={modelId}
        hasKey={(pid) => Boolean(apiKeys[pid])}
        onSelectProvider={(pid, mid) => {
          setProviderId(pid);
          setModelId(mid);
        }}
        onOpenKeys={(pid) => {
          setKeyModalProvider(pid ?? providerId);
          setKeyModalOpen(true);
        }}
        onToggleSidebar={handleToggleSidebar}
        onNewChat={handleNewChat}
        activeCount={activeCount}
      />

      <div className="flex-1 min-h-0 flex overflow-hidden">
        {sidebarOpen && (
          <SourcesPanel
            sources={sources}
            totalChunks={totalChunks}
            activeCount={activeCount}
            uploading={uploading}
            uploadErrors={uploadErrors}
            onDismissError={(idx) =>
              setUploadErrors((prev) => prev.filter((_, i) => i !== idx))
            }
            onUpload={handleUpload}
            onLoadSample={handleLoadSample}
            onToggleSource={handleToggleSource}
            onToggleAll={handleToggleAll}
            onDeleteSource={handleDeleteSource}
            onOpenDocument={handleOpenDocument}
            mobileOpen={mobileSidebarOpen}
            onCloseMobile={() => setMobileSidebarOpen(false)}
          />
        )}

        {!sidebarOpen && mobileSidebarOpen && (
          <SourcesPanel
            sources={sources}
            totalChunks={totalChunks}
            activeCount={activeCount}
            uploading={uploading}
            uploadErrors={uploadErrors}
            onDismissError={(idx) =>
              setUploadErrors((prev) => prev.filter((_, i) => i !== idx))
            }
            onUpload={handleUpload}
            onLoadSample={handleLoadSample}
            onToggleSource={handleToggleSource}
            onToggleAll={handleToggleAll}
            onDeleteSource={handleDeleteSource}
            onOpenDocument={handleOpenDocument}
            mobileOpen={mobileSidebarOpen}
            onCloseMobile={() => setMobileSidebarOpen(false)}
          />
        )}

        <Workspace
          messages={messages}
          activeCount={activeCount}
          hasSources={sources.length > 0}
          input={input}
          onInputChange={setInput}
          mode={mode}
          onModeChange={setMode}
          loading={loading}
          onSend={handleSend}
          onLoadSample={handleLoadSample}
          onOpenKeys={() => {
            setKeyModalProvider(providerId);
            setKeyModalOpen(true);
          }}
          activeCitation={activeCitation}
          onCitationClick={handleCitationClick}
        />

        <SourceViewerDrawer
          state={viewer}
          onClose={() => setViewer({ open: false })}
          onNavigateCitation={(idx) =>
            setViewer((prev) =>
              prev.open && prev.mode === 'citation' ? { ...prev, activeIndex: idx } : prev
            )
          }
        />
      </div>

      <ApiKeyModal
        open={keyModalOpen}
        providers={providers}
        initialProviderId={keyModalProvider}
        apiKeys={apiKeys}
        ollamaUrl={ollamaUrl}
        onSaveKey={(pid, key) => setApiKeys((prev) => ({ ...prev, [pid]: key }))}
        onClearKey={(pid) =>
          setApiKeys((prev) => {
            const next = { ...prev };
            delete next[pid];
            return next;
          })
        }
        onSaveOllamaUrl={setOllamaUrl}
        onClose={() => setKeyModalOpen(false)}
      />
    </div>
  );
}
