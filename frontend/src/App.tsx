import { useCallback, useEffect, useState } from 'react';
import {
  deleteSourceDoc,
  fetchProviders,
  fetchSourceChunks,
  fetchSources,
  sendChatQuery,
  toggleSourceActive,
  uploadSourceFiles,
} from './api/client';
import { DEFAULT_PROVIDERS } from './api/standalone';
import { AddSourcesModal } from './components/AddSourcesModal';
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
  const [customBaseUrl, setCustomBaseUrl] = useState<string>('');
  const [customModel, setCustomModel] = useState<string>('');
  const [keyModalOpen, setKeyModalOpen] = useState(false);
  const [keyModalProvider, setKeyModalProvider] = useState<string>('gemini');
  const [keyModalNotice, setKeyModalNotice] = useState<string | null>(null);
  const [addSourcesOpen, setAddSourcesOpen] = useState(false);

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

  const isProviderReady = useCallback(
    (pid: string) => {
      const spec = providers.find((p) => p.id === pid);
      if (spec?.auth_type === 'local' || pid === 'ollama') return true;
      if (spec?.auth_type === 'custom' || pid === 'custom') {
        return Boolean(customBaseUrl.trim() && customModel.trim());
      }
      return Boolean(apiKeys[pid]?.trim());
    },
    [providers, apiKeys, customBaseUrl, customModel]
  );

  const applySources = (res: { sources: SourceDoc[]; total_chunks: number; active_count: number }) => {
    setSources(res.sources);
    setTotalChunks(res.total_chunks);
    setActiveCount(res.active_count);
  };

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

  const handleAddPastedText = useCallback(
    async (title: string, text: string) => {
      const slug = title
        .toLowerCase()
        .replace(/[^a-z0-9]+/g, '-')
        .replace(/^-|-$/g, '')
        .slice(0, 40) || 'notes';
      const file = new File([text], `${slug}.md`, { type: 'text/markdown' });
      await handleUpload([file]);
    },
    [handleUpload]
  );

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

  const openKeyModal = useCallback(
    (pid?: string, notice?: string | null) => {
      setKeyModalProvider(pid ?? providerId);
      setKeyModalNotice(notice ?? null);
      setKeyModalOpen(true);
    },
    [providerId]
  );

  const handleSend = useCallback(
    async (questionOverride?: string) => {
      const question = (questionOverride ?? input).trim();
      if (!question || loading) return;

      if (!isProviderReady(providerId)) {
        const spec = providers.find((p) => p.id === providerId);
        const msg =
          providerId === 'custom'
            ? 'Enter a Base URL and Model ID to connect your Custom OpenAI-compatible endpoint.'
            : `Add your ${spec?.label ?? 'model'} API key to send messages, or switch to Ollama for local chat.`;
        openKeyModal(providerId, msg);
        return;
      }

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
        const activeModel = providerId === 'custom' ? customModel.trim() : modelId;
        const activeBaseUrl =
          providerId === 'ollama'
            ? ollamaUrl
            : providerId === 'custom'
              ? customBaseUrl.trim()
              : undefined;
        const res = await sendChatQuery({
          question,
          mode,
          provider: providerId,
          model: activeModel,
          apiKey: apiKeys[providerId],
          baseUrl: activeBaseUrl,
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
    [
      input,
      loading,
      isProviderReady,
      providerId,
      providers,
      openKeyModal,
      mode,
      modelId,
      customModel,
      customBaseUrl,
      apiKeys,
      ollamaUrl,
    ]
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
        customModel={customModel}
        isReady={isProviderReady}
        onSelectProvider={(pid, mid) => {
          setProviderId(pid);
          setModelId(mid);
        }}
        onOpenKeys={(pid) => openKeyModal(pid)}
        onToggleSidebar={handleToggleSidebar}
        onNewChat={handleNewChat}
        activeCount={activeCount}
      />

      <div className="flex-1 min-h-0 flex overflow-hidden">
        {(sidebarOpen || mobileSidebarOpen) && (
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
            onOpenAddSources={() => setAddSourcesOpen(true)}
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
          onOpenAddSources={() => setAddSourcesOpen(true)}
          onOpenKeys={() => openKeyModal(providerId)}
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

      <AddSourcesModal
        open={addSourcesOpen}
        uploading={uploading}
        onUploadFiles={handleUpload}
        onAddPastedText={handleAddPastedText}
        onClose={() => setAddSourcesOpen(false)}
      />

      <ApiKeyModal
        open={keyModalOpen}
        providers={providers}
        initialProviderId={keyModalProvider}
        apiKeys={apiKeys}
        ollamaUrl={ollamaUrl}
        customBaseUrl={customBaseUrl}
        customModel={customModel}
        notice={keyModalNotice}
        onSaveKey={(pid, key) => setApiKeys((prev) => ({ ...prev, [pid]: key }))}
        onClearKey={(pid) =>
          setApiKeys((prev) => {
            const next = { ...prev };
            delete next[pid];
            return next;
          })
        }
        onSaveOllamaUrl={setOllamaUrl}
        onSaveCustomConfig={({ baseUrl, model, apiKey }) => {
          setCustomBaseUrl(baseUrl);
          setCustomModel(model);
          setApiKeys((prev) => {
            const next = { ...prev };
            if (apiKey) next.custom = apiKey;
            else delete next.custom;
            return next;
          });
          if (baseUrl && model) {
            setProviderId('custom');
            setModelId(model);
          }
        }}
        onClose={() => {
          setKeyModalOpen(false);
          setKeyModalNotice(null);
        }}
      />
    </div>
  );
}
