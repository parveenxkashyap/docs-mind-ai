export type QueryMode = 'fast' | 'deep';

export interface ModelOption {
  id: string;
  label: string;
  free_tier: boolean;
}

export interface ProviderSpec {
  id: string;
  label: string;
  short_label: string;
  auth_type: 'api_key' | 'local' | 'custom';
  free_tier: boolean;
  key_prefix_hint: string;
  default_base_url: string | null;
  default_model: string;
  browser_direct: boolean;
  browser_note?: string;
  docs_url?: string;
  models: ModelOption[];
}

export interface SourceDoc {
  hash: string;
  name: string;
  ext: string;
  size_kb: number;
  pages: number | null;
  chunk_count: number;
  active: boolean;
  is_sample?: boolean;
}

export interface ChunkRecord {
  chunk_id: string;
  doc_name: string;
  doc_hash: string;
  file_type: string;
  page: number | null;
  section: string | null;
  chunk_index: number;
  total_chunks: number;
  char_start: number;
  char_end: number;
  token_estimate: number;
  text: string;
}

export interface EvidenceItem {
  index: number;
  source_id: string;
  chunk_id: string;
  doc_name: string;
  doc_hash: string;
  page: number | null;
  section: string | null;
  score: number;
  text: string;
  matched_query: string;
  prev_context: string | null;
  next_context: string | null;
}

export interface AnalysisStep {
  agent: string;
  label: string;
  status: string;
  duration_ms: number;
}

export interface AnalysisSummary {
  verdict: string;
  grounding_score: number;
  revisions_used: number;
  total_duration_ms: number;
  steps: AnalysisStep[];
}

export interface ChatMessage {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  mode?: QueryMode;
  citations?: EvidenceItem[];
  follow_ups?: string[];
  analysis?: AnalysisSummary | null;
  used_llm?: boolean;
  error?: string;
  timestamp: number;
}

export interface SourcesResponse {
  sources: SourceDoc[];
  total_chunks: number;
  active_count: number;
}

export interface UploadResponse extends SourcesResponse {
  added: SourceDoc[];
  errors: Array<{ file: string; error: string }>;
}

export interface ChatResponse {
  mode: QueryMode;
  answer: string;
  citations: EvidenceItem[];
  follow_ups: string[];
  analysis: AnalysisSummary | null;
  used_llm: boolean;
  provider: string;
  model: string | null;
}

export type SourceViewerState =
  | { open: false }
  | {
      open: true;
      mode: 'citation';
      citations: EvidenceItem[];
      activeIndex: number;
      messageId: string;
    }
  | {
      open: true;
      mode: 'document';
      doc: SourceDoc;
      chunks: ChunkRecord[];
      loading: boolean;
    };
