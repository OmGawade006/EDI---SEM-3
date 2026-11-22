/** TypeScript mirror of SPEC.md section 4 (JSON, snake_case). */

export type ModalityId = 's1' | 's2';
export type Split = 'train' | 'val' | 'test';
export type SplitFilter = Split | 'all';
export type Season = 'winter' | 'spring' | 'summer' | 'autumn';
export type PreviewVariant = 'rgb' | 'falsecolor' | 'vv' | 'vh' | 'composite';
export type PreviewSize = 128 | 256 | 512;

export interface ErrorEnvelope {
  error: { code: string; message: string; detail: Record<string, unknown> | null };
}

export interface Health {
  status: 'ok';
  version: string;
  dataset_root_exists: boolean;
  catalog_loaded: boolean;
  catalog_source: 'parquet' | 'csv_fallback';
}

export interface ModalityInfo {
  id: ModalityId;
  name: string;
  bands: string[];
  bands_available?: number;
}

export interface DatasetInfo {
  name: string;
  n_patches: number;
  patch_size_m: number;
  pixel_size_m: number;
  modalities: ModalityInfo[];
  active_split: 'grouped_v1' | 'original';
  split_counts: { train: number; val: number; test: number };
  label_scheme: string;
  n_label_classes: number;
}

export type ComponentId =
  | 'catalog' | 'grouped_split' | 'preprocessing_cache' | 'encoder' | 'index'
  | 'semantic_verifier' | 'confidence' | 'explainer' | 'reranker';
export type ComponentStatusValue = 'available' | 'not_built' | 'quarantined' | 'excluded';

export interface ComponentStatus {
  id: ComponentId;
  name: string;
  status: ComponentStatusValue;
  note: string;
}

export type SourceId = 'sentinel1' | 'sentinel2' | 'bigearthnet_labels' | 'worldcover' | 'dem' | 'era5';
export type SourceStatusValue = 'trusted' | 'quarantined' | 'excluded' | 'unvalidated';

export interface SourceStatus {
  id: SourceId;
  status: SourceStatusValue;
  note: string;
}

export interface RetrievalMode {
  query: ModalityId;
  target: ModalityId;
  kind: 'same_modal' | 'cross_modal';
  supported: boolean;
  reason: string | null;
}

export interface KnownIssue {
  id: string;
  title: string;
  detail: string;
}

export interface Metadata {
  dataset: DatasetInfo;
  components: ComponentStatus[];
  sources: SourceStatus[];
  retrieval_modes: RetrievalMode[];
  known_issues: KnownIssue[];
}

export interface PatchSummary {
  patch_id: string;
  patch_id_s1: string;
  split: Split;
  lat: number;
  lon: number;
  timestamp_s2: string;
  timestamp_s1: string;
  season_s2: number;
  climatezone: number;
  labels_19: string[] | null;
  quality_flags: string[];
}

export interface PatchList {
  total: number;
  limit: number;
  offset: number;
  items: PatchSummary[];
}

export interface PatchDetail extends PatchSummary {
  labels_43: string[] | null;
  season_s1: number;
  era5: { status: 'unvalidated'; values: Record<string, number> | null };
  worldcover: { status: 'quarantined'; note: string };
  available_previews: { modality: ModalityId; variant: string }[];
}

export interface ListPatchesParams {
  split?: SplitFilter;
  label?: string;
  season?: Season;
  limit?: number;
  offset?: number;
  q?: string;
}

export interface SearchFilters {
  season: Season[] | null;
  climatezone: number[] | null;
  max_distance_km: number | null;
  exclude_same_location: boolean;
}

export interface SearchRequest {
  query: { patch_id: string; modality: ModalityId };
  target_modality: ModalityId;
  top_k?: number;
  filters?: Partial<SearchFilters>;
  options?: { semantic_verification?: boolean; explain?: boolean };
}

export type TraceStageName =
  | 'validate' | 'encode' | 'retrieve' | 'verify' | 'context' | 'confidence' | 'explain' | 'rank'
  | 'plan' | 'filter';

export interface TraceStage {
  name: TraceStageName;
  status: 'executed' | 'skipped' | 'failed';
  ms: number | null;
  note: string | null;
}

export interface Trace {
  stages: TraceStage[];
}

export interface SearchResult {
  rank: number;
  patch_id: string;
  modality: ModalityId;
  lat: number;
  lon: number;
  labels_19: string[] | null;
  scores: { similarity: number; semantic: number | null; fused: number | null };
  confidence: { p_relevant: number; calibrated: boolean } | null;
  evidence: { shared_labels: string[]; predicted_query_labels: string[] | null };
  explanation: string | null;
}

export interface SearchResponse {
  request_id: string;
  mode: 'same_modal' | 'cross_modal';
  query: { patch_id: string; modality: ModalityId };
  target_modality: ModalityId;
  results: SearchResult[];
  trace: Trace;
  index: { version: string; built_at: string };
}

/** `upload` block of POST /retrieval/search/upload (SPEC 7.10). */
export interface UploadInfo {
  detected_modality: ModalityId;
  bands: string[];
  assumptions: string[];
  original_shape: number[];
  pixel_size_m: number | null;
  cropped: boolean;
  centre_lat_lon: [number, number] | null;
  matched_dataset_patch_id: string | null;
}

/** Search success schema plus the `upload` block. query.patch_id is not a dataset patch for uploads. */
export interface UploadSearchResponse extends Omit<SearchResponse, 'query'> {
  query: { patch_id?: string | null; modality: ModalityId };
  upload: UploadInfo;
}

/** One metric with a 95% bootstrap CI. Any field can be null (undefined / not computed). */
export interface MetricValue {
  value: number | null;
  ci_low: number | null;
  ci_high: number | null;
}

export type MetricMap = Record<string, MetricValue>;

export interface EvaluationMode {
  query: ModalityId;
  target: ModalityId;
  kind: 'same_modal' | 'cross_modal';
  /** Headline-config metrics, e.g. 'precision@10', 'map@10', 'ndcg@10', 'pair_recall@10', 'pair_mrr'. */
  metrics: MetricMap;
}

export interface EvaluationAblation {
  id: string;
  label?: string | null;
  /** Keys are '<query>-><target>/<metric>'. */
  metrics: MetricMap;
}

export interface ReliabilityBin {
  lo: number;
  hi: number;
  n: number;
  mean_confidence: number | null;
  empirical_accuracy: number | null;
}

export interface LatencyStats {
  mean_ms: number | null;
  p50_ms: number | null;
  p95_ms: number | null;
  n_queries: number;
}

/** GET /evaluation: the active report.json. Extra keys are optional. */
export interface EvaluationResponse {
  available: boolean;
  run_id: string | null;
  encoder: string | null;
  hardware: string | null;
  modes: EvaluationMode[];
  ablation: EvaluationAblation[];
  confidence: { ece: number | null; n?: number; bins?: ReliabilityBin[] } | null;
  split?: string;
  headline_config?: string;
  latency?: {
    search_only?: LatencyStats | null;
    cached_feature_to_results?: LatencyStats | null;
    with_encoder_forward?: LatencyStats | null;
    note?: string;
  } | null;
  notes?: string[];
  explanations?: ExplanationsEval | null;
}

/* ---- Visual explanations (SPEC 7.8) ---- */
export type ExplainMethod = 'gradxinput' | 'integrated_gradients' | 'occlusion';
export interface ExplainRef { patch_id: string; modality: ModalityId }
export interface ExplainRequest {
  query: ExplainRef;
  candidate: ExplainRef;
  method?: ExplainMethod;
  with_faithfulness?: boolean;
}
export interface ExplainRegion { row: number; col: number; share: number }
export interface ExplainSide {
  /** data:image/png;base64,... */
  heatmap_png: string;
  /** Heatmap alpha-blended over the preview the console shows. */
  overlay_png: string;
  top_regions: ExplainRegion[];
}
export interface ExplainResponse {
  method: ExplainMethod;
  score: number;
  query: ExplainSide;
  candidate: ExplainSide;
  faithfulness: {
    deletion_auc: number | null; insertion_auc: number | null;
    query_deletion_auc?: number | null; query_insertion_auc?: number | null;
    steps?: number; side?: string;
  } | null;
  runtime_ms: number;
  note: string;
}
export interface ExplanationMetric { value: number | null; ci_low: number | null; ci_high: number | null; n?: number }
export interface ExplanationMethodEval {
  method: string;
  deletion_auc: ExplanationMetric;
  insertion_auc: ExplanationMetric;
}
/** Optional `explanations` block of GET /evaluation (newest eval/explanations_*). */
export interface ExplanationsEval {
  run_id: string;
  n_pairs: number;
  methods: ExplanationMethodEval[];
}


/* ---- Natural-language query (SPEC 7.9) ---- */
export type NlqParser = 'llm' | 'keyword';

export interface NlqRegion {
  name: string;
  lat_min: number;
  lat_max: number;
  lon_min: number;
  lon_max: number;
}

/** Validated structured plan. Mirrors app/nlq/schema.py field by field. */
export interface NlqPlan {
  target_modality: ModalityId | null;
  include_classes: string[];
  exclude_classes: string[];
  season: Season[];
  region: NlqRegion | null;
  top_k: number;
  similar_to_patch_id: string | null;
  unmatched_terms: string[];
  parser: NlqParser;
  summary: string;
}

/** POST /nlq/parse response: the plan plus why the LLM was not used (null when it was). */
export interface NlqParseResponse extends NlqPlan {
  fallback_reason: string | null;
}

export interface NlqSearchRequest { plan: NlqPlan }

export interface NlqTraceStage {
  name: 'plan' | 'filter' | 'rank' | 'explain';
  status?: TraceStage['status'];
  ms?: number | null;
  note?: string | null;
  [extra: string]: unknown;
}

export interface NlqSearchResponse {
  plan: NlqPlan;
  results: SearchResult[];
  n_candidates: number;
  trace: { stages: NlqTraceStage[] };
}
