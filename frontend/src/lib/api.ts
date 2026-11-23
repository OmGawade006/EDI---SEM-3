import type {
  Health, ListPatchesParams, Metadata, ModalityId, PatchDetail, PatchList,
  PreviewSize, PreviewVariant, SearchRequest, ExplainRequest, ExplainResponse, SearchResponse, ErrorEnvelope, EvaluationResponse,
  NlqParseResponse, NlqPlan, NlqSearchResponse, UploadSearchResponse,
} from './types';

export const API_BASE: string =
  (import.meta.env.VITE_API_BASE as string | undefined)?.replace(/\/+$/, '') ??
  'http://localhost:8000/api/v1';

/** Error thrown by every api.ts call. code 'NETWORK' means the backend was unreachable. */
export class ApiError extends Error {
  readonly code: string;
  readonly status: number;
  readonly detail: Record<string, unknown> | null;

  constructor(code: string, status: number, message: string, detail: Record<string, unknown> | null = null) {
    super(message);
    this.name = 'ApiError';
    this.code = code;
    this.status = status;
    this.detail = detail;
  }

  /** The pipeline trace attached to a 503 INDEX_NOT_BUILT error, if present. */
  get trace(): import('./types').Trace | null {
    const t = this.detail?.trace;
    return t && typeof t === 'object' && Array.isArray((t as { stages?: unknown }).stages)
      ? (t as import('./types').Trace)
      : null;
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${API_BASE}${path}`, {
      ...init,
      headers: { Accept: 'application/json', ...(init?.headers ?? {}) },
    });
  } catch (e) {
    if (e instanceof DOMException && e.name === 'AbortError') throw e;
    throw new ApiError('NETWORK', 0, `Cannot reach the backend at ${API_BASE}`);
  }
  if (!res.ok) {
    let env: Partial<ErrorEnvelope> | null = null;
    try {
      env = (await res.json()) as Partial<ErrorEnvelope>;
    } catch {
      env = null;
    }
    const err = env?.error;
    // FastAPI default validation errors (no envelope) fall back to HTTP status.
    throw new ApiError(
      err?.code ?? `HTTP_${res.status}`,
      res.status,
      err?.message ?? res.statusText ?? 'Request failed',
      err?.detail ?? null,
    );
  }
  return (await res.json()) as T;
}

export const getHealth = (signal?: AbortSignal) => request<Health>('/health', { signal });
export const getMetadata = (signal?: AbortSignal) => request<Metadata>('/metadata', { signal });

export function listPatches(params: ListPatchesParams = {}, signal?: AbortSignal) {
  const qs = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) {
    if (v !== undefined && v !== null && v !== '') qs.set(k, String(v));
  }
  const s = qs.toString();
  return request<PatchList>(`/patches${s ? `?${s}` : ''}`, { signal });
}

export const getPatch = (patchId: string, signal?: AbortSignal) =>
  request<PatchDetail>(`/patches/${encodeURIComponent(patchId)}`, { signal });

/** URL (not a fetch) for an <img src>. Patch ids come from the API, never from raw user paths. */
export function previewUrl(
  patchId: string, modality: ModalityId, variant: PreviewVariant, size: PreviewSize = 256,
): string {
  // `r` busts the browser cache (max-age 1 day) when the backend changes how previews are drawn.
  const qs = new URLSearchParams({ modality, variant, size: String(size), r: '2' });
  return `${API_BASE}/patches/${encodeURIComponent(patchId)}/preview.png?${qs.toString()}`;
}

export const search = (body: SearchRequest, signal?: AbortSignal) =>
  request<SearchResponse>('/retrieval/search', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
    signal,
  });

/** POST /retrieval/search/upload (SPEC 7.10): multipart GeoTIFF query. 'files' repeated; filters/options as JSON strings. */
export function searchUpload(
  files: File[],
  target_modality: ModalityId,
  top_k: number,
  filters?: SearchRequest['filters'],
  options?: SearchRequest['options'],
  signal?: AbortSignal,
) {
  const fd = new FormData();
  for (const f of files) fd.append('files', f, f.name);
  fd.append('target_modality', target_modality);
  fd.append('top_k', String(top_k));
  if (filters) fd.append('filters', JSON.stringify(filters));
  if (options) fd.append('options', JSON.stringify(options));
  // No Content-Type header: the browser sets the multipart boundary.
  return request<UploadSearchResponse>('/retrieval/search/upload', { method: 'POST', body: fd, signal });
}
export const getEvaluation =(signal?: AbortSignal) => request<EvaluationResponse>('/evaluation', { signal });

/** POST /explain: saliency overlays for a query/candidate pair (CPU, takes seconds). */
export const explain = (body: ExplainRequest, signal?: AbortSignal) =>
  request<ExplainResponse>('/explain', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
    signal,
  });


/** POST /nlq/parse: free text to an editable plan (LLM when configured, else offline keyword parser). */
export const nlqParse = (text: string, signal?: AbortSignal) =>
  request<NlqParseResponse>('/nlq/parse', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ text }),
    signal,
  });

/** POST /nlq/search: run a (possibly user-edited) plan through the measured pipeline. */
export const nlqSearch = (plan: NlqPlan, signal?: AbortSignal) =>
  request<NlqSearchResponse>('/nlq/search', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    // the backend plan schema forbids extra fields: never send the parse response's fallback_reason back
    body: JSON.stringify({ plan: { ...plan, fallback_reason: undefined } }),
    signal,
  });
