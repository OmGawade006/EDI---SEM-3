import type { ApiError } from '@/lib/api';
import type {
  ModalityId, NlqSearchResponse, PreviewVariant, RetrievalMode, Season, SearchResponse, UploadSearchResponse,
} from '@/lib/types';

/** Result of the last "Run retrieval" click. */
export type RunState =
  | { kind: 'idle' }
  | { kind: 'loading'; upload?: boolean }
  | { kind: 'success'; data: SearchResponse }
  | { kind: 'upload_success'; data: UploadSearchResponse; fileNames: string[] }
  | { kind: 'nlq_success'; data: NlqSearchResponse }
  | { kind: 'error'; error: ApiError };

export type InputMode = 'patch' | 'describe' | 'upload';

export interface ModeValue { query: ModalityId; target: ModalityId }

export const MODALITY_NAME: Record<ModalityId, string> = {
  s1: 'Sentinel-1 SAR',
  s2: 'Sentinel-2 optical',
};
export const MODALITY_SHORT: Record<ModalityId, string> = { s1: 'SAR', s2: 'Optical' };
/** Modality colour language: SAR amber, optical blue. */
export const MODALITY_COLOR: Record<ModalityId, string> = {
  s1: 'var(--sar)',
  s2: 'var(--optical)',
};

/** Default thumbnail variant per modality. */
export const DEFAULT_VARIANT: Record<ModalityId, PreviewVariant> = { s2: 'rgb', s1: 'composite' };
export const VARIANTS: Record<ModalityId, PreviewVariant[]> = {
  s2: ['rgb', 'falsecolor'],
  s1: ['composite', 'vv', 'vh'],
};

export const SEASONS: Season[] = ['winter', 'spring', 'summer', 'autumn'];
export const SPLITS = ['all', 'train', 'val', 'test'] as const;

/**
 * BigEarthNet-19 class names, used only to populate the label filter.
 * Written from memory (same caveat as backend labels.py): the backend stays authoritative,
 * so a filter value that matches nothing simply returns an empty list.
 */
export const BEN19_LABELS: string[] = [
  'Urban fabric',
  'Industrial or commercial units',
  'Arable land',
  'Permanent crops',
  'Pastures',
  'Complex cultivation patterns',
  'Land principally occupied by agriculture, with significant areas of natural vegetation',
  'Agro-forestry areas',
  'Broad-leaved forest',
  'Coniferous forest',
  'Mixed forest',
  'Natural grassland and sparsely vegetated areas',
  'Moors, heathland and sclerophyllous vegetation',
  'Transitional woodland, shrub',
  'Beaches, dunes, sands',
  'Inland wetlands',
  'Coastal wetlands',
  'Inland waters',
  'Marine waters',
];

/** Used when /metadata is unreachable: all four modes selectable, support unknown. */
export const FALLBACK_MODES: RetrievalMode[] = [
  { query: 's2', target: 's1', kind: 'cross_modal', supported: true, reason: null },
  { query: 's1', target: 's2', kind: 'cross_modal', supported: true, reason: null },
  { query: 's2', target: 's2', kind: 'same_modal', supported: true, reason: null },
  { query: 's1', target: 's1', kind: 'same_modal', supported: true, reason: null },
];

export const modeKey = (m: ModeValue) => `${m.query}-${m.target}`;

/** DJF winter, MAM spring, JJA summer, SON autumn, from the S2 timestamp month (SPEC section 4). */
export function seasonFromTimestamp(ts: string): Season | null {
  const d = new Date(ts);
  if (Number.isNaN(d.getTime())) return null;
  const m = d.getUTCMonth() + 1;
  if (m === 12 || m <= 2) return 'winter';
  if (m <= 5) return 'spring';
  if (m <= 8) return 'summer';
  return 'autumn';
}

export function formatCoord(lat: number, lon: number): string {
  const ns = lat >= 0 ? 'N' : 'S';
  const ew = lon >= 0 ? 'E' : 'W';
  return `${Math.abs(lat).toFixed(3)}°${ns} ${Math.abs(lon).toFixed(3)}°${ew}`;
}

export function formatDate(ts: string): string {
  const d = new Date(ts);
  return Number.isNaN(d.getTime()) ? ts : d.toISOString().slice(0, 10);
}

export const clamp01 = (v: number) => (Number.isFinite(v) ? Math.min(1, Math.max(0, v)) : 0);

/** Human-readable explanations for the quality flags the backend currently emits. */
export const FLAG_NOTE: Record<string, string> = {
  missing_band_B03: 'Sentinel-2 band B03 is missing, so optical previews and S2 retrieval are unavailable.',
  s1_nested_duplicate_folder: 'The SAR folder contains a nested duplicate; only the top-level files are read.',
  labels_not_loaded: 'Labels have not been loaded; the catalog was not built.',
};
