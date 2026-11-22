import clsx from 'clsx';
import { previewUrl } from '@/lib/api';
import type { ModalityId, PatchSummary } from '@/lib/types';
import PreviewImage from './PreviewImage';
import { DEFAULT_VARIANT, MODALITY_SHORT, formatCoord, seasonFromTimestamp } from './searchModel';
import s from './PatchCard.module.css';

interface Props {
  patch: PatchSummary;
  modality: ModalityId;
  selected: boolean;
  onSelect: (p: PatchSummary) => void;
  onDetails: (p: PatchSummary, trigger: HTMLElement) => void;
}

/** One thumbnail in the patch grid. The card selects the query; the corner button opens the drawer. */
export default function PatchCard({ patch, modality, selected, onSelect, onDetails }: Props) {
  const season = seasonFromTimestamp(patch.timestamp_s2);
  const flagged = patch.quality_flags.length > 0;
  return (
    <li className={clsx(s.card, selected && s.selected)} data-modality={modality}>
      <button
        type="button"
        className={s.select}
        aria-pressed={selected}
        aria-label={`Use patch ${patch.patch_id} as the query${selected ? ' (selected)' : ''}`}
        onClick={() => onSelect(patch)}
      >
        <PreviewImage
          src={previewUrl(patch.patch_id, modality, DEFAULT_VARIANT[modality], 128)}
          alt={`${MODALITY_SHORT[modality]} preview of ${patch.patch_id}`}
          failText={modality === 's2' && patch.quality_flags.includes('missing_band_B03') ? 'No B03' : 'No preview'}
        />
        <span className={clsx('t-mono', s.meta)}>
          <span className={s.id} title={patch.patch_id}>{shortId(patch.patch_id)}</span>
          <span className={s.sub}>
            {patch.split}{season ? ` · ${season}` : ''}
          </span>
          <span className={s.sub}>{formatCoord(patch.lat, patch.lon)}</span>
        </span>
      </button>
      {flagged && (
        <span className={clsx('t-mono', s.flag)} title={patch.quality_flags.join(', ')}>
          flag
        </span>
      )}
      <button
        type="button"
        className={s.info}
        aria-label={`Details for patch ${patch.patch_id}`}
        onClick={(e) => onDetails(patch, e.currentTarget)}
      >
        <svg viewBox="0 0 12 12" width="12" height="12" fill="none" stroke="currentColor" strokeWidth="1.25" aria-hidden="true">
          <path d="M2 2h8v8H2zM6 5.2V9M6 3.4v.1" />
        </svg>
      </button>
    </li>
  );
}

/** S2 ids are long (S2A_MSIL2A_20170613T101031_12_84): keep the date and tile suffix visible. */
function shortId(id: string): string {
  const p = id.split('_');
  return p.length >= 5 ? `${p[2].slice(0, 8)}_${p[3]}_${p[4]}` : id;
}
