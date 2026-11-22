import clsx from 'clsx';
import { useEffect, useId, useRef, useState } from 'react';
import Button from '@/components/ui/Button';
import { previewUrl } from '@/lib/api';
import type { PatchSummary, Season, SearchRequest } from '@/lib/types';
import PreviewImage from './PreviewImage';
import {
  DEFAULT_VARIANT, MODALITY_COLOR, MODALITY_NAME, SEASONS, formatCoord, modeKey, type ModeValue,
} from './searchModel';
import s from './SearchForm.module.css';

export interface FormValues {
  topK: string;
  seasons: Season[];
  climatezone: string;
  maxDistanceKm: string;
  excludeSameLocation: boolean;
  semanticVerification: boolean;
  explain: boolean;
}

export const DEFAULT_FORM: FormValues = {
  topK: '10', seasons: [], climatezone: '', maxDistanceKm: '',
  excludeSameLocation: false, semanticVerification: true, explain: true,
};

/**
 * Default for "Exclude same location": off for cross-modal (the co-located SAR/optical counterpart is the
 * result worth showing), on for same-modal (same place = the query itself or a repeat acquisition).
 */
export const defaultExcludeSameLocation = (m: ModeValue): boolean => m.query === m.target;

type Errors = Partial<Record<'topK' | 'climatezone' | 'maxDistanceKm', string>>;

/** Pure validation, mirroring SPEC section 4 constraints (top_k 1..50, positive distance, integer zones). */
export function validateForm(v: FormValues): { errors: Errors; parsed: Pick<SearchRequest, 'top_k' | 'filters' | 'options'> | null } {
  const errors: Errors = {};
  const k = Number(v.topK);
  if (v.topK.trim() === '' || !Number.isInteger(k) || k < 1 || k > 50) errors.topK = 'Whole number from 1 to 50.';

  let zones: number[] | null = null;
  if (v.climatezone.trim() !== '') {
    if (!/^\d+(\s*,\s*\d+)*$/.test(v.climatezone.trim())) errors.climatezone = 'Comma-separated whole numbers, e.g. 3, 5.';
    else zones = Array.from(new Set(v.climatezone.split(',').map((x) => Number(x.trim()))));
  }

  let dist: number | null = null;
  if (v.maxDistanceKm.trim() !== '') {
    const d = Number(v.maxDistanceKm);
    if (!Number.isFinite(d) || d <= 0) errors.maxDistanceKm = 'Positive number of kilometres, or leave empty.';
    else dist = d;
  }

  if (Object.keys(errors).length > 0) return { errors, parsed: null };
  return {
    errors,
    parsed: {
      top_k: k,
      filters: {
        season: v.seasons.length > 0 ? v.seasons : null,
        climatezone: zones,
        max_distance_km: dist,
        exclude_same_location: v.excludeSameLocation,
      },
      options: { semantic_verification: v.semanticVerification, explain: v.explain },
    },
  };
}

interface Props {
  values: FormValues;
  onChange: (v: FormValues) => void;
  mode: ModeValue;
  queryPatch: PatchSummary | null;
  running: boolean;
  /** Called with validated parameters only. */
  onSubmit: (parsed: NonNullable<ReturnType<typeof validateForm>['parsed']>) => void;
}

export default function SearchForm({ values, onChange, mode, queryPatch, running, onSubmit }: Props) {
  const uid = useId();
  const [attempted, setAttempted] = useState(false);
  const { errors, parsed } = validateForm(values);
  const show = (k: keyof Errors) => (attempted ? errors[k] : undefined);
  const set = <K extends keyof FormValues>(k: K, v: FormValues[K]) => onChange({ ...values, [k]: v });
  const toggleSeason = (x: Season) =>
    set('seasons', values.seasons.includes(x) ? values.seasons.filter((y) => y !== x) : [...values.seasons, x]);
  const disabled = !queryPatch || running;

  // Mode change: reset the checkbox to that mode's default unless the user toggled it explicitly in that mode.
  const mKey = modeKey(mode);
  const explicit = useRef<Record<string, boolean>>({});
  const live = useRef({ values, onChange });
  live.current = { values, onChange };
  useEffect(() => {
    const want = explicit.current[mKey] ?? defaultExcludeSameLocation(mode);
    const { values: v, onChange: change } = live.current;
    if (v.excludeSameLocation !== want) change({ ...v, excludeSameLocation: want });
  }, [mKey]);
  const crossModal = mode.query !== mode.target;

  return (
    <form
      className={s.form} noValidate aria-label="Retrieval parameters"
      onSubmit={(e) => {
        e.preventDefault();
        setAttempted(true);
        if (parsed && queryPatch && !running) onSubmit(parsed);
      }}
    >
      <div className={s.query} style={{ '--c': MODALITY_COLOR[mode.query] } as React.CSSProperties}>
        {queryPatch ? (
          <>
            <PreviewImage
              className={s.qThumb}
              src={previewUrl(queryPatch.patch_id, mode.query, DEFAULT_VARIANT[mode.query], 128)}
              alt={`${MODALITY_NAME[mode.query]} preview of the query patch`}
            />
            <div className={s.qText}>
              <p className={clsx('t-mono', s.qLabel)}><i className={s.sw} aria-hidden="true" />Query · {MODALITY_NAME[mode.query]}</p>
              <p className={clsx('t-mono', s.qId)}>{queryPatch.patch_id}</p>
              <p className={clsx('t-mono', s.qSub)}>{formatCoord(queryPatch.lat, queryPatch.lon)}</p>
            </div>
          </>
        ) : (
          <p id={`${uid}-hint`} className={clsx('t-mono', s.qEmpty)}>No query patch. Pick one from the archive.</p>
        )}
      </div>

      <div className={s.field}>
        <label htmlFor={`${uid}-k`} className={clsx('t-mono', s.label)}>Top K</label>
        <input
          id={`${uid}-k`} className={s.input} inputMode="numeric" value={values.topK}
          onChange={(e) => set('topK', e.target.value)}
          aria-invalid={!!show('topK')} aria-describedby={show('topK') ? `${uid}-k-err` : undefined}
        />
        {show('topK') && <p id={`${uid}-k-err`} className={s.error} role="alert">{errors.topK}</p>}
      </div>

      <fieldset className={s.group}>
        <legend className={clsx('t-mono', s.label)}>Season filter</legend>
        <div className={s.pills}>
          {SEASONS.map((x) => (
            <label key={x} className={clsx('t-mono', s.pill, values.seasons.includes(x) && s.pillOn)}>
              <input type="checkbox" className="sr-only" checked={values.seasons.includes(x)} onChange={() => toggleSeason(x)} />
              {x}
            </label>
          ))}
        </div>
      </fieldset>

      <div className={s.row2}>
        <div className={s.field}>
          <label htmlFor={`${uid}-cz`} className={clsx('t-mono', s.label)}>Climate zones</label>
          <input
            id={`${uid}-cz`} className={s.input} placeholder="e.g. 3, 5" value={values.climatezone}
            onChange={(e) => set('climatezone', e.target.value)} autoComplete="off"
            aria-invalid={!!show('climatezone')} aria-describedby={show('climatezone') ? `${uid}-cz-err` : undefined}
          />
          {show('climatezone') && <p id={`${uid}-cz-err`} className={s.error} role="alert">{errors.climatezone}</p>}
        </div>
        <div className={s.field}>
          <label htmlFor={`${uid}-d`} className={clsx('t-mono', s.label)}>Max distance (km)</label>
          <input
            id={`${uid}-d`} className={s.input} inputMode="decimal" placeholder="any" value={values.maxDistanceKm}
            onChange={(e) => set('maxDistanceKm', e.target.value)}
            aria-invalid={!!show('maxDistanceKm')} aria-describedby={show('maxDistanceKm') ? `${uid}-d-err` : undefined}
          />
          {show('maxDistanceKm') && <p id={`${uid}-d-err`} className={s.error} role="alert">{errors.maxDistanceKm}</p>}
        </div>
      </div>

      <fieldset className={s.group}>
        <legend className={clsx('t-mono', s.label)}>Options</legend>
        <Check
          label="Exclude same location" checked={values.excludeSameLocation}
          describedBy={`${uid}-excl`}
          onChange={(v) => { explicit.current[mKey] = v; set('excludeSameLocation', v); }}
        />
        <p id={`${uid}-excl`}className={clsx('t-mono', s.hint)}>
          {crossModal
            ? (values.excludeSameLocation
              ? 'On: hides the co-located SAR/optical counterpart'
              : 'Off: the co-located SAR/optical counterpart can appear')
            : (values.excludeSameLocation
              ? 'On: hides repeat captures of the same place'
              : 'Off: repeat captures of the same place can appear')}
        </p>
        <Check label="Semantic verification" checked={values.semanticVerification} onChange={(v) => set('semanticVerification', v)} />
        <Check label="Explain matches" checked={values.explain} onChange={(v) => set('explain', v)} />
      </fieldset>

      <div className={s.submit}>
        <Button
          type="submit" variant="solid" arrow disabled={disabled}
          aria-describedby={!queryPatch ? `${uid}-hint` : undefined}
        >
          {running ? 'Running…' : 'Run retrieval'}
        </Button>
        {!queryPatch && <p className={clsx('t-mono', s.disabledNote)}>Choose a query patch first.</p>}
      </div>
    </form>
  );
}

function Check({ label, checked, onChange, describedBy }: { label: string; checked: boolean; onChange: (v: boolean) => void; describedBy?: string }) {
  return (
    <label className={s.check}>
      <input type="checkbox" checked={checked} aria-describedby={describedBy} onChange={(e) => onChange(e.target.checked)} />
      <span className={s.box} aria-hidden="true" />
      <span>{label}</span>
    </label>
  );
}
