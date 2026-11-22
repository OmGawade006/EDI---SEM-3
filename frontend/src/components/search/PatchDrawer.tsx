import clsx from 'clsx';
import { motion } from 'framer-motion';
import { useEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import StatusBadge from '@/components/ui/StatusBadge';
import { ApiError, getPatch, previewUrl } from '@/lib/api';
import { useReducedMotion } from '@/lib/reducedMotion';
import { useLenis } from '@/lib/scroll';
import type { ModalityId, PatchDetail, PatchSummary, PreviewVariant } from '@/lib/types';
import OfflineBanner from './OfflineBanner';
import PreviewImage from './PreviewImage';
import {
  DEFAULT_VARIANT, FLAG_NOTE, MODALITY_COLOR, MODALITY_NAME, VARIANTS,
  formatCoord, formatDate, seasonFromTimestamp,
} from './searchModel';
import s from './PatchDrawer.module.css';

interface Props {
  patch: PatchSummary;
  isQuery: boolean;
  onUseAsQuery: (p: PatchSummary) => void;
  onClose: () => void;
}

type Detail =
  | { kind: 'loading' }
  | { kind: 'ready'; data: PatchDetail }
  | { kind: 'error'; error: ApiError };

const FOCUSABLE = 'a[href],button:not([disabled]),input:not([disabled]),select:not([disabled]),[tabindex]:not([tabindex="-1"])';

/** Slide-over with both previews, labels, metadata, flags, ERA5 (unvalidated) and WorldCover (quarantined). */
export default function PatchDrawer({ patch, isQuery, onUseAsQuery, onClose }: Props) {
  const reduced = useReducedMotion();
  const lenis = useLenis();
  const panelRef = useRef<HTMLElement>(null);
  const closeRef = useRef<HTMLButtonElement>(null);
  const [detail, setDetail] = useState<Detail>({ kind: 'loading' });
  const [reloadKey, setReloadKey] = useState(0);

  useEffect(() => {
    const ctrl = new AbortController();
    setDetail({ kind: 'loading' });
    getPatch(patch.patch_id, ctrl.signal)
      .then((data) => setDetail({ kind: 'ready', data }))
      .catch((e: unknown) => {
        if (e instanceof DOMException && e.name === 'AbortError') return;
        setDetail({ kind: 'error', error: e instanceof ApiError ? e : new ApiError('UNKNOWN', 0, String(e)) });
      });
    return () => ctrl.abort();
  }, [patch.patch_id, reloadKey]);

  // Esc closes, Tab is trapped inside the dialog, page scroll is paused while open.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') { e.preventDefault(); onClose(); return; }
      if (e.key !== 'Tab' || !panelRef.current) return;
      const items = Array.from(panelRef.current.querySelectorAll<HTMLElement>(FOCUSABLE));
      if (items.length === 0) return;
      const first = items[0];
      const last = items[items.length - 1];
      if (e.shiftKey && document.activeElement === first) { e.preventDefault(); last.focus(); }
      else if (!e.shiftKey && document.activeElement === last) { e.preventDefault(); first.focus(); }
    };
    document.addEventListener('keydown', onKey);
    lenis?.stop();
    return () => {
      document.removeEventListener('keydown', onKey);
      lenis?.start();
    };
  }, [onClose, lenis]);

  // Move focus into the dialog once on open (the opener restores it on close).
  useEffect(() => { closeRef.current?.focus(); }, []);

  const d = detail.kind === 'ready' ? detail.data : null;
  const labels19 = d?.labels_19 ?? patch.labels_19;
  const flags = d?.quality_flags ?? patch.quality_flags;
  const season = seasonFromTimestamp(patch.timestamp_s2);
  const available = d?.available_previews;

  const t = reduced ? { duration: 0 } : { duration: 0.45, ease: [0.22, 1, 0.36, 1] as const };

  return createPortal(
    <div className={s.root}>
      <motion.div
        className={s.scrim} onClick={onClose} aria-hidden="true"
        initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} transition={{ duration: reduced ? 0 : 0.3 }}
      />
      <motion.aside
        ref={panelRef} className={s.panel} role="dialog" aria-modal="true" aria-labelledby="drawer-title"
        data-lenis-prevent
        initial={{ x: reduced ? 0 : '100%', opacity: reduced ? 0 : 1 }} animate={{ x: 0, opacity: 1 }}
        exit={{ x: reduced ? 0 : '100%', opacity: reduced ? 0 : 1 }} transition={t}
      >
        <header className={s.header}>
          <div className={s.titleWrap}>
            <p className={clsx('t-mono', s.kicker)}>Patch detail</p>
            <h2 id="drawer-title" className={clsx('t-mono', s.title)}>{patch.patch_id}</h2>
          </div>
          <button ref={closeRef} type="button" className={clsx('t-mono', s.close)} onClick={onClose} aria-label="Close patch details">
            Close <kbd>Esc</kbd>
          </button>
        </header>

        <div className={s.scroll}>
          <div className={s.previews}>
            <PreviewBlock patchId={patch.patch_id} modality="s2" available={available} />
            <PreviewBlock patchId={patch.patch_id} modality="s1" available={available} />
          </div>

          <div className={s.actions}>
            <button
              type="button" className={clsx('t-mono', s.use, isQuery && s.used)}
              onClick={() => onUseAsQuery(patch)} disabled={isQuery}
            >
              {isQuery ? 'Selected as query' : 'Use as query'}
            </button>
          </div>

          {detail.kind === 'error' && (
            detail.error.code === 'NETWORK' ? (
              <OfflineBanner scope="Patch detail" onRetry={() => setReloadKey((k) => k + 1)} />
            ) : (
              <p className={s.err} role="alert">Detail unavailable: {detail.error.message}</p>
            )
          )}

          <Section title="Labels · BigEarthNet-19">
            {labels19 === null || labels19 === undefined
              ? <p className={s.muted}>Labels not loaded (catalog not built).</p>
              : labels19.length === 0 ? <p className={s.muted}>No labels.</p>
              : <Chips items={labels19} />}
          </Section>

          <Section title="Labels · BigEarthNet-43 (raw)">
            {detail.kind === 'loading' ? <p className={s.muted}>Loading…</p>
              : d?.labels_43 == null ? <p className={s.muted}>Labels not loaded.</p>
              : d.labels_43.length === 0 ? <p className={s.muted}>No labels.</p>
              : <Chips items={d.labels_43} />}
          </Section>

          <Section title="Metadata">
            <dl className={s.dl}>
              <Row k="S2 patch" v={patch.patch_id} />
              <Row k="S1 patch" v={patch.patch_id_s1} />
              <Row k="Split" v={patch.split} />
              <Row k="Centre" v={formatCoord(patch.lat, patch.lon)} />
              <Row k="S2 acquired" v={formatDate(patch.timestamp_s2)} />
              <Row k="S1 acquired" v={formatDate(patch.timestamp_s1)} />
              <Row k="Season" v={season ?? '—'} />
              <Row k="Climate zone" v={String(patch.climatezone)} />
            </dl>
          </Section>

          <Section title="Quality flags">
            {flags.length === 0 ? <p className={s.muted}>None.</p> : (
              <ul className={s.flags}>
                {flags.map((f) => (
                  <li key={f}><code className={s.flagName}>{f}</code>{FLAG_NOTE[f] && <span className={s.muted}> {FLAG_NOTE[f]}</span>}</li>
                ))}
              </ul>
            )}
          </Section>

          <Section title="ERA5 weather" badge={<StatusBadge status="unvalidated" />}>
            <p className={s.muted}>Informational only. Not validated against the imagery and never used in retrieval.</p>
            {detail.kind === 'loading' && <p className={s.muted}>Loading…</p>}
            {d && (d.era5.values
              ? <dl className={clsx(s.dl, s.mono)}>{Object.entries(d.era5.values).map(([k, v]) => <Row key={k} k={k} v={Number.isFinite(v) ? String(Math.round(v * 100) / 100) : '—'} />)}</dl>
              : <p className={s.muted}>No ERA5 values for this patch.</p>)}
          </Section>

          <Section title="WorldCover" badge={<StatusBadge status="quarantined" />}>
            <p className={s.muted}>
              {d?.worldcover.note ?? 'Spatially misaligned with Sentinel-2 (median centre offset 1.47 km). Never used as ground truth or as a verifier.'}
            </p>
          </Section>
        </div>
      </motion.aside>
    </div>,
    document.body,
  );
}

function PreviewBlock({ patchId, modality, available }: { patchId: string; modality: ModalityId; available?: PatchDetail['available_previews'] }) {
  const options = VARIANTS[modality].filter((v) => !available || available.some((a) => a.modality === modality && a.variant === v));
  const list = options.length > 0 ? options : [DEFAULT_VARIANT[modality]];
  const [variant, setVariant] = useState<PreviewVariant>(DEFAULT_VARIANT[modality]);
  const active = list.includes(variant) ? variant : list[0];
  return (
    <figure className={s.fig} style={{ '--c': MODALITY_COLOR[modality] } as React.CSSProperties}>
      <PreviewImage
        src={previewUrl(patchId, modality, active, 256)}
        alt={`${MODALITY_NAME[modality]} ${active} preview`}
        failText={modality === 's2' ? 'S2 unavailable' : 'S1 unavailable'}
      />
      <figcaption className={s.cap}>
        <span className={clsx('t-mono', s.capName)}><i className={s.sw} aria-hidden="true" />{MODALITY_NAME[modality]}</span>
        {list.length > 1 && (
          <span className={s.variants} role="group" aria-label={`${MODALITY_NAME[modality]} variant`}>
            {list.map((v) => (
              <button key={v} type="button" className={clsx('t-mono', s.variant, v === active && s.vOn)} aria-pressed={v === active} onClick={() => setVariant(v)}>
                {v}
              </button>
            ))}
          </span>
        )}
      </figcaption>
    </figure>
  );
}

function Section({ title, badge, children }: { title: string; badge?: React.ReactNode; children: React.ReactNode }) {
  return (
    <section className={s.section}>
      <div className={s.secHead}>
        <h3 className={clsx('t-mono', s.secTitle)}>{title}</h3>
        {badge}
      </div>
      {children}
    </section>
  );
}

function Chips({ items }: { items: string[] }) {
  return <ul className={s.chips}>{items.map((l) => <li key={l} className={s.chip}>{l}</li>)}</ul>;
}

function Row({ k, v }: { k: string; v: string }) {
  return <div className={s.row}><dt className="t-mono">{k}</dt><dd>{v}</dd></div>;
}
