import clsx from 'clsx';
import { AnimatePresence, motion } from 'framer-motion';
import { useId, useRef, useState } from 'react';
import Button from '@/components/ui/Button';
import { useReducedMotion } from '@/lib/reducedMotion';
import type { ModalityId } from '@/lib/types';
import { MODALITY_COLOR, MODALITY_NAME } from './searchModel';
import s from './UploadPanel.module.css';

export const MAX_FILES = 13;
export const MAX_BYTES = 20 * 1024 * 1024;

const BAND_RE = /_(VV|VH|B(?:0[1-9]|1[0-2]|8A))\.tiff?$/i;
const EXT_RE = /\.tiff?$/i;

/** Band implied by a BigEarthNet-style file name suffix, else 'multi-band'. */
export function guessBand(name: string): string {
  const m = BAND_RE.exec(name);
  return m ? m[1].toUpperCase() : 'multi-band';
}

export function formatBytes(n: number): string {
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
  return `${(n / (1024 * 1024)).toFixed(1)} MB`;
}

interface Props {
  running: boolean;
  onSearch: (files: File[], target: ModalityId, topK: number) => void;
}

const TARGETS: ModalityId[] = ['s1', 's2'];
const SHORT: Record<ModalityId, string> = { s1: 'SAR', s2: 'Optical' };

/** 'Upload GeoTIFF' input: drag-and-drop / picker -> client-side checks -> POST /retrieval/search/upload. */
export default function UploadPanel({ running, onSearch }: Props) {
  const reduced = useReducedMotion();
  const [files, setFiles] = useState<File[]>([]);
  const [target, setTarget] = useState<ModalityId>('s1');
  const [topK, setTopK] = useState('10');
  const [drag, setDrag] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  const [attempted, setAttempted] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);
  const uid = useId();

  const addFiles = (incoming: File[]) => {
    const problems: string[] = [];
    const next = [...files];
    for (const f of incoming) {
      if (!EXT_RE.test(f.name)) { problems.push(`${f.name}: only .tif / .tiff files are accepted.`); continue; }
      if (f.size > MAX_BYTES) { problems.push(`${f.name}: ${formatBytes(f.size)} exceeds the 20 MB limit.`); continue; }
      if (f.size === 0) { problems.push(`${f.name}: file is empty.`); continue; }
      if (next.some((x) => x.name === f.name && x.size === f.size)) continue;
      if (next.length >= MAX_FILES) { problems.push(`At most ${MAX_FILES} files; extra files were ignored.`); break; }
      next.push(f);
    }
    setFiles(next);
    setNotice(problems.length ? problems.join(' ') : null);
  };

  const k = Number(topK);
  const kValid = topK.trim() !== '' && Number.isInteger(k) && k >= 1 && k <= 50;
  const kError = attempted && !kValid ? 'Whole number from 1 to 50.' : null;
  const noFiles = attempted && files.length === 0;

  const submit = (e: React.FormEvent) => {
    e.preventDefault();
    setAttempted(true);
    if (running || files.length === 0 || !kValid) return;
    onSearch(files, target, k);
  };

  return (
    <form className={s.panel} onSubmit={submit} noValidate aria-label="GeoTIFF upload query">
      <div className={s.field}>
        <span id={`${uid}-dz`} className={clsx('t-mono', s.label)}>GeoTIFF files</span>
        <div
          className={clsx(s.drop, drag && s.dropOn)}
          onDragEnter={(e) => { e.preventDefault(); setDrag(true); }}
          onDragOver={(e) => { e.preventDefault(); setDrag(true); }}
          onDragLeave={(e) => { if (!e.currentTarget.contains(e.relatedTarget as Node | null)) setDrag(false); }}
          onDrop={(e) => { e.preventDefault(); setDrag(false); addFiles(Array.from(e.dataTransfer.files)); }}
        >
          <button
            type="button" className={clsx('t-mono', s.dropBtn)} disabled={running}
            aria-labelledby={`${uid}-dz`} aria-describedby={`${uid}-help`}
            onClick={() => inputRef.current?.click()}
          >
            <span className={s.dropMain}>Drop .tif files here</span>
            <span className={s.dropSub}>or press to choose (1&ndash;{MAX_FILES} files, up to 20 MB each)</span>
          </button>
          <input
            ref={inputRef} className="sr-only" type="file" multiple accept=".tif,.tiff,image/tiff" tabIndex={-1}
            aria-hidden="true"
            onChange={(e) => { addFiles(Array.from(e.target.files ?? [])); e.target.value = ''; }}
          />
        </div>
        <p id={`${uid}-help`} className={clsx('t-mono', s.help)}>
          Sentinel-1: one 2-band GeoTIFF (VV, VH) or the _VV and _VH files. Sentinel-2: one 12/13-band GeoTIFF or the
          _B01&hellip;_B12 files. Ordinary photos (JPG/PNG/RGB) are not supported.
        </p>
        {notice && <p role="alert" className={s.error}>{notice}</p>}
        {noFiles && <p role="alert" className={s.error}>Choose at least one GeoTIFF file.</p>}

        {files.length > 0 && (
          <ul className={s.files} aria-label="Chosen files">
            <AnimatePresence initial={false}>
              {files.map((f) => (
                <motion.li
                  key={`${f.name}-${f.size}`} className={s.file} layout={reduced ? false : 'position'}
                  initial={reduced ? false : { opacity: 0, y: 6 }} animate={{ opacity: 1, y: 0 }}
                  exit={reduced ? { opacity: 0 } : { opacity: 0, x: -8 }} transition={{ duration: reduced ? 0 : 0.25 }}
                >
                  <span className={clsx('t-mono', s.fname)} title={f.name}>{f.name}</span>
                  <span className={clsx('t-mono', s.fmeta)}>{formatBytes(f.size)}</span>
                  <span className={clsx('t-mono', s.band)}>{guessBand(f.name)}</span>
                  <button
                    type="button" className={clsx('t-mono', s.remove)} disabled={running}
                    aria-label={`Remove ${f.name}`}
                    onClick={() => { setFiles(files.filter((x) => x !== f)); setNotice(null); }}
                  >
                    &times;
                  </button>
                </motion.li>
              ))}
            </AnimatePresence>
          </ul>
        )}
      </div>

      <fieldset className={s.group}>
        <legend className={clsx('t-mono', s.label)}>Target modality</legend>
        <div className={s.pills}>
          {TARGETS.map((t) => (
            <label
              key={t} className={clsx('t-mono', s.pill, target === t && s.pillOn)}
              style={{ '--c': MODALITY_COLOR[t] } as React.CSSProperties}
            >
              <input
                type="radio" className="sr-only" name={`${uid}-target`} value={t}
                checked={target === t} onChange={() => setTarget(t)}
              />
              <i className={s.sw} aria-hidden="true" />
              {SHORT[t]}<span className={s.pillFull}> &middot; {MODALITY_NAME[t]}</span>
            </label>
          ))}
        </div>
      </fieldset>

      <div className={s.field}>
        <label htmlFor={`${uid}-k`} className={clsx('t-mono', s.label)}>Top K</label>
        <input
          id={`${uid}-k`} className={s.input} inputMode="numeric" value={topK}
          onChange={(e) => setTopK(e.target.value)}
          aria-invalid={kError ? true : undefined} aria-describedby={kError ? `${uid}-k-err` : undefined}
        />
        {kError && <p id={`${uid}-k-err`} role="alert" className={s.error}>{kError}</p>}
      </div>

      <div className={s.go}>
        <Button type="submit" variant="solid" arrow disabled={running}>
          {running ? 'Searching…' : 'Search'}
        </Button>
        <p className={clsx('t-mono', s.note)}>The image is encoded on CPU and never stored.</p>
      </div>
    </form>
  );
}
