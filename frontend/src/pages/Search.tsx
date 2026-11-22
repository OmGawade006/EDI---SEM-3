import { AnimatePresence } from 'framer-motion';
import { useCallback, useEffect, useRef, useState } from 'react';
import Eyebrow from '@/components/ui/Eyebrow';
import ModeSelector from '@/components/search/ModeSelector';
import NlqPanel from '@/components/search/NlqPanel';
import PatchBrowser from '@/components/search/PatchBrowser';
import PatchDrawer from '@/components/search/PatchDrawer';
import ResultsPanel from '@/components/search/ResultsPanel';
import SearchForm, { DEFAULT_FORM, type FormValues, validateForm } from '@/components/search/SearchForm';
import type { InputMode, ModeValue, RunState } from '@/components/search/searchModel';
import UploadPanel from '@/components/search/UploadPanel';
import { ApiError, nlqSearch, search, searchUpload } from '@/lib/api';
import type { ModalityId, NlqPlan, PatchSummary, SearchRequest } from '@/lib/types';
import { useMetadata } from '@/lib/useMetadata';
import s from './Search.module.css';

const DEFAULT_MODE: ModeValue = { query: 's2', target: 's1' };

/** /search: query picker, mode + parameters, and results. State lives here; panels are presentational. */
export default function Search() {
  const { data: meta } = useMetadata();
  const [queryPatch, setQueryPatch] = useState<PatchSummary | null>(null);
  const [drawerPatch, setDrawerPatch] = useState<PatchSummary | null>(null);
  const [selectedMode, setSelectedMode] = useState<ModeValue>(DEFAULT_MODE);
  const [form, setForm] = useState<FormValues>(DEFAULT_FORM);
  const [run, setRun] = useState<RunState>({ kind: 'idle' });
  const [inputMode, setInputMode] = useState<InputMode>('patch');

  const abortRef = useRef<AbortController | null>(null);
  const lastBody = useRef<SearchRequest | null>(null);
  const lastPlan = useRef<NlqPlan | null>(null);
  const lastUpload = useRef<{ files: File[]; target: ModalityId; topK: number } | null>(null);
  const opener = useRef<HTMLElement | null>(null);

  useEffect(() => { document.title = 'Console | XMR/09'; }, []);
  useEffect(() => () => abortRef.current?.abort(), []);

  // If /metadata says the chosen mode is unsupported, fall back to the first supported one.
  const modes = meta?.retrieval_modes ?? null;
  const supported = modes?.find((m) => m.query === selectedMode.query && m.target === selectedMode.target)?.supported ?? true;
  const firstSupported = modes?.find((m) => m.supported);
  const mode: ModeValue = !supported && firstSupported
    ? { query: firstSupported.query, target: firstSupported.target }
    : selectedMode;

  const execute = useCallback((body: SearchRequest) => {
    abortRef.current?.abort();
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    lastBody.current = body;
    lastPlan.current = null;
    lastUpload.current = null;
    setRun({ kind: 'loading' });
    search(body, ctrl.signal)
      .then((data) => setRun({ kind: 'success', data }))
      .catch((e: unknown) => {
        if (e instanceof DOMException && e.name === 'AbortError') return;
        setRun({ kind: 'error', error: e instanceof ApiError ? e : new ApiError('UNKNOWN', 0, String(e)) });
      });
  }, []);

  const executeNlq = useCallback((plan: NlqPlan) => {
    abortRef.current?.abort();
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    lastPlan.current = plan;
    lastUpload.current = null;
    setRun({ kind: 'loading' });
    nlqSearch(plan, ctrl.signal)
      .then((data) => setRun({ kind: 'nlq_success', data }))
      .catch((e: unknown) => {
        if (e instanceof DOMException && e.name === 'AbortError') return;
        setRun({ kind: 'error', error: e instanceof ApiError ? e : new ApiError('UNKNOWN', 0, String(e)) });
      });
  }, []);

  const executeUpload = useCallback((files: File[], target: ModalityId, topK: number) => {
    abortRef.current?.abort();
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    lastPlan.current = null;
    lastBody.current = null;
    lastUpload.current = { files, target, topK };
    setRun({ kind: 'loading', upload: true });
    // Show the co-located counterpart for uploads (an uploaded dataset file's own pair is the most informative result;
    // the summary card flags matched_dataset_patch_id). The backend default would exclude it.
    searchUpload(files, target, topK, { exclude_same_location: false }, undefined, ctrl.signal)
      .then((data) => setRun({ kind: 'upload_success', data, fileNames: files.map((f) => f.name) }))
      .catch((e: unknown) => {
        if (e instanceof DOMException && e.name === 'AbortError') return;
        setRun({ kind: 'error', error: e instanceof ApiError ? e : new ApiError('UNKNOWN', 0, String(e)) });
      });
  }, []);

  const onSubmit = (parsed: NonNullable<ReturnType<typeof validateForm>['parsed']>) => {
    if (!queryPatch) return;
    execute({
      query: { patch_id: queryPatch.patch_id, modality: mode.query },
      target_modality: mode.target,
      ...parsed,
    });
  };

  const openDetails = useCallback((p: PatchSummary, trigger: HTMLElement) => {
    opener.current = trigger;
    setDrawerPatch(p);
  }, []);

  const closeDrawer = useCallback(() => {
    setDrawerPatch(null);
    const el = opener.current;
    if (el) window.setTimeout(() => { if (el.isConnected) el.focus(); }, 0);
  }, []);

  const chooseQuery = useCallback((p: PatchSummary) => {
    setQueryPatch(p);
    setRun({ kind: 'idle' });
  }, []);

  return (
    <main className={s.page} id="main">
      <header className={s.intro}>
        <Eyebrow tone="neutral">Retrieval console</Eyebrow>
        <h1 className={`t-display ${s.title}`}>Query the<br />archive.</h1>
        <p className={`t-body ${s.lede}`}>
          Pick a Sentinel patch, choose how to search, and inspect the evidence behind every match.
          Components that are not built yet say so.
        </p>
      </header>

      <div className={s.layout}>
        <div className={s.browser}>
          <h2 className={`t-mono ${s.colTitle}`}><span>01</span> Query patch{inputMode === 'describe' ? ' (optional)' : inputMode === 'upload' ? ' (not used for uploads)' : ''}</h2>
          <PatchBrowser
            selectedId={queryPatch?.patch_id ?? null}
            onSelect={chooseQuery}
            onDetails={openDetails}
          />
        </div>

        <div className={s.controls}>
          <h2 className={`t-mono ${s.colTitle}`}><span>02</span> Mode &amp; parameters</h2>
          <div className={s.controlStack}>
            <fieldset className={s.switch}>
              <legend className={`t-mono ${s.switchLegend}`}>Input mode</legend>
              <div className={s.switchRow}>
                {([['patch', 'Pick a patch'], ['describe', 'Describe it'], ['upload', 'Upload GeoTIFF']] as const).map(([v, label]) => (
                  <label key={v} className={`${s.switchOpt} ${inputMode === v ? s.switchOn : ''}`}>
                    <input
                      className="sr-only" type="radio" name="input-mode" value={v}
                      checked={inputMode === v} onChange={() => setInputMode(v)}
                    />
                    <span className="t-mono">{label}</span>
                  </label>
                ))}
              </div>
            </fieldset>
            {inputMode === 'upload' ? (
              <UploadPanel running={run.kind === 'loading'} onSearch={executeUpload} />
            ) : inputMode === 'describe' ? (
              <NlqPanel queryPatch={queryPatch} running={run.kind === 'loading'} onSearch={executeNlq} />
            ) : (
              <>
            <ModeSelector modes={modes} value={mode} onChange={setSelectedMode} />
            <SearchForm
              values={form}
              onChange={setForm}
              mode={mode}
              queryPatch={queryPatch}
              running={run.kind === 'loading'}
              onSubmit={onSubmit}
            />
              </>
            )}
          </div>
        </div>

        <div className={s.results}>
          <h2 className={`t-mono ${s.colTitle}`}><span>03</span> Results</h2>
          <ResultsPanel
            state={run}
            onRetry={() => {
              const u = lastUpload.current;
              if (u) executeUpload(u.files, u.target, u.topK);
              else if (lastPlan.current) executeNlq(lastPlan.current);
              else if (lastBody.current) execute(lastBody.current);
            }}
          />
        </div>
      </div>

      <AnimatePresence>
        {drawerPatch && (
          <PatchDrawer
            key={drawerPatch.patch_id}
            patch={drawerPatch}
            isQuery={queryPatch?.patch_id === drawerPatch.patch_id}
            onUseAsQuery={(p) => { chooseQuery(p); closeDrawer(); }}
            onClose={closeDrawer}
          />
        )}
      </AnimatePresence>
    </main>
  );
}


