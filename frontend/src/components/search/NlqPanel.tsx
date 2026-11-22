import clsx from 'clsx';
import { useEffect, useId, useRef, useState } from 'react';
import Button from '@/components/ui/Button';
import { ApiError, nlqParse } from '@/lib/api';
import type { NlqParseResponse, NlqPlan, PatchSummary } from '@/lib/types';
import PlanChips from './PlanChips';
import s from './NlqPanel.module.css';

const EXAMPLES = [
  'Coniferous forest in Finland in summer',
  'Radar images of lakes and rivers in winter, top 5',
  'Farmland in Portugal, no urban areas',
];
const MAX_LEN = 300;

interface Props {
  /** Patch selected in 'Pick a patch' mode: the description then refines the image search. */
  queryPatch: PatchSummary | null;
  running: boolean;
  onSearch: (plan: NlqPlan) => void;
}

/** 'Describe it' input: text -> POST /nlq/parse -> editable chips -> Search with the edited plan. */
export default function NlqPanel({ queryPatch, running, onSearch }: Props) {
  const [text, setText] = useState('');
  const [parsing, setParsing] = useState(false);
  const [parsed, setParsed] = useState<NlqParseResponse | null>(null);
  const [plan, setPlan] = useState<NlqPlan | null>(null);
  const [error, setError] = useState<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const textId = useId();
  const errId = useId();

  useEffect(() => () => abortRef.current?.abort(), []);

  const interpret = (value: string) => {
    const t = value.trim();
    if (!t) { setError('Describe what you are looking for first.'); return; }
    abortRef.current?.abort();
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    setParsing(true);
    setError(null);
    nlqParse(t.slice(0, MAX_LEN), ctrl.signal)
      .then((r) => { const { fallback_reason: _fr, ...p } = r; setParsed(r); setPlan(p); setParsing(false); })
      .catch((e: unknown) => {
        if (e instanceof DOMException && e.name === 'AbortError') return;
        setParsing(false);
        setError(e instanceof ApiError
          ? (e.code === 'NETWORK' ? e.message : `${e.code}: ${e.message}`)
          : String(e));
      });
  };

  const pickExample = (ex: string) => { setText(ex); interpret(ex); };

  const searchPlan: NlqPlan | null = plan
    ? { ...plan, similar_to_patch_id: queryPatch?.patch_id ?? null }
    : null;
  const hasConstraint = !!plan && (
    plan.include_classes.length > 0 || plan.exclude_classes.length > 0 || plan.season.length > 0 ||
    plan.region !== null || queryPatch !== null
  );
  const unmatched = plan?.unmatched_terms ?? [];

  return (
    <div className={s.panel}>
      <div className={s.field}>
        <label htmlFor={textId} className={clsx('t-mono', s.label)}>
          {queryPatch ? 'Refine the image search' : 'Describe the scene'}
        </label>
        {queryPatch && (
          <p className={clsx('t-mono', s.refine)}>
            Filters apply to similarity search around <span className={s.pid}>{queryPatch.patch_id}</span>.
          </p>
        )}
        <textarea
          id={textId} className={s.textarea} rows={3} maxLength={MAX_LEN} value={text}
          placeholder={queryPatch ? 'e.g. only summer, exclude urban' : 'e.g. coniferous forest in Finland in summer'}
          aria-invalid={error ? true : undefined} aria-describedby={error ? errId : undefined}
          onChange={(e) => setText(e.target.value)}
          onKeyDown={(e) => { if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) { e.preventDefault(); interpret(text); } }}
        />
        {error && <p id={errId} role="alert" className={s.error}>{error}</p>}

        <div className={s.examples} role="group" aria-label="Example prompts">
          {EXAMPLES.map((ex) => (
            <button key={ex} type="button" className={clsx('t-mono', s.example)} onClick={() => pickExample(ex)} disabled={parsing}>
              {ex}
            </button>
          ))}
        </div>

        <Button variant="outline" onClick={() => interpret(text)} disabled={parsing || text.trim().length === 0}>
          {parsing ? 'Interpreting…' : 'Interpret'}
        </Button>
      </div>

      {plan && parsed && (
        <section className={s.plan} aria-label="Interpreted query">
          <header className={s.planHead}>
            <h3 className={clsx('t-mono', s.planTitle)}>Interpreted as</h3>
            <span
              className={clsx('t-mono', s.badge, plan.parser === 'llm' ? s.badgeLlm : s.badgeKw)}
              tabIndex={parsed.fallback_reason ? 0 : undefined}
              title={parsed.fallback_reason ?? undefined}
              aria-label={parsed.fallback_reason
                ? `Parsed offline (keyword). Fallback reason: ${parsed.fallback_reason}`
                : undefined}
            >
              {plan.parser === 'llm' ? 'Parsed by Claude' : 'Parsed offline (keyword)'}
            </span>
          </header>
          {plan.parser === 'keyword' && parsed.fallback_reason && (
            <p className={clsx('t-mono', s.reason)}>Fallback: {parsed.fallback_reason}</p>
          )}
          {plan.summary && <p className={s.summary}>{plan.summary}</p>}

          <PlanChips plan={plan} onChange={setPlan} disabled={running} />

          {unmatched.length > 0 && (
            <p className={clsx('t-mono', s.unmatched)}>Not understood: {unmatched.join(', ')}</p>
          )}

          <div className={s.go}>
            <Button
              variant="solid" arrow disabled={running || !hasConstraint}
              onClick={() => { if (searchPlan) onSearch(searchPlan); }}
            >
              {running ? 'Searching…' : 'Search'}
            </Button>
            {!hasConstraint && (
              <p className={clsx('t-mono', s.note)}>Add at least one class, season or region to search.</p>
            )}
            <p className={clsx('t-mono', s.note)}>
              {queryPatch
                ? 'Runs image similarity from the selected patch with these filters.'
                : 'Ranks patches by the model-predicted probability of each class.'}
            </p>
          </div>
        </section>
      )}
    </div>
  );
}
