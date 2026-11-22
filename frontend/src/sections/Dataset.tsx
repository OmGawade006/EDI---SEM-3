import clsx from 'clsx';
import { useRef } from 'react';
import Button from '@/components/ui/Button';
import Counter from '@/components/ui/Counter';
import Eyebrow from '@/components/ui/Eyebrow';
import SplitLines from '@/components/ui/SplitLines';
import StatusBadge from '@/components/ui/StatusBadge';
import { API_BASE } from '@/lib/api';
import { useGSAP } from '@/lib/gsap';
import type { SourceId, SourceStatus } from '@/lib/types';
import { useMetadata } from '@/lib/useMetadata';
import { KEY } from '@/three/keyframes';
import Reveal from './Reveal';
import { sceneTrigger } from './sceneScroll';
import s from './Dataset.module.css';

const SOURCE_NAME: Record<SourceId, string> = {
  sentinel1: 'Sentinel-1 SAR',
  sentinel2: 'Sentinel-2 optical',
  bigearthnet_labels: 'BigEarthNet labels',
  worldcover: 'ESA WorldCover',
  dem: 'Elevation model (DEM)',
  era5: 'ERA5 reanalysis',
};

/**
 * Shown only while the backend is unreachable, clearly labelled as a static copy. These are the two
 * findings of the project's dataset audit (SPEC section 1); live statuses replace them when available.
 */
const AUDIT_COPY: SourceStatus[] = [
  { id: 'worldcover', status: 'quarantined', note: 'Misaligned with Sentinel-2 footprints (median centre offset 1.47 km). Not used as ground truth.' },
  { id: 'dem', status: 'excluded', note: 'Misaligned in a prior audit. Excluded.' },
];

const COUNTERS: { to: number; decimals?: number; label: string; sub: string; tone?: 'sar' | 'optical' }[] = [
  { to: 8000, label: 'Patch pairs', sub: 'Sentinel-1 and Sentinel-2, matched one to one' },
  { to: 2, label: 'SAR bands', sub: 'VV and VH polarisations', tone: 'sar' },
  { to: 12, label: 'Optical bands', sub: 'Ten used by preprocessing; no B10', tone: 'optical' },
  { to: 1.2, decimals: 1, label: 'Kilometre patches', sub: '120 × 120 pixels at 10 m' },
  { to: 19, label: 'Label classes', sub: 'BigEarthNet 19-class nomenclature' },
];

function pad2(n: number) { return String(n).padStart(2, '0'); }

export default function Dataset() {
  const root = useRef<HTMLElement | null>(null);
  const meta = useMetadata();

  useGSAP(() => {
    if (!root.current) return;
    sceneTrigger({ trigger: root.current, start: 'top 50%', end: 'bottom 50%', section: 'dataset', from: KEY.dataA, to: KEY.dataB });
  }, { scope: root });

  const issues = meta.data?.known_issues ?? [];
  const sources = meta.data?.sources ?? null;

  return (
    <section ref={root} id="dataset" className={s.dataset} aria-label="Dataset">
      <div className={clsx('grid', s.head)}>
        <Eyebrow className={s.eyebrow}>Dataset</Eyebrow>
        <SplitLines
          as="h2"
          className={clsx('t-display', s.title)}
          text={'Audited\nbefore it is used.'}
          stagger={0.12}
        />
        <p className={clsx('t-body', s.lede)}>
          BEN-GE-8K pairs Sentinel-1 radar with Sentinel-2 optical patches over the same ground. Every
          source below carries the status our audit gave it, including the ones we do not trust.
        </p>
      </div>

      <div className={s.counters}>
        {COUNTERS.map((c, i) => (
          <Reveal key={c.label} className={s.counter} delay={i * 0.06}>
            <span className={clsx(s.num, c.tone && s[c.tone])}>
              <Counter to={c.to} decimals={c.decimals ?? 0} />
            </span>
            <span className={clsx('t-mono', s.cLabel)}>{c.label}</span>
            <span className={s.cSub}>{c.sub}</span>
          </Reveal>
        ))}
      </div>

      <div className={clsx('grid', s.honesty)}>
        <div className={s.issuesCol}>
          <div className={s.colHead}>
            <h3 className={s.colTitle}>Known issues</h3>
            <span className={clsx('t-mono', s.count)}>{meta.data ? `${pad2(issues.length)} reported` : 'live'}</span>
          </div>
          {meta.data ? (
            issues.length ? (
              <ol className={s.issues}>
                {issues.map((k, i) => (
                  <Reveal as="li" key={k.id} className={s.issue}>
                    <span className={clsx('t-mono', s.issueNo)}>{pad2(i + 1)}</span>
                    <div>
                      <h4 className={s.issueTitle}>{k.title}</h4>
                      <p className={clsx('t-body', s.issueDetail)}>{k.detail}</p>
                    </div>
                  </Reveal>
                ))}
              </ol>
            ) : (
              <div className={s.state}><p>The API reports no known issues.</p></div>
            )
          ) : meta.loading || (!meta.error && !meta.offline) ? (
            <div aria-busy="true" aria-label="Loading known issues">
              {[0, 1, 2].map((n) => (
                <div key={n} className={s.skeleton}><span className={s.bar} /><span className={s.bar} /></div>
              ))}
            </div>
          ) : (
            <div className={s.state}>
              <p className={clsx('t-mono', s.stateTitle)}>{meta.offline ? 'Backend offline' : 'Could not load issues'}</p>
              <p>
                Known issues are read live from <span className="t-mono">{API_BASE}/metadata</span>.
                {meta.offline ? ' Start the backend to see them.' : ' The API answered with an error.'}
              </p>
              <Button size="sm" onClick={meta.refetch}>Retry</Button>
            </div>
          )}
        </div>

        <div className={s.sourcesCol}>
          <div className={s.colHead}>
            <h3 className={s.colTitle}>Source status</h3>
            <span className={clsx('t-mono', s.count)}>{sources ? 'live' : meta.offline ? 'static copy' : 'live'}</span>
          </div>
          {sources || meta.offline || meta.error ? (
            <ul className={s.sources}>
              {(sources ?? AUDIT_COPY).map((src) => (
                <Reveal as="li" key={src.id} className={s.source}>
                  <span className={s.srcName}>{SOURCE_NAME[src.id] ?? src.id}</span>
                  <StatusBadge status={src.status} />
                  <p className={s.srcNote}>{src.note}</p>
                </Reveal>
              ))}
              {!sources && <li className={clsx('t-mono', s.staticTag)}>Last audit, static copy. Live status needs the backend.</li>}
            </ul>
          ) : (
            <div aria-busy="true" aria-label="Loading source status">
              {[0, 1, 2].map((n) => (
                <div key={n} className={s.skeleton}><span className={s.bar} /><span className={s.bar} /></div>
              ))}
            </div>
          )}
        </div>
      </div>
    </section>
  );
}
