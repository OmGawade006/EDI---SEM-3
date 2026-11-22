import clsx from 'clsx';
import { CHAPTERS, useScrollStore } from '@/lib/store';
import s from './HudProgress.module.css';

/**
 * Segmented bottom-centre progress bar. Reads store.{hudVisible, chapter, chapterProgress}.
 * Segment i is full when i < chapter, partially filled (chapterProgress) when i === chapter.
 */
export default function HudProgress() {
  const visible = useScrollStore((st) => st.hudVisible);
  const chapter = useScrollStore((st) => st.chapter);
  const progress = useScrollStore((st) => st.chapterProgress);

  return (
    <div className={clsx(s.hud, visible && s.visible)} role="progressbar" aria-label="Pipeline progress"
      aria-valuemin={0} aria-valuemax={CHAPTERS.length}
      aria-valuenow={chapter < 0 ? 0 : chapter + progress} aria-hidden={!visible}>
      <div className={s.label}>
        {chapter >= 0 ? `${String(chapter + 1).padStart(2, '0')} / ${CHAPTERS[chapter]}` : '-- / --'}
      </div>
      <div className={s.track}>
        {CHAPTERS.map((name, i) => {
          const fill = chapter < 0 ? 0 : i < chapter ? 1 : i === chapter ? progress : 0;
          return (
            <div key={name} className={clsx(s.seg, i === chapter && s.active)}>
              <div className={s.fill} style={{ transform: `scaleX(${Math.min(1, Math.max(0, fill))})` }} />
            </div>
          );
        })}
      </div>
    </div>
  );
}