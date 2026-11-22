import clsx from 'clsx';
import { Link, useLocation } from 'react-router-dom';
import ArrowBox from '@/components/ui/ArrowBox';
import { useScrollStore } from '@/lib/store';
import s from './CtaFloating.module.css';

/** Fixed bottom-right "Query the archive" link. Hidden on /search and over the landing CTA section. */
export default function CtaFloating() {
  const { pathname } = useLocation();
  const section = useScrollStore((st) => st.section);
  const introDone = useScrollStore((st) => st.introDone);
  const hidden = pathname !== '/' || section === 'cta' || !introDone;

  return (
    <Link to="/search" className={clsx(s.cta, hidden && s.hidden)} tabIndex={hidden ? -1 : 0} aria-hidden={hidden}>
      <span className={s.text}>Query the archive</span>
      <ArrowBox />
    </Link>
  );
}