import { Link, useLocation } from 'react-router-dom';
import Button from '@/components/ui/Button';
import { scrollTo } from '@/lib/scroll';
import s from './Header.module.css';

const LINKS = [
  { label: 'Pipeline', hash: '#pipeline' },
  { label: 'Dataset', hash: '#dataset' },
  { label: 'Evaluation', hash: '#evaluation' },
] as const;

export default function Header() {
  const { pathname } = useLocation();
  const onLanding = pathname === '/';

  return (
    <header className={s.header}>
      <Link to="/" className={s.wordmark} aria-label="XMR/09 home">XMR/09</Link>
      <nav className={s.nav} aria-label="Primary">
        {LINKS.map((l) =>
          onLanding ? (
            <a
              key={l.hash} href={l.hash} className={s.link}
              onClick={(e) => { e.preventDefault(); scrollTo(l.hash); }}
            >
              {l.label}
            </a>
          ) : (
            <Link key={l.hash} to={`/${l.hash}`} className={s.link}>{l.label}</Link>
          ),
        )}
        <Link to="/search" className={s.link} aria-current={pathname === '/search' ? 'page' : undefined}>Console</Link>
      </nav>
      <Button to="/search" size="sm" className={s.cta}>Open console</Button>
    </header>
  );
}