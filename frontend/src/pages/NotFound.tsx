import Button from '@/components/ui/Button';
import Eyebrow from '@/components/ui/Eyebrow';

export default function NotFound() {
  return (
    <main style={{ minHeight: '80vh', display: 'grid', alignContent: 'center', gap: 24, padding: '120px var(--margin)' }}>
      <Eyebrow>Error 404</Eyebrow>
      <h1 className="t-display">No such<br />coordinates.</h1>
      <p className="t-body">This route is not part of the archive.</p>
      <div><Button to="/" arrow>Back to start</Button></div>
    </main>
  );
}