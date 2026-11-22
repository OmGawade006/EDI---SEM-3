# Frontend conventions (read before writing sections or console components)

Import alias: `@/` -> `src/`. Import GSAP only from `@/lib/gsap` (ScrollTrigger + useGSAP registered once).

## Tokens
All design values are CSS custom properties in `src/styles/tokens.css`. Use `var(--optical)` / `var(--sar)` for
modality colour (the only colours). Status colours (`--status-*`) are used ONLY inside `StatusBadge`.
Global text classes: `.t-display`, `.t-h2`, `.t-body`, `.t-mono`, `.t-muted`; `.grid` is the 12-col layout row.
Type: `--font-sans`, `--font-mono`. Use CSS modules (`X.module.css`) per component; no Tailwind.

## Page / section contract
- App renders Header, GridOverlay, HudProgress, CtaFloating, Preloader and the Footer (inside each page's
  transition). Pages must NOT render a Footer or the 3D canvas's chrome.
- Landing section ids (header links scroll to them): `id="pipeline"`, `id="dataset"`, `id="evaluation"`.

## SplitLines (line/word reveal, own implementation, no SplitText)
`<SplitLines as="h2" className="t-h2" text={'One Earth.\nTwo senses.'} />` - text is a plain string (`\n` = forced break).
Props: `mode` 'lines'|'words', `trigger` 'scroll' (default, once) | 'scrub' | 'mount' | 'intro' (waits for
`store.introDone`; use for the hero), `start`, `end`, `stagger`, `duration`, `delay`. Re-splits on width change.

## Counter
`<Counter to={8000} />` counts up once on scroll. Props: `from`, `decimals`, `duration`, `prefix`, `suffix`, `pad`,
`locale` (null = no separators). Reduced motion renders the final value.

## GSAP scoping
Always `useGSAP(() => {...}, { scope: ref, dependencies: [...] })`; create ScrollTriggers inside it so they are
reverted on unmount. Query children with `gsap.utils.selector`/scoped strings. Never create ScrollTriggers in bare
`useEffect`. For pinned sections prefer `pin: true` with `anticipatePin: 1`. Lenis is already synced to ScrollTrigger.

## Reduced motion
`import { prefersReducedMotion, useReducedMotion } from '@/lib/reducedMotion'`. Use `prefersReducedMotion()` inside
GSAP callbacks (jump scrubs to end states, skip pin-scrub tweens) and `useReducedMotion()` in render logic.

## Scroll helpers
`useLenis()` returns the Lenis instance (or null); `scrollTo(target, { offset, duration, immediate })` works with
numbers, selectors or elements. Route changes call `lenis.scrollTo(0)` automatically and refresh ScrollTrigger.

## Store (`useScrollStore` from `@/lib/store`)
`{ chapter, chapterProgress, sceneProgress, section, hudVisible, introDone }` plus setters
(`setChapter(chapter, progress)`, `setSceneProgress`, `setSection`, `setHudVisible`, `setIntroDone`).
Write from ScrollTrigger callbacks via `useScrollStore.getState().setX(...)` (no re-render of the writer).
Read in React with selectors, and in R3F frames with `useScrollStore.getState()`.
- `section`: one of `hero | problem | pipeline | dataset | evaluation | cta`. CtaFloating hides when `cta`.
- `sceneProgress`: 0..1 over the whole landing page (for the 3D scene).

## HUD contract
`CHAPTERS = ['QUERY','EMBED','RETRIEVE','VERIFY','EXPLAIN','RANK']` is exported from the store.
The Pipeline section must, in its pinned ScrollTrigger `onUpdate`, call
`setChapter(i, p)` with `i` in 0..5 and `p` in 0..1 within that chapter, and set `setHudVisible(true)` in
`onEnter/onEnterBack`, `setHudVisible(false)` and `setChapter(-1, 0)` in `onLeave/onLeaveBack`.
Segments before `i` render full, segment `i` renders `p`.

## API client (`@/lib/api`, types in `@/lib/types`)
`getHealth, getMetadata, listPatches(params), getPatch(id), previewUrl(id, modality, variant, size)` (URL string
for `<img src>`), `search(body)`. All throw `ApiError { code, status, detail }`; `code === 'NETWORK'` means the backend
is unreachable (show the offline banner with `API_BASE`). A 503 `INDEX_NOT_BUILT` error exposes `err.trace`
(`Trace | null`) for the trace panel. Pass an `AbortSignal` as the last argument; aborts rethrow `AbortError`.
`useMetadata()` (`@/lib/useMetadata`) returns `{ data, error, loading, offline, refetch }`, cached module-wide.

## StatusBadge
`<StatusBadge status="not_built" />` accepts component statuses (available, not_built, quarantined, excluded) and
source statuses (trusted, unvalidated, ...). Optional `label`.

## Framer Motion
Route transitions live in `PageTransition`. Console micro-interactions use `motion.*` / `AnimatePresence` directly
(import from `framer-motion`); respect `useReducedMotion()` from `@/lib/reducedMotion`. Do not mix GSAP and Framer on
the same element/property.