import { AnimatePresence } from 'framer-motion';
import { useEffect } from 'react';
import { BrowserRouter, Route, Routes, useLocation } from 'react-router-dom';
import CtaFloating from '@/components/layout/CtaFloating';
import Footer from '@/components/layout/Footer';
import GridOverlay from '@/components/layout/GridOverlay';
import Header from '@/components/layout/Header';
import HudProgress from '@/components/layout/HudProgress';
import PageTransition from '@/components/layout/PageTransition';
import Preloader from '@/components/layout/Preloader';
import { loadMetadata } from '@/lib/useMetadata';
import { LenisProvider } from '@/lib/scroll';
import { useScrollStore } from '@/lib/store';
import Landing from '@/pages/Landing';
import NotFound from '@/pages/NotFound';
import Search from '@/pages/Search';

/** Every page is wrapped by the transition and followed by the shared Footer (pages must not render it). */
const page = (el: React.ReactElement) => (
  <PageTransition>
    {el}
    <Footer />
  </PageTransition>
);

function AnimatedRoutes() {
  const location = useLocation();

  // Leaving the landing page: reset landing-driven chrome state.
  useEffect(() => {
    if (location.pathname !== '/') {
      const st = useScrollStore.getState();
      st.setHudVisible(false);
      st.setChapter(-1, 0);
      st.setSection('hero');
      st.setSceneProgress(0);
    }
  }, [location.pathname]);

  return (
    <AnimatePresence mode="wait" initial={false}>
      <Routes location={location} key={location.pathname}>
        <Route path="/" element={page(<Landing />)} />
        <Route path="/search" element={page(<Search />)} />
        <Route path="*" element={page(<NotFound />)} />
      </Routes>
    </AnimatePresence>
  );
}

export default function App() {
  useEffect(() => { void loadMetadata(); }, []);
  return (
    <BrowserRouter>
      <LenisProvider>
        <GridOverlay />
        <Header />
        <AnimatedRoutes />
        <HudProgress />
        <CtaFloating />
        <Preloader />
      </LenisProvider>
    </BrowserRouter>
  );
}