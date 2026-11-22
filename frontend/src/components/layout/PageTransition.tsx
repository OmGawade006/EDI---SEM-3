import { motion, type Variants } from 'framer-motion';
import type { ReactNode } from 'react';
import { useReducedMotion } from '@/lib/reducedMotion';
import s from './PageTransition.module.css';

const EASE = [0.76, 0, 0.24, 1] as const;

const curtain: Variants = {
  enter: { scaleY: 0, transformOrigin: 'top', transition: { duration: 0.7, ease: EASE, delay: 0.05 } },
  exit: { scaleY: 1, transformOrigin: 'bottom', transition: { duration: 0.6, ease: EASE } },
};
const page: Variants = {
  enter: { opacity: 1, y: 0, transition: { duration: 0.6, ease: EASE, delay: 0.25 } },
  exit: { opacity: 0, y: -24, transition: { duration: 0.4, ease: EASE } },
};

/** Wrap each route element. Must be a direct child of <AnimatePresence mode="wait"> with a keyed parent. */
export default function PageTransition({ children }: { children: ReactNode }) {
  const reduced = useReducedMotion();
  if (reduced) {
    return (
      <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} transition={{ duration: 0.01 }}>
        {children}
      </motion.div>
    );
  }
  return (
    <>
      <motion.div className={s.curtain} variants={curtain} initial="exit" animate="enter" exit="exit" aria-hidden="true" />
      <motion.div variants={page} initial={{ opacity: 0, y: 24 }} animate="enter" exit="exit">
        {children}
      </motion.div>
    </>
  );
}