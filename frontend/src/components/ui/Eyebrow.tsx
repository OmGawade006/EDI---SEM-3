import clsx from 'clsx';
import type { ElementType, ReactNode } from 'react';
import s from './Eyebrow.module.css';

interface Props {
  children: ReactNode;
  /** Colour: modality colour or neutral white. */
  tone?: 'optical' | 'sar' | 'neutral';
  as?: ElementType;
  className?: string;
}

export default function Eyebrow({ children, tone = 'neutral', as: Tag = 'p', className }: Props) {
  return <Tag className={clsx(s.eyebrow, s[tone], className)}>{children}</Tag>;
}