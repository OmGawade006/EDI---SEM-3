import clsx from 'clsx';
import type { ButtonHTMLAttributes, ReactNode } from 'react';
import { Link } from 'react-router-dom';
import ArrowBox from './ArrowBox';
import s from './Button.module.css';

interface CommonProps {
  children: ReactNode;
  variant?: 'outline' | 'solid';
  /** Show the trailing square arrow box. */
  arrow?: boolean;
  size?: 'sm' | 'md';
  className?: string;
}
type LinkProps = CommonProps & { to: string; onClick?: () => void };
type NativeProps = CommonProps & { to?: undefined } & ButtonHTMLAttributes<HTMLButtonElement>;

export default function Button(props: LinkProps | NativeProps) {
  const { children, variant = 'outline', arrow = false, size = 'md', className } = props;
  const cls = clsx(s.btn, s[variant], s[size], className);
  const inner = (
    <>
      <span className={s.label}>{children}</span>
      {arrow && <ArrowBox />}
    </>
  );
  if (props.to !== undefined) {
    return <Link to={props.to} className={cls} onClick={props.onClick}>{inner}</Link>;
  }
  const { variant: _v, arrow: _a, size: _s, className: _c, children: _ch, to: _t, ...rest } = props;
  void _v; void _a; void _s; void _c; void _ch; void _t;
  return <button type="button" className={cls} {...rest}>{inner}</button>;
}