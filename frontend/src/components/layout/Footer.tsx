import s from './Footer.module.css';

export default function Footer() {
  return (
    <footer className={s.footer}>
      <div className={s.row}>
        <p className={s.mono}>Group 09 &middot; SY_D9 &middot; VIT Pune</p>
        <p className={s.mono}>Guide: Prof. Rahul Rathod</p>
      </div>
      <p className={s.cite}>
        Data: BEN-GE-8K, a subset of BEN-GE (Mommert et al., IGARSS 2023), built on BigEarthNet with
        Sentinel-1 and Sentinel-2 imagery. Semantic labels follow the BigEarthNet nomenclature.
      </p>
      <p className={s.mono}>Course project for EDI Semester 3. Not a production system.</p>
    </footer>
  );
}