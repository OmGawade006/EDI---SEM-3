import clsx from 'clsx';
import { formatCoord, MODALITY_COLOR, MODALITY_NAME } from './searchModel';
import type { UploadInfo } from '@/lib/types';
import s from './UploadSummary.module.css';

interface Props { info: UploadInfo; fileNames: string[] }

/** 'Uploaded image' card above upload results: what the server detected and assumed about the GeoTIFF. */
export default function UploadSummary({ info, fileNames }: Props) {
  const shape = info.original_shape.join('×');
  const size = info.cropped ? `${shape} → 120×120 centre crop` : shape;
  const [lat, lon] = info.centre_lat_lon ?? [];
  return (
    <section className={s.card} aria-label="Uploaded image" style={{ '--c': MODALITY_COLOR[info.detected_modality] } as React.CSSProperties}>
      <div className={s.ph} aria-hidden="true"><span className="t-mono">GeoTIFF</span></div>
      <div className={s.body}>
        <h3 className={clsx('t-mono', s.title)}>Uploaded image</h3>
        <p className={clsx('t-mono', s.files)}>{fileNames.join(', ')}</p>
        {info.matched_dataset_patch_id && (
          <p className={clsx('t-mono', s.match)} role="note">
            This upload is identical to dataset patch <b>{info.matched_dataset_patch_id}</b>
          </p>
        )}
        <dl className={s.dl}>
          <div><dt className="t-mono">Detected</dt><dd><i className={s.sw} aria-hidden="true" />{MODALITY_NAME[info.detected_modality]}</dd></div>
          <div><dt className="t-mono">Bands</dt><dd className="t-mono">{info.bands.join(', ')}</dd></div>
          <div><dt className="t-mono">Size</dt><dd className="t-mono">{size}</dd></div>
          {info.pixel_size_m !== null && <div><dt className="t-mono">Pixel size</dt><dd className="t-mono">{info.pixel_size_m} m</dd></div>}
          {info.centre_lat_lon && <div><dt className="t-mono">Centre</dt><dd className="t-mono">{formatCoord(lat as number, lon as number)}</dd></div>}
        </dl>
        {info.assumptions.length > 0 && (
          <div>
            <p className={clsx('t-mono', s.aTitle)}>Assumptions</p>
            <ul className={s.assume}>{info.assumptions.map((a) => <li key={a}>{a}</li>)}</ul>
          </div>
        )}
      </div>
    </section>
  );
}
