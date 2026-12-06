"""Synthetic artifact store and bundle mirroring the frozen layout. No real data or paths."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

N = 10000
DATES = [f'2000-01-{d:02d}' for d in range(1, 32)] + [f'2000-02-{d:02d}' for d in range(1, 29)]


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _paths(cid, h, i, extreme=False):
    # Compressible but path-distinct synthetic values; identity encoded in the level.
    k = {'A': 1, 'B101': 2, 'C101': 3, 'B202': 4, 'C202': 5}[cid]
    base = (np.arange(N, dtype=np.float64)[:, None] - N / 2) * 1e-6 + 1e-4 * (k + i)
    daily = np.tile(base, (1, h))
    if extreme:
        daily[0, 0] = 5.0; daily[1, -1] = -4.0   # must be preserved, never clipped
    return daily


def build(tmp, horizon=5, origins=4, window=2, extreme=False, candidates=('A', 'B101', 'C101', 'B202', 'C202')):
    store = Path(tmp) / 'store'; bundle = Path(tmp) / 'bundle'
    for d in ('manifests', 'restricted'):
        (bundle / d).mkdir(parents=True)
    realized = {i: 0.001 * (i + 1) for i in range(origins)}
    abc = []
    for cid in candidates:
        model = cid[0]; seed = None if cid == 'A' else int(cid[1:])
        for i in range(origins):
            daily = _paths(cid, horizon, i, extreme)
            if model == 'A':
                arr = 100.0 * np.exp(np.column_stack((np.zeros(N), np.cumsum(daily, axis=1))))
                ident = {'fit_sha256': 'a' * 64}; rep = 'prices'
            else:
                arr = daily; ident = {'checkpoint_sha256': model.lower() * 64, 'seed': seed}; rep = 'decimal_log_returns'
            rel = f'{cid}/h{horizon}/origin_{i:03d}.npz'
            p = store / rel; p.parent.mkdir(parents=True, exist_ok=True)
            meta = {'model': model, 'identity': ident, 'horizon': horizon, 'origin_index': i, 'origin_date': DATES[i],
                    'target_start_date': DATES[i + 1], 'target_end_date': DATES[i + horizon], 'paths_count': N,
                    'representation': rep, 'return_units': 'decimal log return', 'realized': realized[i],
                    'conditional_mean': 0.0, 'conditional_std': 0.01, 'nu': 8.0}
            np.savez_compressed(p, paths=arr, metadata=np.array(json.dumps(meta)))
            abc.append({'candidate_id': cid, 'model': model, 'seed': '' if seed is None else seed, 'learning_rate': '',
                        'model_sha256': '', 'horizon': horizon, 'origin_index': i, 'origin_date': DATES[i],
                        'information_cutoff_date': DATES[i], 'target_start_date': DATES[i + 1],
                        'target_end_date': DATES[i + horizon], 'representation': rep, 'paths_count': N,
                        'array_shape': f'{arr.shape[0]}x{arr.shape[1]}', 'store_relpath': rel,
                        'bytes': p.stat().st_size, 'sha256': _sha(p)})
    s_rows = []
    for s in (101, 202):
        if f'B{s}' not in candidates:
            continue
        for i in range(window, origins):
            pick = 'ABC'[(i + s) % 3]; cid = 'A' if pick == 'A' else f'{pick}{s}'
            ref = next(r for r in abc if r['candidate_id'] == cid and r['origin_index'] == i)
            s_rows.append({'selector_id': f'S{s}', 'selector_seed': s, 'candidate_set': f'A|B{s}|C{s}', 'horizon': horizon,
                           'origin_index': i, 'origin_date': DATES[i], 'information_cutoff_date': DATES[i],
                           'target_start_date': DATES[i + 1], 'target_end_date': DATES[i + horizon],
                           'score_window_first_target_date': DATES[i - window + 1], 'score_window_last_target_date': DATES[i],
                           'score_window_length': window, 'selected_model': pick, 'selected_candidate_id': cid,
                           'store_relpath': ref['store_relpath'], 'bytes': ref['bytes'], 'sha256': ref['sha256']})
    meta_rows = [{'origin_index': i, 'origin_date': DATES[i], 'information_cutoff_date': DATES[i],
                  'trailing_vol_window_first_date': DATES[0], 'trailing_vol_window_last_date': DATES[i],
                  'trailing_vol_20d': repr(0.01 + 0.001 * i), 'origin_adjusted_close': repr(2000.0 + i),
                  'realized_h1': '', 'realized_h5': '', 'realized_h30': ''} for i in range(origins)]
    for r in meta_rows:
        r[f'realized_h{horizon}'] = repr(realized[r['origin_index']])
    for name, rows in (('manifests/abc_forecast_manifest.csv', abc), ('manifests/s_forecast_references.csv', s_rows),
                       ('restricted/origin_metadata.csv', meta_rows)):
        with open(bundle / name, 'w', encoding='utf-8', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    return store, bundle, abc, s_rows
