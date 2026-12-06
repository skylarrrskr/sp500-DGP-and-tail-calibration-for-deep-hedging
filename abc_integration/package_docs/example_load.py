"""Minimal loader for ABCS_Tail_Calibration_20261205 (NumPy only; no pickle; no research code).

Run from anywhere:
    python example_load.py                       # uses the package files only
    python example_load.py --store <daily-path store root>   # also opens one original daily artifact

The three arrays required by the tail-calibration interface are:
    simulated  [origin, path] = simulated_returns_30d
    realized   [origin]       = realized_returns_30d      (ex post; available only after target_end_dates)
    volatility [origin]       = historical_volatility_20d (available at the origin)
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

PKG = Path(__file__).resolve().parent
DATASETS = {'common': '01_common_origins_188', 'full': '02_full_abc_origins_208'}


def load_model(model_id, dataset='common'):
    """model_id: 'A', 'B101'..'B303', 'C101'..'C303' (both datasets) or 'S101'..'S303' (common only)."""
    with np.load(PKG / DATASETS[dataset] / f'{model_id}.npz', allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
    data['metadata'] = json.loads(str(data['metadata']))
    return data


def calibration_arrays(data):
    return data['simulated_returns_30d'], data['realized_returns_30d'], data['historical_volatility_20d']


def read_table(relative_path):
    with open(PKG / relative_path, encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def baseline_statistics(model_id, origin_indices):
    rows = {int(r['origin_index']): r for r in read_table('03_baseline_metrics/baseline_statistics_30d.csv') if r['model_id'] == model_id}
    return [rows[int(i)] for i in origin_indices]


def load_daily_artifact(store_root, relative_path, expected_sha256):
    """Open one original daily forecast artifact after verifying its SHA-256."""
    path = Path(store_root) / Path(*relative_path.split('/'))
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    if h.hexdigest() != expected_sha256:
        raise ValueError('artifact SHA-256 mismatch')
    with np.load(path, allow_pickle=False) as z:
        return z['paths'], json.loads(str(z['metadata']))


def cumulative_from_artifact(paths, metadata):
    """Original scoring convention: A prices -> log(P[h]/P[0]); B/C daily log returns -> sum."""
    if metadata['representation'] == 'prices':
        return np.log(paths[:, -1] / paths[:, 0])
    return paths.sum(axis=1)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--store', type=Path); a = ap.parse_args()
    # 1-4. One model and seed; the three calibration arrays; dates in the same row order.
    c = load_model('C101')
    simulated, realized, volatility = calibration_arrays(c)
    assert simulated.shape == (188, 10000) and realized.shape == volatility.shape == (188,)
    assert np.isfinite(simulated).all() and np.all(volatility > 0)
    origin, cutoff, start, end = c['origin_dates'], c['information_cutoff_dates'], c['target_start_dates'], c['target_end_dates']
    assert np.all(origin == cutoff) and np.all(start > origin) and np.all(end >= start) and np.all(origin[1:] > origin[:-1])
    print('C101 common:', simulated.shape, origin[0], '->', origin[-1], '| last target end', end[-1])
    # 5. Same origins, realized returns and volatility for every method in the common dataset.
    for m in ('A', 'B101', 'S101'):
        d = load_model(m)
        assert np.array_equal(d['origin_dates'], origin) and np.array_equal(d['realized_returns_30d'], realized)
        assert np.array_equal(d['historical_volatility_20d'], volatility)
    # 6. Baseline (pre-calibration) statistics for the same rows.
    stats = baseline_statistics('C101', c['origin_index'])
    assert float(stats[0]['q05']) == float(np.quantile(simulated[0], 0.05))   # quantiles reproduce exactly
    # Means/standard deviations can differ in the last bits across NumPy versions (summation order).
    assert np.isclose(float(stats[0]['sim_std_ddof0']), simulated[0].std(), rtol=1e-12, atol=0)
    # 7. Model S: selected generator per origin; rows equal the selected candidate's forecast.
    s = load_model('S101')
    counts = {k: int(np.sum(s['selected_candidate_identity'] == k)) for k in np.unique(s['selected_candidate_identity'])}
    print('S101 selected candidates:', counts)
    j = int(np.argmax(s['selected_model'] == 'C'))
    assert np.array_equal(s['simulated_returns_30d'][j], c['simulated_returns_30d'][j])
    market = {int(r['origin_index']): r for r in read_table('04_market_information/market_information.csv')}
    assert float(market[int(c['origin_index'][0])]['trailing_vol_20d_ddof0']) == volatility[0]
    # 8. The original daily forecast artifact behind one S row (requires the private daily-path store).
    if a.store is not None:
        paths, meta = load_daily_artifact(a.store, str(s['source_artifact'][0]), str(s['source_artifact_sha256'][0]))
        assert np.array_equal(cumulative_from_artifact(paths, meta), s['simulated_returns_30d'][0])
        print('daily artifact', s['source_artifact'][0], paths.shape, meta['representation'])
    print('OK')


if __name__ == '__main__':
    main()
