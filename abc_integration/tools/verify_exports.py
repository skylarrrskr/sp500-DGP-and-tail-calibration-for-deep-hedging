"""Formal local verification of the Leyan-compatible exports (development-validation artifacts only).

Research-side, guarded, in-memory: nothing but the summary JSON is written.

    python -m dgp_extension.v2.isolation_guard --audit-log <new log> -- \
        abc_integration.tools.verify_exports --bundle <private bundle> --summary <new json>
"""
from dgp_extension.v2 import isolation_guard as guard
guard.install()

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from dgp_extension.scores import crps
from abc_integration import calibration_export as ce
from abc_integration.forecast_loader import load_saved_forecast
from abc_integration.manifests import (ABC_CANDIDATES, EXPECTED_ABC_PER_CANDIDATE, EXPECTED_S_PER_SEED, HORIZONS,
                                       SELECTOR_SEEDS, load_abc_manifest, load_bundle_manifest, read_csv, resolve)

STORE = guard.ROOT / 'dgp_extension' / 'results' / 'v2'


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def leyan_contract(simulated, realized, volatility):
    """Mirror of the leyan branch's input checks (_forecast_inputs/_realized_matrix); not its code."""
    assert simulated.ndim == 2 and simulated.shape[0] > 0 and simulated.shape[1] >= 2
    assert volatility.shape == (simulated.shape[0],) and realized.shape == (simulated.shape[0],)
    assert np.isfinite(simulated).all() and np.isfinite(volatility).all() and np.isfinite(realized).all()
    assert np.all(volatility >= 0)


def describe(x):
    return {'shape': list(x.simulated.shape), 'origins': len(x.origin_index), 'first_origin': x.origin_dates[0],
            'last_origin': x.origin_dates[-1], 'last_target_end': x.target_end_dates[-1], 'paths_per_origin': x.paths_per_origin,
            'path_subset': x.path_subset, 'digest_simulated': digest(x.simulated), 'digest_realized': digest(x.realized),
            'digest_trailing_vol_20d': digest(x.trailing_vol_20d), 'digest_origin_index': digest(x.origin_index),
            'source_candidates': sorted(set(x.source_candidate_ids))}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--bundle', type=Path, required=True); ap.add_argument('--summary', type=Path, required=True)
    a = ap.parse_args(); t0 = time.perf_counter(); bundle = a.bundle
    if a.summary.exists():
        raise FileExistsError(a.summary)
    bm = load_bundle_manifest(bundle)
    for f in bm['files']:
        assert sha(bundle / f['path']) == f['sha256'], f['path']
    assert bm['simulation_paths_copied'] is False
    out = {'bundle_files_verified': len(bm['files'])}
    scores = {}
    for p in (bundle / 'restricted/abc_scores').glob('*.csv'):
        name = p.name.replace('_per_origin_scores.csv', '')
        cid = 'A' if name == 'A' else name[0] + name.split('seed')[1]
        scores[cid] = {(int(r['horizon']), int(r['origin_index'])): float(r['crps']) for r in read_csv(p)}
    paired = {(int(r['seed']), int(r['horizon']), int(r['origin_index'])): float(r['S'])
              for r in read_csv(bundle / 'restricted/selector_results/paired_comparisons.csv')}
    abc30 = {}; methods = {}
    for cid in ABC_CANDIDATES:
        x = ce.abc_inputs(STORE, bundle, cid, 30, 'all')
        assert x.simulated.shape == (EXPECTED_ABC_PER_CANDIDATE[30], 10000) and x.path_subset == 'all_saved_paths'
        assert list(x.origin_index) == list(range(208))
        diff = max(abs(crps(x.simulated[j], x.realized[j]) - scores[cid][30, int(i)]) for j, i in enumerate(x.origin_index))
        assert diff <= 1e-14
        assert np.all(x.trailing_vol_20d > 0)
        leyan_contract(*x.leyan_arrays())
        c = ce.abc_inputs(STORE, bundle, cid, 30, 'selector_common')
        assert list(c.origin_index) == list(range(20, 208)) and np.array_equal(c.simulated, x.simulated[20:])
        assert np.array_equal(c.realized, x.realized[20:]) and np.array_equal(c.trailing_vol_20d, x.trailing_vol_20d[20:])
        abc30[cid] = x
        methods[f'{cid}_h30_all'] = dict(describe(x), max_abs_crps_diff_vs_frozen=diff)
        methods[f'{cid}_h30_selector_common'] = describe(c)
        print('verified export', cid, flush=True)
    dates_common = abc30['A'].origin_dates[20:]
    for s in SELECTOR_SEEDS:
        for h in HORIZONS:
            y = ce.s_inputs(STORE, bundle, s, h)
            assert y.simulated.shape == (EXPECTED_S_PER_SEED[h], 10000)
            assert list(y.origin_index) == list(range(20, 237 - h + 1))
            assert set(y.source_candidate_ids) <= {'A', f'B{s}', f'C{s}'}
            diff = max(abs(crps(y.simulated[j], y.realized[j]) - paired[s, h, int(i)]) for j, i in enumerate(y.origin_index))
            assert diff <= 1e-14
            leyan_contract(*y.leyan_arrays())
            if h == 30:
                assert y.origin_dates == dates_common
                for j, i in enumerate(y.origin_index):
                    assert np.array_equal(y.simulated[j], abc30[y.source_candidate_ids[j]].simulated[int(i)])
                assert np.array_equal(y.realized, abc30['A'].realized[20:]) and np.array_equal(y.trailing_vol_20d, abc30['A'].trailing_vol_20d[20:])
            methods[f'S{s}_h{h}'] = dict(describe(y), max_abs_crps_diff_vs_frozen=diff,
                                         selected_counts={k: y.source_candidate_ids.count(k) for k in sorted(set(y.source_candidate_ids))})
        print('verified export', f'S{s}', flush=True)
    # Explicit path-count handling: no silent downsampling.
    try:
        ce.abc_inputs(STORE, bundle, 'B101', 30, 'all', path_limit=1000)
        raise AssertionError('silent subset allowed')
    except ValueError:
        pass
    sub = ce.abc_inputs(STORE, bundle, 'B101', 30, 'all', path_limit=1000, allow_path_subset=True)
    assert sub.path_subset == 'first_k_explicit' and np.array_equal(sub.simulated, abc30['B101'].simulated[:, :1000])
    out['explicit_subset_check'] = {'B101_first_1000_equals_first_columns': True, 'implicit_subset_refused': True}
    # Daily paths, A price provenance and explicit P0 handling on two origins per generator.
    rows = load_abc_manifest(bundle); daily = {}
    for cid in ('A', 'B101', 'C101'):
        entries = sorted([r for r in rows if r['candidate_id'] == cid and r['horizon'] == 30 and r['origin_index'] in (0, 207)], key=lambda r: r['origin_index'])
        d = ce._collect(STORE, bundle, entries, 30, cid, 'check', None, False, True)
        gap = float(np.max(np.abs(d.daily_log_returns.sum(axis=2) - d.simulated)))
        rec = {'daily_shape': list(d.daily_log_returns.shape), 'daily_return_source': sorted(set(d.daily_return_sources)), 'max_abs_daily_sum_minus_cumulative': gap}
        if cid == 'A':
            f = load_saved_forecast(resolve(STORE, entries[0]['store_relpath']), expected_sha256=entries[0]['sha256'])
            p = ce.daily_prices(d, ce.initial_prices(bundle, d.origin_index, 'normalized_100'))
            rec['max_rel_reconstructed_vs_saved_price'] = float(np.max(np.abs(p[0] / f.stored_prices - 1)))
        else:
            assert gap == 0.0
        actual = ce.initial_prices(bundle, d.origin_index, 'actual_origin_adjusted_close')
        assert np.all(actual > 0)
        try:
            ce.initial_prices(bundle, d.origin_index, None)
            raise AssertionError('implicit P0 allowed')
        except ValueError:
            pass
        daily[cid] = rec
    out['daily_checks'] = daily
    out['methods'] = methods
    out['seconds'] = time.perf_counter() - t0
    out['numpy'] = np.__version__
    with open(a.summary, 'x', encoding='utf-8') as f:
        json.dump(out, f, indent=2, allow_nan=False); f.write('\n')
    print(json.dumps({'methods': len(methods), 'seconds': out['seconds']}), flush=True)


if __name__ == '__main__':
    main()
