"""Leyan-compatible tail-calibration inputs for frozen A, B, C and Model S (NumPy only).

The teammate interface (``dgp/calibration.py`` on the ``leyan`` branch) expects

    simulated  [origin, path]  cumulative decimal log returns
    realized   [origin]        realized cumulative decimal log return
    volatility [origin]        historical trailing volatility used for risk grouping

This module assembles those arrays from already saved frozen forecasts. It never simulates,
refits, retrains, clips, drops or resamples paths. All 10,000 saved paths are kept unless the
caller explicitly requests a deterministic first-k subset, which is then recorded. Model S is
resolved through its reference manifest to the selected A/B/C artifact; paths are not copied.

Restricted data: realized targets come from the development-validation period and the trailing
volatility is derived from index returns. Exported arrays need redistribution approval.
"""
from dataclasses import dataclass, field
import json
from pathlib import Path

import numpy as np

from .forecast_loader import load_saved_forecast, reconstruct_prices
from .manifests import (HORIZONS, SELECTOR_SEEDS, candidate_id, load_abc_manifest,
                        load_origin_metadata, load_s_references, resolve, selector_candidates)

OFFICIAL_PATHS = 10000
PRICE_CONVENTIONS = ('normalized_100', 'actual_origin_adjusted_close')
VOLATILITY_DEFINITION = ('Population standard deviation (ddof=0) of the 20 observed decimal log '
                         'returns ending on the forecast origin date (information cutoff), inclusive.')


def trailing_vol_20d(observed_returns_through_cutoff):
    """Approved risk-grouping volatility: ddof=0 std of the last 20 returns up to the cutoff.

    The caller passes only returns observed on or before the forecast origin date; the last
    element must be the origin-date return. Identical to the neural feature definition.
    """
    x = np.asarray(observed_returns_through_cutoff, dtype=np.float64)
    if x.ndim != 1 or len(x) < 20 or not np.isfinite(x[-20:]).all():
        raise ValueError('At least 20 finite observed returns through the cutoff are required')
    return float(np.std(x[-20:]))


@dataclass(frozen=True)
class CalibrationInputs:
    method: str                      # 'A', 'B101', ..., or 'S101', 'S202', 'S303'
    horizon: int
    origin_set: str                  # 'all_saved_origins' or 'selector_common'
    origin_index: np.ndarray         # [O] index into the 237-day validation segment
    origin_dates: tuple
    information_cutoff_dates: tuple
    target_start_dates: tuple
    target_end_dates: tuple
    simulated: np.ndarray            # [O, N] cumulative decimal log returns
    realized: np.ndarray             # [O]
    trailing_vol_20d: np.ndarray     # [O]
    source_candidate_ids: tuple      # artifact generator per origin (varies for S)
    artifact_sha256: tuple
    store_relpaths: tuple
    paths_per_origin: int
    path_subset: str                 # 'all_saved_paths' or 'first_k_explicit'
    selector_seed: int | None = None
    daily_log_returns: np.ndarray | None = None   # [O, N, h] when requested
    daily_return_sources: tuple | None = None
    notes: dict = field(default_factory=dict)

    def leyan_arrays(self):
        """(simulated [origin,path], realized [origin], volatility [origin]) for calibration.py."""
        return self.simulated, self.realized, self.trailing_vol_20d


def _path_count(path_limit, allow_path_subset):
    if path_limit is None:
        return OFFICIAL_PATHS, 'all_saved_paths'
    k = int(path_limit)
    if not allow_path_subset:
        raise ValueError('Path subsets must be requested explicitly with allow_path_subset=True')
    if not 2 <= k <= OFFICIAL_PATHS:
        raise ValueError('path_limit must be between 2 and 10000')
    return k, ('all_saved_paths' if k == OFFICIAL_PATHS else 'first_k_explicit')


def _collect(store_root, bundle_dir, entries, horizon, method, origin_set, path_limit,
             allow_path_subset, include_daily, selector_seed=None):
    if horizon not in HORIZONS:
        raise ValueError('Horizon must be 1, 5 or 30')
    if not entries:
        raise ValueError('No forecast entries selected')
    k, subset = _path_count(path_limit, allow_path_subset)
    meta = load_origin_metadata(bundle_dir)
    n = len(entries)
    simulated = np.empty((n, k), dtype=np.float64)
    realized = np.empty(n, dtype=np.float64)
    vol = np.empty(n, dtype=np.float64)
    daily = np.empty((n, k, horizon), dtype=np.float64) if include_daily else None
    sources = []
    for j, e in enumerate(entries):
        f = load_saved_forecast(resolve(store_root, e['store_relpath']), expected_sha256=e['sha256'])
        i = e['origin_index']
        om = meta[i]
        cid = candidate_id(f.model, f.seed)
        if (cid != e['candidate_id'] or f.horizon != horizon or f.origin_index != i
                or f.origin_date != e['origin_date'] or f.target_start_date != e['target_start_date']
                or f.target_end_date != e['target_end_date'] or om['origin_date'] != e['origin_date']):
            raise ValueError(f'Artifact identity/date mismatch at {e["store_relpath"]}')
        target = om[f'realized_h{horizon}']
        if target is None or f.realized_target is None or f.realized_target != target:
            raise ValueError(f'Realized target mismatch at origin {i}')
        simulated[j] = f.cumulative_log_returns[:k]
        realized[j] = target
        vol[j] = om['trailing_vol_20d']
        if include_daily:
            daily[j] = f.daily_log_returns[:k]
        sources.append(f.daily_return_source)
    if not (np.isfinite(simulated).all() and np.isfinite(realized).all() and np.isfinite(vol).all()) or np.any(vol < 0):
        raise ValueError('Nonfinite export or negative volatility')
    return CalibrationInputs(
        method=method, horizon=horizon, origin_set=origin_set,
        origin_index=np.array([e['origin_index'] for e in entries], dtype=np.int64),
        origin_dates=tuple(e['origin_date'] for e in entries),
        information_cutoff_dates=tuple(e['information_cutoff_date'] for e in entries),
        target_start_dates=tuple(e['target_start_date'] for e in entries),
        target_end_dates=tuple(e['target_end_date'] for e in entries),
        simulated=simulated, realized=realized, trailing_vol_20d=vol,
        source_candidate_ids=tuple(e['candidate_id'] for e in entries),
        artifact_sha256=tuple(e['sha256'] for e in entries),
        store_relpaths=tuple(e['store_relpath'] for e in entries),
        paths_per_origin=k, path_subset=subset, selector_seed=selector_seed,
        daily_log_returns=daily, daily_return_sources=tuple(sources) if include_daily else None,
        notes={'volatility_definition': VOLATILITY_DEFINITION,
               'cumulative_convention': 'A: log(P[h]/P[0]) of saved prices; B/C: sum of saved daily log returns',
               'evidence': 'development-validation only; validation informed model and learning-rate selection',
               'conditional_volatility_paths': 'NOT PROVIDED'})


def selector_common_origins(bundle_dir, horizon):
    """Origin indices shared by S101/S202/S303 at this horizon (188 for h=30)."""
    rows = [r for r in load_s_references(bundle_dir) if r['horizon'] == horizon]
    seeds = sorted({r['selector_seed'] for r in rows})
    if not set(seeds) <= set(SELECTOR_SEEDS):
        raise ValueError('Unknown selector seed in references')
    sets = [sorted(r['origin_index'] for r in rows if r['selector_seed'] == s) for s in seeds]
    if not sets[0] or any(s != sets[0] for s in sets):
        raise ValueError('Selector origin sets differ across seeds')
    return sets[0]


def abc_inputs(store_root, bundle_dir, candidate, horizon=30, origins='all', path_limit=None,
               allow_path_subset=False, include_daily=False):
    """Frozen A/B/C inputs. origins='all' keeps every saved origin; 'selector_common' matches S."""
    rows = [r for r in load_abc_manifest(bundle_dir) if r['candidate_id'] == candidate and r['horizon'] == horizon]
    if origins == 'selector_common':
        keep = set(selector_common_origins(bundle_dir, horizon))
        rows = [r for r in rows if r['origin_index'] in keep]
        if len(rows) != len(keep):
            raise ValueError('Candidate does not cover every selector origin')
        label = 'selector_common'
    elif origins == 'all':
        label = 'all_saved_origins'
    else:
        raise ValueError("origins must be 'all' or 'selector_common'")
    rows.sort(key=lambda r: r['origin_index'])
    return _collect(store_root, bundle_dir, rows, horizon, candidate, label, path_limit,
                    allow_path_subset, include_daily)


def s_inputs(store_root, bundle_dir, selector_seed, horizon=30, path_limit=None,
             allow_path_subset=False, include_daily=False):
    """Original frozen Model S: each origin resolves to the selected A/B/C saved artifact."""
    allowed = set(selector_candidates(selector_seed).values())
    rows = [dict(r, candidate_id=r['selected_candidate_id']) for r in load_s_references(bundle_dir)
            if r['selector_seed'] == int(selector_seed) and r['horizon'] == horizon]
    if any(r['candidate_id'] not in allowed for r in rows):
        raise ValueError('Selector reference outside the frozen seed mapping')
    rows.sort(key=lambda r: r['origin_index'])
    return _collect(store_root, bundle_dir, rows, horizon, f'S{int(selector_seed)}', 'selector_common',
                    path_limit, allow_path_subset, include_daily, selector_seed=int(selector_seed))


def initial_prices(bundle_dir, origin_index, convention):
    """Explicit P0 per origin. No default: the contract convention must be agreed with Fan."""
    if convention not in PRICE_CONVENTIONS:
        raise ValueError(f'convention must be one of {PRICE_CONVENTIONS}')
    if convention == 'normalized_100':
        return np.full(len(origin_index), 100.0)
    meta = load_origin_metadata(bundle_dir)
    return np.array([meta[int(i)]['origin_adjusted_close'] for i in origin_index], dtype=np.float64)


def daily_prices(inputs, p0):
    """[O, N, h+1] prices from saved daily returns and an explicitly supplied P0 per origin."""
    if inputs.daily_log_returns is None:
        raise ValueError('Request include_daily=True first')
    p0 = np.asarray(p0, dtype=np.float64)
    if p0.shape != (len(inputs.origin_index),):
        raise ValueError('One explicit initial price per origin required')
    return np.stack([reconstruct_prices(inputs.daily_log_returns[j], p0[j]) for j in range(len(p0))])


def _metadata(inputs):
    keys = ('method', 'horizon', 'origin_set', 'origin_dates', 'information_cutoff_dates', 'target_start_dates',
            'target_end_dates', 'source_candidate_ids', 'artifact_sha256', 'store_relpaths', 'paths_per_origin',
            'path_subset', 'selector_seed', 'daily_return_sources', 'notes')
    out = {k: getattr(inputs, k) for k in keys}
    out['restricted'] = 'Contains realized development-validation returns and index-derived volatility; redistribution review required.'
    return json.dumps(out, sort_keys=True, allow_nan=False)


def write_inputs(inputs, out_path):
    """Write one compressed .npz; refuses to overwrite an existing file."""
    out_path = Path(out_path)
    arrays = {'simulated': inputs.simulated, 'realized': inputs.realized,
              'trailing_vol_20d': inputs.trailing_vol_20d, 'origin_index': inputs.origin_index,
              'metadata': np.array(_metadata(inputs))}
    if inputs.daily_log_returns is not None:
        arrays['daily_log_returns'] = inputs.daily_log_returns
    with out_path.open('xb') as f:
        np.savez_compressed(f, **arrays)
    return out_path


def read_inputs(path):
    """Read an exported file without pickle: returns (arrays dict, metadata dict)."""
    with np.load(Path(path), allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files if k != 'metadata'}
        meta = json.loads(str(z['metadata']))
    return arrays, meta
