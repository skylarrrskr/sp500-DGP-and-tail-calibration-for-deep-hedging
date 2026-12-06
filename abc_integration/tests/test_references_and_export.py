"""Synthetic-only tests of S reference resolution and Leyan-compatible export. NumPy only."""
import csv

import numpy as np
import pytest

from abc_integration import calibration_export as ce
from abc_integration.manifests import (EXPECTED_ABC_PER_CANDIDATE, EXPECTED_S_PER_SEED, check_manifest_counts,
                                       resolve, selector_candidates)
from synthetic_store import DATES, N, build


def _rewrite(path, mutate):
    with open(path, encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    mutate(rows)
    with open(path, 'w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def test_abc_export_keeps_all_paths_dates_and_targets(tmp_path):
    store, bundle, _, _ = build(tmp_path)
    x = ce.abc_inputs(store, bundle, 'B101', horizon=5)
    sim, real, vol = x.leyan_arrays()
    assert sim.shape == (4, N) and real.shape == (4,) and vol.shape == (4,)
    assert x.paths_per_origin == N and x.path_subset == 'all_saved_paths'
    assert x.origin_dates == tuple(DATES[:4]) and x.information_cutoff_dates == x.origin_dates
    assert x.target_end_dates == tuple(DATES[i + 5] for i in range(4))
    np.testing.assert_array_equal(real, [0.001, 0.002, 0.003, 0.004])
    np.testing.assert_array_equal(vol, [0.01 + 0.001 * i for i in range(4)])
    assert x.notes['conditional_volatility_paths'] == 'NOT PROVIDED'


def test_s_export_resolves_selected_artifacts_without_copies(tmp_path):
    store, bundle, _, s_rows = build(tmp_path)
    before = sorted(p.name for p in store.rglob('*.npz'))
    s = ce.s_inputs(store, bundle, 101, horizon=5)
    assert list(s.origin_index) == [2, 3] and s.method == 'S101' and s.selector_seed == 101
    for j, i in enumerate(s.origin_index):
        cid = s.source_candidate_ids[j]
        assert cid in selector_candidates(101).values()
        ref = ce.abc_inputs(store, bundle, cid, horizon=5)
        np.testing.assert_array_equal(s.simulated[j], ref.simulated[int(i)])
    assert sorted(p.name for p in store.rglob('*.npz')) == before
    assert set(s.store_relpaths) <= {r['store_relpath'] for r in s_rows}


def test_selector_reference_outside_seed_mapping_is_rejected(tmp_path):
    store, bundle, abc, _ = build(tmp_path)
    foreign = next(r for r in abc if r['candidate_id'] == 'B202' and r['origin_index'] == 2)

    def swap(rows):
        r = next(r for r in rows if r['selector_seed'] == '101' and r['origin_index'] == '2')
        r.update(selected_candidate_id='B202', selected_model='B', store_relpath=foreign['store_relpath'], sha256=foreign['sha256'])
    _rewrite(bundle / 'manifests/s_forecast_references.csv', swap)
    with pytest.raises(ValueError):
        ce.s_inputs(store, bundle, 101, horizon=5)


def test_selector_common_origins_match_s(tmp_path):
    store, bundle, _, _ = build(tmp_path)
    c = ce.abc_inputs(store, bundle, 'C101', horizon=5, origins='selector_common')
    s = ce.s_inputs(store, bundle, 202, horizon=5)
    assert list(c.origin_index) == list(s.origin_index) == [2, 3] and c.origin_dates == s.origin_dates
    full = ce.abc_inputs(store, bundle, 'C101', horizon=5)
    np.testing.assert_array_equal(c.simulated, full.simulated[2:])


def test_hash_and_realized_mismatches_are_rejected(tmp_path):
    store, bundle, abc, _ = build(tmp_path)
    _rewrite(bundle / 'restricted/origin_metadata.csv', lambda rows: rows[1].update(realized_h5=repr(9.0)))
    with pytest.raises(ValueError):
        ce.abc_inputs(store, bundle, 'A', horizon=5)
    store2, bundle2, abc2, _ = build(tmp_path / 'second')
    target = store2 / abc2[0]['store_relpath']; target.write_bytes(target.read_bytes() + b'\0')
    with pytest.raises(ValueError):
        ce.abc_inputs(store2, bundle2, 'A', horizon=5)


def test_paths_must_stay_inside_store(tmp_path):
    for bad in ('../outside.npz', '/abs/x.npz', 'C:/x.npz', 'a/../../x.npz'):
        with pytest.raises(ValueError):
            resolve(tmp_path, bad)


def test_path_subsets_are_explicit_and_recorded(tmp_path):
    store, bundle, _, _ = build(tmp_path)
    with pytest.raises(ValueError):
        ce.abc_inputs(store, bundle, 'B101', horizon=5, path_limit=1000)
    sub = ce.abc_inputs(store, bundle, 'B101', horizon=5, path_limit=1000, allow_path_subset=True)
    full = ce.abc_inputs(store, bundle, 'B101', horizon=5)
    assert sub.simulated.shape == (4, 1000) and sub.path_subset == 'first_k_explicit'
    np.testing.assert_array_equal(sub.simulated, full.simulated[:, :1000])


def test_extreme_paths_are_preserved(tmp_path):
    store, bundle, _, _ = build(tmp_path, extreme=True)
    x = ce.abc_inputs(store, bundle, 'B101', horizon=5, include_daily=True)
    assert x.daily_log_returns[0, 0, 0] == 5.0 and x.daily_log_returns[0, 1, -1] == -4.0
    assert x.simulated.shape == (4, N) and np.max(x.simulated) > 4.9


def test_daily_conventions_and_explicit_initial_price(tmp_path):
    store, bundle, _, _ = build(tmp_path)
    a = ce.abc_inputs(store, bundle, 'A', horizon=5, include_daily=True)
    b = ce.abc_inputs(store, bundle, 'B101', horizon=5, include_daily=True)
    assert set(a.daily_return_sources) == {'derived_from_saved_prices'} and set(b.daily_return_sources) == {'saved'}
    np.testing.assert_array_equal(b.daily_log_returns.sum(axis=2), b.simulated)
    np.testing.assert_allclose(a.daily_log_returns.sum(axis=2), a.simulated, rtol=0, atol=1e-12)
    with pytest.raises(ValueError):
        ce.initial_prices(bundle, b.origin_index, None)
    p0 = ce.initial_prices(bundle, b.origin_index, 'actual_origin_adjusted_close')
    np.testing.assert_array_equal(p0, [2000.0, 2001.0, 2002.0, 2003.0])
    prices = ce.daily_prices(b, p0)
    assert prices.shape == (4, N, 6) and np.all(prices[:, :, 0] == p0[:, None])
    with pytest.raises(ValueError):
        ce.daily_prices(ce.abc_inputs(store, bundle, 'B101', horizon=5), p0)


def test_written_exports_never_overwrite_and_roundtrip(tmp_path):
    store, bundle, _, _ = build(tmp_path)
    s = ce.s_inputs(store, bundle, 101, horizon=5)
    out = ce.write_inputs(s, tmp_path / 'S101_h5.npz')
    with pytest.raises(FileExistsError):
        ce.write_inputs(s, out)
    arrays, meta = ce.read_inputs(out)
    np.testing.assert_array_equal(arrays['simulated'], s.simulated)
    assert meta['method'] == 'S101' and 'restricted' in meta and meta['paths_per_origin'] == N


def test_trailing_volatility_definition():
    r = np.r_[np.full(10, 0.5), np.linspace(-0.02, 0.02, 20)]
    assert ce.trailing_vol_20d(r) == float(np.std(r[-20:], ddof=0))
    assert ce.trailing_vol_20d(r) != float(np.std(r[-20:], ddof=1))
    assert ce.trailing_vol_20d(np.r_[r, 9.9]) != ce.trailing_vol_20d(r)   # cutoff-sensitive
    with pytest.raises(ValueError):
        ce.trailing_vol_20d(r[:19])


def test_official_count_check():
    abc = [{'candidate_id': c, 'horizon': h} for c in ('A', 'B101', 'B202', 'B303', 'C101', 'C202', 'C303')
           for h, n in EXPECTED_ABC_PER_CANDIDATE.items() for _ in range(n)]
    s = [{'selector_seed': sd, 'horizon': h, 'selected_candidate_id': f'C{sd}'} for sd in (101, 202, 303)
         for h, n in EXPECTED_S_PER_SEED.items() for _ in range(n)]
    check_manifest_counts(abc, s)
    assert len(s) == 1854
    s[0]['selected_candidate_id'] = 'C202'
    with pytest.raises(ValueError):
        check_manifest_counts(abc, s)
