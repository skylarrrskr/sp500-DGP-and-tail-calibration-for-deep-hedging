"""Verify the SAVED ABCS calibration package against the frozen research artifacts.

Research-side, guarded, read-only except for one new summary JSON:

    python -m dgp_extension.v2.isolation_guard --audit-log <new log> -- \
        abc_integration.tools.verify_calibration_package --package <pkg> --summary <new json>

Independent of the builder: cumulative returns are recomputed directly from the original artifacts,
CRPS with the research scoring function, selector decisions with the frozen selector, and
historical windows from the staged development file.
"""
from dgp_extension.v2 import isolation_guard as guard
guard.install()

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from dgp_extension.scores import crps
from dgp_extension.v2.selector import CANDIDATES, WINDOW, decision

R = guard.ROOT
V2 = R / 'dgp_extension' / 'results' / 'v2'
F = V2 / 'frozen_phase2_b128_20261205'
P3 = V2 / 'phase3a_recovery_formal_20261205'
P3F = V2 / 'phase3a_recovery_frozen_20261205'
STAGE = V2 / 'staged_20261203' / 'development_949.csv'
LR = {'B': 0.0005, 'C': 0.001}
ABC = ('A', 'B101', 'B202', 'B303', 'C101', 'C202', 'C303')
SEEDS = (101, 202, 303)
SCORE_FILES = {'A': 'A_per_origin_scores.csv', **{f'{m}{s}': f'{m}_lr{LR[m]}_seed{s}_per_origin_scores.csv' for m in 'BC' for s in SEEDS}}
QN = ('q01', 'q05', 'q10', 'q25', 'q50', 'q75', 'q90', 'q95', 'q99'); QL = (0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99)
KEYS = ('simulated_returns_30d', 'realized_returns_30d', 'historical_volatility_20d', 'origin_index', 'origin_dates',
        'information_cutoff_dates', 'target_start_dates', 'target_end_dates', 'source_artifact', 'source_artifact_sha256',
        'model_id', 'seed', 'method_type', 'metadata')
S_KEYS = ('selector_seed', 'selected_model', 'selected_candidate_identity', 'selected_candidate_artifact',
          'selected_candidate_artifact_sha256', 'candidate_mapping')


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    with open(path, encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def load(path):
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    assert all(v.dtype != object for v in d.values())
    return d


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--package', type=Path, required=True); ap.add_argument('--summary', type=Path, required=True)
    a = ap.parse_args(); t0 = time.perf_counter(); pkg = a.package
    if a.summary.exists():
        raise FileExistsError(a.summary)
    res = {}
    man = json.loads((pkg / 'manifest.json').read_text(encoding='utf-8'))
    listed = {f['path'] for f in man['files']}
    present = {p.relative_to(pkg).as_posix() for p in pkg.rglob('*') if p.is_file()} - {'manifest.json'}
    assert listed == present, sorted(listed ^ present)
    for f in man['files']:
        p = pkg / f['path']; assert p.stat().st_size == f['bytes'] and sha(p) == f['sha256'], f['path']
    res['package_files_hash_verified'] = len(man['files'])

    # Frozen integrity.
    frozen = json.loads((F / 'frozen_manifest.json').read_text(encoding='utf-8'))
    mh = {'A': sha(R / frozen['A']['fit_path'].replace('\\', '/'))}; assert mh['A'] == frozen['A']['sha256']
    for e in frozen['neural']:
        mh[f"{e['model']}{e['seed']}"] = sha(R / e['checkpoint'].replace('\\', '/') / 'weights.weights.h5'); assert mh[f"{e['model']}{e['seed']}"] == e['checkpoint_sha256']
    freeze = json.loads((P3F / 'freeze_manifest.json').read_text(encoding='utf-8'))
    for rel, h in freeze['source_hashes'].items():
        assert sha(R / rel.replace('\\', '/')) == h
    res['frozen_model_hashes'] = mh; res['phase3a_source_hashes_verified'] = len(freeze['source_hashes'])

    st = read(STAGE); assert len(st) == 949 and sha(STAGE) == frozen['staged_data_sha256']
    dates = [x['date'] for x in st]; ret = np.array([float(x['log_return']) for x in st]); close = np.array([float(x['adjusted_close']) for x in st])
    val = ret[712:]
    scores = {c: {(int(x['horizon']), int(x['origin_index'])): x for x in read(F / n)} for c, n in SCORE_FILES.items()}
    paired = {(int(x['seed']), int(x['horizon']), int(x['origin_index'])): x for x in read(P3 / 'paired_comparisons.csv')}
    pm = {x['path']: x['sha256'] for x in read(F / 'path_manifest.csv')}

    # Primary datasets: structure, provenance, independent cumulative recomputation, CRPS.
    data = {}; crps_diff = {}; extremes = {}
    for ds, n, models, first in (('01_common_origins_188', 188, ABC + ('S101', 'S202', 'S303'), 20), ('02_full_abc_origins_208', 208, ABC, 0)):
        files = sorted(p.stem for p in (pkg / ds).glob('*.npz')); assert files == sorted(models), files
        for m in models:
            d = load(pkg / ds / f'{m}.npz')
            need = KEYS + (S_KEYS if m.startswith('S') else ())
            assert set(d) == set(need), (m, set(d) ^ set(need))
            sim = d['simulated_returns_30d']
            assert sim.shape == (n, 10000) and sim.dtype == np.float64 and np.isfinite(sim).all()
            assert d['realized_returns_30d'].shape == d['historical_volatility_20d'].shape == (n,) and np.isfinite(d['realized_returns_30d']).all()
            idx = d['origin_index']; assert idx.dtype == np.int64 and list(idx) == list(range(first, 208))
            assert str(d['model_id']) == m and str(d['seed']) == ('not_applicable' if m == 'A' else m[1:])
            for j, i in enumerate(idx):
                assert d['origin_dates'][j] == dates[711 + i] == d['information_cutoff_dates'][j]
                assert d['target_start_dates'][j] == dates[712 + i] and d['target_end_dates'][j] == dates[741 + i]
                y = float(val[i:i + 30].sum()); assert abs(d['realized_returns_30d'][j] - y) < 1e-14
                assert d['historical_volatility_20d'][j] == float(np.std(ret[692 + i:712 + i]))
                assert dates[692 + i] < dates[712 + i] and 711 + i < 712 + i   # window ends at the cutoff, before the target
                rel = str(d['source_artifact'][j]); h = str(d['source_artifact_sha256'][j])
                assert pm['dgp_extension\\results\\v2\\' + rel.replace('/', '\\')] == h
            if m.startswith('S'):
                s = int(m[1:]); assert int(d['selector_seed']) == s
                assert np.array_equal(d['selected_candidate_artifact'], d['source_artifact'])
                assert all(c in ('A', f'B{s}', f'C{s}') for c in d['selected_candidate_identity'])
                assert all(c[0] == sm for c, sm in zip(d['selected_candidate_identity'], d['selected_model']))
            data[ds, m] = d
        # Same origins, realized and volatility across all methods of the dataset.
        ref = data[ds, 'A']
        for m in models:
            for k in ('origin_dates', 'target_start_dates', 'target_end_dates', 'realized_returns_30d', 'historical_volatility_20d', 'origin_index'):
                assert np.array_equal(data[ds, m][k], ref[k]), (ds, m, k)
    # Common dataset equals rows 20..207 of the full dataset; S rows equal selected candidate rows.
    for m in ABC:
        c, f = data['01_common_origins_188', m], data['02_full_abc_origins_208', m]
        for k in ('simulated_returns_30d', 'realized_returns_30d', 'historical_volatility_20d', 'source_artifact', 'source_artifact_sha256', 'origin_dates'):
            assert np.array_equal(c[k], f[k][20:]), (m, k)
    s_equal = 0
    for s in SEEDS:
        d = data['01_common_origins_188', f'S{s}']
        for j in range(188):
            cand = data['01_common_origins_188', str(d['selected_candidate_identity'][j])]
            assert np.array_equal(d['simulated_returns_30d'][j], cand['simulated_returns_30d'][j]) and d['source_artifact'][j] == cand['source_artifact'][j]
            s_equal += 1
    res['s_rows_bitwise_equal_to_selected_candidate'] = s_equal
    # Independent recomputation from the original artifacts (full dataset covers every common row).
    for m in ABC:
        d = data['02_full_abc_origins_208', m]; worst = 0.0; mx = -np.inf; mn = np.inf
        for j in range(208):
            p = V2 / Path(*str(d['source_artifact'][j]).split('/')); assert sha(p) == str(d['source_artifact_sha256'][j])
            with np.load(p, allow_pickle=False) as z:
                arr = z['paths']; meta = json.loads(str(z['metadata']))
            assert meta['origin_index'] == j and meta['horizon'] == 30 and meta['paths_count'] == 10000
            cum = np.log(arr[:, -1] / arr[:, 0]) if m == 'A' else arr.sum(axis=1)
            assert np.array_equal(cum, d['simulated_returns_30d'][j])
            assert meta['realized'] == d['realized_returns_30d'][j]
            worst = max(worst, abs(crps(d['simulated_returns_30d'][j], d['realized_returns_30d'][j]) - float(scores[m][30, j]['crps'])))
            mx = max(mx, float(cum.max())); mn = min(mn, float(cum.min()))
        crps_diff[m] = worst; extremes[m] = {'min': mn, 'max': mx}
        print('recomputed', m, worst, flush=True)
    for s in SEEDS:
        d = data['01_common_origins_188', f'S{s}']
        crps_diff[f'S{s}'] = max(abs(crps(d['simulated_returns_30d'][j], d['realized_returns_30d'][j]) - float(paired[s, 30, int(i)]['S'])) for j, i in enumerate(d['origin_index']))
    res['max_abs_crps_diff_vs_frozen'] = crps_diff; res['cumulative_recomputed_bitwise_from_original_artifacts'] = True
    res['simulated_extremes_full_208'] = extremes

    # Baseline statistics recomputed from the saved arrays.
    brows = read(pkg / '03_baseline_metrics/baseline_statistics_30d.csv'); assert len(brows) == 7 * 208 + 3 * 188
    bmap = {(r['model_id'], int(r['origin_index'])): r for r in brows}
    for (ds, m), d in data.items():
        if ds == '01_common_origins_188' and not m.startswith('S'):
            continue
        sim = d['simulated_returns_30d']; q = np.quantile(sim, QL, axis=1, method='linear')
        for j, i in enumerate(d['origin_index']):
            r = bmap[m, int(i)]; x = sim[j]; y = d['realized_returns_30d'][j]
            assert float(r['sim_mean']) == x.mean() and float(r['sim_median']) == np.median(x) and float(r['sim_std_ddof0']) == x.std()
            assert float(r['sim_min']) == x.min() and float(r['sim_max']) == x.max() and int(r['n_paths']) == 10000
            assert all(float(r[k]) == q[n, j] for n, k in enumerate(QN))
            assert float(r['realized_return_30d']) == y and float(r['ecdf_le_at_realized']) == np.mean(x <= y) and float(r['ecdf_lt_at_realized']) == np.mean(x < y)
            if m.startswith('S'):
                c = str(d['selected_candidate_identity'][j]); assert r['source_candidate_identity'] == c
                cr = bmap[c, int(i)]
                assert all(r[k] == cr[k] for k in ('sim_mean', 'sim_median', 'sim_std_ddof0', 'sim_min', 'sim_max', *QN, 'ecdf_le_at_realized', 'ecdf_lt_at_realized', 'frozen_crps_30d'))
                assert float(r['frozen_crps_30d']) == float(paired[int(m[1:]), 30, int(i)]['S'])
            else:
                assert r['frozen_crps_30d'] == scores[m][30, int(i)]['crps']
    res['baseline_rows_verified'] = len(brows)

    # Origin-level parameters equal saved metadata.
    prow = read(pkg / '03_baseline_metrics/origin_distribution_parameters.csv'); assert len(prow) == 7 * 208
    for r in prow:
        sc = scores[r['model_id']][30, int(r['origin_index'])]
        assert float(r['next_return_conditional_mean']) == float(sc['conditional_mean']) and float(r['next_return_conditional_std']) == float(sc['conditional_std']) and float(r['student_t_nu']) == float(sc['nu'])
    res['origin_parameter_rows_verified'] = len(prow)

    # Market information against staged development rows; windows end at the cutoff.
    mrow = read(pkg / '04_market_information/market_information.csv'); assert [int(r['origin_index']) for r in mrow] == list(range(208))
    for r in mrow:
        i = int(r['origin_index']); w = ret[692 + i:712 + i]
        assert r['origin_date'] == r['information_cutoff_date'] == r['window_last_date'] == dates[711 + i] and r['window_first_date'] == dates[692 + i]
        assert [float(r[f'return_{n:02d}']) for n in range(1, 21)] == list(w) and [r[f'date_{n:02d}'] for n in range(1, 21)] == dates[692 + i:712 + i]
        assert float(r['trailing_vol_20d_ddof0']) == float(np.std(w)) == data['02_full_abc_origins_208', 'A']['historical_volatility_20d'][i]
        assert float(r['trailing_mean_20d']) == float(np.mean(w)) and float(r['origin_adjusted_close']) == close[711 + i]
        assert r['date_20'] < dates[712 + i]
    res['market_rows_verified'] = len(mrow)

    # Selector decisions re-derived with the frozen rule.
    srow = read(pkg / '05_selector_information/selector_decisions.csv'); assert len(srow) == 651
    for s in SEEDS:
        cmap = {'A': 'A', 'B': f'B{s}', 'C': f'C{s}'}
        hist = {k: [float(scores[cmap[k]][1, i]['crps']) for i in range(237)] for k in CANDIDATES}
        rows = {int(r['origin_index']): r for r in srow if int(r['selector_seed']) == s}; assert sorted(rows) == list(range(WINDOW, 237))
        d = data['01_common_origins_188', f'S{s}']; pos = {int(i): j for j, i in enumerate(d['origin_index'])}
        for i, r in rows.items():
            pick, means = decision(hist, i)
            assert r['selected_model'] == pick and r['selected_candidate_identity'] == cmap[pick]
            assert all(float(r['mean_crps_1d_' + k]) == means[k] for k in CANDIDATES)
            assert r['score_window_first_completion_date'] == dates[692 + i] and r['score_window_last_completion_date'] == dates[711 + i]
            assert float(r['frozen_s_crps_1d']) == float(paired[s, 1, i]['S'])
            if i in pos:
                assert d['selected_model'][pos[i]] == pick and r['selected_artifact_30d'] == d['source_artifact'][pos[i]]
    assert sha(pkg / '05_selector_information/selector_source_frozen.py') == freeze['source_hashes']['dgp_extension\\v2\\selector.py']
    res['selector_decisions_verified'] = len(srow)

    # Path references.
    prefs = read(pkg / '06_path_references/daily_path_manifest.csv'); assert len(prefs) == 4746
    assert sum(int(r['bytes']) for r in prefs) == 4080055035
    for r in prefs:
        assert pm['dgp_extension\\results\\v2\\' + r['relative_path'].replace('/', '\\')] == r['sha256'] and r['model_sha256'] == mh[r['model_id']]
    srefs = read(pkg / '06_path_references/s_forecast_references.csv'); assert len(srefs) == 1854
    paths = {r['relative_path'] for r in prefs}; assert all(r['store_relpath'] in paths for r in srefs)
    res['path_references_verified'] = {'daily_artifacts': len(prefs), 'bytes': 4080055035, 's_references': len(srefs)}
    res['seconds'] = time.perf_counter() - t0; res['numpy'] = np.__version__
    with open(a.summary, 'x', encoding='utf-8') as f:
        json.dump(res, f, indent=2); f.write('\n')
    print(json.dumps({k: v for k, v in res.items() if k != 'frozen_model_hashes'}, indent=1), flush=True)


if __name__ == '__main__':
    main()
