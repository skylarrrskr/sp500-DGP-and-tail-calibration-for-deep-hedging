"""Build the ABCS tail-calibration delivery package from frozen development-validation artifacts.

Research-side, guarded; run from the research root with this checkout on PYTHONPATH:

    python -m dgp_extension.v2.isolation_guard --audit-log <new log> -- \
        abc_integration.tools.build_calibration_package --bundle <private bundle> --out <new dir>

Reads only frozen V2 artifacts and the staged 949-row development file. No fitting, training,
simulation, RNG replay or volatility reconstruction. Paths are never clipped or subsampled.
Every output file is new (exclusive-create); the output directory must not exist.
"""
from dgp_extension.v2 import isolation_guard as guard
guard.install()

import argparse
import csv
import hashlib
import json
import platform
import shutil
import time
from pathlib import Path

import numpy as np

import abc_integration
from abc_integration import calibration_export as ce
from abc_integration.baseline_stats import QUANTILE_LEVELS, QUANTILE_METHOD, QUANTILE_NAMES, ecdf_at_realized, predictive_statistics
from abc_integration.manifests import (ABC_CANDIDATES, SELECTOR_SEEDS, load_abc_manifest, load_bundle_manifest,
                                       load_s_references, resolve, selector_candidates)
from dgp_extension.v2.selector import CANDIDATES, WINDOW, decision

R = guard.ROOT
V2 = R / 'dgp_extension' / 'results' / 'v2'
F = V2 / 'frozen_phase2_b128_20261205'
P3 = V2 / 'phase3a_recovery_formal_20261205'
P3F = V2 / 'phase3a_recovery_frozen_20261205'
STAGE = V2 / 'staged_20261203' / 'development_949.csv'
PKGDOCS = Path(abc_integration.__file__).resolve().parent / 'package_docs'
LR = {'B': 0.0005, 'C': 0.001}
SCORE_FILES = {'A': 'A_per_origin_scores.csv',
               **{f'{m}{s}': f'{m}_lr{LR[m]}_seed{s}_per_origin_scores.csv' for m in 'BC' for s in SELECTOR_SEEDS}}
COMMON = list(range(20, 208)); FULL = list(range(208))
DIR1, DIR2, DIR3, DIR4, DIR5, DIR6 = ('01_common_origins_188', '02_full_abc_origins_208', '03_baseline_metrics',
                                      '04_market_information', '05_selector_information', '06_path_references')


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    with open(path, encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def writecsv(path, rows):
    with open(path, 'x', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def writejson(path, obj):
    with open(path, 'x', encoding='utf-8') as f:
        json.dump(obj, f, indent=2, allow_nan=False); f.write('\n')


def ustr(values):
    a = np.array(list(values), dtype=str)
    assert a.dtype.kind == 'U'
    return a


def fmt(x):
    return repr(float(x))


def seed_of(cid):
    return 'not_applicable' if cid == 'A' else cid[1:]


def model_npz(path, x, model_id, method_type, seed, extra=None):
    meta = {'model_id': model_id, 'method_type': method_type, 'seed': seed,
            'dataset': x['dataset'], 'n_origins': int(len(x['origin_index'])), 'n_paths': int(x['simulated'].shape[1]),
            'units': 'decimal log return; historical volatility is a daily (non-annualized) standard deviation of decimal log returns',
            'simulated_returns_30d': 'A: log(P[30]/P[0]) of saved normalized prices (original scoring convention); B/C: sum of 30 saved daily log returns; S: the selected candidate saved forecast, unchanged',
            'historical_volatility_20d': 'population std (ddof=0) of the 20 observed daily log returns ending on the origin date (inclusive); not annualized',
            'source_artifact': 'path relative to the daily-path store root (layout of dgp_extension/results/v2)',
            'categories': {'A_available_at_origin': ['origin_dates', 'information_cutoff_dates', 'historical_volatility_20d', 'selected_model', 'selected_candidate_identity'],
                           'B_predictive_generated_at_origin': ['simulated_returns_30d'],
                           'C_available_after_target_end': ['realized_returns_30d'],
                           'identifiers': ['origin_index', 'target_start_dates', 'target_end_dates', 'model_id', 'seed', 'source_artifact', 'source_artifact_sha256']},
            'evidence': 'development-validation data (237-day validation segment that informed model selection); not an independent test; overlapping 30-day targets',
            'paths_modified': 'none: no clipping, winsorizing, truncation, removal or resampling',
            'conditional_volatility_paths': 'not provided (never saved)'}
    if extra:
        meta.update(extra.pop('_meta', {}))
    arrays = {'simulated_returns_30d': x['simulated'], 'realized_returns_30d': x['realized'],
              'historical_volatility_20d': x['vol'], 'origin_index': x['origin_index'].astype(np.int64),
              'origin_dates': ustr(x['origin_dates']), 'information_cutoff_dates': ustr(x['cutoff']),
              'target_start_dates': ustr(x['target_start']), 'target_end_dates': ustr(x['target_end']),
              'source_artifact': ustr(x['relpaths']), 'source_artifact_sha256': ustr(x['sha']),
              'model_id': np.array(model_id), 'seed': np.array(seed), 'method_type': np.array(method_type),
              'metadata': np.array(json.dumps(meta, sort_keys=True, allow_nan=False))}
    if extra:
        arrays.update(extra)
    for k, v in arrays.items():
        assert v.dtype != object, k
    with open(path, 'xb') as f:
        np.savez_compressed(f, **arrays)


def from_inputs(inp, dataset, rows=None):
    sel = slice(None) if rows is None else rows
    idx = np.asarray(inp.origin_index)[sel]
    pick = lambda seq: [seq[j] for j in (range(len(seq)) if rows is None else rows)]
    return {'dataset': dataset, 'simulated': np.ascontiguousarray(inp.simulated[sel]), 'realized': inp.realized[sel].copy(),
            'vol': inp.trailing_vol_20d[sel].copy(), 'origin_index': idx, 'origin_dates': pick(inp.origin_dates),
            'cutoff': pick(inp.information_cutoff_dates), 'target_start': pick(inp.target_start_dates),
            'target_end': pick(inp.target_end_dates), 'relpaths': pick(inp.store_relpaths), 'sha': pick(inp.artifact_sha256),
            'sources': pick(inp.source_candidate_ids)}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--bundle', type=Path, required=True); ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args(); t0 = time.perf_counter(); bundle = a.bundle; out = a.out
    out.mkdir(parents=False, exist_ok=False)
    for d in (DIR1, DIR2, DIR3, DIR4, DIR5, DIR6):
        (out / d).mkdir()
    checks = {}

    # 1. Frozen integrity (models, Phase 3A sources, manifests, private bundle).
    for f in load_bundle_manifest(bundle)['files']:
        assert sha(bundle / f['path']) == f['sha256'], f['path']
    frozen = json.loads((F / 'frozen_manifest.json').read_text(encoding='utf-8'))
    assert frozen['selected_rates'] == {'B': 0.0005, 'C': 0.001}
    assert sha(F / 'path_manifest.csv') == frozen['paths_manifest_sha256'] and sha(STAGE) == frozen['staged_data_sha256']
    model_sha = {'A': sha(R / frozen['A']['fit_path'].replace('\\', '/'))}
    assert model_sha['A'] == frozen['A']['sha256']
    for e in frozen['neural']:
        model_sha[f"{e['model']}{e['seed']}"] = sha(R / e['checkpoint'].replace('\\', '/') / 'weights.weights.h5')
        assert model_sha[f"{e['model']}{e['seed']}"] == e['checkpoint_sha256'] and e['learning_rate'] == LR[e['model']]
    freeze = json.loads((P3F / 'freeze_manifest.json').read_text(encoding='utf-8'))
    for rel, h in freeze['source_hashes'].items():
        assert sha(R / rel.replace('\\', '/')) == h, rel
    research_paths = {x['path']: x['sha256'] for x in read(F / 'path_manifest.csv')}
    abc_rows = load_abc_manifest(bundle); s_refs = load_s_references(bundle)
    for r in abc_rows:
        assert research_paths['dgp_extension\\results\\v2\\' + r['store_relpath'].replace('/', '\\')] == r['sha256']
        assert r['model_sha256'] == model_sha[r['candidate_id']]
    checks['frozen_model_sha256'] = model_sha
    checks['phase3a_source_hashes_verified'] = len(freeze['source_hashes'])
    checks['abc_manifest_rows_matching_research_path_manifest'] = len(abc_rows)

    # 2. Staged development data (949 rows; no holdout) and frozen scores.
    st = read(STAGE); assert len(st) == 949
    dates = [x['date'] for x in st]; ret = np.array([float(x['log_return']) for x in st]); close = np.array([float(x['adjusted_close']) for x in st])
    scores = {cid: {(int(x['horizon']), int(x['origin_index'])): x for x in read(F / n)} for cid, n in SCORE_FILES.items()}
    trace = {(int(x['seed']), int(x['origin_index'])): x for x in read(P3 / 'selection_trace.csv')}
    paired = {(int(x['seed']), int(x['horizon']), int(x['origin_index'])): x for x in read(P3 / 'paired_comparisons.csv')}

    # 3. Re-derive the frozen selector decisions (unchanged rule) and check the S references.
    picks = {}
    for s in SELECTOR_SEEDS:
        cmap = selector_candidates(s)
        hist = {k: [float(scores[cmap[k]][1, i]['crps']) for i in range(237)] for k in CANDIDATES}
        for i in range(WINDOW, 237):
            pick, means = decision(hist, i)
            t = trace[s, i]; assert pick == t['selected'] and all(means[k] == float(t['mean_' + k]) for k in CANDIDATES)
            picks[s, i] = (pick, means)
        for r in s_refs:
            if r['selector_seed'] == s:
                assert r['selected_model'] == picks[s, r['origin_index']][0] and r['selected_candidate_id'] == cmap[r['selected_model']]
    checks['selector_decisions_rederived'] = len(picks)

    # 4. Primary datasets.
    full = {}; npz_rows = {}
    for cid in ABC_CANDIDATES:
        inp = ce.abc_inputs(V2, bundle, cid, 30, 'all')
        assert list(inp.origin_index) == FULL and inp.simulated.shape == (208, 10000)
        full[cid] = inp
        x2 = from_inputs(inp, 'full_abc_origins_208')
        model_npz(out / DIR2 / f'{cid}.npz', x2, cid, cid[0], seed_of(cid))
        x1 = from_inputs(inp, 'common_origins_188', rows=list(range(20, 208)))
        assert list(x1['origin_index']) == COMMON
        model_npz(out / DIR1 / f'{cid}.npz', x1, cid, cid[0], seed_of(cid))
        print('exported', cid, flush=True)
    s_inp = {}
    for s in SELECTOR_SEEDS:
        inp = ce.s_inputs(V2, bundle, s, 30)
        assert list(inp.origin_index) == COMMON and inp.simulated.shape == (188, 10000)
        for j, i in enumerate(COMMON):
            cid = inp.source_candidate_ids[j]
            assert cid == selector_candidates(s)[picks[s, i][0]]
            assert np.array_equal(inp.simulated[j], full[cid].simulated[i]) and inp.store_relpaths[j] == full[cid].store_relpaths[i]
        assert np.array_equal(inp.realized, full['A'].realized[20:]) and np.array_equal(inp.trailing_vol_20d, full['A'].trailing_vol_20d[20:])
        s_inp[s] = inp
        x = from_inputs(inp, 'common_origins_188')
        extra = {'selector_seed': np.array(s, dtype=np.int64),
                 'selected_model': ustr(picks[s, i][0] for i in COMMON),
                 'selected_candidate_identity': ustr(x['sources']),
                 'selected_candidate_artifact': ustr(x['relpaths']),
                 'selected_candidate_artifact_sha256': ustr(x['sha']),
                 'candidate_mapping': ustr([f'A={selector_candidates(s)["A"]}', f'B={selector_candidates(s)["B"]}', f'C={selector_candidates(s)["C"]}']),
                 '_meta': {'selector': 'original frozen Model S (Phase 3A); 20 completed one-day CRPS; tie order A,B,C; one selection per origin applied to the whole path; no re-selection',
                           'selected_model_category': 'A_available_at_origin (decided from scores completed by the origin date)'}}
        model_npz(out / DIR1 / f'S{s}.npz', x, f'S{s}', 'S', str(s), extra)
        print('exported', f'S{s}', flush=True)

    # 5. Baseline statistics (one table; S rows equal their selected candidate rows).
    stats = {cid: predictive_statistics(full[cid].simulated) for cid in ABC_CANDIDATES}
    ecdf = {cid: ecdf_at_realized(full[cid].simulated, full[cid].realized) for cid in ABC_CANDIDATES}
    brow = []
    keys = ['sim_mean', 'sim_median', 'sim_std_ddof0', 'sim_min', 'sim_max', *QUANTILE_NAMES]
    for cid in ABC_CANDIDATES:
        for i in FULL:
            sc = scores[cid][30, i]
            assert float(sc['realized']) == full[cid].realized[i] and sc['origin_date'] == full[cid].origin_dates[i]
            brow.append({'model_id': cid, 'method_type': cid[0], 'seed': seed_of(cid), 'source_candidate_identity': cid, 'origin_index': i,
                         'origin_date': full[cid].origin_dates[i], 'target_end_date': full[cid].target_end_dates[i],
                         'in_common_188': int(i >= 20), 'n_paths': 10000,
                         **{k: fmt(stats[cid][k][i]) for k in keys},
                         'realized_return_30d': fmt(full[cid].realized[i]), 'frozen_crps_30d': sc['crps'],
                         'ecdf_le_at_realized': fmt(ecdf[cid][0][i]), 'ecdf_lt_at_realized': fmt(ecdf[cid][1][i])})
    for s in SELECTOR_SEEDS:
        inp = s_inp[s]; st_s = predictive_statistics(inp.simulated); le, lt = ecdf_at_realized(inp.simulated, inp.realized)
        for j, i in enumerate(COMMON):
            cid = inp.source_candidate_ids[j]
            assert all(st_s[k][j] == stats[cid][k][i] for k in keys) and le[j] == ecdf[cid][0][i] and lt[j] == ecdf[cid][1][i]
            pc = paired[s, 30, i]; assert float(pc['S']) == float(scores[cid][30, i]['crps']) and pc['selected'] == picks[s, i][0]
            brow.append({'model_id': f'S{s}', 'method_type': 'S', 'seed': str(s), 'source_candidate_identity': cid, 'origin_index': i,
                         'origin_date': inp.origin_dates[j], 'target_end_date': inp.target_end_dates[j], 'in_common_188': 1, 'n_paths': 10000,
                         **{k: fmt(st_s[k][j]) for k in keys}, 'realized_return_30d': fmt(inp.realized[j]), 'frozen_crps_30d': pc['S'],
                         'ecdf_le_at_realized': fmt(le[j]), 'ecdf_lt_at_realized': fmt(lt[j])})
    writecsv(out / DIR3 / 'baseline_statistics_30d.csv', brow)

    # Model-specific origin-level (next-return) distribution parameters from saved metadata.
    prow = []
    for cid in ABC_CANDIDATES:
        for i in FULL:
            with np.load(resolve(V2, full[cid].store_relpaths[i]), allow_pickle=False) as z:
                m = json.loads(str(z['metadata']))
            assert m['origin_index'] == i and m['horizon'] == 30
            prow.append({'model_id': cid, 'seed': seed_of(cid), 'origin_index': i, 'origin_date': m['origin_date'],
                         'next_return_conditional_mean': fmt(m['conditional_mean']), 'next_return_conditional_std': fmt(m['conditional_std']),
                         'student_t_nu': fmt(m['nu']), 'parameter_scope': 'one-step (day-1) return distribution at the origin; daily decimal units; NOT 30-day volatility'})
    writecsv(out / DIR3 / 'origin_distribution_parameters.csv', prow)

    # 6. Shared historical market information (identical across models; stored once).
    mrow = []
    for i in FULL:
        k0, k1 = 692 + i, 712 + i; w = ret[k0:k1]
        rec = {'origin_index': i, 'origin_date': dates[711 + i], 'information_cutoff_date': dates[711 + i],
               'window_first_date': dates[k0], 'window_last_date': dates[k1 - 1], 'in_common_188': int(i >= 20),
               'origin_adjusted_close': fmt(close[711 + i]), 'trailing_mean_20d': fmt(np.mean(w)), 'trailing_vol_20d_ddof0': fmt(np.std(w))}
        assert float(rec['trailing_vol_20d_ddof0']) == full['A'].trailing_vol_20d[i] == ce.trailing_vol_20d(ret[:712 + i])
        for n in range(20):
            rec[f'return_{n + 1:02d}'] = fmt(w[n])
        for n in range(20):
            rec[f'date_{n + 1:02d}'] = dates[k0 + n]
        mrow.append(rec)
    writecsv(out / DIR4 / 'market_information.csv', mrow)

    # 7. Model S supplementary information (all 651 frozen decisions).
    srow = []
    for s in SELECTOR_SEEDS:
        cmap = selector_candidates(s)
        for i in range(WINDOW, 237):
            pick, means = picks[s, i]; cid = cmap[pick]
            r30 = next((r for r in s_refs if r['selector_seed'] == s and r['horizon'] == 30 and r['origin_index'] == i), None)
            srow.append({'selector_id': f'S{s}', 'selector_seed': s, 'candidate_A': cmap['A'], 'candidate_B': cmap['B'], 'candidate_C': cmap['C'],
                         'origin_index': i, 'origin_date': dates[711 + i], 'information_cutoff_date': dates[711 + i],
                         'score_window_origin_first': i - WINDOW, 'score_window_origin_last': i - 1,
                         'score_window_first_completion_date': dates[712 + i - WINDOW], 'score_window_last_completion_date': dates[711 + i],
                         'mean_crps_1d_A': fmt(means['A']), 'mean_crps_1d_B': fmt(means['B']), 'mean_crps_1d_C': fmt(means['C']),
                         'selected_model': pick, 'selected_candidate_identity': cid, 'in_common_30d_188': int(r30 is not None),
                         'selected_artifact_30d': r30['store_relpath'] if r30 else '', 'selected_artifact_30d_sha256': r30['sha256'] if r30 else '',
                         'frozen_s_crps_1d': paired[s, 1, i]['S'], 'frozen_s_crps_5d': paired[s, 5, i]['S'] if (s, 5, i) in paired else '',
                         'frozen_s_crps_30d': paired[s, 30, i]['S'] if (s, 30, i) in paired else ''})
    writecsv(out / DIR5 / 'selector_decisions.csv', srow)
    shutil.copyfile(bundle / 'selector/selector_config.json', out / DIR5 / 'selector_config.json')
    shutil.copyfile(bundle / 'selector/source/selector.py', out / DIR5 / 'selector_source_frozen.py')
    assert sha(out / DIR5 / 'selector_source_frozen.py') == freeze['source_hashes']['dgp_extension\\v2\\selector.py']

    # 8. Portable path references for the 4,746 daily artifacts and 1,854 S references.
    prefs = []
    for r in abc_rows:
        prefs.append({'model_id': r['candidate_id'], 'method_type': r['model'], 'seed': seed_of(r['candidate_id']), 'learning_rate': r['learning_rate'],
                      'horizon': r['horizon'], 'origin_index': r['origin_index'], 'origin_date': r['origin_date'],
                      'information_cutoff_date': r['information_cutoff_date'], 'target_start_date': r['target_start_date'],
                      'target_end_date': r['target_end_date'], 'relative_path': r['store_relpath'], 'sha256': r['sha256'], 'bytes': r['bytes'],
                      'array_key': 'paths', 'array_shape': r['array_shape'], 'dtype': 'float64', 'representation': r['representation'],
                      'initial_price_convention': 'saved normalized prices, P0 = 100 (not the index level)' if r['model'] == 'A' else 'no prices saved; supply P0 explicitly to reconstruct',
                      'model_sha256': r['model_sha256']})
    writecsv(out / DIR6 / 'daily_path_manifest.csv', prefs)
    shutil.copyfile(bundle / 'manifests/s_forecast_references.csv', out / DIR6 / 's_forecast_references.csv')

    # 9. Documentation and example, then the file manifest.
    for name in ('README.md', 'DATA_DICTIONARY.md', 'example_load.py', 'ONEDRIVE_DAILY_PATHS.md'):
        dest = out / (DIR6 + '/' + name if name == 'ONEDRIVE_DAILY_PATHS.md' else name)
        with open(PKGDOCS / name, 'rb') as src, open(dest, 'xb') as dst:
            shutil.copyfileobj(src, dst)
    files = []
    for p in sorted(out.rglob('*')):
        if p.is_file():
            files.append({'path': p.relative_to(out).as_posix(), 'bytes': p.stat().st_size, 'sha256': sha(p)})
    code = {n: sha(Path(abc_integration.__file__).resolve().parent / n) for n in
            ('calibration_export.py', 'forecast_loader.py', 'manifests.py', 'baseline_stats.py', 'tools/build_calibration_package.py')}
    manifest = {'package': 'ABCS_Tail_Calibration_20261205', 'status': 'LOCAL ONLY; delivery requires owner approval of redistribution and recipients',
                'evidence': 'development-validation only; not an independent test', 'created_utc_seconds': time.time(),
                'python': platform.python_version(), 'numpy': np.__version__, 'quantile_method': QUANTILE_METHOD,
                'quantile_levels': list(QUANTILE_LEVELS), 'counts': {'common_origins': 188, 'full_abc_origins': 208, 'paths_per_origin': 10000,
                'daily_path_artifacts': len(prefs), 'selector_references': len(s_refs), 'selector_decisions': len(srow)},
                'build_checks': checks, 'builder_code_sha256': code, 'files': files,
                'total_bytes': sum(f['bytes'] for f in files)}
    writejson(out / 'manifest.json', manifest)
    print(json.dumps({'files': len(files), 'total_bytes': manifest['total_bytes'], 'seconds': time.perf_counter() - t0}), flush=True)


if __name__ == '__main__':
    main()
