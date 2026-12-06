"""Build and verify the local private ABCS collaboration bundle from the frozen research artifacts.

Research-side tool: run from the research project root, under the canonical isolation guard, with
this checkout on PYTHONPATH:

    python -m dgp_extension.v2.isolation_guard --audit-log <new log> -- \
        abc_integration.tools.build_private_bundle --out <new private directory>

Reads only frozen V2 development artifacts and the staged 949-row development file. It never
refits, retrains, simulates, modifies the selector or opens holdout-bearing sources. Simulation
path artifacts are referenced by relative path and SHA-256, never copied. Every output is new.
"""
from dgp_extension.v2 import isolation_guard as guard
guard.install()

import argparse
import csv
import hashlib
import json
import math
import shutil
import time
from pathlib import Path

import numpy as np

from dgp_extension.v2.selector import CANDIDATES, WINDOW, decision
from dgp_extension.neural.model import NeuralGenerator, build_model, features
from abc_integration.portable_neural import PortableNeuralGenerator, WEIGHT_KEYS
from abc_integration.manifests import (ABC_CANDIDATES, EXPECTED_ABC_PER_CANDIDATE, EXPECTED_S_PER_SEED,
                                       HORIZONS, SELECTOR_SEEDS, check_manifest_counts, selector_candidates)

R = guard.ROOT
V2 = R / 'dgp_extension' / 'results' / 'v2'
F = V2 / 'frozen_phase2_b128_20261205'
P3 = V2 / 'phase3a_recovery_formal_20261205'
P3F = V2 / 'phase3a_recovery_frozen_20261205'
STAGE = V2 / 'staged_20261203' / 'development_949.csv'
DOCS = R / 'dgp_extension' / 'docs'
LR = {'B': 0.0005, 'C': 0.001}
STORE_DIRS = {'A': 'recovery_formal_20261203/A',
              **{f'{m}{s}': f'phase2_b128_20261205/{m}_lr{LR[m]}_seed{s}' for m in 'BC' for s in SELECTOR_SEEDS}}
SCORE_FILES = {'A': 'A_per_origin_scores.csv',
               **{f'{m}{s}': f'{m}_lr{LR[m]}_seed{s}_per_origin_scores.csv' for m in 'BC' for s in SELECTOR_SEEDS}}
REPORTS = ['v2/PHASE_2_B128_REPORT_20261205.md', 'v2/PHASE_3A_RECOVERY_REPORT_20261205.md',
           'v2/PHASE3A_READONLY_SELECTOR_REVIEW_20261205.md', 'v2/PHASE_3A_D_SELECTOR_DIAGNOSTICS_REPORT_20261205.md',
           'v2/PHASE3A_D_SUPPLEMENTARY_PROTOCOL_20261205.md', 'v2/HOLDOUT_ISOLATION_INCIDENT_20261203.md',
           'v2/PHASE3A_GUARD_TEST_FAILURE_20261205.md']
SELECTOR_SOURCE = ['dgp_extension/v2/selector.py', 'dgp_extension/v2/phase3a_v2.py', 'dgp_extension/v2/phase3a_finalize.py']
SELECTOR_FROZEN = ['freeze_manifest.json', 'post_finalization_integrity.json', 'PROPOSED_PHASE3B_CONFIGURATION.json']
SELECTOR_RESULTS = ['selection_trace.csv', 'paired_comparisons.csv', 'static_best.json', 'phase3b_initial_score_history.json',
                    'common_origin_metrics.csv', 'seed_summary.csv', 'selection_frequencies.csv', 'verification.json']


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
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def writejson(path, obj):
    with open(path, 'x', encoding='utf-8') as f:
        json.dump(obj, f, indent=2, allow_nan=False); f.write('\n')


def research_rel(store_relpath):
    return 'dgp_extension\\results\\v2\\' + store_relpath.replace('/', '\\')


class Bundle:
    def __init__(self, out):
        self.out = out; self.files = []

    def copy(self, src, rel, classification, expected=None):
        digest = sha(src)
        if expected is not None and digest != expected:
            raise ValueError(f'Source hash mismatch: {src}')
        dest = self.out / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        with open(src, 'rb') as a, open(dest, 'xb') as b:
            shutil.copyfileobj(a, b)
        if sha(dest) != digest:
            raise ValueError(f'Copy hash mismatch: {rel}')
        self.files.append({'path': rel, 'bytes': dest.stat().st_size, 'sha256': digest, 'classification': classification,
                           'source': Path(src).resolve().relative_to(R).as_posix()})

    def record(self, rel, classification, source=None):
        p = self.out / rel
        self.files.append({'path': rel, 'bytes': p.stat().st_size, 'sha256': sha(p), 'classification': classification,
                           'source': source})


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', type=Path, required=True); a = ap.parse_args()
    t0 = time.perf_counter()
    a.out.mkdir(parents=False, exist_ok=False)
    out = a.out; b = Bundle(out)
    for d in ('manifests', 'restricted/abc_scores', 'restricted/selector_results', 'selector/source', 'selector/frozen', 'models', 'reports'):
        (out / d).mkdir(parents=True)
    checks = {}

    # 1. Official Phase 2 manifest, model hashes and staged data.
    frozen = json.loads((F / 'frozen_manifest.json').read_text(encoding='utf-8'))
    assert frozen['selected_rates'] == {'B': 0.0005, 'C': 0.001}
    assert sha(F / 'path_manifest.csv') == frozen['paths_manifest_sha256']
    assert sha(STAGE) == frozen['staged_data_sha256']
    model_sha = {'A': frozen['A']['sha256']}
    assert sha(R / frozen['A']['fit_path'].replace('\\', '/')) == model_sha['A']
    for e in frozen['neural']:
        cid = f"{e['model']}{e['seed']}"
        assert e['learning_rate'] == LR[e['model']]
        assert sha(R / e['checkpoint'].replace('\\', '/') / 'weights.weights.h5') == e['checkpoint_sha256']
        model_sha[cid] = e['checkpoint_sha256']
    assert sorted(model_sha) == sorted(ABC_CANDIDATES)
    checks['model_hashes'] = model_sha

    # 2. Phase 3A freeze: source/result hashes and model identity.
    freeze = json.loads((P3F / 'freeze_manifest.json').read_text(encoding='utf-8'))
    for rel, h in freeze['source_hashes'].items():
        assert sha(R / rel.replace('\\', '/')) == h, rel
    assert freeze['A']['sha256'] == model_sha['A']
    assert {f"{m['model']}{m['seed']}": m['checkpoint_sha256'] for m in freeze['models']} == {k: v for k, v in model_sha.items() if k != 'A'}
    integ = json.loads((P3F / 'post_finalization_integrity.json').read_text(encoding='utf-8'))
    assert integ['model_hashes'] == model_sha and integ['forecast_files'] == 4746
    cfg = freeze['configuration']
    assert cfg['window'] == WINDOW == 20 and tuple(cfg['candidates']) == CANDIDATES and cfg['within_path_switching'] is False
    checks['phase3a_source_hashes_verified'] = len(freeze['source_hashes'])

    # 3. Staged development data (949 rows; no holdout).
    rows = read(STAGE); assert len(rows) == 949
    dates = [x['date'] for x in rows]; ret = np.array([float(x['log_return']) for x in rows])
    close = np.array([float(x['adjusted_close']) for x in rows])
    assert dates[711] == '2015-12-30' and dates[712] == '2015-12-31' and dates[-1] == '2016-12-07'
    assert all(rows[k]['previous_date'] == dates[k - 1] for k in range(1, 949))
    close_return_gap = float(np.max(np.abs(np.log(close[1:] / close[:-1]) - ret[1:])))
    checks['staged_close_vs_return_max_abs_diff'] = close_return_gap
    assert close_return_gap < 1e-10
    val = ret[712:]; assert len(val) == 237

    # 4. Every official ABC artifact: hash, size, metadata, dates, identity, shape, realized target.
    manifest = {x['path']: x for x in read(F / 'path_manifest.csv')}
    scores = {cid: {(int(x['horizon']), int(x['origin_index'])): x for x in read(F / name)} for cid, name in SCORE_FILES.items()}
    realized = {}
    abc_rows = []
    for cid in ABC_CANDIDATES:
        model = cid[0]; seed = None if cid == 'A' else int(cid[1:])
        assert len(scores[cid]) == 678
        for h in HORIZONS:
            for i in range(237 - h + 1):
                rel = f'{STORE_DIRS[cid]}/h{h}/origin_{i:03d}.npz'
                m = manifest[research_rel(rel)]; p = V2 / rel
                digest = sha(p); size = p.stat().st_size
                assert digest == m['sha256'] and size == int(m['bytes']), rel
                with np.load(p, allow_pickle=False) as z:
                    assert set(z.files) == {'paths', 'metadata'}
                    arr = z['paths']; meta = json.loads(str(z['metadata']))
                shape = (10000, h + 1) if model == 'A' else (10000, h)
                assert arr.shape == shape and arr.dtype == np.float64 and np.isfinite(arr).all(), rel
                if model == 'A':
                    assert meta['representation'] == 'prices' and np.all(arr > 0) and np.all(arr[:, 0] == 100.0)
                    assert meta['identity']['fit_sha256'] == model_sha['A']
                else:
                    assert meta['representation'] == 'decimal_log_returns'
                    assert meta['identity']['checkpoint_sha256'] == model_sha[cid] and meta['identity']['seed'] == seed
                    assert meta['identity']['learning_rate'] == LR[model]
                assert (meta['model'], meta['horizon'], meta['origin_index'], meta['paths_count']) == (model, h, i, 10000)
                assert (meta['origin_date'], meta['target_start_date'], meta['target_end_date']) == (dates[711 + i], dates[712 + i], dates[711 + i + h])
                assert meta['return_units'] == 'decimal log return' and 712 + i + h <= 949
                s = scores[cid][h, i]
                assert meta['realized'] == float(s['realized']) and abs(meta['realized'] - float(val[i:i + h].sum())) < 1e-14
                assert s['origin_date'] == dates[711 + i] and s['target_end_date'] == dates[711 + i + h]
                if (h, i) in realized:
                    assert realized[h, i] == meta['realized']
                realized[h, i] = meta['realized']
                abc_rows.append({'candidate_id': cid, 'model': model, 'seed': '' if seed is None else seed,
                                 'learning_rate': '' if seed is None else LR[model], 'model_sha256': model_sha[cid],
                                 'horizon': h, 'origin_index': i, 'origin_date': dates[711 + i],
                                 'information_cutoff_date': dates[711 + i], 'target_start_date': dates[712 + i],
                                 'target_end_date': dates[711 + i + h], 'representation': meta['representation'],
                                 'paths_count': 10000, 'array_shape': f'{shape[0]}x{shape[1]}', 'store_relpath': rel,
                                 'bytes': size, 'sha256': digest})
        print('verified', cid, flush=True)
    assert len(abc_rows) == 4746
    by_key = {(r['candidate_id'], r['horizon'], r['origin_index']): r for r in abc_rows}

    # 5. Origin metadata: cutoff, trailing 20-day volatility (ddof=0), origin close, realized targets.
    origin_rows = []
    for i in range(237):
        window = ret[692 + i:712 + i]; assert len(window) == 20
        vol = float(np.std(window))
        assert vol == float(features(ret[:712 + i])[0, -1])   # identical to the neural feature definition
        rec = {'origin_index': i, 'origin_date': dates[711 + i], 'information_cutoff_date': dates[711 + i],
               'trailing_vol_window_first_date': dates[692 + i], 'trailing_vol_window_last_date': dates[711 + i],
               'trailing_vol_20d': repr(vol), 'origin_adjusted_close': repr(float(close[711 + i]))}
        for h in HORIZONS:
            rec[f'realized_h{h}'] = repr(realized[h, i]) if (h, i) in realized else ''
        origin_rows.append(rec)

    # 6. Model S references from the frozen trace, re-derived with the frozen selector.
    trace = {(int(x['seed']), int(x['origin_index'])): x for x in read(P3 / 'selection_trace.csv')}
    paired = {(int(x['seed']), int(x['horizon']), int(x['origin_index'])): x for x in read(P3 / 'paired_comparisons.csv')}
    assert len(trace) == 651 and len(paired) == 1854
    s_rows = []
    for s in SELECTOR_SEEDS:
        cmap = selector_candidates(s)
        hist = {k: [float(scores[cmap[k]][1, i]['crps']) for i in range(237)] for k in CANDIDATES}
        chosen = {}
        for i in range(WINDOW, 237):
            pick, means = decision(hist, i); t = trace[s, i]
            assert pick == t['selected'] and all(means[k] == float(t['mean_' + k]) for k in CANDIDATES)
            assert t['score_window_first_target'] == dates[712 + i - WINDOW] and t['score_window_last_target'] == dates[711 + i]
            assert t['origin_date'] == dates[711 + i] and t['selected_one_day_artifact'] == research_rel(f'{STORE_DIRS[cmap[pick]]}/h1/origin_{i:03d}.npz')
            chosen[i] = pick
        for h in HORIZONS:
            for i in range(WINDOW, 237 - h + 1):
                cid = cmap[chosen[i]]; ref = by_key[cid, h, i]; pr = paired[s, h, i]
                assert pr['selected'] == chosen[i] and pr['selected_artifact'] == research_rel(ref['store_relpath'])
                assert float(pr['S']) == float(scores[cid][h, i]['crps'])
                for k in CANDIDATES:
                    assert float(pr[k]) == float(scores[cmap[k]][h, i]['crps'])
                s_rows.append({'selector_id': f'S{s}', 'selector_seed': s, 'candidate_set': '|'.join(cmap.values()),
                               'horizon': h, 'origin_index': i, 'origin_date': ref['origin_date'],
                               'information_cutoff_date': ref['information_cutoff_date'],
                               'target_start_date': ref['target_start_date'], 'target_end_date': ref['target_end_date'],
                               'score_window_first_target_date': dates[712 + i - WINDOW],
                               'score_window_last_target_date': dates[711 + i], 'score_window_length': WINDOW,
                               'selected_model': chosen[i], 'selected_candidate_id': cid,
                               'store_relpath': ref['store_relpath'], 'bytes': ref['bytes'], 'sha256': ref['sha256']})
    abc_check = [dict(r, seed=None if r['seed'] == '' else r['seed']) for r in abc_rows]
    check_manifest_counts(abc_check, s_rows)
    for h in HORIZONS:
        sets = [[r['origin_date'] for r in s_rows if r['selector_seed'] == s and r['horizon'] == h] for s in SELECTOR_SEEDS]
        assert sets[0] == sets[1] == sets[2]
    checks['selector_references'] = {f'S{s}': {str(h): sum(1 for r in s_rows if r['selector_seed'] == s and r['horizon'] == h) for h in HORIZONS} for s in SELECTOR_SEEDS}
    checks['selector_total_references'] = len(s_rows)
    checks['selector_unique_artifacts_referenced'] = len({r['store_relpath'] for r in s_rows})
    checks['selector_selected_counts'] = {f'S{s}': {k: sum(1 for r in s_rows if r['selector_seed'] == s and r['horizon'] == 1 and r['selected_model'] == k) for k in CANDIDATES} for s in SELECTOR_SEEDS}

    writecsv(out / 'manifests/abc_forecast_manifest.csv', abc_rows); b.record('manifests/abc_forecast_manifest.csv', 'manifest_candidate')
    writecsv(out / 'manifests/s_forecast_references.csv', s_rows); b.record('manifests/s_forecast_references.csv', 'manifest_candidate')
    writecsv(out / 'restricted/origin_metadata.csv', origin_rows); b.record('restricted/origin_metadata.csv', 'restricted_realized_and_index_data', STAGE.relative_to(R).as_posix())

    # 7. Copies: selector source/config/traces, score tables, reports, models (+ portable weights).
    for rel in SELECTOR_SOURCE:
        b.copy(R / rel, f'selector/source/{Path(rel).name}', 'code_candidate', freeze['source_hashes'].get(rel.replace('/', '\\')))
    for name in SELECTOR_FROZEN:
        b.copy(P3F / name, f'selector/frozen/{name}', 'selector_metadata_review_required')
    for name in SELECTOR_RESULTS:
        expected = freeze['source_hashes'].get(f'dgp_extension\\results\\v2\\phase3a_recovery_formal_20261205\\{name}')
        b.copy(P3 / name, f'restricted/selector_results/{name}', 'restricted_realized_scores', expected)
    selector_config = {'selector': 'Original frozen Model S (Phase 3A, 2026-12-05); unchanged',
                       'candidates': list(CANDIDATES), 'window': WINDOW, 'metric': cfg['metric'], 'tie_order': cfg['tie_order'],
                       'eligibility': cfg['missing'], 'within_path_switching': False,
                       'decision_rule': 'At origin i, select argmin over A/B/C of the mean of one-day CRPS for origins i-20..i-1 (all completed by the cutoff); apply the selection to every horizon at origin i.',
                       'seed_mapping': {f'S{s}': selector_candidates(s) for s in SELECTOR_SEEDS},
                       'reference_counts_per_seed': {str(h): n for h, n in EXPECTED_S_PER_SEED.items()},
                       'static_best_on_validation': json.loads((P3 / 'static_best.json').read_text(encoding='utf-8')),
                       'freeze_manifest_sha256': sha(P3F / 'freeze_manifest.json'),
                       'source_sha256': {Path(k).name: v for k, v in freeze['source_hashes'].items() if k.endswith('.py')},
                       'evidence_note': 'Development-validation only. S did not consistently outperform C (C beat S at 5 and 30 days in all seeds) and had negative oracle capture versus the ex-post best fixed candidate in all nine seed/horizon cases.'}
    writejson(out / 'selector/selector_config.json', selector_config); b.record('selector/selector_config.json', 'selector_metadata_review_required')
    for cid, name in SCORE_FILES.items():
        b.copy(F / name, f'restricted/abc_scores/{name}', 'restricted_realized_scores')
    b.copy(F / 'frozen_manifest.json', 'manifests/phase2_frozen_manifest.json', 'manifest_review_required')
    for rel in REPORTS:
        b.copy(DOCS / rel, f'reports/{Path(rel).name}', 'report_review_required')
    b.copy(R / frozen['A']['fit_path'].replace('\\', '/'), 'models/A/A_fit.json', 'model_restricted', model_sha['A'])
    parity = {}
    for e in frozen['neural']:
        cid = f"{e['model']}{e['seed']}"; cp = R / e['checkpoint'].replace('\\', '/')
        b.copy(cp / 'weights.weights.h5', f'models/{cid}/weights.weights.h5', 'model_restricted', e['checkpoint_sha256'])
        b.copy(cp / 'training.json', f'models/{cid}/training.json', 'model_restricted')
        b.copy(cp / 'batch_audit.json', f'models/{cid}/batch_audit.json', 'model_metadata')
        meta = json.loads((cp / 'training.json').read_text(encoding='utf-8'))
        assert meta['checkpoint_sha256'] == e['checkpoint_sha256'] and meta['training_samples'] == 692
        net = build_model(e['model'], e['seed'], 1e-5); net.load_weights(cp / 'weights.weights.h5'); w = net.get_weights()
        assert len(w) == 6 and all(x.dtype == np.float32 for x in w)
        with open(out / f'models/{cid}/weights.npz', 'xb') as f:
            np.savez(f, **dict(zip(WEIGHT_KEYS, w)))
        b.record(f'models/{cid}/weights.npz', 'model_restricted', f"{e['checkpoint']}/weights.weights.h5 (exported)")
        with np.load(out / f'models/{cid}/weights.npz', allow_pickle=False) as z:
            w2 = [z[k] for k in WEIGHT_KEYS]
        assert all(np.array_equal(x, y) and x.dtype == y.dtype for x, y in zip(w, w2))
        args = (e['model'], meta['feature_mean'], meta['feature_std'], meta['fixed_mean_decimal'], meta['nu'])
        original = NeuralGenerator(args[0], w, *args[1:]); portable = PortableNeuralGenerator(args[0], w2, *args[1:])
        rng = np.random.default_rng(np.random.SeedSequence([20261205, e['seed'], ord(e['model'])]))
        histories = rng.standard_t(5, size=(512, 20)) * 0.01   # synthetic histories only
        m0, s0 = original.predict(histories); m1, s1 = portable.predict(histories)
        assert np.array_equal(m0, m1) and np.array_equal(s0, s1)
        with open(out / f'models/{cid}/synthetic_parity_reference.npz', 'xb') as f:
            np.savez(f, histories=histories, mean=m0, std=s0)
        b.record(f'models/{cid}/synthetic_parity_reference.npz', 'model_test_fixture')
        parity[cid] = {'weights_bitwise_equal_to_keras_checkpoint': True, 'synthetic_rows': 512, 'predict_bitwise_equal_to_original': True}
    checks['portable_neural_parity_research_env'] = parity
    checks['numpy'] = np.__version__
    checks['seconds'] = time.perf_counter() - t0
    writejson(out / 'build_verification.json', checks); b.record('build_verification.json', 'verification_record')

    totals = {}
    for f in b.files:
        totals[f['classification']] = totals.get(f['classification'], 0) + f['bytes']
    s_only = [f for f in b.files if f['path'].startswith(('selector/', 'restricted/selector_results/')) or f['path'] == 'manifests/s_forecast_references.csv']
    bundle = {'bundle': 'Local private ABCS collaboration bundle (NOT approved for sharing or publication)',
              'created_by': 'abc_integration.tools.build_private_bundle', 'store_layout': 'paths relative to an artifact store laid out like dgp_extension/results/v2',
              'simulation_paths_copied': False, 'files': b.files, 'bytes_by_classification': totals,
              'model_s_additional_bytes': sum(f['bytes'] for f in s_only), 'model_s_files': len(s_only),
              'referenced_store_artifacts': len(abc_rows), 'referenced_store_bytes': sum(r['bytes'] for r in abc_rows)}
    writejson(out / 'bundle_manifest.json', bundle)
    print(json.dumps({'files': len(b.files), 'bytes_by_classification': totals, 'model_s_additional_bytes': bundle['model_s_additional_bytes'],
                      'selector_references': len(s_rows), 'abc_artifacts': len(abc_rows), 'seconds': checks['seconds']}, indent=1), flush=True)


if __name__ == '__main__':
    main()
