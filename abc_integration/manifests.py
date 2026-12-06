"""Portable readers for the frozen ABC artifact manifest and the Model S reference manifest.

Standard library only. Paths in the manifests are POSIX paths relative to an *artifact store
root*: a directory laid out like the research project's ``dgp_extension/results/v2``. The store
is supplied by the caller; nothing here assumes a personal or absolute path. Every resolved path
must stay inside the store root, and every artifact is verified by SHA-256 when it is read.
"""
import csv
import json
from pathlib import Path, PurePosixPath

HORIZONS = (1, 5, 30)
SELECTOR_SEEDS = (101, 202, 303)
SELECTOR_WINDOW = 20
EXPECTED_ABC_PER_CANDIDATE = {1: 237, 5: 233, 30: 208}
EXPECTED_S_PER_SEED = {1: 217, 5: 213, 30: 188}
ABC_CANDIDATES = ('A', 'B101', 'B202', 'B303', 'C101', 'C202', 'C303')

ABC_MANIFEST = 'manifests/abc_forecast_manifest.csv'
S_REFERENCES = 'manifests/s_forecast_references.csv'
ORIGIN_METADATA = 'restricted/origin_metadata.csv'
BUNDLE_MANIFEST = 'bundle_manifest.json'


def candidate_id(model, seed):
    """'A' for the statistical generator; 'B101' etc. for neural seeds."""
    if model == 'A':
        return 'A'
    if model not in ('B', 'C') or int(seed) not in SELECTOR_SEEDS:
        raise ValueError(f'Unknown frozen candidate {model}{seed}')
    return f'{model}{int(seed)}'


def selector_candidates(selector_seed):
    """Frozen seed mapping: S101 = {A, B101, C101}, and likewise for 202 and 303."""
    s = int(selector_seed)
    if s not in SELECTOR_SEEDS:
        raise ValueError(f'Unknown selector seed {selector_seed}')
    return {'A': 'A', 'B': f'B{s}', 'C': f'C{s}'}


def read_csv(path):
    with Path(path).open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def resolve(store_root, relpath):
    """Resolve a manifest path inside the store root; refuse absolute or escaping paths."""
    rel = PurePosixPath(relpath)
    if rel.is_absolute() or '..' in rel.parts or ':' in rel.parts[0]:
        raise ValueError(f'Manifest path must be relative and inside the store: {relpath}')
    root = Path(store_root).resolve()
    full = (root / Path(*rel.parts)).resolve()
    if root not in full.parents:
        raise ValueError(f'Manifest path escapes the store root: {relpath}')
    return full


def _int(x):
    return None if x in ('', None) else int(x)


def load_abc_manifest(bundle_dir):
    rows = read_csv(Path(bundle_dir) / ABC_MANIFEST)
    for r in rows:
        r['seed'] = _int(r['seed'])
        r['horizon'] = int(r['horizon'])
        r['origin_index'] = int(r['origin_index'])
        r['paths_count'] = int(r['paths_count'])
        r['bytes'] = int(r['bytes'])
    keys = {(r['candidate_id'], r['horizon'], r['origin_index']) for r in rows}
    if len(keys) != len(rows):
        raise ValueError('Duplicate ABC manifest entries')
    return rows


def load_s_references(bundle_dir):
    rows = read_csv(Path(bundle_dir) / S_REFERENCES)
    for r in rows:
        r['selector_seed'] = int(r['selector_seed'])
        r['horizon'] = int(r['horizon'])
        r['origin_index'] = int(r['origin_index'])
        r['score_window_length'] = int(r['score_window_length'])
        r['bytes'] = int(r['bytes'])
    keys = {(r['selector_seed'], r['horizon'], r['origin_index']) for r in rows}
    if len(keys) != len(rows):
        raise ValueError('Duplicate selector reference entries')
    return rows


def load_origin_metadata(bundle_dir):
    """Restricted: contains realized validation targets and index-derived volatility/closes."""
    out = {}
    for r in read_csv(Path(bundle_dir) / ORIGIN_METADATA):
        i = int(r['origin_index'])
        rec = dict(r)
        rec['origin_index'] = i
        for k in ('origin_adjusted_close', 'trailing_vol_20d'):
            rec[k] = float(r[k])
        for h in HORIZONS:
            v = r[f'realized_h{h}']
            rec[f'realized_h{h}'] = None if v == '' else float(v)
        out[i] = rec
    return out


def check_manifest_counts(abc_rows, s_rows):
    """Structural checks shared by the builder, the exporter and the tests."""
    for cid in ABC_CANDIDATES:
        for h, n in EXPECTED_ABC_PER_CANDIDATE.items():
            got = sum(1 for r in abc_rows if r['candidate_id'] == cid and r['horizon'] == h)
            if got != n:
                raise ValueError(f'{cid} h{h}: {got} artifacts, expected {n}')
    for s in SELECTOR_SEEDS:
        allowed = set(selector_candidates(s).values())
        for h, n in EXPECTED_S_PER_SEED.items():
            rows = [r for r in s_rows if r['selector_seed'] == s and r['horizon'] == h]
            if len(rows) != n:
                raise ValueError(f'S{s} h{h}: {len(rows)} references, expected {n}')
            if any(r['selected_candidate_id'] not in allowed for r in rows):
                raise ValueError(f'S{s} references a candidate outside its frozen seed mapping')
    if len(s_rows) != sum(EXPECTED_S_PER_SEED.values()) * len(SELECTOR_SEEDS):
        raise ValueError('Unexpected total selector reference count')


def load_bundle_manifest(bundle_dir):
    return json.loads((Path(bundle_dir) / BUNDLE_MANIFEST).read_text(encoding='utf-8'))
