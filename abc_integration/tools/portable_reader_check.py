"""Cross-environment check of the standalone reader and NumPy-only neural inference.

Run under the canonical guard with an interpreter that does NOT need the research environment
(for example Python 3.12 with NumPy 2.x). Only the guard module is imported from the research
tree; the check fails if any other research module, TensorFlow or SciPy is loaded.

    python -m dgp_extension.v2.isolation_guard --audit-log <new log> -- \
        abc_integration.tools.portable_reader_check --bundle <bundle> --reference <research summary> --summary <new json>
"""
from dgp_extension.v2 import isolation_guard as guard
guard.install()

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np

from abc_integration import calibration_export as ce
from abc_integration.manifests import SELECTOR_SEEDS, load_bundle_manifest
from abc_integration.portable_neural import check_reference, load_portable_neural

STORE = guard.ROOT / 'dgp_extension' / 'results' / 'v2'


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    for k in ('--bundle', '--reference', '--summary'):
        ap.add_argument(k, type=Path, required=True)
    a = ap.parse_args()
    if a.summary.exists():
        raise FileExistsError(a.summary)
    ref = json.loads(a.reference.read_text(encoding='utf-8'))['methods']
    out = {'python': platform.python_version(), 'numpy': np.__version__, 'exports': {}, 'neural_reference_parity': {}}
    cases = [('A', lambda: ce.abc_inputs(STORE, a.bundle, 'A', 30, 'all'), 'A_h30_all'),
             ('B101', lambda: ce.abc_inputs(STORE, a.bundle, 'B101', 30, 'all'), 'B101_h30_all'),
             ('C303', lambda: ce.abc_inputs(STORE, a.bundle, 'C303', 30, 'selector_common'), 'C303_h30_selector_common')]
    cases += [(f'S{s}', (lambda s=s: ce.s_inputs(STORE, a.bundle, s, 30)), f'S{s}_h30') for s in SELECTOR_SEEDS]
    for _, build, key in cases:
        x = build()
        got = {'digest_simulated': digest(x.simulated), 'digest_realized': digest(x.realized),
               'digest_trailing_vol_20d': digest(x.trailing_vol_20d), 'digest_origin_index': digest(x.origin_index)}
        same = all(got[k] == ref[key][k] for k in got)
        out['exports'][key] = {'shape': list(x.simulated.shape), 'bitwise_equal_to_research_env_export': same}
        assert same, key
    files = {f['path']: f['sha256'] for f in load_bundle_manifest(a.bundle)['files']}
    for cid in ('B101', 'B202', 'B303', 'C101', 'C202', 'C303'):
        g = load_portable_neural(a.bundle / 'models' / cid, expected_weights_sha256=files[f'models/{cid}/weights.npz'],
                                 expected_kind=cid[0], expected_seed=int(cid[1:]))
        out['neural_reference_parity'][cid] = check_reference(g, a.bundle / 'models' / cid / 'synthetic_parity_reference.npz')
    loaded = sorted(m for m in sys.modules if m.split('.')[0] in ('dgp_extension', 'tensorflow', 'scipy', 'keras', 'sec55_sp500'))
    research = [m for m in loaded if m not in ('dgp_extension', 'dgp_extension.v2', 'dgp_extension.v2.isolation_guard')]
    out['research_or_heavy_modules_loaded'] = research
    assert not research, research
    with open(a.summary, 'x', encoding='utf-8') as f:
        json.dump(out, f, indent=2); f.write('\n')
    print(json.dumps(out, indent=1), flush=True)


if __name__ == '__main__':
    main()
