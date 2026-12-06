"""Stage exactly the 4,746 official daily forecast artifacts for approved private sharing.

Research-side, guarded. With --dry-run nothing is copied: every source hash is verified and the
destination free space is checked. Without --dry-run, files are copied with exclusive create into a
destination that must not yet exist, and every copy is re-hashed. Never uploads anything.

    python -m dgp_extension.v2.isolation_guard --audit-log <new log> -- \
        abc_integration.tools.stage_daily_paths --manifest <package>/06_path_references/daily_path_manifest.csv \
        --dest <new folder> [--dry-run] --summary <new json>
"""
from dgp_extension.v2 import isolation_guard as guard
guard.install()

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path

from abc_integration.manifests import resolve

STORE = guard.ROOT / 'dgp_extension' / 'results' / 'v2'


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', type=Path, required=True); ap.add_argument('--dest', type=Path, required=True)
    ap.add_argument('--summary', type=Path, required=True); ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()
    if a.summary.exists():
        raise FileExistsError(a.summary)
    with open(a.manifest, encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 4746 and len({r['relative_path'] for r in rows}) == 4746
    total = sum(int(r['bytes']) for r in rows)
    for r in rows:
        src = resolve(STORE, r['relative_path'])
        assert src.stat().st_size == int(r['bytes']) and sha(src) == r['sha256'], r['relative_path']
    probe = a.dest if a.dest.exists() else a.dest.parent
    free = shutil.disk_usage(probe).free
    out = {'artifacts': len(rows), 'bytes': total, 'all_source_hashes_verified': True, 'destination_free_bytes': free,
           'sufficient_space': free > total * 1.05, 'dry_run': a.dry_run, 'copied': 0}
    if not a.dry_run:
        assert out['sufficient_space']
        a.dest.mkdir(parents=False, exist_ok=False)
        for r in rows:
            src = resolve(STORE, r['relative_path']); dst = resolve(a.dest, r['relative_path'])
            dst.parent.mkdir(parents=True, exist_ok=True)
            with open(src, 'rb') as s, open(dst, 'xb') as d:
                shutil.copyfileobj(s, d, 1 << 20)
            assert sha(dst) == r['sha256']
            out['copied'] += 1
    with open(a.summary, 'x', encoding='utf-8') as f:
        json.dump(out, f, indent=2); f.write('\n')
    print(json.dumps(out), flush=True)


if __name__ == '__main__':
    main()
