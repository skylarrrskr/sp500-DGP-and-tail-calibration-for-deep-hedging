"""Plan, verify and (only after approval) stage the CSCD92 ABCS team handoff folder.

Research-side, guarded. Two modes:

  plan     verify every source hash and the sharing rules; write SHARING_MANIFEST.json, the README
           and a check summary into a NEW local proposal directory; optionally build a tiny loader
           check store. Copies nothing into the destination.
  execute  (owner approval required) re-run every plan check, require the proposal manifest to
           match, then copy into a destination that must not exist, with exclusive create and
           post-copy hash verification. Never uploads, shares or creates links itself.

    python -m dgp_extension.v2.isolation_guard --audit-log <new log> -- abc_integration.tools.stage_team_handoff \
        --package <ABCS_Tail_Calibration_20261205> --proposal <new or existing proposal dir> --mode plan|execute \
        [--dest <new handoff folder>] [--loader-check <new dir>] --summary <new json>
"""
from dgp_extension.v2 import isolation_guard as guard
guard.install()

import argparse
import csv
import hashlib
import json
import re
import shutil
from pathlib import Path, PurePosixPath

import numpy as np

import abc_integration
from abc_integration.manifests import resolve

STORE = guard.ROOT / 'dgp_extension' / 'results' / 'v2'
README_SRC = Path(abc_integration.__file__).resolve().parent / 'package_docs' / 'TEAM_HANDOFF_README.md'
CAL, DAILY = '01_Tail_Calibration_Data', '02_Full_Daily_Paths'
OFFICIAL_DIRS = ('recovery_formal_20261203/A/', *(f'phase2_b128_20261205/{m}_lr{lr}_seed{s}/' for m, lr in (('B', '0.0005'), ('C', '0.001')) for s in (101, 202, 303)))
LAST_DEV_DATE, FIRST_VAL_ORIGIN = '2016-12-07', '2015-12-30'
FORBIDDEN_NAME = re.compile(r'superseded|build1|audit|\.jsonl$|_access\.json$|\.h5$|/train/|sp500|b_lr0\.001_|c_lr0\.0005_|phase12_|smoke|private_bundle|codex|\.env$|credential', re.I)
ABS_PATH = re.compile(r'(?<![A-Za-z0-9])[A-Za-z]:[\\/]|[\\/]Users[\\/]|OneDrive - ')
SECRET = re.compile(r'ghp_[A-Za-z0-9]{20,}|github_pat_|BEGIN [A-Z ]*PRIVATE KEY|password\s*[=:]|api[_-]?key\s*[=:]|token\s*[=:]\s*\S{12,}', re.I)
DATE = re.compile(r'\b(\d{4}-\d{2}-\d{2})\b')


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def plan(pkg):
    """Return the planned entries (dest relpath, source, bytes, sha256, group) and the check record."""
    checks = {}; entries = []
    man = json.loads((pkg / 'manifest.json').read_text(encoding='utf-8'))
    present = {p.relative_to(pkg).as_posix() for p in pkg.rglob('*') if p.is_file()} - {'manifest.json'}
    assert present == {f['path'] for f in man['files']}, 'package contents differ from its manifest'
    for f in man['files']:
        src = pkg / f['path']; assert src.stat().st_size == f['bytes'] and sha(src) == f['sha256'], f['path']
        entries.append({'dest': f'{CAL}/{f["path"]}', 'src': src, 'bytes': f['bytes'], 'sha256': f['sha256'], 'group': 'calibration_package'})
    m = pkg / 'manifest.json'
    entries.append({'dest': f'{CAL}/manifest.json', 'src': m, 'bytes': m.stat().st_size, 'sha256': sha(m), 'group': 'calibration_package'})
    checks['calibration_files_hash_verified'] = len(man['files']) + 1
    # Daily paths: only the 4,746 official artifacts, verified by hash and metadata.
    with open(pkg / '06_path_references/daily_path_manifest.csv', encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 4746 and len({r['relative_path'] for r in rows}) == 4746
    max_target = ''
    for r in rows:
        rel = r['relative_path']; assert rel.startswith(OFFICIAL_DIRS) and re.fullmatch(r'.*/h(1|5|30)/origin_\d{3}\.npz', rel), rel
        src = resolve(STORE, rel); assert src.stat().st_size == int(r['bytes']) and sha(src) == r['sha256'], rel
        with np.load(src, allow_pickle=False) as z:
            assert set(z.files) == {'paths', 'metadata'}
            meta = json.loads(str(z['metadata']))
        ident = meta['identity'].get('fit_sha256') or meta['identity'].get('checkpoint_sha256')
        assert ident == r['model_sha256'] and meta['target_end_date'] == r['target_end_date'] and meta['origin_date'] == r['origin_date']
        assert FIRST_VAL_ORIGIN <= meta['origin_date'] and meta['target_end_date'] <= LAST_DEV_DATE
        max_target = max(max_target, meta['target_end_date'])
        entries.append({'dest': f'{DAILY}/{rel}', 'src': src, 'bytes': int(r['bytes']), 'sha256': r['sha256'], 'group': 'daily_paths'})
    checks['daily_paths'] = {'files': len(rows), 'bytes': sum(int(r['bytes']) for r in rows), 'max_target_end_date': max_target}
    entries.append({'dest': 'TEAM_HANDOFF_README.md', 'src': README_SRC, 'bytes': README_SRC.stat().st_size, 'sha256': sha(README_SRC), 'group': 'documentation'})
    dests = [e['dest'] for e in entries]; assert len(set(dests)) == len(dests)
    # Exclusion rules on every planned path.
    bad = [d for d in dests if FORBIDDEN_NAME.search(d)]
    assert not bad, bad[:5]
    checks['forbidden_name_hits'] = 0
    # Text files: no absolute paths or secrets; data-file dates never beyond the development period.
    text_hits = []; late = []
    for e in entries:
        if e['group'] == 'daily_paths' or not e['dest'].endswith(('.md', '.py', '.json', '.csv')):
            continue
        txt = Path(e['src']).read_text(encoding='utf-8')
        if ABS_PATH.search(txt) or SECRET.search(txt):
            text_hits.append(e['dest'])
        if e['dest'].endswith(('.csv', '.json')) and not e['dest'].endswith('selector_config.json'):
            late += [(e['dest'], d) for d in set(DATE.findall(txt)) if d > LAST_DEV_DATE]
    assert not text_hits, text_hits
    assert not late, late[:5]
    for p in sorted((pkg).rglob('*.npz')):
        with np.load(p, allow_pickle=False) as z:
            for k in z.files:
                assert z[k].dtype != object
                if k.endswith('_dates'):
                    values = [str(x) for x in z[k].ravel()]
                    assert max(values) <= LAST_DEV_DATE and min(values) >= FIRST_VAL_ORIGIN, (p.name, k)
    checks['text_files_absolute_path_or_secret_hits'] = 0
    checks['dates_beyond_2016_12_07_in_data_files'] = 0
    # Model S references resolve inside the proposed daily-path folder (no S copies).
    daily = {e['dest'][len(DAILY) + 1:] for e in entries if e['group'] == 'daily_paths'}
    with open(pkg / '06_path_references/s_forecast_references.csv', encoding='utf-8', newline='') as f:
        srefs = list(csv.DictReader(f))
    assert len(srefs) == 1854 and all(r['store_relpath'] in daily for r in srefs)
    s_rows = 0
    for s in (101, 202, 303):
        with np.load(pkg / f'01_common_origins_188/S{s}.npz', allow_pickle=False) as z:
            arts = [str(x) for x in z['source_artifact']]
        assert all(a in daily for a in arts); s_rows += len(arts)
    checks['s_references_resolving_in_02_Full_Daily_Paths'] = {'reference_manifest_rows': len(srefs), 's_npz_rows': s_rows,
                                                               'distinct_daily_files': len({r['store_relpath'] for r in srefs})}
    checks['total_files'] = len(entries); checks['total_bytes'] = sum(e['bytes'] for e in entries)
    return entries, checks


def sharing_manifest(entries, checks):
    return {'folder': 'CSCD92_ABCS_Team_Handoff', 'status': 'proposal; restricted team data; share only after owner approval',
            'layout': {CAL: 'verified ABCS_Tail_Calibration_20261205 package (final build)', DAILY: '4,746 official frozen daily forecast artifacts; store root for source_artifact paths'},
            'files': [{'path': e['dest'], 'bytes': e['bytes'], 'sha256': e['sha256'], 'group': e['group']} for e in entries],
            'checks': checks}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--package', type=Path, required=True); ap.add_argument('--proposal', type=Path, required=True)
    ap.add_argument('--mode', choices=('plan', 'execute'), required=True); ap.add_argument('--dest', type=Path)
    ap.add_argument('--loader-check', type=Path); ap.add_argument('--summary', type=Path, required=True)
    a = ap.parse_args()
    if a.summary.exists():
        raise FileExistsError(a.summary)
    entries, checks = plan(a.package)
    man = sharing_manifest(entries, checks); text = json.dumps(man, indent=2) + '\n'
    out = {'mode': a.mode, 'checks': checks}
    if a.mode == 'plan':
        a.proposal.mkdir(parents=False, exist_ok=False)
        with open(a.proposal / 'SHARING_MANIFEST.json', 'x', encoding='utf-8') as f:
            f.write(text)
        with open(README_SRC, 'rb') as s, open(a.proposal / 'TEAM_HANDOFF_README.md', 'xb') as d:
            shutil.copyfileobj(s, d)
        if a.dest is not None:
            probe = a.dest if a.dest.exists() else a.dest.parent
            out['destination'] = {'exists': a.dest.exists(), 'free_bytes': shutil.disk_usage(probe).free,
                                  'required_bytes': checks['total_bytes'] + len(text.encode())}
        if a.loader_check is not None:   # tiny store with the proposed layout, for loader verification only
            a.loader_check.mkdir(parents=False, exist_ok=False); copied = []
            for s in (101, 202, 303):
                with np.load(a.package / f'01_common_origins_188/S{s}.npz', allow_pickle=False) as z:
                    rel, h = str(z['source_artifact'][0]), str(z['source_artifact_sha256'][0])
                dst = a.loader_check / DAILY / PurePosixPath(rel)
                if not dst.exists():
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    with open(resolve(STORE, rel), 'rb') as src_f, open(dst, 'xb') as d:
                        shutil.copyfileobj(src_f, d)
                    assert sha(dst) == h; copied.append(rel)
            out['loader_check_files'] = copied
    else:
        assert a.dest is not None and not a.dest.exists() and a.dest.parent.exists()
        assert (a.proposal / 'SHARING_MANIFEST.json').read_text(encoding='utf-8') == text, 'proposal manifest is stale'
        assert sha(a.proposal / 'TEAM_HANDOFF_README.md') == sha(README_SRC)
        assert shutil.disk_usage(a.dest.parent).free > checks['total_bytes'] * 1.05
        a.dest.mkdir(parents=False, exist_ok=False)
        for e in entries:
            dst = a.dest / PurePosixPath(e['dest']); dst.parent.mkdir(parents=True, exist_ok=True)
            with open(e['src'], 'rb') as s, open(dst, 'xb') as d:
                shutil.copyfileobj(s, d, 1 << 20)
            assert dst.stat().st_size == e['bytes'] and sha(dst) == e['sha256'], e['dest']
        with open(a.dest / 'SHARING_MANIFEST.json', 'x', encoding='utf-8') as f:
            f.write(text)
        present = {p.relative_to(a.dest).as_posix() for p in a.dest.rglob('*') if p.is_file()}
        assert present == {e['dest'] for e in entries} | {'SHARING_MANIFEST.json'}
        out['copied_files'] = len(entries) + 1
    with open(a.summary, 'x', encoding='utf-8') as f:
        json.dump(out, f, indent=2, default=str); f.write('\n')
    print(json.dumps(out, indent=1, default=str), flush=True)


if __name__ == '__main__':
    main()
