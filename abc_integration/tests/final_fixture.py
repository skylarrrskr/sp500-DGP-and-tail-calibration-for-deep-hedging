"""Synthetic six-mechanism delivery in the final layout (no real data, no personal paths)."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from abc_integration.final_generators import PATHS, HORIZON, SEEDS, all_instances

DATES = ('2000-01-03', '2000-01-04')
BASE = ('A',) + tuple(f'{m}{s}' for m in 'BC' for s in SEEDS)


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _daily(cid, k):
    level = BASE.index(cid) + 1
    base = (np.arange(PATHS, dtype=np.float64)[:, None] - PATHS / 2) * 1e-6 + 1e-4 * (level + k)
    return np.tile(base, (1, HORIZON)) + np.arange(HORIZON) * 1e-7


def build(tmp):
    root = Path(tmp) / 'delivery'
    files = []

    def add(rel):
        files.append(rel)
        return root / rel

    rng = np.random.default_rng(0)
    base_rows, daily, prices = [], {}, {}
    for k, d in enumerate(DATES):
        for cid in BASE:
            x = _daily(cid, k)
            if cid == 'A':
                arr = 100.0 * np.exp(np.column_stack((np.zeros(PATHS), np.cumsum(x, axis=1))))
                prices[cid, d] = arr
                daily[cid, d] = np.log(arr[:, 1:] / arr[:, :-1])
                rep = 'prices'
            else:
                arr = x
                daily[cid, d] = x
                rep = 'decimal_log_returns'
            rel = f'03_Full_Daily_Paths/store/{cid}/h30/origin_{k:03d}.npz'
            p = add(rel)
            p.parent.mkdir(parents=True, exist_ok=True)
            meta = dict(model=cid[0], horizon=HORIZON, origin_index=k, origin_date=d, representation=rep,
                        paths_count=PATHS, return_units='decimal log return')
            np.savez_compressed(p, paths=arr, metadata=np.array(json.dumps(meta)))
            base_rows.append(dict(candidate=cid, origin_index=k, origin_date=d, relative_path=rel, sha256=_sha(p)))
    inst_rows, maps = [], {}
    for inst in all_instances():
        if inst == 'A' or inst[0] in 'BC' and '_' not in inst:
            mech, seed, cids = (inst if inst == 'A' else inst[0]), (None if inst == 'A' else int(inst[1:])), (inst,)
        else:
            mech, seed = inst.rsplit('_', 1)[0], int(inst.rsplit('_', 1)[1])
            cids = ('A', f'B{seed}', f'C{seed}')
        terminal = np.empty((len(DATES), PATHS))
        mapping_file = ''
        if len(cids) == 3:
            rows = np.zeros((len(DATES), PATHS, 2), dtype='<u2')
            for k, d in enumerate(DATES):
                counts = (2000, 3000, 5000)
                parts = [np.column_stack((np.full(n, c, '<u2'), rng.permutation(PATHS)[:n].astype('<u2')))
                         for c, n in enumerate(counts)]
                rows[k] = np.concatenate(parts)
                terminal[k] = np.array([daily[cids[c], d][j].sum() if c else np.log(prices['A', d][j, -1] / prices['A', d][j, 0])
                                        for c, j in rows[k]])
            maps[inst] = (cids, rows)
            mapping_file = f'05_Path_Mappings/{inst}.npz'
            p = add(mapping_file)
            p.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(p, row_maps=rows, candidate_ids=np.array(cids), origin_dates=np.array(DATES))
        else:
            for k, d in enumerate(DATES):
                terminal[k] = (np.log(prices['A', d][:, -1] / prices['A', d][:, 0]) if inst == 'A'
                               else daily[inst, d].sum(axis=1))
        p = add(f'02_Tail_Calibration_Data/{inst}.npz')
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(p, simulated_returns_30d=terminal, realized_returns_30d=np.array([0.01, -0.02]),
                            historical_volatility_20d=np.array([0.01, 0.012]), origin_dates=np.array(DATES),
                            metadata=np.array(json.dumps(dict(instance=inst))))
        inst_rows.append(dict(instance=inst, mechanism=mech, matched_seed=seed or 'shared', candidate_ids='|'.join(cids),
                              calibration_file=f'02_Tail_Calibration_Data/{inst}.npz', mapping_file=mapping_file))
    for name in ('origin_known', 'realized_outcomes'):
        p = add(f'06_Market_Information/{name}.npz')
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(p, origin_dates=np.array(DATES))
    for rel, rows in (('07_Manifests/instances.csv', inst_rows), ('07_Manifests/base_archive_index.csv', base_rows)):
        p = add(rel)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, 'w', encoding='utf-8', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    with open(root / '07_Manifests' / 'delivery_manifest.csv', 'w', encoding='utf-8', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=['relative_path', 'sha256', 'bytes'])
        w.writeheader()
        for rel in files:
            w.writerow(dict(relative_path=rel, sha256=_sha(root / rel), bytes=(root / rel).stat().st_size))
    return root, daily, prices, maps
