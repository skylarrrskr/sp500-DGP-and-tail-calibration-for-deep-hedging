"""Unified reader for the final six-mechanism market-generator delivery (NumPy only; no pickle).

Mechanisms: A (shared GJR-GARCH), B (neural volatility, LR 0.0005), C (neural mean+volatility, LR 0.001),
S3 (inverse historical five-day Energy Score weights), S4_5 and S4_30 (direct simplex optimization of the
five-day daily-vector and thirty-day cumulative-grid Energy Score). Matched groups 101/202/303 for every
mechanism except A, giving 16 generator instances.

The delivery root is supplied by the caller (no machine-specific paths). Every file is checked against
``07_Manifests/delivery_manifest.csv`` (SHA-256) the first time it is read. Mixture paths are NOT stored;
they are rebuilt from the frozen ordered row maps over the original base archives, so every daily coordinate
of a mixture path comes from one original base path. Nothing here samples, fits, optimizes or trains.

Conditional (pathwise) volatility was never saved by the generators and is not available. Historical
trailing volatility is a different, origin-known quantity and is not a substitute.
"""
import csv
import hashlib
import json
from pathlib import Path, PurePosixPath

import numpy as np

SCHEMA_VERSION = 'final-six-generators-v1'
SEEDS = (101, 202, 303)
MECHANISMS = ('A', 'B', 'C', 'S3', 'S4_5', 'S4_30')
MIXTURES = ('S3', 'S4_5', 'S4_30')
PATHS = 10000
HORIZON = 30
MANIFEST = '07_Manifests/delivery_manifest.csv'
INSTANCES = '07_Manifests/instances.csv'
BASE_INDEX = '07_Manifests/base_archive_index.csv'
ORIGIN_KNOWN = '06_Market_Information/origin_known.npz'
REALIZED = '06_Market_Information/realized_outcomes.npz'
CONDITIONAL_VOLATILITY = 'not available: the frozen generators did not save pathwise conditional volatility'


def instance_id(mechanism, seed=None):
    """'A'; 'B101', 'C303'; 'S3_101', 'S4_5_202', 'S4_30_303'."""
    if mechanism == 'A':
        return 'A'
    if mechanism not in MECHANISMS or seed is None or int(seed) not in SEEDS:
        raise ValueError(f'Unknown generator instance {mechanism}/{seed}')
    return f'{mechanism}{int(seed)}' if mechanism in ('B', 'C') else f'{mechanism}_{int(seed)}'


def all_instances():
    return ('A',) + tuple(instance_id(m, s) for m in MECHANISMS[1:] for s in SEEDS)


def _resolve(root, relpath):
    rel = PurePosixPath(relpath)
    if rel.is_absolute() or '..' in rel.parts or (rel.parts and ':' in rel.parts[0]):
        raise ValueError(f'Delivery path must be relative and inside the root: {relpath}')
    base = Path(root).resolve()
    full = (base / Path(*rel.parts)).resolve()
    if base not in full.parents:
        raise ValueError(f'Delivery path escapes the root: {relpath}')
    return full


def _sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for block in iter(lambda: fh.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def _read_csv(path):
    with open(path, encoding='utf-8', newline='') as fh:
        return list(csv.DictReader(fh))


class FinalDelivery:
    """Read the staged delivery: calibration arrays, origin information, outcomes and complete daily paths."""

    def __init__(self, root, verify_hashes=True):
        self.root = Path(root)
        self.verify_hashes = verify_hashes
        manifest = _resolve(self.root, MANIFEST)
        if not manifest.is_file():
            raise FileNotFoundError(f'Missing delivery manifest {MANIFEST}')
        self.manifest = {r['relative_path']: r for r in _read_csv(manifest)}
        self._checked = set()
        self.instances = {r['instance']: r for r in _read_csv(self._file(INSTANCES))}
        if tuple(self.instances) != all_instances():
            raise ValueError('Unexpected generator instance list')
        self.base_index = {(r['candidate'], r['origin_date']): r for r in _read_csv(self._file(BASE_INDEX))}
        known = self._npz(ORIGIN_KNOWN)
        self.origin_dates = tuple(str(d) for d in known['origin_dates'])
        self._position = {d: k for k, d in enumerate(self.origin_dates)}
        self._cache = {}

    # ------------------------------------------------------------------ files
    def _file(self, relpath):
        path = _resolve(self.root, relpath)
        if not path.is_file():
            raise FileNotFoundError(f'Missing delivery file {relpath}')
        if self.verify_hashes and relpath not in self._checked:
            row = self.manifest.get(relpath)
            if row is None:
                raise ValueError(f'File not listed in the delivery manifest: {relpath}')
            if _sha256(path) != row['sha256']:
                raise ValueError(f'SHA-256 mismatch (corrupted or modified file): {relpath}')
            self._checked.add(relpath)
        return path

    def _npz(self, relpath):
        with np.load(self._file(relpath), allow_pickle=False) as z:
            return {k: z[k] for k in z.files}

    # ------------------------------------------------------------------ tables
    def origin_known(self):
        """Information available at each origin (dates, origin close, prior 20 returns, trailing volatility)."""
        return self._npz(ORIGIN_KNOWN)

    def realized_outcomes(self):
        """Ex-post outcomes (realized daily and cumulative returns). Never use as forecast inputs."""
        return self._npz(REALIZED)

    def calibration(self, instance):
        """Leyan arrays: simulated_returns_30d [159,10000], realized_returns_30d [159], historical_volatility_20d [159]."""
        data = self._npz(f'02_Tail_Calibration_Data/{instance}.npz')
        data['metadata'] = json.loads(str(data['metadata']))
        return data

    def position(self, origin_date):
        if origin_date not in self._position:
            raise KeyError(f'Origin date not in the delivery: {origin_date}')
        return self._position[origin_date]

    def mapping(self, instance, origin_date):
        """(candidate_ids, rows[10000,2] uint16 of (candidate ordinal, source row)) for a mixture instance."""
        if instance not in self.instances or self.instances[instance]['mechanism'] not in MIXTURES:
            raise ValueError(f'{instance} is not a mixture instance')
        key = ('map', instance)
        if key not in self._cache:
            self._cache[key] = self._npz(f'05_Path_Mappings/{instance}.npz')
        m = self._cache[key]
        k = self.position(origin_date)
        rows = m['row_maps'][k]
        ids = tuple(str(x) for x in m['candidate_ids'])
        if rows.shape != (PATHS, 2) or rows[:, 0].max() > 2:
            raise ValueError('Invalid row map')
        for c in range(3):
            src = rows[rows[:, 0] == c, 1]
            if len(np.unique(src)) != len(src):
                raise ValueError('A source row is referenced twice in one mixture')
        return ids, rows

    # ------------------------------------------------------------------ base archives
    def _base(self, candidate, origin_date):
        key = ('base', candidate, origin_date)
        if key in self._cache:
            return self._cache[key]
        row = self.base_index[candidate, origin_date]
        with np.load(self._file(row['relative_path']), allow_pickle=False) as z:
            if set(z.files) != {'paths', 'metadata'}:
                raise ValueError('Unexpected archive fields')
            arr, meta = z['paths'], json.loads(str(z['metadata']))
        if meta['origin_date'] != origin_date or int(meta['horizon']) != HORIZON or arr.dtype != np.float64:
            raise ValueError('Archive metadata does not match the requested origin')
        if candidate == 'A':
            if arr.shape != (PATHS, HORIZON + 1) or (arr <= 0).any() or not np.all(arr[:, 0] == 100.0):
                raise ValueError('Invalid A price archive')
            daily = np.log(arr[:, 1:] / arr[:, :-1])      # A returns: log price ratios (exp/log roundoff)
            prices100 = arr
        else:
            if arr.shape != (PATHS, HORIZON):
                raise ValueError('Invalid B/C return archive')
            daily, prices100 = arr, None
        out = dict(daily=daily, prices100=prices100, metadata=meta)
        if len([k for k in self._cache if k[0] == 'base']) > 16:
            self._cache = {k: v for k, v in self._cache.items() if k[0] != 'base'}
        self._cache[key] = out
        return out

    def _sources(self, instance):
        info = self.instances[instance]
        return tuple(info['candidate_ids'].split('|'))

    # ------------------------------------------------------------------ paths
    def provenance(self, instance, origin_date):
        """Per-row (candidate id, source row) of the 10,000 delivered paths, in frozen order."""
        mech = self.instances[instance]['mechanism']
        if mech in MIXTURES:
            ids, rows = self.mapping(instance, origin_date)
            return np.array(ids)[rows[:, 0]], rows[:, 1].astype(np.int64)
        return np.full(PATHS, instance), np.arange(PATHS)

    def daily_returns(self, instance, origin_date):
        """[10000,30] daily decimal log returns; mixtures are rebuilt row by row from their source paths."""
        mech = self.instances[instance]['mechanism']
        if mech not in MIXTURES:
            return self._base(instance, origin_date)['daily']
        ids, rows = self.mapping(instance, origin_date)
        out = np.empty((PATHS, HORIZON))
        for c, cid in enumerate(ids):
            use = rows[:, 0] == c
            if use.any():
                out[use] = self._base(cid, origin_date)['daily'][rows[use, 1]]
        return out

    def terminal_returns(self, instance, origin_date):
        """[10000] cumulative 30-day decimal log returns (as exported for calibration)."""
        return self.calibration(instance)['simulated_returns_30d'][self.position(origin_date)]

    def prices(self, instance, origin_date, initial_price):
        """[10000,31] prices with an explicit positive initial price.

        A rows rescale the original saved A price archive (P0 = 100) by initial_price/100; B/C rows use
        P_k = P_0 * exp(sum of returns through k). Converting A returns back to prices would add exp/log roundoff.
        """
        p0 = float(initial_price)
        if not np.isfinite(p0) or p0 <= 0:
            raise ValueError('A finite positive initial price is required')
        cand, src = self.provenance(instance, origin_date)
        out = np.empty((PATHS, HORIZON + 1))
        for cid in np.unique(cand):
            use = cand == cid
            base = self._base(str(cid), origin_date)
            if base['prices100'] is not None:
                out[use] = base['prices100'][src[use]] * (p0 / 100.0)
            else:
                d = base['daily'][src[use]]
                with np.errstate(over='ignore', under='ignore', invalid='ignore'):
                    out[use] = p0 * np.exp(np.column_stack((np.zeros(len(d)), np.cumsum(d, axis=1))))
        if not np.isfinite(out).all() or (out <= 0).any():
            raise FloatingPointError('Nonfinite or nonpositive price; no clipping is applied')
        return out

    def conditional_volatility(self, *_):
        raise NotImplementedError(CONDITIONAL_VOLATILITY)
