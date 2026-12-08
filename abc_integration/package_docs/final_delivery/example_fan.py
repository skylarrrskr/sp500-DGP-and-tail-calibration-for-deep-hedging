"""Complete daily-path example for CSCD92_Final_Market_Generators_20261208 (NumPy only; no pickle).

Run from the delivery root:  python example_fan.py
Returns [10000, 30] daily decimal log returns for any instance and origin date, and [10000, 31] prices for an
explicit initial price. Mixture paths are rebuilt from the frozen ordered row maps over the original base
archives, so every daily coordinate of a path comes from one original path. Pathwise conditional volatility is
NOT available (it was never saved); trailing historical volatility is not a substitute for it.
The same functionality with full SHA-256 checking is in abc_integration.final_generators.FinalDelivery.
"""
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def _base_index():
    with open(ROOT / '07_Manifests' / 'base_archive_index.csv', encoding='utf-8', newline='') as fh:
        return {(r['candidate'], r['origin_date']): r['relative_path'] for r in csv.DictReader(fh)}


def _base(candidate, origin_date, index):
    with np.load(ROOT / index[candidate, origin_date], allow_pickle=False) as z:
        arr, meta = z['paths'], json.loads(str(z['metadata']))
    assert meta['origin_date'] == origin_date
    if candidate == 'A':                         # A stores prices with P0 = 100
        return np.log(arr[:, 1:] / arr[:, :-1]), arr
    return arr, None


def daily_and_provenance(instance, origin_date):
    index = _base_index()
    if '_' not in instance:                      # A, B101..B303, C101..C303
        daily, _ = _base(instance, origin_date, index)
        return daily, np.full(len(daily), instance), np.arange(len(daily))
    with np.load(ROOT / '05_Path_Mappings' / f'{instance}.npz', allow_pickle=False) as z:
        k = list(z['origin_dates']).index(origin_date)
        rows, ids = z['row_maps'][k], [str(x) for x in z['candidate_ids']]
    out = np.empty((len(rows), 30))
    for c, cid in enumerate(ids):
        use = rows[:, 0] == c
        if use.any():
            out[use] = _base(cid, origin_date, index)[0][rows[use, 1]]
    return out, np.array(ids)[rows[:, 0]], rows[:, 1]


def prices(instance, origin_date, initial_price):
    daily, cand, src = daily_and_provenance(instance, origin_date)
    index = _base_index()
    out = initial_price * np.exp(np.column_stack((np.zeros(len(daily)), np.cumsum(daily, axis=1))))
    a = cand == 'A'
    if a.any():                                  # keep the original A price archive (no exp/log roundoff)
        out[a] = _base('A', origin_date, index)[1][src[a]] * (initial_price / 100.0)
    return out


def main():
    origin = '2016-04-25'
    daily, cand, src = daily_and_provenance('S4_30_101', origin)
    p = prices('S4_30_101', origin, 100.0)
    print(daily.shape, p.shape, 'sources:', dict(zip(*np.unique(cand, return_counts=True))))
    with np.load(ROOT / '06_Market_Information' / 'origin_known.npz', allow_pickle=False) as z:
        k = list(z['origin_dates']).index(origin)
        print('origin close', z['origin_adjusted_close'][k], 'prior 20 returns end', z['prior_20_dates'][k][-1])


if __name__ == '__main__':
    main()
