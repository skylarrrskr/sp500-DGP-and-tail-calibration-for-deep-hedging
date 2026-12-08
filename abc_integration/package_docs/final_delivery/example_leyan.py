"""Tail-calibration example for CSCD92_Final_Market_Generators_20261208 (NumPy only; no pickle).

Run from the delivery root:  python example_leyan.py
Each of the 16 generator instances has one NPZ in 02_Tail_Calibration_Data/:
  A; B101 B202 B303; C101 C202 C303; S3_101..303; S4_5_101..303; S4_30_101..303
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def load(instance):
    with np.load(ROOT / '02_Tail_Calibration_Data' / f'{instance}.npz', allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
    data['metadata'] = json.loads(str(data['metadata']))
    return data


def main():
    d = load('S4_30_101')                     # choose a mechanism and matched seed group
    simulated = d['simulated_returns_30d']     # [159, 10000] cumulative 30-day decimal log returns
    realized = d['realized_returns_30d']       # [159] ex-post outcome (known only after target_end_dates)
    vol = d['historical_volatility_20d']       # [159] known at the origin: ddof=0 std of last 20 daily returns
    k = list(d['origin_dates']).index('2016-04-25')   # select an origin by date, never by position alone
    print(d['metadata']['instance'], simulated.shape, 'origin', d['origin_dates'][k],
          'target', d['target_start_dates'][k], '->', d['target_end_dates'][k])
    print('first paths', simulated[k, :3], 'realized', realized[k], 'trailing vol', vol[k])
    if 'mixture_weights' in d:
        print('weights A/B/C', d['mixture_weights'][k], 'paths', d['allocated_path_counts'][k], d['record_type'][k])
    # Matched seed groups (101/202/303) share the same realized market history: not independent observations.


if __name__ == '__main__':
    main()
