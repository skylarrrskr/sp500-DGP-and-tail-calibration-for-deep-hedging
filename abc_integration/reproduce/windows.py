"""Causal twenty-completed-forecast history windows (frozen S3/S4 rule).

At forecast origin t (index into the 237-day development-validation segment), the h-day forecast issued at
origin i may be used only once it has completed: i + h <= t. The history is exactly the 20 latest completed
origins i = t-h-19, ..., t-h. Weights exist only from t = h + 19 (five-day: t >= 24; thirty-day: t >= 49).
"""
WINDOW = 20
S3_HORIZON = 5
S4_HORIZONS = {'S4_5': 5, 'S4_30': 30}


def history_window(t, h, window=WINDOW):
    """Origins whose h-day forecasts form the history at origin t; empty tuple during warm-up."""
    t, h = int(t), int(h)
    if t < h + window - 1:
        return ()
    return tuple(range(t - h - window + 1, t - h + 1))


def check_completion(t, h, origins, origin_dates, target_end_dates):
    """Every history forecast must have completed on or before the current origin date."""
    cutoff = origin_dates[t]
    for i in origins:
        if i + h > t or target_end_dates[i] > cutoff:
            raise ValueError(f'History forecast {i} has not completed by origin {t}')
    return True
