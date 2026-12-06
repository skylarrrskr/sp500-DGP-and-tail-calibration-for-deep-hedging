"""Read saved frozen forecasts without simulating or constructing hedge inputs."""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import numpy as np

@dataclass(frozen=True)
class Forecast:
    model: str
    seed: int | None
    origin_date: str
    target_start_date: str
    target_end_date: str
    horizon: int
    daily_log_returns: np.ndarray
    cumulative_log_returns: np.ndarray
    stored_prices: np.ndarray | None
    conditional_mean: float
    conditional_std: float
    nu: float
    artifact_sha256: str
    # Conditional volatility paths were not stored in the original artifacts.
    conditional_volatility_paths: None = None
    # Added 2026-12-05 (Claude takeover); defaults keep the original constructor valid.
    # 'saved' for B/C; for A, daily returns are log price ratios of saved prices and may
    # differ from the original simulated innovations by floating-point roundoff.
    daily_return_source: str = 'unspecified'
    # Realized cumulative validation target embedded in the artifact (restricted data).
    realized_target: float | None = None
    origin_index: int | None = None
    # fit_sha256 for A, checkpoint_sha256 for B/C, as recorded inside the artifact.
    model_identity_sha256: str | None = None

def sha256_file(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''): h.update(block)
    return h.hexdigest()

def load_saved_forecast(path, *, expected_sha256):
    """Load a single verified, approved development forecast (never a data source)."""
    path=Path(path)
    digest=sha256_file(path)
    if digest!=expected_sha256: raise ValueError('Forecast artifact SHA-256 mismatch')
    with np.load(path,allow_pickle=False) as z:
        if set(z.files)!={'paths','metadata'}: raise ValueError('Unexpected archive fields')
        paths=z['paths']; meta=json.loads(str(z['metadata']))
    model=meta['model']; horizon=int(meta['horizon']); n=int(meta['paths_count'])
    if model not in ('A','B','C') or horizon not in (1,5,30) or n!=10000 or paths.dtype!=np.float64 or not np.isfinite(paths).all(): raise ValueError('Invalid official forecast')
    if meta['return_units']!='decimal log return': raise ValueError('Unexpected units')
    if meta['representation']=='prices' and model=='A':
        if paths.shape!=(n,horizon+1) or np.any(paths<=0): raise ValueError('Invalid price shape or value')
        daily=np.diff(np.log(paths),axis=1); cumulative=np.log(paths[:,-1]/paths[:,0]); stored=paths; source='derived_from_saved_prices'
    elif meta['representation']=='decimal_log_returns' and model in ('B','C'):
        if paths.shape!=(n,horizon): raise ValueError('Invalid return shape')
        daily=paths; cumulative=paths.sum(axis=1); stored=None; source='saved'
    else: raise ValueError('Unknown representation')
    identity=meta['identity'];seed=identity.get('seed')
    ident=identity.get('fit_sha256') if model=='A' else identity.get('checkpoint_sha256')
    realized=meta.get('realized'); origin_index=meta.get('origin_index')
    return Forecast(model,seed,meta['origin_date'],meta['target_start_date'],meta['target_end_date'],horizon,daily,cumulative,stored,float(meta['conditional_mean']),float(meta['conditional_std']),float(meta['nu']),digest,
                    daily_return_source=source,realized_target=None if realized is None else float(realized),
                    origin_index=None if origin_index is None else int(origin_index),model_identity_sha256=ident)

def reconstruct_prices(daily_log_returns, initial_price):
    """Return N x (H+1) prices; caller must explicitly choose and document P(0)."""
    x=np.asarray(daily_log_returns,dtype=np.float64); p=float(initial_price)
    if x.ndim!=2 or not np.isfinite(x).all() or not np.isfinite(p) or p<=0: raise ValueError('Invalid returns or initial price')
    with np.errstate(over='ignore',under='ignore',invalid='ignore'):
        prices=p*np.exp(np.concatenate((np.zeros((len(x),1)),np.cumsum(x,axis=1)),axis=1))
    if not np.isfinite(prices).all() or np.any(prices<=0): raise FloatingPointError('Nonfinite or nonpositive price; no clipping')
    return prices
