"""Synthetic-only tests: no real market data or saved forecast paths."""
import hashlib,json
import numpy as np
import pytest
from abc_integration.forecast_loader import load_saved_forecast,reconstruct_prices

def test_price_reconstruction_and_extremes():
    r=np.array([[0.1,-0.2],[0.0,0.0]])
    p=reconstruct_prices(r,100)
    assert p.shape==(2,3)
    np.testing.assert_allclose(p[:,1:],100*np.exp(np.cumsum(r,axis=1)))
    with pytest.raises(FloatingPointError):reconstruct_prices(np.array([[1000.]]),100)

def test_loader_accepts_verified_synthetic_forecast(tmp_path):
    a=np.zeros((10000,30),dtype=np.float64)
    meta={'model':'B','horizon':30,'paths_count':10000,'return_units':'decimal log return','representation':'decimal_log_returns','identity':{'seed':101},'origin_date':'2000-01-01','target_start_date':'2000-01-02','target_end_date':'2000-02-01','conditional_mean':0.0,'conditional_std':0.01,'nu':8.0}
    p=tmp_path/'synthetic.npz';np.savez_compressed(p,paths=a,metadata=np.array(json.dumps(meta)))
    digest=hashlib.sha256(p.read_bytes()).hexdigest();f=load_saved_forecast(p,expected_sha256=digest)
    assert f.daily_log_returns.shape==(10000,30) and f.cumulative_log_returns.shape==(10000,)
    assert f.conditional_volatility_paths is None and f.seed==101
    with pytest.raises(ValueError):load_saved_forecast(p,expected_sha256='0'*64)
