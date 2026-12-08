"""Synthetic tests of the final six-mechanism reader (NumPy + pytest only)."""
import numpy as np
import pytest

from abc_integration.final_generators import FinalDelivery, all_instances, instance_id
from abc_integration.tests.final_fixture import DATES, build


@pytest.fixture(scope='module')
def delivery(tmp_path_factory):
    return build(tmp_path_factory.mktemp('final'))


def test_instances_and_ids():
    assert len(all_instances()) == 16 and instance_id('S4_30', 202) == 'S4_30_202' and instance_id('B', 101) == 'B101'
    with pytest.raises(ValueError):
        instance_id('S5', 101)


def test_base_daily_and_prices(delivery):
    root, daily, prices, _ = delivery
    d = FinalDelivery(root)
    assert d.origin_dates == DATES
    assert np.array_equal(d.daily_returns('B202', DATES[1]), daily['B202', DATES[1]])
    assert np.array_equal(d.daily_returns('A', DATES[0]), daily['A', DATES[0]])
    assert np.array_equal(d.prices('A', DATES[0], 100.0), prices['A', DATES[0]])
    p = d.prices('C101', DATES[0], 2000.0)
    assert np.allclose(np.log(p[:, 1:] / p[:, :-1]), daily['C101', DATES[0]], rtol=0, atol=1e-12)
    assert np.all(p[:, 0] == 2000.0)


def test_mixture_rebuilt_from_frozen_rows(delivery):
    root, daily, prices, maps = delivery
    d = FinalDelivery(root)
    for inst in ('S3_101', 'S4_5_202', 'S4_30_303'):
        cids, rows = maps[inst]
        for k, date in enumerate(DATES):
            expect = np.vstack([daily[cids[c], date][j] for c, j in rows[k]])
            got = d.daily_returns(inst, date)
            assert np.array_equal(got, expect)
            cand, src = d.provenance(inst, date)
            assert list(cand[:3]) == [cids[c] for c in rows[k][:3, 0]] and np.array_equal(src, rows[k][:, 1])
            term = d.terminal_returns(inst, date)
            assert np.allclose(term, got.sum(axis=1), rtol=0, atol=1e-12)
            pr = d.prices(inst, date, 100.0)
            a_rows = cand == 'A'
            assert np.array_equal(pr[a_rows], prices['A', date][src[a_rows]])


def test_calibration_arrays(delivery):
    root, *_ = delivery
    c = FinalDelivery(root).calibration('S4_30_101')
    assert c['simulated_returns_30d'].shape == (2, 10000) and c['realized_returns_30d'].shape == (2,)


def test_corrupted_and_missing_files(delivery, tmp_path):
    import shutil
    root, *_ = delivery
    copy = tmp_path / 'copy'
    shutil.copytree(root, copy)
    target = copy / '03_Full_Daily_Paths/store/B101/h30/origin_000.npz'
    data = bytearray(target.read_bytes())
    data[-10] ^= 0xFF
    target.write_bytes(bytes(data))
    d = FinalDelivery(copy)
    with pytest.raises(ValueError, match='SHA-256 mismatch'):
        d.daily_returns('B101', DATES[0])
    (copy / '03_Full_Daily_Paths/store/C202/h30/origin_001.npz').unlink()
    with pytest.raises(FileNotFoundError):
        d.daily_returns('C202', DATES[1])


def test_path_escape_and_unavailable_volatility(delivery):
    root, *_ = delivery
    d = FinalDelivery(root)
    with pytest.raises(ValueError):
        d._file('../outside.npz')
    with pytest.raises(NotImplementedError):
        d.conditional_volatility('A', DATES[0])
    with pytest.raises(KeyError):
        d.position('1999-12-31')
