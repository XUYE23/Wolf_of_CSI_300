from pathlib import Path

import numpy as np
import pandas as pd

from src.data.calendar import holiday_forward_fill, make_trading_calendar
from src.data.sources import synthetic_ohlcv
from src.featurework import run_featurework
from src.features.alpha158 import compute_alpha158
from src.features.labels import compute_forward_return_labels
from src.features.tech28 import compute_tech28
from src.portfolio.allocator import allocate_softmax
from src.portfolio.constraints import normalize_result
from src.train import run_train
from src.test import run_test
from src.training.loss import information_coefficient, listmle_loss
from src.utils.reproducibility import set_global_seed, worker_init_fn


def test_reproducibility_helpers_seed_numpy():
    set_global_seed(7)
    a = np.random.randn(3)
    set_global_seed(7)
    b = np.random.randn(3)
    assert np.allclose(a, b)
    worker_init_fn(0)


def test_calendar_forward_fill():
    cal = make_trading_calendar("2024-01-01", "2024-01-05")
    df = pd.DataFrame({"date": ["2024-01-01"], "stock_id": ["000001"], "close": [1.0]})
    out = holiday_forward_fill(df, cal)
    assert len(out) == len(cal)
    assert out["close"].iloc[-1] == 1.0


def test_feature_shapes():
    prices = synthetic_ohlcv(["000001", "000002"], "2024-01-01", "2024-02-01")
    assert compute_alpha158(prices).filter(like="alpha_").shape[1] == 158
    assert compute_tech28(prices).filter(like="tech_").shape[1] == 28
    assert {"label", "label_ret"}.issubset(compute_forward_return_labels(prices).columns)


def test_losses_and_allocation_constraints():
    assert listmle_loss([3, 2, 1], [3, 2, 1]) >= 0
    assert information_coefficient([1, 2, 3], [1, 2, 3]) > 0.99
    scores = pd.DataFrame({"date": ["2024-01-01"] * 3, "stock_id": ["1", "2", "3"], "score": [3, 2, 1]})
    result = normalize_result(allocate_softmax(scores, top_k=2, cash_buffer=0.0))
    assert round(result["weight"].sum(), 6) == 1.0
    assert result["stock_id"].str.len().eq(6).all()


def test_end_to_end_smoke(tmp_path: Path):
    run_featurework(tmp_path)
    assert run_train(tmp_path).exists()
    result = run_test(tmp_path)
    out = pd.read_csv(result)
    assert list(out.columns) == ["stock_id", "weight"]
    assert len(out) <= 30
    assert round(out["weight"].sum(), 6) == 1.0
