"""
Leakage tests: the seller delay-rate feature must be point-in-time correct and
the train / validation / test split must be strictly ordered in time.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import pytest

from src.config import PROCESSED_ORDERS_PATH
from src.model import temporal_split
from src.pipeline import (SELLER_PRIOR_DELAYS, SELLER_PRIOR_ORDERS,
                          leaky_seller_delay_rate, time_aware_seller_delay_rate)

PRIOR = round(SELLER_PRIOR_DELAYS / SELLER_PRIOR_ORDERS, 4)


def _orders():
    ts = pd.Timestamp
    return pd.DataFrame(
        {
            "order_id": ["o1", "o2", "o3", "o4"],
            "seller_id": ["s"] * 4,
            "order_purchase_timestamp": [ts("2018-01-01"), ts("2018-01-05"), ts("2018-01-20"), ts("2018-01-21")],
            # o1 delivered 01-10 (late), o2 delivered 01-25 (on time), o3/o4 later
            "order_delivered_customer_date": [ts("2018-01-10"), ts("2018-01-25"), ts("2018-02-01"), ts("2018-02-02")],
            "is_delayed": [1, 0, 1, 1],
        }
    )


def test_first_order_and_undelivered_history_use_only_the_prior():
    f = time_aware_seller_delay_rate(_orders()).set_index("order_id")
    # o1: no earlier orders. o2: o1 was placed earlier but not yet delivered on 01-05.
    assert f.loc["o1", "seller_resolved_orders"] == 0 and f.loc["o1", "seller_historical_delay_rate"] == PRIOR
    assert f.loc["o2", "seller_resolved_orders"] == 0


def test_only_outcomes_delivered_before_purchase_count():
    f = time_aware_seller_delay_rate(_orders()).set_index("order_id")
    # o3 (placed 01-20) sees o1's late delivery (01-10) only; o2 is delivered on 01-25.
    assert f.loc["o3", "seller_resolved_orders"] == 1
    expected = round((1 + SELLER_PRIOR_DELAYS) / (1 + SELLER_PRIOR_ORDERS), 4)
    assert f.loc["o3", "seller_historical_delay_rate"] == expected


def test_own_label_never_affects_own_feature():
    a = _orders()
    b = a.copy()
    b.loc[b.order_id == "o3", "is_delayed"] = 0  # flip o3's own label
    fa = time_aware_seller_delay_rate(a).set_index("order_id")
    fb = time_aware_seller_delay_rate(b).set_index("order_id")
    assert fa.loc["o3"].equals(fb.loc["o3"])
    # the legacy feature, by contrast, changes when the order's own label changes
    assert leaky_seller_delay_rate(a)[2] != leaky_seller_delay_rate(b)[2]


def test_temporal_split_is_strictly_ordered():
    df = pd.DataFrame({"order_purchase_timestamp": pd.date_range("2018-01-01", periods=100, freq="h")[::-1], "x": range(100)})
    train, val, test = temporal_split(df)
    assert len(train) + len(val) + len(test) == 100
    assert train.order_purchase_timestamp.max() < val.order_purchase_timestamp.min()
    assert val.order_purchase_timestamp.max() < test.order_purchase_timestamp.min()


@pytest.mark.skipif(not PROCESSED_ORDERS_PATH.exists(), reason="feature store not built")
def test_feature_store_has_no_future_seller_history():
    df = pd.read_parquet(PROCESSED_ORDERS_PATH, columns=["seller_id", "order_purchase_timestamp", "seller_resolved_orders"])
    first = df.sort_values("order_purchase_timestamp").groupby("seller_id").head(1)
    assert (first["seller_resolved_orders"] == 0).all()
