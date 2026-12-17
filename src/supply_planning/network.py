"""Synthetic supply network beyond the primary supplier: alternative suppliers per SKU and
free stock at a second warehouse. Used only by the exception investigation agent.

Generated from its own random stream so that adding it leaves the SKU, sales and
inventory data (and every number derived from them) unchanged."""

import numpy as np
import pandas as pd

from .config import SEED
from .data import data_dir

NETWORK_SEED_OFFSET = 1_000
SECOND_WAREHOUSE = "DC-2"
TRANSFER_WEEKS = 1


def generate_network(
    skus: pd.DataFrame, sales: pd.DataFrame, domain: str = "retail", seed: int = SEED
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed + NETWORK_SEED_OFFSET)
    last = sales.week.max()
    weekly = sales[sales.week > last - pd.Timedelta(weeks=8)].groupby("sku").units.mean()

    suppliers = []
    for r in skus.itertuples():
        demand = float(weekly.get(r.sku, 0.0))
        for k in range(int(rng.choice([0, 1, 2], p=[0.35, 0.45, 0.20]))):
            # Faster than the primary source, paid for with a unit-cost premium and a capacity cap.
            lead = max(1, int(r.lead_time_weeks) - int(rng.integers(1, 5)))
            if lead >= r.lead_time_weeks:
                continue
            suppliers.append(
                {
                    "sku": r.sku,
                    "supplier": f"ALT-{k + 1}",
                    "lead_time_weeks": lead,
                    "unit_cost": round(r.unit_cost * rng.uniform(1.08, 1.30), 2),
                    "moq": int(r.moq),
                    "capacity_units": int(max(r.moq, round(demand * rng.uniform(1.5, 6.0) / r.moq) * r.moq)),
                }
            )

    has_stock = rng.random(len(skus)) < 0.4
    weeks_free = rng.uniform(0.5, 4.0, len(skus))
    dc2 = pd.DataFrame(
        {
            "sku": skus.sku,
            "warehouse": SECOND_WAREHOUSE,
            "available_units": np.where(has_stock, (skus.sku.map(weekly).fillna(0) * weeks_free).round(), 0),
            "transfer_weeks": TRANSFER_WEEKS,
            "cost_per_unit": (skus.unit_cost * 0.03).round(2),
        }
    )
    sup = pd.DataFrame(
        suppliers, columns=["sku", "supplier", "lead_time_weeks", "unit_cost", "moq", "capacity_units"]
    )
    out = data_dir(domain)
    sup.to_csv(out / "suppliers.csv", index=False)
    dc2.to_csv(out / "dc2_stock.csv", index=False)
    return sup, dc2


def load_network(skus, sales, domain: str = "retail", refresh: bool = False):
    d = data_dir(domain)
    if refresh or not (d / "suppliers.csv").exists() or not (d / "dc2_stock.csv").exists():
        suppliers, dc2 = generate_network(skus, sales, domain)
    else:
        suppliers, dc2 = pd.read_csv(d / "suppliers.csv"), pd.read_csv(d / "dc2_stock.csv")
    if (suppliers.moq <= 0).any() or (suppliers.capacity_units <= 0).any():
        raise ValueError(f"{d / 'suppliers.csv'}: MOQ and capacity must be positive")
    return suppliers, dc2
