"""Shared constants. Every number the agents act on lives here, so a planner can change
policy without touching agent code."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
OUT = ROOT / "outputs"

SEED = 7
DEFAULT_DOMAIN = "retail"
N_SKUS = 800  # SKUs in the range
N_WEEKS = 156  # 3 years of weekly history
HORIZON = 12  # forecast weeks ahead
REVIEW_WEEKS = 2  # planning cycle: POs are raised every 2 weeks

# Purchase-order policy
SERVICE_QUANTILE = 0.9  # order-up-to uses the P90 forecast
BUDGET_WEEKS = 2.2  # cycle spend cap, in weeks of forecast demand at cost
TARGET_COVER_WEEKS = 8  # above this, stock counts as excess (drives DIO up)
PERISHABLE_MAX_COVER_WEEKS = 2  # fresh lines spoil, so excess starts much sooner

# Approval workflow: POs at or below this value are approved automatically
AUTO_APPROVE_LIMIT = {"retail": 5_000, "lubricants": 15_000}

# Exception investigation
MAX_EXCEPTIONS = 8  # critical SKUs investigated per cycle, ranked by margin at risk
MAX_SIGNAL_EXCEPTIONS = 2  # demand spikes and excess positions investigated per cycle, each
MAX_INVESTIGATION_STEPS = 10  # model turns per exception before it is escalated
MAX_POLICY_REJECTIONS = 2  # rejected proposals per exception before it is escalated
MIN_CONFIDENCE = 0.6  # model recommendations below this are escalated to the planner
GROSS_MARGIN = 0.35  # selling price is cost x 1.35 in the synthetic data
TRANSFER_AUTO_LIMIT = {"retail": 500, "lubricants": 2_000}  # transfer cost approved without a planner

CHECKPOINT_DB = OUT / "checkpoints.sqlite"
