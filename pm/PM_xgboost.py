"""XGBoost scorer."""
from models.GBDT import XGBoost

from .PM_gbdt import PM_GBDT


class PM_XGBoost(PM_GBDT):
    model_cls = XGBoost
