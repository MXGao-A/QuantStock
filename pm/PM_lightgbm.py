"""LightGBM scorer."""
from models.GBDT import LightGBM

from .PM_gbdt import PM_GBDT


class PM_LightGBM(PM_GBDT):
    model_cls = LightGBM
