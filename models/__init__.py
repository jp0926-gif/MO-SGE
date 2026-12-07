"""Model classes for the MO-SGE study."""
from .stl import STL
from .weighted_stl import WeightedSTL
from .mtl import MTL
from .mtl_asl import MTLASL
from .sge_bce import SGEBCE
from .sge_asl_as import SGEASLAS
from .uniform_sge_asl import UniformSGEASL

# Preserve the original alias for existing imports/checkpoints.
SGEASL = SGEASLAS
__all__ = ["STL", "WeightedSTL", "MTL", "MTLASL", "SGEBCE",
           "SGEASL", "SGEASLAS", "UniformSGEASL"]
# Import XGBoostBaseline from models.xgboost_baseline when needed.
