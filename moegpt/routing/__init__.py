from .base import RouterStrategy, build_routing, register_routing, list_routing
from . import sinkhorn
from ..layers.peri_ln import ScalarPeriLN
RouterStrategy.Residual = ScalarPeriLN
sinkhorn.SinkhornBalRouting.Residual = ScalarPeriLN
