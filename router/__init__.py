"""ModelRoute router: scores a customer message over the text routes.

    from router import predict
    s = predict("Please block my debit card")
    s.route, s.confidence, s.probs, s.model_version

Set ROUTER_STUB=1 to use the keyword stub instead of a trained model.
"""

import os

from .predict import Router, RouteScores, get_router, reload

if os.getenv("ROUTER_STUB") == "1":
    from .stub import predict
else:
    from .predict import predict

__all__ = ["predict", "reload", "get_router", "Router", "RouteScores"]
