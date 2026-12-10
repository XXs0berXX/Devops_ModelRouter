"""ModelRoute router: scores a customer message over the text routes.

    from router import predict
    p = predict("Please block my debit card")      # RouterPrediction (docs/contracts.md §2)
    p.route, p.confidence, p.scores, p.model_version
    p.to_dict()   # {"route", "confidence", "scores": {all five labels}, "model_version"}

scores has slm, rag, llm, vision and handoff; vision is always 0.0 (photos are routed by
the gateway's hard rule). Deprecated aliases: Router = RouterModel,
RouteScores = RouterPrediction, prediction.probs = prediction.scores.

Set ROUTER_STUB=1 to use the keyword stub instead of a trained model.
"""

import os

from .predict import (  # deprecated aliases
    LABELS,
    Router,
    RouterModel,
    RouterPrediction,
    RouteScores,
    get_router,
    reload,
)

if os.getenv("ROUTER_STUB") == "1":
    from .stub import predict
else:
    from .predict import predict

__all__ = [
    "LABELS",
    "RouterModel",
    "RouterPrediction",
    "get_router",
    "predict",
    "reload",
    "Router",
    "RouteScores",
]
