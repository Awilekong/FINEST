"""Compatibility import for callers that previously used RoboTwin DP directly.

New InsertJoco code should use :mod:`policy.DP.robotwin_adapter` and the shared
WebSocket evaluator instead of an environment-owning DP runner.
"""

from .robotwin_adapter import DpInferenceEngine
from .robotwin_adapter import load_inference_engine

__all__ = ["DpInferenceEngine", "load_inference_engine"]
