"""Modular OMR engine adapters for musescore-omr-importer."""

from omr_engines.base import OmrEngine, OmrEngineError, OmrResult
from omr_engines.registry import get_engine, list_engines

__all__ = ["OmrEngine", "OmrEngineError", "OmrResult", "get_engine", "list_engines"]
