"""Registry for modular OMR backends."""

from __future__ import annotations

from omr_engines.audiveris_engine import AudiverisEngine
from omr_engines.base import OmrEngine, OmrEngineError
from omr_engines.homr_engine import HomrEngine
from omr_engines.not_angka_engine import NotAngkaEngine
from omr_engines.oemer_engine import OemerEngine

_ENGINES: dict[str, type[OmrEngine]] = {
    "homr": HomrEngine,
    "oemer": OemerEngine,
    "audiveris": AudiverisEngine,
    "not_angka": NotAngkaEngine,
}


def list_engines() -> list[str]:
    """Return supported OMR engine names."""
    return list(_ENGINES.keys())


def get_engine(name: str) -> OmrEngine:
    """Instantiate an OMR engine by name."""
    key = name.strip().lower()
    engine_cls = _ENGINES.get(key)
    if engine_cls is None:
        supported = ", ".join(sorted(_ENGINES))
        raise OmrEngineError(f"Unknown OMR engine '{name}'. Supported: {supported}")
    return engine_cls()
