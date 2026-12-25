"""Unpickle pre-SciPy-1.15 BSpline SAD prior objects on newer SciPy releases."""

from __future__ import annotations

from scipy.interpolate import BSpline

_PATCHED_FLAG = "_equiv_dens_legacy_setstate"


def enable_legacy_bspline_unpickling(cls=BSpline) -> None:
    """Idempotently patch ``BSpline.__setstate__`` to accept pre-1.15 dict pickles."""
    original = cls.__dict__.get("__setstate__")
    if original is None:
        return
    if getattr(original, _PATCHED_FLAG, False):
        return

    def __setstate__(self, state):
        if isinstance(state, dict) and {"t", "c", "k"} <= set(state):
            rebuilt = cls(
                state["t"],
                state["c"],
                state["k"],
                extrapolate=state.get("extrapolate", True),
                axis=state.get("axis", 0),
            )
            self.__dict__.update(rebuilt.__dict__)
            return
        original(self, state)

    setattr(__setstate__, _PATCHED_FLAG, True)
    cls.__setstate__ = __setstate__
