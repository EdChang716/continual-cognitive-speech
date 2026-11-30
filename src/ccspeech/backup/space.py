"""Projected free-space admission with a minimum 40 GiB reserve."""
from __future__ import annotations

import shutil
from pathlib import Path

GIB = 1024 ** 3
MINIMUM_RESERVE_BYTES = 40 * GIB


class SpaceError(RuntimeError):
    pass


def ensure_space(path: Path, projected_bytes: int, reserve_bytes: int = MINIMUM_RESERVE_BYTES,
                 *, minimum_reserve: int = MINIMUM_RESERVE_BYTES, free_bytes: int | None = None) -> dict:
    """Refuse work whose projected peak would leave less than the reserve free.

    ``reserve_bytes`` may be raised to a measured atomic-save/snapshot/restore
    peak but never below ``minimum_reserve`` (40 GiB in production; tests may
    pass a smaller explicit minimum for tiny fixtures).
    """
    if projected_bytes < 0:
        raise ValueError("Projected bytes must be nonnegative")
    reserve = max(int(reserve_bytes), int(minimum_reserve))
    free = shutil.disk_usage(Path(path)).free if free_bytes is None else int(free_bytes)
    remaining = free - int(projected_bytes)
    if remaining < reserve:
        raise SpaceError(f"Projected free space {remaining} bytes is below the {reserve}-byte reserve")
    return {"free_bytes": free, "projected_bytes": int(projected_bytes), "reserve_bytes": reserve,
            "remaining_after_projection": remaining}
