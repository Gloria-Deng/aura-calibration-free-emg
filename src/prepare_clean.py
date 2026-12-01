"""Wrapper returning cleaned training windows built by aura_io."""

from pathlib import Path
import numpy as np
import aura_io


def build(data: Path | None = None) -> dict[str, np.ndarray]:
    """Ensure training_windows.npz is prepared and return its arrays."""
    path = Path("training_windows.npz")
    if not path.exists():
        if data is None:
            aura_io.prepare(Path("data"))
        else:
            aura_io.prepare(data)
    with np.load(path) as saved:
        return {k: saved[k] for k in saved.files}
