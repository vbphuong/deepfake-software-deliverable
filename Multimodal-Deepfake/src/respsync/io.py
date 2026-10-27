"""Manifest and signal file I/O."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from respsync.schema import (
    _SUBSET_LABEL,
    MANIFEST_COLUMNS,
    SIGNAL_KEYS,
    SPLITS,
    STATUSES,
    SUBSETS,
)


def validate_manifest(df: pd.DataFrame) -> None:
    """Validate a manifest DataFrame against the data contract.

    Checks
    ------
    1. Column set and order match ``MANIFEST_COLUMNS``.
    2. ``subset`` values ∈ ``SUBSETS``.
    3. ``split`` values ∈ ``SPLITS``.
    4. ``status`` values ∈ ``STATUSES``.
    5. ``label`` is consistent with ``subset`` (real = 0, fake = 1).
    6. ``clip_id`` is unique.

    Raises
    ------
    ValueError
        With a human-readable description of the first violation found.
    """
    # 1. Columns
    if tuple(df.columns) != MANIFEST_COLUMNS:
        raise ValueError(
            f"Manifest columns mismatch.\n"
            f"  Expected: {list(MANIFEST_COLUMNS)}\n"
            f"  Got:      {list(df.columns)}"
        )

    # 2. Subsets
    bad_subsets = set(df["subset"].unique()) - SUBSETS
    if bad_subsets:
        raise ValueError(f"Invalid subset value(s): {bad_subsets}")

    # 3. Splits
    bad_splits = set(df["split"].unique()) - SPLITS
    if bad_splits:
        raise ValueError(f"Invalid split value(s): {bad_splits}")

    # 4. Statuses
    bad_statuses = set(df["status"].unique()) - STATUSES
    if bad_statuses:
        raise ValueError(f"Invalid status value(s): {bad_statuses}")

    # 5. Label / subset consistency
    for subset, expected_label in _SUBSET_LABEL.items():
        mask = df["subset"] == subset
        if mask.any():
            actual = df.loc[mask, "label"]
            mismatched = actual[actual != expected_label]
            if not mismatched.empty:
                raise ValueError(
                    f"Label/subset mismatch: subset '{subset}' expects label "
                    f"{expected_label}, but rows {mismatched.index.tolist()} "
                    f"have label(s) {mismatched.unique().tolist()}"
                )

    # 6. Unique clip_id
    dupes = df["clip_id"][df["clip_id"].duplicated()]
    if not dupes.empty:
        raise ValueError(f"Duplicate clip_id(s): {dupes.unique().tolist()}")


def read_manifest(path: str | Path) -> pd.DataFrame:
    """Read a manifest CSV and validate it.

    Parameters
    ----------
    path : str | Path
        Path to the manifest CSV file.

    Returns
    -------
    pd.DataFrame
        Validated manifest.
    """
    df = pd.read_csv(path, dtype={"clip_id": str, "label": int, "audio_sr": "Int64"})
    validate_manifest(df)
    return df


def write_manifest(df: pd.DataFrame, path: str | Path) -> None:
    """Validate and write a manifest DataFrame to CSV.

    Parameters
    ----------
    df : pd.DataFrame
        The manifest to write.
    path : str | Path
        Destination CSV path.
    """
    validate_manifest(df)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def save_signals(path: str | Path, **arrays: np.ndarray) -> None:
    """Save signal arrays to a compressed ``.npz`` file.

    Validates that every key is in ``SIGNAL_KEYS`` and that the array's
    ``ndim`` matches the contract. Dtypes are cast when safe; otherwise a
    ``TypeError`` is raised. Writes atomically via a temporary file.

    Parameters
    ----------
    path : str | Path
        Destination ``.npz`` path.
    **arrays : np.ndarray
        Signal arrays keyed by their contract name.

    Raises
    ------
    KeyError
        If a key is not in ``SIGNAL_KEYS``.
    ValueError
        If an array's ``ndim`` does not match the contract.
    TypeError
        If a dtype cast would lose information.
    """
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    # np.savez_compressed auto-appends .npz if suffix isn't .npz,
    # so use a temp name that already ends in .npz for atomic rename.
    tmp = out.with_stem(out.stem + ".tmp")

    validated: dict[str, np.ndarray] = {}
    for key, arr in arrays.items():
        if key not in SIGNAL_KEYS:
            raise KeyError(f"Unknown signal key: '{key}'. Allowed: {sorted(SIGNAL_KEYS)}")
        expected_ndim, expected_dtype, _desc = SIGNAL_KEYS[key]
        if arr.ndim != expected_ndim:
            raise ValueError(f"Signal '{key}': expected ndim={expected_ndim}, got ndim={arr.ndim}")
        if arr.dtype != expected_dtype:
            try:
                arr = arr.astype(expected_dtype, casting="same_kind")
            except TypeError as exc:
                raise TypeError(
                    f"Signal '{key}': cannot safely cast {arr.dtype} → {expected_dtype}"
                ) from exc
        validated[key] = arr

    np.savez_compressed(tmp, **validated)
    tmp.replace(out)


def load_signals(path: str | Path) -> dict[str, np.ndarray]:
    """Load a signal ``.npz`` file.

    Missing keys are silently tolerated (callers check what they need).

    Parameters
    ----------
    path : str | Path
        Path to the ``.npz`` file.

    Returns
    -------
    dict[str, np.ndarray]
        Mapping of signal key → array.
    """
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}
