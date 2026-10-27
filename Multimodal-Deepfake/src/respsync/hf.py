"""Hugging Face listing and streaming utilities for DigiFakeAV."""

from __future__ import annotations

import logging
import re
import tarfile
import time
from collections.abc import Iterator
from typing import BinaryIO

import pandas as pd
import requests

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Tar name parsers
# ---------------------------------------------------------------------------

_REAL_RE = re.compile(r"Real_with_audio/DigiFakeAV_real_(?P<start>\d+)_(?P<end>\d+)\.tar$")
_FVFA_RE = re.compile(
    r"FVFA_with_audio/DigiFakeAV_(?P<gen>[^_]+)_(?P<start>\d+)_(?P<end>\d+)\.tar$"
)
_FVRA_RE = re.compile(r"FVRA_with_audio/DigiFakeAV_FVRA_(?P<start>\d+)_(?P<end>\d+)\.tar$")


def _parse_tar_name(hf_file: str) -> dict:
    """Parse subset, generator, and range from a DigiFakeAV tar path."""
    for pattern, subset, gen_group in [
        (_REAL_RE, "rvra", None),
        (_FVFA_RE, "fvfa", "gen"),
        (_FVRA_RE, "fvra", None),
    ]:
        m = pattern.search(hf_file)
        if m:
            start = int(m.group("start"))
            end = int(m.group("end"))
            generator = (
                m.group(gen_group) if gen_group else ("none" if subset == "rvra" else "unknown")
            )
            return {
                "subset": subset,
                "generator": generator,
                "range_start": start,
                "range_end": end,
                "n_clips_expected": end - start + 1,
            }
    return {
        "subset": "unknown",
        "generator": "unknown",
        "range_start": -1,
        "range_end": -1,
        "n_clips_expected": -1,
    }


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def list_repo_tars(
    repo_id: str,
    folders: dict[str, str],
    token: str | None,
) -> pd.DataFrame:
    """List all .tar files under *folders* in a HF dataset repo.

    Parameters
    ----------
    repo_id : str
        Hugging Face dataset repo ID, e.g. ``'cambrain/DigiFakeAV'``.
    folders : dict[str, str]
        Mapping of subset key → folder name, e.g.
        ``{'rvra': 'Real_with_audio', 'fvfa': 'FVFA_with_audio'}``.
    token : str | None
        HF access token, or ``None`` for public repos.

    Returns
    -------
    pd.DataFrame
        Columns: ``hf_file``, ``subset``, ``generator``, ``range_start``,
        ``range_end``, ``n_clips_expected``, ``size_gb``.
    """
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    rows: list[dict] = []

    for _subset_key, folder in folders.items():
        try:
            items = list(
                api.list_repo_tree(
                    repo_id,
                    path_in_repo=folder,
                    repo_type="dataset",
                    recursive=True,
                    expand=True,
                )
            )
        except Exception:
            # Fallback: list_repo_files doesn't give sizes, so we try
            # get_paths_info per file.
            items = []
            try:
                files = list(
                    api.list_repo_files(
                        repo_id,
                        repo_type="dataset",
                        path_in_repo=folder,
                    )
                )
                for f in files:
                    if f.endswith(".tar"):
                        try:
                            info = api.get_paths_info(
                                repo_id,
                                paths=[f],
                                repo_type="dataset",
                            )
                            items.extend(info)
                        except Exception:
                            pass
            except Exception as exc:
                log.warning("Could not list folder %s: %s", folder, exc)
                continue

        for item in items:
            path = getattr(item, "path", None) or getattr(item, "rfilename", None)
            if path is None or not path.endswith(".tar"):
                continue
            size_bytes = (
                getattr(item, "size", None)
                or getattr(item, "lfs", {})
                and getattr(item.lfs, "size", None)
            )
            if isinstance(size_bytes, dict):
                size_bytes = size_bytes.get("size")
            size_gb = (size_bytes or 0) / 1e9

            parsed = _parse_tar_name(path)
            rows.append(
                {
                    "hf_file": path,
                    "size_gb": round(size_gb, 3),
                    **parsed,
                }
            )

    df = pd.DataFrame(
        rows,
        columns=[
            "hf_file",
            "subset",
            "generator",
            "range_start",
            "range_end",
            "n_clips_expected",
            "size_gb",
        ],
    )
    return df


def hf_hub_url(repo_id: str, filename: str) -> str:
    """Build the raw-file download URL for a HF dataset file."""
    from huggingface_hub import hf_hub_url as _hf_hub_url

    return _hf_hub_url(repo_id, filename, repo_type="dataset")


def open_stream(
    repo_id: str,
    filename: str,
    token: str | None,
    chunk_mb: int = 16,
) -> BinaryIO:
    """Return a raw, non-seekable byte stream over HTTP for a HF dataset file.

    Parameters
    ----------
    repo_id : str
        HF dataset repo ID.
    filename : str
        Path of the file inside the repo.
    token : str | None
        HF token (``None`` for public repos).
    chunk_mb : int
        Streaming chunk size in MB (passed to :func:`requests.Response.iter_content`).

    Returns
    -------
    BinaryIO
        A streaming, non-seekable file-like object.
    """
    url = hf_hub_url(repo_id, filename)
    headers = {}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    resp = requests.get(url, headers=headers, stream=True, timeout=60)
    resp.raise_for_status()
    return resp.raw


def iter_tar_members(fileobj: BinaryIO) -> Iterator[tuple[str, bytes]]:
    """Yield ``(member_name, data)`` for every regular file in a tar stream.

    The tar is read in streaming mode (``r|*``) so *fileobj* need not be
    seekable. Empty members are yielded with ``b''``.

    Parameters
    ----------
    fileobj : BinaryIO
        A readable, optionally non-seekable byte stream.

    Yields
    ------
    tuple[str, bytes]
        ``(member.name, raw_bytes)``.
    """
    with tarfile.open(fileobj=fileobj, mode="r|*") as tf:
        for member in tf:
            if not member.isreg():
                continue
            f = tf.extractfile(member)
            data = f.read() if f is not None else b""
            yield member.name, data


# ---------------------------------------------------------------------------
# Retry wrapper
# ---------------------------------------------------------------------------


def iter_tar_members_with_retry(
    repo_id: str,
    filename: str,
    token: str | None,
    skip: set[str],
    max_retries: int = 3,
) -> Iterator[tuple[str, bytes]]:
    """Stream a tar file, retrying on network errors.

    On error, the stream is reopened from the start and members whose
    clip base name is already in *skip* are dropped. Does **not** implement
    HTTP Range resume.

    Parameters
    ----------
    repo_id : str
        HF dataset repo ID.
    filename : str
        Path of the tar file inside the repo.
    token : str | None
        HF access token.
    skip : set[str]
        Set of clip base names to skip (already processed).
    max_retries : int
        Number of reconnection attempts.

    Yields
    ------
    tuple[str, bytes]
        Same as :func:`iter_tar_members`.
    """
    attempt = 0
    while True:
        try:
            stream = open_stream(repo_id, filename, token)
            for name, data in iter_tar_members(stream):
                # Derive clip base name from member path
                stem = name.split("/")[-1]
                base = stem.split(".")[0]
                if base in skip:
                    continue
                yield name, data
            return  # success
        except Exception as exc:
            attempt += 1
            if attempt > max_retries:
                log.error("Giving up on %s after %d retries: %s", filename, max_retries, exc)
                raise
            log.warning(
                "Network error on %s (attempt %d/%d): %s — retrying.",
                filename,
                attempt,
                max_retries,
                exc,
            )
            time.sleep(2**attempt)
