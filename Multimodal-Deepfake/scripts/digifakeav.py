"""CLI for the DigiFakeAV data pipeline.

Subcommands
-----------
inventory  List all .tar files in the HF repo and write docs/digifakeav_inventory.csv.
inspect    Stream the first few members of one tar and report the layout.
manifest   Iterate clips and append rows to data/manifests/digifakeav.csv.
sample     Save the first N clips from a tar as .mp4 files.

Usage
-----
    python scripts/digifakeav.py inventory
    python scripts/digifakeav.py inspect --file Real_with_audio/DigiFakeAV_real_0_100.tar
    python scripts/digifakeav.py manifest --files Real_with_audio/... --limit 20
    python scripts/digifakeav.py sample --file Real_with_audio/DigiFakeAV_real_0_100.tar --n 2
"""

from __future__ import annotations

import argparse
import io
import logging
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

# Ensure the package is importable when run from repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from respsync.config import load_config
from respsync.digifakeav import (
    clip_to_row,
    generator_from_path,
    iter_clips,
    subset_from_path,
)
from respsync.hf import iter_tar_members, list_repo_tars, open_stream
from respsync.io import read_manifest, write_manifest
from respsync.schema import MANIFEST_COLUMNS

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _load_cfg() -> dict:
    """Load config.yaml relative to this script's repo root."""
    repo_root = Path(__file__).resolve().parent.parent
    cfg = load_config(repo_root / "config.yaml")
    return cfg


def _token() -> str | None:
    """Read HF token from env (never logged)."""
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")


def _manifest_path(cfg: dict) -> Path:
    return Path(cfg["paths"]["manifests"]) / "digifakeav.csv"


def _load_or_empty_manifest(path: Path) -> pd.DataFrame:
    """Load existing manifest or return an empty DataFrame with the right columns."""
    if path.exists():
        try:
            return read_manifest(path)
        except Exception as exc:
            log.warning("Could not read existing manifest (%s); starting fresh.", exc)
    return pd.DataFrame(columns=list(MANIFEST_COLUMNS))


def _merge_rows(existing: pd.DataFrame, new_rows: list[dict]) -> pd.DataFrame:
    """Merge new rows into the existing manifest.

    Rows are keyed by ``clip_id``. Existing rows are never duplicated;
    only the ``note`` field is updated on re-parse.
    """
    if not new_rows:
        return existing
    new_df = pd.DataFrame(new_rows, columns=list(MANIFEST_COLUMNS))
    if existing.empty:
        return new_df
    # Left-join: keep existing rows, append new ones not already present.
    existing_ids = set(existing["clip_id"])
    fresh = new_df[~new_df["clip_id"].isin(existing_ids)]
    # Update note for rows that failed and are being re-parsed.
    merged = pd.concat([existing, fresh], ignore_index=True)
    return merged


# ---------------------------------------------------------------------------
# Subcommand: inventory
# ---------------------------------------------------------------------------


def cmd_inventory(args: argparse.Namespace) -> None:
    cfg = _load_cfg()
    dfa_cfg = cfg.get("digifakeav", {})
    repo_id: str = dfa_cfg.get("repo_id", "cambrain/DigiFakeAV")
    folders: dict[str, str] = dfa_cfg.get("folders", {})
    token = _token()

    print(f"Listing tars in {repo_id} ...")
    t0 = time.perf_counter()
    df = list_repo_tars(repo_id, folders, token)
    elapsed = time.perf_counter() - t0

    out_path = Path(__file__).resolve().parent.parent / "docs" / "digifakeav_inventory.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df_sorted = df.sort_values(["subset", "generator", "range_start"]).reset_index(drop=True)
    df_sorted.to_csv(out_path, index=False)
    print(f"Wrote {out_path} ({len(df_sorted)} files, {elapsed:.1f}s)")

    # Summary per subset/generator
    print("\nSummary:")
    print(f"{'Subset':<8} {'Generator':<15} {'Files':>6} {'Expected clips':>15} {'Total GB':>10}")
    print("-" * 60)
    for (subset, gen), grp in df_sorted.groupby(["subset", "generator"]):
        clips_exp = grp["n_clips_expected"].sum()
        size_total = grp["size_gb"].sum()
        print(f"{subset:<8} {gen:<15} {len(grp):>6} {clips_exp:>15} {size_total:>10.1f}")


# ---------------------------------------------------------------------------
# Subcommand: inspect
# ---------------------------------------------------------------------------


def cmd_inspect(args: argparse.Namespace) -> None:
    cfg = _load_cfg()
    dfa_cfg = cfg.get("digifakeav", {})
    repo_id: str = dfa_cfg.get("repo_id", "cambrain/DigiFakeAV")
    token = _token()
    max_members: int = args.max_members
    hf_file: str = args.file

    print(f"Inspecting {hf_file} (max {max_members} members) ...")
    t0 = time.perf_counter()
    bytes_read = 0

    stream = open_stream(repo_id, hf_file, token)

    count = 0
    for name, data in iter_tar_members(stream):
        size = len(data)
        bytes_read += size
        print(f"  [{count + 1:>3}] {name!r:60s}  {size:>10} bytes")

        # Print small text/json files entirely.
        ext = name.lower().rsplit(".", 1)[-1] if "." in name else ""
        if ext in ("json", "txt", "csv") or size < 4096:
            try:
                text = data.decode(errors="replace").strip()
                if text:
                    print(f"         Content: {text[:500]!r}")
            except Exception:
                pass

        # Check .npy header.
        if name.lower().endswith(".npy"):
            magic = data[:6]
            is_npy = magic == b"\x93NUMPY"
            print(f"         .npy magic ok: {is_npy}")
            if is_npy:
                try:
                    arr = np.load(io.BytesIO(data), allow_pickle=False)
                    print(f"         shape={arr.shape}  dtype={arr.dtype}")
                except Exception as exc:
                    print(f"         np.load failed: {exc}")

        # Check .wav header.
        if name.lower().endswith(".wav"):
            try:
                import soundfile as sf

                with sf.SoundFile(io.BytesIO(data)) as sf_file:
                    print(
                        f"         WAV: sr={sf_file.samplerate}  ch={sf_file.channels}  "
                        f"frames={sf_file.frames}  dur={sf_file.frames / sf_file.samplerate:.2f}s"
                    )
            except Exception as exc:
                print(f"         WAV parse failed: {exc}")

        count += 1
        if count >= max_members:
            break

    elapsed = time.perf_counter() - t0
    mb = bytes_read / 1e6
    print(f"\n{count} members, {mb:.1f} MB in {elapsed:.1f}s ({mb / elapsed:.1f} MB/s)")


# ---------------------------------------------------------------------------
# Subcommand: manifest
# ---------------------------------------------------------------------------


def cmd_manifest(args: argparse.Namespace) -> None:
    cfg = _load_cfg()
    dfa_cfg = cfg.get("digifakeav", {})
    repo_id: str = dfa_cfg.get("repo_id", "cambrain/DigiFakeAV")
    fps_default: float = float(dfa_cfg.get("fps_default", 25))
    folders: dict[str, str] = dfa_cfg.get("folders", {})
    token = _token()

    selected: list[str] = args.files or dfa_cfg.get("selected_files") or []
    if not selected:
        print("No files selected. Pass --files or set digifakeav.selected_files in config.yaml.")
        return

    limit: int | None = args.limit
    manifest_path = _manifest_path(cfg)
    existing = _load_or_empty_manifest(manifest_path)
    existing_ids: set[str] = set(existing["clip_id"]) if not existing.empty else set()

    total_ok = total_fail = total_skip = 0
    t0 = time.perf_counter()

    new_rows: list[dict] = []

    for hf_file in selected:
        print(f"\nProcessing {hf_file} ...")
        subset = subset_from_path(hf_file, folders)
        skip: set[str] = set()
        # Build skip set from existing manifest.
        if not existing.empty:
            prefix = f"digifakeav:{subset}_"
            for cid in existing_ids:
                if cid.startswith(prefix):
                    skip.add(cid[len(prefix) :])

        file_ok = file_fail = file_skip = 0
        clip_count = 0

        for result in iter_clips(repo_id, hf_file, token, fps_default, skip=skip, folders=folders):
            if isinstance(result, tuple):
                base_name, exc = result
                clip_id = f"digifakeav:{subset}_{base_name}"
                row = {col: "" for col in MANIFEST_COLUMNS}
                row.update(
                    {
                        "clip_id": clip_id,
                        "dataset": "digifakeav",
                        "subset": subset,
                        "label": 0 if subset == "rvra" else 1,
                        "generator": generator_from_path(hf_file),
                        "source_id": "unknown",
                        "split": "unassigned",
                        "duration_s": 0.0,
                        "fps": fps_default,
                        "audio_sr": 0,
                        "status": "failed",
                        "note": str(exc)[:200],
                        "hf_file": hf_file,
                    }
                )
                new_rows.append(row)
                file_fail += 1
            else:
                clip = result
                if clip.base_name in skip:
                    file_skip += 1
                    continue
                row = clip_to_row(clip)
                new_rows.append(row)
                file_ok += 1

            clip_count += 1
            if limit is not None and clip_count >= limit:
                break

        total_ok += file_ok
        total_fail += file_fail
        total_skip += file_skip
        print(f"  ok={file_ok}  failed={file_fail}  skipped={file_skip}")

    elapsed = time.perf_counter() - t0
    merged = _merge_rows(existing, new_rows)
    merged = merged.where(pd.notna(merged), other="")
    write_manifest(merged, manifest_path)

    print(f"\nManifest written to {manifest_path}")
    print(f"Total: ok={total_ok}  failed={total_fail}  skipped={total_skip}")
    print(f"Elapsed: {elapsed:.1f}s")


# ---------------------------------------------------------------------------
# Subcommand: sample
# ---------------------------------------------------------------------------


def cmd_sample(args: argparse.Namespace) -> None:
    cfg = _load_cfg()
    dfa_cfg = cfg.get("digifakeav", {})
    repo_id: str = dfa_cfg.get("repo_id", "cambrain/DigiFakeAV")
    fps_default: float = float(dfa_cfg.get("fps_default", 25))
    folders: dict[str, str] = dfa_cfg.get("folders", {})
    token = _token()
    n: int = args.n
    hf_file: str = args.file

    out_dir = Path(cfg["paths"]["outputs"]) / "samples"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Saving {n} sample clip(s) from {hf_file} ...")
    saved = 0
    t0 = time.perf_counter()

    for result in iter_clips(repo_id, hf_file, token, fps_default, folders=folders):
        if isinstance(result, tuple):
            base_name, exc = result
            log.warning("Skipping failed clip '%s': %s", base_name, exc)
            continue

        clip = result
        row = clip_to_row(clip)
        clip_id_safe = row["clip_id"].replace(":", "__").replace("/", "_")
        out_mp4 = out_dir / f"{clip_id_safe}.mp4"

        _save_mp4(clip, out_mp4)
        print(f"  Saved {out_mp4}")
        saved += 1
        if saved >= n:
            break

    elapsed = time.perf_counter() - t0
    print(f"\n{saved} mp4(s) saved in {elapsed:.1f}s")


def _save_mp4(clip: Clip, out_path: Path) -> None:  # noqa: F821
    """Write a clip's frames and audio to an mp4 file via ffmpeg."""
    import tempfile

    import soundfile as sf

    fps = clip.fps
    frames = clip.frames  # (T, H, W, 3) uint8
    T, H, W, _ = frames.shape

    # Write audio to a temp wav.
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_wav:
        tmp_wav_path = tmp_wav.name
        sf.write(tmp_wav_path, clip.audio, clip.audio_sr)

    # Pipe raw RGB frames to ffmpeg.
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-s",
        f"{W}x{H}",
        "-pix_fmt",
        "rgb24",
        "-r",
        str(fps),
        "-i",
        "pipe:0",
        "-i",
        tmp_wav_path,
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-shortest",
        str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    for frame in frames:
        proc.stdin.write(frame.tobytes())
    proc.stdin.close()
    proc.wait()
    if proc.returncode != 0:
        err = proc.stderr.read().decode(errors="replace")
        raise RuntimeError(f"ffmpeg failed: {err[-500:]}")

    # Cleanup temp wav.
    Path(tmp_wav_path).unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="digifakeav",
        description="DigiFakeAV data pipeline CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # inventory
    sub.add_parser("inventory", help="List all tar files in HF repo.")

    # inspect
    p_inspect = sub.add_parser("inspect", help="Stream and inspect the start of a tar file.")
    p_inspect.add_argument(
        "--file", required=True, help="HF tar path (e.g. Real_with_audio/DigiFakeAV_real_0_100.tar)"
    )
    p_inspect.add_argument(
        "--max-members", type=int, default=12, help="Stop after this many members (default: 12)."
    )

    # manifest
    p_manifest = sub.add_parser("manifest", help="Build or update the manifest CSV.")
    p_manifest.add_argument("--files", nargs="+", default=None, help="HF tar paths to process.")
    p_manifest.add_argument("--limit", type=int, default=None, help="Stop after N clips per file.")

    # sample
    p_sample = sub.add_parser("sample", help="Save sample clips as mp4 files.")
    p_sample.add_argument("--file", required=True, help="HF tar path to sample from.")
    p_sample.add_argument("--n", type=int, default=3, help="Number of clips to save (default: 3).")

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    dispatch = {
        "inventory": cmd_inventory,
        "inspect": cmd_inspect,
        "manifest": cmd_manifest,
        "sample": cmd_sample,
    }
    dispatch[args.command](args)


if __name__ == "__main__":
    main()
