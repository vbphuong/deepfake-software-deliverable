"""CLI for the HDTF data pipeline.

Subcommands
-----------
segments   Parse annotations → write/merge hdtf.csv and hdtf_segments.csv.
download   Download master video+audio streams for pending/failed videos.
qc         Run format checks, ROI detection, freeze metrics, QC verdict.
preview    Write a contact-sheet JPG for one segment (human checking).

Usage
-----
    python scripts/hdtf.py segments
    python scripts/hdtf.py download [--videos V ...] [--limit N]
    python scripts/hdtf.py qc [--videos V ...] [--limit N] [--redo]
    python scripts/hdtf.py preview --clip-id hdtf:KathyCastor1_0 [--out DIR]

Every subcommand prints the resolved ffmpeg path and is idempotent.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

# Ensure unbuffered/line-buffered stdout for real-time logs
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

import os
from typing import Any

from respsync.config import load_config
from respsync.hdtf import (
    SIDECAR_COLUMNS,
    build_tables,
    compute_freeze_and_caption_metrics,
    compute_qc_verdict,
    detect_roi,
    download_master,
    parse_annotations,
    run_format_checks,
)
from respsync.io import read_manifest, write_manifest
from respsync.media import find_ffmpeg
from respsync.schema import MANIFEST_COLUMNS

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _load_cfg() -> dict:
    """Load config.yaml relative to this script's repo root."""
    repo_root = Path(__file__).resolve().parent.parent
    return load_config(repo_root / "config.yaml")


def _resolve_hdtf_paths(cfg: dict) -> tuple[Path, Path, Path, Path]:
    """Return (annotations_dir, master_dir, manifest_dir, root)."""
    root: Path = cfg["paths"]["root"]
    hdtf = cfg.get("hdtf", {})
    ann_dir = root / hdtf.get("annotations_dir", "data/raw/hdtf/HDTF_dataset")
    master_dir = root / hdtf.get("master_dir", "data/raw/hdtf/master")
    manifest_dir: Path = cfg["paths"]["manifests"]
    return ann_dir, master_dir, manifest_dir, root


def _manifest_path(manifest_dir: Path) -> Path:
    return manifest_dir / "hdtf.csv"


def _sidecar_path(manifest_dir: Path) -> Path:
    return manifest_dir / "hdtf_segments.csv"


def _load_or_empty_manifest(path: Path) -> pd.DataFrame:
    if path.exists():
        try:
            return read_manifest(path)
        except Exception as exc:
            log.warning("Could not read existing manifest (%s); starting fresh.", exc)
    return pd.DataFrame(columns=list(MANIFEST_COLUMNS))


def _load_or_empty_sidecar(path: Path) -> pd.DataFrame:
    if path.exists():
        try:
            df = pd.read_csv(path, dtype=object).fillna("")
            for col in SIDECAR_COLUMNS:
                if col not in df.columns:
                    df[col] = pd.Series([""] * len(df), dtype=object)
            df = df.astype(object)
            return df[list(SIDECAR_COLUMNS)]
        except Exception as exc:
            log.warning("Could not read existing sidecar (%s); starting fresh.", exc)
    return pd.DataFrame(columns=list(SIDECAR_COLUMNS), dtype=object)


def _save_sidecar(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


# ---------------------------------------------------------------------------
# Subcommand: segments
# ---------------------------------------------------------------------------


def cmd_segments(args: argparse.Namespace) -> None:
    """Parse annotations → write/merge manifest and sidecar (download_status=pending)."""
    cfg = _load_cfg()
    ann_dir, master_dir, manifest_dir, root = _resolve_hdtf_paths(cfg)
    min_seg_s = int(cfg.get("hdtf", {}).get("min_segment_s", 10))

    print(f"ffmpeg: {find_ffmpeg()}")
    print(f"annotations_dir: {ann_dir}")

    if not ann_dir.exists():
        log.error(
            "Annotations directory does not exist: %s\n"
            "Clone it with: git clone --depth 1 https://github.com/MRzzm/HDTF.git %s",
            ann_dir, ann_dir,
        )
        sys.exit(1)

    segments = parse_annotations(ann_dir, min_segment_s=min_seg_s)

    n_videos = len({s.video for s in segments})
    total_hours = sum(s.end_s - s.start_s for s in segments) / 3600

    manifest_path = _manifest_path(manifest_dir)
    sidecar_path = _sidecar_path(manifest_dir)
    existing_manifest = _load_or_empty_manifest(manifest_path)
    existing_sidecar = _load_or_empty_sidecar(sidecar_path)

    manifest_df, sidecar_df = build_tables(segments, existing_sidecar, existing_manifest)

    manifest_df = manifest_df.where(pd.notna(manifest_df), other="")
    write_manifest(manifest_df, manifest_path)
    _save_sidecar(sidecar_df, sidecar_path)

    print("\nSegments summary:")
    print(f"  Videos:   {n_videos}")
    print(f"  Segments: {len(segments)}")
    print(f"  Hours:    {total_hours:.2f}")
    print(f"\nManifest -> {manifest_path}")
    print(f"Sidecar  -> {sidecar_path}")


# ---------------------------------------------------------------------------
# Subcommand: download
# ---------------------------------------------------------------------------


def cmd_download(args: argparse.Namespace) -> None:
    """Download master video+audio for pending/failed videos."""
    cfg = _load_cfg()
    ann_dir, master_dir, manifest_dir, root = _resolve_hdtf_paths(cfg)
    hdtf_cfg = cfg.get("hdtf", {})
    dl_cfg = hdtf_cfg.get("download", {})
    sleep_between_s: float = float(dl_cfg.get("sleep_between_s", 5))

    print(f"ffmpeg: {find_ffmpeg()}")
    print(f"master_dir: {master_dir}")

    sidecar_path = _sidecar_path(manifest_dir)
    sidecar = _load_or_empty_sidecar(sidecar_path)

    if sidecar.empty:
        log.error("Sidecar is empty. Run 'segments' first.")
        sys.exit(1)

    # Select videos to download: pending or failed (or explicit list).
    mask = sidecar["download_status"].isin(["pending", "failed"])
    if args.videos:
        mask &= sidecar["video"].isin(args.videos)
    candidates = sidecar[mask][["video", "url"]].drop_duplicates().reset_index(drop=True)

    if args.limit:
        candidates = candidates.head(args.limit)

    n_total = len(candidates)
    print(f"\nDownloading {n_total} videos ...")

    n_ok = n_unavail = n_failed = 0
    total_bytes = 0

    for i, row in candidates.iterrows():
        video = row["video"]
        url = row["url"]
        print(f"\n[{i + 1}/{n_total}] {video}")

        vpath, apath, status, error = download_master(video, url, master_dir, dl_cfg)

        if status == "ok":
            n_ok += 1
            vb = vpath.stat().st_size if vpath else 0
            ab = apath.stat().st_size if apath else 0
            total_bytes += vb + ab
            # Paths stored relative to project root.
            mv_rel = str(vpath.relative_to(root)) if vpath else ""
            ma_rel = str(apath.relative_to(root)) if apath else ""
        elif status == "unavailable":
            n_unavail += 1
            mv_rel = ma_rel = ""
        else:
            n_failed += 1
            log.error("  FAILED %s: %s", video, error)
            mv_rel = ma_rel = ""

        # Update all sidecar rows for this video.
        sidecar = _load_or_empty_sidecar(sidecar_path)
        vid_mask = sidecar["video"] == video
        sidecar.loc[vid_mask, "download_status"] = status
        sidecar.loc[vid_mask, "download_error"] = error
        if mv_rel:
            sidecar.loc[vid_mask, "master_video"] = mv_rel
        if ma_rel:
            sidecar.loc[vid_mask, "master_audio"] = ma_rel

        _save_sidecar(sidecar, sidecar_path)

        if i < n_total - 1:
            time.sleep(sleep_between_s)

    total_mb = total_bytes / 1e6
    print("\nDownload summary:")
    print(f"  ok={n_ok}  unavailable={n_unavail}  failed={n_failed}")
    print(f"  Total on disk: {total_mb:.1f} MB")


# ---------------------------------------------------------------------------
# Subcommand: qc
# ---------------------------------------------------------------------------


def _qc_worker_segment(args: tuple) -> tuple[int, str, dict]:
    """Worker function to process one segment.

    Workers only compute; main process merges into sidecar and saves to disk.
    """
    idx, clip_id, start_s, end_s, mv_str, native_fps, qc_cfg, caption_override = args
    mv_path = Path(mv_str)

    # 1. ROI detection (fast sample frames with fps filter)
    roi = detect_roi(mv_path, start_s, end_s, qc_cfg)

    # 2. Freeze + Caption metrics (one decode of upper-body ROI at width 128)
    metrics = compute_freeze_and_caption_metrics(
        mv_path, start_s, end_s, roi, native_fps, qc_cfg
    )

    computed: dict[str, Any] = {}
    computed.update(roi)
    computed.update(metrics)
    if caption_override != "":
        computed["has_captions"] = caption_override

    return idx, clip_id, computed


def cmd_qc(args: argparse.Namespace) -> None:
    """Run format checks, ROI, freeze metrics, and QC verdict."""
    import concurrent.futures

    cfg = _load_cfg()
    ann_dir, master_dir, manifest_dir, root = _resolve_hdtf_paths(cfg)
    hdtf_cfg = cfg.get("hdtf", {})
    qc_cfg = hdtf_cfg.get("qc", {})
    workers = int(getattr(args, "workers", max(1, (os.cpu_count() or 2) - 1)))

    print(f"ffmpeg: {find_ffmpeg()}")
    print(f"workers: {workers}")

    manifest_path = _manifest_path(manifest_dir)
    sidecar_path = _sidecar_path(manifest_dir)
    sidecar = _load_or_empty_sidecar(sidecar_path)

    if sidecar.empty:
        log.error("Sidecar is empty. Run 'segments' and 'download' first.")
        sys.exit(1)

    mask = sidecar["download_status"] == "ok"
    if args.videos:
        mask &= sidecar["video"].isin(args.videos)

    # If --redo not set, skip segments that already have QC results.
    if not args.redo:
        already_done = sidecar["qc_pass"].notna() & (sidecar["qc_pass"] != "")
        mask &= ~already_done

    if args.limit:
        candidates_idx = sidecar[mask].index[: args.limit]
    else:
        candidates_idx = sidecar[mask].index

    n_total = len(candidates_idx)
    print(f"\nRunning QC on {n_total} segments (workers={workers}) ...")

    # Load manual caption labels if present
    caption_labels_map: dict[str, str] = {}
    labels_rel = qc_cfg.get("caption_labels", "")
    if labels_rel:
        labels_path = root / labels_rel
        if labels_path.exists():
            try:
                ldf = pd.read_csv(labels_path, dtype=object).fillna("")
                for _, lrow in ldf.iterrows():
                    cid = lrow.get("clip_id")
                    if cid:
                        caption_labels_map[cid] = lrow.get("has_captions", "")
            except Exception as exc:  # noqa: BLE001
                log.warning("caption_labels: could not read %s: %s", labels_path, exc)

    def _process_result(idx: int, clip_id: str, computed: dict, count: int) -> None:
        for k, v in computed.items():
            sidecar.at[idx, k] = v

        # QC verdict
        qc_pass, qc_reason = compute_qc_verdict(sidecar.loc[idx], qc_cfg)
        sidecar.at[idx, "qc_pass"] = qc_pass
        sidecar.at[idx, "qc_reason"] = qc_reason

        # Update manifest fps / audio_sr
        _update_manifest_from_sidecar(manifest_path, sidecar.loc[idx])

        print(
            f"[{count}/{n_total}] {clip_id} ... qc_pass={qc_pass}",
            "" if not qc_reason else f"({qc_reason})",
        )

        # Persist after each segment: merge into latest on-disk sidecar
        current_disk = _load_or_empty_sidecar(sidecar_path)
        for col in SIDECAR_COLUMNS:
            current_disk.at[idx, col] = sidecar.at[idx, col]
        _save_sidecar(current_disk, sidecar_path)

    # Run format checks per video inside the loop and dispatch tasks
    videos_checked = set()
    task_items: list[tuple] = []
    for idx in candidates_idx:
        video = sidecar.at[idx, "video"]
        if video not in videos_checked:
            if (
                sidecar.at[idx, "native_fps"] in ("", None)
                or sidecar.at[idx, "cfr"] in ("", None)
            ):
                sidecar = run_format_checks(sidecar, root, videos=[video])
                sidecar = sidecar.astype(object)
                current_disk = _load_or_empty_sidecar(sidecar_path)
                vid_mask = sidecar["video"] == video
                for col in [
                    "native_fps",
                    "cfr",
                    "width",
                    "height",
                    "audio_sr",
                    "audio_ch",
                    "n_frames",
                    "qc_reason",
                ]:
                    for v_idx in sidecar[vid_mask].index:
                        current_disk.at[v_idx, col] = sidecar.at[v_idx, col]
                _save_sidecar(current_disk, sidecar_path)
            videos_checked.add(video)

        row = sidecar.loc[idx]
        clip_id = row["clip_id"]
        start_s = float(row["start_s"])
        end_s = float(row["end_s"])
        mv_rel = str(row.get("master_video", "") or "")
        if not mv_rel:
            log.warning("QC: no master_video for %s, skipping.", clip_id)
            continue
        mv_path = root / mv_rel
        if not mv_path.exists():
            log.warning("QC: master_video not found: %s", mv_path)
            continue
        native_fps = float(row.get("native_fps") or 0)
        cap_override = caption_labels_map.get(clip_id, "")
        task_items.append((
            idx,
            clip_id,
            start_s,
            end_s,
            str(mv_path),
            native_fps,
            qc_cfg,
            cap_override,
        ))

    completed_count = 0
    if workers > 1 and len(task_items) > 1:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as executor:
            future_map = {
                executor.submit(_qc_worker_segment, item): item for item in task_items
            }
            for future in concurrent.futures.as_completed(future_map):
                completed_count += 1
                idx, clip_id, computed = future.result()
                _process_result(idx, clip_id, computed, completed_count)
    else:
        for item in task_items:
            completed_count += 1
            idx, clip_id, computed = _qc_worker_segment(item)
            _process_result(idx, clip_id, computed, completed_count)

    # Final summary.
    done = sidecar.loc[candidates_idx]
    n_pass = (done["qc_pass"].astype(str) == "1").sum()
    n_fail = (done["qc_pass"].astype(str) == "0").sum()
    print(f"\nQC done: pass={n_pass}  fail={n_fail}")
    if n_fail > 0:
        reasons = []
        for r in done[done["qc_pass"].astype(str) == "0"]["qc_reason"]:
            reasons.extend(str(r).split(";"))
        from collections import Counter

        counts = Counter(r for r in reasons if r)
        print("  Failure reasons:", dict(counts))


def _update_manifest_from_sidecar(manifest_path: Path, srow: pd.Series) -> None:
    """Update fps and audio_sr in the manifest for this clip_id."""
    if not manifest_path.exists():
        return
    try:
        mdf = read_manifest(manifest_path)
        mask = mdf["clip_id"] == srow["clip_id"]
        if mask.any():
            fps_val = srow.get("native_fps")
            asr_val = srow.get("audio_sr")
            if fps_val not in ("", None):
                mdf.loc[mask, "fps"] = float(fps_val)
            if asr_val not in ("", None):
                mdf.loc[mask, "audio_sr"] = int(float(asr_val))
            write_manifest(mdf, manifest_path)
    except Exception as exc:  # noqa: BLE001
        log.warning("Could not update manifest fps/audio_sr: %s", exc)


# ---------------------------------------------------------------------------
# Subcommand: preview
# ---------------------------------------------------------------------------


def _draw_boxes_on_image(
    img: Image.Image,
    row: pd.Series | dict,
    nw: int,
    nh: int,
    shoulder_band_h: list[float] | tuple[float, float] = (1.1, 1.9),
) -> None:
    """Draw face box (blue), shoulder band (red), upper-body ROI (green)."""
    orig_w, orig_h = img.size
    sx = orig_w / nw if nw > 0 else 1.0
    sy = orig_h / nh if nh > 0 else 1.0
    draw = ImageDraw.Draw(img)

    fx_val = row.get("face_x")
    fy_val = row.get("face_y")
    fw_val = row.get("face_w")
    fh_val = row.get("face_h")

    # 1. Face box (blue)
    if all(v not in ("", None) for v in (fx_val, fy_val, fw_val, fh_val)):
        fx, fy, fw, fh = float(fx_val), float(fy_val), float(fw_val), float(fh_val)
        bx0 = int(round(fx * sx))
        by0 = int(round(fy * sy))
        bx1 = int(round((fx + fw) * sx))
        by1 = int(round((fy + fh) * sy))
        draw.rectangle([bx0, by0, bx1, by1], outline="blue", width=2)

        # 2. Shoulder band (red)
        frac_top = float(shoulder_band_h[0])
        frac_bot = float(shoulder_band_h[1])
        sb_x0 = max(0, int(round(fx - 0.9 * fw)))
        sb_x1 = min(nw, int(round(fx + 1.9 * fw)))
        sb_y0 = max(0, int(round(fy + frac_top * fh)))
        sb_y1 = min(nh, int(round(fy + frac_bot * fh)))
        draw.rectangle(
            [int(round(sb_x0 * sx)), int(round(sb_y0 * sy)),
             int(round(sb_x1 * sx)), int(round(sb_y1 * sy))],
            outline="red",
            width=2,
        )

    # 3. Upper-body ROI (green)
    rx_val = row.get("roi_x")
    ry_val = row.get("roi_y")
    rw_val = row.get("roi_w")
    rh_val = row.get("roi_h")
    if all(v not in ("", None) for v in (rx_val, ry_val, rw_val, rh_val)):
        rx, ry, rw, rh = float(rx_val), float(ry_val), float(rw_val), float(rh_val)
        draw.rectangle(
            [int(round(rx * sx)), int(round(ry * sy)),
             int(round((rx + rw) * sx)), int(round((ry + rh) * sy))],
            outline="lime",
            width=2,
        )


def cmd_preview(args: argparse.Namespace) -> None:
    """Generate preview sheets with 3 boxes and montage _all.jpg."""
    import io as _io
    import subprocess


    cfg = _load_cfg()
    ann_dir, master_dir, manifest_dir, root = _resolve_hdtf_paths(cfg)
    shoulder_band_h = cfg.get("hdtf", {}).get("qc", {}).get("shoulder_band_h", [1.1, 1.9])

    ffmpeg = find_ffmpeg()
    print(f"ffmpeg: {ffmpeg}")

    sidecar_path = _sidecar_path(manifest_dir)
    sidecar = _load_or_empty_sidecar(sidecar_path)

    if sidecar.empty:
        log.error("Sidecar is empty. Run 'segments' first.")
        sys.exit(1)

    out_dir = Path(args.out) if args.out else root / "outputs" / "hdtf_preview"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.clip_id and not args.all:
        target_rows = sidecar[sidecar["clip_id"] == args.clip_id]
        if target_rows.empty:
            log.error("clip_id %r not found in sidecar.", args.clip_id)
            sys.exit(1)
    else:
        target_rows = sidecar[sidecar["download_status"] == "ok"]

    print(f"Generating previews for {len(target_rows)} segments ...")

    montage_tiles = []

    for _, row in target_rows.iterrows():
        clip_id = row["clip_id"]
        mv_rel = str(row.get("master_video", "") or "")
        if not mv_rel:
            log.warning("No master_video for %s, skipping.", clip_id)
            continue
        master_video = root / mv_rel
        if not master_video.exists():
            log.warning("master_video not found: %s, skipping.", master_video)
            continue

        start_s = float(row["start_s"])
        end_s = float(row["end_s"])
        dur_s = end_s - start_s

        # Probe native resolution
        nw = int(float(row.get("width") or 1280))
        nh = int(float(row.get("height") or 720))

        clip_safe = clip_id.replace(":", "__")
        out_path = out_dir / f"{clip_safe}_sheet.jpg"

        # 1. Contact sheet (4 evenly-spaced frames)
        tiles = []
        for frac in [0.1, 0.36, 0.63, 0.9]:
            t = start_s + frac * dur_s
            cmd = [
                ffmpeg, "-v", "error",
                "-ss", f"{t:.3f}",
                "-i", str(master_video),
                "-frames:v", "1",
                "-vf", "scale=-2:360",
                "-f", "image2pipe",
                "-vcodec", "png",
                "-",
            ]
            result = subprocess.run(cmd, capture_output=True, timeout=60)
            if result.returncode != 0 or not result.stdout:
                continue
            img = Image.open(_io.BytesIO(result.stdout)).convert("RGB")
            _draw_boxes_on_image(img, row, nw, nh, shoulder_band_h)
            tiles.append(img)

        if tiles:
            sheet_w = sum(t.width for t in tiles)
            sheet_h = max(t.height for t in tiles)
            sheet = Image.new("RGB", (sheet_w, sheet_h))
            x = 0
            for t in tiles:
                sheet.paste(t, (x, 0))
                x += t.width
            sheet.save(out_path, quality=85)
            print(f"Preview saved: {out_path.name}")

        # 2. Mid-segment frame for montage (scaled to 480x270 — 16:9 at 480px wide)
        TILE_W = 480
        TILE_H = 270
        mid_t = start_s + 0.5 * dur_s
        cmd_mid = [
            ffmpeg, "-v", "error",
            "-ss", f"{mid_t:.3f}",
            "-i", str(master_video),
            "-frames:v", "1",
            "-vf", f"scale={TILE_W}:{TILE_H}",
            "-f", "image2pipe",
            "-vcodec", "png",
            "-",
        ]
        res_mid = subprocess.run(cmd_mid, capture_output=True, timeout=60)
        if res_mid.returncode == 0 and res_mid.stdout:
            tile_img = Image.open(_io.BytesIO(res_mid.stdout)).convert("RGB")
            _draw_boxes_on_image(tile_img, row, nw, nh, shoulder_band_h)

            # Draw clip_id text (large) with dark backdrop
            text = str(clip_id)
            draw = ImageDraw.Draw(tile_img)
            # Try a larger font for legibility on 480px tiles
            font = None
            try:
                font = ImageFont.load_default(size=14)
            except TypeError:
                try:
                    font = ImageFont.load_default()
                except Exception:
                    font = None
            if hasattr(draw, "textbbox"):
                bbox = draw.textbbox((5, 5), text, font=font)
            else:
                bbox = (5, 5, 5 + len(text) * 8, 20)
            draw.rectangle([bbox[0] - 2, bbox[1] - 2, bbox[2] + 2, bbox[3] + 2], fill=(0, 0, 0))
            draw.text((5, 5), text, fill=(255, 255, 255), font=font)

            montage_tiles.append(tile_img)

    # 3. Create paged montage: 5 cols × 6 rows = 30 tiles/page
    #    Pages: _all_01.jpg, _all_02.jpg, ...
    if montage_tiles:
        COLS = 5
        ROWS_PER_PAGE = 6
        PAGE_SIZE = COLS * ROWS_PER_PAGE  # 30 tiles/page
        TILE_W = 480
        TILE_H = 270
        n = len(montage_tiles)
        n_pages = (n + PAGE_SIZE - 1) // PAGE_SIZE
        page_paths = []
        for page_idx in range(n_pages):
            start_i = page_idx * PAGE_SIZE
            page_tiles = montage_tiles[start_i: start_i + PAGE_SIZE]
            rows_this = (len(page_tiles) + COLS - 1) // COLS
            page_img = Image.new(
                "RGB", (COLS * TILE_W, rows_this * TILE_H), color=(20, 20, 20)
            )
            for i, tile in enumerate(page_tiles):
                c = i % COLS
                r = i // COLS
                page_img.paste(tile, (c * TILE_W, r * TILE_H))
            page_name = f"_all_{page_idx + 1:02d}.jpg"
            page_path = out_dir / page_name
            page_img.save(page_path, quality=90)
            page_paths.append(page_path)
            print(f"Montage page saved: {page_name} ({len(page_tiles)} tiles)")
        print(f"\nMontage: {n} tiles across {n_pages} page(s), {COLS}×{ROWS_PER_PAGE}/page")


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hdtf",
        description="HDTF data pipeline CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # segments
    sub.add_parser(
        "segments",
        help="Parse annotations -> write/merge hdtf.csv and hdtf_segments.csv.",
    )

    # download
    p_dl = sub.add_parser("download", help="Download master streams for pending/failed videos.")
    p_dl.add_argument("--videos", nargs="+", default=None, metavar="V",
                       help="Restrict to these video names.")
    p_dl.add_argument("--limit", type=int, default=None, metavar="N",
                       help="Process at most N videos.")

    # qc
    p_qc = sub.add_parser("qc", help="Run format checks, ROI, freeze metrics, QC verdict.")
    p_qc.add_argument("--videos", nargs="+", default=None, metavar="V",
                       help="Restrict to these video names.")
    p_qc.add_argument("--limit", type=int, default=None, metavar="N",
                       help="Process at most N segments.")
    p_qc.add_argument("--redo", action="store_true",
                       help="Re-run QC even for segments that already have results.")
    p_qc.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1), metavar="N",
                       help="Number of parallel worker processes (default: max(1, cpu_count-1)).")

    # preview
    p_prev = sub.add_parser("preview", help="Write contact sheet JPGs and montage.")
    p_prev.add_argument("--clip-id", default=None, metavar="ID",
                         help="Specific clip_id to preview (optional).")
    p_prev.add_argument("--all", action="store_true",
                         help="Generate previews for all downloaded segments plus montage.")
    p_prev.add_argument("--out", default=None, metavar="DIR",
                         help="Output directory (default: outputs/hdtf_preview/).")

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    dispatch = {
        "segments": cmd_segments,
        "download": cmd_download,
        "qc": cmd_qc,
        "preview": cmd_preview,
    }
    dispatch[args.command](args)


if __name__ == "__main__":
    main()
