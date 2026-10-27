"""Pack metadata and configs needed for remote execution on vast.ai.

Generates outputs/h1/vast_meta.zip containing:
- outputs/h1/windows.csv
- outputs/h1/shoulder_boxes_480.csv
- outputs/hdtf_subtitle_check/subtitle_marks.csv
- data/manifests/hdtf_segments.csv
- outputs/runs/h0_20261009/breath_params.json (or outputs/h0/breath_params.json)
- outputs/h1/encode_spec.yaml
- outputs/h1/jobs.csv
- outputs/h1/pilot/done/*.json
- config.yaml

Videos are NOT included (they come from Drive).
"""

from __future__ import annotations

import logging
import zipfile
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger("pack_for_vast")


def pack_metadata(repo_root: Path | None = None) -> Path:
    if repo_root is None:
        repo_root = Path(__file__).resolve().parent.parent

    out_zip = repo_root / "outputs/h1/vast_meta.zip"
    out_zip.parent.mkdir(parents=True, exist_ok=True)

    # Candidate file list
    single_files: list[Path] = [
        repo_root / "outputs/h1/windows.csv",
        repo_root / "outputs/h1/shoulder_boxes_480.csv",
        repo_root / "outputs/hdtf_subtitle_check/subtitle_marks.csv",
        repo_root / "data/manifests/hdtf_segments.csv",
        repo_root / "outputs/h1/encode_spec.yaml",
        repo_root / "outputs/h1/jobs.csv",
        repo_root / "config.yaml",
    ]

    # Breath params: check runs path first, then h0 path
    bp_1 = repo_root / "outputs/runs/h0_20261009/breath_params.json"
    bp_2 = repo_root / "outputs/h0/breath_params.json"
    if bp_1.exists():
        single_files.append(bp_1)
    elif bp_2.exists():
        single_files.append(bp_2)

    pilot_done_dir = repo_root / "outputs/h1/pilot/done"
    pilot_files = sorted(pilot_done_dir.glob("*.json")) if pilot_done_dir.exists() else []

    all_files_to_pack: list[tuple[Path, str]] = []

    for f in single_files:
        if f.exists():
            arcname = f.relative_to(repo_root).as_posix()
            all_files_to_pack.append((f, arcname))
        else:
            log.warning("File not found, skipping: %s", f)

    for pf in pilot_files:
        arcname = pf.relative_to(repo_root).as_posix()
        all_files_to_pack.append((pf, arcname))

    log.info("Packing %d files into %s ...", len(all_files_to_pack), out_zip)

    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fpath, arcname in all_files_to_pack:
            zf.write(fpath, arcname)

    size_bytes = out_zip.stat().st_size
    size_mb = size_bytes / (1024 * 1024)

    print("\n" + "=" * 60)
    print(f"VAST METADATA ARCHIVE: {out_zip}")
    print(f"Total files: {len(all_files_to_pack)}")
    print(f"Archive size: {size_mb:.2f} MB ({size_bytes:,} bytes)")
    print("=" * 60)
    print("Contents summary:")
    # Print non-pilot files
    for _, arcname in all_files_to_pack:
        if "pilot/done" not in arcname:
            print(f"  - {arcname}")
    print(f"  - outputs/h1/pilot/done/*.json ({len(pilot_files)} receipt files)")
    print("=" * 60 + "\n")

    return out_zip


if __name__ == "__main__":
    pack_metadata()
