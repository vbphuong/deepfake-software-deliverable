"""Preparation helpers for fake generation and H1 (PLAN_03).

Covers:
- Subtitle shoulder box clipping (§A1)
- Music / high pause rate detection filter (§A1)
- Non-overlapping window tiling (§A2)
- Speaker-level stratified splitting (§A2)
- Encode spec generation and hashing (§A3)
- Job manifest creation for F1/F2/F3 (§A6)
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import logging
import math
import subprocess
import wave
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

from respsync.breath import detect_pause_events, extract_audio_features
from respsync.media import find_ffmpeg, read_audio

log = logging.getLogger(__name__)


def scale_face_box_to_target(
    face_box: dict[str, Any],
    native_w: int,
    native_h: int,
    target_h: int = 480,
) -> tuple[dict[str, float], int, int]:
    """Scale native face box and dimensions to target height while keeping aspect ratio.

    Matches ffmpeg -vf 'scale=-2:<target_h>'.
    Target width is rounded to nearest even integer.

    Parameters
    ----------
    face_box : dict
        Dict with 'face_x', 'face_y', 'face_w', 'face_h'.
    native_w, native_h : int
        Native video dimensions.
    target_h : int
        Target video height (default 480).

    Returns
    -------
    tuple[dict, int, int]
        (scaled_face_box, target_w, target_h)
    """
    if native_h <= 0 or native_w <= 0:
        raise ValueError(f"Invalid native dimensions: {native_w}x{native_h}")

    target_w = int(2 * round((native_w * target_h) / (native_h * 2)))
    target_w = max(2, target_w)

    scale_x = target_w / float(native_w)
    scale_y = target_h / float(native_h)

    scaled_box = {
        "face_x": float(face_box["face_x"]) * scale_x,
        "face_y": float(face_box["face_y"]) * scale_y,
        "face_w": float(face_box["face_w"]) * scale_x,
        "face_h": float(face_box["face_h"]) * scale_y,
    }

    return scaled_box, target_w, target_h


def clip_shoulder_box(
    crop_str: str | None,
    subtitle_top_y: float,
    min_height_frac: float = 0.4,
) -> tuple[bool, str | None]:
    """Clip a shoulder box crop string (w:h:x:y) to y < subtitle_top_y - 10.

    Parameters
    ----------
    crop_str : str or None
        ffmpeg crop string "w:h:x:y", or None if not detected/usable.
    subtitle_top_y : float
        Native y-coordinate of the highest subtitle text line.
    min_height_frac : float
        Minimum fraction of original height required to keep the box (default 0.4).

    Returns
    -------
    tuple[bool, str | None]
        (keep, new_crop_str).
        If crop_str is None, returns (True, None).
        If clipped box height < min_height_frac * orig_h, returns (False, None).
    """
    if crop_str is None:
        return True, None

    parts = crop_str.split(":")
    if len(parts) != 4:
        raise ValueError(f"Invalid crop string: {crop_str}")

    w, h, x, y = int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3])
    if h <= 0:
        return False, None

    y_top = y
    y_bot = y + h
    clip_limit_y = int(round(subtitle_top_y - 10))

    # If subtitle is completely below the shoulder box, no clipping needed
    if clip_limit_y >= y_bot:
        return True, crop_str

    # If subtitle is at or above the top of the box, height is 0
    if clip_limit_y <= y_top:
        return False, None

    new_h = clip_limit_y - y_top
    if new_h < (min_height_frac * h):
        return False, None

    # Keep height even for video encoders
    new_h = new_h - (new_h % 2)
    if new_h < 2:
        return False, None

    return True, f"{w}:{new_h}:{x}:{y_top}"


def clip_segment_shoulder_boxes(
    crop_l: str | None,
    crop_r: str | None,
    subtitle_top_y: float,
    min_height_frac: float = 0.4,
) -> tuple[bool, str | None, str | None]:
    """Clip both shoulder boxes to y < subtitle_top_y - 10.

    Both boxes are clipped to the same horizontal line.
    If either existing box fails the height threshold, returns (False, None, None).
    If both boxes are None initially, returns (False, None, None).
    """
    if crop_l is None and crop_r is None:
        return False, None, None

    keep_l, new_l = clip_shoulder_box(crop_l, subtitle_top_y, min_height_frac)
    keep_r, new_r = clip_shoulder_box(crop_r, subtitle_top_y, min_height_frac)

    if not keep_l or not keep_r:
        return False, None, None

    if new_l is None and new_r is None:
        return False, None, None

    return True, new_l, new_r


def parse_subtitle_marks(path: str | Path) -> dict[str, dict[str, Any]]:
    """Parse outputs/hdtf_subtitle_check/subtitle_marks.csv.

    Columns: clip_id, speaker, dur_s, native_h, shoulder_box_y_top,
             shoulder_box_y_bottom, verdict, subtitle_top_y, labeler, note.

    Returns
    -------
    dict[str, dict]
        clip_id -> {'verdict': str, 'subtitle_top_y': float or None}
    """
    p = Path(path)
    if not p.exists():
        return {}

    df = pd.read_csv(p)
    marks: dict[str, dict[str, Any]] = {}
    for _, row in df.iterrows():
        cid = str(row["clip_id"]).strip()
        verdict = str(row.get("verdict", "")).strip().lower()
        if pd.isna(row.get("verdict")) or not verdict or verdict == "nan":
            verdict = "empty"

        top_y_raw = row.get("subtitle_top_y")
        try:
            top_y = float(top_y_raw) if pd.notna(top_y_raw) else None
        except (ValueError, TypeError):
            top_y = None

        marks[cid] = {
            "verdict": verdict,
            "subtitle_top_y": top_y,
            "labeler": str(row.get("labeler", "")),
            "note": str(row.get("note", "")),
        }
    return marks


def compute_audio_pause_rate(
    master_audio: str | Path,
    start_s: float,
    dur_s: float,
    k_db: float = 6.0,
    smooth_frames: int = 5,
    min_s: float = 0.2,
    max_s: float = 1.5,
    fill_s: float = 0.05,
    cached_events: list[dict] | None = None,
) -> tuple[float, list[dict]]:
    """Compute pause detector event rate in events/min.

    Parameters
    ----------
    master_audio : str | Path
        Path to master audio file.
    start_s : float
        Segment start in seconds.
    dur_s : float
        Segment duration in seconds.
    cached_events : list[dict] or None
        Pre-extracted events if already available.

    Returns
    -------
    tuple[float, list[dict]]
        (events_per_min, events)
    """
    if dur_s <= 0:
        return 0.0, []

    if cached_events is not None:
        rate = len(cached_events) / (dur_s / 60.0)
        return float(rate), cached_events

    audio = read_audio(master_audio, start_s=start_s, dur_s=dur_s, sr=16000)
    feats = extract_audio_features(audio, sr=16000)
    _, _, events = detect_pause_events(
        feats["E"],
        feats["N"],
        k_db=k_db,
        smooth_frames=smooth_frames,
        min_s=min_s,
        max_s=max_s,
        fill_s=fill_s,
    )
    rate = len(events) / (dur_s / 60.0)
    return float(rate), events


def tile_windows_for_speaker(
    sub_segments: list[dict[str, Any]],
    window_len_s: float = 30.0,
    max_windows: int = 6,
) -> list[dict[str, Any]]:
    """Tile non-overlapping windows from subsegment starts, at most max_windows per speaker.

    Parameters
    ----------
    sub_segments : list[dict]
        Each dict has 'speaker', 'clip_id', 'sub_id', 'sub_start', 'sub_end',
        'shoulder_box_L', 'shoulder_box_R', 'subtitle_clipped', 'group'.
    window_len_s : float
        Window length in seconds (default 30.0).
    max_windows : int
        Maximum windows per speaker (default 6).

    Returns
    -------
    list[dict]
        Windows in order, with start_s, end_s, len_s, window_id.
    """
    windows: list[dict[str, Any]] = []

    for sub in sub_segments:
        if len(windows) >= max_windows:
            break

        s_start = float(sub["sub_start"])
        s_end = float(sub["sub_end"])
        dur = s_end - s_start
        n_w = int(dur // window_len_s)

        for w_idx in range(n_w):
            if len(windows) >= max_windows:
                break

            w_start = s_start + w_idx * window_len_s
            w_end = w_start + window_len_s
            c_stem = str(sub["clip_id"]).replace(":", "__")
            sub_tag = str(sub.get("sub_idx", 0))
            w_id = f"{c_stem}__s{sub_tag}__w{w_idx}"

            windows.append({
                "window_id": w_id,
                "speaker": sub["speaker"],
                "group": sub["group"],
                "clip_id": sub["clip_id"],
                "sub_id": sub.get("sub_id", f"{sub['clip_id']}#{sub_tag}"),
                "start_s": round(w_start, 3),
                "end_s": round(w_end, 3),
                "len_s": round(window_len_s, 3),
                "shoulder_box_L": sub.get("shoulder_box_L"),
                "shoulder_box_R": sub.get("shoulder_box_R"),
                "subtitle_clipped": int(sub.get("subtitle_clipped", 0)),
            })

    return windows


def split_speakers_stratified(
    speakers: list[str],
    speaker_groups: dict[str, str],
    h0_dev_speakers: set[str] | list[str],
    seed: int = 42,
    train_ratio: float = 0.60,
    val_ratio: float = 0.20,
    test_ratio: float = 0.20,
) -> dict[str, str]:
    """Split speakers into train / val / test stratified by group.

    Guarantees:
    - All h0_dev_speakers are placed into 'train'.
    - No speaker appears in more than one split.
    - Deterministic with the given seed.
    - Proportions scale with pool size (120/40/40 target at N=200).
    """
    dev_set = set(h0_dev_speakers).intersection(set(speakers))
    non_dev = sorted([s for s in speakers if s not in dev_set])

    total_n = len(speakers)
    target_val = int(round(total_n * val_ratio))
    target_test = int(round(total_n * test_ratio))

    if not non_dev:
        return {s: "train" for s in dev_set}

    splits: dict[str, str] = {s: "train" for s in dev_set}

    # Groups for non-dev speakers
    non_dev_groups = [speaker_groups.get(s, "UNKNOWN") for s in non_dev]

    # Test split
    test_frac = target_test / len(non_dev)
    test_frac = min(max(test_frac, 0.05), 0.5)

    remaining_spks, test_spks = train_test_split(
        non_dev,
        test_size=target_test,
        stratify=non_dev_groups,
        random_state=seed,
    )

    for s in test_spks:
        splits[s] = "test"

    # Val split
    rem_groups = [speaker_groups.get(s, "UNKNOWN") for s in remaining_spks]
    if len(remaining_spks) > target_val:
        train_spks, val_spks = train_test_split(
            remaining_spks,
            test_size=target_val,
            stratify=rem_groups,
            random_state=seed,
        )
        for s in val_spks:
            splits[s] = "val"
        for s in train_spks:
            splits[s] = "train"
    else:
        for s in remaining_spks:
            splits[s] = "val"

    return splits


def get_default_encode_spec() -> dict[str, Any]:
    """Return the standard encode specification dictionary (PLAN_03 §A3)."""
    return {
        "video": {
            "codec": "libx264",
            "pix_fmt": "yuv420p",
            "crf": 23,
            "preset": "medium",
            "fps": 25,
            "cfr": True,
            "height": 480,
            "scale_filter": "scale=-2:480",
        },
        "audio": {
            "codec": "aac",
            "bitrate": "128k",
            "sample_rate": 44100,
            "channels": 1,
        },
    }


def compute_encode_spec_hash(spec: dict[str, Any]) -> str:
    """Compute deterministic SHA256 hex digest of the encode spec."""
    raw = json.dumps(spec, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:8]


def write_encode_spec(path: str | Path, spec: dict[str, Any] | None = None) -> str:
    """Write encode_spec.yaml and return its hash."""
    if spec is None:
        spec = get_default_encode_spec()
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        yaml.safe_dump(spec, f, sort_keys=False)
    return compute_encode_spec_hash(spec)


TTS_PASSAGES: list[str] = [
    # 1. 77 words
    (
        "Astronomers rely on reflecting telescopes equipped with large curved mirrors to gather "
        "faint light from distant galaxies. As optical engineering advanced throughout the "
        "nineteenth century, silvered glass reflectors replaced heavy metal mirrors, "
        "significantly improving image clarity and resolution. Modern observatories positioned "
        "high on volcanic peaks now combine adaptive optics with computer algorithms to cancel "
        "atmospheric distortion. These instruments enable scientists to trace cosmic evolution, "
        "measure stellar distances, and discover planets orbiting remote stars across the "
        "observable universe."
    ),
    # 2. 79 words
    (
        "Early classification systems in public libraries organized printed volumes according "
        "to broad academic categories, but expanding collections required more precise "
        "organizational frameworks. Librarians developed numerical schemes that assigned "
        "standardized codes to specific topics, allowing readers to locate books on open "
        "shelves quickly. Cross-referenced subject indices and author directories simplified "
        "research across multi-volume encyclopedias and specialized treatises. Today, digital "
        "catalog records preserve bibliographic history and ensure that researchers around the "
        "world can locate rare manuscripts held in international reference archives."
    ),
    # 3. 81 words
    (
        "Navigators crossing wide oceans previously depended on astronomical observations and "
        "magnetic compasses, yet determining longitude accurately at sea remained an enduring "
        "challenge. The invention of the marine chronometer in the eighteenth century solved "
        "this difficulty by maintaining precise timekeeping despite ship motion and fluctuating "
        "temperatures. Sailors could compare their local solar noon with reference time at a "
        "prime meridian to calculate exact coordinates. This technological breakthrough reduced "
        "maritime shipwrecks, accelerated global commerce, and dramatically improved the "
        "accuracy of coastal navigational charts."
    ),
    # 4. 76 words
    (
        "Atmospheric scientists monitor shifts in atmospheric pressure using sensitive "
        "barometers to anticipate emerging weather patterns across large continental regions. "
        "When high pressure settles over a territory, descending air currents typically produce "
        "clear skies, mild temperatures, and calm winds. Conversely, low pressure zones "
        "encourage upward air motion, leading to condensation, cloud buildup, and sustained "
        "precipitation. By combining surface sensor networks with satellite radar data, modern "
        "meteorological stations predict storm trajectories and provide early warnings to "
        "agricultural communities."
    ),
    # 5. 78 words
    (
        "The outer shell of the Earth consists of rigid tectonic plates that float slowly upon "
        "the denser, semi-fluid mantle beneath them. Over millions of years, the convective "
        "motion of molten rock drives these plates together along convergent boundaries or "
        "pulls them apart at mid-ocean ridges. Where plates collide, immense compressive stress "
        "forces continental crust upward to build jagged mountain ranges. Geologists analyze "
        "seismic shockwaves and volcanic mineral samples to map deep subduction zones and "
        "understand prehistoric continental drift."
    ),
    # 6. 84 words
    (
        "Potters prepare ceramic glazes by blending finely ground minerals such as silica, "
        "feldspar, and limestone with metallic colorants in water suspensions. When artisans "
        "apply this liquid mixture to bisque-fired clay vessels and place them inside "
        "high-temperature kilns, intense heat melts the powdered particles into a smooth glassy "
        "coating. Metallic oxides like copper, cobalt, and iron react with kiln atmospheres to "
        "produce brilliant shades of green, blue, and earthy red upon cooling. Ceramicists "
        "carefully balance glaze recipes to prevent surface crazing or bubbling during firing."
    ),
    # 7. 76 words
    (
        "Before the invention of movable metal type in the fifteenth century, scribes "
        "hand-copied entire manuscripts, making printed literature scarce and costly. "
        "Typographers carved individual alphabetical characters onto durable steel punches, "
        "which they pressed into softer metal matrices to cast uniform lead letters. Assembled "
        "into wooden galleys, inked with oil-based pigment, and pressed onto linen paper, "
        "movable type allowed rapid production of identical pages. This mechanical process "
        "stimulated literacy, standardized grammar, and democratized access to scientific "
        "knowledge."
    ),
    # 8. 78 words
    (
        "Municipal civil engineers design urban water networks to supply safe drinking water "
        "reliably across vast metropolitan districts through underground pressurized pipelines. "
        "Treatment facilities first filter raw lake water through sand beds and apply measured "
        "disinfection agents to eliminate microscopic pathogens. High-elevation storage "
        "reservoirs and automated booster pumps maintain consistent hydrodynamic pressure "
        "throughout the municipal grid. Routine pressure monitoring and acoustic leak detection "
        "prevent pipe ruptures, ensuring steady fire hydrant access and uninterrupted household "
        "delivery during peak morning hours."
    ),
    # 9. 79 words
    (
        "The upper canopy of temperate forests forms a complex aerial habitat where birds, "
        "climbing mammals, and epiphytic lichens thrive high above the ground. Dense foliage "
        "captures incoming sunlight to drive photosynthesis while shielding the forest floor "
        "from excessive heat and harsh torrential downpours. Fallen leaves and broken twigs "
        "accumulate in tree hollows, creating moist pockets of rich organic humus that support "
        "specialized beetle colonies and fungal networks. Forest ecologists climb into canopies "
        "using rope rigging to document species interactions."
    ),
    # 10. 78 words
    (
        "Master masons construct stone arches by dressing wedge-shaped blocks of granite or "
        "limestone to fit tightly against one another along a curve. Wooden scaffolding "
        "temporarily supports the stones until the central keystone drops into place at the "
        "apex of the structure. Once wedged firmly, lateral compressive forces transfer the "
        "weight of the overhead wall downward into sturdy vertical abutments. Centuries-old "
        "viaducts, cathedrals, and gatehouses demonstrate that well-engineered masonry arches "
        "endure earthquake tremors and seasonal thermal contraction remarkably well."
    ),
    # 11. 79 words
    (
        "Arid desert landscapes often conceal extensive underground aquifers that collect "
        "rainwater falling on distant mountain chains hundreds of miles away. Water seeps "
        "slowly through permeable layers of sandstone and gravel until subterranean faults "
        "force the natural groundwater upward to the surface. These perennial natural springs "
        "sustain verdant desert oases where date palms, fig trees, and migratory waterfowl "
        "flourish amid surrounding dunes. Traditional nomadic communities established trade "
        "routes connecting these vital desert watering holes across the Sahara and Arabian "
        "deserts."
    ),
    # 12. 78 words
    (
        "Glaciers form over decades as heavy winter snowfall accumulates in cold mountain "
        "valleys without completely melting during brief summer seasons. The sheer weight of "
        "overlying snow compresses lower layers into dense crystalline blue ice, which "
        "eventually begins to flow downslope under gravity. As the immense ice sheet advances, "
        "embedded boulders scour bedrock surfaces, carving deep U-shaped valleys and grinding "
        "rock into fine glacial silt. Glaciologists drill deep ice cores to extract ancient air "
        "bubbles trapped inside prehistoric ice."
    ),
    # 13. 79 words
    (
        "A modern bicycle functions through a straightforward mechanical drivetrain that "
        "converts human pedaling force into forward rotary wheel motion. When a rider presses "
        "down on the pedals, the front chainring turns a continuous roller chain linked to rear "
        "gear cogs. Derailleur mechanisms shift the chain across sprockets of varying "
        "diameters, allowing cyclists to adjust torque for steep hill climbs or rapid flat "
        "riding. Ball bearings inside the wheel hubs and bottom bracket minimize frictional "
        "energy loss during long journeys."
    ),
    # 14. 81 words
    (
        "Pioneering aeronautical engineers conducted extensive wind tunnel tests to discover "
        "how curved aerofoil wing surfaces generate upward aerodynamic lift. As air flows over "
        "the curved upper surface of an airplane wing, lower air pressure forms above relative "
        "to the flat bottom. When forward thrust produced by propellers overcomes aerodynamic "
        "drag, the resulting upward lift allows heavy motorized aircraft to leave the ground. "
        "Early aviators experimented with lightweight spruce frames, stretched canvas fabric, "
        "and cable-operated rudders to achieve stable three-axis flight control."
    ),
    # 15. 82 words
    (
        "Flowering plants have evolved an astonishing variety of seed dispersal strategies to "
        "colonize new ground and avoid competing with parent plants. Certain species develop "
        "lightweight papery wings or feathery plumes that catch autumn breezes, carrying seeds "
        "across open fields and rivers. Other plants enclose durable seeds inside sweet, "
        "colorful fleshy fruits, encouraging foraging mammals and birds to ingest and deposit "
        "them elsewhere. A few woodland pods even employ mechanical tension, suddenly bursting "
        "open in dry warmth to fling ripe seeds several yards."
    ),
    # 16. 77 words
    (
        "Geothermal power stations generate continuous electrical energy by tapping into "
        "natural reservoirs of hot steam and boiling water trapped deep underground. Engineers "
        "drill production wells thousands of feet into fractured volcanic rock to channel "
        "high-pressure steam directly toward surface turbine generators. As the expanding steam "
        "spins the turbine blades, connected electromagnetic dynamos produce electricity for "
        "municipal distribution grids. Cooled water is subsequently reinjected into "
        "subterranean bedrock formations to maintain subsurface reservoir pressure and ensure "
        "long-term environmental sustainability."
    ),
    # 17. 79 words
    (
        "Mechanical clockmakers revolutionized time measurement by developing the anchor "
        "escapement mechanism to regulate the swinging motion of a weighted pendulum. Each "
        "complete swing of the pendulum allows an escape wheel to advance by precisely one gear "
        "tooth, releasing stored mainspring energy at regular intervals. Interlocking brass "
        "wheel trains translate these small increments into smooth revolutions of the hour and "
        "minute hands. For centuries, precision pendulum clocks served as astronomical "
        "standards in observatories before quartz crystal oscillators replaced mechanical "
        "movements."
    ),
    # 18. 82 words
    (
        "Mapmakers face an inherent mathematical challenge when attempting to represent the "
        "curved three-dimensional surface of the spherical Earth onto flat paper sheets. Every "
        "cartographic projection inevitably distorts either geographical distance, land area, "
        "oceanic shape, or directional bearing to some measurable extent. Conformal projections "
        "preserve local shapes and compass headings, making them invaluable for maritime "
        "navigation, although they exaggerate northern continental areas. Modern cartographers "
        "utilize geographic information systems and satellite coordinates to compose accurate "
        "multi-layered digital maps for urban planning and resource management."
    ),
    # 19. 83 words
    (
        "Traditional textile mills produce durable woven fabrics by interlacing two "
        "perpendicular sets of spun yarn known as warp and weft. Operators mount strong "
        "lengthwise warp threads onto the loom frame under steady mechanical tension while "
        "harnesses lift alternating strands to create an opening. A traveling wooden shuttle "
        "carries the horizontal weft thread across the shed before a reed beats the newly laid "
        "strand firmly into place. Variations in yarn tension, fiber composition, and "
        "interlacing patterns yield soft cottons, warm woolens, and sturdy linens."
    ),
    # 20. 80 words
    (
        "Healthy agricultural soil consists of weathered mineral particles, decomposed plant "
        "matter, living microorganisms, moisture, and pockets of atmospheric air. Earthworms "
        "and microscopic bacteria digest fallen leaves and root fragments, converting raw "
        "vegetative residue into dark organic humus rich in nitrogen and phosphorus. This loose "
        "organic structure improves soil porosity, allowing plant roots to penetrate easily and "
        "absorb dissolved minerals essential for vigorous crop growth. Sustainable farming "
        "practices like cover cropping and crop rotation prevent soil erosion and maintain "
        "natural fertility."
    ),
    # 21. 83 words
    (
        "Acoustical engineers design symphony concert halls by shaping interior surfaces to "
        "distribute orchestral sound evenly without generating harsh echoes or dead spots. Hard "
        "timber paneling and convex plaster surfaces reflect acoustic waves toward audience "
        "seating, while plush fabric seats absorb excess sound energy to control reverberation "
        "decay. Ceiling reflectors positioned above the stage allow performing musicians to "
        "hear one another clearly during complex symphonic passages. Balancing sound warmth, "
        "clarity, and reverberance creates an immersive listening environment for both delicate "
        "soloists and full orchestras."
    ),
    # 22. 81 words
    (
        "Massive ocean currents circulate thermal energy around the globe, driven by planetary "
        "wind patterns, the Coriolis effect, and variations in water salinity. Cold, dense "
        "polar water sinks toward the ocean floor in subpolar latitudes and flows equatorward "
        "along deep abyssal plains for centuries. Meanwhile, warm equatorial surface currents "
        "like the Gulf Stream travel poleward, releasing stored atmospheric heat and moderating "
        "winter climates across coastal northwestern Europe. Oceanographers deploy autonomous "
        "profiling buoys to monitor ocean temperatures, nutrient transport, and marine "
        "ecosystem health."
    ),
    # 23. 77 words
    (
        "Engineers construct suspension bridges to span wide river mouths and deep ocean "
        "straits where supporting intermediate piers cannot be placed. Towering steel pylons "
        "anchor thick braided wire cables that drape gracefully across the crossing, carrying "
        "the weight of the suspended roadway deck. Vertical steel suspenders transfer vehicular "
        "loads upward into the main cables, which redirect the tensile force downward into "
        "massive concrete shore anchorages. Aerodynamic deck trusses prevent dangerous "
        "wind-induced twisting oscillations during severe oceanic gale storms."
    ),
    # 24. 81 words
    (
        "Early metallurgists discovered that blending molten copper with a small percentage of "
        "tin created bronze, an alloy noticeably harder than either component. Artisans poured "
        "liquid bronze into carved clay molds to produce durable agricultural tools, ceremonial "
        "vessels, and decorative sculptures with intricate surface details. As metallurgical "
        "furnaces attained higher temperatures using forced charcoal bellows, blacksmiths "
        "learned to smelt iron ore and temper forged steel implements. The controlled heating "
        "and rapid water quenching of carbon steel determined its final hardness and "
        "flexibility."
    ),
    # 25. 79 words
    (
        "Classical analog photography relies on the light-sensitive properties of microscopic "
        "silver halide crystals suspended evenly within a transparent gelatin emulsion. When "
        "incoming light passes through a camera lens onto photographic film, photons alter "
        "exposed silver atoms to form an invisible latent chemical image. In darkroom trays, "
        "chemical developer solutions convert the exposed silver salts into solid metallic "
        "silver particles, creating a visible negative image. Chemical fixer baths dissolve "
        "remaining unexposed salts, making the captured photograph permanently stable in "
        "daylight."
    ),
    # 26. 78 words
    (
        "Alpine plants inhabit harsh mountain summits where freezing gale winds, intense "
        "ultraviolet radiation, and thin soils create demanding growing conditions. Many "
        "high-altitude species grow in low, compact cushions hugging the ground, which traps "
        "pocket warmth and reduces mechanical wind breakage. Thick waxy leaf coatings and dense "
        "silver hairs minimize water loss and protect delicate plant tissues from solar "
        "radiation during summer afternoons. When snow melts, these resilient perennial "
        "wildflowers rapidly bloom and produce seeds before autumn frosts return."
    ),
    # 27. 76 words
    (
        "Rivers shape continental landscapes by eroding upland valleys, transporting sand and "
        "gravel, and depositing rich alluvial sediments along low-lying coastal plains. In "
        "mountainous headwaters, rapid torrents carve steep rocky gorges, tumbling loose "
        "boulders downstream during seasonal spring snowmelts. As rivers reach flatter coastal "
        "terrain, water velocity slows, causing suspended mud and sand to settle into wide "
        "braided channels and sprawling fan-shaped deltas. Over centuries, migrating river "
        "bends create fertile agricultural floodplains bordered by natural silt levees."
    ),
    # 28. 79 words
    (
        "Utility-scale wind turbines generate clean electricity by capturing kinetic energy "
        "from moving atmospheric air masses through large aerodynamic rotor blades. Modern "
        "fiberglass composite blades span hundreds of feet, rotating slowly as passing wind "
        "creates lift across their curved aerofoil profiles. Internal gearboxes increase shaft "
        "rotational speed before driving electromagnetic generators housed inside the elevated "
        "nacelle enclosure. Automated yaw drives turn the turbine into the prevailing wind "
        "direction, while pitch controls adjust blade angles to maximize energy during high "
        "winds."
    ),
    # 29. 79 words
    (
        "Traditional papermakers manufactured durable writing sheets by boiling rags of linen "
        "and cotton in alkaline water to separate individual cellulose fibers. Workers beat the "
        "softened vegetable pulp into a uniform slurry and immersed wooden wire-mesh moulds "
        "into the vat to catch a thin fibrous layer. Pressing stacked wet sheets between wool "
        "felts squeezed out excess water before the leaves hung on drying lofts to cure. Sizing "
        "the dried paper with gelatin prevented ink from feathering across the smooth surface."
    ),
    # 30. 81 words
    (
        "Volcanic eruptions produce diverse igneous rock formations depending on the chemical "
        "viscosity and dissolved gas content of ascending subterranean magma. Fluid basaltic "
        "lava with low silica content flows smoothly across vast distances from shield "
        "volcanoes, forming gently sloping plateaus and ropy surface textures upon cooling. In "
        "contrast, viscous rhyolitic magma traps expanding water vapor under enormous "
        "geological pressure, frequently triggering violent explosive eruptions that blast "
        "powdered pumice and ash high into the stratosphere. Volcanologists monitor gas "
        "emissions to anticipate volcanic activity."
    ),
]

def generate_tts_texts(path: str | Path | None = None) -> pd.DataFrame:
    """Generate the 30 original neutral passages for F2 voice synthesis (PLAN_03 §A6).

    Parameters
    ----------
    path : str | Path or None
        If provided, write the DataFrame to CSV at this path.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns 'tts_text_id', 'text', 'n_words'.
    """
    records = []
    for i, p in enumerate(TTS_PASSAGES):
        idx = i + 1
        text_id = f"tts_{idx:02d}"
        clean_text = " ".join(p.strip().split())
        words = clean_text.split()
        records.append({
            "tts_text_id": text_id,
            "text": clean_text,
            "n_words": len(words),
        })
    df = pd.DataFrame(records)
    if path is not None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(p, index=False)
        log.info("Saved %d TTS passages to %s", len(df), p)
    return df


def _compute_file_sha256(path: str | Path) -> str:
    """Compute SHA256 hex digest of a file in 64KB blocks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def _probe_wav_duration(path: str | Path) -> float:
    """Read duration in seconds from a WAV file."""
    with wave.open(str(path), "rb") as wf:
        nframes = wf.getnframes()
        framerate = wf.getframerate()
        return round(float(nframes) / float(framerate), 3) if framerate > 0 else 0.0


def _probe_video_info(path: str | Path) -> tuple[int, int, float, float]:
    """Return (width, height, fps, duration_s) read back from video file."""
    cap = cv2.VideoCapture(str(path))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    fc = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    dur_s = round(fc / fps, 3) if fps > 0 else 0.0
    cap.release()
    return w, h, fps, dur_s


def export_real_window(
    window_row: dict[str, Any] | pd.Series,
    mv_path: str | Path,
    ma_path: str | Path,
    out_dir: str | Path,
    encode_spec: dict[str, Any] | None = None,
    spec_hash: str | None = None,
    force: bool = False,
    ffmpeg_exe: str | None = None,
) -> dict[str, Any]:
    """Export W30 (and W15 if test split) real window per encode spec (PLAN_03 §A6).

    Outputs:
    - <window_id>.mp4: standard encode spec (480p CFR 25 fps, CRF 23, AAC 128k mono)
    - <window_id>.wav: 16 kHz mono, full 30 s
    - <window_id>__ref10.wav: 16 kHz mono, seconds 10-20 of window
    If test split:
    - <window_id>__w15.mp4: first 15 s, standard encode spec
    - <window_id>__w15.wav: first 15 s, 16 kHz mono
    - <window_id>__w15_frame0.png: first frame of w15
    Sidecar:
    - <window_id>.json: spec hash, sha256 of each file, durations, width/height/fps read back.

    Resumable: skips if all expected files exist and spec hash matches.
    Atomic: writes to .tmp files and renames upon success; cleans up .tmp on error.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    window_id = str(window_row["window_id"])
    split = str(window_row["split"])
    is_test = (split == "test")

    if encode_spec is None:
        encode_spec = get_default_encode_spec()
    if spec_hash is None:
        spec_hash = compute_encode_spec_hash(encode_spec)

    out_json = out_dir / f"{window_id}.json"
    out_mp4 = out_dir / f"{window_id}.mp4"
    out_wav = out_dir / f"{window_id}.wav"
    out_ref10 = out_dir / f"{window_id}__ref10.wav"
    out_w15_mp4 = out_dir / f"{window_id}__w15.mp4"
    out_w15_wav = out_dir / f"{window_id}__w15.wav"
    out_frame0 = out_dir / f"{window_id}__w15_frame0.png"

    # Resume check
    if not force and out_json.exists():
        try:
            with open(out_json, encoding="utf-8") as f:
                sidecar = json.load(f)
            if sidecar.get("spec_hash") == spec_hash:
                req_files = [out_mp4, out_wav, out_ref10]
                if is_test:
                    req_files.extend([out_w15_mp4, out_w15_wav, out_frame0])
                if all(p.exists() and p.stat().st_size > 0 for p in req_files):
                    return {"status": "ok", "skipped": True, "window_id": window_id}
        except Exception:
            pass

    if ffmpeg_exe is None:
        ffmpeg_exe = find_ffmpeg()

    start_s = float(window_row["start_s"])
    len_s = float(window_row.get("len_s", 30.0))

    v_spec = encode_spec.get("video", {})
    a_spec = encode_spec.get("audio", {})
    target_h = int(v_spec.get("height", 480))
    scale_filter = str(v_spec.get("scale_filter", f"scale=-2:{target_h}"))
    fps = int(v_spec.get("fps", 25))
    c_v = str(v_spec.get("codec", "libx264"))
    crf = int(v_spec.get("crf", 23))
    preset = str(v_spec.get("preset", "medium"))
    pix_fmt = str(v_spec.get("pix_fmt", "yuv420p"))

    c_a = str(a_spec.get("codec", "aac"))
    b_a = str(a_spec.get("bitrate", "128k"))
    ar_a = int(a_spec.get("sample_rate", 44100))
    ac_a = int(a_spec.get("channels", 1))

    tmp_mp4 = out_dir / f"{window_id}.tmp.mp4"
    tmp_wav = out_dir / f"{window_id}.tmp.wav"
    tmp_ref10 = out_dir / f"{window_id}__ref10.tmp.wav"
    tmp_w15_mp4 = out_dir / f"{window_id}__w15.tmp.mp4"
    tmp_w15_wav = out_dir / f"{window_id}__w15.tmp.wav"
    tmp_frame0 = out_dir / f"{window_id}__w15_frame0.tmp.png"
    tmp_json = out_dir / f"{window_id}.tmp.json"

    tmp_files = [tmp_mp4, tmp_wav, tmp_ref10, tmp_json]
    if is_test:
        tmp_files.extend([tmp_w15_mp4, tmp_w15_wav, tmp_frame0])

    try:
        # 1. Full 30s mp4
        cmd_mp4 = [
            ffmpeg_exe,
            "-y",
            "-ss",
            f"{start_s:.4f}",
            "-t",
            f"{len_s:.4f}",
            "-i",
            str(mv_path),
            "-ss",
            f"{start_s:.4f}",
            "-t",
            f"{len_s:.4f}",
            "-i",
            str(ma_path),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-vf",
            f"{scale_filter},fps={fps}",
            "-c:v",
            c_v,
            "-crf",
            str(crf),
            "-preset",
            preset,
            "-pix_fmt",
            pix_fmt,
            "-c:a",
            c_a,
            "-b:a",
            b_a,
            "-ar",
            str(ar_a),
            "-ac",
            str(ac_a),
            str(tmp_mp4),
        ]
        ret_mp4 = subprocess.run(cmd_mp4, capture_output=True, text=True)
        if ret_mp4.returncode != 0:
            raise RuntimeError(f"ffmpeg error creating mp4: {ret_mp4.stderr.strip()}")

        # 2. Full 30s wav (16 kHz mono)
        cmd_wav = [
            ffmpeg_exe,
            "-y",
            "-ss",
            f"{start_s:.4f}",
            "-t",
            f"{len_s:.4f}",
            "-i",
            str(ma_path),
            "-vn",
            "-c:a",
            "pcm_s16le",
            "-ar",
            "16000",
            "-ac",
            "1",
            str(tmp_wav),
        ]
        ret_wav = subprocess.run(cmd_wav, capture_output=True, text=True)
        if ret_wav.returncode != 0:
            raise RuntimeError(f"ffmpeg error creating wav: {ret_wav.stderr.strip()}")

        # 3. ref10 wav (seconds 10-20 of window)
        ref_start = start_s + 10.0
        cmd_ref10 = [
            ffmpeg_exe,
            "-y",
            "-ss",
            f"{ref_start:.4f}",
            "-t",
            "10.0000",
            "-i",
            str(ma_path),
            "-vn",
            "-c:a",
            "pcm_s16le",
            "-ar",
            "16000",
            "-ac",
            "1",
            str(tmp_ref10),
        ]
        ret_ref10 = subprocess.run(cmd_ref10, capture_output=True, text=True)
        if ret_ref10.returncode != 0:
            raise RuntimeError(f"ffmpeg error creating ref10 wav: {ret_ref10.stderr.strip()}")

        if is_test:
            # 4. w15 mp4 (first 15s)
            cmd_w15_mp4 = [
                ffmpeg_exe,
                "-y",
                "-ss",
                f"{start_s:.4f}",
                "-t",
                "15.0000",
                "-i",
                str(mv_path),
                "-ss",
                f"{start_s:.4f}",
                "-t",
                "15.0000",
                "-i",
                str(ma_path),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-vf",
                f"{scale_filter},fps={fps}",
                "-c:v",
                c_v,
                "-crf",
                str(crf),
                "-preset",
                preset,
                "-pix_fmt",
                pix_fmt,
                "-c:a",
                c_a,
                "-b:a",
                b_a,
                "-ar",
                str(ar_a),
                "-ac",
                str(ac_a),
                str(tmp_w15_mp4),
            ]
            ret_w15_mp4 = subprocess.run(cmd_w15_mp4, capture_output=True, text=True)
            if ret_w15_mp4.returncode != 0:
                raise RuntimeError(
                    f"ffmpeg error creating w15 mp4: {ret_w15_mp4.stderr.strip()}"
                )

            # 5. w15 wav (first 15s)
            cmd_w15_wav = [
                ffmpeg_exe,
                "-y",
                "-ss",
                f"{start_s:.4f}",
                "-t",
                "15.0000",
                "-i",
                str(ma_path),
                "-vn",
                "-c:a",
                "pcm_s16le",
                "-ar",
                "16000",
                "-ac",
                "1",
                str(tmp_w15_wav),
            ]
            ret_w15_wav = subprocess.run(cmd_w15_wav, capture_output=True, text=True)
            if ret_w15_wav.returncode != 0:
                raise RuntimeError(
                    f"ffmpeg error creating w15 wav: {ret_w15_wav.stderr.strip()}"
                )

            # 6. w15 frame 0
            cmd_frame0 = [
                ffmpeg_exe,
                "-y",
                "-i",
                str(tmp_w15_mp4),
                "-vframes",
                "1",
                str(tmp_frame0),
            ]
            ret_frame0 = subprocess.run(cmd_frame0, capture_output=True, text=True)
            if ret_frame0.returncode != 0:
                raise RuntimeError(
                    f"ffmpeg error creating w15 frame0 png: {ret_frame0.stderr.strip()}"
                )

        # Probe metadata
        w, h, actual_fps, dur_mp4 = _probe_video_info(tmp_mp4)
        durations = {
            f"{window_id}.mp4": dur_mp4,
            f"{window_id}.wav": _probe_wav_duration(tmp_wav),
            f"{window_id}__ref10.wav": _probe_wav_duration(tmp_ref10),
        }
        sha256_map = {
            f"{window_id}.mp4": _compute_file_sha256(tmp_mp4),
            f"{window_id}.wav": _compute_file_sha256(tmp_wav),
            f"{window_id}__ref10.wav": _compute_file_sha256(tmp_ref10),
        }
        if is_test:
            _, _, _, dur_w15 = _probe_video_info(tmp_w15_mp4)
            durations[f"{window_id}__w15.mp4"] = dur_w15
            durations[f"{window_id}__w15.wav"] = _probe_wav_duration(tmp_w15_wav)
            sha256_map[f"{window_id}__w15.mp4"] = _compute_file_sha256(tmp_w15_mp4)
            sha256_map[f"{window_id}__w15.wav"] = _compute_file_sha256(tmp_w15_wav)
            sha256_map[f"{window_id}__w15_frame0.png"] = _compute_file_sha256(tmp_frame0)

        sidecar_data = {
            "window_id": window_id,
            "speaker": str(window_row.get("speaker", "")),
            "split": split,
            "spec_hash": spec_hash,
            "width": w,
            "height": h,
            "fps": actual_fps,
            "durations": durations,
            "sha256": sha256_map,
        }

        # Atomic commit
        tmp_mp4.replace(out_mp4)
        tmp_wav.replace(out_wav)
        tmp_ref10.replace(out_ref10)
        if is_test:
            tmp_w15_mp4.replace(out_w15_mp4)
            tmp_w15_wav.replace(out_w15_wav)
            tmp_frame0.replace(out_frame0)

        with open(tmp_json, "w", encoding="utf-8") as f:
            json.dump(sidecar_data, f, indent=2)
        tmp_json.replace(out_json)

        return {
            "status": "ok",
            "skipped": False,
            "window_id": window_id,
            "durations": durations,
        }
    except Exception as exc:
        return {"status": "failed", "error": str(exc), "window_id": window_id}
    finally:
        for tmp in tmp_files:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass


def _export_real_worker_task(
    t: tuple[dict[str, Any], str, str, Path, dict[str, Any], str, bool, str],
) -> dict[str, Any]:
    w_row, mv, ma, out_dir, encode_spec, spec_hash, force, ffmpeg_exe = t
    return export_real_window(
        window_row=w_row,
        mv_path=mv,
        ma_path=ma,
        out_dir=out_dir,
        encode_spec=encode_spec,
        spec_hash=spec_hash,
        force=force,
        ffmpeg_exe=ffmpeg_exe,
    )


def export_real_dataset(
    windows_df: pd.DataFrame,
    sidecar_csv_path: str | Path,
    out_dir: str | Path,
    encode_spec_path: str | Path,
    repo_root: str | Path | None = None,
    workers: int = 4,
    force: bool = False,
) -> dict[str, Any]:
    """Export dataset of real windows in parallel with resumability.

    Parameters
    ----------
    windows_df : pd.DataFrame
        DataFrame with W30 windows.
    sidecar_csv_path : str | Path
        Path to hdtf_segments.csv containing master video/audio file paths.
    out_dir : str | Path
        Destination directory (e.g. outputs/h1/real).
    encode_spec_path : str | Path
        Path to encode_spec.yaml.
    repo_root : str | Path or None
        Repository root directory to resolve relative paths.
    workers : int
        Number of worker processes (default 4).
    force : bool
        Whether to force re-export even if sidecar matches.
    """
    if repo_root is None:
        repo_root = Path.cwd()
    else:
        repo_root = Path(repo_root)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sidecar = pd.read_csv(sidecar_csv_path, dtype=object).fillna("")
    sidecar_map = {str(row["clip_id"]): row for _, row in sidecar.iterrows()}

    spec_p = Path(encode_spec_path)
    if spec_p.exists():
        with open(spec_p, encoding="utf-8") as f:
            encode_spec = yaml.safe_load(f)
    else:
        encode_spec = get_default_encode_spec()
    spec_hash = compute_encode_spec_hash(encode_spec)

    ffmpeg_exe = find_ffmpeg()

    tasks: list[tuple[dict[str, Any], str, str, Path, dict[str, Any], str, bool, str]] = []
    for _, row in windows_df.iterrows():
        cid = str(row["clip_id"])
        sc = sidecar_map.get(cid)
        if sc is None:
            continue
        mv = str(repo_root / sc["master_video"])
        ma = str(repo_root / sc["master_audio"])
        tasks.append((row.to_dict(), mv, ma, out_dir, encode_spec, spec_hash, force, ffmpeg_exe))

    skipped = 0
    exported = 0
    failed = 0
    failures: list[dict[str, Any]] = []

    if workers <= 1:
        for t in tasks:
            res = _export_real_worker_task(t)
            if res.get("status") == "ok":
                if res.get("skipped"):
                    skipped += 1
                else:
                    exported += 1
            else:
                failed += 1
                failures.append(res)
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(_export_real_worker_task, t) for t in tasks]
            for fut in concurrent.futures.as_completed(futures):
                res = fut.result()
                if res.get("status") == "ok":
                    if res.get("skipped"):
                        skipped += 1
                    else:
                        exported += 1
                else:
                    failed += 1
                    failures.append(res)

    return {
        "n_total": len(tasks),
        "n_exported": exported,
        "n_skipped": skipped,
        "n_failed": failed,
        "failures": failures,
    }


def window_distance(w_a: dict[str, Any], w_b: dict[str, Any]) -> float:
    """Compute distance between two windows for F1 pairing rule (PLAN_03 §A6).

    Returns infinity if windows belong to different clips or sub-segments;
    otherwise returns the index difference within the same sub-segment.
    """
    if w_a.get("clip_id") != w_b.get("clip_id") or w_a.get("sub_id") != w_b.get("sub_id"):
        return float("inf")
    len_s = float(w_a.get("len_s", 30.0))
    if len_s <= 0:
        len_s = 30.0
    return round(abs(float(w_a["start_s"]) - float(w_b["start_s"])) / len_s)


def generate_jobs(
    windows_df: pd.DataFrame,
    tts_texts_path: str | Path | None = None,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Generate jobs DataFrame and summary for fake generation (PLAN_03 §A6).

    Parameters
    ----------
    windows_df : pd.DataFrame
        DataFrame with W30 windows.
    tts_texts_path : str | Path or None
        Path to tts_texts.csv. If None or non-existent, generated automatically.
    seed : int
        Master random seed from config.

    Returns
    -------
    tuple[pd.DataFrame, dict[str, Any]]
        (jobs_df, summary_dict)
    """
    if tts_texts_path is None or not Path(tts_texts_path).exists():
        df_tts = generate_tts_texts(tts_texts_path)
    else:
        df_tts = pd.read_csv(tts_texts_path)
    all_text_ids = df_tts["tts_text_id"].tolist()

    speakers = sorted(windows_df["speaker"].unique())
    jobs: list[dict[str, Any]] = []
    f1_skipped: list[str] = []
    f2_skipped: list[str] = []
    f3_skipped: list[str] = []
    job_id_counter = 1

    for spk in speakers:
        spk_df = windows_df[windows_df["speaker"] == spk].sort_values(
            ["clip_id", "sub_id", "start_s"]
        )
        windows_list = spk_df.to_dict("records")
        k_count = len(windows_list)
        split = str(windows_list[0]["split"])

        raw_hash = hashlib.sha256(f"{seed}:{spk}".encode()).hexdigest()[:8]
        spk_seed = int(raw_hash, 16) % (2**31)
        rng = np.random.default_rng(spk_seed)

        # F1 jobs (2 per speaker if K >= 2)
        b0 = None
        if k_count < 2:
            f1_skipped.append(spk)
        else:
            if k_count == 2:
                f1_pairs = [(0, 1), (1, 0)]
            elif k_count == 3:
                cand_0 = [
                    j for j in range(3)
                    if window_distance(windows_list[0], windows_list[j]) >= 2
                ]
                cand_2 = [
                    j for j in range(3)
                    if window_distance(windows_list[2], windows_list[j]) >= 2
                ]
                b0 = int(rng.choice(cand_0))
                b2 = int(rng.choice(cand_2))
                f1_pairs = [(0, b0), (2, b2)]
            else:
                cand_0 = [
                    j for j in range(k_count)
                    if window_distance(windows_list[0], windows_list[j]) >= 2
                ]
                cand_last = [
                    j for j in range(k_count)
                    if window_distance(windows_list[k_count - 1], windows_list[j]) >= 2
                ]
                b0 = int(rng.choice(cand_0))
                b_last = int(rng.choice(cand_last))
                f1_pairs = [(0, b0), (k_count - 1, b_last)]

            for a_idx, b_idx in f1_pairs:
                wa = windows_list[a_idx]
                wb = windows_list[b_idx]
                job_seed = int(rng.integers(1, 1_000_000))
                jobs.append({
                    "job_id": job_id_counter,
                    "type": "F1",
                    "speaker": spk,
                    "split": split,
                    "window_id": wa["window_id"],
                    "video_in": f"real/{wa['window_id']}.mp4",
                    "audio_in": f"real/{wb['window_id']}.wav",
                    "ref_audio_in": "",
                    "tts_text_id": "",
                    "len_s": 30,
                    "out_name": f"F1__{wa['window_id']}.mp4",
                    "seed": job_seed,
                })
                job_id_counter += 1

        # F2 jobs (2 per speaker if K >= 2)
        if k_count < 2:
            f2_skipped.append(spk)
        else:
            tts_pair = rng.choice(all_text_ids, size=2, replace=False).tolist()
            if k_count == 2:
                f2_triplets = [(0, 1, tts_pair[0]), (1, 0, tts_pair[1])]
            elif k_count == 3:
                cand_c0 = [j for j in [1, 2] if j != b0]
                c0 = int(rng.choice(cand_c0)) if cand_c0 else int(rng.choice([1, 2]))
                cand_c1 = [0, 2]
                c1 = int(rng.choice(cand_c1))
                f2_triplets = [(0, c0, tts_pair[0]), (1, c1, tts_pair[1])]
            else:
                interior = list(range(1, k_count - 1))
                if len(interior) == 2:
                    a_f2 = interior
                else:
                    a_f2 = sorted(rng.choice(interior, size=2, replace=False).tolist())
                f2_triplets = []
                for idx_a, tts_id in zip(a_f2, tts_pair, strict=True):
                    cand_c = [j for j in range(k_count) if j != idx_a]
                    c_idx = int(rng.choice(cand_c))
                    f2_triplets.append((idx_a, c_idx, tts_id))

            for a_idx, c_idx, tts_id in f2_triplets:
                wa = windows_list[a_idx]
                wc = windows_list[c_idx]
                job_seed = int(rng.integers(1, 1_000_000))
                jobs.append({
                    "job_id": job_id_counter,
                    "type": "F2",
                    "speaker": spk,
                    "split": split,
                    "window_id": wa["window_id"],
                    "video_in": f"real/{wa['window_id']}.mp4",
                    "audio_in": "",
                    "ref_audio_in": f"real/{wc['window_id']}__ref10.wav",
                    "tts_text_id": tts_id,
                    "len_s": 30,
                    "out_name": f"F2__{wa['window_id']}.mp4",
                    "seed": job_seed,
                })
                job_id_counter += 1

        # F3 jobs (1 per test speaker)
        if split != "test":
            f3_skipped.append(spk)
        else:
            w0 = windows_list[0]
            job_seed = int(rng.integers(1, 1_000_000))
            jobs.append({
                "job_id": job_id_counter,
                "type": "F3",
                "speaker": spk,
                "split": split,
                "window_id": f"{w0['window_id']}__w15",
                "video_in": f"real/{w0['window_id']}__w15_frame0.png",
                "audio_in": f"real/{w0['window_id']}__w15.wav",
                "ref_audio_in": "",
                "tts_text_id": "",
                "len_s": 15,
                "out_name": f"F3__{w0['window_id']}__w15.mp4",
                "seed": job_seed,
            })
            job_id_counter += 1

    cols = [
        "job_id",
        "type",
        "speaker",
        "split",
        "window_id",
        "video_in",
        "audio_in",
        "ref_audio_in",
        "tts_text_id",
        "len_s",
        "out_name",
        "seed",
    ]
    df_jobs = pd.DataFrame(jobs, columns=cols)

    # Counts by type and split
    splits_list = ["train", "val", "test"]
    types_list = ["F1", "F2", "F3"]
    counts_table: dict[str, dict[str, int]] = {}
    for t in types_list:
        counts_table[t] = {}
        for s in splits_list:
            counts_table[t][s] = int(((df_jobs["type"] == t) & (df_jobs["split"] == s)).sum())
        counts_table[t]["total"] = int((df_jobs["type"] == t).sum())

    counts_table["total"] = {}
    for s in splits_list:
        counts_table["total"][s] = int((df_jobs["split"] == s).sum())
    counts_table["total"]["total"] = int(len(df_jobs))

    n_f1 = counts_table["F1"]["total"]
    n_f2 = counts_table["F2"]["total"]
    n_f3 = counts_table["F3"]["total"]

    f1_hrs = round((n_f1 * 80.0) / 3600.0, 3)
    f2_hrs = round((n_f2 * 95.0) / 3600.0, 3)
    f3_hrs_min = round((n_f3 * 14.0) / 60.0, 3)
    f3_hrs_max = round((n_f3 * 35.0) / 60.0, 3)
    f3_hrs_mid = round((n_f3 * 24.5) / 60.0, 3)

    summary = {
        "total_jobs": len(df_jobs),
        "counts_by_type_and_split": counts_table,
        "speakers_skipped": {
            "F1_less_than_2_windows": f1_skipped,
            "F2_less_than_2_windows": f2_skipped,
            "F3_non_test_split_count": len(f3_skipped),
        },
        "gpu_hours_estimate": {
            "F1_hours": f1_hrs,
            "F2_hours": f2_hrs,
            "F3_hours_min": f3_hrs_min,
            "F3_hours_max": f3_hrs_max,
            "F3_hours_mid": f3_hrs_mid,
            "total_hours_min": round(f1_hrs + f2_hrs + f3_hrs_min, 3),
            "total_hours_max": round(f1_hrs + f2_hrs + f3_hrs_max, 3),
            "total_hours_mid": round(f1_hrs + f2_hrs + f3_hrs_mid, 3),
            "assumptions": {
                "F1": "20s + 2s * len_s (MuseTalk on 30s video = 80s/job)",
                "F2": "20s + 2s * len_s + 15s TTS (on 30s video = 95s/job)",
                "F3": "2min + (0.8 to 2.2 min) * len_s (InfiniteTalk 5090 on 15s video)",
            },
        },
    }

    return df_jobs, summary


def write_jobs_manifest(
    jobs_df: pd.DataFrame,
    summary: dict[str, Any],
    out_jobs_csv: str | Path,
    out_summary_json: str | Path,
) -> None:
    """Write jobs.csv and jobs_summary.json atomically."""
    p_csv = Path(out_jobs_csv)
    p_json = Path(out_summary_json)
    p_csv.parent.mkdir(parents=True, exist_ok=True)
    p_json.parent.mkdir(parents=True, exist_ok=True)

    tmp_csv = p_csv.with_suffix(".tmp.csv")
    jobs_df.to_csv(tmp_csv, index=False)
    tmp_csv.replace(p_csv)

    tmp_json = p_json.with_suffix(".tmp.json")
    with open(tmp_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    tmp_json.replace(p_json)


def load_pack_pricing(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load pack pricing configuration from YAML file or return defaults.

    Parameters
    ----------
    config_path : str or Path, optional
        Path to YAML config. If None, looks for configs/pack_pricing.yaml.

    Returns
    -------
    dict[str, Any]
        Pricing configuration dictionary.
    """
    default_pricing = {
        "sec_per_job": {
            "F1": 80.0,
            "F2": 95.0,
            "F3": 2813.0,
        },
        "usd_per_hour": {
            "gpu_small": 0.15,
            "gpu_large": 0.55,
        },
        "gpu_assignment": {
            "A": {
                "F1": "gpu_large",
                "F2": "gpu_large",
                "F3": "gpu_large",
            },
            "B": {
                "F1": "gpu_small",
                "F2": "gpu_small",
                "F3": "gpu_large",
            },
        },
        "bandwidth": {
            "usd_per_tb": 35.0,
            "download_gb": {
                "f1_f2_machine": 20.0,
                "f3_machine": 95.0,
            },
        },
        "default_mode": "A",
    }
    if config_path is None:
        p = Path(__file__).resolve().parent.parent.parent / "configs" / "pack_pricing.yaml"
    else:
        p = Path(config_path)

    if p.exists():
        with open(p, encoding="utf-8") as f:
            data = yaml.safe_load(f)
            if isinstance(data, dict):
                return data
    return default_pricing


def select_demo_jobs(
    jobs_df: pd.DataFrame,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Select 5 demo jobs (2 F1, 2 F2, 1 F3) from train/test splits.

    Parameters
    ----------
    jobs_df : pd.DataFrame
        DataFrame of fakegen jobs.
    seed : int
        RNG seed for deterministic selection.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        (demo_df, remaining_df)
    """
    rng = np.random.default_rng(seed)
    demo_ids: list[int] = []

    # F1: 2 jobs (prefer 1 train, 1 test)
    f1_train = sorted(
        jobs_df[(jobs_df["type"] == "F1") & (jobs_df["split"] == "train")]["job_id"].tolist()
    )
    f1_test = sorted(
        jobs_df[(jobs_df["type"] == "F1") & (jobs_df["split"] == "test")]["job_id"].tolist()
    )
    if f1_train and f1_test:
        demo_ids.append(int(rng.choice(f1_train)))
        demo_ids.append(int(rng.choice(f1_test)))
    else:
        all_f1 = sorted(jobs_df[jobs_df["type"] == "F1"]["job_id"].tolist())
        chosen_f1 = rng.choice(all_f1, size=min(2, len(all_f1)), replace=False)
        demo_ids.extend([int(x) for x in chosen_f1])

    # F2: 2 jobs (prefer 1 train, 1 test)
    f2_train = sorted(
        jobs_df[(jobs_df["type"] == "F2") & (jobs_df["split"] == "train")]["job_id"].tolist()
    )
    f2_test = sorted(
        jobs_df[(jobs_df["type"] == "F2") & (jobs_df["split"] == "test")]["job_id"].tolist()
    )
    if f2_train and f2_test:
        demo_ids.append(int(rng.choice(f2_train)))
        demo_ids.append(int(rng.choice(f2_test)))
    else:
        all_f2 = sorted(jobs_df[jobs_df["type"] == "F2"]["job_id"].tolist())
        chosen_f2 = rng.choice(all_f2, size=min(2, len(all_f2)), replace=False)
        demo_ids.extend([int(x) for x in chosen_f2])

    # F3: 1 job (prefer test)
    f3_test = sorted(
        jobs_df[(jobs_df["type"] == "F3") & (jobs_df["split"] == "test")]["job_id"].tolist()
    )
    if f3_test:
        demo_ids.append(int(rng.choice(f3_test)))
    else:
        all_f3 = sorted(jobs_df[jobs_df["type"] == "F3"]["job_id"].tolist())
        if all_f3:
            demo_ids.append(int(rng.choice(all_f3)))

    demo_df = (
        jobs_df[jobs_df["job_id"].isin(demo_ids)]
        .copy()
        .sort_values("job_id")
        .reset_index(drop=True)
    )
    remaining_df = (
        jobs_df[~jobs_df["job_id"].isin(demo_ids)]
        .copy()
        .sort_values("job_id")
        .reset_index(drop=True)
    )
    return demo_df, remaining_df


def select_pilot_jobs(
    jobs_df: pd.DataFrame,
    demo_ids: set[int] | list[int],
    windows_path: str | Path | None = None,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Select 11 pilot jobs (5 F1, 3 F2, 3 F3) from train/test splits.

    Covers all three groups (RD, WDA, WRA) and both train and test splits
    where possible. Disjoint from demo jobs.

    Parameters
    ----------
    jobs_df : pd.DataFrame
        DataFrame of fakegen jobs.
    demo_ids : set or list of int
        Job IDs already selected for pack_demo.
    windows_path : str or Path, optional
        Path to windows.csv to resolve speaker groups.
    seed : int
        RNG seed for deterministic selection.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        (pilot_df, remaining_df)
    """
    rng = np.random.default_rng(seed)
    demo_id_set = set(demo_ids)
    pool = jobs_df[~jobs_df["job_id"].isin(demo_id_set)].copy()

    # Determine speaker to group mapping
    spk2grp: dict[str, str] = {}
    if "group" in pool.columns:
        spk2grp = pool.groupby("speaker")["group"].first().to_dict()
    else:
        w_path = Path(windows_path) if windows_path else None
        if w_path is None:
            default_w = (
                Path(__file__).resolve().parent.parent.parent
                / "outputs"
                / "h1"
                / "windows.csv"
            )
            if default_w.is_file():
                w_path = default_w
        if w_path is not None and w_path.is_file():
            df_w = pd.read_csv(w_path)
            if "group" in df_w.columns and "speaker" in df_w.columns:
                spk2grp = df_w.groupby("speaker")["group"].first().to_dict()

    if not spk2grp:
        unique_spks = sorted(pool["speaker"].unique())
        groups = ["RD", "WDA", "WRA"]
        spk2grp = {spk: groups[idx % 3] for idx, spk in enumerate(unique_spks)}

    pool["_group"] = pool["speaker"].map(lambda s: spk2grp.get(s, "WDA"))

    pilot_ids: list[int] = []

    def _sample_one(cands: list[int], fallback_type: str) -> int:
        available = [cid for cid in cands if cid not in pilot_ids]
        if available:
            chosen = int(rng.choice(available))
            pilot_ids.append(chosen)
            return chosen
        all_avail = sorted(
            pool[
                (pool["type"] == fallback_type)
                & (~pool["job_id"].isin(pilot_ids))
            ]["job_id"].tolist()
        )
        if all_avail:
            chosen = int(rng.choice(all_avail))
            pilot_ids.append(chosen)
            return chosen
        return -1

    # 1. F3: 3 jobs covering all three groups (RD, WDA, WRA). F3 is test only.
    for grp in ["RD", "WDA", "WRA"]:
        cands = sorted(
            pool[(pool["type"] == "F3") & (pool["_group"] == grp)]["job_id"].tolist()
        )
        _sample_one(cands, "F3")

    # 2. F2: 3 jobs covering RD, WDA, WRA and both train and test.
    f2_plan = [("RD", "train"), ("WDA", "test"), ("WRA", "train")]
    for grp, spl in f2_plan:
        cands = sorted(
            pool[
                (pool["type"] == "F2")
                & (pool["_group"] == grp)
                & (pool["split"] == spl)
            ]["job_id"].tolist()
        )
        if not cands:
            cands = sorted(
                pool[(pool["type"] == "F2") & (pool["_group"] == grp)]["job_id"].tolist()
            )
        _sample_one(cands, "F2")

    # 3. F1: 5 jobs covering all three groups and both train and test.
    f1_plan = [
        ("RD", "train"),
        ("RD", "test"),
        ("WDA", "train"),
        ("WDA", "test"),
        ("WRA", "test"),
    ]
    for grp, spl in f1_plan:
        cands = sorted(
            pool[
                (pool["type"] == "F1")
                & (pool["_group"] == grp)
                & (pool["split"] == spl)
            ]["job_id"].tolist()
        )
        if not cands:
            cands = sorted(
                pool[(pool["type"] == "F1") & (pool["_group"] == grp)]["job_id"].tolist()
            )
        _sample_one(cands, "F1")

    valid_pilot_ids = [pid for pid in pilot_ids if pid > 0]
    pilot_df = (
        jobs_df[jobs_df["job_id"].isin(valid_pilot_ids)]
        .copy()
        .sort_values("job_id")
        .reset_index(drop=True)
    )
    all_excluded = demo_id_set | set(valid_pilot_ids)
    remaining_df = (
        jobs_df[~jobs_df["job_id"].isin(all_excluded)]
        .copy()
        .sort_values("job_id")
        .reset_index(drop=True)
    )
    return pilot_df, remaining_df


def partition_jobs_into_packs(
    jobs_df: pd.DataFrame,
    pricing: dict[str, Any] | None = None,
    mode: str = "A",
    seed: int = 42,
    windows_path: str | Path | None = None,
    separate_f3: bool = False,
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Partition jobs into pack_demo, pack_pilot, and pack_1..3 balanced by estimated USD.

    Demo pack contains 5 jobs (2 F1, 2 F2, 1 F3).
    Pilot pack contains 11 jobs (5 F1, 3 F2, 3 F3).
    When separate_f3 is True, creates pack_f3 with all F3 jobs, and packs 1..3
    contain only remaining F1/F2 jobs.
    Packs 1..3 partition remaining jobs by speaker (greedy bin packing) so all
    jobs for a speaker stay in the same pack.

    Parameters
    ----------
    jobs_df : pd.DataFrame
        DataFrame of fakegen jobs.
    pricing : dict, optional
        Pricing dict. If None, loads defaults.
    mode : str
        GPU assignment mode ('A' or 'B').
    seed : int
        RNG seed for demo and pilot job sampling.
    windows_path : str or Path, optional
        Path to windows.csv to resolve speaker groups.
    separate_f3 : bool
        If True, create pack_f3 with all F3 jobs and partition only F1/F2 into packs 1..3.

    Returns
    -------
    tuple[dict[str, pd.DataFrame], dict[str, Any]]
        (packs_dict, summary_dict)
    """
    if pricing is None:
        pricing = load_pack_pricing()

    mode = mode.upper()
    gpu_assignments = pricing.get("gpu_assignment", {})
    if mode not in gpu_assignments:
        raise ValueError(
            f"Unknown mode '{mode}'. Available modes: {list(gpu_assignments.keys())}"
        )

    sec_per_job = pricing["sec_per_job"]
    usd_per_hour = pricing["usd_per_hour"]
    assign = gpu_assignments[mode]

    job_hours = {t: float(sec_per_job[t]) / 3600.0 for t in ["F1", "F2", "F3"]}
    job_costs = {
        t: job_hours[t] * float(usd_per_hour[assign[t]])
        for t in ["F1", "F2", "F3"]
    }

    demo_df, _ = select_demo_jobs(jobs_df, seed=seed)
    demo_ids = demo_df["job_id"].tolist()
    pilot_df, remaining_df = select_pilot_jobs(
        jobs_df, demo_ids=demo_ids, windows_path=windows_path, seed=seed
    )

    rem = remaining_df.copy()
    if separate_f3:
        demo_df = demo_df[demo_df["type"] != "F3"].copy().reset_index(drop=True)
        rem = rem[rem["type"] != "F3"].copy()

    rem["cost"] = rem["type"].map(job_costs)
    spk_costs = rem.groupby("speaker")["cost"].sum().reset_index()
    # Sort descending by cost, tie-break by speaker name deterministically
    spk_costs = spk_costs.sort_values(by=["cost", "speaker"], ascending=[False, True])

    pack_costs = {1: 0.0, 2: 0.0, 3: 0.0}
    pack_jobs: dict[int, list[int]] = {1: [], 2: [], 3: []}

    for _, row in spk_costs.iterrows():
        spk = row["speaker"]
        spk_cost = float(row["cost"])
        best_p = min(pack_costs.keys(), key=lambda p: (pack_costs[p], p))
        pack_costs[best_p] += spk_cost
        spk_jobs_list = rem[rem["speaker"] == spk]["job_id"].tolist()
        pack_jobs[best_p].extend(spk_jobs_list)

    packs: dict[str, pd.DataFrame] = {
        "pack_demo": demo_df,
        "pack_pilot": pilot_df,
    }
    if separate_f3:
        f3_all = (
            jobs_df[jobs_df["type"] == "F3"]
            .copy()
            .sort_values("job_id")
            .reset_index(drop=True)
        )
        packs["pack_f3"] = f3_all

    for p in [1, 2, 3]:
        p_df = rem[rem["job_id"].isin(pack_jobs[p])].copy()
        p_df = p_df[jobs_df.columns].sort_values("job_id").reset_index(drop=True)
        packs[f"pack_{p}"] = p_df

    bw_cfg = pricing.get("bandwidth", {})
    usd_per_tb = float(bw_cfg.get("usd_per_tb", 35.0))
    dl_map = bw_cfg.get("download_gb", {})

    def _summarize_pack(df: pd.DataFrame, is_all: bool = False) -> dict[str, Any]:
        by_type: dict[str, dict[str, Any]] = {}
        total_hrs = 0.0
        total_gpu_usd = 0.0
        for t in ["F1", "F2", "F3"]:
            cnt = int((df["type"] == t).sum())
            hrs = round(cnt * job_hours[t], 4)
            usd = round(cnt * job_costs[t], 4)
            total_hrs += hrs
            total_gpu_usd += usd
            by_type[t] = {
                "jobs": cnt,
                "gpu_hours": hrs,
                "usd": usd,
            }

        if is_all:
            total_bw = sum(
                round(
                    float(
                        dl_map.get(
                            "f3_machine"
                            if (pdf["type"] == "F3").sum() > 0
                            else "f1_f2_machine",
                            95.0 if (pdf["type"] == "F3").sum() > 0 else 20.0,
                        )
                    )
                    * (usd_per_tb / 1000.0),
                    4,
                )
                for pdf in packs.values()
            )
            return {
                "total_jobs": len(df),
                "total_gpu_hours": round(total_hrs, 4),
                "gpu_usd": round(total_gpu_usd, 4),
                "bandwidth_usd": round(total_bw, 4),
                "total_usd": round(total_gpu_usd + total_bw, 4),
                "by_type": by_type,
            }

        has_f3 = bool((df["type"] == "F3").sum() > 0)
        m_type = "f3_machine" if has_f3 else "f1_f2_machine"
        dl_gb = float(dl_map.get(m_type, 95.0 if has_f3 else 20.0))
        bw_cost = round((dl_gb / 1000.0) * usd_per_tb, 4)

        return {
            "total_jobs": len(df),
            "total_gpu_hours": round(total_hrs, 4),
            "gpu_usd": round(total_gpu_usd, 4),
            "bandwidth": {
                "machine_type": m_type,
                "download_gb": dl_gb,
                "usd": bw_cost,
            },
            "bandwidth_usd": bw_cost,
            "total_usd": round(total_gpu_usd + bw_cost, 4),
            "by_type": by_type,
        }

    summary: dict[str, Any] = {
        "mode": mode,
        "pricing_params": {
            "sec_per_job": sec_per_job,
            "usd_per_hour": usd_per_hour,
            "gpu_assignment": assign,
            "bandwidth": bw_cfg,
        },
        "total_jobs": len(jobs_df),
        "packs": {pname: _summarize_pack(pdf) for pname, pdf in packs.items()},
        "summary_all_packs": _summarize_pack(jobs_df, is_all=True),
    }

    return packs, summary


def write_packs(
    packs_dict: dict[str, pd.DataFrame],
    summary: dict[str, Any],
    out_dir: str | Path,
) -> None:
    """Write pack CSVs and packs_summary.json atomically."""
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    for pname, pdf in packs_dict.items():
        f_csv = out_p / f"{pname}.csv"
        tmp_csv = out_p / f"{pname}.tmp.csv"
        pdf.to_csv(tmp_csv, index=False)
        tmp_csv.replace(f_csv)

    f_json = out_p / "packs_summary.json"
    tmp_json = out_p / "packs_summary.tmp.json"
    with open(tmp_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    tmp_json.replace(f_json)


def map_shoulder_box_native_to_854_480(
    crop_str: str | None,
    native_w: int,
    native_h: int,
    target_w: int = 854,
    target_h: int = 480,
) -> str | None:
    """Map a shoulder box string 'w:h:x:y' from native dimensions to 854x480 space."""
    if crop_str is None:
        return None
    try:
        parts = [float(p) for p in crop_str.split(":")]
        if len(parts) != 4:
            return None
        w, h, x, y = parts[0], parts[1], parts[2], parts[3]
        scale_x = target_w / float(native_w)
        scale_y = target_h / float(native_h)
        new_w = max(2, int(round(w * scale_x)))
        new_h = max(2, int(round(h * scale_y)))
        new_x = max(0, int(round(x * scale_x)))
        new_y = max(0, int(round(y * scale_y)))
        return f"{new_w}:{new_h}:{new_x}:{new_y}"
    except Exception:
        return None


def guard_box_480_below_subtitle(
    box_480: str,
    subtitle_top_native: float,
    native_h: int,
    target_h: int = 480,
    mb: int = 16,
    guard_px: int = 4,
) -> tuple[str, int]:
    """Trim a shoulder box in 854×480 space to stay below the subtitle band.

    The subtitle boundary is mapped to 480-space and then snapped down to the
    nearest macroblock boundary minus a guard gap, ensuring the box never
    encroaches on macroblock-aligned subtitle artefacts.

    Parameters
    ----------
    box_480 : str
        Shoulder box already in 854×480 space, format ``'w:h:x:y'``
        (output of :func:`map_shoulder_box_native_to_854_480`).
    subtitle_top_native : float
        Top-most y-coordinate of subtitle text in native-resolution pixels.
    native_h : int
        Native video height in pixels (e.g. 720).
    target_h : int
        Target encode height in pixels (default 480).
    mb : int
        Macroblock size in pixels (default 16).
    guard_px : int
        Extra pixels to keep clear below the macroblock boundary (default 4).

    Returns
    -------
    tuple[str, int]
        ``(new_box_480, cut_px)`` where *new_box_480* is the trimmed box string
        (same format as *box_480*) and *cut_px* is how many pixels were removed
        from the bottom of the box (0 means no change).

    Notes
    -----
    - ``limit = floor(subtitle_top_native * target_h / native_h / mb) * mb - guard_px``
    - ``new_bottom = min(y + h, limit)``
    - ``y`` and ``x`` are never moved; the box is never grown.
    - If the box bottom already sits at or above the limit, cut_px = 0 and the
      original string is returned unchanged.
    - If the resulting height would fall below 2 px the original box is returned
      unchanged with cut_px = 0 (caller decides how to handle degenerate boxes).
    """
    parts = box_480.split(":")
    if len(parts) != 4:
        raise ValueError(f"Invalid box_480 string: {box_480!r}")
    w, h, x, y = int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3])

    if native_h <= 0:
        raise ValueError(f"native_h must be positive, got {native_h}")

    limit = math.floor(subtitle_top_native * target_h / native_h / mb) * mb - guard_px
    old_bottom = y + h
    new_bottom = min(old_bottom, limit)
    cut_px = max(0, old_bottom - new_bottom)

    if cut_px == 0:
        return box_480, 0

    new_h = new_bottom - y
    if new_h < 2:
        # Degenerate: return unchanged so caller can decide
        return box_480, 0

    return f"{w}:{new_h}:{x}:{y}", cut_px


def map_shoulder_box_real_to_fake(
    crop_str: str | None,
    encode_geom: dict[str, Any] | None = None,
    bucket_w: int = 896,
    bucket_h: int = 448,
    real_w: int = 854,
    real_h: int = 480,
) -> str | None:
    """Map a shoulder box string 'w:h:x:y' from real 854x480 space to fake 854x480 space.

    Transform pipeline:
    1. InfiniteTalk cover-resize and center-crop from 854x480 to 896x448 bucket:
       scale_cover = max(bucket_w / real_w, bucket_h / real_h) = 896 / 854
       offset_x = (real_w * scale_cover - bucket_w) / 2 = 0
       offset_y = (real_h * scale_cover - bucket_h) / 2 = (503.6 - 448) / 2 ≈ 27.8
    2. fakegen encode_geom crop and scale to 854x480:
       crop_x = encode_geom['crop_x'] (e.g. 50)
       crop_y = encode_geom['crop_y'] (e.g. 0)
       scale_x = out_w / crop_w = 854 / 796
       scale_y = out_h / crop_h = 480 / 448
    """
    if crop_str is None:
        return None
    try:
        parts = [float(p) for p in crop_str.split(":")]
        if len(parts) != 4:
            return None
        w, h, x, y = parts[0], parts[1], parts[2], parts[3]

        if encode_geom is None:
            encode_geom = {
                "src_w": 896,
                "src_h": 448,
                "crop_w": 796,
                "crop_h": 448,
                "crop_x": 50,
                "crop_y": 0,
                "out_w": 854,
                "out_h": 480,
            }

        # Step 1: Cover resize & center crop to InfiniteTalk bucket (896x448)
        scale_cover = max(float(bucket_w) / real_w, float(bucket_h) / real_h)
        offset_x = (real_w * scale_cover - bucket_w) / 2.0
        offset_y = (real_h * scale_cover - bucket_h) / 2.0

        x1 = x * scale_cover - offset_x
        y1 = y * scale_cover - offset_y
        w1 = w * scale_cover
        h1 = h * scale_cover

        # Step 2: fakegen encode_geom crop and scale
        crop_x = float(encode_geom.get("crop_x", 0))
        crop_y = float(encode_geom.get("crop_y", 0))
        crop_w = float(encode_geom.get("crop_w", bucket_w))
        crop_h = float(encode_geom.get("crop_h", bucket_h))
        out_w = float(encode_geom.get("out_w", real_w))
        out_h = float(encode_geom.get("out_h", real_h))

        scale_out_x = out_w / crop_w if crop_w > 0 else 1.0
        scale_out_y = out_h / crop_h if crop_h > 0 else 1.0

        x2 = (x1 - crop_x) * scale_out_x
        y2 = (y1 - crop_y) * scale_out_y
        w2 = w1 * scale_out_x
        h2 = h1 * scale_out_y

        final_x = max(0, min(int(out_w) - 2, int(round(x2))))
        final_y = max(0, min(int(out_h) - 2, int(round(y2))))
        final_w = max(2, min(int(out_w) - final_x, int(round(w2))))
        final_h = max(2, min(int(out_h) - final_y, int(round(h2))))

        return f"{final_w}:{final_h}:{final_x}:{final_y}"
    except Exception:
        return None


def map_shoulder_box_for_fake(
    crop_str: str | None,
    encode_geom: dict[str, Any] | None = None,
    backend: str | None = None,
    fake_type: str | None = None,
    bucket_w: int = 896,
    bucket_h: int = 448,
    real_w: int = 854,
    real_h: int = 480,
) -> str | None:
    """Map a shoulder box 'w:h:x:y' from real 854×480 space to fake 854×480 space.

    Unlike :func:`map_shoulder_box_real_to_fake`, this function correctly
    distinguishes between F3/InfiniteTalk (which requires the bucket transform
    *before* the encode_geom crop/scale) and F1/F2/MuseTalk (which only needs
    the encode_geom crop/scale, no bucket transform).

    Parameters
    ----------
    crop_str : str | None
        Box in real 854×480 pixel space as 'w:h:x:y'.
    encode_geom : dict | None
        Geometry dict with keys src_w, src_h, crop_w, crop_h, crop_x, crop_y,
        out_w, out_h.  If None, the box is returned unchanged.
    backend : str | None
        Backend name (e.g. 'musetalk', 'infinitetalk').  Used together with
        fake_type to detect F3.
    fake_type : str | None
        Type string ('F1', 'F2', 'F3').
    bucket_w, bucket_h : int
        InfiniteTalk intermediate bucket dimensions (default 896×448).
    real_w, real_h : int
        Real video dimensions in 480 p space (default 854×480).

    Returns
    -------
    str | None
        Mapped box string, or None if input is None or mapping fails.

    Notes
    -----
    - For F3 / InfiniteTalk: applies cover-resize + centre-crop to 896×448
      bucket (same as :func:`map_shoulder_box_real_to_fake`) then encode_geom
      crop/scale.
    - For F1/F2 (and any non-InfiniteTalk backend): applies only encode_geom
      crop/scale in the *src* coordinate space (854×480 for MuseTalk); the
      InfiniteTalk bucket transform is NOT applied.
    - Missing encode_geom → identity (box returned unchanged).
    """
    if crop_str is None:
        return None

    is_f3 = fake_type == "F3" or (
        backend is not None and "infinitetalk" in backend.lower()
    )

    if is_f3:
        # Delegate to existing function which has the correct F3 transform
        return map_shoulder_box_real_to_fake(
            crop_str, encode_geom, bucket_w=bucket_w, bucket_h=bucket_h,
            real_w=real_w, real_h=real_h,
        )

    # F1 / F2: no bucket transform — only encode_geom crop/scale
    if encode_geom is None:
        return crop_str

    try:
        parts = [float(p) for p in crop_str.split(":")]
        if len(parts) != 4:
            return None
        w, h, x, y = parts[0], parts[1], parts[2], parts[3]

        crop_x = float(encode_geom.get("crop_x", 0))
        crop_y = float(encode_geom.get("crop_y", 0))
        crop_w = float(encode_geom.get("crop_w", real_w))
        crop_h = float(encode_geom.get("crop_h", real_h))
        out_w = float(encode_geom.get("out_w", real_w))
        out_h = float(encode_geom.get("out_h", real_h))

        scale_x = out_w / crop_w if crop_w > 0 else 1.0
        scale_y = out_h / crop_h if crop_h > 0 else 1.0

        x2 = (x - crop_x) * scale_x
        y2 = (y - crop_y) * scale_y
        w2 = w * scale_x
        h2 = h * scale_y

        final_x = max(0, min(int(out_w) - 2, int(round(x2))))
        final_y = max(0, min(int(out_h) - 2, int(round(y2))))
        final_w = max(2, min(int(out_w) - final_x, int(round(w2))))
        final_h = max(2, min(int(out_h) - final_y, int(round(h2))))
        final_w = final_w - (final_w % 2)
        final_h = final_h - (final_h % 2)
        if final_w < 2 or final_h < 2:
            return None

        return f"{final_w}:{final_h}:{final_x}:{final_y}"
    except Exception:
        return None


def resolve_fake_video_path(
    receipt: dict[str, Any],
    fakes_root: str | Path | None = None,
    fakes_dir: str | Path | None = None,
) -> Path:
    """Resolve the video path for a fake receipt.

    Priority:
    1. <fakes_root>/<remote_path> (remote_path e.g. "fakes/F1/<out_name>",
       fakes_root defaults to repo_root / "outputs/h1/pilot")
    2. <fakes_dir>/<type>/<out_name>
    3. <fakes_dir>/<out_name>

    Parameters
    ----------
    receipt : dict
        Fake generation receipt containing remote_path, type, and out_name.
    fakes_root : Path or str or None
        Root directory under which remote_path is located (defaults to
        outputs/h1/pilot).
    fakes_dir : Path or str or None
        Fallback directory containing fake video subdirectories or files.

    Returns
    -------
    Path
        Resolved existing path to the fake video.

    Raises
    ------
    FileNotFoundError
        If the fake video cannot be found at any candidate location.
    """
    repo_root = Path(__file__).resolve().parent.parent.parent

    remote_path = str(receipt.get("remote_path", "")).strip()
    out_name = str(receipt.get("out_name", "")).strip()
    fake_type = str(receipt.get("type", "")).strip()

    candidates: list[Path] = []

    # 1. <fakes_root>/<remote_path>
    root_p = Path(fakes_root) if fakes_root else (repo_root / "outputs/h1/pilot")
    if remote_path:
        candidates.append(root_p / remote_path)

    # 2. <fakes_dir>/<type>/<out_name> and <fakes_dir>/<out_name>
    if fakes_dir:
        dir_p = Path(fakes_dir)
        if fake_type and out_name:
            candidates.append(dir_p / fake_type / out_name)
        if out_name:
            candidates.append(dir_p / out_name)
        if remote_path:
            candidates.append(dir_p / remote_path)

    # 3. Check directly relative to repo root
    if remote_path:
        candidates.append(repo_root / remote_path)

    for cand in candidates:
        if cand.exists():
            return cand

    raise FileNotFoundError(
        f"Fake video not found for receipt (out_name={out_name!r}, "
        f"remote_path={remote_path!r}). Checked candidates: "
        f"{[str(c) for c in candidates]}"
    )


def compute_analytic_zoom(
    encode_geom: dict[str, Any] | None = None,
    bucket_w: int = 896,
    bucket_h: int = 448,
    real_w: int = 854,
    real_h: int = 480,
) -> float:
    """Compute analytic zoom factor between real frame 0 and fake video."""
    if encode_geom is None:
        encode_geom = {
            "crop_w": 796,
            "crop_h": 448,
            "out_w": 854,
            "out_h": 480,
        }
    scale_cover = max(float(bucket_w) / real_w, float(bucket_h) / real_h)
    crop_w = float(encode_geom.get("crop_w", 796))
    out_w = float(encode_geom.get("out_w", 854))
    scale_out_x = out_w / crop_w if crop_w > 0 else 1.0
    return float(scale_cover * scale_out_x)


def estimate_image_scale(img_real: np.ndarray, img_fake: np.ndarray) -> float | None:
    """Estimate spatial scale factor between real frame 0 and fake frame 0.

    Uses feature detection and affine partial estimation (RANSAC).
    Returns scale estimate or None if insufficient features.
    """
    if img_real is None or img_fake is None:
        return None
    if img_real.size == 0 or img_fake.size == 0:
        return None

    gray_r = cv2.cvtColor(img_real, cv2.COLOR_BGR2GRAY) if img_real.ndim == 3 else img_real
    gray_f = cv2.cvtColor(img_fake, cv2.COLOR_BGR2GRAY) if img_fake.ndim == 3 else img_fake

    # Try SIFT
    kp_r, des_r, kp_f, des_f = [], None, [], None
    try:
        sift = cv2.SIFT_create(nfeatures=1000)
        kp_r, des_r = sift.detectAndCompute(gray_r, None)
        kp_f, des_f = sift.detectAndCompute(gray_f, None)
    except Exception:
        pass

    # Fallback to ORB
    if des_r is None or des_f is None or len(kp_r) < 4 or len(kp_f) < 4:
        try:
            orb = cv2.ORB_create(nfeatures=1000)
            kp_r, des_r = orb.detectAndCompute(gray_r, None)
            kp_f, des_f = orb.detectAndCompute(gray_f, None)
            matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        except Exception:
            return None
    else:
        matcher = cv2.BFMatcher(cv2.NORM_L2)

    if des_r is None or des_f is None or len(kp_r) < 4 or len(kp_f) < 4:
        return None

    try:
        matches = matcher.knnMatch(des_r, des_f, k=2)
        good = []
        for m_pair in matches:
            if len(m_pair) == 2 and m_pair[0].distance < 0.8 * m_pair[1].distance:
                good.append(m_pair[0])

        if len(good) >= 4:
            pts_r = np.float32([kp_r[m.queryIdx].pt for m in good])
            pts_f = np.float32([kp_f[m.trainIdx].pt for m in good])
            M, _ = cv2.estimateAffinePartial2D(pts_r, pts_f, method=cv2.RANSAC)
            if M is not None:
                scale = float(np.sqrt(M[0, 0] ** 2 + M[0, 1] ** 2))
                return scale
    except Exception:
        pass
    return None


def read_first_frame(video_path: str | Path) -> np.ndarray | None:
    """Read frame 0 from a video file."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    ret, frame = cap.read()
    cap.release()
    if ret and frame is not None:
        return frame
    return None


def run_pilot_p3(
    fake_path: str | Path,
    real_path: str | Path,
    window_id: str,
    geom_path: str | Path,
    windows_csv_path: str | Path | None = None,
    hdtf_segments_path: str | Path | None = None,
    breath_params_path: str | Path | None = None,
    out_json_path: str | Path | None = None,
    encode_geom_json_path: str | Path | None = None,
) -> dict[str, Any]:
    """Execute Pilot P3 check on InfiniteTalk F3 video vs real W15 (§PLAN_03).

    Report-only, no decision.
    """
    from respsync.coupling import compute_event_response
    from respsync.motion import extract_shoulder_motion

    fake_p = Path(fake_path)
    real_p = Path(real_path)
    geom_p = Path(geom_path)

    if not fake_p.exists():
        raise FileNotFoundError(f"Fake video not found at {fake_p}")
    if not real_p.exists():
        raise FileNotFoundError(f"Real video not found at {real_p}")
    if not geom_p.exists():
        raise FileNotFoundError(f"Geom JSON not found at {geom_p}")

    with open(geom_p, encoding="utf-8") as f:
        done_data = json.load(f)

    job_id = done_data.get("job_id", geom_p.stem)
    encode_geom = done_data.get("encode_geom")
    if encode_geom is None:
        if encode_geom_json_path:
            eg_p = Path(encode_geom_json_path)
            if not eg_p.exists():
                raise FileNotFoundError(f"encode_geom JSON not found at {eg_p}")
            with open(eg_p, encoding="utf-8") as f:
                eg_data = json.load(f)
            encode_geom = eg_data.get("encode_geom", eg_data)
        else:
            raise ValueError(
                f"Done JSON {geom_p} has no 'encode_geom' and no --encode-geom-json provided"
            )

    if not isinstance(encode_geom, dict):
        raise ValueError(
            f"Invalid encode_geom for {geom_p}: expected dict, got {type(encode_geom)}"
        )

    # Locate window in windows.csv
    repo_root = Path(__file__).resolve().parent.parent.parent
    w_csv = (
        Path(windows_csv_path)
        if windows_csv_path
        else repo_root / "outputs" / "h1" / "windows.csv"
    )
    if not w_csv.exists():
        raise FileNotFoundError(f"windows.csv not found at {w_csv}")

    df_win = pd.read_csv(w_csv)
    win_row = df_win[df_win["window_id"] == window_id]
    if len(win_row) == 0:
        # Try stripping __w15 or matching prefix
        base_wid = window_id.replace("__w15", "")
        win_row = df_win[df_win["window_id"] == base_wid]

    if len(win_row) == 0:
        raise ValueError(f"window_id '{window_id}' not found in {w_csv}")

    w_info = win_row.iloc[0]
    clip_id = str(w_info["clip_id"])
    raw_l = w_info.get("shoulder_box_L")
    raw_r = w_info.get("shoulder_box_R")
    sh_box_l_raw = str(raw_l) if pd.notna(raw_l) else None
    sh_box_r_raw = str(raw_r) if pd.notna(raw_r) else None

    # Resolve native dimensions from hdtf_segments.csv
    hdtf_seg = (
        Path(hdtf_segments_path)
        if hdtf_segments_path
        else repo_root / "data" / "manifests" / "hdtf_segments.csv"
    )
    if not hdtf_seg.exists():
        raise FileNotFoundError(f"hdtf_segments.csv not found at {hdtf_seg}")

    df_seg = pd.read_csv(hdtf_seg)
    seg_match = df_seg[df_seg["clip_id"] == clip_id]
    if len(seg_match) == 0:
        raise ValueError(f"clip_id '{clip_id}' not found in {hdtf_seg}")

    row_seg = seg_match.iloc[0]
    w_val = row_seg.get("width")
    h_val = row_seg.get("height")
    if pd.isna(w_val) or pd.isna(h_val):
        raise ValueError(f"Native dimensions for clip_id '{clip_id}' missing or null in {hdtf_seg}")

    try:
        native_w = int(float(w_val))
        native_h = int(float(h_val))
    except (ValueError, TypeError) as err:
        raise ValueError(
            f"Invalid native dimensions for clip_id '{clip_id}' in {hdtf_seg}: "
            f"width={w_val}, height={h_val}"
        ) from err

    if native_w <= 0 or native_h <= 0:
        raise ValueError(
            f"Invalid non-positive native dimensions ({native_w}x{native_h}) "
            f"for clip_id '{clip_id}' in {hdtf_seg}"
        )

    # Map shoulder boxes: native -> real (854x480) -> fake (854x480)
    box_l_real = map_shoulder_box_native_to_854_480(sh_box_l_raw, native_w, native_h)
    box_r_real = map_shoulder_box_native_to_854_480(sh_box_r_raw, native_w, native_h)
    box_l_fake = map_shoulder_box_real_to_fake(box_l_real, encode_geom)
    box_r_fake = map_shoulder_box_real_to_fake(box_r_real, encode_geom)

    # 1. Sanity check of mapping: frame 0 scale
    frame_real = read_first_frame(real_p)
    frame_fake = read_first_frame(fake_p)
    scale_est = estimate_image_scale(frame_real, frame_fake)
    analytic_zoom = compute_analytic_zoom(encode_geom)

    # 2. Audio events extraction & matching
    bp_path = (
        Path(breath_params_path)
        if breath_params_path
        else repo_root / "outputs" / "runs" / "h0_20261009" / "breath_params.json"
    )
    k_db, smooth_frames, min_s, max_s, fill_s = 6.0, 5, 0.2, 1.5, 0.05
    if bp_path.exists():
        with open(bp_path, encoding="utf-8") as f:
            bp_data = json.load(f)
        k_db = float(bp_data.get("k_db", 6.0))
        smooth_frames = int(bp_data.get("smooth_frames", 5))
        min_s = float(bp_data.get("min_s", 0.2))
        max_s = float(bp_data.get("max_s", 1.5))
        fill_s = float(bp_data.get("fill_s", 0.05))

    audio_r = read_audio(real_p, start_s=0.0, dur_s=15.0, sr=16000)
    feats_r = extract_audio_features(audio_r, sr=16000)
    _, _, raw_ev_r = detect_pause_events(
        feats_r["E"], feats_r["N"],
        k_db=k_db, smooth_frames=smooth_frames, min_s=min_s, max_s=max_s,
        hop_s=0.010, fill_s=fill_s,
    )

    audio_f = read_audio(fake_p, start_s=0.0, dur_s=15.0, sr=16000)
    feats_f = extract_audio_features(audio_f, sr=16000)
    _, _, raw_ev_f = detect_pause_events(
        feats_f["E"], feats_f["N"],
        k_db=k_db, smooth_frames=smooth_frames, min_s=min_s, max_s=max_s,
        hop_s=0.010, fill_s=fill_s,
    )

    onsets_r = [round(float(e["onset_s"]), 4) for e in raw_ev_r]
    onsets_f = [round(float(e["onset_s"]), 4) for e in raw_ev_f]

    # Report how many events match within 0.1 s
    matched_events = 0
    matched_pairs: list[tuple[float, float]] = []
    for o_r in onsets_r:
        for o_f in onsets_f:
            if abs(o_r - o_f) <= 0.1:
                matched_events += 1
                matched_pairs.append((o_r, o_f))
                break

    match_frac = matched_events / len(onsets_r) if onsets_r else 0.0

    # 3. Shoulder signal extraction
    r_shoulder_r, _ = extract_shoulder_motion(
        real_p, start_s=0.0, dur_s=15.0, native_fps=25.0,
        crop_left=box_l_real, crop_right=box_r_real,
        decode_w_max=320, flow_stride=2, flow_texture_q=0.75,
        resp_band_hz=[0.1, 0.7], resp_rate_hz=10,
    )
    r_shoulder_f, _ = extract_shoulder_motion(
        fake_p, start_s=0.0, dur_s=15.0, native_fps=25.0,
        crop_left=box_l_fake, crop_right=box_r_fake,
        decode_w_max=320, flow_stride=2, flow_texture_q=0.75,
        resp_band_hz=[0.1, 0.7], resp_rate_hz=10,
    )

    # Pearson r
    n_pts = min(len(r_shoulder_r), len(r_shoulder_f))
    if n_pts > 1 and np.std(r_shoulder_r[:n_pts]) > 1e-6 and np.std(r_shoulder_f[:n_pts]) > 1e-6:
        pearson_r = float(np.corrcoef(r_shoulder_r[:n_pts], r_shoulder_f[:n_pts])[0, 1])
    else:
        pearson_r = 0.0

    # 4. Per-event S
    s_real = [compute_event_response(r_shoulder_r, int(round(o * 10))) for o in onsets_r]
    s_fake = [compute_event_response(r_shoulder_f, int(round(o * 10))) for o in onsets_f]
    valid_s_r = [s for s in s_real if s is not None]
    valid_s_f = [s for s in s_fake if s is not None]
    mean_s_r = float(np.mean(valid_s_r)) if valid_s_r else None
    mean_s_f = float(np.mean(valid_s_f)) if valid_s_f else None

    # 5. Event-triggered average curves (-1..+3 s, 10 Hz = 41 samples)
    tau_s = [round(float(t), 2) for t in np.linspace(-1.0, 3.0, 41)]

    def _compute_eta(sig: np.ndarray, onsets: list[float]) -> list[float]:
        slices = []
        for o in onsets:
            idx = int(round(o * 10))
            s_idx = idx - 10
            e_idx = idx + 31
            if s_idx >= 0 and e_idx <= len(sig):
                w_slice = sig[s_idx:e_idx]
                if not np.isnan(w_slice).any():
                    slices.append(w_slice)
        if slices:
            return [round(float(x), 5) for x in np.mean(slices, axis=0)]
        return [0.0] * 41

    eta_real = _compute_eta(r_shoulder_r, onsets_r)
    eta_fake = _compute_eta(r_shoulder_f, onsets_f)

    report: dict[str, Any] = {
        "job_id": int(job_id) if str(job_id).isdigit() else str(job_id),
        "window_id": window_id,
        "clip_id": clip_id,
        "files": {
            "real": str(real_p),
            "fake": str(fake_p),
        },
        "events": {
            "n_real": len(onsets_r),
            "n_fake": len(onsets_f),
            "n_matched_within_0_1s": matched_events,
            "match_fraction": round(match_frac, 4),
            "real_onsets_s": onsets_r,
            "fake_onsets_s": onsets_f,
        },
        "geometry": {
            "native_dims": [native_w, native_h],
            "real_boxes": {"left": box_l_real, "right": box_r_real},
            "fake_boxes": {"left": box_l_fake, "right": box_r_fake},
            "analytic_zoom": round(analytic_zoom, 4),
            "estimated_scale": round(scale_est, 4) if scale_est is not None else None,
        },
        "metrics": {
            "per_event_S_real": [round(s, 5) if s is not None else None for s in s_real],
            "per_event_S_fake": [round(s, 5) if s is not None else None for s in s_fake],
            "mean_S_real": round(mean_s_r, 5) if mean_s_r is not None else None,
            "mean_S_fake": round(mean_s_f, 5) if mean_s_f is not None else None,
            "eta_tau_s": tau_s,
            "eta_curve_real": eta_real,
            "eta_curve_fake": eta_fake,
            "pearson_r": round(pearson_r, 4),
        },
        "status": "report_only",
    }

    # Save output
    out_target = (
        Path(out_json_path)
        if out_json_path
        else repo_root / "outputs" / "h1" / "pilot" / f"p3_{job_id}.json"
    )
    out_target.parent.mkdir(parents=True, exist_ok=True)
    with open(out_target, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report



