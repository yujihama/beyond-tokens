"""Collect parent-disjoint V5-07 CC0/PD photos and build the 768x768 Colab dataset."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
import hashlib
import io
import itertools
import json
import math
import os
from pathlib import Path
import random
import re
import tarfile
import tempfile
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

from experiments.vision import dataset as v5_dataset
from experiments.vision import preflight

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INITIAL_MANIFEST = Path(__file__).with_name("v5_manifest.json")
DEFAULT_INITIAL_PROCESSED_DIR = Path.home() / ".cache" / "beyond-tokens-vision-data" / "processed_448"
DEFAULT_CACHE_ROOT = Path.home() / ".cache" / "beyond-tokens-vision-data" / "colab_v5"
DEFAULT_MANIFEST_OUT = Path(__file__).with_name("v5_colab_manifest.json")
DEFAULT_AUDIT_OUT = Path(__file__).resolve().parents[2] / "results" / "vision" / "v5_colab" / "dataset_audit.json"
DEFAULT_V2_CACHE_ROOT = Path.home() / ".cache" / "beyond-tokens-vision-data" / "colab_v5_v2"
DEFAULT_V2_MANIFEST_OUT = Path(__file__).with_name("v5_colab_v2_manifest.json")
DEFAULT_V2_AUDIT_OUT = Path(__file__).resolve().parents[2] / "results" / "vision" / "v5_colab" / "dataset_audit_v2.json"
DEFAULT_V3_CACHE_ROOT = Path.home() / ".cache" / "beyond-tokens-vision-data" / "colab_v5_v3"
DEFAULT_V3_MANIFEST_OUT = Path(__file__).with_name("v5_colab_v3_manifest.json")
DEFAULT_V3_AUDIT_OUT = Path(__file__).resolve().parents[2] / "results" / "vision" / "v5_colab" / "dataset_audit_v3.json"
DEFAULT_V3_COMMONS_CACHE = DEFAULT_V3_CACHE_ROOT / "commons_metadata_cache.json"
DEFAULT_SEED = 2026123004
DEFAULT_V3_SEED = 2026123105
DEFAULT_ADJACENT_PAGEID_GAP = 100

DATASET_ID = "v5_07_wikimedia_cc0_pd_colab_v1"
DATASET_ID_V2 = "v5_07_wikimedia_cc0_pd_colab_v2"
DATASET_ID_V3 = "v5_07_wikimedia_cc0_pd_colab_v3"
STIMULUS_VERSIONS = ("v1", "v2")
IMAGE_SIDE_MAIN = 768
IMAGE_SIDE_DEV_SMALL = 448
DEFAULT_IIURLWIDTH = 1024
MAX_ORIG_FALLBACK_SIDE = 3200
MAX_ASPECT_RATIO = 1.75
COSINE_SIM_MAX = 0.985
MEAN_ABS_DIFF_MIN = 12.0

QUADRANTS = preflight.QUADRANTS
FEATURES = preflight.FEATURES
STRATA = v5_dataset.STRATA
ALLOWED_LICENSES = v5_dataset.ALLOWED_LICENSES
ALLOWED_MIMES = v5_dataset.ALLOWED_MIMES
COMMONS_API = v5_dataset.COMMONS_API
USER_AGENT = v5_dataset.USER_AGENT

QWEN_REPO = "Qwen/Qwen3.8-27B"
QWEN_REVISION = "37561816e66b5b9153b1b64c10968c18c1e6f4a0"
GEMMA_REPO = "google/gemma-4-12B-it"
GEMMA_REVISION = "43c9d014b231474fa7212dbb48a762566c2b255d"

SPLIT_PARENT_TARGETS: dict[str, dict[str, int]] = {
    "smoke": {"indoor": 11, "street": 11, "nature": 10},
    "train": {"indoor": 43, "street": 43, "nature": 42},
    "dev": {"indoor": 43, "street": 43, "nature": 42},
    "v5_eval": {"indoor": 43, "street": 43, "nature": 42},
}
STRATUM_PARENT_TOTALS: dict[str, int] = {
    s: sum(SPLIT_PARENT_TARGETS[sp][s] for sp in SPLIT_PARENT_TARGETS) for s in STRATA
}

MARGIN_TIERS: dict[str, dict[str, tuple[float, float]]] = {
    "tier1_subtle": {
        "redness": (0.03, 0.07),
        "brightness": (0.03, 0.07),
        "contrast": (0.03, 0.07),
        "detail": (0.012, 0.03),
    },
    "tier2_moderate": {
        "redness": (0.08, 0.15),
        "brightness": (0.08, 0.15),
        "contrast": (0.08, 0.15),
        "detail": (0.035, 0.07),
    },
    "tier3_clear": {
        "redness": (0.16, 0.30),
        "brightness": (0.16, 0.30),
        "contrast": (0.16, 0.30),
        "detail": (0.075, 0.15),
    },
}
MARGIN_TIERS_V2: dict[str, dict[str, tuple[float, float]]] = {
    "tier1_subtle": {
        "redness": (0.14, 0.20),
        "brightness": (0.14, 0.20),
        "contrast": (0.14, 0.20),
        "detail": (0.055, 0.085),
    },
    "tier2_moderate": {
        "redness": (0.21, 0.29),
        "brightness": (0.21, 0.29),
        "contrast": (0.21, 0.29),
        "detail": (0.090, 0.135),
    },
    "tier3_clear": {
        "redness": (0.30, 0.42),
        "brightness": (0.30, 0.42),
        "contrast": (0.30, 0.42),
        "detail": (0.140, 0.210),
    },
}
TIER_NAMES = tuple(MARGIN_TIERS.keys())

STIMULUS_CONFIGS: dict[str, dict[str, Any]] = {
    "v1": {
        "dataset_id": DATASET_ID,
        "margin_tiers": MARGIN_TIERS,
        "window_power": 0.35,
        "detail_carrier": "checker_1px",
        "detail_weights": (1.0, 0.0, 0.0),
        "blur_radii_by_tier": {
            "tier1_subtle": (1.6, 2.4, 3.5, 5.0),
            "tier2_moderate": (1.6, 2.4, 3.5, 5.0),
            "tier3_clear": (1.6, 2.4, 3.5, 5.0),
        },
        "fallback_margin_fracs": (None, 0.50, 0.45, 0.50),
        "max_iters": 80,
        "det_amp_cap": 85.0,
        "con_wave_cap": 135.0,
        "con_damp_cap": 0.85,
        "red_s_cap": 180.0,
        "bri_d_cap": 150.0,
    },
    "v2": {
        "dataset_id": DATASET_ID_V2,
        "margin_tiers": MARGIN_TIERS_V2,
        "window_power": 0.15,
        "detail_carrier": "multiscale_1_2_4",
        "detail_weights": (0.25, 0.45, 0.30),
        "blur_radii_by_tier": {
            "tier1_subtle": (5.0, 6.0, 7.5, 9.0),
            "tier2_moderate": (6.5, 8.0, 10.0, 12.0),
            "tier3_clear": (6.5, 8.0, 10.0, 12.0),
        },
        "fallback_margin_fracs": (None, 0.50, 0.35, 0.15),
        "max_iters": 120,
        "det_amp_cap": 150.0,
        "con_wave_cap": 480.0,
        "con_damp_cap": 0.99,
        "red_s_cap": 260.0,
        "bri_d_cap": 240.0,
    },
}

# Per-(split, tier, stratum) counts; every (split, tier) sum is divisible by 4
# so Latin-square 4-blocks yield exact 25%/25%/25%/25% uniformity inside every tier too.
SPLIT_TIER_STRATUM_TARGETS: dict[str, dict[str, dict[str, int]]] = {
    "smoke": {
        "tier1_subtle": {"indoor": 4, "street": 4, "nature": 4},
        "tier2_moderate": {"indoor": 4, "street": 4, "nature": 4},
        "tier3_clear": {"indoor": 3, "street": 3, "nature": 2},
    },
    "train": {
        "tier1_subtle": {"indoor": 15, "street": 15, "nature": 14},
        "tier2_moderate": {"indoor": 15, "street": 15, "nature": 14},
        "tier3_clear": {"indoor": 13, "street": 13, "nature": 14},
    },
    "dev": {
        "tier1_subtle": {"indoor": 15, "street": 15, "nature": 14},
        "tier2_moderate": {"indoor": 15, "street": 15, "nature": 14},
        "tier3_clear": {"indoor": 13, "street": 13, "nature": 14},
    },
    "v5_eval": {
        "tier1_subtle": {"indoor": 15, "street": 15, "nature": 14},
        "tier2_moderate": {"indoor": 15, "street": 15, "nature": 14},
        "tier3_clear": {"indoor": 13, "street": 13, "nature": 14},
    },
}

SEARCH_QUERIES: dict[str, tuple[str, ...]] = {
    "indoor": tuple(
        list(v5_dataset.SEARCH_QUERIES["indoor"])
        + [
            'incategory:"CC-Zero" intitle:gallery filemime:jpeg',
            'incategory:"CC-Zero" intitle:studio filemime:jpeg',
            'incategory:"CC-Zero" intitle:apartment filemime:jpeg',
            'incategory:"CC-Zero" intitle:chapel filemime:jpeg',
            'incategory:"CC-Zero" intitle:atrium filemime:jpeg',
            'incategory:"CC-Zero" intitle:corridor filemime:jpeg',
            'incategory:"CC-Zero" intitle:restaurant filemime:jpeg',
            'incategory:"CC-Zero" intitle:shop filemime:jpeg',
            'incategory:"CC-Zero" intitle:lounge filemime:jpeg',
            'incategory:"CC-Zero" intitle:foyer filemime:jpeg',
            'incategory:"CC-Zero" intitle:staircase filemime:jpeg',
            'incategory:"CC-Zero" intitle:hall filemime:jpeg',
            'incategory:"CC-Zero" intitle:bakery filemime:jpeg',
            'incategory:"CC-Zero" intitle:bookstore filemime:jpeg',
            'incategory:"CC-Zero" intitle:workshop filemime:jpeg',
            'incategory:"CC-Zero" intitle:auditorium filemime:jpeg',
        ]
    ),
    "street": tuple(
        list(v5_dataset.SEARCH_QUERIES["street"])
        + [
            'incategory:"CC-Zero" intitle:promenade filemime:jpeg',
            'incategory:"CC-Zero" intitle:square filemime:jpeg',
            'incategory:"CC-Zero" intitle:courtyard filemime:jpeg',
            'incategory:"CC-Zero" intitle:lane filemime:jpeg',
            'incategory:"CC-Zero" intitle:tram filemime:jpeg',
            'incategory:"CC-Zero" intitle:harbor filemime:jpeg',
            'incategory:"CC-Zero" intitle:canal filemime:jpeg',
            'incategory:"CC-Zero" intitle:viaduct filemime:jpeg',
            'incategory:"CC-Zero" intitle:downtown filemime:jpeg',
            'incategory:"CC-Zero" intitle:walkway filemime:jpeg',
            'incategory:"CC-Zero" intitle:footbridge filemime:jpeg',
            'incategory:"CC-Zero" intitle:arcade filemime:jpeg',
            'incategory:"CC-Zero" intitle:terrace filemime:jpeg',
            'incategory:"CC-Zero" intitle:quay filemime:jpeg',
            'incategory:"CC-Zero" intitle:overpass filemime:jpeg',
            'incategory:"CC-Zero" intitle:corner filemime:jpeg',
        ]
    ),
    "nature": tuple(
        list(v5_dataset.SEARCH_QUERIES["nature"])
        + [
            'incategory:"CC-Zero" intitle:ridge filemime:jpeg',
            'incategory:"CC-Zero" intitle:cliff filemime:jpeg',
            'incategory:"CC-Zero" intitle:creek filemime:jpeg',
            'incategory:"CC-Zero" intitle:pond filemime:jpeg',
            'incategory:"CC-Zero" intitle:coastline filemime:jpeg',
            'incategory:"CC-Zero" intitle:field filemime:jpeg',
            'incategory:"CC-Zero" intitle:hill filemime:jpeg',
            'incategory:"CC-Zero" intitle:grove filemime:jpeg',
            'incategory:"CC-Zero" intitle:marsh filemime:jpeg',
            'incategory:"CC-Zero" intitle:dune filemime:jpeg',
            'incategory:"CC-Zero" intitle:stream filemime:jpeg',
            'incategory:"CC-Zero" intitle:park filemime:jpeg',
            'incategory:"CC-Zero" intitle:shore filemime:jpeg',
            'incategory:"CC-Zero" intitle:meadows filemime:jpeg',
            'incategory:"CC-Zero" intitle:rock filemime:jpeg',
            'incategory:"CC-Zero" intitle:trees filemime:jpeg',
        ]
    ),
}

_sha256_bytes = v5_dataset._sha256_bytes
_sha256_file = v5_dataset._sha256_file
_write_json_lf = v5_dataset._write_json_lf
_strip_html = v5_dataset._strip_html
normalize_title_stem = v5_dataset.normalize_title_stem
_is_non_photo_metadata = v5_dataset._is_non_photo_metadata
_http_get_bytes = v5_dataset._http_get_bytes
_api_query = v5_dataset._api_query
_save_lossless_png = v5_dataset._save_lossless_png
_perceptual_vec16 = v5_dataset._perceptual_vec16
_is_color_photo = v5_dataset._is_color_photo
_balance_horizontal_mirrors = v5_dataset._balance_horizontal_mirrors
_quadrant_distribution = v5_dataset._quadrant_distribution


def _validate_split_tier_targets() -> None:
    for split_name, p_targets in SPLIT_PARENT_TARGETS.items():
        if sum(p_targets.values()) % 4 != 0:
            raise ValueError(f"Split {split_name} total must be divisible by 4")
        t_targets = SPLIT_TIER_STRATUM_TARGETS[split_name]
        for tier_name, st_map in t_targets.items():
            if sum(st_map.values()) % 4 != 0:
                raise ValueError(f"Split {split_name} tier {tier_name} must be divisible by 4")
        for stratum in STRATA:
            if sum(t_targets[t][stratum] for t in TIER_NAMES) != p_targets[stratum]:
                raise ValueError(f"Tier stratum sum mismatch for {split_name}/{stratum}")


_validate_split_tier_targets()


def load_validated_srgb_rgb(
    image_path: Path,
    side: int | None = None,
    *,
    min_side: int = IMAGE_SIDE_MAIN,
    max_aspect: float = MAX_ASPECT_RATIO,
    center_square: bool = True,
):
    """Validate an image through preflight ICC/EXIF/bit-depth/CMYK guards and optionally crop+resize."""
    from PIL import Image, ImageCms, ImageOps

    # Run the exact PR #4 validation guard first (16-bit, CMYK, truncated/empty ICC, EXIF CS, alpha).
    preflight._load_resized_rgb(image_path)
    with Image.open(image_path) as src:
        has_src_icc = "icc_profile" in src.info
        src_icc = src.info.get("icc_profile")
        if has_src_icc and (not isinstance(src_icc, (bytes, bytearray)) or len(src_icc) == 0):
            raise ValueError("Truncated or empty embedded ICC profile")
        transposed = ImageOps.exif_transpose(src)
        has_tr_icc = "icc_profile" in transposed.info
        tr_icc = transposed.info.get("icc_profile")
        if has_tr_icc and (not isinstance(tr_icc, (bytes, bytearray)) or len(tr_icc) == 0):
            raise ValueError("Truncated or empty embedded ICC profile")
        icc = tr_icc if has_tr_icc else src_icc
        if icc:
            src_profile = ImageCms.ImageCmsProfile(io.BytesIO(icc))
            srgb_profile = ImageCms.createProfile("sRGB")
            rgb = ImageCms.profileToProfile(transposed, src_profile, srgb_profile, outputMode="RGB")
            if rgb is None:
                raise ValueError("ICC profile conversion returned None")
        else:
            rgb = transposed.convert("RGB")
        rgb.info.pop("icc_profile", None)
        rgb.load()

    w, h = rgb.size
    if w < min_side or h < min_side:
        raise ValueError(f"Decoded image too small: {w}x{h} < {min_side}")
    aspect = max(w / h, h / w)
    if aspect > max_aspect:
        raise ValueError(f"Aspect ratio {aspect:.4f} exceeds {max_aspect}")
    if center_square:
        m = min(w, h)
        x0 = (w - m) // 2
        y0 = (h - m) // 2
        rgb = rgb.crop((x0, y0, x0 + m, y0 + m))
    if side is not None:
        rgb = rgb.resize((side, side), Image.Resampling.BICUBIC)
    rgb.info.pop("icc_profile", None)
    return rgb


def load_initial_v5_bans(
    manifest_path: Path = DEFAULT_INITIAL_MANIFEST,
    processed_dir: Path = DEFAULT_INITIAL_PROCESSED_DIR,
) -> dict[str, Any]:
    """Load strict ban sets and 16x16x3 perceptual vectors from the frozen initial V5 dataset."""
    import numpy as np
    from PIL import Image

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = manifest["entries"]
    banned_pageids: set[int] = set()
    banned_raw_sha: set[str] = set()
    banned_srgb448_sha: set[str] = set()
    banned_stems: set[str] = set()
    for e in entries:
        banned_pageids.add(int(e["wikimedia_pageid"]))
        banned_raw_sha.add(str(e["raw_file_sha256"]))
        banned_srgb448_sha.add(str(e["srgb_448_sha256"]))
        stem = normalize_title_stem(str(e["title"]))
        if stem:
            banned_stems.add(stem)

    png_paths = sorted(processed_dir.glob("*.png"))
    if len(png_paths) != len(entries):
        raise RuntimeError(
            f"Initial V5 processed_448 PNG count mismatch: found {len(png_paths)} vs manifest {len(entries)}"
        )
    vecs = []
    norms = []
    names = []
    for p in png_paths:
        sha = _sha256_file(p)
        if sha not in banned_srgb448_sha:
            raise RuntimeError(f"Initial V5 PNG {p.name} sha256 {sha} missing from manifest")
        with Image.open(p) as im:
            v = _perceptual_vec16(im.convert("RGB"))
        n = float(np.linalg.norm(v))
        if n <= 0.0:
            raise RuntimeError(f"Zero-norm initial V5 image vector: {p}")
        vecs.append(v)
        norms.append(n)
        names.append(p.name)

    return {
        "pageids": banned_pageids,
        "raw_file_sha256": banned_raw_sha,
        "srgb_448_sha256": banned_srgb448_sha,
        "title_stems": banned_stems,
        "vecs": np.stack(vecs, axis=0),
        "norms": np.asarray(norms, dtype=np.float64),
        "names": names,
        "count_entries": len(entries),
        "count_parents": len(banned_pageids),
    }


def check_perceptual_duplicate(
    vec,
    norm: float,
    bank_vecs,
    bank_norms,
    *,
    cosine_max: float = COSINE_SIM_MAX,
    mad_min: float = MEAN_ABS_DIFF_MIN,
) -> tuple[bool, float, float, int]:
    """Return (is_dup, max_cos, min_mad, worst_index) against a (N, 768) float64 bank."""
    import numpy as np

    if bank_vecs is None or len(bank_vecs) == 0:
        return False, -1.0, float("inf"), -1
    cos_vals = (bank_vecs @ vec) / (bank_norms * norm)
    mad_vals = np.abs(bank_vecs - vec[None, :]).mean(axis=1)
    max_cos_idx = int(np.argmax(cos_vals))
    min_mad_idx = int(np.argmin(mad_vals))
    max_cos = float(cos_vals[max_cos_idx])
    min_mad = float(mad_vals[min_mad_idx])
    dup_cos = max_cos > cosine_max
    dup_mad = min_mad < mad_min
    if dup_cos or dup_mad:
        worst = max_cos_idx if dup_cos else min_mad_idx
        return True, max_cos, min_mad, worst
    return False, max_cos, min_mad, max_cos_idx


def fetch_candidates(
    cache_root: Path,
    *,
    initial_manifest: Path = DEFAULT_INITIAL_MANIFEST,
    initial_processed_dir: Path = DEFAULT_INITIAL_PROCESSED_DIR,
    target_per_stratum: int = 215,
    max_per_artist: int = 2,
    iiurlwidth: int = DEFAULT_IIURLWIDTH,
    seed: int = DEFAULT_SEED,
    sleep_sec: float = 0.15,
) -> dict[str, Any]:
    """Query Wikimedia Commons for new CC0/PD >=768px photos strictly excluding initial V5."""
    bans = load_initial_v5_bans(initial_manifest, initial_processed_dir)
    raw_dir = cache_root / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = cache_root / "raw_candidates.json"

    existing: dict[str, Any] = {}
    if ledger_path.is_file():
        existing = json.loads(ledger_path.read_text(encoding="utf-8"))
    records: list[dict[str, Any]] = list(existing.get("candidates", []))
    rejected: Counter[str] = Counter(existing.get("rejected_counts", {}))
    seen_pageids: set[int] = set(bans["pageids"]) | {int(r["pageid"]) for r in records}
    seen_sha256: set[str] = set(bans["raw_file_sha256"]) | {str(r["raw_file_sha256"]) for r in records}
    seen_stems: set[str] = set(bans["title_stems"]) | {str(r["title_stem"]) for r in records if r.get("title_stem")}
    artist_counts: Counter[str] = Counter(
        f"{r['stratum']}::{r.get('artist_norm', '')}" for r in records if r.get("artist_norm")
    )
    stratum_counts: Counter[str] = Counter(r["stratum"] for r in records)

    rng = random.Random(seed)
    query_failures: list[dict[str, str]] = list(existing.get("query_failures", []))

    def save_ledger() -> None:
        _write_json_lf(
            ledger_path,
            {
                "dataset_id": DATASET_ID,
                "seed": seed,
                "target_per_stratum": target_per_stratum,
                "max_per_artist": max_per_artist,
                "iiurlwidth": iiurlwidth,
                "stratum_counts": dict(stratum_counts),
                "rejected_counts": dict(rejected),
                "query_failures": query_failures,
                "candidates": records,
            },
        )

    for stratum in STRATA:
        queries = list(SEARCH_QUERIES[stratum])
        rng.shuffle(queries)
        offsets = {q: 0 for q in queries}
        exhausted: set[str] = set()
        pass_idx = 0
        while stratum_counts[stratum] < target_per_stratum and len(exhausted) < len(queries) and pass_idx < 10:
            pass_idx += 1
            for query in queries:
                if stratum_counts[stratum] >= target_per_stratum:
                    break
                if query in exhausted:
                    continue
                offset = offsets[query]
                try:
                    data = _api_query(
                        {
                            "action": "query",
                            "format": "json",
                            "generator": "search",
                            "gsrsearch": query,
                            "gsrnamespace": "6",
                            "gsrlimit": "30",
                            "gsroffset": str(offset),
                            "prop": "imageinfo",
                            "iiprop": "url|size|mime|extmetadata",
                            "iiurlwidth": str(iiurlwidth),
                            "iiextmetadatafilter": "LicenseShortName|LicenseUrl|Artist|Credit|Categories",
                        }
                    )
                except Exception as exc:  # noqa: BLE001
                    query_failures.append({"stratum": stratum, "query": query, "offset": str(offset), "error": repr(exc)})
                    exhausted.add(query)
                    print(f"[warn] API failed {stratum} {query} offset={offset}: {exc}", flush=True)
                    time.sleep(1.5)
                    continue

                pages = list((data.get("query", {}).get("pages") or {}).values())
                if not pages:
                    exhausted.add(query)
                    continue
                offsets[query] = offset + len(pages)
                if "continue" not in data:
                    exhausted.add(query)

                pages.sort(key=lambda p: int(p.get("pageid", 0)))
                rng.shuffle(pages)

                for page in pages:
                    if stratum_counts[stratum] >= target_per_stratum:
                        break
                    pageid = int(page.get("pageid", -1))
                    if pageid <= 0:
                        continue
                    if pageid in bans["pageids"]:
                        rejected["banned_initial_v5"] += 1
                        continue
                    if pageid in seen_pageids:
                        continue
                    title = str(page.get("title", ""))
                    ii_list = page.get("imageinfo") or []
                    if not ii_list:
                        continue
                    ii = ii_list[0]
                    mime = str(ii.get("mime", "")).lower()
                    if mime not in ALLOWED_MIMES:
                        rejected["non_photo_title"] += 1
                        continue
                    orig_w = int(ii.get("width", 0) or 0)
                    orig_h = int(ii.get("height", 0) or 0)
                    if orig_w < IMAGE_SIDE_MAIN or orig_h < IMAGE_SIDE_MAIN:
                        rejected["too_small"] += 1
                        continue
                    aspect = max(orig_w / orig_h, orig_h / orig_w)
                    if aspect > MAX_ASPECT_RATIO:
                        rejected["too_small"] += 1
                        continue
                    em = ii.get("extmetadata") or {}
                    lic_short = _strip_html((em.get("LicenseShortName") or {}).get("value"))
                    if lic_short not in ALLOWED_LICENSES:
                        rejected["license_mismatch"] += 1
                        continue
                    categories = _strip_html((em.get("Categories") or {}).get("value"))
                    if _is_non_photo_metadata(title, categories):
                        rejected["non_photo_title"] += 1
                        continue
                    stem = normalize_title_stem(title)
                    if not stem or len(stem) < 4:
                        rejected["non_photo_title"] += 1
                        continue
                    if stem in bans["title_stems"]:
                        rejected["banned_initial_v5"] += 1
                        continue
                    if stem in seen_stems:
                        rejected["near_duplicate"] += 1
                        continue
                    artist = _strip_html((em.get("Artist") or {}).get("value"))
                    artist_norm = re.sub(r"\s+", " ", artist.lower()).strip()
                    if artist_norm and artist_counts[f"{stratum}::{artist_norm}"] >= max_per_artist:
                        continue

                    thumb_w = int(ii.get("thumbwidth", 0) or 0)
                    thumb_h = int(ii.get("thumbheight", 0) or 0)
                    thumb_url = ii.get("thumburl")
                    orig_url = ii.get("url")
                    if thumb_url and thumb_w >= IMAGE_SIDE_MAIN and thumb_h >= IMAGE_SIDE_MAIN:
                        dl_url = str(thumb_url)
                        dl_kind = f"thumb_{iiurlwidth}"
                    elif orig_url and max(orig_w, orig_h) <= MAX_ORIG_FALLBACK_SIDE:
                        dl_url = str(orig_url)
                        dl_kind = "original"
                    else:
                        rejected["too_small"] += 1
                        continue

                    ext = ".png" if mime == "image/png" else ".jpg"
                    if dl_kind.startswith("thumb_") and ".jpg" in dl_url.lower().split("?")[0]:
                        ext = ".jpg"
                    raw_path = raw_dir / f"{stratum}_{pageid}{ext}"
                    try:
                        if raw_path.is_file() and raw_path.stat().st_size > 0:
                            raw_bytes = raw_path.read_bytes()
                        else:
                            time.sleep(sleep_sec)
                            raw_bytes = _http_get_bytes(dl_url, timeout=30.0, max_retries=4)
                            raw_path.write_bytes(raw_bytes)
                    except Exception as exc:  # noqa: BLE001
                        rejected["download_error"] += 1
                        print(f"[warn] download failed {pageid} {dl_url[:70]}: {exc}", flush=True)
                        continue

                    if len(raw_bytes) < 4096:
                        rejected["download_error"] += 1
                        raw_path.unlink(missing_ok=True)
                        continue
                    raw_sha = _sha256_bytes(raw_bytes)
                    if raw_sha in bans["raw_file_sha256"]:
                        rejected["banned_initial_v5"] += 1
                        raw_path.unlink(missing_ok=True)
                        continue
                    if raw_sha in seen_sha256:
                        rejected["near_duplicate"] += 1
                        raw_path.unlink(missing_ok=True)
                        continue

                    rec = {
                        "stratum": stratum,
                        "pageid": pageid,
                        "title": title,
                        "title_stem": stem,
                        "license": lic_short,
                        "license_url": _strip_html((em.get("LicenseUrl") or {}).get("value")),
                        "artist": artist,
                        "artist_norm": artist_norm,
                        "credit": _strip_html((em.get("Credit") or {}).get("value")),
                        "mime": mime,
                        "orig_width": orig_w,
                        "orig_height": orig_h,
                        "download_kind": dl_kind,
                        "download_url": dl_url,
                        "source_url": str(ii.get("descriptionurl", f"https://commons.wikimedia.org/?curid={pageid}")),
                        "raw_path": str(raw_path),
                        "raw_file_sha256": raw_sha,
                        "raw_file_bytes": len(raw_bytes),
                        "query": query,
                    }
                    records.append(rec)
                    seen_pageids.add(pageid)
                    seen_sha256.add(raw_sha)
                    seen_stems.add(stem)
                    if artist_norm:
                        artist_counts[f"{stratum}::{artist_norm}"] += 1
                    stratum_counts[stratum] += 1
                    if stratum_counts[stratum] % 25 == 0 or stratum_counts[stratum] == target_per_stratum:
                        print(
                            f"[fetch] {stratum}: {stratum_counts[stratum]}/{target_per_stratum} "
                            f"(rejected={dict(rejected)})",
                            flush=True,
                        )
                        save_ledger()

        print(f"[fetch] finished stratum={stratum}: {stratum_counts[stratum]}/{target_per_stratum}", flush=True)

    save_ledger()
    return {
        "dataset_id": DATASET_ID,
        "seed": seed,
        "target_per_stratum": target_per_stratum,
        "max_per_artist": max_per_artist,
        "iiurlwidth": iiurlwidth,
        "stratum_counts": dict(stratum_counts),
        "rejected_counts": dict(rejected),
        "query_failures": query_failures,
        "candidates": records,
    }


def _cyclic_latin_blocks() -> list[list[tuple[str, str, str, str]]]:
    """Partition all 24 permutations of QUADRANTS into 6 disjoint 4x4 cyclic Latin-square blocks."""
    blocks: list[list[tuple[str, str, str, str]]] = []
    seen: set[tuple[str, str, str, str]] = set()
    for perm in itertools.permutations(QUADRANTS):
        if perm in seen:
            continue
        block = [tuple(perm[(i + k) % 4] for i in range(4)) for k in range(4)]
        for p in block:
            seen.add(p)
        blocks.append(block)
    assert len(blocks) == 6
    return blocks


def generate_latin_square_assignments(count: int, seed: int) -> list[dict[str, str]]:
    """Return `count` (divisible by 4) feature->quadrant bijections with exact 25% uniformity per feature."""
    if count <= 0 or count % 4 != 0:
        raise ValueError(f"count must be a positive multiple of 4, got {count}")
    rng = random.Random(seed)
    blocks = _cyclic_latin_blocks()
    n_blocks = count // 4
    chosen_perms: list[tuple[str, str, str, str]] = []
    block_order: list[int] = []
    while len(block_order) < n_blocks:
        cycle = list(range(len(blocks)))
        rng.shuffle(cycle)
        block_order.extend(cycle)
    for b_idx in block_order[:n_blocks]:
        block = list(blocks[b_idx])
        rng.shuffle(block)
        chosen_perms.extend(block)
    return [{feat: perm[i] for i, feat in enumerate(FEATURES)} for perm in chosen_perms]


def _quadrant_slices(side: int) -> dict[str, tuple[slice, slice]]:
    h = side // 2
    return {
        "top_left": (slice(0, h), slice(0, h)),
        "top_right": (slice(0, h), slice(h, side)),
        "bottom_left": (slice(h, side), slice(0, h)),
        "bottom_right": (slice(h, side), slice(h, side)),
    }


def _soft_window(h: int, w: int, power: float = 0.35):
    import numpy as np

    wy = np.clip(np.sin(np.linspace(0.0, math.pi, h, dtype=np.float64)), 0.0, 1.0) ** power
    wx = np.clip(np.sin(np.linspace(0.0, math.pi, w, dtype=np.float64)), 0.0, 1.0) ** power
    return wy[:, None] * wx[None, :]


def _get_stimulus_config(stimulus_version: str) -> dict[str, Any]:
    if stimulus_version not in STIMULUS_CONFIGS:
        raise ValueError(f"Unsupported stimulus_version {stimulus_version!r}; expected one of {STIMULUS_VERSIONS}")
    return STIMULUS_CONFIGS[stimulus_version]


def _build_detail_carrier(yy, xx, *, stimulus_version: str = "v1"):
    import numpy as np

    cfg = _get_stimulus_config(stimulus_version)
    yi = yy.astype(np.int64)
    xi = xx.astype(np.int64)
    if cfg["detail_carrier"] == "checker_1px":
        return np.where(((yi + xi) % 2) == 0, 1.0, -1.0)
    w1, w2, w4 = cfg["detail_weights"]
    c1 = np.where(((yi + xi) % 2) == 0, 1.0, -1.0)
    c2 = np.where((((yi // 2) + (xi // 2)) % 2) == 0, 1.0, -1.0)
    c4 = np.where((((yi // 4) + (xi // 4)) % 2) == 0, 1.0, -1.0)
    return w1 * c1 + w2 * c2 + w4 * c4


def _build_edit_bases(side: int, seed_key: str, *, stimulus_version: str = "v1") -> dict[str, Any]:
    import numpy as np

    cfg = _get_stimulus_config(stimulus_version)
    half = side // 2
    win = _soft_window(half, half, power=float(cfg["window_power"]))
    rng = random.Random(seed_key)
    yy, xx = np.indices((half, half), dtype=np.float64)
    # Smooth low-frequency directional lighting field (almost zero adjacent-pixel detail).
    low_fields: dict[str, Any] = {}
    for q in QUADRANTS:
        theta = rng.uniform(0.0, math.pi)
        phase = rng.uniform(0.0, 2.0 * math.pi)
        freq = 2.0 * math.pi * rng.uniform(1.0, 1.6) / half
        coord = math.cos(theta) * xx + math.sin(theta) * yy
        field = np.cos(freq * coord + phase) * win
        field -= field.mean()
        std = float(field.std())
        if std > 0:
            field /= std
        low_fields[q] = field
    # Zero-mean high-frequency luminance carrier (v1: 1px checker; v2: 0.25*1px + 0.45*2px + 0.30*4px).
    sign_checker = _build_detail_carrier(yy, xx, stimulus_version=stimulus_version)
    hf_raw = sign_checker * win
    hf_raw -= hf_raw.mean()
    hf_adj = (
        float(np.abs(hf_raw[:, 1:] - hf_raw[:, :-1]).sum())
        + float(np.abs(hf_raw[1:, :] - hf_raw[:-1, :]).sum())
    ) / (2.0 * half * (half - 1))
    hf_unit = hf_raw / hf_adj
    return {
        "win": win,
        "win_mean": float(win.mean()),
        "low_fields": low_fields,
        "hf_unit": hf_unit,
    }


def _check_controlled_oracle(
    oracle: dict[str, Any],
    assigned_perm: dict[str, str],
    tier_bounds: dict[str, tuple[float, float]],
) -> tuple[bool, dict[str, float]]:
    margins: dict[str, float] = {}
    ok = True
    for feat in FEATURES:
        entry = oracle[feat]
        m = float(entry["top1_minus_top2"])
        margins[feat] = m
        lo, hi = tier_bounds[feat]
        if entry["tie"] or entry["argmax"] != assigned_perm[feat] or not (lo <= m <= hi):
            ok = False
    return ok, margins


def _render_controlled_array(base_arr, blurred_arr, bases, params: dict[str, dict[str, float]]):
    import numpy as np

    side = int(base_arr.shape[0])
    q_slices = _quadrant_slices(side)
    win = bases["win"]
    low_fields = bases["low_fields"]
    hf_unit = bases["hf_unit"]
    out = base_arr.copy()

    # Luma-preserving chromatic shift vector: 0.2126*(+0.5) + 0.7152*g_coef + 0.0722*(-0.5) == 0
    g_red_coef = -(0.2126 * 0.5 - 0.0722 * 0.5) / 0.7152

    for q in QUADRANTS:
        rs, cs = q_slices[q]
        bw = params["blur_w"][q]
        patch = base_arr[rs, cs] * (1.0 - bw) + blurred_arr[rs, cs] * bw if bw > 0.0 else base_arr[rs, cs].copy()

        # Contrast reduction on non-winner quadrants (towards quadrant mean) or boost via smooth low-freq wave.
        c_damp = params["con_damp"][q]
        if c_damp > 0.0:
            pmean = patch.mean(axis=(0, 1), keepdims=True)
            patch = pmean + (patch - pmean) * (1.0 - c_damp * win[..., None])

        c_wave = params["con_wave"][q]
        if c_wave != 0.0:
            patch = patch + (c_wave * low_fields[q])[..., None]

        # Fine high-frequency micro-texture for detail.
        d_amp = params["det_amp"][q]
        if d_amp != 0.0:
            patch = patch + (d_amp * hf_unit)[..., None]

        # Luma-preserving redness shift.
        r_s = params["red_s"][q]
        if r_s != 0.0:
            wr = r_s * win
            patch[..., 0] += 0.5 * wr
            patch[..., 1] += g_red_coef * wr
            patch[..., 2] -= 0.5 * wr

        # Pure neutral brightness shift.
        b_d = params["bri_d"][q]
        if b_d != 0.0:
            wb = b_d * win
            patch += wb[..., None]

        out[rs, cs] = patch

    return np.clip(np.rint(out), 0.0, 255.0).astype(np.uint8)


def _solve_controlled_variant(
    base_rgb_768,
    assigned_perm: dict[str, str],
    tier_name: str,
    parent_id: str,
    seed: int,
    *,
    blur_radius: float,
    margin_frac: float,
    stimulus_version: str = "v1",
) -> tuple[Any, dict[str, Any], dict[str, Any], bool]:
    import numpy as np
    from PIL import Image, ImageFilter

    cfg = _get_stimulus_config(stimulus_version)
    max_iters = int(cfg["max_iters"])
    det_amp_cap = float(cfg["det_amp_cap"])
    con_wave_cap = float(cfg["con_wave_cap"])
    con_damp_cap = float(cfg["con_damp_cap"])
    red_s_cap = float(cfg["red_s_cap"])
    bri_d_cap = float(cfg["bri_d_cap"])

    side = base_rgb_768.size[0]
    base_arr = np.asarray(base_rgb_768, dtype=np.float64)
    blurred_img = base_rgb_768.filter(ImageFilter.GaussianBlur(radius=blur_radius))
    blurred_arr = np.asarray(blurred_img, dtype=np.float64)
    bases = _build_edit_bases(side, f"{seed}::{parent_id}::{tier_name}", stimulus_version=stimulus_version)
    tier_bounds = cfg["margin_tiers"][tier_name]
    targets = {
        feat: lo + margin_frac * (hi - lo)
        for feat, (lo, hi) in tier_bounds.items()
    }
    wmean = bases["win_mean"]
    params: dict[str, dict[str, float]] = {
        "red_s": {q: 0.0 for q in QUADRANTS},
        "bri_d": {q: 0.0 for q in QUADRANTS},
        "con_wave": {q: 0.0 for q in QUADRANTS},
        "con_damp": {q: 0.0 for q in QUADRANTS},
        "det_amp": {q: 0.0 for q in QUADRANTS},
        "blur_w": {q: 0.0 for q in QUADRANTS},
    }

    q_red = assigned_perm["redness"]
    q_bri = assigned_perm["brightness"]
    q_con = assigned_perm["contrast"]
    q_det = assigned_perm["detail"]

    best_u8 = None
    best_oracle = None
    best_err = float("inf")
    converged = False
    iters_used = 0

    for it in range(1, max_iters + 1):
        iters_used = it
        lr = 1.0 / (1.0 + 0.04 * max(0, it - 10))
        u8 = _render_controlled_array(base_arr, blurred_arr, bases, params)
        oracle = preflight.quadrant_pixel_features(u8)
        ok, margins = _check_controlled_oracle(oracle, assigned_perm, tier_bounds)
        err = 0.0
        for feat in FEATURES:
            vals = oracle[feat]["values"]
            winner_val = vals[assigned_perm[feat]]
            rival_max = max(vals[q] for q in QUADRANTS if q != assigned_perm[feat])
            err += abs((winner_val - rival_max) - targets[feat]) / max(targets[feat], 1e-6)
        if err < best_err:
            best_err = err
            best_u8 = u8
            best_oracle = oracle
        if ok:
            converged = True
            best_u8 = u8
            best_oracle = oracle
            break

        # 1. Detail (apply mild softening on rivals above target, and HF micro-texture on q_det;
        #    if winner naturally overshoots target with zero HF/rival blur, gently soften q_det).
        d_vals = oracle["detail"]["values"]
        d_target = targets["detail"]
        d_win = d_vals[q_det]
        d_rivals = [(q, d_vals[q]) for q in QUADRANTS if q != q_det]
        d_rmax = max(v for _, v in d_rivals)
        d_gap = (d_win - d_rmax) - d_target
        if d_gap < 0.0:
            need = -d_gap
            if params["blur_w"][q_det] > 0.0:
                params["blur_w"][q_det] = max(0.0, params["blur_w"][q_det] - lr * min(0.25, need * 10.0))
            else:
                softened_rival = False
                for q, v in d_rivals:
                    if v > d_win - d_target and params["blur_w"][q] < 1.0:
                        step = lr * min(0.25, max(0.015, (v - (d_win - d_target)) * 8.0))
                        params["blur_w"][q] = min(1.0, params["blur_w"][q] + step)
                        softened_rival = True
                amp_scale = 0.55 if softened_rival else 0.70
                params["det_amp"][q_det] = min(det_amp_cap, params["det_amp"][q_det] + lr * need * 255.0 * amp_scale)
        elif d_gap > 0.0:
            if params["det_amp"][q_det] > 0.0:
                params["det_amp"][q_det] = max(0.0, params["det_amp"][q_det] - lr * d_gap * 255.0 * 0.65)
            else:
                top_rq = max(d_rivals, key=lambda kv: kv[1])[0]
                if params["blur_w"][top_rq] > 0.0:
                    params["blur_w"][top_rq] = max(0.0, params["blur_w"][top_rq] - lr * min(0.25, d_gap * 8.0))
                else:
                    params["blur_w"][q_det] = min(1.0, params["blur_w"][q_det] + lr * min(0.25, max(0.01, d_gap * 8.0)))

        # 2. Contrast (smooth low-freq directional wave on q_con; soft contrast damping on rivals;
        #    if winner naturally overshoots target with zero wave/rival damp, gently damp q_con).
        c_vals = oracle["contrast"]["values"]
        c_target = targets["contrast"]
        c_win = c_vals[q_con]
        c_rivals = [(q, c_vals[q]) for q in QUADRANTS if q != q_con]
        c_rmax = max(v for _, v in c_rivals)
        c_gap = (c_win - c_rmax) - c_target
        if c_gap < 0.0:
            need = -c_gap
            if params["con_damp"][q_con] > 0.0:
                params["con_damp"][q_con] = max(0.0, params["con_damp"][q_con] - lr * min(0.20, need * 3.0))
            else:
                damped_any = False
                for q, v in c_rivals:
                    if v > c_win - c_target and params["con_damp"][q] < con_damp_cap:
                        step = lr * min(0.20, max(0.01, (v - (c_win - c_target)) * 2.5))
                        params["con_damp"][q] = min(con_damp_cap, params["con_damp"][q] + step)
                        damped_any = True
                boost_scale = 0.55 if damped_any else 0.85
                params["con_wave"][q_con] = min(con_wave_cap, params["con_wave"][q_con] + lr * need * 255.0 * boost_scale)
        elif c_gap > 0.0:
            if params["con_wave"][q_con] > 0.0:
                params["con_wave"][q_con] = max(0.0, params["con_wave"][q_con] - lr * c_gap * 255.0 * 0.70)
            else:
                top_rq = max(c_rivals, key=lambda kv: kv[1])[0]
                if params["con_damp"][top_rq] > 0.0:
                    params["con_damp"][top_rq] = max(0.0, params["con_damp"][top_rq] - lr * min(0.20, c_gap * 2.5))
                else:
                    params["con_damp"][q_con] = min(con_damp_cap, params["con_damp"][q_con] + lr * min(0.20, max(0.01, c_gap * 2.5)))

        # 3. Redness (symmetric luma-preserving R-B push on q_red and pull on rivals).
        r_vals = oracle["redness"]["values"]
        r_target = targets["redness"]
        r_win = r_vals[q_red]
        r_rivals = [(q, r_vals[q]) for q in QUADRANTS if q != q_red]
        r_rmax = max(v for _, v in r_rivals)
        r_gap = (r_win - r_rmax) - r_target
        if r_gap < 0.0:
            need_s = lr * (-r_gap) * 255.0 / wmean
            push = max(0.0, min(0.55 * need_s, red_s_cap - params["red_s"][q_red]))
            params["red_s"][q_red] = min(red_s_cap, params["red_s"][q_red] + push)
            actual_gain = push * wmean / 255.0
            for q, v in r_rivals:
                r_need = lr * (v - (r_win + actual_gain - r_target)) * 255.0 / wmean
                if r_need > 0.0:
                    params["red_s"][q] = max(-red_s_cap, params["red_s"][q] - 0.80 * r_need)
        elif r_gap > 0.0:
            excess_s = lr * r_gap * 255.0 / wmean
            if params["red_s"][q_red] > 0.0:
                params["red_s"][q_red] = max(0.0, params["red_s"][q_red] - 0.65 * excess_s)
            else:
                top_rq = max(r_rivals, key=lambda kv: kv[1])[0]
                if params["red_s"][top_rq] < red_s_cap:
                    params["red_s"][top_rq] = min(red_s_cap, params["red_s"][top_rq] + 0.65 * excess_s)
                else:
                    params["red_s"][q_red] = max(-red_s_cap, params["red_s"][q_red] - 0.65 * excess_s)

        # 4. Brightness (symmetric neutral Y push on q_bri and pull on rivals).
        b_vals = oracle["brightness"]["values"]
        b_target = targets["brightness"]
        b_win = b_vals[q_bri]
        b_rivals = [(q, b_vals[q]) for q in QUADRANTS if q != q_bri]
        b_rmax = max(v for _, v in b_rivals)
        b_gap = (b_win - b_rmax) - b_target
        if b_gap < 0.0:
            need_d = lr * (-b_gap) * 255.0 / wmean
            push = max(0.0, min(0.55 * need_d, bri_d_cap - params["bri_d"][q_bri]))
            params["bri_d"][q_bri] = min(bri_d_cap, params["bri_d"][q_bri] + push)
            actual_gain = push * wmean / 255.0
            for q, v in b_rivals:
                b_need = lr * (v - (b_win + actual_gain - b_target)) * 255.0 / wmean
                if b_need > 0.0:
                    params["bri_d"][q] = max(-bri_d_cap, params["bri_d"][q] - 0.80 * b_need)
        elif b_gap > 0.0:
            excess_d = lr * b_gap * 255.0 / wmean
            if params["bri_d"][q_bri] > 0.0:
                params["bri_d"][q_bri] = max(0.0, params["bri_d"][q_bri] - 0.65 * excess_d)
            else:
                top_rq = max(b_rivals, key=lambda kv: kv[1])[0]
                if params["bri_d"][top_rq] < bri_d_cap:
                    params["bri_d"][top_rq] = min(bri_d_cap, params["bri_d"][top_rq] + 0.65 * excess_d)
                else:
                    params["bri_d"][q_bri] = max(-bri_d_cap, params["bri_d"][q_bri] - 0.65 * excess_d)

    assert best_u8 is not None and best_oracle is not None
    clip_frac = float(((best_u8 == 0) | (best_u8 == 255)).mean())
    mse = float(np.mean((best_u8.astype(np.float64) - base_arr) ** 2))
    psnr = float("inf") if mse == 0.0 else 10.0 * math.log10((255.0 * 255.0) / mse)
    meta = {
        "tier": tier_name,
        "assigned_permutation": dict(assigned_perm),
        "target_margins": {k: round(v, 6) for k, v in targets.items()},
        "blur_radius": blur_radius,
        "margin_frac": margin_frac,
        "iterations": iters_used,
        "converged": converged,
        "clip_frac": round(clip_frac, 6),
        "psnr_vs_natural_db": round(psnr, 4) if math.isfinite(psnr) else None,
        "edit_params": {k: {q: round(v, 4) for q, v in qm.items()} for k, qm in params.items()},
    }
    if stimulus_version != "v1":
        meta["stimulus_version"] = stimulus_version
    return Image.fromarray(best_u8, mode="RGB"), best_oracle, meta, converged


def build_controlled_stimulus(
    base_rgb_768,
    assigned_perm: dict[str, str],
    tier_name: str,
    parent_id: str,
    seed: int,
    *,
    stimulus_version: str = "v1",
) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    """Build a smooth sine-windowed 768x768 stimulus matching assigned_perm and exact tier bounds."""
    import numpy as np
    from PIL import Image

    cfg = _get_stimulus_config(stimulus_version)
    rng = random.Random(f"ctrl::{seed}::{parent_id}::{tier_name}")
    base_frac = rng.uniform(0.32, 0.68)
    radii = cfg["blur_radii_by_tier"][tier_name]
    fracs = cfg["fallback_margin_fracs"]
    attempts = [(r, base_frac if f is None else f) for r, f in zip(radii, fracs)]
    tier_bounds = cfg["margin_tiers"][tier_name]
    last_meta: dict[str, Any] | None = None
    for attempt_idx, (blur_radius, frac) in enumerate(attempts, start=1):
        img, _, meta, converged = _solve_controlled_variant(
            base_rgb_768,
            assigned_perm,
            tier_name,
            parent_id,
            seed,
            blur_radius=blur_radius,
            margin_frac=frac,
            stimulus_version=stimulus_version,
        )
        if stimulus_version != "v1":
            meta["attempt_index"] = attempt_idx
        last_meta = meta
        if not converged:
            continue
        # Verify lossless PNG round-trip strictly.
        buf = io.BytesIO()
        img.save(buf, format="PNG", compress_level=6)
        with Image.open(io.BytesIO(buf.getvalue())) as check_im:
            arr_rt = np.asarray(check_im.convert("RGB"), dtype=np.uint8)
        oracle_rt = preflight.quadrant_pixel_features(arr_rt)
        ok_rt, _ = _check_controlled_oracle(oracle_rt, assigned_perm, tier_bounds)
        if ok_rt:
            return img, oracle_rt, meta
    raise RuntimeError(
        f"Controlled stimulus ({stimulus_version}) failed to converge for {parent_id} ({tier_name}): {last_meta}"
    )


def reconstruct_qwen38_effective_rgb(
    pixel_values,
    image_grid_thw,
    *,
    image_mean: tuple[float, float, float] = (0.5, 0.5, 0.5),
    image_std: tuple[float, float, float] = (0.5, 0.5, 0.5),
    rescale_factor: float = 1.0 / 255.0,
    patch_size: int = 16,
    merge_size: int = 2,
    temporal_patch_size: int = 2,
):
    """Reconstruct exact (H, W, 3) uint8 RGB image from Qwen2VL/Qwen3.8 pixel_values + image_grid_thw."""
    import numpy as np

    pv = np.asarray(pixel_values, dtype=np.float32)
    grid = np.asarray(image_grid_thw, dtype=np.int64)
    if grid.shape != (1, 3):
        raise ValueError(f"Expected image_grid_thw shape (1, 3), got {grid.shape}")
    t, gh, gw = int(grid[0, 0]), int(grid[0, 1]), int(grid[0, 2])
    if t != 1 or gh <= 0 or gw <= 0 or gh % merge_size != 0 or gw % merge_size != 0:
        raise ValueError(f"Unsupported image_grid_thw: {[t, gh, gw]}")
    expected_rows = gh * gw
    expected_cols = 3 * temporal_patch_size * patch_size * patch_size
    if pv.shape != (expected_rows, expected_cols):
        raise ValueError(f"Expected pixel_values shape {(expected_rows, expected_cols)}, got {pv.shape}")

    patches = pv.reshape(
        gh // merge_size,
        gw // merge_size,
        merge_size,
        merge_size,
        3,
        temporal_patch_size,
        patch_size,
        patch_size,
    )
    if temporal_patch_size > 1:
        for ti in range(1, temporal_patch_size):
            if not np.array_equal(patches[..., 0, :, :], patches[..., ti, :, :]):
                raise ValueError("Qwen3.8 temporal patch slices are not identical")
    single = patches[..., 0, :, :]  # (gh//m, gw//m, m_h, m_w, C, p_h, p_w)
    hwc = single.transpose(0, 2, 5, 1, 3, 6, 4).reshape(gh * patch_size, gw * patch_size, 3)
    mean = np.asarray(image_mean, dtype=np.float64)[None, None, :]
    std = np.asarray(image_std, dtype=np.float64)[None, None, :]
    rgb_f = (hwc.astype(np.float64) * std + mean) / rescale_factor
    return np.clip(np.rint(rgb_f), 0, 255).astype(np.uint8)


def reconstruct_gemma4_effective_rgb(
    pixel_values,
    image_position_ids,
    num_soft_tokens_per_image,
    *,
    patch_size: int = 16,
    pooling_kernel_size: int = 3,
    rescale_factor: float = 1.0 / 255.0,
):
    """Reconstruct exact (H, W, 3) uint8 RGB image from Gemma4Unified pixel_values + image_position_ids."""
    import numpy as np

    pv = np.asarray(pixel_values, dtype=np.float32)
    pos = np.asarray(image_position_ids, dtype=np.int64)
    n_soft = int(np.asarray(num_soft_tokens_per_image).reshape(-1)[0])
    merged_side = patch_size * pooling_kernel_size
    expected_dim = merged_side * merged_side * 3
    if pv.ndim != 3 or pv.shape[0] != 1 or pv.shape[2] != expected_dim:
        raise ValueError(f"Expected pixel_values shape (1, max_tokens, {expected_dim}), got {pv.shape}")
    if pos.shape != (1, pv.shape[1], 2):
        raise ValueError(f"Expected image_position_ids shape {(1, pv.shape[1], 2)}, got {pos.shape}")

    pv0 = pv[0]
    pos0 = pos[0]
    valid_mask = (pos0[:, 0] >= 0) & (pos0[:, 1] >= 0)
    pad_mask = ~valid_mask
    if int(valid_mask.sum()) != n_soft:
        raise ValueError(f"Valid patch count {int(valid_mask.sum())} != num_soft_tokens_per_image {n_soft}")
    if pad_mask.any():
        if not np.all(pos0[pad_mask] == -1):
            raise ValueError("Gemma4 padding positions must all be (-1, -1)")
        if not np.all(pv0[pad_mask] == 0.0):
            raise ValueError("Gemma4 padding pixel values must all be 0.0")

    valid_pos = pos0[valid_mask]
    valid_pv = pv0[valid_mask]
    gx_max = int(valid_pos[:, 0].max()) + 1
    gy_max = int(valid_pos[:, 1].max()) + 1
    if gx_max * gy_max != n_soft:
        raise ValueError(f"Non-rectangular Gemma4 grid: {gx_max}x{gy_max} != {n_soft}")

    canvas = np.zeros((gy_max * merged_side, gx_max * merged_side, 3), dtype=np.float64)
    filled = np.zeros((gy_max, gx_max), dtype=bool)
    for idx in range(n_soft):
        gx, gy = int(valid_pos[idx, 0]), int(valid_pos[idx, 1])
        if gx < 0 or gy < 0 or filled[gy, gx]:
            raise ValueError(f"Duplicate or invalid Gemma4 patch coordinate: ({gx}, {gy})")
        filled[gy, gx] = True
        tile = valid_pv[idx].reshape(merged_side, merged_side, 3).astype(np.float64)
        canvas[gy * merged_side : (gy + 1) * merged_side, gx * merged_side : (gx + 1) * merged_side, :] = tile
    if not filled.all():
        raise ValueError("Gemma4 valid patch grid contains holes")
    rgb_f = canvas / rescale_factor
    return np.clip(np.rint(rgb_f), 0, 255).astype(np.uint8)


def _compare_oracles(src_oracle: dict[str, Any], eff_oracle: dict[str, Any]) -> dict[str, Any]:
    flips = {
        feat: (src_oracle[feat]["argmax"] != eff_oracle[feat]["argmax"])
        for feat in FEATURES
    }
    ties = {feat: bool(eff_oracle[feat]["tie"]) for feat in FEATURES}
    return {
        "any_flip": any(flips.values()),
        "any_tie": any(ties.values()),
        "flips_by_feature": flips,
        "ties_by_feature": ties,
        "eff_argmax": {feat: eff_oracle[feat]["argmax"] for feat in FEATURES},
    }


def _load_pinned_image_processors():
    from transformers import AutoProcessor

    qwen_proc = AutoProcessor.from_pretrained(
        QWEN_REPO, revision=QWEN_REVISION, local_files_only=True, trust_remote_code=False
    )
    gemma_proc = AutoProcessor.from_pretrained(
        GEMMA_REPO, revision=GEMMA_REVISION, local_files_only=True, trust_remote_code=False
    )
    return qwen_proc.image_processor, gemma_proc.image_processor


def _verify_image_with_processors(png_path: Path, src_oracle: dict[str, Any], qwen_ip, gemma_ip) -> dict[str, Any]:
    import numpy as np
    from PIL import Image

    with Image.open(png_path) as im:
        rgb_img = im.convert("RGB")
        src_arr = np.asarray(rgb_img, dtype=np.uint8)

    q_out = qwen_ip(images=[rgb_img], return_tensors="np")
    q_grid = np.asarray(q_out["image_grid_thw"], dtype=np.int64)
    q_eff = reconstruct_qwen38_effective_rgb(
        q_out["pixel_values"],
        q_grid,
        image_mean=tuple(float(v) for v in qwen_ip.image_mean),
        image_std=tuple(float(v) for v in qwen_ip.image_std),
        rescale_factor=float(qwen_ip.rescale_factor),
        patch_size=int(qwen_ip.patch_size),
        merge_size=int(qwen_ip.merge_size),
        temporal_patch_size=int(qwen_ip.temporal_patch_size),
    )
    q_same_shape = q_eff.shape == src_arr.shape
    q_max_diff = int(np.abs(q_eff.astype(np.int16) - src_arr.astype(np.int16)).max()) if q_same_shape else None
    q_exact = bool(q_same_shape and q_max_diff == 0)
    q_oracle = preflight.quadrant_pixel_features(q_eff)
    q_cmp = _compare_oracles(src_oracle, q_oracle)
    q_valid_tokens = int(q_grid[0, 1] * q_grid[0, 2]) // (int(qwen_ip.merge_size) ** 2)

    g_out = gemma_ip(images=[rgb_img], return_tensors="np")
    g_n_soft = int(np.asarray(g_out["num_soft_tokens_per_image"]).reshape(-1)[0])
    g_max_soft = int(g_out["pixel_values"].shape[1])
    g_eff = reconstruct_gemma4_effective_rgb(
        g_out["pixel_values"],
        g_out["image_position_ids"],
        g_out["num_soft_tokens_per_image"],
        patch_size=int(gemma_ip.patch_size),
        pooling_kernel_size=int(gemma_ip.pooling_kernel_size),
        rescale_factor=float(gemma_ip.rescale_factor),
    )
    g_same_shape = g_eff.shape == src_arr.shape
    g_max_diff = int(np.abs(g_eff.astype(np.int16) - src_arr.astype(np.int16)).max()) if g_same_shape else None
    g_exact = bool(g_same_shape and g_max_diff == 0)
    g_oracle = preflight.quadrant_pixel_features(g_eff)
    g_cmp = _compare_oracles(src_oracle, g_oracle)

    joint_ok = (
        not any(src_oracle[f]["tie"] for f in FEATURES)
        and not q_cmp["any_flip"]
        and not q_cmp["any_tie"]
        and not g_cmp["any_flip"]
        and not g_cmp["any_tie"]
    )
    return {
        "qwen38_27b": {
            "effective_size": [int(q_eff.shape[1]), int(q_eff.shape[0])],
            "valid_tokens": q_valid_tokens,
            "padding_tokens": 0,
            "exact_uint8_match": q_exact,
            "max_abs_uint8_diff": q_max_diff,
            **q_cmp,
        },
        "gemma4_12b": {
            "effective_size": [int(g_eff.shape[1]), int(g_eff.shape[0])],
            "valid_tokens": g_n_soft,
            "padding_tokens": g_max_soft - g_n_soft,
            "exact_uint8_match": g_exact,
            "max_abs_uint8_diff": g_max_diff,
            **g_cmp,
        },
        "joint_comparable": joint_ok,
    }


def _evaluate_question_prior_self(oracles: list[dict[str, Any]]) -> dict[str, Any]:
    """Question-only prior accuracy (per-feature majority quadrant inside the given list)."""
    n_q = len(oracles) * len(FEATURES)
    chosen = {}
    hits = 0
    for feat in FEATURES:
        counts = {q: sum(1 for o in oracles if o[feat]["argmax"] == q) for q in QUADRANTS}
        best_q = max(QUADRANTS, key=lambda q: counts[q])
        chosen[feat] = best_q
        hits += counts[best_q]
    return {"chosen_quadrant_by_feature": chosen, "accuracy": hits / n_q, "correct": hits, "total": n_q}


def _repo_relative_posix(path: Path) -> str:
    """Serialize repo-local paths as repo-relative POSIX strings; keep external paths POSIX."""
    resolved = path.resolve()
    try:
        return resolved.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return resolved.as_posix()


def _build_tarballs(cache_root: Path, entries: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    tar_specs = {
        "colab_v5_images_train_dev.tar": {"smoke", "train", "dev"},
        "colab_v5_images_eval.tar": {"v5_eval"},
    }
    results: dict[str, dict[str, Any]] = {}
    for tar_name, splits in tar_specs.items():
        tar_path = cache_root / tar_name
        relpaths = sorted(e["relpath"] for e in entries if e["split"] in splits)
        with tempfile.NamedTemporaryFile(dir=cache_root, prefix=f".{tar_name}.", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            with tarfile.open(tmp_path, mode="w") as tf:
                for rel in relpaths:
                    tf.add(cache_root / rel, arcname=rel, recursive=False)
            tmp_path.replace(tar_path)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise
        results[tar_name] = {
            "path": str(tar_path),
            "files": len(relpaths),
            "bytes": tar_path.stat().st_size,
            "sha256": _sha256_file(tar_path),
        }
    return results


def build_dataset(
    cache_root: Path = DEFAULT_CACHE_ROOT,
    manifest_out: Path = DEFAULT_MANIFEST_OUT,
    audit_out: Path = DEFAULT_AUDIT_OUT,
    *,
    initial_manifest: Path = DEFAULT_INITIAL_MANIFEST,
    initial_processed_dir: Path = DEFAULT_INITIAL_PROCESSED_DIR,
    seed: int = DEFAULT_SEED,
    cosine_threshold: float = COSINE_SIM_MAX,
    mean_abs_diff_threshold: float = MEAN_ABS_DIFF_MIN,
    skip_tarballs: bool = False,
) -> dict[str, Any]:
    """Validate candidates, build natural/controlled PNGs, verify processors, and emit manifest + audit."""
    import numpy as np
    from PIL import Image, ImageOps

    bans = load_initial_v5_bans(initial_manifest, initial_processed_dir)
    ledger_path = cache_root / "raw_candidates.json"
    if not ledger_path.is_file():
        raise FileNotFoundError(f"Missing candidate ledger: {ledger_path}. Run fetch first.")
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    candidates = list(ledger["candidates"])
    rejected: Counter[str] = Counter(ledger.get("rejected_counts", {}))
    build_rejected_examples: dict[str, list[str]] = defaultdict(list)

    def note_reject(reason: str, detail: str) -> None:
        rejected[reason] += 1
        if len(build_rejected_examples[reason]) < 10:
            build_rejected_examples[reason].append(detail)

    rng = random.Random(seed)
    by_stratum_cands: dict[str, list[dict[str, Any]]] = {s: [] for s in STRATA}
    for c in candidates:
        if c.get("stratum") in by_stratum_cands:
            by_stratum_cands[c["stratum"]].append(c)

    for s in STRATA:
        cc0 = sorted([c for c in by_stratum_cands[s] if c.get("license") == "CC0"], key=lambda r: int(r["pageid"]))
        other = sorted([c for c in by_stratum_cands[s] if c.get("license") != "CC0"], key=lambda r: int(r["pageid"]))
        rng.shuffle(cc0)
        rng.shuffle(other)
        by_stratum_cands[s] = cc0 + other

    accepted_pageids: set[int] = set(bans["pageids"])
    accepted_raw_sha: set[str] = set(bans["raw_file_sha256"])
    accepted_stems: set[str] = set(bans["title_stems"])
    accepted_srgb448_sha: set[str] = set(bans["srgb_448_sha256"])
    accepted_srgb768_sha: set[str] = set()

    # Maintain combined vector bank: initial 576 V5 images + accepted new parents.
    bank_vecs_list: list[Any] = [bans["vecs"]]
    bank_norms_list: list[Any] = [bans["norms"]]
    new_vecs_list: list[Any] = []
    new_norms_list: list[Any] = []

    accepted_by_stratum: dict[str, list[dict[str, Any]]] = {s: [] for s in STRATA}

    for stratum in STRATA:
        needed = STRATUM_PARENT_TOTALS[stratum]
        for cand in by_stratum_cands[stratum]:
            if len(accepted_by_stratum[stratum]) >= needed:
                break
            lic = str(cand.get("license", ""))
            if lic not in ALLOWED_LICENSES:
                note_reject("license_mismatch", f"{cand.get('pageid')}:{lic}")
                continue
            pageid = int(cand["pageid"])
            if pageid in accepted_pageids:
                note_reject("banned_or_dup_id", f"pageid:{pageid}")
                continue
            stem = str(cand.get("title_stem") or normalize_title_stem(str(cand.get("title", ""))))
            if not stem or stem in accepted_stems:
                note_reject("banned_or_dup_stem", f"{pageid}:{stem}")
                continue
            raw_path = Path(cand["raw_path"])
            if not raw_path.is_file():
                note_reject("download_error", f"missing:{raw_path}")
                continue
            raw_sha = _sha256_file(raw_path)
            if raw_sha in accepted_raw_sha:
                note_reject("banned_or_dup_raw_sha", f"{pageid}")
                continue

            try:
                crop_sq = load_validated_srgb_rgb(
                    raw_path, side=None, min_side=IMAGE_SIDE_MAIN, max_aspect=MAX_ASPECT_RATIO, center_square=True
                )
            except Exception as exc:  # noqa: BLE001
                note_reject("corrupt_icc_or_size", f"{pageid}:{type(exc).__name__}:{exc}")
                continue

            rgb_768 = crop_sq.resize((IMAGE_SIDE_MAIN, IMAGE_SIDE_MAIN), Image.Resampling.BICUBIC)
            rgb_448 = crop_sq.resize((IMAGE_SIDE_DEV_SMALL, IMAGE_SIDE_DEV_SMALL), Image.Resampling.BICUBIC)
            is_color, color_stats = _is_color_photo(rgb_768)
            if not is_color:
                note_reject("grayscale_or_tie", f"{pageid}:color={color_stats}")
                continue

            oracle_768 = preflight.quadrant_pixel_features(np.asarray(rgb_768, dtype=np.uint8))
            oracle_448 = preflight.quadrant_pixel_features(np.asarray(rgb_448, dtype=np.uint8))
            if any(oracle_768[f]["tie"] for f in FEATURES) or any(oracle_448[f]["tie"] for f in FEATURES):
                note_reject("grayscale_or_tie", f"{pageid}:tie")
                continue

            buf768 = io.BytesIO()
            rgb_768.save(buf768, format="PNG", compress_level=6)
            sha768 = _sha256_bytes(buf768.getvalue())
            buf448 = io.BytesIO()
            rgb_448.save(buf448, format="PNG", compress_level=6)
            sha448 = _sha256_bytes(buf448.getvalue())
            if sha768 in accepted_srgb768_sha or sha448 in accepted_srgb448_sha:
                note_reject("banned_or_dup_srgb_sha", f"{pageid}")
                continue

            vec448 = _perceptual_vec16(rgb_448)
            norm448 = float(np.linalg.norm(vec448))
            vec768 = _perceptual_vec16(rgb_768)
            norm768 = float(np.linalg.norm(vec768))
            if norm448 <= 0.0 or norm768 <= 0.0:
                note_reject("grayscale_or_tie", f"{pageid}:zero_norm")
                continue

            # Check 448, 768, and mirrored 768 16x16 vectors against ALL 576 initial V5 images and ALL accepted new parents.
            rgb_768_mir = ImageOps.mirror(rgb_768)
            vec768_m = _perceptual_vec16(rgb_768_mir)
            norm768_m = float(np.linalg.norm(vec768_m))
            all_vecs = np.concatenate(bank_vecs_list, axis=0)
            all_norms = np.concatenate(bank_norms_list, axis=0)
            dup448, cos448, mad448, _ = check_perceptual_duplicate(
                vec448, norm448, all_vecs, all_norms, cosine_max=cosine_threshold, mad_min=mean_abs_diff_threshold
            )
            dup768, cos768, mad768, _ = check_perceptual_duplicate(
                vec768, norm768, all_vecs, all_norms, cosine_max=cosine_threshold, mad_min=mean_abs_diff_threshold
            )
            dup768_m, cos768_m, mad768_m, _ = check_perceptual_duplicate(
                vec768_m, norm768_m, all_vecs, all_norms, cosine_max=cosine_threshold, mad_min=mean_abs_diff_threshold
            )
            if dup448 or dup768 or dup768_m:
                note_reject(
                    "near_duplicate",
                    f"{pageid}:cos448={cos448:.4f},mad448={mad448:.2f},cos768={cos768:.4f},mad768={mad768:.2f},cosM={cos768_m:.4f},madM={mad768_m:.2f}",
                )
                continue

            # Also check horizontal mirror against initial V5 + accepted parents? (Not required by spec, kept clean.)
            new_vecs_list.append(vec448[None, :])
            new_norms_list.append(np.asarray([norm448], dtype=np.float64))
            bank_vecs_list.append(vec448[None, :])
            bank_norms_list.append(np.asarray([norm448], dtype=np.float64))
            accepted_pageids.add(pageid)
            accepted_raw_sha.add(raw_sha)
            accepted_stems.add(stem)
            accepted_srgb448_sha.add(sha448)
            accepted_srgb768_sha.add(sha768)

            item = dict(cand)
            item["raw_file_sha256"] = raw_sha
            item["title_stem"] = stem
            item["_oracle_768_unmirrored"] = oracle_768
            item["_color_stats"] = color_stats
            accepted_by_stratum[stratum].append(item)

        got = len(accepted_by_stratum[stratum])
        if got < needed:
            raise RuntimeError(
                f"Insufficient valid parents for stratum={stratum}: got {got}/{needed}; "
                f"rejected={dict(rejected)}"
            )
        print(f"[select] stratum={stratum}: accepted {got}/{needed}", flush=True)

    # Assign parents into strictly disjoint splits.
    split_parents: dict[str, list[dict[str, Any]]] = {sp: [] for sp in SPLIT_PARENT_TARGETS}
    split_rng = random.Random(f"splits::{seed}")
    for stratum in STRATA:
        pool = list(accepted_by_stratum[stratum])
        split_rng.shuffle(pool)
        cursor = 0
        for split_name, targets in SPLIT_PARENT_TARGETS.items():
            take = targets[stratum]
            chunk = pool[cursor : cursor + take]
            cursor += take
            if len(chunk) != take:
                raise RuntimeError(f"Split exhaustion {split_name}/{stratum}: {len(chunk)} != {take}")
            for rec in chunk:
                rec["split"] = split_name
                split_parents[split_name].append(rec)

    # Clean output image dirs under cache_root so cache strictly matches manifest.
    for sub_name in ("natural_768", "controlled_768", "natural_448", "controlled_448"):
        d = cache_root / sub_name
        d.mkdir(parents=True, exist_ok=True)
        for old in d.glob("*.png"):
            old.unlink()

    print("[build] loading pinned Qwen3.8-27B and Gemma4-12B image processors (CPU)...", flush=True)
    qwen_ip, gemma_ip = _load_pinned_image_processors()

    manifest_entries: list[dict[str, Any]] = []
    natural_768_vecs: dict[str, Any] = {}
    natural_448_vecs: dict[str, Any] = {}
    used_png_sha: set[str] = set()
    used_srgb448_sha_all: set[str] = set(bans["srgb_448_sha256"])

    for split_name in SPLIT_PARENT_TARGETS:
        parents = split_parents[split_name]
        parents.sort(key=lambda r: (r["stratum"], int(r["pageid"])))

        # Assign margin tiers balanced across strata inside this split.
        tier_rng = random.Random(f"tiers::{seed}::{split_name}")
        tier_by_pageid: dict[int, str] = {}
        for stratum in STRATA:
            st_parents = [p for p in parents if p["stratum"] == stratum]
            tier_rng.shuffle(st_parents)
            cursor = 0
            for tier_name in TIER_NAMES:
                take = SPLIT_TIER_STRATUM_TARGETS[split_name][tier_name][stratum]
                for p in st_parents[cursor : cursor + take]:
                    tier_by_pageid[int(p["pageid"])] = tier_name
                cursor += take
            assert cursor == len(st_parents)

        # Assign exact Latin-square 4-blocks within each (split, tier) so every tier AND split is 25% exact!
        perm_by_pageid: dict[int, dict[str, str]] = {}
        for tier_name in TIER_NAMES:
            tier_parents = [p for p in parents if tier_by_pageid[int(p["pageid"])] == tier_name]
            perms = generate_latin_square_assignments(
                len(tier_parents), seed=seed + sum(ord(ch) for ch in f"{split_name}:{tier_name}")
            )
            p_rng = random.Random(f"perm_order::{seed}::{split_name}::{tier_name}")
            p_rng.shuffle(tier_parents)
            for p, perm in zip(tier_parents, perms):
                perm_by_pageid[int(p["pageid"])] = perm

        mirror_flags = _balance_horizontal_mirrors(
            [p["_oracle_768_unmirrored"] for p in parents],
            seed=seed + sum(ord(ch) for ch in split_name),
        )

        for idx, parent in enumerate(parents):
            mirrored = mirror_flags[idx]
            pageid = int(parent["pageid"])
            stratum = parent["stratum"]
            tier_name = tier_by_pageid[pageid]
            assigned_perm = perm_by_pageid[pageid]
            parent_id = f"P_c5_{split_name}_{stratum}_{idx:03d}"
            raw_path = Path(parent["raw_path"])

            crop_sq = load_validated_srgb_rgb(
                raw_path, side=None, min_side=IMAGE_SIDE_MAIN, max_aspect=MAX_ASPECT_RATIO, center_square=True
            )
            if mirrored:
                crop_sq = ImageOps.mirror(crop_sq)
            crop_sq.info.pop("icc_profile", None)

            nat_768 = crop_sq.resize((IMAGE_SIDE_MAIN, IMAGE_SIDE_MAIN), Image.Resampling.BICUBIC)
            nat_768.info.pop("icc_profile", None)
            nat_768_rel = f"natural_768/{parent_id}_n768.png"
            nat_768_path = cache_root / nat_768_rel
            nat_768_sha = _save_lossless_png(nat_768, nat_768_path)
            if nat_768_sha in used_png_sha:
                raise RuntimeError(f"Duplicate PNG sha256 for {nat_768_rel}")
            used_png_sha.add(nat_768_sha)

            with Image.open(nat_768_path) as im_chk:
                nat_768_arr = np.asarray(im_chk.convert("RGB"), dtype=np.uint8)
                natural_768_vecs[parent_id] = _perceptual_vec16(im_chk.convert("RGB"))
            nat_768_oracle = preflight.quadrant_pixel_features(nat_768_arr)
            if any(nat_768_oracle[f]["tie"] for f in FEATURES):
                raise RuntimeError(f"Unexpected tie in {nat_768_rel}")
            nat_768_proc = _verify_image_with_processors(nat_768_path, nat_768_oracle, qwen_ip, gemma_ip)

            ctrl_768, ctrl_768_oracle, ctrl_meta = build_controlled_stimulus(
                nat_768, assigned_perm, tier_name, parent_id, seed
            )
            ctrl_768_rel = f"controlled_768/{parent_id}_c768.png"
            ctrl_768_path = cache_root / ctrl_768_rel
            ctrl_768_sha = _save_lossless_png(ctrl_768, ctrl_768_path)
            if ctrl_768_sha in used_png_sha:
                raise RuntimeError(f"Duplicate PNG sha256 for {ctrl_768_rel}")
            used_png_sha.add(ctrl_768_sha)
            with Image.open(ctrl_768_path) as im_chk:
                ctrl_768_arr = np.asarray(im_chk.convert("RGB"), dtype=np.uint8)
            ctrl_768_oracle_rt = preflight.quadrant_pixel_features(ctrl_768_arr)
            ok_ctrl, _ = _check_controlled_oracle(ctrl_768_oracle_rt, assigned_perm, MARGIN_TIERS[tier_name])
            if not ok_ctrl:
                raise RuntimeError(f"Post-save verification failed for {ctrl_768_rel}")
            ctrl_768_proc = _verify_image_with_processors(ctrl_768_path, ctrl_768_oracle_rt, qwen_ip, gemma_ip)

            base_meta = {
                "parent_id": parent_id,
                "split": split_name,
                "stratum": stratum,
                "margin_tier": tier_name,
                "wikimedia_pageid": pageid,
                "title": parent["title"],
                "title_stem": parent["title_stem"],
                "license": parent["license"],
                "license_url": parent["license_url"],
                "artist": parent["artist"],
                "source_url": parent["source_url"],
                "download_url": parent["download_url"],
                "download_kind": parent["download_kind"],
                "mime": parent["mime"],
                "orig_width": int(parent["orig_width"]),
                "orig_height": int(parent["orig_height"]),
                "raw_file_sha256": parent["raw_file_sha256"],
                "mirrored": mirrored,
            }

            manifest_entries.append(
                {
                    **base_meta,
                    "entry_id": f"{parent_id}_n768",
                    "child_id": f"{parent_id}_n768",
                    "task": "natural_768",
                    "tier": tier_name,
                    "image_side": IMAGE_SIDE_MAIN,
                    "resolution": IMAGE_SIDE_MAIN,
                    "is_controlled_edit": False,
                    "is_derived": False,
                    "processed_filename": f"{parent_id}_n768.png",
                    "processed_png_relpath": nat_768_rel,
                    "relpath": nat_768_rel,
                    "png_sha256": nat_768_sha,
                    "image_sha256": nat_768_sha,
                    "srgb_768_sha256": nat_768_sha,
                    "edit_meta": None,
                    "oracles": nat_768_oracle,
                    "preprocessor_checks": {
                        "qwen38_27b": nat_768_proc["qwen38_27b"],
                        "gemma4_12b": nat_768_proc["gemma4_12b"],
                    },
                    "joint_comparable": nat_768_proc["joint_comparable"],
                }
            )
            manifest_entries.append(
                {
                    **base_meta,
                    "entry_id": f"{parent_id}_c768",
                    "child_id": f"{parent_id}_c768",
                    "task": "controlled_768",
                    "tier": tier_name,
                    "image_side": IMAGE_SIDE_MAIN,
                    "resolution": IMAGE_SIDE_MAIN,
                    "is_controlled_edit": True,
                    "is_derived": True,
                    "processed_filename": f"{parent_id}_c768.png",
                    "processed_png_relpath": ctrl_768_rel,
                    "relpath": ctrl_768_rel,
                    "png_sha256": ctrl_768_sha,
                    "image_sha256": ctrl_768_sha,
                    "srgb_768_sha256": ctrl_768_sha,
                    "edit_meta": ctrl_meta,
                    "oracles": ctrl_768_oracle_rt,
                    "preprocessor_checks": {
                        "qwen38_27b": ctrl_768_proc["qwen38_27b"],
                        "gemma4_12b": ctrl_768_proc["gemma4_12b"],
                    },
                    "joint_comparable": ctrl_768_proc["joint_comparable"],
                }
            )

            if split_name == "dev":
                # natural_448 from the exact same oriented center-square crop.
                nat_448 = crop_sq.resize((IMAGE_SIDE_DEV_SMALL, IMAGE_SIDE_DEV_SMALL), Image.Resampling.BICUBIC)
                nat_448.info.pop("icc_profile", None)
                nat_448_rel = f"natural_448/{parent_id}_n448.png"
                nat_448_path = cache_root / nat_448_rel
                nat_448_sha = _save_lossless_png(nat_448, nat_448_path)
                if nat_448_sha in used_srgb448_sha_all or nat_448_sha in used_png_sha:
                    raise RuntimeError(f"Duplicate 448 PNG sha256 for {nat_448_rel}")
                used_png_sha.add(nat_448_sha)
                used_srgb448_sha_all.add(nat_448_sha)
                with Image.open(nat_448_path) as im_chk:
                    nat_448_arr = np.asarray(im_chk.convert("RGB"), dtype=np.uint8)
                    natural_448_vecs[parent_id] = _perceptual_vec16(im_chk.convert("RGB"))
                nat_448_oracle = preflight.quadrant_pixel_features(nat_448_arr)
                nat_448_proc = _verify_image_with_processors(nat_448_path, nat_448_oracle, qwen_ip, gemma_ip)
                manifest_entries.append(
                    {
                        **base_meta,
                        "entry_id": f"{parent_id}_n448",
                        "child_id": f"{parent_id}_n448",
                        "task": "natural_448",
                        "tier": tier_name,
                        "image_side": IMAGE_SIDE_DEV_SMALL,
                        "resolution": IMAGE_SIDE_DEV_SMALL,
                        "is_controlled_edit": False,
                        "is_derived": True,
                        "processed_filename": f"{parent_id}_n448.png",
                        "processed_png_relpath": nat_448_rel,
                        "relpath": nat_448_rel,
                        "png_sha256": nat_448_sha,
                        "image_sha256": nat_448_sha,
                        "srgb_448_sha256": nat_448_sha,
                        "edit_meta": None,
                        "oracles": nat_448_oracle,
                        "vs_768_flips": {
                            f: (nat_448_oracle[f]["argmax"] != nat_768_oracle[f]["argmax"]) for f in FEATURES
                        },
                        "vs_768_any_flip": any(
                            nat_448_oracle[f]["argmax"] != nat_768_oracle[f]["argmax"] for f in FEATURES
                        ),
                        "preprocessor_checks": {
                            "qwen38_27b": nat_448_proc["qwen38_27b"],
                            "gemma4_12b": nat_448_proc["gemma4_12b"],
                        },
                        "joint_comparable": nat_448_proc["joint_comparable"],
                    }
                )

                # controlled_448 from the exact same edited 768x768 image.
                ctrl_448 = ctrl_768.resize((IMAGE_SIDE_DEV_SMALL, IMAGE_SIDE_DEV_SMALL), Image.Resampling.BICUBIC)
                ctrl_448.info.pop("icc_profile", None)
                ctrl_448_rel = f"controlled_448/{parent_id}_c448.png"
                ctrl_448_path = cache_root / ctrl_448_rel
                ctrl_448_sha = _save_lossless_png(ctrl_448, ctrl_448_path)
                if ctrl_448_sha in used_srgb448_sha_all or ctrl_448_sha in used_png_sha:
                    raise RuntimeError(f"Duplicate 448 PNG sha256 for {ctrl_448_rel}")
                used_png_sha.add(ctrl_448_sha)
                used_srgb448_sha_all.add(ctrl_448_sha)
                with Image.open(ctrl_448_path) as im_chk:
                    ctrl_448_arr = np.asarray(im_chk.convert("RGB"), dtype=np.uint8)
                ctrl_448_oracle = preflight.quadrant_pixel_features(ctrl_448_arr)
                ctrl_448_proc = _verify_image_with_processors(ctrl_448_path, ctrl_448_oracle, qwen_ip, gemma_ip)
                manifest_entries.append(
                    {
                        **base_meta,
                        "entry_id": f"{parent_id}_c448",
                        "child_id": f"{parent_id}_c448",
                        "task": "controlled_448",
                        "tier": tier_name,
                        "image_side": IMAGE_SIDE_DEV_SMALL,
                        "resolution": IMAGE_SIDE_DEV_SMALL,
                        "is_controlled_edit": True,
                        "is_derived": True,
                        "processed_filename": f"{parent_id}_c448.png",
                        "processed_png_relpath": ctrl_448_rel,
                        "relpath": ctrl_448_rel,
                        "png_sha256": ctrl_448_sha,
                        "image_sha256": ctrl_448_sha,
                        "srgb_448_sha256": ctrl_448_sha,
                        "edit_meta": {
                            "derived_from": ctrl_768_rel,
                            "tier": tier_name,
                            "assigned_permutation": dict(assigned_perm),
                        },
                        "oracles": ctrl_448_oracle,
                        "vs_768_flips": {
                            f: (ctrl_448_oracle[f]["argmax"] != ctrl_768_oracle_rt[f]["argmax"]) for f in FEATURES
                        },
                        "vs_768_any_flip": any(
                            ctrl_448_oracle[f]["argmax"] != ctrl_768_oracle_rt[f]["argmax"] for f in FEATURES
                        ),
                        "preprocessor_checks": {
                            "qwen38_27b": ctrl_448_proc["qwen38_27b"],
                            "gemma4_12b": ctrl_448_proc["gemma4_12b"],
                        },
                        "joint_comparable": ctrl_448_proc["joint_comparable"],
                    }
                )

            if (idx + 1) % 32 == 0 or (idx + 1) == len(parents):
                print(f"[build] split={split_name}: {idx + 1}/{len(parents)} parents built & verified", flush=True)

    # Disjointness audit vs initial V5 and across new splits.
    parent_nat768 = [e for e in manifest_entries if e["task"] == "natural_768"]
    init_vecs = bans["vecs"]
    init_norms = bans["norms"]
    max_cos_vs_init = -1.0
    min_mad_vs_init = float("inf")
    worst_vs_init_cos_pair: list[str] = []
    worst_vs_init_mad_pair: list[str] = []
    for e in parent_nat768:
        v = natural_768_vecs[e["parent_id"]]
        n = float(np.linalg.norm(v))
        cos_vals = (init_vecs @ v) / (init_norms * n)
        mad_vals = np.abs(init_vecs - v[None, :]).mean(axis=1)
        ci = int(np.argmax(cos_vals))
        mi = int(np.argmin(mad_vals))
        if float(cos_vals[ci]) > max_cos_vs_init:
            max_cos_vs_init = float(cos_vals[ci])
            worst_vs_init_cos_pair = [e["parent_id"], bans["names"][ci]]
        if float(mad_vals[mi]) < min_mad_vs_init:
            min_mad_vs_init = float(mad_vals[mi])
            worst_vs_init_mad_pair = [e["parent_id"], bans["names"][mi]]

    if max_cos_vs_init > cosine_threshold or min_mad_vs_init < mean_abs_diff_threshold:
        raise RuntimeError(
            f"Near-duplicate vs initial V5 detected after mirroring: cos={max_cos_vs_init:.4f}, mad={min_mad_vs_init:.2f}"
        )

    # Check cross-split overlaps & perceptual separation across new splits.
    def _overlap(field: str) -> int:
        seen: dict[Any, set[str]] = defaultdict(set)
        for e in parent_nat768:
            seen[e[field]].add(e["split"])
        return sum(1 for s in seen.values() if len(s) > 1)

    overlap_vs_initial = {
        "wikimedia_pageid": len({e["wikimedia_pageid"] for e in parent_nat768} & bans["pageids"]),
        "raw_file_sha256": len({e["raw_file_sha256"] for e in parent_nat768} & bans["raw_file_sha256"]),
        "title_stem": len({e["title_stem"] for e in parent_nat768} & bans["title_stems"]),
        "srgb_448_sha256": len(
            {e["png_sha256"] for e in manifest_entries if e["image_side"] == IMAGE_SIDE_DEV_SMALL}
            & bans["srgb_448_sha256"]
        ),
    }
    overlap_cross_split = {
        "parent_id": _overlap("parent_id"),
        "wikimedia_pageid": _overlap("wikimedia_pageid"),
        "raw_file_sha256": _overlap("raw_file_sha256"),
        "title_stem": _overlap("title_stem"),
    }
    if any(v != 0 for v in overlap_vs_initial.values()) or any(v != 0 for v in overlap_cross_split.values()):
        raise RuntimeError(f"Overlap detected: init={overlap_vs_initial}, cross={overlap_cross_split}")

    # Pairwise cross-parent perceptual check across ALL 416 new parents.
    mat = np.stack([natural_768_vecs[e["parent_id"]] for e in parent_nat768], axis=0)
    norms = np.linalg.norm(mat, axis=1)
    max_cos_cross = -1.0
    min_mad_cross = float("inf")
    max_cos_cross_pair: list[str] = []
    min_mad_cross_pair: list[str] = []
    for i in range(len(parent_nat768)):
        if i + 1 >= len(parent_nat768):
            break
        cos_row = (mat[i + 1 :] @ mat[i]) / (norms[i + 1 :] * norms[i])
        mad_row = np.abs(mat[i + 1 :] - mat[i : i + 1]).mean(axis=1)
        ci = int(np.argmax(cos_row))
        mi = int(np.argmin(mad_row))
        if float(cos_row[ci]) > max_cos_cross:
            max_cos_cross = float(cos_row[ci])
            max_cos_cross_pair = [parent_nat768[i]["parent_id"], parent_nat768[i + 1 + ci]["parent_id"]]
        if float(mad_row[mi]) < min_mad_cross:
            min_mad_cross = float(mad_row[mi])
            min_mad_cross_pair = [parent_nat768[i]["parent_id"], parent_nat768[i + 1 + mi]["parent_id"]]

    # Per-split & per-task audit summaries.
    splits_audit: dict[str, Any] = {}
    for split_name in SPLIT_PARENT_TARGETS:
        nat_entries = [e for e in manifest_entries if e["split"] == split_name and e["task"] == "natural_768"]
        ctrl_entries = [e for e in manifest_entries if e["split"] == split_name and e["task"] == "controlled_768"]
        nat_oracles = [e["oracles"] for e in nat_entries]
        ctrl_oracles = [e["oracles"] for e in ctrl_entries]
        ctrl_contrast = preflight.evaluate_same_image_feature_contrasts(ctrl_oracles)
        nat_contrast = preflight.evaluate_same_image_feature_contrasts(nat_oracles)
        ctrl_dist = _quadrant_distribution(ctrl_oracles)
        expected_q = len(ctrl_entries) // 4
        for feat in FEATURES:
            for q in QUADRANTS:
                if ctrl_dist[feat][q] != expected_q:
                    raise RuntimeError(
                        f"Non-uniform controlled_768 {split_name} {feat} {q}: {ctrl_dist[feat][q]} != {expected_q}"
                    )
        if ctrl_contrast["total_decoupled_pairs"] != 6 * len(ctrl_entries):
            raise RuntimeError(f"Not all 6/6 feature pairs decoupled in {split_name}")
        if ctrl_contrast["best_question_blind_accuracy"] != 0.25:
            raise RuntimeError(f"best_question_blind_accuracy != 0.25 in {split_name}")
        if ctrl_contrast["single_feature_shortcut_pair_accuracy"] != 0.0:
            raise RuntimeError(f"single_feature_shortcut_pair_accuracy != 0.0 in {split_name}")
        ctrl_prior = _evaluate_question_prior_self(ctrl_oracles)
        if ctrl_prior["accuracy"] != 0.25:
            raise RuntimeError(f"question_only_prior != 0.25 in {split_name}")

        tier_summaries: dict[str, Any] = {}
        for tier_name in TIER_NAMES:
            t_entries = [e for e in ctrl_entries if e["margin_tier"] == tier_name]
            t_oracles = [e["oracles"] for e in t_entries]
            t_margins = {
                feat: {
                    "min": min(o[feat]["top1_minus_top2"] for o in t_oracles),
                    "max": max(o[feat]["top1_minus_top2"] for o in t_oracles),
                }
                for feat in FEATURES
            }
            t_clip = [e["edit_meta"]["clip_frac"] for e in t_entries]
            t_psnr = [e["edit_meta"]["psnr_vs_natural_db"] for e in t_entries if e["edit_meta"]["psnr_vs_natural_db"] is not None]
            tier_summaries[tier_name] = {
                "count": len(t_entries),
                "strata": {s: sum(1 for e in t_entries if e["stratum"] == s) for s in STRATA},
                "quadrant_distribution": _quadrant_distribution(t_oracles),
                "achieved_margin_ranges": t_margins,
                "clip_frac_mean": sum(t_clip) / len(t_clip),
                "clip_frac_max": max(t_clip),
                "psnr_db_mean": (sum(t_psnr) / len(t_psnr)) if t_psnr else None,
            }

        splits_audit[split_name] = {
            "parents": len(nat_entries),
            "strata_parents": {s: sum(1 for e in nat_entries if e["stratum"] == s) for s in STRATA},
            "mirrored_parents": sum(1 for e in nat_entries if e["mirrored"]),
            "natural_768": {
                "quadrant_distribution": _quadrant_distribution(nat_oracles),
                "contrast_audit": nat_contrast,
                "question_only_prior": _evaluate_question_prior_self(nat_oracles),
                "joint_comparable_count": sum(1 for e in nat_entries if e["joint_comparable"]),
            },
            "controlled_768": {
                "quadrant_distribution": ctrl_dist,
                "contrast_audit": ctrl_contrast,
                "question_only_prior": ctrl_prior,
                "joint_comparable_count": sum(1 for e in ctrl_entries if e["joint_comparable"]),
                "tiers": tier_summaries,
            },
        }

    # Dev 448 vs 768 flip audit.
    dev_448_vs_768: dict[str, Any] = {}
    for task_448 in ("natural_448", "controlled_448"):
        t_entries = [e for e in manifest_entries if e["split"] == "dev" and e["task"] == task_448]
        n = len(t_entries)
        any_flip_count = sum(1 for e in t_entries if e["vs_768_any_flip"])
        by_feat = {f: sum(1 for e in t_entries if e["vs_768_flips"][f]) for f in FEATURES}
        dev_448_vs_768[task_448] = {
            "images": n,
            "any_feature_flip_count": any_flip_count,
            "any_feature_flip_rate": any_flip_count / n,
            "flips_by_feature": by_feat,
            "flip_rates_by_feature": {f: c / n for f, c in by_feat.items()},
            "ties_448": sum(1 for e in t_entries if any(e["oracles"][f]["tie"] for f in FEATURES)),
            "joint_comparable_count": sum(1 for e in t_entries if e["joint_comparable"]),
        }

    # Preprocessor verification summary across all tasks.
    proc_summary: dict[str, Any] = {}
    for task_name in ("natural_768", "controlled_768", "natural_448", "controlled_448"):
        t_entries = [e for e in manifest_entries if e["task"] == task_name]
        n = len(t_entries)
        proc_summary[task_name] = {
            "images": n,
            "joint_comparable_count": sum(1 for e in t_entries if e["joint_comparable"]),
            "excluded_count": sum(1 for e in t_entries if not e["joint_comparable"]),
            "qwen38_27b": {
                "exact_uint8_match_count": sum(1 for e in t_entries if e["preprocessor_checks"]["qwen38_27b"]["exact_uint8_match"]),
                "flip_count": sum(1 for e in t_entries if e["preprocessor_checks"]["qwen38_27b"]["any_flip"]),
                "tie_count": sum(1 for e in t_entries if e["preprocessor_checks"]["qwen38_27b"]["any_tie"]),
                "valid_tokens_set": sorted({e["preprocessor_checks"]["qwen38_27b"]["valid_tokens"] for e in t_entries}),
            },
            "gemma4_12b": {
                "exact_uint8_match_count": sum(1 for e in t_entries if e["preprocessor_checks"]["gemma4_12b"]["exact_uint8_match"]),
                "flip_count": sum(1 for e in t_entries if e["preprocessor_checks"]["gemma4_12b"]["any_flip"]),
                "tie_count": sum(1 for e in t_entries if e["preprocessor_checks"]["gemma4_12b"]["any_tie"]),
                "valid_tokens_set": sorted({e["preprocessor_checks"]["gemma4_12b"]["valid_tokens"] for e in t_entries}),
                "padding_tokens_set": sorted({e["preprocessor_checks"]["gemma4_12b"]["padding_tokens"] for e in t_entries}),
            },
        }

    tarballs = {} if skip_tarballs else _build_tarballs(cache_root, manifest_entries)
    license_counts = Counter(e["license"] for e in parent_nat768)

    manifest = {
        "schema_version": 1,
        "dataset_id": DATASET_ID,
        "seed": seed,
        "image_side_main": IMAGE_SIDE_MAIN,
        "image_side_dev_small": IMAGE_SIDE_DEV_SMALL,
        "cache_root": str(cache_root),
        "excluded_initial_manifest_sha256": _sha256_file(initial_manifest),
        "excluded_initial_parents": bans["count_parents"],
        "excluded_initial_images": bans["count_entries"],
        "pinned_processors": {
            "qwen38_27b": {"repo": QWEN_REPO, "revision": QWEN_REVISION},
            "gemma4_12b": {"repo": GEMMA_REPO, "revision": GEMMA_REVISION},
        },
        "near_duplicate_thresholds": {
            "vector_size": [16, 16, 3],
            "cosine_sim_max": cosine_threshold,
            "mean_abs_rgb_diff_min": mean_abs_diff_threshold,
        },
        "margin_tiers": {
            t: {f: list(b) for f, b in fm.items()} for t, fm in MARGIN_TIERS.items()
        },
        "split_targets": SPLIT_PARENT_TARGETS,
        "split_tier_stratum_targets": SPLIT_TIER_STRATUM_TARGETS,
        "total_parents": len(parent_nat768),
        "total_entries": len(manifest_entries),
        "license_counts_parents": dict(license_counts),
        "entries": manifest_entries,
    }
    _write_json_lf(manifest_out, manifest)
    manifest_sha = _sha256_file(manifest_out)

    audit = {
        "dataset_id": DATASET_ID,
        "seed": seed,
        "manifest_path": _repo_relative_posix(manifest_out),
        "manifest_sha256": manifest_sha,
        "total_candidates_downloaded": len(candidates),
        "total_parents": len(parent_nat768),
        "total_entries": len(manifest_entries),
        "unique_png_sha256": len(used_png_sha),
        "license_counts_parents": dict(license_counts),
        "rejected_counts": dict(rejected),
        "rejected_examples": dict(build_rejected_examples),
        "disjointness_audit": {
            "excluded_initial_parents": bans["count_parents"],
            "excluded_initial_images": bans["count_entries"],
            "overlap_vs_initial_v5": overlap_vs_initial,
            "overlap_cross_split": overlap_cross_split,
            "max_cosine_vs_initial_v5": max_cos_vs_init,
            "max_cosine_vs_initial_v5_pair": worst_vs_init_cos_pair,
            "min_mad_vs_initial_v5": min_mad_vs_init,
            "min_mad_vs_initial_v5_pair": worst_vs_init_mad_pair,
            "max_cosine_cross_new_parents": max_cos_cross,
            "max_cosine_cross_new_parents_pair": max_cos_cross_pair,
            "min_mad_cross_new_parents": min_mad_cross,
            "min_mad_cross_new_parents_pair": min_mad_cross_pair,
        },
        "splits": splits_audit,
        "dev_448_vs_768_flips": dev_448_vs_768,
        "preprocessor_verification": proc_summary,
        "tarballs": tarballs,
        "gate_verdict_allowed": False,
    }
    _write_json_lf(audit_out, audit)
    return audit


def canonical_rgb_merkle_sha256(child_id_to_rgb_sha256: dict[str, str]) -> str:
    """Compute canonical merkle SHA-256 over a child_id -> raw-uint8-RGB-sha256 mapping."""
    payload = json.dumps(child_id_to_rgb_sha256, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return _sha256_bytes(payload)


def _resolve_cached_raw_path(raw_cache_root: Path, stratum: str, pageid: int, expected_sha256: str) -> Path:
    for ext in (".jpg", ".png", ".jpeg"):
        cand = raw_cache_root / f"{stratum}_{pageid}{ext}"
        if cand.is_file() and _sha256_file(cand) == expected_sha256:
            return cand
    raise FileNotFoundError(
        f"Cached raw file matching sha256={expected_sha256} not found under {raw_cache_root} for {stratum}_{pageid}"
    )


def build_v2_from_source_manifest(
    cache_root: Path = DEFAULT_V2_CACHE_ROOT,
    manifest_out: Path = DEFAULT_V2_MANIFEST_OUT,
    audit_out: Path = DEFAULT_V2_AUDIT_OUT,
    *,
    source_manifest: Path = DEFAULT_MANIFEST_OUT,
    raw_cache_root: Path | None = None,
    initial_manifest: Path = DEFAULT_INITIAL_MANIFEST,
    initial_processed_dir: Path = DEFAULT_INITIAL_PROCESSED_DIR,
    seed: int = DEFAULT_SEED,
    cosine_threshold: float = COSINE_SIM_MAX,
    mean_abs_diff_threshold: float = MEAN_ABS_DIFF_MIN,
    skip_tarballs: bool = True,
) -> dict[str, Any]:
    """Rebuild V5-07 using stimulus-version v2 from v1's exact 416 cached CC0 parents (no network)."""
    import numpy as np
    from PIL import Image, ImageOps

    raw_dir = raw_cache_root if raw_cache_root is not None else (DEFAULT_CACHE_ROOT / "raw")
    if not source_manifest.is_file():
        raise FileNotFoundError(f"Missing v1 source manifest: {source_manifest}")
    if not raw_dir.is_dir():
        raise FileNotFoundError(f"Missing cached raw directory: {raw_dir}")

    src_raw_bytes = source_manifest.read_bytes()
    src_manifest_sha = _sha256_bytes(src_raw_bytes)
    src_data = json.loads(src_raw_bytes.decode("utf-8"))
    src_entries = list(src_data["entries"])
    src_nat768 = [e for e in src_entries if e["task"] == "natural_768"]
    src_ctrl768_by_pid = {e["parent_id"]: e for e in src_entries if e["task"] == "controlled_768"}
    src_nat448_by_pid = {e["parent_id"]: e for e in src_entries if e["task"] == "natural_448"}
    if len(src_nat768) != 416 or len(src_ctrl768_by_pid) != 416:
        raise RuntimeError(f"Expected 416 parents in source manifest, got nat={len(src_nat768)}, ctrl={len(src_ctrl768_by_pid)}")

    bans = load_initial_v5_bans(initial_manifest, initial_processed_dir)
    cfg_v1 = _get_stimulus_config("v1")
    cfg_v2 = _get_stimulus_config("v2")

    for sub_name in ("natural_768", "controlled_768", "natural_448", "controlled_448"):
        d = cache_root / sub_name
        d.mkdir(parents=True, exist_ok=True)
        for old in d.glob("*.png"):
            old.unlink()

    print("[build-v2] loading pinned Qwen3.8-27B and Gemma4-12B image processors (CPU)...", flush=True)
    qwen_ip, gemma_ip = _load_pinned_image_processors()

    manifest_entries: list[dict[str, Any]] = []
    natural_768_vecs: dict[str, Any] = {}
    used_png_sha: set[str] = set()
    used_srgb448_sha_all: set[str] = set(bans["srgb_448_sha256"])
    dev_rgb_hashes: dict[str, dict[str, str]] = {
        "natural_768": {},
        "controlled_768": {},
        "natural_448": {},
        "controlled_448": {},
    }
    nat768_png_matches_v1 = 0
    nat448_png_matches_v1 = 0
    attempt_hist: Counter[int] = Counter()
    converged_count = 0

    for idx, src_nat in enumerate(src_nat768):
        parent_id = str(src_nat["parent_id"])
        split_name = str(src_nat["split"])
        stratum = str(src_nat["stratum"])
        tier_name = str(src_nat["margin_tier"])
        pageid = int(src_nat["wikimedia_pageid"])
        mirrored = bool(src_nat["mirrored"])
        raw_sha = str(src_nat["raw_file_sha256"])
        assigned_perm = dict(src_ctrl768_by_pid[parent_id]["edit_meta"]["assigned_permutation"])

        raw_path = _resolve_cached_raw_path(raw_dir, stratum, pageid, raw_sha)
        crop_sq = load_validated_srgb_rgb(
            raw_path, side=None, min_side=IMAGE_SIDE_MAIN, max_aspect=MAX_ASPECT_RATIO, center_square=True
        )
        if mirrored:
            crop_sq = ImageOps.mirror(crop_sq)
        crop_sq.info.pop("icc_profile", None)

        # natural_768 (exact same bytes/pixels as v1).
        nat_768 = crop_sq.resize((IMAGE_SIDE_MAIN, IMAGE_SIDE_MAIN), Image.Resampling.BICUBIC)
        nat_768.info.pop("icc_profile", None)
        nat_768_rel = f"natural_768/{parent_id}_n768.png"
        nat_768_path = cache_root / nat_768_rel
        nat_768_sha = _save_lossless_png(nat_768, nat_768_path)
        if nat_768_sha == src_nat["png_sha256"]:
            nat768_png_matches_v1 += 1
        if nat_768_sha in used_png_sha:
            raise RuntimeError(f"Duplicate PNG sha256 for {nat_768_rel}")
        used_png_sha.add(nat_768_sha)

        with Image.open(nat_768_path) as im_chk:
            nat_768_arr = np.asarray(im_chk.convert("RGB"), dtype=np.uint8)
            natural_768_vecs[parent_id] = _perceptual_vec16(im_chk.convert("RGB"))
        nat_768_rgb_sha = _sha256_bytes(nat_768_arr.tobytes())
        nat_768_oracle = preflight.quadrant_pixel_features(nat_768_arr)
        if any(nat_768_oracle[f]["tie"] for f in FEATURES):
            raise RuntimeError(f"Unexpected tie in {nat_768_rel}")
        nat_768_proc = _verify_image_with_processors(nat_768_path, nat_768_oracle, qwen_ip, gemma_ip)
        if split_name == "dev":
            dev_rgb_hashes["natural_768"][f"{parent_id}_n768"] = nat_768_rgb_sha

        # controlled_768 (v2 stimulus).
        ctrl_768, _, ctrl_meta = build_controlled_stimulus(
            nat_768, assigned_perm, tier_name, parent_id, seed, stimulus_version="v2"
        )
        converged_count += int(bool(ctrl_meta["converged"]))
        attempt_hist[int(ctrl_meta.get("attempt_index", 1))] += 1
        ctrl_768_rel = f"controlled_768/{parent_id}_c768.png"
        ctrl_768_path = cache_root / ctrl_768_rel
        ctrl_768_sha = _save_lossless_png(ctrl_768, ctrl_768_path)
        if ctrl_768_sha in used_png_sha:
            raise RuntimeError(f"Duplicate PNG sha256 for {ctrl_768_rel}")
        used_png_sha.add(ctrl_768_sha)
        with Image.open(ctrl_768_path) as im_chk:
            ctrl_768_arr = np.asarray(im_chk.convert("RGB"), dtype=np.uint8)
        ctrl_768_rgb_sha = _sha256_bytes(ctrl_768_arr.tobytes())
        ctrl_768_oracle_rt = preflight.quadrant_pixel_features(ctrl_768_arr)
        ok_ctrl, _ = _check_controlled_oracle(ctrl_768_oracle_rt, assigned_perm, MARGIN_TIERS_V2[tier_name])
        if not ok_ctrl:
            raise RuntimeError(f"Post-save v2 verification failed for {ctrl_768_rel}")
        ctrl_768_proc = _verify_image_with_processors(ctrl_768_path, ctrl_768_oracle_rt, qwen_ip, gemma_ip)
        if split_name == "dev":
            dev_rgb_hashes["controlled_768"][f"{parent_id}_c768"] = ctrl_768_rgb_sha

        base_meta = {
            "parent_id": parent_id,
            "split": split_name,
            "stratum": stratum,
            "margin_tier": tier_name,
            "wikimedia_pageid": pageid,
            "title": src_nat["title"],
            "title_stem": src_nat["title_stem"],
            "license": src_nat["license"],
            "license_url": src_nat["license_url"],
            "artist": src_nat["artist"],
            "source_url": src_nat["source_url"],
            "download_url": src_nat["download_url"],
            "download_kind": src_nat["download_kind"],
            "mime": src_nat["mime"],
            "orig_width": int(src_nat["orig_width"]),
            "orig_height": int(src_nat["orig_height"]),
            "raw_file_sha256": raw_sha,
            "mirrored": mirrored,
            "stimulus_version": "v2",
        }
        manifest_entries.append(
            {
                **base_meta,
                "entry_id": f"{parent_id}_n768",
                "child_id": f"{parent_id}_n768",
                "task": "natural_768",
                "tier": tier_name,
                "image_side": IMAGE_SIDE_MAIN,
                "resolution": IMAGE_SIDE_MAIN,
                "is_controlled_edit": False,
                "is_derived": False,
                "processed_filename": f"{parent_id}_n768.png",
                "processed_png_relpath": nat_768_rel,
                "relpath": nat_768_rel,
                "png_sha256": nat_768_sha,
                "image_sha256": nat_768_sha,
                "srgb_768_sha256": nat_768_sha,
                "rgb_sha256": nat_768_rgb_sha,
                "edit_meta": None,
                "oracles": nat_768_oracle,
                "preprocessor_checks": {
                    "qwen38_27b": nat_768_proc["qwen38_27b"],
                    "gemma4_12b": nat_768_proc["gemma4_12b"],
                },
                "joint_comparable": nat_768_proc["joint_comparable"],
            }
        )
        manifest_entries.append(
            {
                **base_meta,
                "entry_id": f"{parent_id}_c768",
                "child_id": f"{parent_id}_c768",
                "task": "controlled_768",
                "tier": tier_name,
                "image_side": IMAGE_SIDE_MAIN,
                "resolution": IMAGE_SIDE_MAIN,
                "is_controlled_edit": True,
                "is_derived": True,
                "processed_filename": f"{parent_id}_c768.png",
                "processed_png_relpath": ctrl_768_rel,
                "relpath": ctrl_768_rel,
                "png_sha256": ctrl_768_sha,
                "image_sha256": ctrl_768_sha,
                "srgb_768_sha256": ctrl_768_sha,
                "rgb_sha256": ctrl_768_rgb_sha,
                "edit_meta": ctrl_meta,
                "oracles": ctrl_768_oracle_rt,
                "preprocessor_checks": {
                    "qwen38_27b": ctrl_768_proc["qwen38_27b"],
                    "gemma4_12b": ctrl_768_proc["gemma4_12b"],
                },
                "joint_comparable": ctrl_768_proc["joint_comparable"],
            }
        )

        if split_name == "dev":
            nat_448 = crop_sq.resize((IMAGE_SIDE_DEV_SMALL, IMAGE_SIDE_DEV_SMALL), Image.Resampling.BICUBIC)
            nat_448.info.pop("icc_profile", None)
            nat_448_rel = f"natural_448/{parent_id}_n448.png"
            nat_448_path = cache_root / nat_448_rel
            nat_448_sha = _save_lossless_png(nat_448, nat_448_path)
            if parent_id in src_nat448_by_pid and nat_448_sha == src_nat448_by_pid[parent_id]["png_sha256"]:
                nat448_png_matches_v1 += 1
            if nat_448_sha in used_srgb448_sha_all or nat_448_sha in used_png_sha:
                raise RuntimeError(f"Duplicate 448 PNG sha256 for {nat_448_rel}")
            used_png_sha.add(nat_448_sha)
            used_srgb448_sha_all.add(nat_448_sha)
            with Image.open(nat_448_path) as im_chk:
                nat_448_arr = np.asarray(im_chk.convert("RGB"), dtype=np.uint8)
            nat_448_rgb_sha = _sha256_bytes(nat_448_arr.tobytes())
            dev_rgb_hashes["natural_448"][f"{parent_id}_n448"] = nat_448_rgb_sha
            nat_448_oracle = preflight.quadrant_pixel_features(nat_448_arr)
            nat_448_proc = _verify_image_with_processors(nat_448_path, nat_448_oracle, qwen_ip, gemma_ip)
            manifest_entries.append(
                {
                    **base_meta,
                    "entry_id": f"{parent_id}_n448",
                    "child_id": f"{parent_id}_n448",
                    "task": "natural_448",
                    "tier": tier_name,
                    "image_side": IMAGE_SIDE_DEV_SMALL,
                    "resolution": IMAGE_SIDE_DEV_SMALL,
                    "is_controlled_edit": False,
                    "is_derived": True,
                    "processed_filename": f"{parent_id}_n448.png",
                    "processed_png_relpath": nat_448_rel,
                    "relpath": nat_448_rel,
                    "png_sha256": nat_448_sha,
                    "image_sha256": nat_448_sha,
                    "srgb_448_sha256": nat_448_sha,
                    "rgb_sha256": nat_448_rgb_sha,
                    "edit_meta": None,
                    "oracles": nat_448_oracle,
                    "vs_768_flips": {
                        f: (nat_448_oracle[f]["argmax"] != nat_768_oracle[f]["argmax"]) for f in FEATURES
                    },
                    "vs_768_any_flip": any(
                        nat_448_oracle[f]["argmax"] != nat_768_oracle[f]["argmax"] for f in FEATURES
                    ),
                    "preprocessor_checks": {
                        "qwen38_27b": nat_448_proc["qwen38_27b"],
                        "gemma4_12b": nat_448_proc["gemma4_12b"],
                    },
                    "joint_comparable": nat_448_proc["joint_comparable"],
                }
            )

            ctrl_448 = ctrl_768.resize((IMAGE_SIDE_DEV_SMALL, IMAGE_SIDE_DEV_SMALL), Image.Resampling.BICUBIC)
            ctrl_448.info.pop("icc_profile", None)
            ctrl_448_rel = f"controlled_448/{parent_id}_c448.png"
            ctrl_448_path = cache_root / ctrl_448_rel
            ctrl_448_sha = _save_lossless_png(ctrl_448, ctrl_448_path)
            if ctrl_448_sha in used_srgb448_sha_all or ctrl_448_sha in used_png_sha:
                raise RuntimeError(f"Duplicate 448 PNG sha256 for {ctrl_448_rel}")
            used_png_sha.add(ctrl_448_sha)
            used_srgb448_sha_all.add(ctrl_448_sha)
            with Image.open(ctrl_448_path) as im_chk:
                ctrl_448_arr = np.asarray(im_chk.convert("RGB"), dtype=np.uint8)
            ctrl_448_rgb_sha = _sha256_bytes(ctrl_448_arr.tobytes())
            dev_rgb_hashes["controlled_448"][f"{parent_id}_c448"] = ctrl_448_rgb_sha
            ctrl_448_oracle = preflight.quadrant_pixel_features(ctrl_448_arr)
            ctrl_448_proc = _verify_image_with_processors(ctrl_448_path, ctrl_448_oracle, qwen_ip, gemma_ip)
            manifest_entries.append(
                {
                    **base_meta,
                    "entry_id": f"{parent_id}_c448",
                    "child_id": f"{parent_id}_c448",
                    "task": "controlled_448",
                    "tier": tier_name,
                    "image_side": IMAGE_SIDE_DEV_SMALL,
                    "resolution": IMAGE_SIDE_DEV_SMALL,
                    "is_controlled_edit": True,
                    "is_derived": True,
                    "processed_filename": f"{parent_id}_c448.png",
                    "processed_png_relpath": ctrl_448_rel,
                    "relpath": ctrl_448_rel,
                    "png_sha256": ctrl_448_sha,
                    "image_sha256": ctrl_448_sha,
                    "srgb_448_sha256": ctrl_448_sha,
                    "rgb_sha256": ctrl_448_rgb_sha,
                    "edit_meta": {
                        "derived_from": ctrl_768_rel,
                        "tier": tier_name,
                        "assigned_permutation": dict(assigned_perm),
                        "stimulus_version": "v2",
                    },
                    "oracles": ctrl_448_oracle,
                    "vs_768_flips": {
                        f: (ctrl_448_oracle[f]["argmax"] != ctrl_768_oracle_rt[f]["argmax"]) for f in FEATURES
                    },
                    "vs_768_any_flip": any(
                        ctrl_448_oracle[f]["argmax"] != ctrl_768_oracle_rt[f]["argmax"] for f in FEATURES
                    ),
                    "preprocessor_checks": {
                        "qwen38_27b": ctrl_448_proc["qwen38_27b"],
                        "gemma4_12b": ctrl_448_proc["gemma4_12b"],
                    },
                    "joint_comparable": ctrl_448_proc["joint_comparable"],
                }
            )

        if (idx + 1) % 32 == 0 or (idx + 1) == len(src_nat768):
            print(f"[build-v2] {idx + 1}/{len(src_nat768)} parents built & verified", flush=True)

    # Disjointness audit vs initial V5 and across splits.
    parent_nat768 = [e for e in manifest_entries if e["task"] == "natural_768"]
    init_vecs = bans["vecs"]
    init_norms = bans["norms"]
    max_cos_vs_init = -1.0
    min_mad_vs_init = float("inf")
    worst_vs_init_cos_pair: list[str] = []
    worst_vs_init_mad_pair: list[str] = []
    for e in parent_nat768:
        v = natural_768_vecs[e["parent_id"]]
        n = float(np.linalg.norm(v))
        cos_vals = (init_vecs @ v) / (init_norms * n)
        mad_vals = np.abs(init_vecs - v[None, :]).mean(axis=1)
        ci = int(np.argmax(cos_vals))
        mi = int(np.argmin(mad_vals))
        if float(cos_vals[ci]) > max_cos_vs_init:
            max_cos_vs_init = float(cos_vals[ci])
            worst_vs_init_cos_pair = [e["parent_id"], bans["names"][ci]]
        if float(mad_vals[mi]) < min_mad_vs_init:
            min_mad_vs_init = float(mad_vals[mi])
            worst_vs_init_mad_pair = [e["parent_id"], bans["names"][mi]]
    if max_cos_vs_init > cosine_threshold or min_mad_vs_init < mean_abs_diff_threshold:
        raise RuntimeError(
            f"Near-duplicate vs initial V5 detected: cos={max_cos_vs_init:.4f}, mad={min_mad_vs_init:.2f}"
        )

    def _overlap(field: str) -> int:
        seen: dict[Any, set[str]] = defaultdict(set)
        for e in parent_nat768:
            seen[e[field]].add(e["split"])
        return sum(1 for s in seen.values() if len(s) > 1)

    overlap_vs_initial = {
        "wikimedia_pageid": len({e["wikimedia_pageid"] for e in parent_nat768} & bans["pageids"]),
        "raw_file_sha256": len({e["raw_file_sha256"] for e in parent_nat768} & bans["raw_file_sha256"]),
        "title_stem": len({e["title_stem"] for e in parent_nat768} & bans["title_stems"]),
        "srgb_448_sha256": len(
            {e["png_sha256"] for e in manifest_entries if e["image_side"] == IMAGE_SIDE_DEV_SMALL}
            & bans["srgb_448_sha256"]
        ),
    }
    overlap_cross_split = {
        "parent_id": _overlap("parent_id"),
        "wikimedia_pageid": _overlap("wikimedia_pageid"),
        "raw_file_sha256": _overlap("raw_file_sha256"),
        "title_stem": _overlap("title_stem"),
    }
    if any(v != 0 for v in overlap_vs_initial.values()) or any(v != 0 for v in overlap_cross_split.values()):
        raise RuntimeError(f"Overlap detected: init={overlap_vs_initial}, cross={overlap_cross_split}")

    mat = np.stack([natural_768_vecs[e["parent_id"]] for e in parent_nat768], axis=0)
    norms = np.linalg.norm(mat, axis=1)
    max_cos_cross = -1.0
    min_mad_cross = float("inf")
    max_cos_cross_pair: list[str] = []
    min_mad_cross_pair: list[str] = []
    for i in range(len(parent_nat768) - 1):
        cos_row = (mat[i + 1 :] @ mat[i]) / (norms[i + 1 :] * norms[i])
        mad_row = np.abs(mat[i + 1 :] - mat[i : i + 1]).mean(axis=1)
        ci = int(np.argmax(cos_row))
        mi = int(np.argmin(mad_row))
        if float(cos_row[ci]) > max_cos_cross:
            max_cos_cross = float(cos_row[ci])
            max_cos_cross_pair = [parent_nat768[i]["parent_id"], parent_nat768[i + 1 + ci]["parent_id"]]
        if float(mad_row[mi]) < min_mad_cross:
            min_mad_cross = float(mad_row[mi])
            min_mad_cross_pair = [parent_nat768[i]["parent_id"], parent_nat768[i + 1 + mi]["parent_id"]]

    # Per-split & per-tier audit summaries (same checks as v1).
    splits_audit: dict[str, Any] = {}
    all_ctrl_iters: list[int] = []
    for split_name in SPLIT_PARENT_TARGETS:
        nat_entries = [e for e in manifest_entries if e["split"] == split_name and e["task"] == "natural_768"]
        ctrl_entries = [e for e in manifest_entries if e["split"] == split_name and e["task"] == "controlled_768"]
        all_ctrl_iters.extend(int(e["edit_meta"]["iterations"]) for e in ctrl_entries)
        nat_oracles = [e["oracles"] for e in nat_entries]
        ctrl_oracles = [e["oracles"] for e in ctrl_entries]
        ctrl_contrast = preflight.evaluate_same_image_feature_contrasts(ctrl_oracles)
        nat_contrast = preflight.evaluate_same_image_feature_contrasts(nat_oracles)
        ctrl_dist = _quadrant_distribution(ctrl_oracles)
        expected_q = len(ctrl_entries) // 4
        for feat in FEATURES:
            for q in QUADRANTS:
                if ctrl_dist[feat][q] != expected_q:
                    raise RuntimeError(
                        f"Non-uniform controlled_768 {split_name} {feat} {q}: {ctrl_dist[feat][q]} != {expected_q}"
                    )
        if ctrl_contrast["total_decoupled_pairs"] != 6 * len(ctrl_entries):
            raise RuntimeError(f"Not all 6/6 feature pairs decoupled in {split_name}")
        if ctrl_contrast["best_question_blind_accuracy"] != 0.25:
            raise RuntimeError(f"best_question_blind_accuracy != 0.25 in {split_name}")
        if ctrl_contrast["single_feature_shortcut_pair_accuracy"] != 0.0:
            raise RuntimeError(f"single_feature_shortcut_pair_accuracy != 0.0 in {split_name}")
        ctrl_prior = _evaluate_question_prior_self(ctrl_oracles)
        if ctrl_prior["accuracy"] != 0.25:
            raise RuntimeError(f"question_only_prior != 0.25 in {split_name}")

        tier_summaries: dict[str, Any] = {}
        for tier_name in TIER_NAMES:
            t_entries = [e for e in ctrl_entries if e["margin_tier"] == tier_name]
            t_oracles = [e["oracles"] for e in t_entries]
            t_margins = {
                feat: {
                    "min": min(o[feat]["top1_minus_top2"] for o in t_oracles),
                    "max": max(o[feat]["top1_minus_top2"] for o in t_oracles),
                }
                for feat in FEATURES
            }
            t_clip = [e["edit_meta"]["clip_frac"] for e in t_entries]
            t_psnr = [e["edit_meta"]["psnr_vs_natural_db"] for e in t_entries if e["edit_meta"]["psnr_vs_natural_db"] is not None]
            t_iters = [int(e["edit_meta"]["iterations"]) for e in t_entries]
            tier_summaries[tier_name] = {
                "count": len(t_entries),
                "strata": {s: sum(1 for e in t_entries if e["stratum"] == s) for s in STRATA},
                "quadrant_distribution": _quadrant_distribution(t_oracles),
                "achieved_margin_ranges": t_margins,
                "iterations_mean": sum(t_iters) / len(t_iters),
                "iterations_max": max(t_iters),
                "clip_frac_mean": sum(t_clip) / len(t_clip),
                "clip_frac_max": max(t_clip),
                "psnr_db_mean": (sum(t_psnr) / len(t_psnr)) if t_psnr else None,
            }

        splits_audit[split_name] = {
            "parents": len(nat_entries),
            "strata_parents": {s: sum(1 for e in nat_entries if e["stratum"] == s) for s in STRATA},
            "mirrored_parents": sum(1 for e in nat_entries if e["mirrored"]),
            "natural_768": {
                "quadrant_distribution": _quadrant_distribution(nat_oracles),
                "contrast_audit": nat_contrast,
                "question_only_prior": _evaluate_question_prior_self(nat_oracles),
                "joint_comparable_count": sum(1 for e in nat_entries if e["joint_comparable"]),
            },
            "controlled_768": {
                "quadrant_distribution": ctrl_dist,
                "contrast_audit": ctrl_contrast,
                "question_only_prior": ctrl_prior,
                "joint_comparable_count": sum(1 for e in ctrl_entries if e["joint_comparable"]),
                "tiers": tier_summaries,
            },
        }

    dev_448_vs_768: dict[str, Any] = {}
    for task_448 in ("natural_448", "controlled_448"):
        t_entries = [e for e in manifest_entries if e["split"] == "dev" and e["task"] == task_448]
        n = len(t_entries)
        any_flip_count = sum(1 for e in t_entries if e["vs_768_any_flip"])
        by_feat = {f: sum(1 for e in t_entries if e["vs_768_flips"][f]) for f in FEATURES}
        dev_448_vs_768[task_448] = {
            "images": n,
            "any_feature_flip_count": any_flip_count,
            "any_feature_flip_rate": any_flip_count / n,
            "flips_by_feature": by_feat,
            "flip_rates_by_feature": {f: c / n for f, c in by_feat.items()},
            "ties_448": sum(1 for e in t_entries if any(e["oracles"][f]["tie"] for f in FEATURES)),
            "joint_comparable_count": sum(1 for e in t_entries if e["joint_comparable"]),
        }

    proc_summary: dict[str, Any] = {}
    for task_name in ("natural_768", "controlled_768", "natural_448", "controlled_448"):
        t_entries = [e for e in manifest_entries if e["task"] == task_name]
        n = len(t_entries)
        proc_summary[task_name] = {
            "images": n,
            "joint_comparable_count": sum(1 for e in t_entries if e["joint_comparable"]),
            "excluded_count": sum(1 for e in t_entries if not e["joint_comparable"]),
            "qwen38_27b": {
                "exact_uint8_match_count": sum(1 for e in t_entries if e["preprocessor_checks"]["qwen38_27b"]["exact_uint8_match"]),
                "flip_count": sum(1 for e in t_entries if e["preprocessor_checks"]["qwen38_27b"]["any_flip"]),
                "tie_count": sum(1 for e in t_entries if e["preprocessor_checks"]["qwen38_27b"]["any_tie"]),
                "valid_tokens_set": sorted({e["preprocessor_checks"]["qwen38_27b"]["valid_tokens"] for e in t_entries}),
            },
            "gemma4_12b": {
                "exact_uint8_match_count": sum(1 for e in t_entries if e["preprocessor_checks"]["gemma4_12b"]["exact_uint8_match"]),
                "flip_count": sum(1 for e in t_entries if e["preprocessor_checks"]["gemma4_12b"]["any_flip"]),
                "tie_count": sum(1 for e in t_entries if e["preprocessor_checks"]["gemma4_12b"]["any_tie"]),
                "valid_tokens_set": sorted({e["preprocessor_checks"]["gemma4_12b"]["valid_tokens"] for e in t_entries}),
                "padding_tokens_set": sorted({e["preprocessor_checks"]["gemma4_12b"]["padding_tokens"] for e in t_entries}),
            },
        }

    dev_rgb_merkle = {t: canonical_rgb_merkle_sha256(d) for t, d in dev_rgb_hashes.items()}
    tarballs = {} if skip_tarballs else _build_tarballs(cache_root, manifest_entries)
    license_counts = Counter(e["license"] for e in parent_nat768)

    def _serialize_cfg(c: dict[str, Any]) -> dict[str, Any]:
        return {
            "dataset_id": c["dataset_id"],
            "window_power": c["window_power"],
            "detail_carrier": c["detail_carrier"],
            "detail_weights": list(c["detail_weights"]),
            "blur_radii_by_tier": {k: list(v) for k, v in c["blur_radii_by_tier"].items()},
            "fallback_margin_fracs": list(c["fallback_margin_fracs"]),
            "max_iters": c["max_iters"],
            "det_amp_cap": c["det_amp_cap"],
            "con_wave_cap": c["con_wave_cap"],
            "con_damp_cap": c["con_damp_cap"],
            "red_s_cap": c["red_s_cap"],
            "bri_d_cap": c["bri_d_cap"],
            "margin_tiers": {t: {f: list(b) for f, b in fm.items()} for t, fm in c["margin_tiers"].items()},
        }

    manifest = {
        "schema_version": 1,
        "dataset_id": DATASET_ID_V2,
        "stimulus_version": "v2",
        "source_v1_manifest_sha256": src_manifest_sha,
        "seed": seed,
        "image_side_main": IMAGE_SIDE_MAIN,
        "image_side_dev_small": IMAGE_SIDE_DEV_SMALL,
        "cache_root": str(cache_root),
        "excluded_initial_manifest_sha256": _sha256_file(initial_manifest),
        "excluded_initial_parents": bans["count_parents"],
        "excluded_initial_images": bans["count_entries"],
        "pinned_processors": {
            "qwen38_27b": {"repo": QWEN_REPO, "revision": QWEN_REVISION},
            "gemma4_12b": {"repo": GEMMA_REPO, "revision": GEMMA_REVISION},
        },
        "near_duplicate_thresholds": {
            "vector_size": [16, 16, 3],
            "cosine_sim_max": cosine_threshold,
            "mean_abs_rgb_diff_min": mean_abs_diff_threshold,
        },
        "stimulus_config": _serialize_cfg(cfg_v2),
        "margin_tiers": {t: {f: list(b) for f, b in fm.items()} for t, fm in MARGIN_TIERS_V2.items()},
        "split_targets": SPLIT_PARENT_TARGETS,
        "split_tier_stratum_targets": SPLIT_TIER_STRATUM_TARGETS,
        "dev_rgb_merkle_sha256": dev_rgb_merkle,
        "total_parents": len(parent_nat768),
        "total_entries": len(manifest_entries),
        "license_counts_parents": dict(license_counts),
        "entries": manifest_entries,
    }
    _write_json_lf(manifest_out, manifest)
    manifest_sha = _sha256_file(manifest_out)

    audit = {
        "dataset_id": DATASET_ID_V2,
        "stimulus_version": "v2",
        "source_v1_manifest_path": _repo_relative_posix(source_manifest),
        "source_v1_manifest_sha256": src_manifest_sha,
        "seed": seed,
        "manifest_path": _repo_relative_posix(manifest_out),
        "manifest_sha256": manifest_sha,
        "tuning_basis": (
            "Section 16.4 stimulus revision motivated strictly by v5c_r1 dev failures "
            "(gemma4_12b detail=0.250000, brightness=0.351562; qwen38_27b detail=0.218750, brightness=0.335938); "
            "v5_eval uninspected for tuning."
        ),
        "v1_vs_v2_parameters": {
            "v1": _serialize_cfg(cfg_v1),
            "v2": _serialize_cfg(cfg_v2),
        },
        "v1_natural_reuse_check": {
            "natural_768_png_matches_v1": nat768_png_matches_v1,
            "natural_768_total": 416,
            "dev_natural_448_png_matches_v1": nat448_png_matches_v1,
            "dev_natural_448_total": 128,
        },
        "convergence_stats": {
            "total_parents": len(parent_nat768),
            "converged_count": converged_count,
            "failed_count": len(parent_nat768) - converged_count,
            "attempt_histogram": {str(k): int(v) for k, v in sorted(attempt_hist.items())},
            "iterations_mean": sum(all_ctrl_iters) / len(all_ctrl_iters),
            "iterations_max": max(all_ctrl_iters),
        },
        "dev_rgb_merkle_sha256": dev_rgb_merkle,
        "total_parents": len(parent_nat768),
        "total_entries": len(manifest_entries),
        "unique_png_sha256": len(used_png_sha),
        "license_counts_parents": dict(license_counts),
        "disjointness_audit": {
            "excluded_initial_parents": bans["count_parents"],
            "excluded_initial_images": bans["count_entries"],
            "overlap_vs_initial_v5": overlap_vs_initial,
            "overlap_cross_split": overlap_cross_split,
            "max_cosine_vs_initial_v5": max_cos_vs_init,
            "max_cosine_vs_initial_v5_pair": worst_vs_init_cos_pair,
            "min_mad_vs_initial_v5": min_mad_vs_init,
            "min_mad_vs_initial_v5_pair": worst_vs_init_mad_pair,
            "max_cosine_cross_new_parents": max_cos_cross,
            "max_cosine_cross_new_parents_pair": max_cos_cross_pair,
            "min_mad_cross_new_parents": min_mad_cross,
            "min_mad_cross_new_parents_pair": min_mad_cross_pair,
        },
        "splits": splits_audit,
        "dev_448_vs_768_flips": dev_448_vs_768,
        "preprocessor_verification": proc_summary,
        "tarballs": tarballs,
        "gate_verdict_allowed": False,
    }
    _write_json_lf(audit_out, audit)
    return audit


class _UnionFind:
    """Path-compressed disjoint-set structure for pre-split cluster construction."""

    def __init__(self, items: list[str] | tuple[str, ...] = ()) -> None:
        self._parent: dict[str, str] = {}
        for item in items:
            self._parent[item] = item

    def add(self, item: str) -> None:
        if item not in self._parent:
            self._parent[item] = item

    def find(self, item: str) -> str:
        self.add(item)
        root = item
        while self._parent[root] != root:
            root = self._parent[root]
        while self._parent[item] != root:
            nxt = self._parent[item]
            self._parent[item] = root
            item = nxt
        return root

    def union(self, a: str, b: str) -> None:
        ra = self.find(a)
        rb = self.find(b)
        if ra == rb:
            return
        if ra < rb:
            self._parent[rb] = ra
        else:
            self._parent[ra] = rb


_COMMONS_FILE_EXT_RE = re.compile(r"\.(?:jpe?g|png|tiff?|webp|gif)$", re.IGNORECASE)
_COMMONS_FILE_PREFIX_RE = re.compile(r"^:?(?:file|image|media)\s*:\s*", re.IGNORECASE)
_DERIVATIVE_TEMPLATES = frozenset(
    {
        "cropped",
        "cropped version",
        "extracted",
        "extracted from",
        "image extracted",
        "derived from",
        "retouched",
        "retouched picture",
        "superseded",
        "superseded by",
        "other version",
        "other versions",
        "vector version available",
        "vva",
    }
)
_OTHER_VERSIONS_PARAM_RE = re.compile(
    r"\|\s*other[\s_]+versions?(?:\s*\d+)?\s*=",
    re.IGNORECASE,
)
_OTHER_VERSIONS_SECTION_RE = re.compile(
    r"==\s*other\s+versions?\s*==(.*?)(?=\n==[^=]|\Z)",
    re.IGNORECASE | re.DOTALL,
)
_FILE_REF_RE = re.compile(
    r"(?:File|Image)\s*:\s*([^|\]{}<>\n\r#]+?\.(?:jpe?g|png|tiff?|webp|gif))",
    re.IGNORECASE,
)
_BARE_IMAGE_FILE_RE = re.compile(
    r"(?<![A-Za-z0-9_./:-])([^\s|\[\]{}<>=\n\r#:][^\[\]{}<>|=\n\r#]{1,220}?\.(?:jpe?g|png|tiff?|webp|gif))(?![A-Za-z0-9])",
    re.IGNORECASE,
)
_ACCESSION_PARAM_RE = re.compile(
    r"\|\s*(?:accession[\s_]*number|inventory[\s_]*number|inv[\s_]*no\.?|object[\s_]*number|object[\s_]*id|catalog(?:ue)?[\s_]*number)\s*=\s*([^\n|}]*)",
    re.IGNORECASE,
)
_ARTWORK_TITLE_PARAM_RE = re.compile(
    r"\|\s*title\s*=\s*([^\n|}]*(?:\{\{[^}]*\}\}[^\n|}]*)*)",
    re.IGNORECASE,
)
_WIKIDATA_PARAM_RE = re.compile(r"\|\s*wikidata\s*=\s*(Q\d+)\b", re.IGNORECASE)
_MAPPED_JSON_RE = re.compile(r"<metadata_mapped_json>\s*(\{.*?\})\s*</metadata_mapped_json>", re.DOTALL)
_MET_ACC_RE = re.compile(
    r"\bMET\s+(?:ap|es|eg|dt|dp|aps|dr|sc|ep|lc|tr|mm|sf|tp|wa|is)?\s*(\d{2,4}\.\d+(?:\.\d+[a-zA-Z0-9–—-]*)?(?:[a-zA-Z](?:\s*[–—-]\s*[a-zA-Z])?)?)\b",
    re.IGNORECASE,
)
_MET_CAT_RE = re.compile(
    r"\bMET\s+(DT|DP|ES|EG|APS|AP|DPB|LC|SC|TR|DR|MM|SF|EP|TP|WA|IS)\s*-?\s*(\d{2,7}[a-z]?)\b",
    re.IGNORECASE,
)
_GENERIC_ACC_RE = re.compile(
    r"\b(\d{2,4}\.\d{1,5}\.\d{1,5}(?:[a-z](?:\s*[–—-]\s*[a-z])?|\.\d+[a-z]?)?)\b",
    re.IGNORECASE,
)
_ISO_DOT_DATE_RE = re.compile(r"^(?:19|20)\d{2}\.(?:0[1-9]|1[0-2])\.(?:0[1-9]|[12]\d|3[01])$")
_MUSEUM_URL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("met_url", re.compile(r"metmuseum\.org/art/collection/search/(\d+)", re.IGNORECASE)),
    ("cma_url", re.compile(r"clevelandart\.org/art/(\d+)", re.IGNORECASE)),
    ("aic_url", re.compile(r"artic\.edu/artworks/(\d+)", re.IGNORECASE)),
    ("mfa_url", re.compile(r"collections\.mfa\.org/objects/(\d+)", re.IGNORECASE)),
    ("nga_url", re.compile(r"nga\.gov/collection/art-object-page\.(\d+)", re.IGNORECASE)),
    ("rijks_url", re.compile(r"rijksmuseum\.nl/[^/\s]+/collection/([A-Z]{2}-[A-Z0-9-]+)", re.IGNORECASE)),
    ("getty_url", re.compile(r"getty\.edu/art/collection/object/([A-Za-z0-9-]+)", re.IGNORECASE)),
)
_MUSEUM_TEMPLATES = frozenset({"artwork", "object", "art photo", "book", "painting", "photograph of artwork"})
_MUSEUM_INDICATOR_RE = re.compile(
    r"(artworks with known accession number|metropolitan museum|museum of art|donated to wikimedia commons as part of a project|period room|\bmet\s+(?:dt|dp|es|eg|aps|ap|\d{2}\.))",
    re.IGNORECASE,
)
_GENERIC_OBJECT_NAMES = frozenset(
    {
        "untitled",
        "no title",
        "unknown",
        "object",
        "artwork",
        "painting",
        "drawing",
        "photograph",
        "interior",
        "portrait",
        "landscape",
        "bowl",
        "vase",
        "plate",
        "chair",
        "table",
        "fragment",
        "figure",
        "relief",
        "statue",
        "coin",
        "bottle",
        "cup",
        "jar",
        "box",
        "lamp",
        "ring",
        "panel",
        "tile",
    }
)
_SERIES_MONTH_YEAR_RE = re.compile(
    r"\b(?:january|february|march|april|may|june|july|august|september|october|november|december|"
    r"jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec)\s+(?:1[89]\d{2}|20\d{2})\b",
    re.IGNORECASE,
)
_SERIES_MET_TAIL_RE = re.compile(
    r"\bmet\s+(?:(?:dt|dp|es|eg|aps|ap|dpb|lc|sc|tr|dr|mm|sf|ep|tp|wa|is)\s*-?\s*\d|\d{2,4}\.\d+).*$",
    re.IGNORECASE,
)
_SERIES_DERIV_SUFFIX_RE = re.compile(
    r"\b(?:cropped|crop|extracted|extract|retouched|edited|edit|modified|enhanced|restored|adjusted|"
    r"rotated|resized|scaled|detail|close[\s_-]?up|closeup|zoomed|zoom|hdr|raw|copy|dup|duplicate|"
    r"version|ver|view|shot|angle|perspective|part|pt|section|sec|fig|figure|plate|pl|img|dsc|dscf|dscn|"
    r"pxl|sam|mg|dji|gopr|cimg|photo|pic|image|file|no|nr|num|number)\b",
    re.IGNORECASE,
)
_SERIES_DIR_VIEW_RE = re.compile(
    r"\b(?:north|south|east|west|northeast|northwest|southeast|southwest|front|back|rear|left|right|side)\s+"
    r"(?:view|shot|angle|perspective|facade)\b",
    re.IGNORECASE,
)
_SERIES_CATALOG_TOKEN_RE = re.compile(r"\b(?:[a-z]{1,4}\d{2,}[a-z0-9]*|v\d+)\b", re.IGNORECASE)
_SERIES_LEADING_ARTICLE_RE = re.compile(r"^(?:the|a|an)\s+", re.IGNORECASE)
_LANG_WRAPPER_RE = re.compile(r"^\{\{\s*[a-z]{2,3}(?:-[a-z0-9]+)?\s*\|\s*(?:1\s*=\s*)?(.*)\s*\}\}$", re.IGNORECASE | re.DOTALL)


def normalize_commons_filename(name: str) -> str:
    """Canonicalize a Wikimedia Commons File: title for link matching."""
    if not isinstance(name, str):
        return ""
    s = urllib.parse.unquote(name).strip()
    s = s.replace("\u200e", "").replace("\u200f", "").replace("\ufeff", "")
    s = s.strip("[]{}<>\"'` ")
    s = s.split("|", 1)[0].split("#", 1)[0].strip()
    s = _COMMONS_FILE_PREFIX_RE.sub("", s)
    s = s.replace("_", " ")
    s = re.sub(r"\s+", " ", s).strip(" ,;:.-–—\"'`")
    if not s or not _COMMONS_FILE_EXT_RE.search(s):
        return ""
    return s.lower()


def _iter_wiki_templates(text: str):
    """Yield (normalized_template_name, raw_inner_body) for balanced {{...}} templates."""
    stack: list[int] = []
    i = 0
    n = len(text)
    while i < n - 1:
        pair = text[i : i + 2]
        if pair == "{{":
            stack.append(i)
            i += 2
            continue
        if pair == "}}" and stack:
            start = stack.pop()
            inner = text[start + 2 : i]
            pipe_idx = inner.find("|")
            raw_name = inner if pipe_idx < 0 else inner[:pipe_idx]
            body = "" if pipe_idx < 0 else inner[pipe_idx + 1 :]
            tmpl_name = re.sub(r"\s+", " ", raw_name.replace("_", " ")).strip().lower()
            if tmpl_name.startswith("template:"):
                tmpl_name = tmpl_name[len("template:") :].strip()
            yield tmpl_name, body
            i += 2
            continue
        i += 1


def _split_top_level_pipes(body: str) -> list[str]:
    parts: list[str] = []
    buf: list[str] = []
    brace_depth = 0
    bracket_depth = 0
    i = 0
    n = len(body)
    while i < n:
        two = body[i : i + 2]
        if two == "{{":
            brace_depth += 1
            buf.append(two)
            i += 2
            continue
        if two == "}}" and brace_depth > 0:
            brace_depth -= 1
            buf.append(two)
            i += 2
            continue
        if two == "[[":
            bracket_depth += 1
            buf.append(two)
            i += 2
            continue
        if two == "]]" and bracket_depth > 0:
            bracket_depth -= 1
            buf.append(two)
            i += 2
            continue
        ch = body[i]
        if ch == "|" and brace_depth == 0 and bracket_depth == 0:
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
        i += 1
    parts.append("".join(buf))
    return parts


def _extract_other_versions_values(wikitext: str) -> list[str]:
    values: list[str] = []
    if not wikitext:
        return values
    # Scan top-level templates (Information, Artwork, Photograph, etc.) for |other versions=.
    for _, body in _iter_wiki_templates(wikitext):
        for seg in _split_top_level_pipes(body):
            eq_idx = seg.find("=")
            if eq_idx < 0:
                continue
            key = seg[:eq_idx].strip().lower().replace("_", " ")
            key = re.sub(r"\s+", " ", key)
            if re.fullmatch(r"other versions?(?: \d+)?", key):
                val = seg[eq_idx + 1 :].strip()
                if val:
                    values.append(val)
    for m in _OTHER_VERSIONS_SECTION_RE.finditer(wikitext):
        sec = m.group(1).strip()
        if sec:
            values.append(sec)
    return values


def _extract_files_from_snippet(snippet: str) -> set[str]:
    out: set[str] = set()
    if not snippet:
        return out
    for m in _FILE_REF_RE.finditer(snippet):
        norm = normalize_commons_filename(m.group(1))
        if norm:
            out.add(norm)
    for tmpl_name, body in _iter_wiki_templates(snippet):
        if tmpl_name in _DERIVATIVE_TEMPLATES or tmpl_name in {"f", "filepath", "file"}:
            for seg in _split_top_level_pipes(body):
                val = seg.split("=", 1)[1].strip() if "=" in seg and re.match(r"^[a-z0-9_\s-]{1,24}=", seg.strip(), re.I) else seg.strip()
                norm = normalize_commons_filename(val)
                if norm:
                    out.add(norm)
    for m in _BARE_IMAGE_FILE_RE.finditer(snippet):
        norm = normalize_commons_filename(m.group(1))
        if norm:
            out.add(norm)
    return out


def extract_commons_linked_files(wikitext: str, *, self_title: str = "") -> set[str]:
    """Extract normalized Wikimedia Commons filenames linked via other-versions/derivative templates."""
    if not wikitext:
        return set()
    self_norm = normalize_commons_filename(self_title) if self_title else ""
    linked: set[str] = set()
    for val in _extract_other_versions_values(wikitext):
        linked.update(_extract_files_from_snippet(val))
    for tmpl_name, body in _iter_wiki_templates(wikitext):
        if tmpl_name in _DERIVATIVE_TEMPLATES:
            for seg in _split_top_level_pipes(body):
                if "=" in seg:
                    k, v = seg.split("=", 1)
                    if re.fullmatch(r"\s*(?:1|2|3|4|5|6|file|from|image|other|source|parent|orig|original|crop|cropped|extracted|derived|target)\s*", k, re.I):
                        norm = normalize_commons_filename(v)
                        if norm:
                            linked.add(norm)
                    else:
                        linked.update(_extract_files_from_snippet(v))
                else:
                    norm = normalize_commons_filename(seg)
                    if norm:
                        linked.add(norm)
                    else:
                        linked.update(_extract_files_from_snippet(seg))
    if self_norm:
        linked.discard(self_norm)
    return linked


def _clean_wiki_text(value: str) -> str:
    s = value.strip()
    while True:
        m = _LANG_WRAPPER_RE.match(s)
        if not m:
            break
        s = m.group(1).strip()
    s = _strip_html(s)
    s = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]+)\]\]", r"\1", s)
    s = re.sub(r"\{\{[^{}]*\}\}", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _normalize_accession_token(raw: str) -> set[str]:
    out: set[str] = set()
    s = _clean_wiki_text(raw)
    s = s.replace("–", "-").replace("—", "-").replace("\u2212", "-")
    s = re.sub(r"\s+", " ", s).strip(" ,;:.")
    if not s or len(s) < 3:
        return out
    low = s.lower()
    if low in {"n/a", "none", "unknown", "null", "no", "not known", "unnumbered"}:
        return out
    if _ISO_DOT_DATE_RE.match(low):
        return out
    compact = re.sub(r"\s*-\s*", "-", low)
    compact = re.sub(r"\s+", " ", compact)
    out.add(f"acc:{compact}")
    # Also attach parent accession stem when trailing sub-part letters exist (e.g. 08.201.1b -> 08.201.1, 06.1335.1a-d -> 06.1335.1).
    m_base = re.match(r"^(\d{2,4}\.\d+\.\d+)(?:[a-z](?:-[a-z])?|\.\d+[a-z]?)$", compact)
    if m_base:
        out.add(f"acc_base:{m_base.group(1)}")
    return out


def extract_museum_accession_ids(
    title: str,
    wikitext: str = "",
    extmetadata: dict[str, str] | None = None,
) -> set[str]:
    """Extract canonical museum accession, inventory, catalog, URL, and artwork Wikidata IDs."""
    em = extmetadata or {}
    ids: set[str] = set()

    if em.get("AccessionNumber"):
        ids.update(_normalize_accession_token(str(em["AccessionNumber"])))

    if wikitext:
        for m in _ACCESSION_PARAM_RE.finditer(wikitext):
            val = m.group(1).strip()
            if val:
                ids.update(_normalize_accession_token(val))
        for m in _MAPPED_JSON_RE.finditer(wikitext):
            try:
                mapped = json.loads(m.group(1))
            except json.JSONDecodeError:
                continue
            if isinstance(mapped, dict):
                for key in ("accession number", "accession_number", "inventory number", "object number"):
                    v = mapped.get(key)
                    if isinstance(v, str) and v.strip():
                        ids.update(_normalize_accession_token(v))
        for prefix, pat in _MUSEUM_URL_PATTERNS:
            for m in pat.finditer(wikitext):
                ids.add(f"{prefix}:{m.group(1).lower()}")
        for tmpl_name, body in _iter_wiki_templates(wikitext):
            if tmpl_name in _MUSEUM_TEMPLATES:
                mw = _WIKIDATA_PARAM_RE.search("|" + body)
                if mw:
                    ids.add(f"wikidata:{mw.group(1).lower()}")

    for text in (title, str(em.get("ImageDescription", "")), str(em.get("Credit", ""))):
        if not text:
            continue
        for m in _MET_ACC_RE.finditer(text):
            ids.update(_normalize_accession_token(m.group(1)))
        for m in _MET_CAT_RE.finditer(text):
            ids.add(f"met_cat:{m.group(1).lower()}{m.group(2).lower()}")
        for m in _GENERIC_ACC_RE.finditer(text):
            cand = m.group(1)
            if not _ISO_DOT_DATE_RE.match(cand):
                ids.update(_normalize_accession_token(cand))
    return ids


def _is_museum_artwork_record(title: str, wikitext: str, extmetadata: dict[str, str], acc_ids: set[str]) -> bool:
    if acc_ids:
        return True
    if wikitext:
        for tmpl_name, _ in _iter_wiki_templates(wikitext):
            if tmpl_name in _MUSEUM_TEMPLATES:
                return True
    hay = " ".join(
        [
            title,
            str(extmetadata.get("Categories", "")),
            str(extmetadata.get("Credit", "")),
        ]
    )
    return bool(_MUSEUM_INDICATOR_RE.search(hay))


def extract_museum_object_names(
    title: str,
    wikitext: str = "",
    extmetadata: dict[str, str] | None = None,
) -> set[str]:
    """Extract normalized museum object names only for museum/artwork records."""
    em = extmetadata or {}
    acc_ids = extract_museum_accession_ids(title, wikitext, em)
    if not _is_museum_artwork_record(title, wikitext, em, acc_ids):
        return set()
    raw_names: list[str] = []
    if em.get("ObjectName"):
        raw_names.append(str(em["ObjectName"]))
    if wikitext:
        for tmpl_name, body in _iter_wiki_templates(wikitext):
            if tmpl_name in _MUSEUM_TEMPLATES:
                mt = _ARTWORK_TITLE_PARAM_RE.search("|" + body)
                if mt:
                    raw_names.append(mt.group(1))
    out: set[str] = set()
    for raw in raw_names:
        cleaned = _clean_wiki_text(raw)
        if not cleaned:
            continue
        cleaned = _SERIES_MET_TAIL_RE.sub(" ", cleaned)
        cleaned = re.sub(r"\([^)]*\)", " ", cleaned)
        cleaned = re.sub(r"[^a-z0-9]+", " ", cleaned.lower()).strip()
        cleaned = _SERIES_LEADING_ARTICLE_RE.sub("", cleaned).strip()
        if not cleaned or cleaned in _GENERIC_OBJECT_NAMES:
            continue
        if len(cleaned) >= 8:
            out.add(f"obj:{cleaned}")
    return out


def normalize_series_stem(title: str) -> str:
    """Normalize a venue, period-room, or photo-series title stem for pre-split blocking."""
    stem = re.sub(r"^:?(?:File|Image|Media):", "", str(title), flags=re.IGNORECASE)
    stem = re.sub(r"\.(?:jpe?g|png|tiff?|webp|gif)$", "", stem, flags=re.IGNORECASE)
    stem = urllib.parse.unquote(stem).replace("_", " ")
    stem = _SERIES_MET_TAIL_RE.sub(" ", stem)
    stem_no_paren = re.sub(r"\([^)]*\)|\[[^\]]*\]", " ", stem)
    stem = stem_no_paren if re.search(r"[A-Za-z]{3,}", stem_no_paren) else re.sub(r"[()\[\]]", " ", stem)
    stem = re.sub(r"\b\d{4}[-_/.]\d{1,2}[-_/.]\d{1,2}\b", " ", stem)
    stem = re.sub(r"\b\d{1,2}[-_/.]\d{1,2}[-_/.]\d{4}\b", " ", stem)
    stem = re.sub(r"\b\d{1,2}[:.]\d{2}(?:[:.]\d{2})?\b", " ", stem)
    stem = _SERIES_MONTH_YEAR_RE.sub(" ", stem)
    stem = _SERIES_DIR_VIEW_RE.sub(" ", stem)
    stem = _SERIES_DERIV_SUFFIX_RE.sub(" ", stem)
    stem = _SERIES_CATALOG_TOKEN_RE.sub(" ", stem)
    stem = re.sub(r"\b[0-9a-f]{7,}\b", " ", stem, flags=re.IGNORECASE)
    stem = re.sub(r"\b\d+[a-z]?\b", " ", stem, flags=re.IGNORECASE)
    stem = re.sub(r"[^a-z0-9]+", " ", stem.lower()).strip()
    stem = _SERIES_LEADING_ARTICLE_RE.sub("", stem).strip()
    return stem


_PREFIX_STOPWORDS = frozenset({"the", "a", "an", "of", "in", "at", "on", "and", "from", "with", "near", "to", "for", "by"})
_GENERIC_PREFIX_OPENERS = frozenset({"view", "photo", "looking", "facing", "seen", "small", "large", "old", "new", "modern", "typical", "narrow", "wide"})


def extract_series_prefix(title: str) -> str:
    """Extract a 3-content-word venue/series prefix when long enough to identify a shared site or series."""
    stem = normalize_series_stem(title)
    toks = [t for t in stem.split() if t not in _PREFIX_STOPWORDS]
    if len(toks) < 3 or toks[0] in _GENERIC_PREFIX_OPENERS:
        return ""
    prefix = " ".join(toks[:3])
    return prefix if len(prefix) >= 16 else ""


def extract_dedup_keys(
    title: str,
    wikitext: str = "",
    extmetadata: dict[str, str] | None = None,
) -> dict[str, set[str]]:
    """Extract all non-perceptual pre-split deduplication keys for one Commons file."""
    em = extmetadata or {}
    fn = normalize_commons_filename(title)
    linked = extract_commons_linked_files(wikitext, self_title=title)
    acc = extract_museum_accession_ids(title, wikitext, em)
    obj = extract_museum_object_names(title, wikitext, em)
    series_stem = normalize_series_stem(title)
    basic_stem = normalize_title_stem(title)
    stems = set()
    if len(series_stem) >= 4:
        stems.add(series_stem)
    if len(basic_stem) >= 4:
        stems.add(basic_stem)
    series_prefix = extract_series_prefix(title)
    return {
        "self_filenames": {fn} if fn else set(),
        "linked_filenames": linked,
        "accession_ids": acc,
        "object_names": obj,
        "series_stems": stems,
        "series_prefixes": {series_prefix} if series_prefix else set(),
    }


def _is_unverified_empty_commons_entry(entry: Mapping[str, Any]) -> bool:
    """Return True if a Commons metadata cache entry lacks proof of fetched revisions/extmetadata."""
    if "has_revisions_content" in entry:
        if entry.get("has_revisions_content") is not True:
            return True
    elif entry.get("wikitext") == "":
        return True
    if "has_imageinfo_extmetadata" in entry:
        if entry.get("has_imageinfo_extmetadata") is not True:
            return True
    elif entry.get("extmetadata") == {}:
        return True
    return False


def _validate_complete_commons_metadata(
    pageids: list[int] | set[int],
    meta_map: dict[str, dict[str, Any]],
) -> list[tuple[int, str]]:
    """Return sorted (pageid, reason) errors for any missing, failed, or incomplete Commons metadata entry."""
    bad: list[tuple[int, str]] = []
    for pid in sorted({int(p) for p in pageids if int(p) > 0}):
        entry = meta_map.get(str(pid))
        if not isinstance(entry, dict):
            bad.append((pid, "not_in_cache"))
            continue
        if entry.get("fetch_error"):
            bad.append((pid, f"fetch_error:{entry['fetch_error']}"))
            continue
        if entry.get("missing"):
            bad.append((pid, "missing_page"))
            continue
        if "wikitext" not in entry or not isinstance(entry.get("wikitext"), str):
            bad.append((pid, "missing_wikitext_key"))
            continue
        if "extmetadata" not in entry or not isinstance(entry.get("extmetadata"), dict):
            bad.append((pid, "missing_extmetadata_key"))
            continue
        if _is_unverified_empty_commons_entry(entry):
            bad.append((pid, "unverified_empty_legacy_entry"))
            continue
    return bad


def fetch_commons_metadata(
    pageids: list[int] | set[int],
    cache_path: Path,
    *,
    batch_size: int = 40,
    sleep_sec: float = 0.15,
    api_query_fn=None,
    strict: bool = True,
) -> dict[str, dict[str, Any]]:
    """Fetch and cache Wikimedia Commons wikitext + extmetadata for all pageids.

    When `strict=True`, raises RuntimeError if any requested pageid fails to fetch,
    is missing/omitted, or lacks `revisions`/`imageinfo` metadata.
    """
    query_fn = api_query_fn if api_query_fn is not None else _api_query
    cache: dict[str, Any] = {"schema_version": 2, "pages": {}, "errors": []}
    if cache_path.is_file():
        loaded = json.loads(cache_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict) and isinstance(loaded.get("pages"), dict):
            cache = loaded
            cache.setdefault("errors", [])
    pages_map: dict[str, dict[str, Any]] = cache["pages"]

    def _needs_fetch(pid: int) -> bool:
        entry = pages_map.get(str(pid))
        if not isinstance(entry, dict):
            return True
        if entry.get("fetch_error"):
            return True
        if "wikitext" not in entry or not isinstance(entry.get("wikitext"), str):
            return True
        if "extmetadata" not in entry or not isinstance(entry.get("extmetadata"), dict):
            return True
        if _is_unverified_empty_commons_entry(entry):
            return True
        return False

    wanted = sorted({int(pid) for pid in pageids if int(pid) > 0 and _needs_fetch(int(pid))})
    if not wanted:
        if strict:
            bad = _validate_complete_commons_metadata(pageids, pages_map)
            if bad:
                raise RuntimeError(
                    f"Incomplete Commons metadata cache for {len(bad)} pageids: {bad[:20]}"
                )
        return pages_map

    ext_fields = "AccessionNumber|ObjectName|Artist|Credit|ImageDescription|Categories|DateTimeOriginal"
    errors: list[dict[str, Any]] = list(cache.get("errors", []))
    total_batches = (len(wanted) + batch_size - 1) // batch_size

    def _save() -> None:
        has_unverified = any(
            (not isinstance(v, Mapping)) or _is_unverified_empty_commons_entry(v)
            for v in pages_map.values()
        )
        cache["schema_version"] = 1 if has_unverified else 2
        cache["errors"] = errors
        cache["page_count"] = len(pages_map)
        _write_json_lf(cache_path, cache)

    for b_idx in range(total_batches):
        chunk = wanted[b_idx * batch_size : (b_idx + 1) * batch_size]
        if b_idx > 0 and sleep_sec > 0:
            time.sleep(sleep_sec)
        try:
            data = query_fn(
                {
                    "action": "query",
                    "format": "json",
                    "formatversion": "2",
                    "pageids": "|".join(str(p) for p in chunk),
                    "prop": "revisions|imageinfo",
                    "rvprop": "content",
                    "rvslots": "main",
                    "iiprop": "extmetadata",
                    "iiextmetadatafilter": ext_fields,
                }
            )
            if not isinstance(data, dict) or not isinstance(data.get("query"), dict):
                raise ValueError(f"Malformed Commons API response for batch {b_idx}")
        except Exception as exc:  # noqa: BLE001
            err_msg = repr(exc)
            errors.append({"batch": b_idx, "pageids": chunk, "error": err_msg})
            for pid in chunk:
                pages_map[str(pid)] = {
                    "pageid": pid,
                    "title": "",
                    "missing": False,
                    "fetch_error": err_msg,
                    "has_revisions_content": False,
                    "has_imageinfo_extmetadata": False,
                    "wikitext": "",
                    "extmetadata": {},
                }
            print(f"[warn] commons metadata batch {b_idx + 1}/{total_batches} failed: {exc}", flush=True)
            continue

        returned_pages = data.get("query", {}).get("pages") or []
        seen_in_batch: set[int] = set()
        for page in returned_pages:
            pid = int(page.get("pageid", -1))
            if pid <= 0:
                continue
            seen_in_batch.add(pid)
            missing = bool(page.get("missing", False))
            revs = page.get("revisions") or []
            wikitext = ""
            has_rev_content = False
            if revs and isinstance(revs[0], Mapping):
                slots = revs[0].get("slots")
                slot_main = slots.get("main") if isinstance(slots, Mapping) else {}
                if not isinstance(slot_main, Mapping):
                    slot_main = {}
                if "content" in slot_main and isinstance(slot_main["content"], str):
                    wikitext = slot_main["content"]
                    has_rev_content = True
                elif "*" in slot_main and isinstance(slot_main["*"], str):
                    wikitext = slot_main["*"]
                    has_rev_content = True
                elif "*" in revs[0] and isinstance(revs[0]["*"], str):
                    wikitext = revs[0]["*"]
                    has_rev_content = True
            ii_list = page.get("imageinfo") or []
            has_em_mapping = bool(
                ii_list and isinstance(ii_list[0], Mapping) and isinstance(ii_list[0].get("extmetadata"), Mapping)
            )
            raw_em = ii_list[0]["extmetadata"] if has_em_mapping else {}
            em_clean = {
                k: _strip_html(v.get("value")) if isinstance(v, dict) else _strip_html(v)
                for k, v in raw_em.items()
            }
            rec_out: dict[str, Any] = {
                "pageid": pid,
                "title": str(page.get("title", "")),
                "missing": missing,
                "has_revisions_content": bool(has_rev_content),
                "has_imageinfo_extmetadata": bool(has_em_mapping),
                "wikitext": wikitext,
                "extmetadata": em_clean,
            }
            if missing:
                rec_out["fetch_error"] = "missing_page"
            elif not revs:
                rec_out["fetch_error"] = "missing_revisions"
            elif not has_rev_content:
                rec_out["fetch_error"] = "missing_revisions_content"
            elif not ii_list:
                rec_out["fetch_error"] = "missing_imageinfo"
            elif not has_em_mapping:
                rec_out["fetch_error"] = "missing_imageinfo_extmetadata"
            pages_map[str(pid)] = rec_out
        for pid in chunk:
            if pid not in seen_in_batch:
                pages_map[str(pid)] = {
                    "pageid": pid,
                    "title": "",
                    "missing": True,
                    "fetch_error": "omitted_from_response",
                    "has_revisions_content": False,
                    "has_imageinfo_extmetadata": False,
                    "wikitext": "",
                    "extmetadata": {},
                }
        if (b_idx + 1) % 10 == 0 or (b_idx + 1) == total_batches:
            print(f"[commons-meta] {b_idx + 1}/{total_batches} batches cached (total={len(pages_map)})", flush=True)
            _save()
    _save()
    if strict:
        bad = _validate_complete_commons_metadata(pageids, pages_map)
        if bad:
            raise RuntimeError(
                f"Incomplete Commons metadata after fetch for {len(bad)} pageids: {bad[:20]}"
            )
    return pages_map


_UNKNOWN_ARTISTS = frozenset({"", "unknown", "anonymous", "unknown artist", "anon", "n/a", "none"})


def _normalize_artist_key(raw: str) -> str:
    s = re.sub(r"\s+", " ", _strip_html(raw).lower()).strip(" ,;:.")
    return "" if (not s or s in _UNKNOWN_ARTISTS) else s


def build_dedup_clusters(
    records: list[dict[str, Any]],
    metadata_by_pageid: dict[str, dict[str, Any]] | None = None,
    *,
    adjacent_pageid_gap: int = 0,
) -> dict[str, Any]:
    """Build transitive pre-split deduplication clusters over Commons records.

    Unions nodes sharing any of:
      (a) Commons wikitext other-versions / Cropped / Extracted / Derived-from links
      (b) Museum accession / inventory / catalog / URL / artwork-Wikidata IDs or museum ObjectName
      (c) Normalized venue / period-room / series title stems and 3-content-word prefixes
      (d) Exact wikimedia_pageid, raw_file_sha256, srgb_448_sha256, or srgb_768_sha256
      (e) Optional uploader-batch adjacency: distinct pageids within `adjacent_pageid_gap` sharing the same non-unknown artist
    """
    meta_map = metadata_by_pageid or {}
    uf = _UnionFind()
    node_keys: dict[str, dict[str, set[str]]] = {}
    node_artist_by_pid: dict[int, str] = {}
    key_owners: dict[str, dict[str, list[str]]] = {
        "other_versions": defaultdict(list),
        "museum_accession": defaultdict(list),
        "museum_object_name": defaultdict(list),
        "series_stem": defaultdict(list),
        "series_prefix": defaultdict(list),
        "raw_file_sha256": defaultdict(list),
        "srgb_448_sha256": defaultdict(list),
        "srgb_768_sha256": defaultdict(list),
    }

    for rec in records:
        pid = int(rec.get("wikimedia_pageid", rec.get("pageid", -1)))
        node_id = f"pid:{pid}" if pid > 0 else f"rec:{rec.get('parent_id') or rec.get('title')}"
        uf.add(node_id)
        meta = meta_map.get(str(pid), {}) if pid > 0 else {}
        title = str(rec.get("title") or meta.get("title") or "")
        wikitext = str(meta.get("wikitext") or rec.get("wikitext") or "")
        extmeta = dict(meta.get("extmetadata") or rec.get("extmetadata") or {})
        if pid > 0:
            art = _normalize_artist_key(str(extmeta.get("Artist") or rec.get("artist") or ""))
            if art and pid not in node_artist_by_pid:
                node_artist_by_pid[pid] = art
        keys = extract_dedup_keys(title, wikitext, extmeta)
        acc_all = set(keys["accession_ids"])
        obj_all = set(keys["object_names"])
        ov_all = set(keys["self_filenames"]) | set(keys["linked_filenames"])
        stems_all = set(keys["series_stems"])
        prefixes_all = set(keys["series_prefixes"])
        prev = node_keys.get(node_id)
        if prev is None:
            prev = {
                "other_versions": set(),
                "museum_accession": set(),
                "museum_object_name": set(),
                "series_stem": set(),
                "series_prefix": set(),
                "raw_file_sha256": set(),
                "srgb_448_sha256": set(),
                "srgb_768_sha256": set(),
            }
            node_keys[node_id] = prev
        for k in ov_all:
            prev["other_versions"].add(k)
            key_owners["other_versions"][k].append(node_id)
        for k in acc_all:
            prev["museum_accession"].add(k)
            key_owners["museum_accession"][k].append(node_id)
        for k in obj_all:
            prev["museum_object_name"].add(k)
            key_owners["museum_object_name"][k].append(node_id)
        for k in stems_all:
            prev["series_stem"].add(k)
            key_owners["series_stem"][k].append(node_id)
        for k in prefixes_all:
            prev["series_prefix"].add(k)
            key_owners["series_prefix"][k].append(node_id)
        for sha_field in ("raw_file_sha256", "srgb_448_sha256", "srgb_768_sha256"):
            val = rec.get(sha_field)
            if isinstance(val, str) and val:
                prev[sha_field].add(val)
                key_owners[sha_field][val].append(node_id)

    union_reasons: dict[str, int] = {}
    for reason, owners_map in key_owners.items():
        merged = 0
        for owners in owners_map.values():
            uniq = sorted(set(owners))
            if len(uniq) > 1:
                first = uniq[0]
                for other in uniq[1:]:
                    if uf.find(first) != uf.find(other):
                        uf.union(first, other)
                        merged += 1
        union_reasons[reason] = merged

    if adjacent_pageid_gap > 0:
        adj_merged = 0
        sorted_pids = sorted(node_artist_by_pid)
        for i, p1 in enumerate(sorted_pids):
            a1 = node_artist_by_pid[p1]
            n1 = f"pid:{p1}"
            for j in range(i + 1, len(sorted_pids)):
                p2 = sorted_pids[j]
                if p2 - p1 > adjacent_pageid_gap:
                    break
                if node_artist_by_pid[p2] == a1:
                    n2 = f"pid:{p2}"
                    if uf.find(n1) != uf.find(n2):
                        uf.union(n1, n2)
                        adj_merged += 1
        union_reasons["adjacent_pageid_same_artist"] = adj_merged
    else:
        union_reasons["adjacent_pageid_same_artist"] = 0

    node_to_cluster: dict[str, str] = {}
    clusters: dict[str, list[str]] = defaultdict(list)
    for node_id in sorted(node_keys):
        root = uf.find(node_id)
        node_to_cluster[node_id] = root
        clusters[root].append(node_id)

    # Separate fine-grained component maps for exact per-reason audits.
    ov_uf = _UnionFind(sorted(node_keys))
    for owners in key_owners["other_versions"].values():
        uniq = sorted(set(owners))
        for other in uniq[1:]:
            ov_uf.union(uniq[0], other)
    ov_comp = {nid: ov_uf.find(nid) for nid in node_keys}

    return {
        "node_to_cluster": node_to_cluster,
        "clusters": dict(clusters),
        "node_keys": node_keys,
        "other_versions_component": ov_comp,
        "union_merges_by_reason": union_reasons,
        "multi_member_clusters": {k: v for k, v in clusters.items() if len(v) > 1},
    }


def load_historical_parent_records(
    initial_manifest: Path = DEFAULT_INITIAL_MANIFEST,
    v2_manifest: Path = DEFAULT_V2_MANIFEST_OUT,
) -> dict[str, Any]:
    """Load unique parent metadata records for all 800 historical parents (v5 + v5_colab_v2)."""
    v5_data = json.loads(initial_manifest.read_text(encoding="utf-8"))
    v2_data = json.loads(v2_manifest.read_text(encoding="utf-8"))
    v5_by_pid: dict[int, dict[str, Any]] = {}
    for e in v5_data["entries"]:
        pid = int(e["wikimedia_pageid"])
        if pid not in v5_by_pid:
            v5_by_pid[pid] = {
                "study": "v5_initial",
                "split": str(e["split"]),
                "stratum": str(e["stratum"]),
                "parent_id": str(e["parent_id"]),
                "wikimedia_pageid": pid,
                "title": str(e["title"]),
                "raw_file_sha256": str(e.get("raw_file_sha256", "")),
                "srgb_448_sha256": str(e.get("srgb_448_sha256", "")),
                "srgb_768_sha256": "",
            }
    v2_by_pid: dict[int, dict[str, Any]] = {}
    v2_srgb448_by_pid: dict[int, str] = {}
    for e in v2_data["entries"]:
        if e.get("task") == "natural_448":
            v2_srgb448_by_pid[int(e["wikimedia_pageid"])] = str(e.get("png_sha256", ""))
    for e in v2_data["entries"]:
        if e.get("task") != "natural_768":
            continue
        pid = int(e["wikimedia_pageid"])
        v2_by_pid[pid] = {
            "study": "v5_colab_v2",
            "split": str(e["split"]),
            "stratum": str(e["stratum"]),
            "parent_id": str(e["parent_id"]),
            "wikimedia_pageid": pid,
            "title": str(e["title"]),
            "raw_file_sha256": str(e.get("raw_file_sha256", "")),
            "srgb_448_sha256": v2_srgb448_by_pid.get(pid, ""),
            "srgb_768_sha256": str(e.get("png_sha256", "")),
            "mirrored": bool(e.get("mirrored", False)),
            "relpath": str(e.get("relpath", "")),
        }
    return {
        "v5_records": list(v5_by_pid.values()),
        "v2_records": list(v2_by_pid.values()),
        "v5_pageids": set(v5_by_pid),
        "v2_pageids": set(v2_by_pid),
        "v5_eval_pageids": {p for p, r in v5_by_pid.items() if r["split"] == "v5_eval"},
        "v2_eval_pageids": {p for p, r in v2_by_pid.items() if r["split"] == "v5_eval"},
        "v2_by_pageid": v2_by_pid,
        "all_pageids": set(v5_by_pid) | set(v2_by_pid),
    }


def _check_v3_candidate_cluster_eligibility(
    pageid: int,
    cluster_id: str,
    cluster_roles: dict[str, set[str]],
    *,
    for_v5_eval: bool,
    used_clusters: set[str],
) -> tuple[bool, str]:
    """Enforce pre-split historical-exclusion and single-member-per-cluster rules."""
    if cluster_id in used_clusters:
        return False, "cluster_already_used_in_v3"
    roles = cluster_roles.get(cluster_id, set())
    if for_v5_eval:
        if "hist_v5" in roles or "hist_v2" in roles:
            return False, "eval_linked_to_historical_800"
        return True, "ok"
    if "hist_v5" in roles:
        return False, "linked_to_v5_initial"
    if "hist_v2_eval" in roles:
        return False, "linked_to_v2_eval"
    return True, "ok"


def _compute_cluster_roles(
    node_to_cluster: dict[str, str],
    hist: dict[str, Any],
) -> dict[str, set[str]]:
    roles: dict[str, set[str]] = defaultdict(set)
    for pid in hist["v5_pageids"]:
        nid = f"pid:{pid}"
        if nid in node_to_cluster:
            cid = node_to_cluster[nid]
            roles[cid].add("hist_v5")
            if pid in hist["v5_eval_pageids"]:
                roles[cid].add("hist_v5_eval")
    for pid in hist["v2_pageids"]:
        nid = f"pid:{pid}"
        if nid in node_to_cluster:
            cid = node_to_cluster[nid]
            roles[cid].add("hist_v2")
            if pid in hist["v2_eval_pageids"]:
                roles[cid].add("hist_v2_eval")
            else:
                roles[cid].add("hist_v2_non_eval")
    return roles


def _load_v2_natural_vectors(
    v2_records: list[dict[str, Any]],
    v2_cache_root: Path,
) -> dict[str, Any]:
    import numpy as np
    from PIL import Image

    vecs_all = []
    norms_all = []
    names_all = []
    vecs_eval = []
    norms_eval = []
    names_eval = []
    for rec in sorted(v2_records, key=lambda r: r["parent_id"]):
        png_path = v2_cache_root / rec["relpath"]
        if not png_path.is_file():
            raise FileNotFoundError(f"Missing v2 natural_768 PNG: {png_path}")
        with Image.open(png_path) as im:
            v = _perceptual_vec16(im.convert("RGB"))
        n = float(np.linalg.norm(v))
        if n <= 0.0:
            raise RuntimeError(f"Zero-norm v2 image vector: {png_path}")
        vecs_all.append(v)
        norms_all.append(n)
        names_all.append(f"v2:{rec['parent_id']}")
        if rec["split"] == "v5_eval":
            vecs_eval.append(v)
            norms_eval.append(n)
            names_eval.append(f"v2:{rec['parent_id']}")
    return {
        "all_vecs": np.stack(vecs_all, axis=0),
        "all_norms": np.asarray(norms_all, dtype=np.float64),
        "all_names": names_all,
        "eval_vecs": np.stack(vecs_eval, axis=0),
        "eval_norms": np.asarray(norms_eval, dtype=np.float64),
        "eval_names": names_eval,
    }


def _merge_candidate_ledgers(base_ledger_path: Path, extra_ledger_path: Path | None) -> list[dict[str, Any]]:
    by_pid: dict[int, dict[str, Any]] = {}
    if base_ledger_path.is_file():
        base = json.loads(base_ledger_path.read_text(encoding="utf-8"))
        for c in base.get("candidates", []):
            pid = int(c["pageid"])
            rec = dict(c)
            rec.setdefault("source_ledger", "base_colab_v5")
            by_pid[pid] = rec
    if extra_ledger_path is not None and extra_ledger_path.is_file() and extra_ledger_path.resolve() != base_ledger_path.resolve():
        extra = json.loads(extra_ledger_path.read_text(encoding="utf-8"))
        for c in extra.get("candidates", []):
            pid = int(c["pageid"])
            if pid not in by_pid:
                rec = dict(c)
                rec.setdefault("source_ledger", "v3_fetched")
                by_pid[pid] = rec
    return [by_pid[p] for p in sorted(by_pid)]


def fetch_v3_candidates(
    cache_root: Path = DEFAULT_V3_CACHE_ROOT,
    *,
    base_ledger_path: Path = DEFAULT_CACHE_ROOT / "raw_candidates.json",
    initial_manifest: Path = DEFAULT_INITIAL_MANIFEST,
    initial_processed_dir: Path = DEFAULT_INITIAL_PROCESSED_DIR,
    v2_manifest: Path = DEFAULT_V2_MANIFEST_OUT,
    target_new_per_stratum: int = 160,
    max_per_artist: int = 2,
    iiurlwidth: int = DEFAULT_IIURLWIDTH,
    seed: int = DEFAULT_V3_SEED,
    sleep_sec: float = 0.15,
) -> dict[str, Any]:
    """Fetch fresh CC0/PD candidates into colab_v5_v3/raw strictly excluding all 800 historical parents."""
    bans = load_initial_v5_bans(initial_manifest, initial_processed_dir)
    hist = load_historical_parent_records(initial_manifest, v2_manifest)
    base_candidates = _merge_candidate_ledgers(base_ledger_path, None)

    raw_dir = cache_root / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = cache_root / "raw_candidates.json"

    existing: dict[str, Any] = {}
    if ledger_path.is_file():
        existing = json.loads(ledger_path.read_text(encoding="utf-8"))
    records: list[dict[str, Any]] = list(existing.get("candidates", []))
    rejected: Counter[str] = Counter(existing.get("rejected_counts", {}))
    query_failures: list[dict[str, str]] = list(existing.get("query_failures", []))

    seen_pageids: set[int] = (
        set(hist["all_pageids"])
        | {int(r["pageid"]) for r in base_candidates}
        | {int(r["pageid"]) for r in records}
    )
    seen_sha256: set[str] = (
        set(bans["raw_file_sha256"])
        | {str(r["raw_file_sha256"]) for r in hist["v2_records"] if r.get("raw_file_sha256")}
        | {str(r["raw_file_sha256"]) for r in base_candidates if r.get("raw_file_sha256")}
        | {str(r["raw_file_sha256"]) for r in records if r.get("raw_file_sha256")}
    )
    seen_stems: set[str] = set()
    for t in [r["title"] for r in hist["v5_records"]] + [r["title"] for r in hist["v2_records"]] + [r["title"] for r in base_candidates] + [r["title"] for r in records]:
        for s in (normalize_title_stem(t), normalize_series_stem(t)):
            if s:
                seen_stems.add(s)

    artist_counts: Counter[str] = Counter()
    for r in base_candidates + records:
        an = str(r.get("artist_norm", ""))
        if an:
            artist_counts[f"{r['stratum']}::{an}"] += 1
    stratum_counts: Counter[str] = Counter(r["stratum"] for r in records)

    rng = random.Random(seed)

    def save_ledger() -> None:
        _write_json_lf(
            ledger_path,
            {
                "dataset_id": DATASET_ID_V3,
                "seed": seed,
                "target_new_per_stratum": target_new_per_stratum,
                "max_per_artist": max_per_artist,
                "iiurlwidth": iiurlwidth,
                "stratum_counts": dict(stratum_counts),
                "rejected_counts": dict(rejected),
                "query_failures": query_failures,
                "candidates": records,
            },
        )

    for stratum in STRATA:
        queries = list(SEARCH_QUERIES[stratum])
        rng.shuffle(queries)
        offsets = {q: 0 for q in queries}
        exhausted: set[str] = set()
        pass_idx = 0
        while stratum_counts[stratum] < target_new_per_stratum and len(exhausted) < len(queries) and pass_idx < 12:
            pass_idx += 1
            for query in queries:
                if stratum_counts[stratum] >= target_new_per_stratum:
                    break
                if query in exhausted:
                    continue
                offset = offsets[query]
                try:
                    data = _api_query(
                        {
                            "action": "query",
                            "format": "json",
                            "generator": "search",
                            "gsrsearch": query,
                            "gsrnamespace": "6",
                            "gsrlimit": "30",
                            "gsroffset": str(offset),
                            "prop": "imageinfo",
                            "iiprop": "url|size|mime|extmetadata",
                            "iiurlwidth": str(iiurlwidth),
                            "iiextmetadatafilter": "LicenseShortName|LicenseUrl|Artist|Credit|Categories",
                        }
                    )
                except Exception as exc:  # noqa: BLE001
                    query_failures.append({"stratum": stratum, "query": query, "offset": str(offset), "error": repr(exc)})
                    exhausted.add(query)
                    print(f"[warn] v3 fetch API failed {stratum} {query} offset={offset}: {exc}", flush=True)
                    time.sleep(1.5)
                    continue
                pages = list((data.get("query", {}).get("pages") or {}).values())
                if not pages:
                    exhausted.add(query)
                    continue
                offsets[query] = offset + len(pages)
                if "continue" not in data:
                    exhausted.add(query)
                pages.sort(key=lambda p: int(p.get("pageid", 0)))
                rng.shuffle(pages)

                for page in pages:
                    if stratum_counts[stratum] >= target_new_per_stratum:
                        break
                    pageid = int(page.get("pageid", -1))
                    if pageid <= 0 or pageid in seen_pageids:
                        continue
                    title = str(page.get("title", ""))
                    ii_list = page.get("imageinfo") or []
                    if not ii_list:
                        continue
                    ii = ii_list[0]
                    mime = str(ii.get("mime", "")).lower()
                    if mime not in ALLOWED_MIMES:
                        rejected["non_photo_title"] += 1
                        continue
                    orig_w = int(ii.get("width", 0) or 0)
                    orig_h = int(ii.get("height", 0) or 0)
                    if orig_w < IMAGE_SIDE_MAIN or orig_h < IMAGE_SIDE_MAIN:
                        rejected["too_small"] += 1
                        continue
                    if max(orig_w / orig_h, orig_h / orig_w) > MAX_ASPECT_RATIO:
                        rejected["too_small"] += 1
                        continue
                    em = ii.get("extmetadata") or {}
                    lic_short = _strip_html((em.get("LicenseShortName") or {}).get("value"))
                    if lic_short != "CC0":
                        rejected["license_mismatch"] += 1
                        continue
                    categories = _strip_html((em.get("Categories") or {}).get("value"))
                    if _is_non_photo_metadata(title, categories):
                        rejected["non_photo_title"] += 1
                        continue
                    stem = normalize_title_stem(title)
                    s_stem = normalize_series_stem(title)
                    if not stem or len(stem) < 4 or not s_stem or len(s_stem) < 4:
                        rejected["non_photo_title"] += 1
                        continue
                    if stem in seen_stems or s_stem in seen_stems:
                        rejected["series_stem_dup"] += 1
                        continue
                    artist = _strip_html((em.get("Artist") or {}).get("value"))
                    artist_norm = re.sub(r"\s+", " ", artist.lower()).strip()
                    if artist_norm and artist_counts[f"{stratum}::{artist_norm}"] >= max_per_artist:
                        continue
                    thumb_w = int(ii.get("thumbwidth", 0) or 0)
                    thumb_h = int(ii.get("thumbheight", 0) or 0)
                    thumb_url = ii.get("thumburl")
                    orig_url = ii.get("url")
                    if thumb_url and thumb_w >= IMAGE_SIDE_MAIN and thumb_h >= IMAGE_SIDE_MAIN:
                        dl_url = str(thumb_url)
                        dl_kind = f"thumb_{iiurlwidth}"
                    elif orig_url and max(orig_w, orig_h) <= MAX_ORIG_FALLBACK_SIDE:
                        dl_url = str(orig_url)
                        dl_kind = "original"
                    else:
                        rejected["too_small"] += 1
                        continue
                    ext = ".png" if mime == "image/png" else ".jpg"
                    if dl_kind.startswith("thumb_") and ".jpg" in dl_url.lower().split("?")[0]:
                        ext = ".jpg"
                    raw_path = raw_dir / f"{stratum}_{pageid}{ext}"
                    try:
                        if raw_path.is_file() and raw_path.stat().st_size > 0:
                            raw_bytes = raw_path.read_bytes()
                        else:
                            time.sleep(sleep_sec)
                            raw_bytes = _http_get_bytes(dl_url, timeout=30.0, max_retries=4)
                            raw_path.write_bytes(raw_bytes)
                    except Exception as exc:  # noqa: BLE001
                        rejected["download_error"] += 1
                        print(f"[warn] v3 download failed {pageid}: {exc}", flush=True)
                        continue
                    if len(raw_bytes) < 4096:
                        rejected["download_error"] += 1
                        raw_path.unlink(missing_ok=True)
                        continue
                    raw_sha = _sha256_bytes(raw_bytes)
                    if raw_sha in seen_sha256:
                        rejected["sha_dup"] += 1
                        raw_path.unlink(missing_ok=True)
                        continue
                    rec = {
                        "stratum": stratum,
                        "pageid": pageid,
                        "title": title,
                        "title_stem": stem,
                        "series_stem": s_stem,
                        "license": lic_short,
                        "license_url": _strip_html((em.get("LicenseUrl") or {}).get("value")),
                        "artist": artist,
                        "artist_norm": artist_norm,
                        "credit": _strip_html((em.get("Credit") or {}).get("value")),
                        "mime": mime,
                        "orig_width": orig_w,
                        "orig_height": orig_h,
                        "download_kind": dl_kind,
                        "download_url": dl_url,
                        "source_url": str(ii.get("descriptionurl", f"https://commons.wikimedia.org/?curid={pageid}")),
                        "raw_path": str(raw_path),
                        "raw_file_sha256": raw_sha,
                        "raw_file_bytes": len(raw_bytes),
                        "query": query,
                        "source_ledger": "v3_fetched",
                    }
                    records.append(rec)
                    seen_pageids.add(pageid)
                    seen_sha256.add(raw_sha)
                    seen_stems.add(stem)
                    seen_stems.add(s_stem)
                    if artist_norm:
                        artist_counts[f"{stratum}::{artist_norm}"] += 1
                    stratum_counts[stratum] += 1
                    if stratum_counts[stratum] % 25 == 0 or stratum_counts[stratum] == target_new_per_stratum:
                        print(f"[fetch-v3] {stratum}: {stratum_counts[stratum]}/{target_new_per_stratum}", flush=True)
                        save_ledger()
        print(f"[fetch-v3] finished stratum={stratum}: {stratum_counts[stratum]}/{target_new_per_stratum}", flush=True)
    save_ledger()
    return {
        "dataset_id": DATASET_ID_V3,
        "stratum_counts": dict(stratum_counts),
        "rejected_counts": dict(rejected),
        "query_failures": query_failures,
        "candidates": records,
    }


def build_v3_dataset(
    cache_root: Path = DEFAULT_V3_CACHE_ROOT,
    manifest_out: Path = DEFAULT_V3_MANIFEST_OUT,
    audit_out: Path = DEFAULT_V3_AUDIT_OUT,
    *,
    base_ledger_path: Path = DEFAULT_CACHE_ROOT / "raw_candidates.json",
    extra_ledger_path: Path | None = None,
    initial_manifest: Path = DEFAULT_INITIAL_MANIFEST,
    initial_processed_dir: Path = DEFAULT_INITIAL_PROCESSED_DIR,
    v2_manifest: Path = DEFAULT_V2_MANIFEST_OUT,
    v2_cache_root: Path = DEFAULT_V2_CACHE_ROOT,
    commons_cache_path: Path | None = None,
    dedup_commons_api: bool = True,
    require_complete_commons_meta: bool = True,
    seed: int = DEFAULT_V3_SEED,
    cosine_threshold: float = COSINE_SIM_MAX,
    mean_abs_diff_threshold: float = MEAN_ABS_DIFF_MIN,
    skip_tarballs: bool = False,
) -> dict[str, Any]:
    """Build pre-split deduplicated V5-07 v3 dataset (v2 stimuli) with brand-new v5_eval."""
    import numpy as np
    from PIL import Image, ImageOps

    cache_root.mkdir(parents=True, exist_ok=True)
    if commons_cache_path is None:
        commons_cache_path = cache_root / "commons_metadata_cache.json"
    if extra_ledger_path is None:
        cand_extra = cache_root / "raw_candidates.json"
        extra_ledger_path = cand_extra if cand_extra.is_file() else None

    bans = load_initial_v5_bans(initial_manifest, initial_processed_dir)
    hist = load_historical_parent_records(initial_manifest, v2_manifest)
    v2_vecs = _load_v2_natural_vectors(hist["v2_records"], v2_cache_root)
    candidates = _merge_candidate_ledgers(base_ledger_path, extra_ledger_path)
    if not candidates:
        raise FileNotFoundError(f"No candidates found in {base_ledger_path} / {extra_ledger_path}")

    all_pageids = set(hist["all_pageids"]) | {int(c["pageid"]) for c in candidates}
    if dedup_commons_api:
        meta_map = fetch_commons_metadata(
            sorted(all_pageids),
            commons_cache_path,
            strict=require_complete_commons_meta,
        )
    elif commons_cache_path.is_file():
        loaded = json.loads(commons_cache_path.read_text(encoding="utf-8"))
        meta_map = loaded.get("pages", {})
    else:
        meta_map = {}
    commons_meta_bad = _validate_complete_commons_metadata(all_pageids, meta_map)
    if require_complete_commons_meta and commons_meta_bad:
        raise RuntimeError(
            f"Incomplete Commons metadata before deduplication for {len(commons_meta_bad)} pageids: "
            f"{commons_meta_bad[:20]}"
        )

    # Build transitive pre-split deduplication graph over ALL 800 historical parents + ALL candidates.
    graph_records: list[dict[str, Any]] = []
    graph_records.extend(hist["v5_records"])
    graph_records.extend(hist["v2_records"])
    for c in candidates:
        graph_records.append(
            {
                "wikimedia_pageid": int(c["pageid"]),
                "title": str(c["title"]),
                "raw_file_sha256": str(c.get("raw_file_sha256", "")),
                "srgb_448_sha256": "",
                "srgb_768_sha256": "",
            }
        )
    cluster_info = build_dedup_clusters(
        graph_records,
        meta_map,
        adjacent_pageid_gap=DEFAULT_ADJACENT_PAGEID_GAP,
    )
    node_to_cluster = cluster_info["node_to_cluster"]
    node_keys = cluster_info["node_keys"]
    ov_comp = cluster_info["other_versions_component"]
    cluster_roles = _compute_cluster_roles(node_to_cluster, hist)

    # Also build exact SHA ban sets for historical subsets.
    hist_v5_raw_sha = set(bans["raw_file_sha256"])
    hist_v2_eval_raw_sha = {r["raw_file_sha256"] for r in hist["v2_records"] if r["split"] == "v5_eval" and r.get("raw_file_sha256")}
    hist_all_raw_sha = hist_v5_raw_sha | {r["raw_file_sha256"] for r in hist["v2_records"] if r.get("raw_file_sha256")}
    hist_all_srgb448_sha = set(bans["srgb_448_sha256"]) | {r["srgb_448_sha256"] for r in hist["v2_records"] if r.get("srgb_448_sha256")}
    hist_v2_eval_srgb448_sha = {r["srgb_448_sha256"] for r in hist["v2_records"] if r["split"] == "v5_eval" and r.get("srgb_448_sha256")}
    hist_all_srgb768_sha = {r["srgb_768_sha256"] for r in hist["v2_records"] if r.get("srgb_768_sha256")}
    hist_v2_eval_srgb768_sha = {r["srgb_768_sha256"] for r in hist["v2_records"] if r["split"] == "v5_eval" and r.get("srgb_768_sha256")}

    rejected: Counter[str] = Counter()
    rejected_examples: dict[str, list[str]] = defaultdict(list)

    def note_reject(reason: str, detail: str) -> None:
        rejected[reason] += 1
        if len(rejected_examples[reason]) < 12:
            rejected_examples[reason].append(detail)

    used_clusters: set[str] = set()
    used_pageids: set[int] = set()
    used_raw_sha: set[str] = set()
    used_srgb448_sha: set[str] = set()
    used_srgb768_sha: set[str] = set()
    accepted_v3_vecs: list[Any] = []
    accepted_v3_norms: list[Any] = []

    def _try_accept_candidate(cand: dict[str, Any], *, for_v5_eval: bool) -> dict[str, Any] | None:
        pageid = int(cand["pageid"])
        if pageid in used_pageids:
            note_reject("dup_pageid", str(pageid))
            return None
        lic = str(cand.get("license", ""))
        if lic not in ALLOWED_LICENSES:
            note_reject("license_mismatch", f"{pageid}:{lic}")
            return None
        nid = f"pid:{pageid}"
        cid = node_to_cluster[nid]
        ok_cl, cl_reason = _check_v3_candidate_cluster_eligibility(
            pageid, cid, cluster_roles, for_v5_eval=for_v5_eval, used_clusters=used_clusters
        )
        if not ok_cl:
            note_reject(cl_reason, f"{pageid}:{cand.get('title','')[:60]}")
            return None
        raw_path = Path(cand["raw_path"])
        if not raw_path.is_file():
            note_reject("missing_raw_file", f"{pageid}:{raw_path}")
            return None
        raw_sha = _sha256_file(raw_path)
        if raw_sha in used_raw_sha:
            note_reject("dup_raw_sha", str(pageid))
            return None
        if for_v5_eval and raw_sha in hist_all_raw_sha:
            note_reject("eval_hist_raw_sha", str(pageid))
            return None
        if (not for_v5_eval) and (raw_sha in hist_v5_raw_sha or raw_sha in hist_v2_eval_raw_sha):
            note_reject("banned_raw_sha", str(pageid))
            return None

        try:
            crop_sq = load_validated_srgb_rgb(
                raw_path, side=None, min_side=IMAGE_SIDE_MAIN, max_aspect=MAX_ASPECT_RATIO, center_square=True
            )
        except Exception as exc:  # noqa: BLE001
            note_reject("corrupt_icc_or_size", f"{pageid}:{type(exc).__name__}:{exc}")
            return None

        rgb_768 = crop_sq.resize((IMAGE_SIDE_MAIN, IMAGE_SIDE_MAIN), Image.Resampling.BICUBIC)
        rgb_448 = crop_sq.resize((IMAGE_SIDE_DEV_SMALL, IMAGE_SIDE_DEV_SMALL), Image.Resampling.BICUBIC)
        is_color, color_stats = _is_color_photo(rgb_768)
        if not is_color:
            note_reject("grayscale_or_tie", f"{pageid}:color={color_stats}")
            return None

        oracle_768 = preflight.quadrant_pixel_features(np.asarray(rgb_768, dtype=np.uint8))
        oracle_448 = preflight.quadrant_pixel_features(np.asarray(rgb_448, dtype=np.uint8))
        if any(oracle_768[f]["tie"] for f in FEATURES) or any(oracle_448[f]["tie"] for f in FEATURES):
            note_reject("grayscale_or_tie", f"{pageid}:tie")
            return None

        buf768 = io.BytesIO()
        rgb_768.save(buf768, format="PNG", compress_level=6)
        sha768 = _sha256_bytes(buf768.getvalue())
        buf448 = io.BytesIO()
        rgb_448.save(buf448, format="PNG", compress_level=6)
        sha448 = _sha256_bytes(buf448.getvalue())
        if sha768 in used_srgb768_sha or sha448 in used_srgb448_sha:
            note_reject("dup_srgb_sha", str(pageid))
            return None
        if for_v5_eval and (sha768 in hist_all_srgb768_sha or sha448 in hist_all_srgb448_sha):
            note_reject("eval_hist_srgb_sha", str(pageid))
            return None
        if (not for_v5_eval) and (
            sha448 in bans["srgb_448_sha256"]
            or sha448 in hist_v2_eval_srgb448_sha
            or sha768 in hist_v2_eval_srgb768_sha
        ):
            note_reject("banned_srgb_sha", str(pageid))
            return None

        vec448 = _perceptual_vec16(rgb_448)
        norm448 = float(np.linalg.norm(vec448))
        vec768 = _perceptual_vec16(rgb_768)
        norm768 = float(np.linalg.norm(vec768))
        rgb_768_mir = ImageOps.mirror(rgb_768)
        vec768_m = _perceptual_vec16(rgb_768_mir)
        norm768_m = float(np.linalg.norm(vec768_m))
        if norm448 <= 0.0 or norm768 <= 0.0 or norm768_m <= 0.0:
            note_reject("grayscale_or_tie", f"{pageid}:zero_norm")
            return None

        bank_parts_v = [bans["vecs"], v2_vecs["all_vecs"] if for_v5_eval else v2_vecs["eval_vecs"]]
        bank_parts_n = [bans["norms"], v2_vecs["all_norms"] if for_v5_eval else v2_vecs["eval_norms"]]
        if accepted_v3_vecs:
            bank_parts_v.append(np.concatenate(accepted_v3_vecs, axis=0))
            bank_parts_n.append(np.concatenate(accepted_v3_norms, axis=0))
        all_vecs = np.concatenate(bank_parts_v, axis=0)
        all_norms = np.concatenate(bank_parts_n, axis=0)
        for tag, vec, nrm in (("448", vec448, norm448), ("768", vec768, norm768), ("768m", vec768_m, norm768_m)):
            is_dup, mx_cos, mn_mad, _ = check_perceptual_duplicate(
                vec, nrm, all_vecs, all_norms, cosine_max=cosine_threshold, mad_min=mean_abs_diff_threshold
            )
            if is_dup:
                note_reject(
                    "eval_perceptual_near_dup" if for_v5_eval else "perceptual_near_dup",
                    f"{pageid}:{tag}:cos={mx_cos:.4f},mad={mn_mad:.2f}",
                )
                return None

        used_clusters.add(cid)
        used_pageids.add(pageid)
        used_raw_sha.add(raw_sha)
        used_srgb448_sha.add(sha448)
        used_srgb768_sha.add(sha768)
        accepted_v3_vecs.append(np.stack([vec768, vec768_m], axis=0))
        accepted_v3_norms.append(np.asarray([norm768, norm768_m], dtype=np.float64))

        item = dict(cand)
        item["raw_file_sha256"] = raw_sha
        item["title_stem"] = normalize_title_stem(str(cand["title"]))
        item["series_stem"] = normalize_series_stem(str(cand["title"]))
        item["dedup_cluster_id"] = cid
        item["other_versions_component"] = ov_comp[nid]
        item["_oracle_768_unmirrored"] = oracle_768
        item["_color_stats"] = color_stats
        return item

    rng = random.Random(seed)
    cands_by_pid = {int(c["pageid"]): c for c in candidates}
    split_parents: dict[str, list[dict[str, Any]]] = {sp: [] for sp in SPLIT_PARENT_TARGETS}

    # 1. Select brand-new v5_eval (128: indoor=43, street=43, nature=42) strictly outside ALL 800 historical clusters.
    for stratum in STRATA:
        needed = SPLIT_PARENT_TARGETS["v5_eval"][stratum]
        pool = [
            c
            for c in candidates
            if c.get("stratum") == stratum
            and int(c["pageid"]) not in hist["all_pageids"]
        ]
        cc0 = sorted([c for c in pool if c.get("license") == "CC0"], key=lambda r: int(r["pageid"]))
        other = sorted([c for c in pool if c.get("license") != "CC0"], key=lambda r: int(r["pageid"]))
        rng.shuffle(cc0)
        rng.shuffle(other)
        for cand in cc0 + other:
            if sum(1 for r in split_parents["v5_eval"] if r["stratum"] == stratum) >= needed:
                break
            acc = _try_accept_candidate(cand, for_v5_eval=True)
            if acc is not None:
                acc["split"] = "v5_eval"
                acc["reused_from_v2_parent_id"] = None
                acc["origin"] = "newly_fetched" if cand.get("source_ledger") == "v3_fetched" else "unused_raw_cache"
                split_parents["v5_eval"].append(acc)
        got = sum(1 for r in split_parents["v5_eval"] if r["stratum"] == stratum)
        if got < needed:
            raise RuntimeError(
                f"Insufficient brand-new v5_eval parents for stratum={stratum}: {got}/{needed}; rejected={dict(rejected)}"
            )
        print(f"[select-v3] v5_eval {stratum}: {got}/{needed}", flush=True)

    # 2. Reuse clean v2 train/dev/smoke parents first (priority: train -> dev -> smoke; at most 1 per cluster).
    v2_by_pid = hist["v2_by_pageid"]
    for sp in ("train", "dev", "smoke"):
        reusable = sorted(
            [r for r in hist["v2_records"] if r["split"] == sp],
            key=lambda r: (r["stratum"], r["parent_id"]),
        )
        for r in reusable:
            pid = int(r["wikimedia_pageid"])
            stratum = r["stratum"]
            if sum(1 for x in split_parents[sp] if x["stratum"] == stratum) >= SPLIT_PARENT_TARGETS[sp][stratum]:
                continue
            cand = cands_by_pid.get(pid)
            if cand is None:
                note_reject("v2_reuse_missing_from_ledger", f"{sp}:{pid}")
                continue
            acc = _try_accept_candidate(cand, for_v5_eval=False)
            if acc is not None:
                acc["split"] = sp
                acc["reused_from_v2_parent_id"] = v2_by_pid[pid]["parent_id"]
                acc["origin"] = f"reused_v2_{sp}"
                split_parents[sp].append(acc)

    # 3. Fill remaining train/dev/smoke slots from unused/newly fetched CC0 candidates.
    filler_by_stratum: dict[str, list[dict[str, Any]]] = {}
    for stratum in STRATA:
        pool = [
            c
            for c in candidates
            if c.get("stratum") == stratum and int(c["pageid"]) not in used_pageids and int(c["pageid"]) not in hist["all_pageids"]
        ]
        cc0 = sorted([c for c in pool if c.get("license") == "CC0"], key=lambda r: int(r["pageid"]))
        other = sorted([c for c in pool if c.get("license") != "CC0"], key=lambda r: int(r["pageid"]))
        rng.shuffle(cc0)
        rng.shuffle(other)
        filler_by_stratum[stratum] = cc0 + other

    filler_idx = {s: 0 for s in STRATA}
    for sp in ("train", "dev", "smoke"):
        for stratum in STRATA:
            needed = SPLIT_PARENT_TARGETS[sp][stratum]
            pool = filler_by_stratum[stratum]
            while sum(1 for x in split_parents[sp] if x["stratum"] == stratum) < needed:
                if filler_idx[stratum] >= len(pool):
                    got = sum(1 for x in split_parents[sp] if x["stratum"] == stratum)
                    raise RuntimeError(
                        f"Insufficient parents for {sp}/{stratum}: {got}/{needed}; rejected={dict(rejected)}"
                    )
                cand = pool[filler_idx[stratum]]
                filler_idx[stratum] += 1
                acc = _try_accept_candidate(cand, for_v5_eval=False)
                if acc is not None:
                    acc["split"] = sp
                    acc["reused_from_v2_parent_id"] = None
                    acc["origin"] = "newly_fetched" if cand.get("source_ledger") == "v3_fetched" else "unused_raw_cache"
                    split_parents[sp].append(acc)
        print(
            f"[select-v3] {sp}: {len(split_parents[sp])}/{sum(SPLIT_PARENT_TARGETS[sp].values())} "
            f"(origins={dict(Counter(x['origin'] for x in split_parents[sp]))})",
            flush=True,
        )

    # Clean output image dirs under cache_root so cache strictly matches manifest.
    for sub_name in ("natural_768", "controlled_768", "natural_448", "controlled_448"):
        d = cache_root / sub_name
        d.mkdir(parents=True, exist_ok=True)
        for old in d.glob("*.png"):
            old.unlink()

    print("[build-v3] loading pinned Qwen3.8-27B and Gemma4-12B image processors (CPU)...", flush=True)
    qwen_ip, gemma_ip = _load_pinned_image_processors()

    cfg_v2 = _get_stimulus_config("v2")
    manifest_entries: list[dict[str, Any]] = []
    natural_768_vecs: dict[str, Any] = {}
    used_png_sha: set[str] = set()
    used_srgb448_sha_all: set[str] = set(bans["srgb_448_sha256"]) | hist_v2_eval_srgb448_sha
    dev_rgb_hashes: dict[str, dict[str, str]] = {
        "natural_768": {},
        "controlled_768": {},
        "natural_448": {},
        "controlled_448": {},
    }
    eval_rgb_hashes: dict[str, dict[str, str]] = {
        "natural_768": {},
        "controlled_768": {},
    }
    attempt_hist: Counter[int] = Counter()
    converged_count = 0
    all_ctrl_iters: list[int] = []

    for split_name in SPLIT_PARENT_TARGETS:
        parents = split_parents[split_name]
        parents.sort(key=lambda r: (r["stratum"], int(r["pageid"])))

        tier_rng = random.Random(f"tiers::{seed}::{split_name}")
        tier_by_pageid: dict[int, str] = {}
        for stratum in STRATA:
            st_parents = [p for p in parents if p["stratum"] == stratum]
            tier_rng.shuffle(st_parents)
            cursor = 0
            for tier_name in TIER_NAMES:
                take = SPLIT_TIER_STRATUM_TARGETS[split_name][tier_name][stratum]
                for p in st_parents[cursor : cursor + take]:
                    tier_by_pageid[int(p["pageid"])] = tier_name
                cursor += take
            assert cursor == len(st_parents)

        perm_by_pageid: dict[int, dict[str, str]] = {}
        for tier_name in TIER_NAMES:
            tier_parents = [p for p in parents if tier_by_pageid[int(p["pageid"])] == tier_name]
            perms = generate_latin_square_assignments(
                len(tier_parents), seed=seed + sum(ord(ch) for ch in f"{split_name}:{tier_name}")
            )
            p_rng = random.Random(f"perm_order::{seed}::{split_name}::{tier_name}")
            p_rng.shuffle(tier_parents)
            for p, perm in zip(tier_parents, perms):
                perm_by_pageid[int(p["pageid"])] = perm

        mirror_flags = _balance_horizontal_mirrors(
            [p["_oracle_768_unmirrored"] for p in parents],
            seed=seed + sum(ord(ch) for ch in split_name),
        )

        for idx, parent in enumerate(parents):
            mirrored = mirror_flags[idx]
            pageid = int(parent["pageid"])
            stratum = parent["stratum"]
            tier_name = tier_by_pageid[pageid]
            assigned_perm = perm_by_pageid[pageid]
            parent_id = f"P_c5v3_{split_name}_{stratum}_{idx:03d}"
            raw_path = Path(parent["raw_path"])

            crop_sq = load_validated_srgb_rgb(
                raw_path, side=None, min_side=IMAGE_SIDE_MAIN, max_aspect=MAX_ASPECT_RATIO, center_square=True
            )
            if mirrored:
                crop_sq = ImageOps.mirror(crop_sq)
            crop_sq.info.pop("icc_profile", None)

            nat_768 = crop_sq.resize((IMAGE_SIDE_MAIN, IMAGE_SIDE_MAIN), Image.Resampling.BICUBIC)
            nat_768.info.pop("icc_profile", None)
            nat_768_rel = f"natural_768/{parent_id}_n768.png"
            nat_768_path = cache_root / nat_768_rel
            nat_768_sha = _save_lossless_png(nat_768, nat_768_path)
            if nat_768_sha in used_png_sha:
                raise RuntimeError(f"Duplicate PNG sha256 for {nat_768_rel}")
            used_png_sha.add(nat_768_sha)

            with Image.open(nat_768_path) as im_chk:
                nat_768_arr = np.asarray(im_chk.convert("RGB"), dtype=np.uint8)
                natural_768_vecs[parent_id] = _perceptual_vec16(im_chk.convert("RGB"))
            nat_768_rgb_sha = _sha256_bytes(nat_768_arr.tobytes())
            nat_768_oracle = preflight.quadrant_pixel_features(nat_768_arr)
            if any(nat_768_oracle[f]["tie"] for f in FEATURES):
                raise RuntimeError(f"Unexpected tie in {nat_768_rel}")
            nat_768_proc = _verify_image_with_processors(nat_768_path, nat_768_oracle, qwen_ip, gemma_ip)
            if split_name == "dev":
                dev_rgb_hashes["natural_768"][f"{parent_id}_n768"] = nat_768_rgb_sha
            elif split_name == "v5_eval":
                eval_rgb_hashes["natural_768"][f"{parent_id}_n768"] = nat_768_rgb_sha

            ctrl_768, _, ctrl_meta = build_controlled_stimulus(
                nat_768, assigned_perm, tier_name, parent_id, seed, stimulus_version="v2"
            )
            converged_count += int(bool(ctrl_meta["converged"]))
            attempt_hist[int(ctrl_meta.get("attempt_index", 1))] += 1
            all_ctrl_iters.append(int(ctrl_meta["iterations"]))
            ctrl_768_rel = f"controlled_768/{parent_id}_c768.png"
            ctrl_768_path = cache_root / ctrl_768_rel
            ctrl_768_sha = _save_lossless_png(ctrl_768, ctrl_768_path)
            if ctrl_768_sha in used_png_sha:
                raise RuntimeError(f"Duplicate PNG sha256 for {ctrl_768_rel}")
            used_png_sha.add(ctrl_768_sha)
            with Image.open(ctrl_768_path) as im_chk:
                ctrl_768_arr = np.asarray(im_chk.convert("RGB"), dtype=np.uint8)
            ctrl_768_rgb_sha = _sha256_bytes(ctrl_768_arr.tobytes())
            ctrl_768_oracle_rt = preflight.quadrant_pixel_features(ctrl_768_arr)
            ok_ctrl, _ = _check_controlled_oracle(ctrl_768_oracle_rt, assigned_perm, MARGIN_TIERS_V2[tier_name])
            if not ok_ctrl:
                raise RuntimeError(f"Post-save v3 verification failed for {ctrl_768_rel}")
            ctrl_768_proc = _verify_image_with_processors(ctrl_768_path, ctrl_768_oracle_rt, qwen_ip, gemma_ip)
            if split_name == "dev":
                dev_rgb_hashes["controlled_768"][f"{parent_id}_c768"] = ctrl_768_rgb_sha
            elif split_name == "v5_eval":
                eval_rgb_hashes["controlled_768"][f"{parent_id}_c768"] = ctrl_768_rgb_sha

            base_meta = {
                "parent_id": parent_id,
                "split": split_name,
                "stratum": stratum,
                "margin_tier": tier_name,
                "wikimedia_pageid": pageid,
                "title": parent["title"],
                "title_stem": parent["title_stem"],
                "series_stem": parent["series_stem"],
                "series_prefix": extract_series_prefix(str(parent["title"])),
                "dedup_cluster_id": parent["dedup_cluster_id"],
                "other_versions_component": parent["other_versions_component"],
                "museum_accession_ids": sorted(node_keys[f"pid:{pageid}"]["museum_accession"]),
                "museum_object_names": sorted(node_keys[f"pid:{pageid}"]["museum_object_name"]),
                "reused_from_v2_parent_id": parent["reused_from_v2_parent_id"],
                "origin": parent["origin"],
                "license": parent["license"],
                "license_url": parent["license_url"],
                "artist": parent["artist"],
                "source_url": parent["source_url"],
                "download_url": parent["download_url"],
                "download_kind": parent["download_kind"],
                "mime": parent["mime"],
                "orig_width": int(parent["orig_width"]),
                "orig_height": int(parent["orig_height"]),
                "raw_file_sha256": parent["raw_file_sha256"],
                "mirrored": mirrored,
                "stimulus_version": "v2",
                "dataset_version": "v3",
            }
            manifest_entries.append(
                {
                    **base_meta,
                    "entry_id": f"{parent_id}_n768",
                    "child_id": f"{parent_id}_n768",
                    "task": "natural_768",
                    "tier": tier_name,
                    "image_side": IMAGE_SIDE_MAIN,
                    "resolution": IMAGE_SIDE_MAIN,
                    "is_controlled_edit": False,
                    "is_derived": False,
                    "processed_filename": f"{parent_id}_n768.png",
                    "processed_png_relpath": nat_768_rel,
                    "relpath": nat_768_rel,
                    "png_sha256": nat_768_sha,
                    "image_sha256": nat_768_sha,
                    "srgb_768_sha256": nat_768_sha,
                    "rgb_sha256": nat_768_rgb_sha,
                    "edit_meta": None,
                    "oracles": nat_768_oracle,
                    "preprocessor_checks": {
                        "qwen38_27b": nat_768_proc["qwen38_27b"],
                        "gemma4_12b": nat_768_proc["gemma4_12b"],
                    },
                    "joint_comparable": nat_768_proc["joint_comparable"],
                }
            )
            manifest_entries.append(
                {
                    **base_meta,
                    "entry_id": f"{parent_id}_c768",
                    "child_id": f"{parent_id}_c768",
                    "task": "controlled_768",
                    "tier": tier_name,
                    "image_side": IMAGE_SIDE_MAIN,
                    "resolution": IMAGE_SIDE_MAIN,
                    "is_controlled_edit": True,
                    "is_derived": True,
                    "processed_filename": f"{parent_id}_c768.png",
                    "processed_png_relpath": ctrl_768_rel,
                    "relpath": ctrl_768_rel,
                    "png_sha256": ctrl_768_sha,
                    "image_sha256": ctrl_768_sha,
                    "srgb_768_sha256": ctrl_768_sha,
                    "rgb_sha256": ctrl_768_rgb_sha,
                    "edit_meta": ctrl_meta,
                    "oracles": ctrl_768_oracle_rt,
                    "preprocessor_checks": {
                        "qwen38_27b": ctrl_768_proc["qwen38_27b"],
                        "gemma4_12b": ctrl_768_proc["gemma4_12b"],
                    },
                    "joint_comparable": ctrl_768_proc["joint_comparable"],
                }
            )

            if split_name == "dev":
                nat_448 = crop_sq.resize((IMAGE_SIDE_DEV_SMALL, IMAGE_SIDE_DEV_SMALL), Image.Resampling.BICUBIC)
                nat_448.info.pop("icc_profile", None)
                nat_448_rel = f"natural_448/{parent_id}_n448.png"
                nat_448_path = cache_root / nat_448_rel
                nat_448_sha = _save_lossless_png(nat_448, nat_448_path)
                if nat_448_sha in used_srgb448_sha_all or nat_448_sha in used_png_sha:
                    raise RuntimeError(f"Duplicate 448 PNG sha256 for {nat_448_rel}")
                used_png_sha.add(nat_448_sha)
                used_srgb448_sha_all.add(nat_448_sha)
                with Image.open(nat_448_path) as im_chk:
                    nat_448_arr = np.asarray(im_chk.convert("RGB"), dtype=np.uint8)
                nat_448_rgb_sha = _sha256_bytes(nat_448_arr.tobytes())
                dev_rgb_hashes["natural_448"][f"{parent_id}_n448"] = nat_448_rgb_sha
                nat_448_oracle = preflight.quadrant_pixel_features(nat_448_arr)
                nat_448_proc = _verify_image_with_processors(nat_448_path, nat_448_oracle, qwen_ip, gemma_ip)
                manifest_entries.append(
                    {
                        **base_meta,
                        "entry_id": f"{parent_id}_n448",
                        "child_id": f"{parent_id}_n448",
                        "task": "natural_448",
                        "tier": tier_name,
                        "image_side": IMAGE_SIDE_DEV_SMALL,
                        "resolution": IMAGE_SIDE_DEV_SMALL,
                        "is_controlled_edit": False,
                        "is_derived": True,
                        "processed_filename": f"{parent_id}_n448.png",
                        "processed_png_relpath": nat_448_rel,
                        "relpath": nat_448_rel,
                        "png_sha256": nat_448_sha,
                        "image_sha256": nat_448_sha,
                        "srgb_448_sha256": nat_448_sha,
                        "rgb_sha256": nat_448_rgb_sha,
                        "edit_meta": None,
                        "oracles": nat_448_oracle,
                        "vs_768_flips": {
                            f: (nat_448_oracle[f]["argmax"] != nat_768_oracle[f]["argmax"]) for f in FEATURES
                        },
                        "vs_768_any_flip": any(
                            nat_448_oracle[f]["argmax"] != nat_768_oracle[f]["argmax"] for f in FEATURES
                        ),
                        "preprocessor_checks": {
                            "qwen38_27b": nat_448_proc["qwen38_27b"],
                            "gemma4_12b": nat_448_proc["gemma4_12b"],
                        },
                        "joint_comparable": nat_448_proc["joint_comparable"],
                    }
                )

                ctrl_448 = ctrl_768.resize((IMAGE_SIDE_DEV_SMALL, IMAGE_SIDE_DEV_SMALL), Image.Resampling.BICUBIC)
                ctrl_448.info.pop("icc_profile", None)
                ctrl_448_rel = f"controlled_448/{parent_id}_c448.png"
                ctrl_448_path = cache_root / ctrl_448_rel
                ctrl_448_sha = _save_lossless_png(ctrl_448, ctrl_448_path)
                if ctrl_448_sha in used_srgb448_sha_all or ctrl_448_sha in used_png_sha:
                    raise RuntimeError(f"Duplicate 448 PNG sha256 for {ctrl_448_rel}")
                used_png_sha.add(ctrl_448_sha)
                used_srgb448_sha_all.add(ctrl_448_sha)
                with Image.open(ctrl_448_path) as im_chk:
                    ctrl_448_arr = np.asarray(im_chk.convert("RGB"), dtype=np.uint8)
                ctrl_448_rgb_sha = _sha256_bytes(ctrl_448_arr.tobytes())
                dev_rgb_hashes["controlled_448"][f"{parent_id}_c448"] = ctrl_448_rgb_sha
                ctrl_448_oracle = preflight.quadrant_pixel_features(ctrl_448_arr)
                ctrl_448_proc = _verify_image_with_processors(ctrl_448_path, ctrl_448_oracle, qwen_ip, gemma_ip)
                manifest_entries.append(
                    {
                        **base_meta,
                        "entry_id": f"{parent_id}_c448",
                        "child_id": f"{parent_id}_c448",
                        "task": "controlled_448",
                        "tier": tier_name,
                        "image_side": IMAGE_SIDE_DEV_SMALL,
                        "resolution": IMAGE_SIDE_DEV_SMALL,
                        "is_controlled_edit": True,
                        "is_derived": True,
                        "processed_filename": f"{parent_id}_c448.png",
                        "processed_png_relpath": ctrl_448_rel,
                        "relpath": ctrl_448_rel,
                        "png_sha256": ctrl_448_sha,
                        "image_sha256": ctrl_448_sha,
                        "srgb_448_sha256": ctrl_448_sha,
                        "rgb_sha256": ctrl_448_rgb_sha,
                        "edit_meta": {
                            "derived_from": ctrl_768_rel,
                            "tier": tier_name,
                            "assigned_permutation": dict(assigned_perm),
                            "stimulus_version": "v2",
                        },
                        "oracles": ctrl_448_oracle,
                        "vs_768_flips": {
                            f: (ctrl_448_oracle[f]["argmax"] != ctrl_768_oracle_rt[f]["argmax"]) for f in FEATURES
                        },
                        "vs_768_any_flip": any(
                            ctrl_448_oracle[f]["argmax"] != ctrl_768_oracle_rt[f]["argmax"] for f in FEATURES
                        ),
                        "preprocessor_checks": {
                            "qwen38_27b": ctrl_448_proc["qwen38_27b"],
                            "gemma4_12b": ctrl_448_proc["gemma4_12b"],
                        },
                        "joint_comparable": ctrl_448_proc["joint_comparable"],
                    }
                )

            if (idx + 1) % 32 == 0 or (idx + 1) == len(parents):
                print(f"[build-v3] split={split_name}: {idx + 1}/{len(parents)} parents built & verified", flush=True)

    # Full post-build disjointness & cluster audit.
    parent_nat768 = [e for e in manifest_entries if e["task"] == "natural_768"]
    eval_nat768 = [e for e in parent_nat768 if e["split"] == "v5_eval"]
    non_eval_nat768 = [e for e in parent_nat768 if e["split"] != "v5_eval"]

    def _pair_stats_vs_bank(entries: list[dict[str, Any]], bank_vecs, bank_norms, bank_names: list[str]) -> dict[str, Any]:
        max_cos = -1.0
        min_mad = float("inf")
        cos_pair: list[str] = []
        mad_pair: list[str] = []
        for e in entries:
            v = natural_768_vecs[e["parent_id"]]
            n = float(np.linalg.norm(v))
            cos_vals = (bank_vecs @ v) / (bank_norms * n)
            mad_vals = np.abs(bank_vecs - v[None, :]).mean(axis=1)
            ci = int(np.argmax(cos_vals))
            mi = int(np.argmin(mad_vals))
            if float(cos_vals[ci]) > max_cos:
                max_cos = float(cos_vals[ci])
                cos_pair = [e["parent_id"], bank_names[ci]]
            if float(mad_vals[mi]) < min_mad:
                min_mad = float(mad_vals[mi])
                mad_pair = [e["parent_id"], bank_names[mi]]
        return {
            "max_cosine": max_cos,
            "max_cosine_pair": cos_pair,
            "min_mad": min_mad,
            "min_mad_pair": mad_pair,
        }

    perc_all_vs_v5 = _pair_stats_vs_bank(parent_nat768, bans["vecs"], bans["norms"], bans["names"])
    perc_noneval_vs_v2_eval = _pair_stats_vs_bank(
        non_eval_nat768, v2_vecs["eval_vecs"], v2_vecs["eval_norms"], v2_vecs["eval_names"]
    )
    perc_eval_vs_all_v2 = _pair_stats_vs_bank(
        eval_nat768, v2_vecs["all_vecs"], v2_vecs["all_norms"], v2_vecs["all_names"]
    )

    mat = np.stack([natural_768_vecs[e["parent_id"]] for e in parent_nat768], axis=0)
    norms = np.linalg.norm(mat, axis=1)
    max_cos_cross = -1.0
    min_mad_cross = float("inf")
    max_cos_cross_pair: list[str] = []
    min_mad_cross_pair: list[str] = []
    for i in range(len(parent_nat768) - 1):
        cos_row = (mat[i + 1 :] @ mat[i]) / (norms[i + 1 :] * norms[i])
        mad_row = np.abs(mat[i + 1 :] - mat[i : i + 1]).mean(axis=1)
        ci = int(np.argmax(cos_row))
        mi = int(np.argmin(mad_row))
        if float(cos_row[ci]) > max_cos_cross:
            max_cos_cross = float(cos_row[ci])
            max_cos_cross_pair = [parent_nat768[i]["parent_id"], parent_nat768[i + 1 + ci]["parent_id"]]
        if float(mad_row[mi]) < min_mad_cross:
            min_mad_cross = float(mad_row[mi])
            min_mad_cross_pair = [parent_nat768[i]["parent_id"], parent_nat768[i + 1 + mi]["parent_id"]]

    for label, stats in (
        ("v3_all_vs_v5_initial", perc_all_vs_v5),
        ("v3_non_eval_vs_v2_eval", perc_noneval_vs_v2_eval),
        ("v3_eval_vs_all_v2", perc_eval_vs_all_v2),
        ("v3_cross_parent", {"max_cosine": max_cos_cross, "min_mad": min_mad_cross}),
    ):
        if stats["max_cosine"] > cosine_threshold or stats["min_mad"] < mean_abs_diff_threshold:
            raise RuntimeError(f"Perceptual near-dup check failed ({label}): {stats}")

    def _key_union(entries: list[dict[str, Any]], key_name: str) -> set[str]:
        out: set[str] = set()
        for e in entries:
            out.update(node_keys[f"pid:{e['wikimedia_pageid']}"][key_name])
        return out

    def _within_v3_dup_count(key_name: str) -> int:
        seen: dict[str, int] = defaultdict(int)
        for e in parent_nat768:
            for val in node_keys[f"pid:{e['wikimedia_pageid']}"][key_name]:
                seen[val] += 1
        return sum(1 for c in seen.values() if c > 1)

    within_v3_overlaps = {
        "wikimedia_pageid": len(parent_nat768) - len({e["wikimedia_pageid"] for e in parent_nat768}),
        "dedup_cluster_id": len(parent_nat768) - len({e["dedup_cluster_id"] for e in parent_nat768}),
        "other_versions_component": len(parent_nat768) - len({e["other_versions_component"] for e in parent_nat768}),
        "museum_accession": _within_v3_dup_count("museum_accession"),
        "museum_object_name": _within_v3_dup_count("museum_object_name"),
        "series_stem": _within_v3_dup_count("series_stem"),
        "series_prefix": _within_v3_dup_count("series_prefix"),
        "raw_file_sha256": len(parent_nat768) - len({e["raw_file_sha256"] for e in parent_nat768}),
        "srgb_768_sha256": len(parent_nat768) - len({e["png_sha256"] for e in parent_nat768}),
        "srgb_448_sha256": (
            sum(1 for e in manifest_entries if e["image_side"] == IMAGE_SIDE_DEV_SMALL)
            - len({e["png_sha256"] for e in manifest_entries if e["image_side"] == IMAGE_SIDE_DEV_SMALL})
        ),
    }

    hist_eval_clusters = {node_to_cluster[f"pid:{p}"] for p in (hist["v5_eval_pageids"] | hist["v2_eval_pageids"])}
    hist_v5_clusters = {node_to_cluster[f"pid:{p}"] for p in hist["v5_pageids"]}
    hist_all_clusters = {node_to_cluster[f"pid:{p}"] for p in hist["all_pageids"]}
    hist_all_ov = {ov_comp[f"pid:{p}"] for p in hist["all_pageids"]}
    hist_eval_ov = {ov_comp[f"pid:{p}"] for p in (hist["v5_eval_pageids"] | hist["v2_eval_pageids"])}

    hist_all_acc = {k for p in hist["all_pageids"] for k in node_keys[f"pid:{p}"]["museum_accession"]}
    hist_all_obj = {k for p in hist["all_pageids"] for k in node_keys[f"pid:{p}"]["museum_object_name"]}
    hist_all_stems = {k for p in hist["all_pageids"] for k in node_keys[f"pid:{p}"]["series_stem"]}
    hist_all_prefixes = {k for p in hist["all_pageids"] for k in node_keys[f"pid:{p}"]["series_prefix"]}
    hist_eval_acc = {k for p in (hist["v5_eval_pageids"] | hist["v2_eval_pageids"]) for k in node_keys[f"pid:{p}"]["museum_accession"]}
    hist_eval_obj = {k for p in (hist["v5_eval_pageids"] | hist["v2_eval_pageids"]) for k in node_keys[f"pid:{p}"]["museum_object_name"]}
    hist_eval_stems = {k for p in (hist["v5_eval_pageids"] | hist["v2_eval_pageids"]) for k in node_keys[f"pid:{p}"]["series_stem"]}
    hist_eval_prefixes = {k for p in (hist["v5_eval_pageids"] | hist["v2_eval_pageids"]) for k in node_keys[f"pid:{p}"]["series_prefix"]}
    hist_v5_ov = {ov_comp[f"pid:{p}"] for p in hist["v5_pageids"]}
    hist_v5_acc = {k for p in hist["v5_pageids"] for k in node_keys[f"pid:{p}"]["museum_accession"]}
    hist_v5_obj = {k for p in hist["v5_pageids"] for k in node_keys[f"pid:{p}"]["museum_object_name"]}
    hist_v5_stems = {k for p in hist["v5_pageids"] for k in node_keys[f"pid:{p}"]["series_stem"]}
    hist_v5_prefixes = {k for p in hist["v5_pageids"] for k in node_keys[f"pid:{p}"]["series_prefix"]}

    v3_eval_overlaps_vs_hist_800 = {
        "wikimedia_pageid": len({e["wikimedia_pageid"] for e in eval_nat768} & hist["all_pageids"]),
        "dedup_cluster_id": len({e["dedup_cluster_id"] for e in eval_nat768} & hist_all_clusters),
        "other_versions_component": len({e["other_versions_component"] for e in eval_nat768} & hist_all_ov),
        "museum_accession": len(_key_union(eval_nat768, "museum_accession") & hist_all_acc),
        "museum_object_name": len(_key_union(eval_nat768, "museum_object_name") & hist_all_obj),
        "series_stem": len(_key_union(eval_nat768, "series_stem") & hist_all_stems),
        "series_prefix": len(_key_union(eval_nat768, "series_prefix") & hist_all_prefixes),
        "raw_file_sha256": len({e["raw_file_sha256"] for e in eval_nat768} & hist_all_raw_sha),
        "srgb_768_sha256": len({e["png_sha256"] for e in eval_nat768} & hist_all_srgb768_sha),
    }
    v3_noneval_overlaps_vs_prior_eval = {
        "wikimedia_pageid": len({e["wikimedia_pageid"] for e in non_eval_nat768} & (hist["v5_eval_pageids"] | hist["v2_eval_pageids"])),
        "dedup_cluster_id": len({e["dedup_cluster_id"] for e in non_eval_nat768} & hist_eval_clusters),
        "other_versions_component": len({e["other_versions_component"] for e in non_eval_nat768} & hist_eval_ov),
        "museum_accession": len(_key_union(non_eval_nat768, "museum_accession") & hist_eval_acc),
        "museum_object_name": len(_key_union(non_eval_nat768, "museum_object_name") & hist_eval_obj),
        "series_stem": len(_key_union(non_eval_nat768, "series_stem") & hist_eval_stems),
        "series_prefix": len(_key_union(non_eval_nat768, "series_prefix") & hist_eval_prefixes),
        "raw_file_sha256": len({e["raw_file_sha256"] for e in non_eval_nat768} & ({r["raw_file_sha256"] for r in hist["v5_records"] if r["split"] == "v5_eval"} | hist_v2_eval_raw_sha)),
        "srgb_768_sha256": len({e["png_sha256"] for e in non_eval_nat768} & hist_v2_eval_srgb768_sha),
    }
    v3_noneval_overlaps_vs_v5_initial = {
        "wikimedia_pageid": len({e["wikimedia_pageid"] for e in non_eval_nat768} & hist["v5_pageids"]),
        "dedup_cluster_id": len({e["dedup_cluster_id"] for e in non_eval_nat768} & hist_v5_clusters),
        "other_versions_component": len({e["other_versions_component"] for e in non_eval_nat768} & hist_v5_ov),
        "museum_accession": len(_key_union(non_eval_nat768, "museum_accession") & hist_v5_acc),
        "museum_object_name": len(_key_union(non_eval_nat768, "museum_object_name") & hist_v5_obj),
        "series_stem": len(_key_union(non_eval_nat768, "series_stem") & hist_v5_stems),
        "series_prefix": len(_key_union(non_eval_nat768, "series_prefix") & hist_v5_prefixes),
        "raw_file_sha256": len({e["raw_file_sha256"] for e in non_eval_nat768} & hist_v5_raw_sha),
        "srgb_448_sha256": len(
            {e["png_sha256"] for e in manifest_entries if e["image_side"] == IMAGE_SIDE_DEV_SMALL}
            & bans["srgb_448_sha256"]
        ),
    }
    for name, ov_map in (
        ("within_v3", within_v3_overlaps),
        ("v3_eval_vs_hist_800", v3_eval_overlaps_vs_hist_800),
        ("v3_noneval_vs_prior_eval", v3_noneval_overlaps_vs_prior_eval),
        ("v3_noneval_vs_v5_initial", v3_noneval_overlaps_vs_v5_initial),
    ):
        if any(v != 0 for v in ov_map.values()):
            raise RuntimeError(f"Non-zero overlap in {name}: {ov_map}")

    # Dedicated adjacent-pageid same-artist audit and cross-split shared-artist diagnostics.
    def _artist_key_for_entry(entry: dict[str, Any]) -> str:
        em = (meta_map.get(str(entry["wikimedia_pageid"])) or {}).get("extmetadata") or {}
        return _normalize_artist_key(str(em.get("Artist") or entry.get("artist") or ""))

    adj_within_v3_pairs = 0
    for i in range(len(parent_nat768)):
        p1 = int(parent_nat768[i]["wikimedia_pageid"])
        a1 = _artist_key_for_entry(parent_nat768[i])
        if not a1:
            continue
        for j in range(i + 1, len(parent_nat768)):
            p2 = int(parent_nat768[j]["wikimedia_pageid"])
            if 0 < abs(p1 - p2) <= DEFAULT_ADJACENT_PAGEID_GAP and _artist_key_for_entry(parent_nat768[j]) == a1:
                adj_within_v3_pairs += 1

    adj_eval_vs_hist_pairs = 0
    all_hist_records = list(hist["v5_records"]) + list(hist["v2_records"])
    for e in eval_nat768:
        p1 = int(e["wikimedia_pageid"])
        a1 = _artist_key_for_entry(e)
        if not a1:
            continue
        for h in all_hist_records:
            p2 = int(h["wikimedia_pageid"])
            if 0 < abs(p1 - p2) <= DEFAULT_ADJACENT_PAGEID_GAP and _artist_key_for_entry(h) == a1:
                adj_eval_vs_hist_pairs += 1

    adjacent_pageid_same_artist_audit = {
        "gap": DEFAULT_ADJACENT_PAGEID_GAP,
        "within_v3_pairs": adj_within_v3_pairs,
        "v3_eval_vs_historical_800_pairs": adj_eval_vs_hist_pairs,
    }
    if adj_within_v3_pairs != 0 or adj_eval_vs_hist_pairs != 0:
        raise RuntimeError(f"Non-zero adjacent_pageid_same_artist pairs: {adjacent_pageid_same_artist_audit}")

    artists_by_split: dict[str, set[str]] = defaultdict(set)
    eval_parents_by_artist: dict[str, list[str]] = defaultdict(list)
    for e in parent_nat768:
        ak = _artist_key_for_entry(e)
        if not ak:
            continue
        artists_by_split[e["split"]].add(ak)
        if e["split"] == "v5_eval":
            eval_parents_by_artist[ak].append(e["parent_id"])
    shared_eval_vs_td = sorted(artists_by_split["v5_eval"] & (artists_by_split["train"] | artists_by_split["dev"]))
    shared_eval_vs_tds = sorted(
        artists_by_split["v5_eval"] & (artists_by_split["train"] | artists_by_split["dev"] | artists_by_split["smoke"])
    )
    shared_artist_cross_split = {
        "v5_eval_vs_train_dev_artists": len(shared_eval_vs_td),
        "v5_eval_vs_train_dev_eval_parents": sum(len(eval_parents_by_artist[a]) for a in shared_eval_vs_td),
        "v5_eval_vs_train_dev_smoke_artists": len(shared_eval_vs_tds),
        "v5_eval_vs_train_dev_smoke_eval_parents": sum(len(eval_parents_by_artist[a]) for a in shared_eval_vs_tds),
        "train_vs_dev_artists": len(artists_by_split["train"] & artists_by_split["dev"]),
    }

    # Split, tier, Latin-square, and processor summaries.
    splits_audit: dict[str, Any] = {}
    for split_name in SPLIT_PARENT_TARGETS:
        nat_entries = [e for e in manifest_entries if e["split"] == split_name and e["task"] == "natural_768"]
        ctrl_entries = [e for e in manifest_entries if e["split"] == split_name and e["task"] == "controlled_768"]
        nat_oracles = [e["oracles"] for e in nat_entries]
        ctrl_oracles = [e["oracles"] for e in ctrl_entries]
        ctrl_contrast = preflight.evaluate_same_image_feature_contrasts(ctrl_oracles)
        nat_contrast = preflight.evaluate_same_image_feature_contrasts(nat_oracles)
        ctrl_dist = _quadrant_distribution(ctrl_oracles)
        expected_q = len(ctrl_entries) // 4
        for feat in FEATURES:
            for q in QUADRANTS:
                if ctrl_dist[feat][q] != expected_q:
                    raise RuntimeError(
                        f"Non-uniform controlled_768 {split_name} {feat} {q}: {ctrl_dist[feat][q]} != {expected_q}"
                    )
        if ctrl_contrast["total_decoupled_pairs"] != 6 * len(ctrl_entries):
            raise RuntimeError(f"Not all 6/6 feature pairs decoupled in {split_name}")
        if ctrl_contrast["best_question_blind_accuracy"] != 0.25:
            raise RuntimeError(f"best_question_blind_accuracy != 0.25 in {split_name}")
        if ctrl_contrast["single_feature_shortcut_pair_accuracy"] != 0.0:
            raise RuntimeError(f"single_feature_shortcut_pair_accuracy != 0.0 in {split_name}")
        ctrl_prior = _evaluate_question_prior_self(ctrl_oracles)
        if ctrl_prior["accuracy"] != 0.25:
            raise RuntimeError(f"question_only_prior != 0.25 in {split_name}")

        tier_summaries: dict[str, Any] = {}
        for tier_name in TIER_NAMES:
            t_entries = [e for e in ctrl_entries if e["margin_tier"] == tier_name]
            t_oracles = [e["oracles"] for e in t_entries]
            t_margins = {
                feat: {
                    "min": min(o[feat]["top1_minus_top2"] for o in t_oracles),
                    "max": max(o[feat]["top1_minus_top2"] for o in t_oracles),
                }
                for feat in FEATURES
            }
            t_clip = [e["edit_meta"]["clip_frac"] for e in t_entries]
            t_psnr = [e["edit_meta"]["psnr_vs_natural_db"] for e in t_entries if e["edit_meta"]["psnr_vs_natural_db"] is not None]
            t_iters = [int(e["edit_meta"]["iterations"]) for e in t_entries]
            tier_summaries[tier_name] = {
                "count": len(t_entries),
                "strata": {s: sum(1 for e in t_entries if e["stratum"] == s) for s in STRATA},
                "quadrant_distribution": _quadrant_distribution(t_oracles),
                "achieved_margin_ranges": t_margins,
                "iterations_mean": sum(t_iters) / len(t_iters),
                "iterations_max": max(t_iters),
                "clip_frac_mean": sum(t_clip) / len(t_clip),
                "clip_frac_max": max(t_clip),
                "psnr_db_mean": (sum(t_psnr) / len(t_psnr)) if t_psnr else None,
            }
        splits_audit[split_name] = {
            "parents": len(nat_entries),
            "strata_parents": {s: sum(1 for e in nat_entries if e["stratum"] == s) for s in STRATA},
            "mirrored_parents": sum(1 for e in nat_entries if e["mirrored"]),
            "origin_counts": dict(Counter(e["origin"] for e in nat_entries)),
            "natural_768": {
                "quadrant_distribution": _quadrant_distribution(nat_oracles),
                "contrast_audit": nat_contrast,
                "question_only_prior": _evaluate_question_prior_self(nat_oracles),
                "joint_comparable_count": sum(1 for e in nat_entries if e["joint_comparable"]),
            },
            "controlled_768": {
                "quadrant_distribution": ctrl_dist,
                "contrast_audit": ctrl_contrast,
                "question_only_prior": ctrl_prior,
                "joint_comparable_count": sum(1 for e in ctrl_entries if e["joint_comparable"]),
                "tiers": tier_summaries,
            },
        }

    dev_448_vs_768: dict[str, Any] = {}
    for task_448 in ("natural_448", "controlled_448"):
        t_entries = [e for e in manifest_entries if e["split"] == "dev" and e["task"] == task_448]
        n = len(t_entries)
        any_flip_count = sum(1 for e in t_entries if e["vs_768_any_flip"])
        by_feat = {f: sum(1 for e in t_entries if e["vs_768_flips"][f]) for f in FEATURES}
        dev_448_vs_768[task_448] = {
            "images": n,
            "any_feature_flip_count": any_flip_count,
            "any_feature_flip_rate": any_flip_count / n,
            "flips_by_feature": by_feat,
            "flip_rates_by_feature": {f: c / n for f, c in by_feat.items()},
            "ties_448": sum(1 for e in t_entries if any(e["oracles"][f]["tie"] for f in FEATURES)),
            "joint_comparable_count": sum(1 for e in t_entries if e["joint_comparable"]),
        }

    proc_summary: dict[str, Any] = {}
    for task_name in ("natural_768", "controlled_768", "natural_448", "controlled_448"):
        t_entries = [e for e in manifest_entries if e["task"] == task_name]
        n = len(t_entries)
        proc_summary[task_name] = {
            "images": n,
            "joint_comparable_count": sum(1 for e in t_entries if e["joint_comparable"]),
            "excluded_count": sum(1 for e in t_entries if not e["joint_comparable"]),
            "qwen38_27b": {
                "exact_uint8_match_count": sum(1 for e in t_entries if e["preprocessor_checks"]["qwen38_27b"]["exact_uint8_match"]),
                "flip_count": sum(1 for e in t_entries if e["preprocessor_checks"]["qwen38_27b"]["any_flip"]),
                "tie_count": sum(1 for e in t_entries if e["preprocessor_checks"]["qwen38_27b"]["any_tie"]),
                "valid_tokens_set": sorted({e["preprocessor_checks"]["qwen38_27b"]["valid_tokens"] for e in t_entries}),
            },
            "gemma4_12b": {
                "exact_uint8_match_count": sum(1 for e in t_entries if e["preprocessor_checks"]["gemma4_12b"]["exact_uint8_match"]),
                "flip_count": sum(1 for e in t_entries if e["preprocessor_checks"]["gemma4_12b"]["any_flip"]),
                "tie_count": sum(1 for e in t_entries if e["preprocessor_checks"]["gemma4_12b"]["any_tie"]),
                "valid_tokens_set": sorted({e["preprocessor_checks"]["gemma4_12b"]["valid_tokens"] for e in t_entries}),
                "padding_tokens_set": sorted({e["preprocessor_checks"]["gemma4_12b"]["padding_tokens"] for e in t_entries}),
            },
        }

    dev_rgb_merkle = {t: canonical_rgb_merkle_sha256(d) for t, d in dev_rgb_hashes.items()}
    v5_eval_rgb_merkle = {t: canonical_rgb_merkle_sha256(d) for t, d in eval_rgb_hashes.items()}
    tarballs = {} if skip_tarballs else _build_tarballs(cache_root, manifest_entries)
    license_counts = Counter(e["license"] for e in parent_nat768)
    origin_counts_total = Counter(e["origin"] for e in parent_nat768)

    def _serialize_cfg(c: dict[str, Any]) -> dict[str, Any]:
        return {
            "dataset_id": c["dataset_id"],
            "window_power": c["window_power"],
            "detail_carrier": c["detail_carrier"],
            "detail_weights": list(c["detail_weights"]),
            "blur_radii_by_tier": {k: list(v) for k, v in c["blur_radii_by_tier"].items()},
            "fallback_margin_fracs": list(c["fallback_margin_fracs"]),
            "max_iters": c["max_iters"],
            "det_amp_cap": c["det_amp_cap"],
            "con_wave_cap": c["con_wave_cap"],
            "con_damp_cap": c["con_damp_cap"],
            "red_s_cap": c["red_s_cap"],
            "bri_d_cap": c["bri_d_cap"],
            "margin_tiers": {t: {f: list(b) for f, b in fm.items()} for t, fm in c["margin_tiers"].items()},
        }

    multi_member_hist = {
        cid: members
        for cid, members in cluster_info["multi_member_clusters"].items()
        if any(m in {f"pid:{p}" for p in hist["all_pageids"]} for m in members)
    }
    raw_missing_count = sum(1 for sp in SPLIT_PARENT_TARGETS for p in split_parents[sp] if not Path(p["raw_path"]).is_file())

    manifest = {
        "schema_version": 2,
        "dataset_id": DATASET_ID_V3,
        "dataset_version": "v3",
        "stimulus_version": "v2",
        "seed": seed,
        "image_side_main": IMAGE_SIDE_MAIN,
        "image_side_dev_small": IMAGE_SIDE_DEV_SMALL,
        "cache_root": str(cache_root),
        "excluded_initial_manifest_sha256": _sha256_file(initial_manifest),
        "excluded_v2_manifest_sha256": _sha256_file(v2_manifest),
        "excluded_initial_parents": len(hist["v5_pageids"]),
        "excluded_v2_eval_parents": len(hist["v2_eval_pageids"]),
        "excluded_historical_parents_for_v5_eval": len(hist["all_pageids"]),
        "dedup_commons_api": dedup_commons_api,
        "pinned_processors": {
            "qwen38_27b": {"repo": QWEN_REPO, "revision": QWEN_REVISION},
            "gemma4_12b": {"repo": GEMMA_REPO, "revision": GEMMA_REVISION},
        },
        "near_duplicate_thresholds": {
            "vector_size": [16, 16, 3],
            "cosine_sim_max": cosine_threshold,
            "mean_abs_rgb_diff_min": mean_abs_diff_threshold,
        },
        "stimulus_config": _serialize_cfg(cfg_v2),
        "margin_tiers": {t: {f: list(b) for f, b in fm.items()} for t, fm in MARGIN_TIERS_V2.items()},
        "split_targets": SPLIT_PARENT_TARGETS,
        "split_tier_stratum_targets": SPLIT_TIER_STRATUM_TARGETS,
        "dev_rgb_merkle_sha256": dev_rgb_merkle,
        "v5_eval_rgb_merkle_sha256": v5_eval_rgb_merkle,
        "total_parents": len(parent_nat768),
        "total_entries": len(manifest_entries),
        "license_counts_parents": dict(license_counts),
        "origin_counts_parents": dict(origin_counts_total),
        "entries": manifest_entries,
    }
    _write_json_lf(manifest_out, manifest)
    manifest_sha = _sha256_file(manifest_out)

    audit = {
        "dataset_id": DATASET_ID_V3,
        "dataset_version": "v3",
        "stimulus_version": "v2",
        "seed": seed,
        "manifest_path": _repo_relative_posix(manifest_out),
        "manifest_sha256": manifest_sha,
        "base_raw_ledger": str(base_ledger_path),
        "extra_raw_ledger": str(extra_ledger_path) if extra_ledger_path is not None else None,
        "commons_metadata_cache": str(commons_cache_path),
        "commons_metadata_pages_cached": len(meta_map),
        "commons_metadata_fetch_error_count": len(commons_meta_bad),
        "dedup_commons_api": dedup_commons_api,
        "total_candidates_considered": len(candidates),
        "total_parents": len(parent_nat768),
        "total_entries": len(manifest_entries),
        "unique_png_sha256": len(used_png_sha),
        "raw_files_present_all_416": (raw_missing_count == 0),
        "raw_files_missing_count": raw_missing_count,
        "license_counts_parents": dict(license_counts),
        "origin_counts_parents": dict(origin_counts_total),
        "origin_counts_by_split": {sp: dict(Counter(e["origin"] for e in parent_nat768 if e["split"] == sp)) for sp in SPLIT_PARENT_TARGETS},
        "reused_v2_train_dev_smoke_summary": {
            "train_reused_from_v2": sum(1 for e in parent_nat768 if e["split"] == "train" and e["origin"] == "reused_v2_train"),
            "train_new": sum(1 for e in parent_nat768 if e["split"] == "train" and e["origin"] != "reused_v2_train"),
            "dev_reused_from_v2": sum(1 for e in parent_nat768 if e["split"] == "dev" and e["origin"] == "reused_v2_dev"),
            "dev_new": sum(1 for e in parent_nat768 if e["split"] == "dev" and e["origin"] != "reused_v2_dev"),
            "smoke_reused_from_v2": sum(1 for e in parent_nat768 if e["split"] == "smoke" and e["origin"] == "reused_v2_smoke"),
            "smoke_new": sum(1 for e in parent_nat768 if e["split"] == "smoke" and e["origin"] != "reused_v2_smoke"),
            "v5_eval_new": sum(1 for e in parent_nat768 if e["split"] == "v5_eval" and e["reused_from_v2_parent_id"] is None),
        },
        "rejected_counts": dict(rejected),
        "rejected_examples": dict(rejected_examples),
        "cluster_dedup_audit": {
            "total_graph_nodes": len(node_to_cluster),
            "total_clusters": len(cluster_info["clusters"]),
            "adjacent_pageid_gap": DEFAULT_ADJACENT_PAGEID_GAP,
            "union_merges_by_reason": cluster_info["union_merges_by_reason"],
            "multi_member_cluster_count": len(cluster_info["multi_member_clusters"]),
            "multi_member_historical_cluster_count": len(multi_member_hist),
            "historical_v5_parents": len(hist["v5_pageids"]),
            "historical_v2_parents": len(hist["v2_pageids"]),
            "historical_total_unique_parents": len(hist["all_pageids"]),
        },
        "disjointness_audit": {
            "within_v3_overlaps": within_v3_overlaps,
            "v3_eval_overlaps_vs_historical_800": v3_eval_overlaps_vs_hist_800,
            "v3_non_eval_overlaps_vs_prior_eval_224": v3_noneval_overlaps_vs_prior_eval,
            "v3_non_eval_overlaps_vs_v5_initial_384": v3_noneval_overlaps_vs_v5_initial,
            "adjacent_pageid_same_artist": adjacent_pageid_same_artist_audit,
            "perceptual_all_v3_vs_v5_initial": perc_all_vs_v5,
            "perceptual_v3_non_eval_vs_v2_eval": perc_noneval_vs_v2_eval,
            "perceptual_v3_eval_vs_all_v2": perc_eval_vs_all_v2,
            "perceptual_within_v3_cross_parent": {
                "max_cosine": max_cos_cross,
                "max_cosine_pair": max_cos_cross_pair,
                "min_mad": min_mad_cross,
                "min_mad_pair": min_mad_cross_pair,
            },
        },
        "shared_artist_cross_split": shared_artist_cross_split,
        "convergence_stats": {
            "total_parents": len(parent_nat768),
            "converged_count": converged_count,
            "failed_count": len(parent_nat768) - converged_count,
            "attempt_histogram": {str(k): int(v) for k, v in sorted(attempt_hist.items())},
            "iterations_mean": sum(all_ctrl_iters) / len(all_ctrl_iters),
            "iterations_max": max(all_ctrl_iters),
        },
        "dev_rgb_merkle_sha256": dev_rgb_merkle,
        "v5_eval_rgb_merkle_sha256": v5_eval_rgb_merkle,
        "splits": splits_audit,
        "dev_448_vs_768_flips": dev_448_vs_768,
        "preprocessor_verification": proc_summary,
        "tarballs": tarballs,
        "gate_verdict_allowed": False,
    }
    _write_json_lf(audit_out, audit)
    return audit


_RECONSTRUCT_TASKS = ("natural_768", "controlled_768", "natural_448", "controlled_448")


def reconstruct_from_manifest(
    manifest_path: Path,
    cache_root: Path,
    *,
    raw_cache_dirs: Sequence[Path] = (),
    splits: Sequence[str] | None = None,
    tasks: Sequence[str] | None = None,
    fetch_missing_raw: bool = True,
    sleep_sec: float = 0.15,
    download_fn=None,
) -> dict[str, Any]:
    """Reconstruct dataset PNGs deterministically from a frozen manifest and verify RGB SHA-256, oracles, and Merkle roots."""
    import numpy as np
    from PIL import Image, ImageOps

    manifest_path = Path(manifest_path)
    cache_root = Path(cache_root)
    manifest_sha256 = _sha256_file(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    seed = int(manifest["seed"])
    stimulus_version = str(manifest.get("stimulus_version", "v2"))
    image_side_main = int(manifest.get("image_side_main", IMAGE_SIDE_MAIN))
    image_side_dev_small = int(manifest.get("image_side_dev_small", IMAGE_SIDE_DEV_SMALL))

    all_entries: list[dict[str, Any]] = list(manifest["entries"])
    cache_root_resolved = cache_root.resolve()

    def _safe_cache_output_path(relpath_val: Any) -> Path:
        if not isinstance(relpath_val, str) or not relpath_val.strip():
            raise ValueError(f"Invalid empty relpath in manifest: {relpath_val!r}")
        rel_p = Path(relpath_val)
        if rel_p.is_absolute() or rel_p.drive or rel_p.root:
            raise ValueError(f"Absolute relpath not allowed in manifest: {relpath_val!r}")
        resolved = (cache_root / rel_p).resolve()
        try:
            resolved.relative_to(cache_root_resolved)
        except ValueError as exc:
            raise ValueError(
                f"Manifest relpath escapes cache_root ({cache_root_resolved}): {relpath_val!r}"
            ) from exc
        if resolved == cache_root_resolved:
            raise ValueError(f"Manifest relpath must point to a file inside cache_root: {relpath_val!r}")
        return resolved

    for e in all_entries:
        _safe_cache_output_path(e.get("relpath"))

    split_filter = set(splits) if splits else None
    task_filter = set(tasks) if tasks else None
    selected = [
        e
        for e in all_entries
        if (split_filter is None or str(e["split"]) in split_filter)
        and (task_filter is None or str(e["task"]) in task_filter)
    ]
    if not selected:
        raise ValueError("No manifest entries matched the requested splits/tasks filters")

    all_by_parent_task: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    full_child_ids_by_split_task: dict[tuple[str, str], set[str]] = defaultdict(set)
    for e in all_entries:
        all_by_parent_task[str(e["parent_id"])][str(e["task"])] = e
        full_child_ids_by_split_task[(str(e["split"]), str(e["task"]))].add(str(e["child_id"]))

    selected_by_parent: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e in selected:
        selected_by_parent[str(e["parent_id"])].append(e)

    raw_dir = cache_root / "raw"
    search_dirs: list[Path] = []
    seen_dirs: set[Path] = set()
    for d in (raw_dir, *(Path(p) for p in raw_cache_dirs)):
        key = d.resolve()
        if key not in seen_dirs:
            seen_dirs.add(key)
            search_dirs.append(d)

    full_scan_done = False
    scanned_sha_to_path: dict[str, Path] = {}

    def _find_local_raw(pageid: int, stratum: str, expected_sha: str) -> tuple[Path | None, list[Path]]:
        mismatched: list[Path] = []
        checked: set[Path] = set()
        for d in search_dirs:
            if not d.is_dir():
                continue
            for pattern in (
                f"{pageid}_*",
                f"{stratum}_{pageid}.*",
                f"{stratum}_{pageid}_*",
                f"*_{pageid}.*",
                f"*_{pageid}_*",
            ):
                for cand in sorted(d.glob(pattern)):
                    if not cand.is_file() or cand in checked:
                        continue
                    checked.add(cand)
                    got_sha = _sha256_file(cand)
                    scanned_sha_to_path[got_sha] = cand
                    if got_sha == expected_sha:
                        return cand, mismatched
                    mismatched.append(cand)
        nonlocal full_scan_done
        cached = scanned_sha_to_path.get(expected_sha)
        if cached is not None and cached.is_file() and _sha256_file(cached) == expected_sha:
            return cached, mismatched
        if not full_scan_done:
            for d in search_dirs:
                if not d.is_dir():
                    continue
                for cand in sorted(d.iterdir()):
                    if not cand.is_file() or cand in checked:
                        continue
                    checked.add(cand)
                    got_sha = _sha256_file(cand)
                    scanned_sha_to_path.setdefault(got_sha, cand)
            full_scan_done = True
        cached = scanned_sha_to_path.get(expected_sha)
        if cached is not None and cached.is_file() and _sha256_file(cached) == expected_sha:
            return cached, mismatched
        return None, mismatched

    def _read_and_check_png(png_path: Path, entry: Mapping[str, Any]) -> tuple[bool, str]:
        if not png_path.is_file():
            return False, ""
        try:
            with Image.open(png_path) as im_chk:
                arr = np.asarray(im_chk.convert("RGB"), dtype=np.uint8)
        except Exception:  # noqa: BLE001
            return False, ""
        rgb_sha = _sha256_bytes(arr.tobytes())
        if rgb_sha != str(entry["rgb_sha256"]):
            return False, rgb_sha
        if preflight.quadrant_pixel_features(arr) != entry["oracles"]:
            return False, rgb_sha
        return True, rgb_sha

    rgb_hashes_by_split_task: dict[str, dict[str, dict[str, str]]] = defaultdict(lambda: defaultdict(dict))
    reused_entries = 0
    rebuilt_entries = 0
    downloaded_raw_files = 0

    for parent_id in sorted(selected_by_parent):
        p_entries = selected_by_parent[parent_id]
        reuse_checks: list[tuple[dict[str, Any], bool, str]] = []
        for e in p_entries:
            out_path = _safe_cache_output_path(e["relpath"])
            ok, rgb_sha = _read_and_check_png(out_path, e)
            reuse_checks.append((e, ok, rgb_sha))
        if all(ok for _, ok, _ in reuse_checks):
            for e, _, rgb_sha in reuse_checks:
                rgb_hashes_by_split_task[str(e["split"])][str(e["task"])][str(e["child_id"])] = rgb_sha
                reused_entries += 1
            continue

        sample = p_entries[0]
        pageid = int(sample["wikimedia_pageid"])
        stratum = str(sample.get("stratum", "item"))
        expected_raw_sha = str(sample["raw_file_sha256"])
        raw_path, mismatched_paths = _find_local_raw(pageid, stratum, expected_raw_sha)
        if raw_path is None:
            if not fetch_missing_raw:
                if mismatched_paths:
                    raise RuntimeError(
                        f"Local raw file SHA-256 mismatch for {parent_id} (pageid={pageid}); "
                        f"expected {expected_raw_sha}, checked {[str(p) for p in mismatched_paths]}"
                    )
                raise FileNotFoundError(
                    f"Raw file matching sha256={expected_raw_sha} not found for {parent_id} (pageid={pageid}) "
                    f"under {[str(d) for d in search_dirs]}"
                )
            dl_url = str(sample.get("download_url") or "")
            if not dl_url:
                raise RuntimeError(f"Missing download_url in manifest for {parent_id} (pageid={pageid})")
            mime = str(sample.get("mime", "")).lower()
            dl_kind = str(sample.get("download_kind", ""))
            ext = ".png" if mime == "image/png" else ".jpg"
            url_base = dl_url.lower().split("?")[0]
            if dl_kind.startswith("thumb_") and ".jpg" in url_base:
                ext = ".jpg"
            elif url_base.endswith(".png"):
                ext = ".png"
            if sleep_sec > 0:
                time.sleep(sleep_sec)
            if download_fn is not None:
                raw_bytes = download_fn(dl_url)
            else:
                raw_bytes = _http_get_bytes(dl_url, timeout=30.0, max_retries=4)
            actual_raw_sha = _sha256_bytes(raw_bytes)
            if actual_raw_sha != expected_raw_sha:
                raise RuntimeError(
                    f"Downloaded raw file SHA-256 mismatch for {parent_id} (pageid={pageid}): "
                    f"got {actual_raw_sha} != expected {expected_raw_sha}"
                )
            raw_dir.mkdir(parents=True, exist_ok=True)
            candidates = (
                raw_dir / f"{stratum}_{pageid}{ext}",
                raw_dir / f"{stratum}_{pageid}_{expected_raw_sha[:12]}{ext}",
                raw_dir / f"{stratum}_{pageid}_{expected_raw_sha}{ext}",
            )
            raw_path = None
            for cand in candidates:
                if os.path.lexists(cand):
                    if cand.is_file() and not cand.is_symlink() and _sha256_file(cand) == expected_raw_sha:
                        raw_path = cand
                        break
                    continue
                tmp_path: Path | None = None
                try:
                    with tempfile.NamedTemporaryFile(
                        mode="wb",
                        dir=raw_dir,
                        prefix=f".{cand.name}.",
                        delete=False,
                    ) as tmp_file:
                        tmp_path = Path(tmp_file.name)
                        tmp_file.write(raw_bytes)
                    os.replace(tmp_path, cand)
                    tmp_path = None
                    raw_path = cand
                    break
                finally:
                    if tmp_path is not None:
                        tmp_path.unlink(missing_ok=True)
            if raw_path is None:
                raise RuntimeError(
                    f"Unable to place verified raw file for {parent_id} (pageid={pageid}): "
                    f"all candidate paths collided with differing or non-regular entries "
                    f"{[str(c) for c in candidates]}"
                )
            scanned_sha_to_path[actual_raw_sha] = raw_path
            downloaded_raw_files += 1

        crop_sq = load_validated_srgb_rgb(
            raw_path,
            side=None,
            min_side=image_side_main,
            max_aspect=MAX_ASPECT_RATIO,
            center_square=True,
        )
        if bool(sample.get("mirrored", False)):
            crop_sq = ImageOps.mirror(crop_sq)
        crop_sq.info.pop("icc_profile", None)
        nat_768 = crop_sq.resize((image_side_main, image_side_main), Image.Resampling.BICUBIC)
        nat_768.info.pop("icc_profile", None)

        requested_tasks = {str(e["task"]) for e in p_entries}
        rendered: dict[str, Any] = {}
        if "natural_768" in requested_tasks:
            rendered["natural_768"] = nat_768
        if "natural_448" in requested_tasks:
            nat_448 = crop_sq.resize((image_side_dev_small, image_side_dev_small), Image.Resampling.BICUBIC)
            nat_448.info.pop("icc_profile", None)
            rendered["natural_448"] = nat_448
        if "controlled_768" in requested_tasks or "controlled_448" in requested_tasks:
            ctrl768_entry = all_by_parent_task[parent_id].get("controlled_768")
            if ctrl768_entry is None:
                raise RuntimeError(f"Missing controlled_768 manifest entry for parent_id={parent_id}")
            edit_meta = ctrl768_entry.get("edit_meta") or {}
            assigned_perm = dict(
                edit_meta.get("assigned_permutation")
                or {f: ctrl768_entry["oracles"][f]["argmax"] for f in FEATURES}
            )
            ctrl_768, _, _ = build_controlled_stimulus(
                nat_768,
                assigned_perm,
                str(ctrl768_entry["margin_tier"]),
                parent_id,
                seed,
                stimulus_version=stimulus_version,
            )
            if "controlled_768" in requested_tasks:
                rendered["controlled_768"] = ctrl_768
            if "controlled_448" in requested_tasks:
                ctrl_448 = ctrl_768.resize((image_side_dev_small, image_side_dev_small), Image.Resampling.BICUBIC)
                ctrl_448.info.pop("icc_profile", None)
                rendered["controlled_448"] = ctrl_448

        for e in p_entries:
            task = str(e["task"])
            split = str(e["split"])
            child_id = str(e["child_id"])
            out_path = _safe_cache_output_path(e["relpath"])
            _save_lossless_png(rendered[task], out_path)
            with Image.open(out_path) as im_chk:
                arr = np.asarray(im_chk.convert("RGB"), dtype=np.uint8)
            rgb_sha = _sha256_bytes(arr.tobytes())
            if rgb_sha != str(e["rgb_sha256"]):
                out_path.unlink(missing_ok=True)
                raise RuntimeError(
                    f"Reconstructed RGB SHA-256 mismatch for {child_id} ({task}): "
                    f"got {rgb_sha} != expected {e['rgb_sha256']}"
                )
            oracle = preflight.quadrant_pixel_features(arr)
            if oracle != e["oracles"]:
                out_path.unlink(missing_ok=True)
                raise RuntimeError(
                    f"Reconstructed oracle mismatch for {child_id} ({task}): "
                    f"got {oracle} != expected {e['oracles']}"
                )
            rgb_hashes_by_split_task[split][task][child_id] = rgb_sha
            rebuilt_entries += 1

    verified_merkle_roots: dict[str, dict[str, str]] = {}
    is_unfiltered = split_filter is None and task_filter is None
    for split_name, merkle_field in (
        ("dev", "dev_rgb_merkle_sha256"),
        ("v5_eval", "v5_eval_rgb_merkle_sha256"),
    ):
        expected_map = manifest.get(merkle_field)
        manifest_tasks_for_split = sorted(
            {t for (sp, t), ids in full_child_ids_by_split_task.items() if sp == split_name and ids}
        )
        if is_unfiltered and isinstance(expected_map, Mapping):
            extra_tasks = sorted(set(expected_map.keys()) - set(manifest_tasks_for_split))
            if extra_tasks:
                raise RuntimeError(
                    f"Unfiltered reconstruction skipped Merkle verification for {merkle_field} extra task(s): "
                    f"{extra_tasks}"
                )
        for task_name in manifest_tasks_for_split:
            full_ids = full_child_ids_by_split_task[(split_name, task_name)]
            got_map = rgb_hashes_by_split_task.get(split_name, {}).get(task_name, {})
            must_verify = (
                (set(got_map.keys()) == full_ids)
                or is_unfiltered
                or (
                    (split_filter is None or split_name in split_filter)
                    and (task_filter is None or task_name in task_filter)
                )
            )
            if not must_verify:
                continue
            if set(got_map.keys()) != full_ids:
                raise RuntimeError(
                    f"Incomplete entries for Merkle verification of {merkle_field}[{task_name!r}]: "
                    f"got {len(got_map)}/{len(full_ids)} entries"
                )
            expected_root = expected_map.get(task_name) if isinstance(expected_map, Mapping) else None
            if not isinstance(expected_root, str) or not expected_root:
                raise RuntimeError(
                    f"Manifest missing {merkle_field}[{task_name!r}] required for Merkle verification"
                )
            actual_root = canonical_rgb_merkle_sha256(got_map)
            if actual_root != expected_root:
                raise RuntimeError(
                    f"Merkle SHA-256 mismatch for {merkle_field}[{task_name}]: "
                    f"got {actual_root} != expected {expected_root}"
                )
            verified_merkle_roots.setdefault(merkle_field, {})[task_name] = actual_root

    return {
        "manifest_sha256": manifest_sha256,
        "cache_root": str(cache_root),
        "total_requested": len(selected),
        "rebuilt_entries": rebuilt_entries,
        "reused_entries": reused_entries,
        "downloaded_raw_files": downloaded_raw_files,
        "verified_merkle_roots": verified_merkle_roots,
        "gate_verdict_allowed": False,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_fetch = sub.add_parser("fetch", help="Download raw CC0/PD candidate photos excluding initial V5")
    p_fetch.add_argument("--cache-root", type=Path, default=DEFAULT_CACHE_ROOT)
    p_fetch.add_argument("--initial-manifest", type=Path, default=DEFAULT_INITIAL_MANIFEST)
    p_fetch.add_argument("--initial-processed-dir", type=Path, default=DEFAULT_INITIAL_PROCESSED_DIR)
    p_fetch.add_argument("--target-per-stratum", type=int, default=215)
    p_fetch.add_argument("--max-per-artist", type=int, default=2)
    p_fetch.add_argument("--iiurlwidth", type=int, default=DEFAULT_IIURLWIDTH)
    p_fetch.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p_fetch.add_argument("--sleep-sec", type=float, default=0.15)

    p_build = sub.add_parser("build", help="Build V5-07 768x768 dataset, verify processors, emit manifest + audit")
    p_build.add_argument("--stimulus-version", choices=STIMULUS_VERSIONS, default="v1")
    p_build.add_argument("--cache-root", type=Path, default=None)
    p_build.add_argument("--source-manifest", type=Path, default=DEFAULT_MANIFEST_OUT)
    p_build.add_argument("--raw-cache-root", type=Path, default=None)
    p_build.add_argument("--initial-manifest", type=Path, default=DEFAULT_INITIAL_MANIFEST)
    p_build.add_argument("--initial-processed-dir", type=Path, default=DEFAULT_INITIAL_PROCESSED_DIR)
    p_build.add_argument("--manifest-out", type=Path, default=None)
    p_build.add_argument("--audit-out", type=Path, default=None)
    p_build.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p_build.add_argument("--cosine-threshold", type=float, default=COSINE_SIM_MAX)
    p_build.add_argument("--mean-abs-diff-threshold", type=float, default=MEAN_ABS_DIFF_MIN)
    p_build.add_argument("--skip-tarballs", action="store_true")

    p_fetch_v3 = sub.add_parser("fetch-v3", help="Download additional CC0 candidates into colab_v5_v3 excluding all 800 historical parents")
    p_fetch_v3.add_argument("--cache-root", type=Path, default=DEFAULT_V3_CACHE_ROOT)
    p_fetch_v3.add_argument("--base-ledger", type=Path, default=DEFAULT_CACHE_ROOT / "raw_candidates.json")
    p_fetch_v3.add_argument("--initial-manifest", type=Path, default=DEFAULT_INITIAL_MANIFEST)
    p_fetch_v3.add_argument("--initial-processed-dir", type=Path, default=DEFAULT_INITIAL_PROCESSED_DIR)
    p_fetch_v3.add_argument("--v2-manifest", type=Path, default=DEFAULT_V2_MANIFEST_OUT)
    p_fetch_v3.add_argument("--target-new-per-stratum", type=int, default=160)
    p_fetch_v3.add_argument("--max-per-artist", type=int, default=2)
    p_fetch_v3.add_argument("--iiurlwidth", type=int, default=DEFAULT_IIURLWIDTH)
    p_fetch_v3.add_argument("--seed", type=int, default=DEFAULT_V3_SEED)
    p_fetch_v3.add_argument("--sleep-sec", type=float, default=0.15)

    p_build_v3 = sub.add_parser("build-v3", help="Build pre-split deduplicated V5-07 v3 dataset (v2 stimuli)")
    p_build_v3.add_argument("--cache-root", type=Path, default=DEFAULT_V3_CACHE_ROOT)
    p_build_v3.add_argument("--base-ledger", type=Path, default=DEFAULT_CACHE_ROOT / "raw_candidates.json")
    p_build_v3.add_argument("--extra-ledger", type=Path, default=None)
    p_build_v3.add_argument("--initial-manifest", type=Path, default=DEFAULT_INITIAL_MANIFEST)
    p_build_v3.add_argument("--initial-processed-dir", type=Path, default=DEFAULT_INITIAL_PROCESSED_DIR)
    p_build_v3.add_argument("--v2-manifest", type=Path, default=DEFAULT_V2_MANIFEST_OUT)
    p_build_v3.add_argument("--v2-cache-root", type=Path, default=DEFAULT_V2_CACHE_ROOT)
    p_build_v3.add_argument("--commons-cache", type=Path, default=None)
    p_build_v3.add_argument("--dedup-commons-api", action=argparse.BooleanOptionalAction, default=True)
    p_build_v3.add_argument("--manifest-out", type=Path, default=DEFAULT_V3_MANIFEST_OUT)
    p_build_v3.add_argument("--audit-out", type=Path, default=DEFAULT_V3_AUDIT_OUT)
    p_build_v3.add_argument("--seed", type=int, default=DEFAULT_V3_SEED)
    p_build_v3.add_argument("--cosine-threshold", type=float, default=COSINE_SIM_MAX)
    p_build_v3.add_argument("--mean-abs-diff-threshold", type=float, default=MEAN_ABS_DIFF_MIN)
    p_build_v3.add_argument("--skip-tarballs", action="store_true")

    p_recon = sub.add_parser(
        "reconstruct-from-manifest",
        help="Reconstruct dataset PNGs from a frozen manifest and verify raw SHA-256, RGB SHA-256, oracles, and Merkle roots",
    )
    p_recon.add_argument("--manifest", type=Path, default=DEFAULT_V3_MANIFEST_OUT)
    p_recon.add_argument("--cache-root", type=Path, required=True)
    p_recon.add_argument("--raw-cache-dirs", type=Path, nargs="*", default=())
    p_recon.add_argument("--splits", nargs="*", choices=tuple(SPLIT_PARENT_TARGETS), default=None)
    p_recon.add_argument("--tasks", nargs="*", choices=_RECONSTRUCT_TASKS, default=None)
    p_recon.add_argument("--no-fetch-missing-raw", action="store_true")
    p_recon.add_argument("--sleep-sec", type=float, default=0.15)

    args = parser.parse_args(argv)
    if args.cmd == "reconstruct-from-manifest":
        result = reconstruct_from_manifest(
            args.manifest,
            args.cache_root,
            raw_cache_dirs=args.raw_cache_dirs,
            splits=args.splits,
            tasks=args.tasks,
            fetch_missing_raw=not args.no_fetch_missing_raw,
            sleep_sec=args.sleep_sec,
        )
        print(json.dumps(result, indent=2, ensure_ascii=False))
    elif args.cmd == "fetch-v3":
        ledger = fetch_v3_candidates(
            args.cache_root,
            base_ledger_path=args.base_ledger,
            initial_manifest=args.initial_manifest,
            initial_processed_dir=args.initial_processed_dir,
            v2_manifest=args.v2_manifest,
            target_new_per_stratum=args.target_new_per_stratum,
            max_per_artist=args.max_per_artist,
            iiurlwidth=args.iiurlwidth,
            seed=args.seed,
            sleep_sec=args.sleep_sec,
        )
        print(
            json.dumps(
                {
                    "stratum_counts": ledger["stratum_counts"],
                    "rejected_counts": ledger["rejected_counts"],
                    "total_new_candidates": len(ledger["candidates"]),
                    "query_failures": len(ledger["query_failures"]),
                },
                indent=2,
                ensure_ascii=False,
            )
        )
    elif args.cmd == "build-v3":
        audit = build_v3_dataset(
            args.cache_root,
            args.manifest_out,
            args.audit_out,
            base_ledger_path=args.base_ledger,
            extra_ledger_path=args.extra_ledger,
            initial_manifest=args.initial_manifest,
            initial_processed_dir=args.initial_processed_dir,
            v2_manifest=args.v2_manifest,
            v2_cache_root=args.v2_cache_root,
            commons_cache_path=args.commons_cache,
            dedup_commons_api=args.dedup_commons_api,
            seed=args.seed,
            cosine_threshold=args.cosine_threshold,
            mean_abs_diff_threshold=args.mean_abs_diff_threshold,
            skip_tarballs=args.skip_tarballs,
        )
        print(
            json.dumps(
                {
                    "dataset_id": audit["dataset_id"],
                    "manifest_sha256": audit["manifest_sha256"],
                    "total_parents": audit["total_parents"],
                    "total_entries": audit["total_entries"],
                    "reused_v2_train_dev_smoke_summary": audit["reused_v2_train_dev_smoke_summary"],
                    "cluster_dedup_audit": audit["cluster_dedup_audit"],
                    "disjointness_audit": audit["disjointness_audit"],
                    "dev_rgb_merkle_sha256": audit["dev_rgb_merkle_sha256"],
                    "v5_eval_rgb_merkle_sha256": audit["v5_eval_rgb_merkle_sha256"],
                    "convergence_stats": audit["convergence_stats"],
                    "preprocessor_verification": audit["preprocessor_verification"],
                },
                indent=2,
                ensure_ascii=False,
            )
        )
    elif args.cmd == "fetch":
        ledger = fetch_candidates(
            args.cache_root,
            initial_manifest=args.initial_manifest,
            initial_processed_dir=args.initial_processed_dir,
            target_per_stratum=args.target_per_stratum,
            max_per_artist=args.max_per_artist,
            iiurlwidth=args.iiurlwidth,
            seed=args.seed,
            sleep_sec=args.sleep_sec,
        )
        print(
            json.dumps(
                {
                    "stratum_counts": ledger["stratum_counts"],
                    "rejected_counts": ledger["rejected_counts"],
                    "total_candidates": len(ledger["candidates"]),
                    "query_failures": len(ledger["query_failures"]),
                },
                indent=2,
                ensure_ascii=False,
            )
        )
    elif args.stimulus_version == "v2":
        audit = build_v2_from_source_manifest(
            args.cache_root if args.cache_root is not None else DEFAULT_V2_CACHE_ROOT,
            args.manifest_out if args.manifest_out is not None else DEFAULT_V2_MANIFEST_OUT,
            args.audit_out if args.audit_out is not None else DEFAULT_V2_AUDIT_OUT,
            source_manifest=args.source_manifest,
            raw_cache_root=args.raw_cache_root,
            initial_manifest=args.initial_manifest,
            initial_processed_dir=args.initial_processed_dir,
            seed=args.seed,
            cosine_threshold=args.cosine_threshold,
            mean_abs_diff_threshold=args.mean_abs_diff_threshold,
            skip_tarballs=True if not args.cache_root else args.skip_tarballs,
        )
        print(
            json.dumps(
                {
                    "dataset_id": audit["dataset_id"],
                    "manifest_sha256": audit["manifest_sha256"],
                    "total_parents": audit["total_parents"],
                    "total_entries": audit["total_entries"],
                    "convergence_stats": audit["convergence_stats"],
                    "v1_natural_reuse_check": audit["v1_natural_reuse_check"],
                    "dev_rgb_merkle_sha256": audit["dev_rgb_merkle_sha256"],
                    "disjointness_audit": audit["disjointness_audit"],
                    "dev_448_vs_768_flips": audit["dev_448_vs_768_flips"],
                    "preprocessor_verification": audit["preprocessor_verification"],
                },
                indent=2,
                ensure_ascii=False,
            )
        )
    else:
        audit = build_dataset(
            args.cache_root if args.cache_root is not None else DEFAULT_CACHE_ROOT,
            args.manifest_out if args.manifest_out is not None else DEFAULT_MANIFEST_OUT,
            args.audit_out if args.audit_out is not None else DEFAULT_AUDIT_OUT,
            initial_manifest=args.initial_manifest,
            initial_processed_dir=args.initial_processed_dir,
            seed=args.seed,
            cosine_threshold=args.cosine_threshold,
            mean_abs_diff_threshold=args.mean_abs_diff_threshold,
            skip_tarballs=args.skip_tarballs,
        )
        print(
            json.dumps(
                {
                    "manifest_sha256": audit["manifest_sha256"],
                    "total_parents": audit["total_parents"],
                    "total_entries": audit["total_entries"],
                    "disjointness_audit": audit["disjointness_audit"],
                    "dev_448_vs_768_flips": audit["dev_448_vs_768_flips"],
                    "preprocessor_verification": audit["preprocessor_verification"],
                    "tarballs": audit["tarballs"],
                },
                indent=2,
                ensure_ascii=False,
            )
        )


if __name__ == "__main__":
    main()
