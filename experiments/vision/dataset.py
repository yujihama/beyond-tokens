"""Collect CC0/PD Wikimedia Commons photos and build the V5-02 parent-disjoint manifest."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import io
import json
import math
from pathlib import Path
import random
import re
import tempfile
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

from experiments.vision import preflight

DEFAULT_CACHE_ROOT = Path.home() / ".cache" / "beyond-tokens-vision-data"
DEFAULT_MANIFEST = Path(__file__).with_name("v5_manifest.json")
DEFAULT_AUDIT = Path(__file__).resolve().parents[2] / "results" / "vision" / "v5_study" / "dataset_audit.json"
DEFAULT_SEED = 2026122904

COMMONS_API = "https://commons.wikimedia.org/w/api.php"
USER_AGENT = "beyond-tokens-research/1.0 (https://github.com/yujihama/beyond-tokens; research dataset builder)"
ALLOWED_LICENSES = frozenset({"CC0", "Public domain", "PD"})
ALLOWED_MIMES = frozenset({"image/jpeg", "image/png"})
STRATA = ("indoor", "street", "nature")
IMAGE_SIDE = preflight.IMAGE_SIDE
QUADRANTS = preflight.QUADRANTS
FEATURES = preflight.FEATURES

SPLIT_PARENT_TARGETS: dict[str, dict[str, int]] = {
    "smoke": {"indoor": 11, "street": 11, "nature": 10},
    "train": {"indoor": 43, "street": 43, "nature": 42},
    "dev": {"indoor": 43, "street": 43, "nature": 42},
    "v5_eval": {"indoor": 32, "street": 32, "nature": 32},
}
SPLIT_CHILD1_TARGETS: dict[str, dict[str, int]] = {
    "smoke": {"indoor": 0, "street": 0, "nature": 0},
    "train": {"indoor": 43, "street": 43, "nature": 42},
    "dev": {"indoor": 11, "street": 11, "nature": 10},
    "v5_eval": {"indoor": 11, "street": 11, "nature": 10},
}
STRATUM_PARENT_TOTALS: dict[str, int] = {
    s: sum(SPLIT_PARENT_TARGETS[sp][s] for sp in SPLIT_PARENT_TARGETS) for s in STRATA
}

SEARCH_QUERIES: dict[str, tuple[str, ...]] = {
    "indoor": (
        'incategory:"CC-Zero" intitle:interior filemime:jpeg',
        'incategory:"CC-Zero" intitle:room filemime:jpeg',
        'incategory:"CC-Zero" intitle:kitchen filemime:jpeg',
        'incategory:"CC-Zero" intitle:library filemime:jpeg',
        'incategory:"CC-Zero" intitle:lobby filemime:jpeg',
        'incategory:"CC-Zero" intitle:hallway filemime:jpeg',
        'incategory:"CC-Zero" intitle:bedroom filemime:jpeg',
        'incategory:"CC-Zero" intitle:dining filemime:jpeg',
        'incategory:"CC-Zero" intitle:cafe filemime:jpeg',
        'incategory:"CC-Zero" intitle:museum filemime:jpeg',
        'incategory:"CC-Zero" intitle:office filemime:jpeg',
        'incategory:"CC-Zero" intitle:classroom filemime:jpeg',
    ),
    "street": (
        'incategory:"CC-Zero" intitle:street filemime:jpeg',
        'incategory:"CC-Zero" intitle:alley filemime:jpeg',
        'incategory:"CC-Zero" intitle:sidewalk filemime:jpeg',
        'incategory:"CC-Zero" intitle:crosswalk filemime:jpeg',
        'incategory:"CC-Zero" intitle:avenue filemime:jpeg',
        'incategory:"CC-Zero" intitle:boulevard filemime:jpeg',
        'incategory:"CC-Zero" intitle:plaza filemime:jpeg',
        'incategory:"CC-Zero" intitle:intersection filemime:jpeg',
        'incategory:"CC-Zero" intitle:market filemime:jpeg',
        'incategory:"CC-Zero" intitle:road filemime:jpeg',
        'incategory:"CC-Zero" intitle:bridge filemime:jpeg',
        'incategory:"CC-Zero" intitle:station filemime:jpeg',
    ),
    "nature": (
        'incategory:"CC-Zero" intitle:forest filemime:jpeg',
        'incategory:"CC-Zero" intitle:mountain filemime:jpeg',
        'incategory:"CC-Zero" intitle:river filemime:jpeg',
        'incategory:"CC-Zero" intitle:meadow filemime:jpeg',
        'incategory:"CC-Zero" intitle:lake filemime:jpeg',
        'incategory:"CC-Zero" intitle:valley filemime:jpeg',
        'incategory:"CC-Zero" intitle:waterfall filemime:jpeg',
        'incategory:"CC-Zero" intitle:trail filemime:jpeg',
        'incategory:"CC-Zero" intitle:woods filemime:jpeg',
        'incategory:"CC-Zero" intitle:beach filemime:jpeg',
        'incategory:"CC-Zero" intitle:canyon filemime:jpeg',
        'incategory:"CC-Zero" intitle:garden filemime:jpeg',
    ),
}

_NON_PHOTO_RE = re.compile(
    r"\b("
    r"logo|icon|diagram|chart|graph|plot|map|flag|coat[_\s]+of[_\s]+arms|"
    r"seal|emblem|symbol|banner|button|vector|svg|screenshot|screencap|"
    r"blueprint|floor[_\s]?plan|schema|formula|equation|poster|flyer|"
    r"scan|scanned|manuscript|document|book|page|letter|certificate|"
    r"receipt|ticket|newspaper|magazine|cover|label|stamp|coin|banknote|"
    r"medal|painting|drawing|sketch|illustration|engraving|etching|cartoon|"
    r"comic|watercolor|lithograph|woodcut|herbarium|specimen|plaque|"
    r"signboard|billboard|collage|panorama|panoramic|photosphere|360|"
    r"black[_\s]+and[_\s]+white|monochrome|b&w|sepia|grayscale|greyscale|"
    r"archive|historical|vintage|postcard|aerial|satellite|infrared|xray|"
    r"x-ray|microscop|macro|render|cgi|3d|mockup|template|pattern|texture|"
    r"wallpaper|collage|montage|grid|comparison|before[_\s]+and[_\s]+after"
    r")\b",
    re.IGNORECASE,
)
_OLD_YEAR_RE = re.compile(r"\b(1[78]\d{2}|19[0-7]\d)\b")
_NON_PHOTO_CAT_RE = re.compile(
    r"(black and white|monochrome|sepia|paintings|drawings|illustrations|"
    r"diagrams|maps|logos|coats of arms|flags|scans|stamps|coins|"
    r"postcards|aerial photographs|panoramic|360-degree|photospheres|"
    r"vintage photographs|historic photographs|screenshots|plaque|signs|"
    r"engraving|etching|lithograph|herbarium|specimens|posters|book covers)",
    re.IGNORECASE,
)
_HTML_TAG_RE = re.compile(r"<[^>]+>")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json_lf(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        newline="\n",
        dir=path.parent,
        prefix=f".{path.name}.",
        delete=False,
    ) as tmp:
        tmp.write(text)
        tmp_path = Path(tmp.name)
    tmp_path.replace(path)


def _strip_html(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    return re.sub(r"\s+", " ", _HTML_TAG_RE.sub(" ", value)).strip()


def normalize_title_stem(title: str) -> str:
    stem = re.sub(r"^File:", "", title, flags=re.IGNORECASE)
    stem = re.sub(r"\.[^.]+$", "", stem)
    stem = re.sub(r"\([^)]*\)", " ", stem)
    stem = re.sub(r"\b(img|dsc|dscf|dscn|pxl|sam|mg|p\d+|photo|pic|image)[_\s-]*\d*\b", " ", stem, flags=re.IGNORECASE)
    stem = re.sub(r"\b\d{4}[-_]\d{2}[-_]\d{2}\b", " ", stem)
    stem = re.sub(r"\b\d+\b", " ", stem)
    stem = re.sub(r"[^a-z0-9]+", " ", stem.lower()).strip()
    return stem


def _is_non_photo_metadata(title: str, categories: str) -> bool:
    if _NON_PHOTO_RE.search(title) or _OLD_YEAR_RE.search(title):
        return True
    if categories and _NON_PHOTO_CAT_RE.search(categories):
        return True
    return False


def _http_get_bytes(url: str, *, timeout: float = 30.0, max_retries: int = 5) -> bytes:
    headers = {"User-Agent": USER_AGENT}
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            last_exc = exc
            if exc.code in (429, 500, 502, 503, 504) and attempt + 1 < max_retries:
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                try:
                    wait = float(retry_after) if retry_after is not None else 2.0 * (2**attempt)
                except ValueError:
                    wait = 2.0 * (2**attempt)
                wait = min(max(wait, 1.0), 60.0)
                print(f"[retry] HTTP {exc.code} for {url[:80]}... sleeping {wait:.1f}s", flush=True)
                time.sleep(wait)
                continue
            raise
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_exc = exc
            if attempt + 1 < max_retries:
                wait = min(2.0 * (2**attempt), 30.0)
                print(f"[retry] {type(exc).__name__} for {url[:80]}... sleeping {wait:.1f}s", flush=True)
                time.sleep(wait)
                continue
            raise
    assert last_exc is not None
    raise last_exc


def _api_query(params: dict[str, str]) -> dict[str, Any]:
    url = COMMONS_API + "?" + urllib.parse.urlencode(params)
    raw = _http_get_bytes(url, timeout=25.0, max_retries=5)
    return json.loads(raw.decode("utf-8"))


def _decode_full_srgb_rgb(image_path: Path):
    """Validate via preflight._load_resized_rgb and return full-resolution sRGB PIL image."""
    from PIL import Image, ImageCms, ImageOps

    # Run the exact PR #4 validation guard (truncated ICC, 16-bit, CMYK, EXIF CS, transparency).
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
        return rgb


def _perceptual_vec16(rgb_img):
    import numpy as np
    from PIL import Image

    small = rgb_img.resize((16, 16), Image.Resampling.BILINEAR)
    return np.asarray(small, dtype=np.float64).reshape(-1)


def _is_color_photo(rgb_448) -> tuple[bool, dict[str, float]]:
    import numpy as np

    arr = np.asarray(rgb_448, dtype=np.float64)
    chroma = arr.max(axis=-1) - arr.min(axis=-1)
    mean_chroma = float(chroma.mean())
    std_rb = float((arr[..., 0] - arr[..., 2]).std())
    luma = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
    std_luma = float(luma.std())
    metrics = {
        "mean_chroma": mean_chroma,
        "std_rb": std_rb,
        "std_luma": std_luma,
    }
    ok = mean_chroma >= 10.0 and std_rb >= 6.0 and std_luma >= 18.0
    return ok, metrics


def _save_lossless_png(rgb_img, out_path: Path) -> str:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    rgb_img.save(buf, format="PNG", compress_level=6)
    data = buf.getvalue()
    with tempfile.NamedTemporaryFile(dir=out_path.parent, prefix=f".{out_path.name}.", delete=False) as tmp:
        tmp.write(data)
        tmp_path = Path(tmp.name)
    tmp_path.replace(out_path)
    return _sha256_bytes(data)


def fetch_candidates(
    cache_root: Path,
    *,
    target_per_stratum: int = 195,
    max_per_artist: int = 2,
    iiurlwidth: int = 800,
    seed: int = DEFAULT_SEED,
    sleep_sec: float = 0.15,
) -> dict[str, Any]:
    """Query Wikimedia Commons for CC0/PD real photographs and cache raw files locally."""
    raw_dir = cache_root / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = cache_root / "raw_candidates.json"

    existing: dict[str, Any] = {}
    if ledger_path.is_file():
        existing = json.loads(ledger_path.read_text(encoding="utf-8"))
    records: list[dict[str, Any]] = list(existing.get("candidates", []))
    rejected: Counter[str] = Counter(existing.get("rejected_counts", {}))
    seen_pageids: set[int] = {int(r["pageid"]) for r in records}
    seen_sha256: set[str] = {str(r["raw_file_sha256"]) for r in records}
    seen_stems: set[str] = {str(r["title_stem"]) for r in records if r.get("title_stem")}
    artist_counts: Counter[str] = Counter(
        f"{r['stratum']}::{r.get('artist_norm', '')}" for r in records if r.get("artist_norm")
    )
    stratum_counts: Counter[str] = Counter(r["stratum"] for r in records)

    rng = random.Random(seed)
    query_failures: list[dict[str, str]] = list(existing.get("query_failures", []))

    for stratum in STRATA:
        queries = list(SEARCH_QUERIES[stratum])
        rng.shuffle(queries)
        offsets = {q: 0 for q in queries}
        exhausted: set[str] = set()
        pass_idx = 0
        while stratum_counts[stratum] < target_per_stratum and len(exhausted) < len(queries) and pass_idx < 8:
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
                    if orig_w < IMAGE_SIDE or orig_h < IMAGE_SIDE:
                        rejected["too_small"] += 1
                        continue
                    aspect = max(orig_w / orig_h, orig_h / orig_w)
                    if aspect > 1.75:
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
                    if thumb_url and thumb_w >= IMAGE_SIDE and thumb_h >= IMAGE_SIDE:
                        dl_url = str(thumb_url)
                        dl_kind = f"thumb_{iiurlwidth}"
                    elif orig_url and max(orig_w, orig_h) <= 2400:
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
                        _write_json_lf(
                            ledger_path,
                            {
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

        print(f"[fetch] finished stratum={stratum}: {stratum_counts[stratum]}/{target_per_stratum}", flush=True)

    ledger = {
        "seed": seed,
        "target_per_stratum": target_per_stratum,
        "max_per_artist": max_per_artist,
        "iiurlwidth": iiurlwidth,
        "stratum_counts": dict(stratum_counts),
        "rejected_counts": dict(rejected),
        "query_failures": query_failures,
        "candidates": records,
    }
    _write_json_lf(ledger_path, ledger)
    return ledger


def _make_child1_variant(full_srgb, child0_oracle: dict[str, Any], parent_id: str, attempt: int):
    """Create a deterministic same-parent off-center crop + localized quadrant edit before 448x448 resize."""
    import numpy as np
    from PIL import Image

    w, h = full_srgb.size
    rng = random.Random(f"child1::{parent_id}::{attempt}")
    crop_frac = 0.84 - 0.02 * (attempt % 3)
    cw = max(IMAGE_SIDE, int(round(w * crop_frac)))
    ch = max(IMAGE_SIDE, int(round(h * crop_frac)))
    if cw >= w and ch >= h:
        x0, y0 = 0, 0
        cw, ch = w, h
    else:
        max_x = max(0, w - cw)
        max_y = max(0, h - ch)
        # Push crop off-center into a deterministic corner quadrant.
        corners = [(0, 0), (max_x, 0), (0, max_y), (max_x, max_y)]
        cx, cy = corners[rng.randrange(4)]
        jitter_x = rng.randint(0, max(0, max_x // 4))
        jitter_y = rng.randint(0, max(0, max_y // 4))
        x0 = min(max_x, max(0, cx + (jitter_x if cx == 0 else -jitter_x)))
        y0 = min(max_y, max(0, cy + (jitter_y if cy == 0 else -jitter_y)))
    cropped = full_srgb.crop((x0, y0, x0 + cw, y0 + ch))

    arr = np.asarray(cropped, dtype=np.float32)
    ch_h, ch_w = arr.shape[:2]
    hh, hw = ch_h // 2, ch_w // 2
    q_slices = {
        "top_left": (slice(0, hh), slice(0, hw)),
        "top_right": (slice(0, hh), slice(hw, ch_w)),
        "bottom_left": (slice(hh, ch_h), slice(0, hw)),
        "bottom_right": (slice(hh, ch_h), slice(hw, ch_w)),
    }
    red_q = child0_oracle["redness"]["argmax"]
    det_q = child0_oracle["detail"]["argmax"]
    color_choices = [q for q in QUADRANTS if q != red_q]
    q_color = color_choices[rng.randrange(len(color_choices))]
    tex_choices = [q for q in QUADRANTS if q not in (det_q, q_color)] or [q for q in QUADRANTS if q != q_color]
    q_tex = tex_choices[rng.randrange(len(tex_choices))]

    # Smooth window inside each target quadrant to avoid hard seam artifacts while shifting local stats.
    def soft_mask(rs: slice, cs: slice):
        qh = rs.stop - rs.start
        qw = cs.stop - cs.start
        wy = np.clip(np.sin(np.linspace(0.0, math.pi, qh, dtype=np.float64)), 0.0, 1.0).astype(np.float32) ** 0.5
        wx = np.clip(np.sin(np.linspace(0.0, math.pi, qw, dtype=np.float64)), 0.0, 1.0).astype(np.float32) ** 0.5
        return (wy[:, None] * wx[None, :])[..., None]

    warm_strength = 18.0 + 6.0 * attempt
    luma_shift = 8.0 + 3.0 * attempt
    rs_c, cs_c = q_slices[q_color]
    mc = soft_mask(rs_c, cs_c)
    arr[rs_c, cs_c, 0] += mc[..., 0] * (warm_strength + luma_shift)
    arr[rs_c, cs_c, 1] += mc[..., 0] * (luma_shift * 0.6)
    arr[rs_c, cs_c, 2] += mc[..., 0] * (-warm_strength * 0.8 + luma_shift * 0.2)

    rs_t, cs_t = q_slices[q_tex]
    mt = soft_mask(rs_t, cs_t)
    patch = arr[rs_t, cs_t]
    mean_patch = patch.mean(axis=(0, 1), keepdims=True)
    contrast_gain = 1.24 + 0.08 * attempt
    boosted = mean_patch + (patch - mean_patch) * contrast_gain
    # Subtle alternating micro-contrast texture (1px/2px high-frequency carrier damped by mask).
    yy, xx = np.indices((rs_t.stop - rs_t.start, cs_t.stop - cs_t.start))
    micro = np.where((((yy // 2) + (xx // 2)) % 2) == 0, 4.0 + 1.5 * attempt, -(4.0 + 1.5 * attempt)).astype(np.float32)
    boosted += micro[..., None] * 0.6
    arr[rs_t, cs_t] = patch * (1.0 - mt) + boosted * mt

    if not np.isfinite(arr).all():
        raise ValueError(f"Non-finite pixel values in child_1 edit for {parent_id}")
    out_arr = np.clip(np.rint(arr), 0, 255).astype(np.uint8)
    edited_full = Image.fromarray(out_arr, mode="RGB")
    resized = edited_full.resize((IMAGE_SIDE, IMAGE_SIDE), Image.Resampling.BICUBIC)
    resized.info.pop("icc_profile", None)
    meta = {
        "crop_box": [x0, y0, x0 + cw, y0 + ch],
        "crop_frac": round(crop_frac, 4),
        "warmth_quadrant": q_color,
        "warmth_delta": warm_strength,
        "contrast_quadrant": q_tex,
        "contrast_gain": round(contrast_gain, 4),
        "attempt": attempt,
    }
    return resized, meta


def _mirror_quadrant(quad: str) -> str:
    return {
        "top_left": "top_right",
        "top_right": "top_left",
        "bottom_left": "bottom_right",
        "bottom_right": "bottom_left",
    }[quad]


def _balance_horizontal_mirrors(oracles: list[dict[str, Any]], seed: int) -> list[bool]:
    """Deterministically pick horizontal mirrors per parent to balance left vs right quadrant counts."""
    n = len(oracles)
    rng = random.Random(seed)
    mirrored = [False] * n
    counts: dict[str, Counter[str]] = {feat: Counter() for feat in FEATURES}
    for o in oracles:
        for feat in FEATURES:
            counts[feat][o[feat]["argmax"]] += 1

    def imbalance_score() -> int:
        total = 0
        for feat in FEATURES:
            c = counts[feat]
            total += abs(c["top_left"] - c["top_right"]) + abs(c["bottom_left"] - c["bottom_right"])
        return total

    order = list(range(n))
    for _ in range(3):
        rng.shuffle(order)
        improved = False
        cur = imbalance_score()
        for idx in order:
            o = oracles[idx]
            prev = mirrored[idx]
            for feat in FEATURES:
                q_old = _mirror_quadrant(o[feat]["argmax"]) if prev else o[feat]["argmax"]
                q_new = o[feat]["argmax"] if prev else _mirror_quadrant(o[feat]["argmax"])
                counts[feat][q_old] -= 1
                counts[feat][q_new] += 1
            nxt = imbalance_score()
            if nxt < cur:
                mirrored[idx] = not prev
                cur = nxt
                improved = True
            else:
                for feat in FEATURES:
                    q_old = _mirror_quadrant(o[feat]["argmax"]) if prev else o[feat]["argmax"]
                    q_new = o[feat]["argmax"] if prev else _mirror_quadrant(o[feat]["argmax"])
                    counts[feat][q_new] -= 1
                    counts[feat][q_old] += 1
        if not improved:
            break
    return mirrored


def _quadrant_distribution(oracles: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    return {
        feat: {q: sum(1 for o in oracles if o[feat]["argmax"] == q) for q in QUADRANTS}
        for feat in FEATURES
    }


def _cross_split_audit(entries: list[dict[str, Any]], vecs_by_child: dict[str, Any]) -> dict[str, Any]:
    import numpy as np

    by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e in entries:
        by_split[e["split"]].append(e)

    def overlap_count(field: str) -> int:
        seen: dict[Any, set[str]] = defaultdict(set)
        for e in entries:
            seen[e[field]].add(e["split"])
        return sum(1 for splits in seen.values() if len(splits) > 1)

    overlap = {
        "parent_id": overlap_count("parent_id"),
        "raw_file_sha256": overlap_count("raw_file_sha256"),
        "srgb_448_sha256": overlap_count("srgb_448_sha256"),
        "wikimedia_pageid": overlap_count("wikimedia_pageid"),
    }

    # Global uniqueness of srgb_448_sha256 across all children.
    srgb_hashes = [e["srgb_448_sha256"] for e in entries]
    unique_srgb = len(set(srgb_hashes))

    # Pairwise cross-split 16x16 perceptual L2 distance across child_0 (and all entries).
    split_names = list(SPLIT_PARENT_TARGETS.keys())
    min_l2 = float("inf")
    min_l2_pair: list[str] = []
    min_l2_rms = float("inf")
    max_cos = -1.0
    max_cos_pair: list[str] = []

    parent_entries = [e for e in entries if e["variant"] == "child_0"]
    for i in range(len(parent_entries)):
        ei = parent_entries[i]
        vi = vecs_by_child[ei["child_id"]]
        ni = float(np.linalg.norm(vi))
        for j in range(i + 1, len(parent_entries)):
            ej = parent_entries[j]
            if ei["split"] == ej["split"]:
                continue
            vj = vecs_by_child[ej["child_id"]]
            l2 = float(np.linalg.norm(vi - vj))
            if l2 < min_l2:
                min_l2 = l2
                min_l2_rms = l2 / math.sqrt(len(vi))
                min_l2_pair = [ei["child_id"], ej["child_id"]]
            nj = float(np.linalg.norm(vj))
            cos = float(np.dot(vi, vj) / (ni * nj)) if (ni > 0 and nj > 0) else 0.0
            if cos > max_cos:
                max_cos = cos
                max_cos_pair = [ei["child_id"], ej["child_id"]]

    # Also check all children (including child_1) across splits.
    min_l2_all = float("inf")
    min_l2_all_pair: list[str] = []
    for s_idx in range(len(split_names)):
        for t_idx in range(s_idx + 1, len(split_names)):
            la = by_split[split_names[s_idx]]
            lb = by_split[split_names[t_idx]]
            mat_a = np.stack([vecs_by_child[e["child_id"]] for e in la], axis=0)
            mat_b = np.stack([vecs_by_child[e["child_id"]] for e in lb], axis=0)
            aa = (mat_a * mat_a).sum(axis=1, keepdims=True)
            bb = (mat_b * mat_b).sum(axis=1, keepdims=True).T
            d2 = np.maximum(aa + bb - 2.0 * (mat_a @ mat_b.T), 0.0)
            flat_idx = int(np.argmin(d2))
            ai, bi = divmod(flat_idx, d2.shape[1])
            l2 = math.sqrt(float(d2[ai, bi]))
            if l2 < min_l2_all:
                min_l2_all = l2
                min_l2_all_pair = [la[ai]["child_id"], lb[bi]["child_id"]]

    return {
        "overlap_counts": overlap,
        "total_entries": len(entries),
        "unique_srgb_448_sha256": unique_srgb,
        "min_cross_split_l2_distance_parents": min_l2,
        "min_cross_split_rms_rgb_diff_parents": min_l2_rms,
        "min_cross_split_l2_pair_parents": min_l2_pair,
        "max_cross_split_cosine_parents": max_cos,
        "max_cross_split_cosine_pair_parents": max_cos_pair,
        "min_cross_split_l2_distance_all_children": min_l2_all,
        "min_cross_split_l2_pair_all_children": min_l2_all_pair,
    }


def build_manifest(
    cache_root: Path,
    manifest_out: Path,
    audit_out: Path,
    *,
    seed: int = DEFAULT_SEED,
    cosine_threshold: float = 0.985,
    mean_abs_diff_threshold: float = 12.0,
) -> dict[str, Any]:
    """Validate cached raw images through preflight._load_resized_rgb and write manifest + audit."""
    import numpy as np
    from PIL import ImageOps

    ledger_path = cache_root / "raw_candidates.json"
    if not ledger_path.is_file():
        raise FileNotFoundError(f"Missing candidate ledger: {ledger_path}. Run fetch first.")
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    candidates: list[dict[str, Any]] = list(ledger["candidates"])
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

    # Sort deterministically by pageid then shuffle with fixed seed (prefer CC0 first).
    for s in STRATA:
        cc0 = sorted([c for c in by_stratum_cands[s] if c.get("license") == "CC0"], key=lambda r: int(r["pageid"]))
        other = sorted([c for c in by_stratum_cands[s] if c.get("license") != "CC0"], key=lambda r: int(r["pageid"]))
        rng.shuffle(cc0)
        rng.shuffle(other)
        by_stratum_cands[s] = cc0 + other

    accepted_vecs: list[Any] = []
    accepted_norms: list[float] = []
    accepted_raw_sha: set[str] = set()
    accepted_srgb_sha: set[str] = set()
    accepted_stems: set[str] = set()
    accepted_pageids: set[int] = set()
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
                note_reject("near_duplicate", f"dup_pageid:{pageid}")
                continue
            stem = str(cand.get("title_stem") or normalize_title_stem(str(cand.get("title", ""))))
            if not stem or stem in accepted_stems:
                note_reject("near_duplicate", f"dup_stem:{pageid}:{stem}")
                continue
            raw_path = Path(cand["raw_path"])
            if not raw_path.is_file():
                note_reject("download_error", f"missing:{raw_path}")
                continue
            raw_sha = _sha256_file(raw_path)
            if raw_sha in accepted_raw_sha:
                note_reject("near_duplicate", f"dup_raw_sha:{pageid}")
                continue

            try:
                rgb_448 = preflight._load_resized_rgb(raw_path)
            except Exception as exc:  # noqa: BLE001
                note_reject("corrupt_or_icc", f"{pageid}:{type(exc).__name__}:{exc}")
                continue

            is_color, color_stats = _is_color_photo(rgb_448)
            if not is_color:
                note_reject("grayscale_or_tie", f"{pageid}:color={color_stats}")
                continue

            oracle_0 = preflight.quadrant_pixel_features(np.asarray(rgb_448, dtype=np.uint8))
            if any(oracle_0[f]["tie"] for f in FEATURES):
                note_reject("grayscale_or_tie", f"{pageid}:tie")
                continue

            buf = io.BytesIO()
            rgb_448.save(buf, format="PNG", compress_level=6)
            srgb_sha = _sha256_bytes(buf.getvalue())
            if srgb_sha in accepted_srgb_sha:
                note_reject("near_duplicate", f"dup_srgb_sha:{pageid}")
                continue

            vec = _perceptual_vec16(rgb_448)
            norm = float(np.linalg.norm(vec))
            if norm <= 0.0:
                note_reject("grayscale_or_tie", f"{pageid}:zero_norm")
                continue

            dup_reason = None
            for prev_vec, prev_norm in zip(accepted_vecs, accepted_norms):
                cos = float(np.dot(vec, prev_vec) / (norm * prev_norm))
                mad = float(np.abs(vec - prev_vec).mean())
                if cos > cosine_threshold or mad < mean_abs_diff_threshold:
                    dup_reason = f"cos={cos:.4f},mad={mad:.2f}"
                    break
            if dup_reason is not None:
                note_reject("near_duplicate", f"{pageid}:{dup_reason}")
                continue

            accepted_vecs.append(vec)
            accepted_norms.append(norm)
            accepted_raw_sha.add(raw_sha)
            accepted_srgb_sha.add(srgb_sha)
            accepted_stems.add(stem)
            accepted_pageids.add(pageid)
            item = dict(cand)
            item["raw_file_sha256"] = raw_sha
            item["title_stem"] = stem
            item["_oracle_unmirrored"] = oracle_0
            item["_color_stats"] = color_stats
            accepted_by_stratum[stratum].append(item)

        got = len(accepted_by_stratum[stratum])
        if got < needed:
            raise RuntimeError(
                f"Insufficient valid parents for stratum={stratum}: got {got}/{needed}; "
                f"rejected={dict(rejected)}"
            )

    # Assign parents deterministically into strictly disjoint splits.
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

    processed_dir = cache_root / "processed_448"
    processed_dir.mkdir(parents=True, exist_ok=True)
    # Remove any stale PNGs from previous builds so cache matches manifest strictly.
    for old in processed_dir.glob("*.png"):
        old.unlink()

    manifest_entries: list[dict[str, Any]] = []
    vecs_by_child: dict[str, Any] = {}
    used_srgb_sha: set[str] = set()
    child1_changed_feature_parents: dict[str, int] = {}
    child1_total_parents: dict[str, int] = {}

    for split_name in SPLIT_PARENT_TARGETS:
        parents = split_parents[split_name]
        parents.sort(key=lambda r: (r["stratum"], int(r["pageid"])))
        mirror_flags = _balance_horizontal_mirrors(
            [p["_oracle_unmirrored"] for p in parents],
            seed=seed + sum(ord(ch) for ch in split_name),
        )

        # Pick deterministic stratified subset of parents for child_1.
        c1_targets = SPLIT_CHILD1_TARGETS[split_name]
        c1_pageids: set[int] = set()
        c1_rng = random.Random(f"child1_subset::{seed}::{split_name}")
        for stratum in STRATA:
            sp_stratum = [p for p in parents if p["stratum"] == stratum]
            c1_rng.shuffle(sp_stratum)
            for p in sp_stratum[: c1_targets[stratum]]:
                c1_pageids.add(int(p["pageid"]))

        child1_changed_feature_parents[split_name] = 0
        child1_total_parents[split_name] = len(c1_pageids)

        for idx, parent in enumerate(parents):
            mirrored = mirror_flags[idx]
            parent_id = f"P_{split_name}_{parent['stratum']}_{idx:03d}"
            raw_path = Path(parent["raw_path"])
            full_srgb = _decode_full_srgb_rgb(raw_path)
            if mirrored:
                full_srgb = ImageOps.mirror(full_srgb)

            rgb0 = preflight._load_resized_rgb(raw_path)
            if mirrored:
                rgb0 = ImageOps.mirror(rgb0)
            rgb0.info.pop("icc_profile", None)

            child0_id = f"{parent_id}_c0"
            child0_path = processed_dir / f"{child0_id}.png"
            sha0 = _save_lossless_png(rgb0, child0_path)
            if sha0 in used_srgb_sha:
                raise RuntimeError(f"Duplicate srgb_448_sha256 detected for {child0_id}")
            used_srgb_sha.add(sha0)

            # Recompute oracle directly from the saved lossless 448x448 sRGB PNG.
            from PIL import Image

            with Image.open(child0_path) as check_im:
                arr0 = np.asarray(check_im.convert("RGB"), dtype=np.uint8)
                vecs_by_child[child0_id] = _perceptual_vec16(check_im.convert("RGB"))
            oracle0 = preflight.quadrant_pixel_features(arr0)
            if any(oracle0[f]["tie"] for f in FEATURES):
                raise RuntimeError(f"Unexpected tie after PNG round-trip for {child0_id}")

            base_meta = {
                "parent_id": parent_id,
                "split": split_name,
                "stratum": parent["stratum"],
                "wikimedia_pageid": int(parent["pageid"]),
                "title": parent["title"],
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
                    "child_id": child0_id,
                    "variant": "child_0",
                    "is_derived": False,
                    "processed_filename": f"{child0_id}.png",
                    "processed_png_relpath": f"processed_448/{child0_id}.png",
                    "srgb_448_sha256": sha0,
                    "transform": None,
                    "oracles": oracle0,
                }
            )

            if int(parent["pageid"]) in c1_pageids:
                child1_id = f"{parent_id}_c1"
                child1_path = processed_dir / f"{child1_id}.png"
                rgb1 = None
                oracle1 = None
                sha1 = None
                meta1 = None
                for attempt in range(5):
                    cand_rgb1, cand_meta1 = _make_child1_variant(full_srgb, oracle0, parent_id, attempt)
                    buf1 = io.BytesIO()
                    cand_rgb1.save(buf1, format="PNG", compress_level=6)
                    cand_sha1 = _sha256_bytes(buf1.getvalue())
                    if cand_sha1 == sha0 or cand_sha1 in used_srgb_sha:
                        continue
                    with Image.open(io.BytesIO(buf1.getvalue())) as check1:
                        arr1 = np.asarray(check1.convert("RGB"), dtype=np.uint8)
                        cand_oracle1 = preflight.quadrant_pixel_features(arr1)
                    if any(cand_oracle1[f]["tie"] for f in FEATURES):
                        continue
                    # Prefer variants that shift at least one feature argmax when possible.
                    n_changed = sum(cand_oracle1[f]["argmax"] != oracle0[f]["argmax"] for f in FEATURES)
                    if n_changed > 0 or attempt == 4:
                        rgb1 = cand_rgb1
                        oracle1 = cand_oracle1
                        sha1 = cand_sha1
                        meta1 = cand_meta1
                        break
                if rgb1 is None or oracle1 is None or sha1 is None or meta1 is None:
                    raise RuntimeError(f"Failed to construct non-tie child_1 for {parent_id}")
                saved_sha1 = _save_lossless_png(rgb1, child1_path)
                if saved_sha1 != sha1:
                    raise RuntimeError(f"PNG SHA mismatch for {child1_id}")
                used_srgb_sha.add(sha1)
                with Image.open(child1_path) as check1:
                    vecs_by_child[child1_id] = _perceptual_vec16(check1.convert("RGB"))
                if any(oracle1[f]["argmax"] != oracle0[f]["argmax"] for f in FEATURES):
                    child1_changed_feature_parents[split_name] += 1
                manifest_entries.append(
                    {
                        **base_meta,
                        "child_id": child1_id,
                        "variant": "child_1",
                        "is_derived": True,
                        "processed_filename": f"{child1_id}.png",
                        "processed_png_relpath": f"processed_448/{child1_id}.png",
                        "srgb_448_sha256": sha1,
                        "transform": meta1,
                        "oracles": oracle1,
                    }
                )

    cross_audit = _cross_split_audit(manifest_entries, vecs_by_child)
    if any(v != 0 for v in cross_audit["overlap_counts"].values()):
        raise RuntimeError(f"Cross-split overlap detected: {cross_audit['overlap_counts']}")
    if cross_audit["unique_srgb_448_sha256"] != len(manifest_entries):
        raise RuntimeError("Duplicate srgb_448_sha256 detected across manifest entries")

    split_summaries: dict[str, Any] = {}
    for split_name in SPLIT_PARENT_TARGETS:
        s_entries = [e for e in manifest_entries if e["split"] == split_name]
        s_parents = [e for e in s_entries if e["variant"] == "child_0"]
        s_oracles = [e["oracles"] for e in s_entries]
        s_parent_oracles = [e["oracles"] for e in s_parents]
        contrast = preflight.evaluate_same_image_feature_contrasts(s_oracles)
        if not contrast["has_decoupled_pairs"]:
            raise RuntimeError(f"Split {split_name} has no decoupled feature pairs")
        parent_contrast = preflight.evaluate_same_image_feature_contrasts(s_parent_oracles)
        split_summaries[split_name] = {
            "parents": len(s_parents),
            "child_1": len(s_entries) - len(s_parents),
            "total_images": len(s_entries),
            "strata_parents": {s: sum(1 for e in s_parents if e["stratum"] == s) for s in STRATA},
            "mirrored_parents": sum(1 for e in s_parents if e["mirrored"]),
            "child_1_parents_with_changed_argmax": child1_changed_feature_parents[split_name],
            "child_1_total_parents": child1_total_parents[split_name],
            "quadrant_argmax_distribution_all": _quadrant_distribution(s_oracles),
            "quadrant_argmax_distribution_parents": _quadrant_distribution(s_parent_oracles),
            "contrast_audit_all": contrast,
            "contrast_audit_parents": parent_contrast,
        }

    license_counts = Counter(e["license"] for e in manifest_entries if e["variant"] == "child_0")
    manifest = {
        "schema_version": 1,
        "dataset_id": "v5_02_wikimedia_cc0_pd_v1",
        "seed": seed,
        "image_side": IMAGE_SIDE,
        "cache_root": str(cache_root),
        "near_duplicate_thresholds": {
            "vector_size": [16, 16, 3],
            "cosine_sim_max": cosine_threshold,
            "mean_abs_rgb_diff_min": mean_abs_diff_threshold,
        },
        "split_targets": {
            sp: {"parents": SPLIT_PARENT_TARGETS[sp], "child_1": SPLIT_CHILD1_TARGETS[sp]}
            for sp in SPLIT_PARENT_TARGETS
        },
        "total_parents": sum(sum(t.values()) for t in SPLIT_PARENT_TARGETS.values()),
        "total_images": len(manifest_entries),
        "license_counts_parents": dict(license_counts),
        "entries": manifest_entries,
    }
    audit = {
        "dataset_id": manifest["dataset_id"],
        "seed": seed,
        "manifest_path": str(manifest_out),
        "total_candidates_downloaded": len(candidates),
        "license_counts_parents": dict(license_counts),
        "rejected_counts": {
            reason: int(rejected.get(reason, 0))
            for reason in (
                "corrupt_or_icc",
                "grayscale_or_tie",
                "near_duplicate",
                "license_mismatch",
                "download_error",
                "too_small",
                "non_photo_title",
            )
        },
        "rejected_examples": dict(build_rejected_examples),
        "cross_split_audit": cross_audit,
        "splits": split_summaries,
        "gate_verdict_allowed": False,
    }
    _write_json_lf(manifest_out, manifest)
    _write_json_lf(audit_out, audit)
    return audit


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_fetch = sub.add_parser("fetch", help="Download raw CC0/PD candidate photos into local cache")
    p_fetch.add_argument("--cache-root", type=Path, default=DEFAULT_CACHE_ROOT)
    p_fetch.add_argument("--target-per-stratum", type=int, default=195)
    p_fetch.add_argument("--max-per-artist", type=int, default=2)
    p_fetch.add_argument("--iiurlwidth", type=int, default=800)
    p_fetch.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p_fetch.add_argument("--sleep-sec", type=float, default=0.15)

    p_build = sub.add_parser("build", help="Validate cached photos and emit manifest + audit JSON")
    p_build.add_argument("--cache-root", type=Path, default=DEFAULT_CACHE_ROOT)
    p_build.add_argument("--manifest-out", type=Path, default=DEFAULT_MANIFEST)
    p_build.add_argument("--audit-out", type=Path, default=DEFAULT_AUDIT)
    p_build.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p_build.add_argument("--cosine-threshold", type=float, default=0.985)
    p_build.add_argument("--mean-abs-diff-threshold", type=float, default=12.0)

    args = parser.parse_args(argv)
    if args.cmd == "fetch":
        ledger = fetch_candidates(
            args.cache_root,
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
    else:
        audit = build_manifest(
            args.cache_root,
            args.manifest_out,
            args.audit_out,
            seed=args.seed,
            cosine_threshold=args.cosine_threshold,
            mean_abs_diff_threshold=args.mean_abs_diff_threshold,
        )
        print(
            json.dumps(
                {
                    "total_candidates_downloaded": audit["total_candidates_downloaded"],
                    "rejected_counts": audit["rejected_counts"],
                    "cross_split_audit": audit["cross_split_audit"],
                    "splits": {
                        k: {
                            "parents": v["parents"],
                            "child_1": v["child_1"],
                            "total_images": v["total_images"],
                            "mirrored_parents": v["mirrored_parents"],
                            "child_1_parents_with_changed_argmax": v["child_1_parents_with_changed_argmax"],
                            "has_decoupled_pairs": v["contrast_audit_all"]["has_decoupled_pairs"],
                            "total_decoupled_pairs": v["contrast_audit_all"]["total_decoupled_pairs"],
                        }
                        for k, v in audit["splits"].items()
                    },
                },
                indent=2,
                ensure_ascii=False,
            )
        )


if __name__ == "__main__":
    main()
