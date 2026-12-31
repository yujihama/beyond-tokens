"""CLI execution and verification engine for V5-03 through V5-05 (Qwen3-VL 2B/4B).

Import-safe in CPU-only environments (PIL, numpy, torch, and transformers are
imported lazily inside functions). Never reads protected PR #1 eval splits and
always writes LF-terminated UTF-8 JSON/CSV outputs with gate_verdict_allowed=false.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import gc
import hashlib
import json
import math
from pathlib import Path
import platform
import re
import shutil
import struct
import sys
import tempfile
import time
from typing import Any, Callable, Mapping, Sequence

from experiments.common.gpu_lock import gpu_lock
from . import preflight as pf

QUADRANTS_JA = (
    ("top_left", "左上"),
    ("top_right", "右上"),
    ("bottom_left", "左下"),
    ("bottom_right", "右下"),
)
QUADRANTS = tuple(q for q, _ in QUADRANTS_JA)
QUADRANT_TO_JA = dict(QUADRANTS_JA)
JA_TO_QUADRANT = {ja: q for q, ja in QUADRANTS_JA}
FEATURES = ("redness", "brightness", "contrast", "detail")
FEATURE_JA = {
    "redness": "赤み（R−B平均）",
    "brightness": "明るさ（輝度平均）",
    "contrast": "明暗差（輝度標準偏差）",
    "detail": "細かい濃淡（隣接画素の輝度差平均）",
}
SYMBOLS = ("A", "B", "C", "D")
EXPECTED_SYMBOL_IDS = [32, 33, 34, 35]
ANSWER_INSTRUCTION = "説明は書かず、正解の記号（A、B、C、D）1文字のみを出力してください。"
FREE_JA_PROMPT = "この画像を見ていない相手が後で質問に答えられるように、画像の内容を日本語で説明してください。"
STRUCTURED_JA_PROMPT = (
    "この画像を見ていない相手が後で質問に答えられるように、"
    "左上・右上・左下・右下の位置ごとに、色調（赤み）、明るさ、明暗差、細かい濃淡（質感）、光と構図を日本語で説明してください。"
    "分かる場合は0〜1の数値の目安も含めてください。"
)
POST_IMAGE_TAIL_PROMPT = "この画像から、左上・右上・左下・右下の各領域の赤み、明るさ、明暗差、細かい濃淡を把握してください。"
POST_IMAGE_TAIL_SUFFIX = "を把握してください。"
POST_IMAGE_TAIL_N = 4
TAIL_EXTRACTION_MODE = "prompt_matched_v2"
_TAIL_TURN_BOUNDARY_MARKERS = (
    "<|im_end|>",
    "<|im_start|>",
    "<|endoftext|>",
    "<|eot_id|>",
    "<end_of_turn>",
    "<start_of_turn>",
    "<|turn_end|>",
    "<|turn_start|>",
    "<turn|>",
    "<|turn>",
    "<think>",
    "</think>",
    "<|channel>",
    "<channel|>",
    "<|channel|>",
)
_TAIL_FORBIDDEN_DECODED_SUBSTRINGS = (
    *_TAIL_TURN_BOUNDARY_MARKERS,
    "<|vision_start|>",
    "<|vision_end|>",
    "<|image_pad|>",
    "<|video_pad|>",
)
TOKEN_LIMITS = (32, 256, 2048, 8192)
BYTE_BUDGETS = (520, 2056)
QUANT_DIMS = (32, 128)
QUANT_HEADER_STRUCT = struct.Struct("<eeHH")
QUANT_HEADER_BYTES = QUANT_HEADER_STRUCT.size  # 8 bytes
EXPECTED_QUANT_PACKET_BYTES = {32: 520, 128: 2056}
EXPECTED_QUANT_WIRE_BITS = {32: 4160, 128: 16448}
BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SEED = 20261227
TRAIN_SEED = 20261229
DEFAULT_MANIFEST = Path("experiments/vision/v5_manifest.json")
DEFAULT_IMAGE_DIR = Path(r"C:\Users\nyham\.cache\beyond-tokens-vision-data\processed_448")
DEFAULT_OUT_DIR = Path("results/vision/v5_study")
DEFAULT_CACHE_DIR = Path(r"C:\Users\nyham\.cache\beyond-tokens-vision-data\run_cache")
DEFAULT_MODEL_DIRS = {
    "2b": Path(r"C:\Users\nyham\.cache\beyond-tokens-models\Qwen3-VL-2B-Instruct"),
    "4b": Path(r"C:\Users\nyham\.cache\beyond-tokens-models\Qwen3-VL-4B-Instruct"),
}
TABLE_FORMAT_VERSION = "ja_6dec_v2"
JA_SCORER_VERSION = "ja_winner_recovery_v6"
GEN_FORMAT_VERSION = "tiered_batched_v2"
SPLITS = ("smoke", "train", "dev", "v5_eval")
_FEATURE_PATTERNS = {
    "redness": r"(?:赤み\s*[（(]R[-−－]B平均[）)]|色調\s*[（(]赤み[）)]|赤み|赤さ|赤っぽ|赤色|R[-−－]B)",
    "brightness": r"(?:明るさ\s*[（(]輝度平均[）)]|明るさ|明るい|輝度)",
    "contrast": r"(?:明暗差\s*[（(]輝度標準偏差[）)]|明暗差|コントラスト|標準偏差)",
    "detail": r"(?:細かい濃淡\s*[（(]隣接画素の輝度差平均[）)]|細かい濃淡\s*[（(]質感[）)]|細かい濃淡|濃淡|質感|ディテール|テクスチャ|細かさ|精細)",
}
_JA_QUAD_PATTERN = r"(?:左上|右上|左下|右下)"
_PARENTHETICAL_GLOSS_RE = re.compile(r"\s*(?:（[^）]{1,32}）|\([^)]{1,32}\))")
_CONTRASTIVE_NEG_QUAD_SUFFIX_RE = re.compile(r"^\s*(?:ではなく|じゃなく|でなく|を除き|を除いて|以外)")
_TERMINAL_NEG_QUAD_SUFFIX_RE = re.compile(
    r"^\s*(?:(?:という)?わけでは(?:ない|ありません)|(?:という)?わけじゃ(?:ない|ありません)"
    r"|とは言え(?:ない|ません)|とはいえ(?:ない|ません)|とは限(?:らない|りません)"
    r"|では(?:ない|ありません)(?!でしょうか)|じゃ(?:ない|ありません)(?!でしょうか)"
    r"|(?:と|とは|ようには)?(?:思え|見え|考えられ|言い切れ|断定でき|断言でき|認められ|判断でき)(?:ない|ません)"
    r"|(?:わけ|はず)が(?:ない|ありません))"
)
_PREDICATE_NEG_RE = re.compile(
    r"(?:(?:という)?わけでは(?:ない|ありません)|(?:という)?わけじゃ(?:ない|ありません)"
    r"|とは言え(?:ない|ません)|とはいえ(?:ない|ません)|とは限(?:らない|りません)"
    r"|では(?:ない|ありません)(?!でしょうか)|じゃ(?:ない|ありません)(?!でしょうか)"
    r"|でなく|ではなく|じゃなく"
    r"|(?<!間違いあり)(?<!違いあり)(?<!疑いあり)(?<!問題あり)(?<!紛れもあり)ません"
    r"|(?<!間違いは)(?<!間違い)(?<!違いは)(?<!疑いは)(?<!疑い)(?<!問題は)(?<!紛れも)ない(?![がで]|でしょうか))"
)
_SECONDARY_TOPIC_MO_RE = re.compile(
    r"(?<!こと)(?<!もの)(?<!わけ)(?<!の)[一-龥ァ-ヶー]{1,8}も(?=[一-龥ァ-ヶーぁ-ん])"
)
_COORD_QUAD_JOINER_RE = re.compile(
    r"^\s*(?:と|や|・|／|/|および|及び|ならびに|または|あるいは|[、，,]\s*(?:および|及び|ならびに)?)\s*$"
)
_ADVERSATIVE_CONNECTOR_RE = re.compile(
    r"(?:だが|ですが|けれども|けれど|けど|ものの|一方で|ませんが|ますが|ないが|なかったが"
    r"|(?<!度合い)(?<!割合い)(?<!色合い)(?<!風合い)(?<!近く)(?<=[いくた])が)"
)
_POS_SUPERLATIVE_RE = r"(?:最も|一番|もっとも|最大|最高|最強)"
_MIN_EXTREMUM_RE = r"(?:最小|最低|最弱|最少)"
_NEG_POLARITY_RE = r"(?:暗い|暗く|暗め|暗さ|弱い|弱く|弱め|低い|低く|低め|少ない|少なく|少なめ|小さい|小さく|小さめ|乏しい|乏しく|浅い|浅く|薄い|薄く|薄め|平坦|均一|目立たない|抑えられ|欠け)"
_SIGNED_NUM_CORE = r"[-－−﹣‐–+＋]?(?:0\.\d+|1\.0+|[01])"
_NUM_PREFIX_GUARD = r"(?<![0-9A-Za-z._])"
_NUM_SUFFIX_GUARD = r"(?![0-9A-Za-z]|[.,][0-9]|\s*(?:位|番|つ|回|個|枚|件|px|画素|倍|層|問))"
_MINUS_TRANS = str.maketrans({
    "\uff0d": "-",
    "\u2212": "-",
    "\ufe63": "-",
    "\u2010": "-",
    "\u2013": "-",
    "\uff0b": "+",
})


def _parse_signed_unit_float(raw: str) -> float:
    return float(raw.translate(_MINUS_TRANS))


def _is_valid_feature_value(feat: str, val: float) -> bool:
    if not math.isfinite(val):
        return False
    if feat == "redness":
        return -1.0 <= val <= 1.0
    return 0.0 <= val <= 1.0


def _find_contiguous_subsequence(haystack: Sequence[int], needle: Sequence[int]) -> list[int]:
    n = len(needle)
    if n <= 0 or n > len(haystack):
        return []
    target = tuple(needle)
    return [i for i in range(len(haystack) - n + 1) if tuple(haystack[i:i + n]) == target]


def resolve_post_image_tail_indices(
    input_ids: Sequence[int],
    tok,
    image_token_id: int,
    prompt_text: str = POST_IMAGE_TAIL_PROMPT,
    *,
    n_tail: int = POST_IMAGE_TAIL_N,
) -> list[int]:
    """Locate exact post-image prompt suffix token indices strictly before turn/assistant markers."""
    if type(n_tail) is not int or n_tail <= 0:
        raise ValueError(f"n_tail must be a positive int, got {n_tail!r}")
    if type(image_token_id) is not int:
        raise ValueError(f"image_token_id must be an int, got {image_token_id!r}")
    if not isinstance(prompt_text, str) or not prompt_text:
        raise ValueError("prompt_text must be a non-empty string")
    ids = [int(x) for x in input_ids]
    img_positions = [i for i, tid in enumerate(ids) if tid == image_token_id]
    if not img_positions:
        raise ValueError(f"No image_token_id ({image_token_id}) found in input_ids")
    search_start = img_positions[-1] + 1

    special_ids: set[int] = {int(x) for x in (getattr(tok, "all_special_ids", None) or ()) if type(x) is int}
    unk_id = getattr(tok, "unk_token_id", None)
    end_special_ids: set[int] = set()
    eos_id = getattr(tok, "eos_token_id", None)
    if type(eos_id) is int and eos_id >= 0:
        end_special_ids.add(eos_id)
    conv = getattr(tok, "convert_tokens_to_ids", None)
    if callable(conv):
        for marker in _TAIL_TURN_BOUNDARY_MARKERS:
            tid = conv(marker)
            if type(tid) is int and tid >= 0 and tid != unk_id:
                end_special_ids.add(tid)

    search_end = len(ids)
    for pos in range(search_start, len(ids)):
        if ids[pos] in end_special_ids:
            search_end = pos
            break
    span = ids[search_start:search_end]
    if len(span) < n_tail:
        raise ValueError(
            f"Post-image prompt span too short before turn boundary: len={len(span)} < n_tail={n_tail}"
        )

    prompt_ids = [int(x) for x in tok.encode(prompt_text, add_special_tokens=False)]
    if len(prompt_ids) < n_tail:
        raise ValueError(f"Encoded prompt_text shorter than n_tail={n_tail}: len={len(prompt_ids)}")
    matches = _find_contiguous_subsequence(span, prompt_ids)
    if len(matches) == 1:
        tail_rel_start = matches[0] + len(prompt_ids) - n_tail
    elif len(matches) > 1:
        raise ValueError(f"Ambiguous multiple matches ({len(matches)}) for prompt_text after last image token")
    else:
        suffix_text = POST_IMAGE_TAIL_SUFFIX if prompt_text.endswith(POST_IMAGE_TAIL_SUFFIX) else None
        if suffix_text is None:
            raise ValueError("Exact post-image prompt_text match not found before chat-template/assistant boundary")
        suffix_ids = [int(x) for x in tok.encode(suffix_text, add_special_tokens=False)]
        if len(suffix_ids) != n_tail:
            raise ValueError(
                f"Expected suffix {suffix_text!r} to encode to {n_tail} tokens, got {len(suffix_ids)}"
            )
        suffix_matches = _find_contiguous_subsequence(span, suffix_ids)
        if len(suffix_matches) != 1:
            raise ValueError(
                f"Expected exactly 1 post-image match for suffix {suffix_text!r}, got {len(suffix_matches)}"
            )
        tail_rel_start = suffix_matches[0]

    tail_indices = [search_start + tail_rel_start + offset for offset in range(n_tail)]
    if len(tail_indices) != n_tail:
        raise ValueError(f"Expected {n_tail} tail indices, got {len(tail_indices)}")
    if not all(search_start <= i < search_end for i in tail_indices):
        raise ValueError(f"Tail indices {tail_indices!r} fall outside [{search_start}, {search_end})")
    tail_token_ids = [ids[i] for i in tail_indices]
    for pos, tid in zip(tail_indices, tail_token_ids):
        if tid in special_ids or tid in end_special_ids:
            raise ValueError(f"Forbidden special/boundary token id {tid} selected at index {pos}")

    prefix_and_tail_text = tok.decode(ids[search_start:tail_indices[-1] + 1], skip_special_tokens=False)
    for marker in _TAIL_TURN_BOUNDARY_MARKERS:
        if marker in prefix_and_tail_text:
            raise ValueError(f"Boundary marker {marker!r} appeared before or inside selected tail span")
    decoded_tail = tok.decode(tail_token_ids, skip_special_tokens=False)
    for bad in _TAIL_FORBIDDEN_DECODED_SUBSTRINGS:
        if bad in decoded_tail:
            raise ValueError(f"Forbidden marker {bad!r} decoded in tail span: {decoded_tail!r}")
    if "assistant" in decoded_tail.lower():
        raise ValueError(f"Assistant header token decoded in tail span: {decoded_tail!r}")
    return tail_indices


def resolve_expected_tail_token_ids(
    tok,
    prompt_text: str = POST_IMAGE_TAIL_PROMPT,
    *,
    n_tail: int = POST_IMAGE_TAIL_N,
) -> list[int]:
    """Return expected n_tail token IDs for prompt_text, rejecting any special/boundary tokens."""
    prompt_ids = [int(x) for x in tok.encode(prompt_text, add_special_tokens=False)]
    if len(prompt_ids) < n_tail:
        raise ValueError(f"Encoded prompt_text shorter than n_tail={n_tail}: len={len(prompt_ids)}")
    tail_ids = prompt_ids[-n_tail:]
    special_ids: set[int] = {int(x) for x in (getattr(tok, "all_special_ids", None) or ()) if type(x) is int}
    if any(tid in special_ids for tid in tail_ids):
        raise ValueError(f"Expected prompt tail contains special token ID: {tail_ids!r}")
    decoded_tail = tok.decode(tail_ids, skip_special_tokens=False)
    for bad in _TAIL_FORBIDDEN_DECODED_SUBSTRINGS:
        if bad in decoded_tail:
            raise ValueError(f"Expected prompt tail contains forbidden marker {bad!r}: {decoded_tail!r}")
    return tail_ids


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 2**20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json_lf(path: Path, obj: Mapping[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    raw = text.encode("utf-8")
    path.write_bytes(raw)
    return _sha256_bytes(raw)


def _write_csv_lf(path: Path, fieldnames: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(fieldnames), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return _sha256_file(path)


def _normalize_manifest_entry(raw: Mapping[str, Any], default_split: str | None = None) -> dict[str, Any]:
    child_id = raw.get("child_id") or raw.get("id")
    parent_id = raw.get("parent_id")
    split = raw.get("split") or default_split
    stratum = raw.get("stratum") or raw.get("scene")
    oracles = raw.get("oracles") or raw.get("features")
    if not isinstance(child_id, str) or not child_id:
        raise ValueError(f"Invalid child_id in manifest entry: {raw!r}")
    if not isinstance(parent_id, str) or not parent_id:
        raise ValueError(f"Invalid parent_id in manifest entry {child_id!r}")
    if split not in SPLITS:
        raise ValueError(f"Unexpected split {split!r} for {child_id!r}")
    if not isinstance(stratum, str) or not stratum:
        raise ValueError(f"Invalid stratum for {child_id!r}")
    if not isinstance(oracles, dict) or not all(f in oracles for f in FEATURES):
        raise ValueError(f"Missing feature oracles for {child_id!r}")
    for feat in FEATURES:
        fe = oracles[feat]
        if fe.get("tie") is True or fe.get("argmax") not in QUADRANTS:
            raise ValueError(f"Invalid or tied oracle for {child_id!r}/{feat!r}: {fe!r}")
    srgb_sha = raw.get("srgb_448_sha256") or raw.get("processed_sha256")
    raw_sha = raw.get("raw_file_sha256") or raw.get("raw_sha256") or raw.get("sha256")
    pageid = raw.get("wikimedia_pageid", raw.get("pageid"))
    filename = raw.get("processed_filename") or raw.get("image_filename") or f"{child_id}.png"
    return {
        "child_id": child_id,
        "parent_id": parent_id,
        "split": split,
        "stratum": stratum,
        "oracles": oracles,
        "srgb_448_sha256": srgb_sha,
        "raw_file_sha256": raw_sha,
        "wikimedia_pageid": pageid,
        "is_derived": bool(raw.get("is_derived", False)),
        "image_filename": filename,
    }


def validate_parent_disjointness(entries: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Assert zero overlap of parent_id, raw_file_sha256, srgb_448_sha256, and pageid across splits."""
    seen_child: set[str] = set()
    by_field: dict[str, dict[str, set[Any]]] = {
        "parent_id": defaultdict(set),
        "raw_file_sha256": defaultdict(set),
        "srgb_448_sha256": defaultdict(set),
        "wikimedia_pageid": defaultdict(set),
    }
    split_counts: dict[str, int] = defaultdict(int)
    split_parents: dict[str, set[str]] = defaultdict(set)
    for entry in entries:
        cid = entry["child_id"]
        if cid in seen_child:
            raise ValueError(f"Duplicate child_id in manifest: {cid!r}")
        seen_child.add(cid)
        sp = entry["split"]
        split_counts[sp] += 1
        split_parents[sp].add(entry["parent_id"])
        for field in by_field:
            val = entry.get(field)
            if val is not None and val != "":
                by_field[field][sp].add(val)

    overlaps: dict[str, int] = {}
    split_names = sorted(split_counts)
    for field, per_split in by_field.items():
        count = 0
        for i in range(len(split_names)):
            for j in range(i + 1, len(split_names)):
                inter = per_split[split_names[i]] & per_split[split_names[j]]
                count += len(inter)
        overlaps[field] = count
        if count > 0:
            raise ValueError(f"Cross-split overlap detected for {field}: {count}")
    return {
        "entries_by_split": dict(sorted(split_counts.items())),
        "parents_by_split": {k: len(v) for k, v in sorted(split_parents.items())},
        "cross_split_overlaps": overlaps,
    }


def load_manifest(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]], str]:
    raw_bytes = path.read_bytes()
    digest = _sha256_bytes(raw_bytes)
    data = json.loads(raw_bytes.decode("utf-8"))
    if isinstance(data.get("splits"), dict):
        entries = [
            _normalize_manifest_entry(item, default_split=sp)
            for sp, items in data["splits"].items()
            for item in items
        ]
    elif isinstance(data.get("entries"), list):
        entries = [_normalize_manifest_entry(item) for item in data["entries"]]
    elif isinstance(data.get("items"), list):
        entries = [_normalize_manifest_entry(item) for item in data["items"]]
    else:
        raise ValueError(f"Unrecognized manifest structure in {path}")
    validate_parent_disjointness(entries)
    return data, entries, digest


def build_feature_question(feature: str, shift: int) -> tuple[str, dict[str, str]]:
    """Build a 4-option cyclically shifted Japanese quadrant question."""
    if feature not in FEATURE_JA:
        raise ValueError(f"Unknown feature: {feature!r}")
    p = shift % 4
    sym_to_quad: dict[str, str] = {}
    lines = [
        f"次の4つの領域のうち、{FEATURE_JA[feature]}が最も大きい領域はどれですか。",
        "選択肢:",
    ]
    for i, sym in enumerate(SYMBOLS):
        quad, ja = QUADRANTS_JA[(i + p) % 4]
        sym_to_quad[sym] = quad
        lines.append(f"{sym}: {ja}")
    lines.append(ANSWER_INSTRUCTION)
    return "\n".join(lines), sym_to_quad


def _tie_aware_score(q_logits: Mapping[str, float], gold_quadrant: str) -> tuple[float, list[str]]:
    if gold_quadrant not in QUADRANTS:
        raise ValueError(f"Invalid gold_quadrant: {gold_quadrant!r}")
    max_val = max(q_logits.values())
    winners = [q for q in QUADRANTS if q_logits[q] == max_val]
    score = (1.0 / len(winners)) if gold_quadrant in winners else 0.0
    return score, winners


def score_cyclic_shifts(
    shift_logits: Sequence[Sequence[float]],
    gold_quadrant: str,
    shift_top1_valid: Sequence[bool] | None = None,
) -> dict[str, Any]:
    """Debias 4-option symbol logits across 4 cyclic permutations with 1/k tie scoring."""
    if len(shift_logits) != 4:
        raise ValueError(f"Expected 4 cyclic shift logit vectors, got {len(shift_logits)}")
    if shift_top1_valid is not None:
        if len(shift_top1_valid) != 4 or not all(isinstance(v, bool) for v in shift_top1_valid):
            raise ValueError(f"Expected 4 bool shift_top1_valid entries, got {shift_top1_valid!r}")
    per_shift_q: list[dict[str, float]] = []
    shift_scores: list[float] = []
    shift_winners: list[tuple[str, ...]] = []
    for p, vec in enumerate(shift_logits):
        if len(vec) != 4 or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in vec):
            raise ValueError(f"Invalid logit vector for shift {p}: {vec!r}")
        q_map = {QUADRANTS_JA[(i + p) % 4][0]: float(vec[i]) for i in range(4)}
        per_shift_q.append(q_map)
        sc, winners = _tie_aware_score(q_map, gold_quadrant)
        shift_scores.append(sc)
        shift_winners.append(tuple(winners))
    avg_q = {q: sum(m[q] for m in per_shift_q) / 4.0 for q in QUADRANTS}
    score, winners = _tie_aware_score(avg_q, gold_quadrant)
    flip_rate = sum(w != shift_winners[0] for w in shift_winners[1:]) / 3.0
    out: dict[str, Any] = {
        "score": score,
        "p0_score": shift_scores[0],
        "mean_shift_score": sum(shift_scores) / 4.0,
        "flip_rate": flip_rate,
        "pred_quadrant": winners[0] if len(winners) == 1 else None,
        "tied": len(winners) > 1,
        "avg_semantic_logits": avg_q,
    }
    if shift_top1_valid is not None:
        out["strict_valid_score"] = score if all(shift_top1_valid) else 0.0
        out["strict_mean_shift_score"] = sum(
            (sc if ok else 0.0) for sc, ok in zip(shift_scores, shift_top1_valid)
        ) / 4.0
    return out


def build_numeric_table_text(oracle: Mapping[str, Any]) -> str:
    lines = ["以下は画像を中央で4分割した各領域の画素特徴量（正確な測定値、値が大きいほどその特徴が強い）です:"]
    for quad, ja in QUADRANTS_JA:
        vals = ", ".join(f"{FEATURE_JA[feat]}={oracle[feat]['values'][quad]:+.6f}" for feat in FEATURES)
        lines.append(f"- {ja}: {vals}")
    return "\n".join(lines)


def truncate_utf8_bytes(text: str, max_bytes: int) -> tuple[str, int]:
    """Truncate text cleanly at a UTF-8 codepoint boundary to <= max_bytes."""
    if type(max_bytes) is not int or max_bytes < 0:
        raise ValueError(f"max_bytes must be a non-negative int, got {max_bytes!r}")
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text, len(encoded)
    clipped = encoded[:max_bytes].decode("utf-8", errors="ignore")
    out_bytes = len(clipped.encode("utf-8"))
    if out_bytes > max_bytes:
        raise ValueError("UTF-8 truncation exceeded byte limit")
    return clipped, out_bytes


def quantize_uint8_packet(mat) -> bytes:
    """Pack a (n_slots, k_dim) float matrix into 8-byte header + uint8 payload."""
    import numpy as np

    arr = np.asarray(mat, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] <= 0 or arr.shape[1] <= 0:
        raise ValueError(f"Expected 2D non-empty array, got shape={arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Non-finite values in quantization input")
    n_slots, k_dim = arr.shape
    mn = float(arr.min())
    mx = float(arr.max())
    offset_h = np.float16(mn)
    raw_scale = (mx - float(offset_h)) / 255.0 if mx > float(offset_h) else 0.0
    scale_h = np.float16(raw_scale)
    if mx > float(offset_h) and float(scale_h) == 0.0:
        scale_h = np.nextafter(np.float16(0.0), np.float16(1.0))
    if not (math.isfinite(float(offset_h)) and math.isfinite(float(scale_h))):
        raise ValueError(f"Float16 header overflow for range [{mn}, {mx}]")
    off_f = float(offset_h)
    sc_f = float(scale_h)
    if sc_f > 0.0:
        q = np.clip(np.rint((arr - off_f) / sc_f), 0, 255).astype(np.uint8)
    else:
        q = np.zeros((n_slots, k_dim), dtype=np.uint8)
    header = QUANT_HEADER_STRUCT.pack(off_f, sc_f, n_slots, k_dim)
    return header + q.tobytes()


def dequantize_uint8_packet(packet: bytes):
    """Unpack a uint8 quantization packet produced by quantize_uint8_packet."""
    import numpy as np

    if len(packet) < QUANT_HEADER_BYTES:
        raise ValueError(f"Packet too short: {len(packet)} bytes")
    off_f, sc_f, n_slots, k_dim = QUANT_HEADER_STRUCT.unpack_from(packet, 0)
    expected_len = QUANT_HEADER_BYTES + n_slots * k_dim
    if n_slots <= 0 or k_dim <= 0 or len(packet) != expected_len:
        raise ValueError(
            f"Packet length mismatch: expected {expected_len} for ({n_slots}, {k_dim}), got {len(packet)}"
        )
    if not (math.isfinite(off_f) and math.isfinite(sc_f) and sc_f >= 0.0):
        raise ValueError(f"Invalid quantization header: offset={off_f}, scale={sc_f}")
    q = np.frombuffer(packet, dtype=np.uint8, offset=QUANT_HEADER_BYTES).reshape(n_slots, k_dim)
    return (q.astype(np.float32) * sc_f + off_f).astype(np.float32)


def fit_train_pca_quant_codec(train_vecs, k_dim: int) -> dict[str, Any]:
    """Fit standardization + PCA basis strictly on train-split tensors (N, n_slots, D)."""
    import numpy as np

    arr = np.asarray(train_vecs, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Expected (N, n_slots, D) train tensor, got shape={arr.shape}")
    n_items, n_slots, d_dim = arr.shape
    if k_dim <= 0 or k_dim > d_dim:
        raise ValueError(f"Invalid k_dim={k_dim} for D={d_dim}")
    flat = arr.reshape(n_items * n_slots, d_dim)
    mu = flat.mean(axis=0, dtype=np.float64)
    sd = flat.std(axis=0, dtype=np.float64)
    sd = np.where(sd < 1e-6, 1.0, sd)
    z = ((flat - mu) / sd).astype(np.float64)
    _, _, vt = np.linalg.svd(z, full_matrices=False)
    if vt.shape[0] < k_dim:
        raise ValueError(
            f"Insufficient rank ({vt.shape[0]}) in train data ({n_items * n_slots} rows) for k_dim={k_dim}"
        )
    basis = vt[:k_dim].astype(np.float32)
    return {
        "k_dim": int(k_dim),
        "n_slots": int(n_slots),
        "d_dim": int(d_dim),
        "mu": mu.astype(np.float32),
        "sd": sd.astype(np.float32),
        "basis": basis,  # (k_dim, D)
    }


def apply_pca_quant_codec(vecs, codec: Mapping[str, Any]):
    """Project, uint8-quantize, and dequantize tensors in k_dim space plus reconstructed D space."""
    import numpy as np

    arr = np.asarray(vecs, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[1:] != (codec["n_slots"], codec["d_dim"]):
        raise ValueError(f"Unexpected tensor shape {arr.shape}")
    mu, sd, basis = codec["mu"], codec["sd"], codec["basis"]
    packets: list[bytes] = []
    q_latents = np.zeros((arr.shape[0], codec["n_slots"], codec["k_dim"]), dtype=np.float32)
    recon = np.zeros_like(arr, dtype=np.float32)
    for idx in range(arr.shape[0]):
        z = (arr[idx] - mu) / sd
        proj = z @ basis.T
        pkt = quantize_uint8_packet(proj)
        packets.append(pkt)
        proj_hat = dequantize_uint8_packet(pkt)
        q_latents[idx] = proj_hat
        recon[idx] = (proj_hat @ basis) * sd + mu
    mse = float(np.mean((recon - arr) ** 2))
    denom = np.linalg.norm(arr.reshape(-1, arr.shape[-1]), axis=1) * np.linalg.norm(
        recon.reshape(-1, recon.shape[-1]), axis=1
    )
    valid = denom > 0
    if np.any(valid):
        dots = (arr.reshape(-1, arr.shape[-1])[valid] * recon.reshape(-1, recon.shape[-1])[valid]).sum(axis=1)
        mean_cos = float(np.mean(dots / denom[valid]))
    else:
        mean_cos = 0.0
    return q_latents, recon, packets, {"recon_mse": mse, "mean_cosine": mean_cos}


def _is_range_endpoint(text: str, start: int, end: int) -> bool:
    """Ignore prompt scale bounds ('-1〜1', '0-1', '0から1'), level labels ('レベル1'), and truncated tails ('0.4〜0')."""
    tok = text[start:end].translate(_MINUS_TRANS)
    before = text[:start].translate(_MINUS_TRANS)
    after = text[end:].translate(_MINUS_TRANS)
    if re.search(r"(?:レベル|ランク|段階|ステップ|Lv\.?|level)\s*$", before, flags=re.IGNORECASE):
        return True
    if tok in ("-1", "-1.0", "0", "0.0") and re.match(r"^\s*(?:[〜~～]|から|-)\s*\+?1(?:\.0+)?(?![0-9A-Za-z]|[.,][0-9])", after):
        return True
    if tok in ("1", "1.0", "+1", "+1.0") and re.search(r"(?<![0-9A-Za-z._])(?:-1(?:\.0+)?|0(?:\.0+)?)\s*(?:[〜~～]|から|-)\s*$", before):
        return True
    if tok == "0" and re.search(r"\d\.\d+\s*[〜~～]\s*$", before):
        return True
    return False


def _find_feature_spans(clause: str) -> list[tuple[int, int, str]]:
    hits: list[tuple[int, int, str]] = []
    for feat, feat_re in _FEATURE_PATTERNS.items():
        for m in re.finditer(feat_re, clause):
            hits.append((m.start(), m.end(), feat))
    hits.sort(key=lambda x: (-(x[1] - x[0]), x[0]))
    kept: list[tuple[int, int, str]] = []
    for st, en, feat in hits:
        if any(not (en <= ks or st >= ke) for ks, ke, _ in kept):
            continue
        kept.append((st, en, feat))
    kept.sort(key=lambda x: x[0])
    suppressed_ranges: list[tuple[int, int]] = []
    final_kept: list[tuple[int, int, str]] = []
    for st, en, feat in kept:
        if any(gs <= st < ge for gs, ge in suppressed_ranges):
            continue
        final_kept.append((st, en, feat))
        gm = _PARENTHETICAL_GLOSS_RE.match(clause, en)
        if gm is not None and re.search(_JA_QUAD_PATTERN, gm.group(0)) is None:
            suppressed_ranges.append((en, gm.end()))
    return final_kept


def _gap_is_clean(
    clause: str,
    start: int,
    end: int,
    *,
    other_spans: Sequence[tuple[int, int]],
    allow_topic_comma: bool = False,
) -> bool:
    if start > end:
        return False
    for s, e in other_spans:
        if s < end and e > start:
            return False
    for m in _ADVERSATIVE_CONNECTOR_RE.finditer(clause):
        if m.start() < end and m.end() > start:
            return False
    seg = clause[start:end]
    if allow_topic_comma:
        seg = re.sub(r"(?:ではなく|じゃなく|でなく|を除き|を除いて|以外)[、，,]", "", seg)
        seg = re.sub(r"(?<![いくただ])(?:では|には|は|が)[、，,]", "", seg)
    return re.search(r"[、，,]", seg) is None


def _expand_coord_quad_group(
    clause: str,
    quad_spans: Sequence[tuple[int, int, str]],
    seed_idx: int,
) -> list[int]:
    """Expand a quadrant index across adjacent quadrants linked solely by _COORD_QUAD_JOINER_RE."""
    left = seed_idx
    while left > 0 and _COORD_QUAD_JOINER_RE.match(clause[quad_spans[left - 1][1]:quad_spans[left][0]]) is not None:
        left -= 1
    right = seed_idx
    while right + 1 < len(quad_spans) and _COORD_QUAD_JOINER_RE.match(clause[quad_spans[right][1]:quad_spans[right + 1][0]]) is not None:
        right += 1
    return list(range(left, right + 1))


def _extract_superlative_claims(
    clause: str,
    feat_spans: Sequence[tuple[int, int, str]],
    quad_spans: Sequence[tuple[int, int, str]],
) -> list[tuple[str, frozenset[str]]]:
    pos_sups = [(m.start(), m.end()) for m in re.finditer(_POS_SUPERLATIVE_RE, clause)]
    min_exts = [(m.start(), m.end()) for m in re.finditer(_MIN_EXTREMUM_RE, clause)]
    all_exts = sorted(pos_sups + min_exts)
    if not pos_sups or not feat_spans or not quad_spans:
        return []
    raw_contrastive_neg = {
        i for i, (_, qe, _) in enumerate(quad_spans)
        if _CONTRASTIVE_NEG_QUAD_SUFFIX_RE.match(clause[qe:]) is not None
    }
    terminal_neg_indices = {
        i for i, (_, qe, _) in enumerate(quad_spans)
        if _TERMINAL_NEG_QUAD_SUFFIX_RE.match(clause[qe:]) is not None
    }
    contrastive_neg_indices = set(raw_contrastive_neg)
    for neg_i in list(raw_contrastive_neg):
        contrastive_neg_indices.update(_expand_coord_quad_group(clause, quad_spans, neg_i))
    all_terminal_neg = set(terminal_neg_indices)
    for neg_i in list(terminal_neg_indices):
        all_terminal_neg.update(_expand_coord_quad_group(clause, quad_spans, neg_i))
    neg_quad_indices = contrastive_neg_indices | all_terminal_neg
    out: list[tuple[str, frozenset[str]]] = []
    for f_idx, (f_start, f_end, feat) in enumerate(feat_spans):
        other_feats = [(s, e) for i, (s, e, _) in enumerate(feat_spans) if i != f_idx]
        quad_ranges = [(s, e) for s, e, _ in quad_spans]
        cand_sups: list[tuple[int, int, int]] = []
        for ps_st, ps_en in pos_sups:
            if ps_en <= f_start and f_start - ps_en <= 10:
                other_ext = [(s, e) for s, e in all_exts if not (s == ps_st and e == ps_en)]
                if _gap_is_clean(clause, ps_en, f_start, other_spans=other_feats + other_ext + quad_ranges):
                    cand_sups.append((f_start - ps_en, ps_st, ps_en))
            elif ps_st >= f_end and ps_st - f_end <= 10:
                other_ext = [(s, e) for s, e in all_exts if not (s == ps_st and e == ps_en)]
                if _gap_is_clean(clause, f_end, ps_st, other_spans=other_feats + other_ext + quad_ranges):
                    cand_sups.append((ps_st - f_end, ps_st, ps_en))
        if not cand_sups:
            continue
        cand_sups.sort(key=lambda x: (x[0], x[1]))
        _, ps_st, ps_en = cand_sups[0]
        pair_start = min(ps_st, f_start)
        pair_end = max(ps_en, f_end)
        other_ext = [(s, e) for s, e in all_exts if not (s == ps_st and e == ps_en)]

        win_end = min(len(clause), pair_end + 10)
        comma_m = re.search(r"[、，,]", clause[pair_end:win_end])
        if comma_m is not None:
            win_end = min(win_end, pair_end + comma_m.start())
        pol_adv_m = _ADVERSATIVE_CONNECTOR_RE.search(clause, pair_end, win_end)
        if pol_adv_m is not None and not pol_adv_m.group(0).startswith(("ません", "ない", "なかった")):
            win_end = min(win_end, pol_adv_m.start())
        mo_m = _SECONDARY_TOPIC_MO_RE.search(clause, pair_end, win_end)
        if mo_m is not None:
            win_end = min(win_end, mo_m.start())
        for s, _ in other_feats + other_ext + quad_ranges:
            if s >= pair_end:
                win_end = min(win_end, s)
        local_win = clause[pair_start:win_end]
        if re.search(_MIN_EXTREMUM_RE, local_win) or re.search(_NEG_POLARITY_RE, local_win):
            continue

        pred_end = min(len(clause), pair_end + 18)
        pred_comma = re.search(r"[、，,]", clause[pair_end:pred_end])
        if pred_comma is not None:
            pred_end = min(pred_end, pair_end + pred_comma.start())
        for s, _ in other_feats + other_ext + quad_ranges:
            if s >= pair_end:
                pred_end = min(pred_end, s)
        adv_m = _ADVERSATIVE_CONNECTOR_RE.search(clause, pair_end, pred_end)
        if adv_m is not None:
            if adv_m.group(0).startswith(("ません", "ない", "なかった")):
                continue
            pred_end = min(pred_end, adv_m.start())
        if _PREDICATE_NEG_RE.search(clause[pair_end:pred_end]) is not None:
            continue

        cand_quads: list[tuple[int, int, frozenset[str]]] = []
        for q_idx, (qs, qe, _) in enumerate(quad_spans):
            if q_idx in neg_quad_indices:
                continue
            other_q = [
                (s, e) for i, (s, e, _) in enumerate(quad_spans)
                if i != q_idx and i not in contrastive_neg_indices
            ]
            blockers = other_feats + other_ext + other_q
            if qs >= pair_end and qs - pair_end <= 24:
                group_idxs = _expand_coord_quad_group(clause, quad_spans, q_idx)
                if any(gi in neg_quad_indices for gi in group_idxs):
                    continue
                if re.match(r"^\s*が(?!\s*(?:該当|当た|あた|相当))", clause[quad_spans[group_idxs[-1]][1]:]) is not None:
                    continue
                if _gap_is_clean(clause, pair_end, qs, other_spans=blockers, allow_topic_comma=True):
                    qset = frozenset(quad_spans[gi][2] for gi in group_idxs)
                    cand_quads.append((qs - pair_end, 0, qset))
            elif qe <= pair_start and pair_start - qe <= 18:
                group_idxs = _expand_coord_quad_group(clause, quad_spans, q_idx)
                if any(gi in neg_quad_indices for gi in group_idxs):
                    continue
                if _gap_is_clean(clause, qe, pair_start, other_spans=blockers, allow_topic_comma=True):
                    qset = frozenset(quad_spans[gi][2] for gi in group_idxs)
                    cand_quads.append((pair_start - qe, 1, qset))
        if not cand_quads:
            continue
        cand_quads.sort(key=lambda x: (x[0], x[1]))
        out.append((feat, cand_quads[0][2]))
    return out


def _extract_japanese_feature_claims(text: str) -> dict[str, Any]:
    """Parse comparative superlative claim sets and signed numeric estimates per (feature, quadrant)."""
    comp_by_feat: dict[str, list[frozenset[str]]] = {f: [] for f in FEATURES}
    num_by_feat_quad: dict[str, dict[str, list[float]]] = {f: defaultdict(list) for f in FEATURES}
    p_fallback_num = re.compile(rf"{_NUM_PREFIX_GUARD}({_SIGNED_NUM_CORE}){_NUM_SUFFIX_GUARD}")
    active_quad: str | None = None

    for raw_ln in text.splitlines():
        ln = raw_ln.strip()
        if not ln:
            continue
        line_quads = {JA_TO_QUADRANT[q] for q in re.findall(_JA_QUAD_PATTERN, ln)}
        line_feats = list(dict.fromkeys(feat for _, _, feat in _find_feature_spans(ln)))
        if len(line_quads) >= 2:
            active_quad = None
        elif ln.startswith("#"):
            if len(line_quads) != 1:
                active_quad = None
                continue
            active_quad = next(iter(line_quads))
            if not line_feats:
                continue

        clauses = [c.strip() for c in re.split(r"[。；;]+", ln) if c.strip()]
        for clause in clauses:
            quad_spans = [(m.start(), m.end(), JA_TO_QUADRANT[m.group(0)]) for m in re.finditer(_JA_QUAD_PATTERN, clause)]
            clause_quads = {q for _, _, q in quad_spans}
            no_conflict = (active_quad is not None) and not (clause_quads - {active_quad})
            clause_matched_num = False

            feat_spans = _find_feature_spans(clause)
            for feat, qset in _extract_superlative_claims(clause, feat_spans, quad_spans):
                comp_by_feat[feat].append(qset)

            for idx, (f_start, f_end, feat) in enumerate(feat_spans):
                scope_end = feat_spans[idx + 1][0] if (idx + 1) < len(feat_spans) else len(clause)
                scope_quads = [(qs, qe, qk) for qs, qe, qk in quad_spans if f_end <= qs < scope_end]

                # Leading segment between feature name and first subsequent quadrant is scoped independently of scope_quads.
                prev_quads = [qk for _, qe, qk in quad_spans if qe <= f_start]
                target_quad = prev_quads[-1] if prev_quads else (active_quad if no_conflict else None)
                if target_quad is not None:
                    val_end = scope_quads[0][0] if scope_quads else scope_end
                    lead_seg = clause[f_end:val_end]
                    for m in p_fallback_num.finditer(lead_seg):
                        if _is_range_endpoint(lead_seg, m.start(), m.end()):
                            continue
                        val = _parse_signed_unit_float(m.group(1))
                        if _is_valid_feature_value(feat, val):
                            num_by_feat_quad[feat][target_quad].append(val)
                            clause_matched_num = True

                for q_idx, (qs, qe, qk) in enumerate(scope_quads):
                    seg_end = scope_quads[q_idx + 1][0] if (q_idx + 1) < len(scope_quads) else scope_end
                    seg = clause[qe:seg_end]
                    for m in p_fallback_num.finditer(seg):
                        if m.start() > 16:
                            break
                        if _is_range_endpoint(seg, m.start(), m.end()):
                            continue
                        val = _parse_signed_unit_float(m.group(1))
                        if _is_valid_feature_value(feat, val):
                            num_by_feat_quad[feat][qk].append(val)
                            clause_matched_num = True
                            break

            if not clause_matched_num and len(line_feats) == 1 and no_conflict:
                feat = line_feats[0]
                for m in p_fallback_num.finditer(clause):
                    if _is_range_endpoint(clause, m.start(), m.end()):
                        continue
                    val = _parse_signed_unit_float(m.group(1))
                    if _is_valid_feature_value(feat, val):
                        num_by_feat_quad[feat][active_quad].append(val)

    return {
        "comparative_winners": comp_by_feat,
        "numeric_values": {f: {q: list(vs) for q, vs in d.items()} for f, d in num_by_feat_quad.items()},
    }


def audit_japanese_text_facts(text: str, oracle: Mapping[str, Any]) -> dict[str, Any]:
    """Rule-based Japanese fact reader (NOT a human evaluation)."""
    parsed = _extract_japanese_feature_claims(text)
    comp_claims = 0
    comp_correct = 0
    num_claims = 0
    num_correct = 0
    num_abs_errs: list[float] = []
    recovered_features: set[str] = set()

    for feat in FEATURES:
        gold = oracle[feat]["argmax"]
        for pred_set in parsed["comparative_winners"][feat]:
            if len(pred_set) != 1:
                continue
            pred_q = next(iter(pred_set))
            comp_claims += 1
            if pred_q == gold:
                comp_correct += 1
                recovered_features.add(feat)
        for q_key, vals in parsed["numeric_values"][feat].items():
            ref_val = float(oracle[feat]["values"][q_key])
            for val in vals:
                err = abs(val - ref_val)
                num_claims += 1
                num_abs_errs.append(err)
                if err <= 0.15:
                    num_correct += 1
                    recovered_features.add(feat)

    total_claims = comp_claims + num_claims
    total_correct = comp_correct + num_correct
    return {
        "reader": "automated_rule_reader_not_human",
        "extracted_claims": total_claims,
        "claim_correct": total_correct,
        "comparative_claims": comp_claims,
        "comparative_correct": comp_correct,
        "numeric_claims": num_claims,
        "numeric_correct": num_correct,
        "numeric_mean_abs_error": (sum(num_abs_errs) / len(num_abs_errs)) if num_abs_errs else None,
        "fact_recovery_rate": len(recovered_features) / len(FEATURES),
        "unparseable": total_claims == 0,
    }


def audit_japanese_text_winner_recovery(
    text: str, oracle: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Reference-free unique-winner recovery audit across the 4 features.

    Classifies each feature strictly from the message text (without consulting oracle)
    into exactly one of: unique_winner, tied_winner, contradictory_winner, missing_winner.
    """
    parsed = _extract_japanese_feature_claims(text)
    per_feature: dict[str, dict[str, Any]] = {}
    counts = {
        "unique_winner": 0,
        "tied_winner": 0,
        "contradictory_winner": 0,
        "missing_winner": 0,
        "unique_winner_correct": 0,
    }
    for feat in FEATURES:
        comp_list = parsed["comparative_winners"][feat]
        comp_set = set(comp_list)
        if not comp_set:
            comp_status, comp_winner, comp_tied_set = "none", None, None
        elif len(comp_set) == 1:
            only_set = next(iter(comp_set))
            if len(only_set) == 1:
                comp_status, comp_winner, comp_tied_set = "unique", next(iter(only_set)), None
            else:
                comp_status, comp_winner, comp_tied_set = "tied", None, only_set
        else:
            comp_status, comp_winner, comp_tied_set = "contradictory", None, None

        q_vals = parsed["numeric_values"][feat]
        num_tied_set: frozenset[str] | None = None
        if len(q_vals) < len(QUADRANTS):
            num_status, num_winner = "missing", None
        else:
            all_single = all(len(set(q_vals[q])) == 1 for q in QUADRANTS)
            strict_winners = [
                q for q in QUADRANTS
                if min(q_vals[q]) > max(max(q_vals[o]) for o in QUADRANTS if o != q)
            ]
            if len(strict_winners) == 1:
                num_status, num_winner = "unique", strict_winners[0]
            elif all_single:
                single_map = {q: q_vals[q][0] for q in QUADRANTS}
                max_v = max(single_map.values())
                tied = [q for q in QUADRANTS if single_map[q] == max_v]
                if len(tied) >= 2:
                    num_status, num_winner, num_tied_set = "tied", None, frozenset(tied)
                else:
                    num_status, num_winner = "unique", tied[0]
            else:
                num_status, num_winner = "contradictory", None

        if comp_status == "contradictory" or num_status == "contradictory":
            status, pred_winner = "contradictory_winner", None
        elif comp_status == "tied":
            if num_status == "missing" or (num_status == "tied" and num_tied_set == comp_tied_set):
                status, pred_winner = "tied_winner", None
            else:
                status, pred_winner = "contradictory_winner", None
        elif comp_status == "unique" and num_status == "unique":
            if comp_winner == num_winner:
                status, pred_winner = "unique_winner", comp_winner
            else:
                status, pred_winner = "contradictory_winner", None
        elif comp_status == "unique" and num_status == "tied":
            status, pred_winner = "contradictory_winner", None
        elif comp_status == "unique":
            status, pred_winner = "unique_winner", comp_winner
        elif num_status == "unique":
            status, pred_winner = "unique_winner", num_winner
        elif num_status == "tied":
            status, pred_winner = "tied_winner", None
        else:
            status, pred_winner = "missing_winner", None

        counts[status] += 1
        correct: bool | None = None
        if oracle is not None:
            gold = oracle[feat]["argmax"]
            correct = (status == "unique_winner" and pred_winner == gold)
            if correct:
                counts["unique_winner_correct"] += 1
        per_feature[feat] = {
            "status": status,
            "pred_winner": pred_winner,
            "correct": correct,
            "comparative_claims": len(comp_list),
            "numeric_quadrants_covered": len(q_vals),
        }

    n_feat = len(FEATURES)
    n_unique = counts["unique_winner"]
    has_oracle = oracle is not None
    return {
        "reader": "automated_rule_reader_not_human",
        "per_feature": per_feature,
        "counts": {"total": n_feat, **counts},
        "unique_winner_identifiable_rate": n_unique / n_feat,
        "unique_winner_accuracy": (counts["unique_winner_correct"] / n_feat) if has_oracle else None,
        "conditional_winner_accuracy": (
            (counts["unique_winner_correct"] / n_unique) if (has_oracle and n_unique > 0) else (0.0 if (has_oracle and n_unique == 0) else None)
        ),
        "tied_winner_rate": counts["tied_winner"] / n_feat,
        "missing_winner_rate": counts["missing_winner"] / n_feat,
        "contradictory_winner_rate": counts["contradictory_winner"] / n_feat,
    }


def summarize_winner_recovery_with_receiver(
    entries: Sequence[Mapping[str, Any]],
    msg_map: Mapping[str, Mapping[str, Any]],
    receiver_records: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Aggregate reference-free unique-winner recovery and paired receiver conditional accuracy."""
    rec_by_key: dict[tuple[str, str], float] = {}
    if receiver_records is not None:
        for r in receiver_records:
            rec_by_key[(r["child_id"], r["feature"])] = float(r["score"])

    counts = {
        "total": 0,
        "unique_winner": 0,
        "unique_winner_correct": 0,
        "tied_winner": 0,
        "missing_winner": 0,
        "contradictory_winner": 0,
    }
    recv_correct_scores: list[float] = []
    recv_not_correct_scores: list[float] = []
    recv_by_bucket: dict[str, list[float]] = {
        "unique_winner_correct": [],
        "unique_winner_wrong": [],
        "tied_winner": [],
        "missing_winner": [],
        "contradictory_winner": [],
    }
    for e in entries:
        cid = e["child_id"]
        res = audit_japanese_text_winner_recovery(msg_map[cid]["text"], e["oracles"])
        for feat in FEATURES:
            pf_item = res["per_feature"][feat]
            st = pf_item["status"]
            counts["total"] += 1
            counts[st] += 1
            is_corr = bool(pf_item["correct"])
            if is_corr:
                counts["unique_winner_correct"] += 1
            if (cid, feat) in rec_by_key:
                sc = rec_by_key[(cid, feat)]
                if is_corr:
                    recv_correct_scores.append(sc)
                    recv_by_bucket["unique_winner_correct"].append(sc)
                else:
                    recv_not_correct_scores.append(sc)
                    bname = "unique_winner_wrong" if st == "unique_winner" else st
                    recv_by_bucket[bname].append(sc)

    total = max(1, counts["total"])
    n_unique = counts["unique_winner"]
    out: dict[str, Any] = {
        "reader": "automated_rule_reader_not_human",
        "counts": counts,
        "unique_winner_identifiable_rate": counts["unique_winner"] / total,
        "unique_winner_accuracy": counts["unique_winner_correct"] / total,
        "conditional_winner_accuracy": (counts["unique_winner_correct"] / n_unique) if n_unique > 0 else None,
        "tied_winner_rate": counts["tied_winner"] / total,
        "missing_winner_rate": counts["missing_winner"] / total,
        "contradictory_winner_rate": counts["contradictory_winner"] / total,
    }
    if receiver_records is not None:
        out["receiver_accuracy_when_winner_correct"] = (
            (sum(recv_correct_scores) / len(recv_correct_scores)) if recv_correct_scores else None
        )
        out["n_winner_correct"] = len(recv_correct_scores)
        out["receiver_accuracy_when_winner_not_correct"] = (
            (sum(recv_not_correct_scores) / len(recv_not_correct_scores)) if recv_not_correct_scores else None
        )
        out["n_winner_not_correct"] = len(recv_not_correct_scores)
        out["receiver_accuracy_by_bucket"] = {
            k: {
                "count": len(vs),
                "mean_score": (sum(vs) / len(vs)) if vs else None,
            }
            for k, vs in recv_by_bucket.items()
        }
    return out


def compute_feature_quadrant_balanced_accuracy(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute 4x4 feature x gold_quadrant balanced macro accuracy and per-cell counts."""
    buckets: dict[tuple[str, str], list[float]] = {
        (feat, quad): [] for feat in FEATURES for quad in QUADRANTS
    }
    for r in records:
        key = (r["feature"], r["gold_quadrant"])
        if key not in buckets:
            raise ValueError(f"Unexpected (feature, gold_quadrant) cell: {key!r}")
        buckets[key].append(float(r["score"]))
    cells: dict[str, dict[str, dict[str, Any]]] = {}
    non_empty_means: list[float] = []
    per_feature_macro: dict[str, float | None] = {}
    for feat in FEATURES:
        row_means: list[float] = []
        cells[feat] = {}
        for quad in QUADRANTS:
            vs = buckets[(feat, quad)]
            m = (sum(vs) / len(vs)) if vs else None
            cells[feat][quad] = {"count": len(vs), "mean_score": m}
            if m is not None:
                row_means.append(m)
                non_empty_means.append(m)
        per_feature_macro[feat] = (sum(row_means) / len(row_means)) if row_means else None
    return {
        "balanced_accuracy": (sum(non_empty_means) / len(non_empty_means)) if non_empty_means else None,
        "non_empty_cells": len(non_empty_means),
        "total_cells": len(FEATURES) * len(QUADRANTS),
        "all_16_cells_present": len(non_empty_means) == len(FEATURES) * len(QUADRANTS),
        "per_feature_balanced_accuracy": per_feature_macro,
        "cells": cells,
    }


def evaluate_question_prior_baseline(
    dev_entries: Sequence[Mapping[str, Any]],
    eval_entries: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Fit per-feature majority quadrant on dev (ties broken by QUADRANTS order) and evaluate on eval."""
    prior_map: dict[str, str] = {}
    dev_counts: dict[str, dict[str, int]] = {}
    for feat in FEATURES:
        cnt = Counter(e["oracles"][feat]["argmax"] for e in dev_entries)
        dev_counts[feat] = {q: int(cnt[q]) for q in QUADRANTS}
        prior_map[feat] = max(QUADRANTS, key=lambda q: (cnt[q], -QUADRANTS.index(q)))

    records: list[dict[str, Any]] = []
    for e in eval_entries:
        for feat in FEATURES:
            gold = e["oracles"][feat]["argmax"]
            pred = prior_map[feat]
            sc = 1.0 if pred == gold else 0.0
            records.append({
                "child_id": e["child_id"],
                "parent_id": e["parent_id"],
                "stratum": e["stratum"],
                "feature": feat,
                "gold_quadrant": gold,
                "pred_quadrant": pred,
                "score": sc,
            })
    correct = int(sum(r["score"] for r in records))
    total = len(records)
    pmap = _parent_scores_from_records(records)
    ordered = sorted(eval_entries, key=lambda x: x["child_id"])
    contrast_audit = pf.evaluate_same_image_feature_contrasts(
        [e["oracles"] for e in ordered],
        [dict(prior_map) for _ in ordered],
    )
    pair_both_count = int(round(
        contrast_audit["decoupled_pair_both_correct_rate"] * contrast_audit["total_decoupled_pairs"]
    ))
    per_feature = {
        feat: sum(r["score"] for r in records if r["feature"] == feat) / max(1, sum(r["feature"] == feat for r in records))
        for feat in FEATURES
    }
    return {
        "prior_by_feature": prior_map,
        "dev_counts_by_feature": dev_counts,
        "correct": correct,
        "total": total,
        "accuracy": (correct / total) if total else None,
        "parent_mean_accuracy": (sum(v["mean_score"] for v in pmap.values()) / len(pmap)) if pmap else None,
        "per_feature_accuracy": per_feature,
        "decoupled_pair_both_correct_count": pair_both_count,
        "total_decoupled_pairs": contrast_audit["total_decoupled_pairs"],
        "decoupled_pair_both_correct_rate": contrast_audit["decoupled_pair_both_correct_rate"],
        "same_image_feature_contrasts": contrast_audit,
        "balanced_4x4": compute_feature_quadrant_balanced_accuracy(records),
    }


def evaluate_start_conditions(
    direct_accuracy: float,
    numeric_accuracy: float,
    none_accuracy: float,
    none_ci_lower95: float | None = None,
) -> tuple[bool, bool]:
    """Evaluate tightened Section 16 start conditions (none_text 95% CI lower bound must be <= 0.25)."""
    bias_or_leakage_flag = (none_ci_lower95 is not None) and (none_ci_lower95 > 0.25)
    start_ok = (
        direct_accuracy >= 0.75
        and numeric_accuracy >= 0.90
        and abs(none_accuracy - 0.25) <= 0.10
        and not bias_or_leakage_flag
    )
    return start_ok, bias_or_leakage_flag


def stratified_paired_bootstrap_bonferroni(
    diffs: Mapping[str, Sequence[float]],
    strata: Sequence[str],
    *,
    primary_keys: Sequence[str] = (),
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
    m_bonferroni: int = 3,
) -> dict[str, Any]:
    """Compute stratified paired bootstrap 95% CIs plus optional M-way Bonferroni CIs."""
    import numpy as np
    from experiments.common.power import _group_by_stratum

    if type(m_bonferroni) is not int or m_bonferroni <= 0:
        raise ValueError(f"m_bonferroni must be a positive int, got {m_bonferroni!r}")
    mat, keys, sizes, slices = _group_by_stratum(diffs, strata)
    rng = np.random.default_rng(seed)
    n_rows, n_cols = mat.shape
    totals = np.zeros((draws, n_cols), dtype=np.float64)
    for start, end in slices:
        cnt = end - start
        for first in range(0, draws, 128):
            batch = totals[first:first + 128]
            ids = rng.integers(start, end, size=(len(batch), cnt))
            batch += mat[ids].sum(axis=1)
    samples = totals / n_rows
    lo95, hi95 = np.percentile(samples, [2.5, 97.5], axis=0, method="linear")
    lo_b = hi_b = None
    bonf_lo_key = bonf_hi_key = None
    if m_bonferroni > 1:
        alpha_bonf = 0.05 / m_bonferroni
        lo_b, hi_b = np.percentile(
            samples, [100.0 * alpha_bonf / 2.0, 100.0 * (1.0 - alpha_bonf / 2.0)],
            axis=0, method="linear",
        )
        if m_bonferroni == 3:
            bonf_lo_key, bonf_hi_key = "lower98_33", "upper98_33"
        else:
            pct = f"{round(100.0 * (1.0 - alpha_bonf), 2):.2f}".rstrip("0").rstrip(".").replace(".", "_")
            bonf_lo_key, bonf_hi_key = f"lower{pct}", f"upper{pct}"
    means = mat.mean(axis=0)
    primary_set = set(primary_keys)
    out = {}
    for idx, key in enumerate(keys):
        item = {
            "mean": round(float(means[idx]), 12),
            "lower95": round(float(lo95[idx]), 12),
            "upper95": round(float(hi95[idx]), 12),
        }
        if m_bonferroni > 1 and (not primary_set or key in primary_set):
            item[bonf_lo_key] = round(float(lo_b[idx]), 12)
            item[bonf_hi_key] = round(float(hi_b[idx]), 12)
        out[key] = item
    return {
        "parents": n_rows,
        "strata": sizes,
        "seed": seed,
        "draws": draws,
        "m_bonferroni": m_bonferroni,
        "differences": out,
    }


def estimate_v5_power(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    strata: Sequence[str],
    *,
    candidate_ns: Sequence[int] = (96, 128, 256, 512),
    target_power: float = 0.80,
    sim_reps: int = 400,
    ci_draws: int = 1000,
    seed: int = BOOTSTRAP_SEED,
    m_bonferroni: int = 3,
) -> dict[str, Any]:
    """Bootstrap power curve for V5 contrast mean(a-b) >= 0.10 and lower CI > 0."""
    import numpy as np

    diff = np.asarray(scores_a, dtype=np.float64) - np.asarray(scores_b, dtype=np.float64)
    n_dev = len(strata)
    if len(diff) != n_dev:
        raise ValueError("Score arrays and strata length mismatch")
    unique_strata = sorted(set(strata))
    stratum_idx = {s: np.asarray([i for i, v in enumerate(strata) if v == s], dtype=np.int64) for s in unique_strata}
    rng = np.random.default_rng(seed)
    alpha_b = 0.05 / m_bonferroni
    p_lo_b = 100.0 * alpha_b / 2.0
    curve = []
    rec_n = None
    for total_n in candidate_ns:
        weights = np.array([len(stratum_idx[s]) / n_dev for s in unique_strata], dtype=np.float64)
        raw_alloc = weights * total_n
        alloc_arr = np.maximum(2, np.floor(raw_alloc).astype(int))
        while int(alloc_arr.sum()) < total_n:
            alloc_arr[int(np.argmax(raw_alloc - alloc_arr))] += 1
        while int(alloc_arr.sum()) > total_n:
            cands = np.where(alloc_arr > 2)[0]
            alloc_arr[cands[int(np.argmax(alloc_arr[cands] - raw_alloc[cands]))]] -= 1
        alloc = {s: int(alloc_arr[i]) for i, s in enumerate(unique_strata)}
        pass95 = 0
        pass_bonf = 0
        for _ in range(sim_reps):
            picked = np.concatenate([rng.choice(stratum_idx[s], size=alloc[s], replace=True) for s in unique_strata])
            sd = diff[picked]
            if float(sd.mean()) < 0.10:
                continue
            totals = np.zeros(ci_draws, dtype=np.float64)
            offset = 0
            for s in unique_strata:
                k = alloc[s]
                ids = rng.integers(offset, offset + k, size=(ci_draws, k))
                totals += sd[ids].sum(axis=1)
                offset += k
            dist = totals / total_n
            if float(np.percentile(dist, 2.5, method="linear")) > 0.0:
                pass95 += 1
            if float(np.percentile(dist, p_lo_b, method="linear")) > 0.0:
                pass_bonf += 1
        pwr95 = pass95 / sim_reps
        pwr_b = pass_bonf / sim_reps
        curve.append({
            "n_parents": int(total_n),
            "power_95": round(pwr95, 4),
            "power_bonferroni_m3": round(pwr_b, 4),
        })
        if rec_n is None and pwr_b >= target_power:
            rec_n = int(total_n)
    return {
        "dev_parents": int(n_dev),
        "dev_mean_diff": round(float(diff.mean()), 6),
        "target_power": target_power,
        "sim_reps": sim_reps,
        "ci_draws": ci_draws,
        "m_bonferroni": m_bonferroni,
        "curve": curve,
        "recommended_n_bonferroni": rec_n,
    }


def progressive_greedy_generate(
    step_fn: Callable[[Any, int, Sequence[int]], tuple[Any, list[int], str]],
    initial_state: Any,
    *,
    stages: Sequence[int] = (512, 2048, 8192),
    eos_token_ids: Sequence[int] = (),
) -> tuple[list[int], str, int]:
    """Run staged greedy generation (512 -> 2048 -> 8192) advancing only non-stopped runs."""
    state = initial_state
    generated: list[int] = []
    stop_reason = "max_new_tokens"
    calls = 0
    prev_limit = 0
    for limit in stages:
        delta = limit - prev_limit
        if delta <= 0:
            raise ValueError(f"Non-increasing progressive stage limits: {stages!r}")
        state, chunk, stop_reason = step_fn(state, delta, eos_token_ids)
        calls += 1
        generated.extend(chunk)
        prev_limit = limit
        if stop_reason == "eos":
            break
    return generated, stop_reason, calls


def build_cross_parent_donor_map(entries: Sequence[Mapping[str, Any]], seed: int = TRAIN_SEED) -> dict[str, str]:
    """Deterministically assign each child_id a donor from a different parent_id in the same split."""
    import random

    rng = random.Random(seed)
    by_split: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for e in entries:
        by_split[e["split"]].append(e)
    donors: dict[str, str] = {}
    for split, items in sorted(by_split.items()):
        ordered = sorted(items, key=lambda x: x["child_id"])
        ids = [x["child_id"] for x in ordered]
        parent_of = {x["child_id"]: x["parent_id"] for x in ordered}
        if len(set(parent_of.values())) < 2:
            raise ValueError(f"Split {split!r} requires at least 2 distinct parents for swapped donors")
        for cid in ids:
            candidates = [d for d in ids if parent_of[d] != parent_of[cid]]
            donor = candidates[rng.randrange(len(candidates))]
            if donor == cid or parent_of[donor] == parent_of[cid]:
                raise ValueError("Invalid cross-parent donor selection")
            donors[cid] = donor
    return donors


def _load_vl_model(model_key: str, model_dir: Path):
    import torch
    import transformers
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    if transformers.__version__ != "5.27.1":
        raise RuntimeError(f"Expected Transformers 5.27.1, got {transformers.__version__}")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("A CUDA device with native BF16 support is required")
    capacity = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.reset_peak_memory_stats()
    snap = pf.verify_snapshot(model_dir, capacity)
    processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
    model, loading = Qwen3VLForConditionalGeneration.from_pretrained(
        model_dir,
        local_files_only=True,
        use_safetensors=True,
        trust_remote_code=False,
        dtype=torch.bfloat16,
        output_loading_info=True,
    )
    if any(loading.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError(f"Model {model_key!r} did not fully load: {loading!r}")
    model.eval().to("cuda")
    if any(p.dtype != torch.bfloat16 for p in model.parameters()):
        raise ValueError(f"Expected BF16 parameters for {model_key!r}")
    for p in model.parameters():
        p.requires_grad_(False)
    return model, processor, snap


def _check_vram(limit_bytes: int, label: str) -> int:
    import torch

    torch.cuda.synchronize()
    peak = int(torch.cuda.max_memory_reserved())
    if peak > limit_bytes:
        raise RuntimeError(f"[{label}] Peak reserved VRAM ({peak} B) exceeded 85% limit ({limit_bytes} B)")
    return peak


def _check_symbol_ids(processor) -> list[int]:
    tok = processor.tokenizer
    ids = []
    for sym in SYMBOLS:
        enc = tok.encode(sym, add_special_tokens=False)
        if len(enc) != 1 or type(enc[0]) is not int:
            raise ValueError(f"Symbol {sym!r} did not encode to a single token: {enc!r}")
        ids.append(enc[0])
    if len(set(ids)) != 4 or ids != EXPECTED_SYMBOL_IDS:
        raise ValueError(f"Unexpected A/B/C/D token IDs: {ids!r} (expected {EXPECTED_SYMBOL_IDS!r})")
    return ids


def _eos_token_ids(model, processor) -> list[int]:
    ids: set[int] = set()
    tok = processor.tokenizer
    if type(tok.eos_token_id) is int:
        ids.add(tok.eos_token_id)
    cfg_eos = getattr(model.config.text_config, "eos_token_id", None)
    if type(cfg_eos) is int:
        ids.add(cfg_eos)
    elif isinstance(cfg_eos, (list, tuple)):
        ids.update(int(x) for x in cfg_eos if type(x) is int)
    for special in ("<|im_end|>", "<|endoftext|>"):
        tid = tok.convert_tokens_to_ids(special)
        if type(tid) is int and tid >= 0 and tid != tok.unk_token_id:
            ids.add(tid)
    return sorted(ids)


def _load_pil_image(image_dir: Path, entry: Mapping[str, Any]):
    from PIL import Image

    path = image_dir / entry["image_filename"]
    if not path.is_file():
        raise FileNotFoundError(path)
    expected_sha = entry.get("srgb_448_sha256")
    if expected_sha and _sha256_file(path) != expected_sha:
        raise ValueError(f"Processed image SHA-256 mismatch for {entry['child_id']!r}: {path}")
    with Image.open(path) as im:
        rgb = im.convert("RGB")
        if rgb.size != (pf.IMAGE_SIDE, pf.IMAGE_SIDE):
            raise ValueError(f"Expected 448x448 processed PNG for {entry['child_id']!r}, got {rgb.size}")
        return rgb.copy()


def _forward_last_logits_multimodal(model, processor, rgb, prompt_text: str):
    import torch

    chat = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt_text}]}]
    rendered = processor.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
    batch = processor(text=[rendered], images=[rgb], return_tensors="pt").to("cuda")
    with torch.inference_mode():
        model.model.rope_deltas = None
        out = model.model(**batch, output_hidden_states=False, use_cache=False, return_dict=True)
        head = model.get_output_embeddings()
        return head(out.last_hidden_state[0, -1, :]).float()


def _forward_last_logits_multimodal_batched(model, processor, rgbs: Sequence[Any], prompts: Sequence[str]):
    import torch

    texts = []
    for p in prompts:
        chat = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": p}]}]
        texts.append(processor.apply_chat_template(chat, tokenize=False, add_generation_prompt=True))
    orig_padding_side = processor.tokenizer.padding_side
    processor.tokenizer.padding_side = "left"
    try:
        batch = processor(text=texts, images=list(rgbs), padding=True, return_tensors="pt").to("cuda")
    finally:
        processor.tokenizer.padding_side = orig_padding_side
    with torch.inference_mode():
        model.model.rope_deltas = None
        out = model.model(**batch, output_hidden_states=False, use_cache=False, return_dict=True)
        head = model.get_output_embeddings()
        return head(out.last_hidden_state[:, -1, :]).float()


def _forward_last_logits_text(model, processor, prompt_text: str):
    import torch

    tok = processor.tokenizer
    chat = [{"role": "user", "content": prompt_text}]
    rendered = tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
    ids = tok.encode(rendered, add_special_tokens=False)
    cfg = model.config
    if cfg.image_token_id in ids or cfg.video_token_id in ids:
        raise ValueError("Text receiver prompt contains forbidden image/video placeholder token")
    inp = torch.tensor([ids], dtype=torch.long, device="cuda")
    mask = torch.ones_like(inp)
    pos3 = torch.arange(len(ids), dtype=torch.long, device="cuda").view(1, 1, -1).expand(3, 1, -1)
    with torch.inference_mode():
        model.model.rope_deltas = None
        out = model.model(
            input_ids=inp, attention_mask=mask, position_ids=pos3,
            pixel_values=None, image_grid_thw=None, mm_token_type_ids=None,
            use_cache=False, return_dict=True,
        )
        head = model.get_output_embeddings()
        return head(out.last_hidden_state[0, -1, :]).float()


def _chunk_indices_by_token_budget(
    lengths: Sequence[int], max_batch_size: int = 16, max_batch_tokens: int = 3072
) -> list[list[int]]:
    """Group prompt indices sorted by length so batch_len * width <= max_batch_tokens."""
    if max_batch_size <= 0 or max_batch_tokens <= 0:
        raise ValueError("Batch limits must be positive")
    order = sorted(range(len(lengths)), key=lambda i: (lengths[i], i))
    chunks: list[list[int]] = []
    cur: list[int] = []
    cur_max = 0
    for idx in order:
        ln = int(lengths[idx])
        new_max = max(cur_max, ln)
        if cur and (len(cur) >= max_batch_size or (len(cur) + 1) * new_max > max_batch_tokens):
            chunks.append(cur)
            cur = [idx]
            cur_max = ln
        else:
            cur.append(idx)
            cur_max = new_max
    if cur:
        chunks.append(cur)
    return chunks


def _forward_chunked_text_logits(model, head, ids: Sequence[int], chunk_sz: int = 512):
    """Evaluate a long bs=1 text prompt via StaticCache chunked prefill to cap VRAM."""
    import torch
    from transformers import StaticCache

    cache = None
    last_h = None
    try:
        model.model.rope_deltas = None
        cache = StaticCache(config=model.config, max_cache_len=len(ids))
        for s in range(0, len(ids), chunk_sz):
            sub = ids[s:s + chunk_sz]
            inp = torch.tensor([sub], dtype=torch.long, device="cuda")
            pos3 = torch.arange(s, s + len(sub), dtype=torch.long, device="cuda").view(1, 1, -1).expand(3, 1, -1)
            cpos = torch.arange(s, s + len(sub), dtype=torch.long, device="cuda")
            out = model.model(
                input_ids=inp, attention_mask=None, position_ids=pos3,
                cache=cache, cache_position=cpos,
                pixel_values=None, image_grid_thw=None, mm_token_type_ids=None,
                use_cache=True, return_dict=True,
            )
            last_h = out.last_hidden_state[0, -1, :]
            del out, inp, pos3, cpos
        return head(last_h).float()
    finally:
        del cache, last_h


def _run_text_prompts_batched(
    model,
    processor,
    prompts: Sequence[str],
    *,
    batch_size: int = 16,
    max_batch_tokens: int = 1536,
    long_prompt_threshold: int = 512,
    prefill_chunk_size: int = 512,
    on_row=None,
):
    import torch

    tok = processor.tokenizer
    cfg = model.config
    pad_id = tok.pad_token_id if type(tok.pad_token_id) is int else (tok.eos_token_id or 0)
    id_lists = []
    for p in prompts:
        chat = [{"role": "user", "content": p}]
        rendered = tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
        ids = tok.encode(rendered, add_special_tokens=False)
        if cfg.image_token_id in ids or cfg.video_token_id in ids:
            raise ValueError("Text receiver prompt contains forbidden image/video placeholder token")
        id_lists.append(ids)
    short_indices = [i for i, x in enumerate(id_lists) if len(x) <= long_prompt_threshold]
    long_indices = [i for i, x in enumerate(id_lists) if len(x) > long_prompt_threshold]
    head = model.get_output_embeddings()
    outputs = [None] * len(id_lists)
    with torch.inference_mode():
        short_chunks = _chunk_indices_by_token_budget(
            [len(id_lists[i]) for i in short_indices], batch_size, max_batch_tokens
        )
        prev_shape = None
        for rel_chunk in short_chunks:
            chunk_idx = [short_indices[r] for r in rel_chunk]
            width = max(len(id_lists[i]) for i in chunk_idx)
            cur_shape = (len(chunk_idx), width)
            if prev_shape is not None and cur_shape != prev_shape:
                if hasattr(torch._C, "_cuda_clearCublasWorkspaces"):
                    torch._C._cuda_clearCublasWorkspaces()
                torch.cuda.empty_cache()
            prev_shape = cur_shape
            inp = torch.full((len(chunk_idx), width), pad_id, dtype=torch.long, device="cuda")
            mask = torch.zeros_like(inp)
            for b, i_orig in enumerate(chunk_idx):
                ids = id_lists[i_orig]
                inp[b, :len(ids)] = torch.tensor(ids, dtype=torch.long, device="cuda")
                mask[b, :len(ids)] = 1
            pos3 = torch.arange(width, dtype=torch.long, device="cuda").view(1, 1, -1).expand(3, len(chunk_idx), -1)
            model.model.rope_deltas = None
            out = model.model(
                input_ids=inp, attention_mask=mask, position_ids=pos3,
                pixel_values=None, image_grid_thw=None, mm_token_type_ids=None,
                use_cache=False, return_dict=True,
            )
            last_idx = mask.sum(dim=1) - 1
            last_h = out.last_hidden_state[torch.arange(len(chunk_idx), device="cuda"), last_idx, :]
            logits_b = head(last_h).float()
            for b, i_orig in enumerate(chunk_idx):
                outputs[i_orig] = on_row(logits_b[b]) if on_row is not None else logits_b[b].cpu()
            del out, last_h, logits_b, inp, mask, pos3
        if long_indices:
            gc.collect()
            if hasattr(torch._C, "_cuda_clearCublasWorkspaces"):
                torch._C._cuda_clearCublasWorkspaces()
            torch.cuda.empty_cache()
            for i_orig in long_indices:
                lg = _forward_chunked_text_logits(model, head, id_lists[i_orig], chunk_sz=prefill_chunk_size)
                outputs[i_orig] = on_row(lg) if on_row is not None else lg.cpu()
                del lg
            gc.collect()
            if hasattr(torch._C, "_cuda_clearCublasWorkspaces"):
                torch._C._cuda_clearCublasWorkspaces()
            torch.cuda.empty_cache()
    return outputs


def _forward_last_logits_text_batched(
    model, processor, prompts: Sequence[str], batch_size: int = 16, max_batch_tokens: int = 2048
):
    import torch

    rows = _run_text_prompts_batched(
        model, processor, prompts, batch_size=batch_size, max_batch_tokens=max_batch_tokens, on_row=None
    )
    return torch.stack(rows, dim=0)


def _logits_stats(full_logits, sym_ids: Sequence[int]) -> tuple[list[float], bool, float]:
    import torch

    if not torch.isfinite(full_logits).all():
        raise ValueError("Non-finite full-vocabulary logits")
    sym_t = torch.tensor(list(sym_ids), dtype=torch.long, device=full_logits.device)
    probs = torch.softmax(full_logits, dim=-1)
    valid_mass = float(probs[sym_t].sum().item())
    top1_id = int(torch.argmax(full_logits).item())
    return full_logits[sym_t].tolist(), (top1_id in set(sym_ids)), valid_mass


def _record_strict_valid_score(r: Mapping[str, Any]) -> float:
    if "strict_valid_score" in r:
        return float(r["strict_valid_score"])
    return float(r["score"]) if r.get("full_vocab_top1_is_valid") else 0.0


def _parent_scores_from_records(
    records: Sequence[Mapping[str, Any]],
    *,
    strict_valid: bool = False,
) -> dict[str, dict[str, Any]]:
    score_fn = _record_strict_valid_score if strict_valid else (lambda x: float(x["score"]))
    by_parent: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for r in records:
        by_parent[r["parent_id"]].append(r)
    out = {}
    for pid, items in sorted(by_parent.items()):
        out[pid] = {
            "stratum": items[0]["stratum"],
            "mean_score": sum(score_fn(x) for x in items) / len(items),
            "by_feature": {
                f: sum(score_fn(x) for x in items if x["feature"] == f) / max(1, sum(x["feature"] == f for x in items))
                for f in FEATURES
            },
        }
    return out


def _feature_difficulty_quartiles(dev_entries: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, float]]:
    import numpy as np

    out = {}
    for feat in FEATURES:
        vals = [float(e["oracles"][feat]["top1_minus_top2"]) for e in dev_entries]
        q25, q50, q75 = np.quantile(vals, [0.25, 0.50, 0.75])
        out[feat] = {"p25": float(q25), "p50": float(q50), "p75": float(q75)}
    return out


def _feature_difficulty_medians(dev_entries: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    quarts = _feature_difficulty_quartiles(dev_entries)
    return {feat: quarts[feat]["p50"] for feat in FEATURES}


def select_start_check_model(
    results_models: Mapping[str, Mapping[str, Any]],
    model_compare: Mapping[str, Any],
) -> tuple[str, str]:
    """Select 4b vs 2b using Section 28.3 and a PR #4 diagnostic tie-break.

    When neither model reaches direct_image >= 0.75, selecting 4b via
    numeric_table comprehension (4b - 2b >= 0.10, lower95 > 0) is a PR #4
    diagnostic extension and a deviation from docs/plan.md Section 28.3 item 3's
    task-revision rule; the formal gate verdict remains held (保留).
    """
    ok2 = bool(results_models["2b"]["start_conditions_met"])
    ok4 = bool(results_models["4b"]["start_conditions_met"])
    c_direct = model_compare["differences"]["4b_minus_2b_direct"]
    c_numeric = model_compare["differences"]["4b_minus_2b_numeric"]
    if ok4 and not ok2:
        return "4b", "4b_met_full_start_conditions"
    if ok2 and not ok4:
        return "2b", "2b_met_full_start_conditions"
    if c_direct["mean"] >= 0.05 and c_direct["lower95"] > 0.0:
        return "4b", "4b_direct_exceeded_2b_by_5pt"
    if (not ok2 and not ok4) and (c_numeric["mean"] >= 0.10 and c_numeric["lower95"] > 0.0):
        return "4b", "neither_met_direct_75_selected_4b_for_receiver_numeric_comprehension"
    return "2b", "default_2b_within_5pt"


def _summarize_arm_records(
    records: Sequence[Mapping[str, Any]],
    entries_by_id: Mapping[str, Mapping[str, Any]],
    diff_medians: Mapping[str, float],
    diff_quartiles: Mapping[str, Mapping[str, float]] | None = None,
) -> dict[str, Any]:
    overall = sum(r["score"] for r in records) / len(records)
    per_feat = {}
    for feat in FEATURES:
        sub = [r for r in records if r["feature"] == feat]
        per_feat[feat] = sum(r["score"] for r in sub) / len(sub)
    by_diff = {}
    for label in ("clear_margin", "near_tie"):
        sub = [
            r for r in records
            if (float(entries_by_id[r["child_id"]]["oracles"][r["feature"]]["top1_minus_top2"]) >= diff_medians[r["feature"]])
            == (label == "clear_margin")
        ]
        by_diff[label] = (sum(r["score"] for r in sub) / len(sub)) if sub else None
    by_quartile: dict[str, float | None] | None = None
    if diff_quartiles is not None:
        buckets: dict[str, list[float]] = {
            "q1_narrowest": [], "q2": [], "q3": [], "q4_widest": [],
        }
        for r in records:
            feat = r["feature"]
            m = float(entries_by_id[r["child_id"]]["oracles"][feat]["top1_minus_top2"])
            qs = diff_quartiles[feat]
            if m < qs["p25"]:
                bname = "q1_narrowest"
            elif m < qs["p50"]:
                bname = "q2"
            elif m < qs["p75"]:
                bname = "q3"
            else:
                bname = "q4_widest"
            buckets[bname].append(float(r["score"]))
        by_quartile = {k: (sum(v) / len(v) if v else None) for k, v in buckets.items()}
    base_scores = [r["score"] for r in records if not entries_by_id[r["child_id"]].get("is_derived", False)]
    drv_scores = [r["score"] for r in records if entries_by_id[r["child_id"]].get("is_derived", False)]
    by_variant = {
        "base_child0": (sum(base_scores) / len(base_scores)) if base_scores else None,
        "derived_child1": (sum(drv_scores) / len(drv_scores)) if drv_scores else None,
    }
    preds_by_img: dict[str, dict[str, str | None]] = defaultdict(dict)
    for r in records:
        preds_by_img[r["child_id"]][r["feature"]] = r["pred_quadrant"]
    ordered_ids = sorted(preds_by_img)
    contrast_audit = pf.evaluate_same_image_feature_contrasts(
        [entries_by_id[cid]["oracles"] for cid in ordered_ids],
        [preds_by_img[cid] for cid in ordered_ids],
    )
    out = {
        "questions": len(records),
        "images": len(ordered_ids),
        "accuracy": overall,
        "strict_valid_accuracy": sum(_record_strict_valid_score(r) for r in records) / len(records),
        "p0_accuracy": sum(r["p0_score"] for r in records) / len(records),
        "mean_shift_accuracy": sum(r["mean_shift_score"] for r in records) / len(records),
        "cross_shift_flip_rate": sum(r["flip_rate"] for r in records) / len(records),
        "full_vocab_top1_is_valid_rate": sum(r["full_vocab_top1_is_valid"] for r in records) / len(records),
        "mean_full_vocab_valid_mass": sum(r["full_vocab_valid_mass"] for r in records) / len(records),
        "per_feature_accuracy": per_feat,
        "per_difficulty_accuracy": by_diff,
        "by_variant_accuracy": by_variant,
        "same_image_feature_contrasts": contrast_audit,
    }
    if by_quartile is not None:
        out["per_margin_quartile_accuracy"] = by_quartile
    return out


SLOT_MARKER = "<<<BT_SIGNAL_SLOT>>>"


def _build_slot_receiver_ids(
    tok,
    cfg,
    slot_token_id: int,
    n_slots: int,
    question_text: str,
    *,
    prefix_text: str = "受信情報: ",
    suffix_text: str = "\nこの情報をもとに次の質問に答えてください。\n",
) -> tuple[list[int], int, int]:
    """Render receiver prompt through the chat template and replace SLOT_MARKER with slot tokens."""
    if SLOT_MARKER in prefix_text or SLOT_MARKER in suffix_text or SLOT_MARKER in question_text:
        raise ValueError("SLOT_MARKER collided with prompt content")
    chat = [{"role": "user", "content": prefix_text + SLOT_MARKER + suffix_text + question_text}]
    rendered = tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
    parts = rendered.split(SLOT_MARKER)
    if len(parts) != 2:
        raise ValueError(f"Expected exactly one SLOT_MARKER after chat templating, got {len(parts) - 1}")
    left_ids = tok.encode(parts[0], add_special_tokens=False)
    right_ids = tok.encode(parts[1], add_special_tokens=False)
    ids = [*left_ids, *([slot_token_id] * n_slots), *right_ids]
    slot_start = len(left_ids)
    slot_end = slot_start + n_slots
    if ids[slot_start:slot_end] != [slot_token_id] * n_slots or ids.count(slot_token_id) != n_slots:
        raise ValueError("Slot token span or count mismatch")
    if cfg.image_token_id in ids or cfg.video_token_id in ids:
        raise ValueError("Forbidden image/video token inside receiver prompt")
    return ids, slot_start, slot_end


def _evaluate_receiver_embeds(
    model,
    processor,
    sym_ids: Sequence[int],
    slot_token_id: int,
    n_slots: int,
    entries: Sequence[Mapping[str, Any]],
    signal_map: Mapping[str, Any],
    *,
    prefix_text: str = "受信情報: ",
    suffix_text: str = "\nこの情報をもとに次の質問に答えてください。\n",
    batch_size: int = 8,
) -> list[dict[str, Any]]:
    import torch

    tok = processor.tokenizer
    cfg = model.config
    emb_layer = model.get_input_embeddings()
    head = model.get_output_embeddings()
    records = []
    # Build chat-templated queries with exact 3D text position_ids (right-padded).
    queries = []
    slot_start = slot_end = None
    for e in entries:
        cid = e["child_id"]
        sig = signal_map[cid]
        for feat in FEATURES:
            gold = e["oracles"][feat]["argmax"]
            for shift in range(4):
                q_text, _ = build_feature_question(feat, shift)
                ids, s0, s1 = _build_slot_receiver_ids(
                    tok, cfg, slot_token_id, n_slots, q_text,
                    prefix_text=prefix_text, suffix_text=suffix_text,
                )
                if slot_start is None:
                    slot_start, slot_end = s0, s1
                elif (s0, s1) != (slot_start, slot_end):
                    raise ValueError("Inconsistent slot_start/slot_end across receiver prompts")
                queries.append((e, feat, gold, shift, sig, ids))
    pad_id = tok.pad_token_id if type(tok.pad_token_id) is int else (tok.eos_token_id or 0)
    per_q: dict[tuple[str, str], dict[int, tuple[list[float], bool, float]]] = defaultdict(dict)
    with torch.inference_mode():
        for first in range(0, len(queries), batch_size):
            chunk = queries[first:first + batch_size]
            width = max(len(item[5]) for item in chunk)
            inp = torch.full((len(chunk), width), pad_id, dtype=torch.long, device="cuda")
            mask = torch.zeros_like(inp)
            for b, item in enumerate(chunk):
                ids = item[5]
                inp[b, :len(ids)] = torch.tensor(ids, dtype=torch.long, device="cuda")
                mask[b, :len(ids)] = 1
            base_emb = emb_layer(inp)
            for b, item in enumerate(chunk):
                single = pf.inject_slots(base_emb[b:b + 1], slot_start, slot_end, item[4])
                base_emb[b] = single[0]
            pos3 = torch.arange(width, dtype=torch.long, device="cuda").view(1, 1, -1).expand(3, len(chunk), -1)
            model.model.rope_deltas = None
            out = model.model(
                input_ids=None, attention_mask=mask, position_ids=pos3,
                inputs_embeds=base_emb, pixel_values=None, image_grid_thw=None,
                mm_token_type_ids=None, use_cache=False, return_dict=True,
            )
            last_idx = mask.sum(dim=1) - 1
            last_h = out.last_hidden_state[torch.arange(len(chunk), device="cuda"), last_idx, :]
            logits_all = head(last_h).float()
            for b, (e, feat, gold, shift, _, _) in enumerate(chunk):
                per_q[e["child_id"], feat][shift] = _logits_stats(logits_all[b], sym_ids)
    for e in entries:
        cid = e["child_id"]
        for feat in FEATURES:
            gold = e["oracles"][feat]["argmax"]
            shifts = [per_q[cid, feat][p] for p in range(4)]
            deb = score_cyclic_shifts([s[0] for s in shifts], gold, shift_top1_valid=[s[1] for s in shifts])
            records.append({
                "child_id": cid,
                "parent_id": e["parent_id"],
                "stratum": e["stratum"],
                "feature": feat,
                "gold_quadrant": gold,
                "full_vocab_top1_is_valid": all(s[1] for s in shifts),
                "full_vocab_valid_mass": sum(s[2] for s in shifts) / 4.0,
                **deb,
            })
    return records


def _extract_vision_merger_4x4(model, processor, rgb):
    import torch

    chat = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "観察"}]}]
    rendered = processor.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
    batch = processor(text=[rendered], images=[rgb], return_tensors="pt").to("cuda")
    with torch.inference_mode():
        model.model.rope_deltas = None
        out = model.model(**batch, output_hidden_states=False, use_cache=False, return_dict=True)
        return pf.pool_spatial_grid(out.image_outputs.pooler_output[0], (14, 14), (0, 3, 7, 10, 14)).detach()


def _extract_sender_signals(
    model,
    processor,
    rgb,
    layer_indices: Sequence[int],
    *,
    expected_tail_token_ids: Sequence[int] | None = None,
) -> dict[str, Any]:
    import torch

    cfg = model.config
    tok = processor.tokenizer
    chat = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": POST_IMAGE_TAIL_PROMPT}]}]
    rendered = processor.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
    batch = processor(text=[rendered], images=[rgb], return_tensors="pt").to("cuda")
    input_ids_row = batch["input_ids"][0].tolist()
    tail_indices = resolve_post_image_tail_indices(
        input_ids_row, tok, int(cfg.image_token_id), POST_IMAGE_TAIL_PROMPT, n_tail=POST_IMAGE_TAIL_N
    )
    tail_token_ids = [int(input_ids_row[i]) for i in tail_indices]
    if expected_tail_token_ids is not None and tail_token_ids != [int(x) for x in expected_tail_token_ids]:
        raise ValueError(
            f"Resolved tail_token_ids mismatch: {tail_token_ids!r} vs expected {list(expected_tail_token_ids)!r}"
        )
    mask = batch["input_ids"] == cfg.image_token_id
    with torch.inference_mode():
        model.model.rope_deltas = None
        out = model.model(**batch, output_hidden_states=True, use_cache=False, return_dict=True)
        vm = pf.pool_spatial_grid(out.image_outputs.pooler_output[0], (14, 14), (0, 3, 7, 10, 14)).detach().cpu()
        signals: dict[str, Any] = {"vision_merger_4x4": vm}
        for idx in layer_indices:
            sig = pf.pool_spatial_grid(out.hidden_states[idx][mask], (14, 14), (0, 3, 7, 10, 14)).detach().cpu()
            signals[f"decoder_layer{idx}_4x4"] = sig
        dec_4x2 = torch.cat(
            [pf.pool_spatial_grid(out.hidden_states[idx][mask], (14, 14), (0, 7, 14)) for idx in layer_indices],
            dim=0,
        ).detach().cpu()
        signals["decoder_4layer_2x2"] = dec_4x2
        idx_t = torch.tensor(tail_indices, dtype=torch.long, device=batch["input_ids"].device)
        tail_4x4 = torch.cat(
            [out.hidden_states[idx][0].index_select(0, idx_t).detach().cpu() for idx in layer_indices],
            dim=0,
        )
        signals["post_image_tail_4x4"] = tail_4x4
    return signals


def _run_linear_adapter_training(
    model,
    processor,
    sym_ids: Sequence[int],
    slot_token_id: int,
    n_slots: int,
    in_dim: int,
    train_entries: Sequence[Mapping[str, Any]],
    dev_entries: Sequence[Mapping[str, Any]],
    train_sigs: Mapping[str, Any],
    dev_sigs: Mapping[str, Any],
    *,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    micro_batch: int = 4,
    eff_batch: int = 32,
    max_epochs: int = 5,
    patience: int = 2,
    seed: int = TRAIN_SEED,
    prefix_text: str = "受信情報: ",
    suffix_text: str = "\nこの情報をもとに次の質問に答えてください。\n",
) -> tuple[Any, dict[str, Any]]:
    """Train standardization + nn.Linear(in_dim, D) adapter strictly on train split."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.manual_seed(seed)
    cfg = model.config
    out_dim = int(cfg.text_config.hidden_size)
    tok = processor.tokenizer
    pad_id = tok.pad_token_id if type(tok.pad_token_id) is int else (tok.eos_token_id or 0)
    emb_layer = model.get_input_embeddings()
    head = model.get_output_embeddings()
    sym_t = torch.tensor(list(sym_ids), dtype=torch.long, device="cuda")

    with torch.inference_mode():
        emb_rms = float(emb_layer.weight.float().pow(2).mean().sqrt().item())
        all_tr = torch.stack([train_sigs[e["child_id"]].float() for e in train_entries], dim=0)
        mu = all_tr.mean(dim=(0, 1))
        sd = all_tr.std(dim=(0, 1))
        sd = torch.where(sd < 1e-6, torch.ones_like(sd), sd)

    adapter = nn.Linear(in_dim, out_dim, bias=True, device="cuda", dtype=torch.float32)
    nn.init.normal_(adapter.weight, mean=0.0, std=emb_rms / math.sqrt(in_dim))
    nn.init.zeros_(adapter.bias)
    opt = torch.optim.AdamW(adapter.parameters(), lr=lr, weight_decay=weight_decay)

    mu_d = mu.to("cuda", dtype=torch.float32)
    sd_d = sd.to("cuda", dtype=torch.float32)
    # Pre-render chat-templated receiver token IDs matching _evaluate_receiver_embeds.
    q_cache = {}
    slot_start = slot_end = None
    for feat in FEATURES:
        for shift in range(4):
            q_text, _ = build_feature_question(feat, shift)
            ids, s0, s1 = _build_slot_receiver_ids(
                tok, cfg, slot_token_id, n_slots, q_text,
                prefix_text=prefix_text, suffix_text=suffix_text,
            )
            if slot_start is None:
                slot_start, slot_end = s0, s1
            elif (s0, s1) != (slot_start, slot_end):
                raise ValueError("Inconsistent slot_start/slot_end across training prompts")
            q_cache[feat, shift] = ids

    def make_batch(items, *, use_grad: bool):
        width = max(len(q_cache[feat, shift]) for _, feat, shift in items)
        inp = torch.full((len(items), width), pad_id, dtype=torch.long, device="cuda")
        mask = torch.zeros_like(inp)
        labels = []
        raw_batch = []
        for b, (e, feat, shift) in enumerate(items):
            ids = q_cache[feat, shift]
            inp[b, :len(ids)] = torch.tensor(ids, dtype=torch.long, device="cuda")
            mask[b, :len(ids)] = 1
            gold = e["oracles"][feat]["argmax"]
            _, sym_map = build_feature_question(feat, shift)
            gold_idx = next(i for i, sym in enumerate(SYMBOLS) if sym_map[sym] == gold)
            labels.append(gold_idx)
            sig = (train_sigs if use_grad else dev_sigs)[e["child_id"]]
            raw_batch.append(sig)
        raw_t = torch.stack(raw_batch, dim=0).to("cuda", dtype=torch.float32)
        z = (raw_t - mu_d) / sd_d
        mapped = adapter(z).to(dtype=torch.bfloat16)
        with torch.no_grad():
            base_emb = emb_layer(inp)
        # Out-of-place slice injection preserves autograd gradients into adapter.
        emb_parts = [base_emb[:, :slot_start, :], mapped, base_emb[:, slot_end:, :]]
        full_emb = torch.cat(emb_parts, dim=1)
        pos3 = torch.arange(width, dtype=torch.long, device="cuda").view(1, 1, -1).expand(3, len(items), -1)
        model.model.rope_deltas = None
        out = model.model(
            input_ids=None, attention_mask=mask, position_ids=pos3,
            inputs_embeds=full_emb, pixel_values=None, image_grid_thw=None,
            mm_token_type_ids=None, use_cache=False, return_dict=True,
        )
        last_idx = mask.sum(dim=1) - 1
        last_h = out.last_hidden_state[torch.arange(len(items), device="cuda"), last_idx, :]
        logits = head(last_h).float()[:, sym_t]
        y = torch.tensor(labels, dtype=torch.long, device="cuda")
        return F.cross_entropy(logits, y)

    dev_items = [(e, feat, i % 4) for i, e in enumerate(dev_entries) for feat in FEATURES]
    best_dev_loss = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()}
    bad_epochs = 0
    history = []
    accum_steps = max(1, eff_batch // micro_batch)
    gen = torch.Generator().manual_seed(seed)

    for epoch in range(1, max_epochs + 1):
        tr_items = [(e, feat, (epoch + i + fi) % 4) for i, e in enumerate(train_entries) for fi, feat in enumerate(FEATURES)]
        perm = torch.randperm(len(tr_items), generator=gen).tolist()
        tr_items = [tr_items[i] for i in perm]
        adapter.train()
        opt.zero_grad(set_to_none=True)
        epoch_loss = 0.0
        n_batches = 0
        for step_idx, start in enumerate(range(0, len(tr_items), micro_batch)):
            chunk = tr_items[start:start + micro_batch]
            loss = make_batch(chunk, use_grad=True) / accum_steps
            loss.backward()
            epoch_loss += float(loss.item()) * accum_steps
            n_batches += 1
            if (step_idx + 1) % accum_steps == 0 or (start + micro_batch) >= len(tr_items):
                torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
        adapter.eval()
        dev_loss_sum = 0.0
        dev_n = 0
        with torch.inference_mode():
            for start in range(0, len(dev_items), micro_batch):
                chunk = dev_items[start:start + micro_batch]
                lval = float(make_batch(chunk, use_grad=False).item())
                dev_loss_sum += lval * len(chunk)
                dev_n += len(chunk)
        dev_loss = dev_loss_sum / max(1, dev_n)
        tr_loss = epoch_loss / max(1, n_batches)
        history.append({"epoch": epoch, "train_loss": round(tr_loss, 6), "dev_loss": round(dev_loss, 6)})
        if dev_loss < best_dev_loss:
            best_dev_loss = dev_loss
            best_state = {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    adapter.load_state_dict({k: v.to("cuda") for k, v in best_state.items()})
    adapter.eval()
    return (adapter, mu_d, sd_d), {
        "in_dim": in_dim,
        "out_dim": out_dim,
        "params": sum(p.numel() for p in adapter.parameters()),
        "epochs_run": len(history),
        "best_dev_loss": round(best_dev_loss, 6),
        "history": history,
        "target_emb_rms": round(emb_rms, 6),
    }


def _apply_adapter_map(adapter_bundle, sig_map: Mapping[str, Any]) -> dict[str, Any]:
    import torch

    adapter, mu_d, sd_d = adapter_bundle
    out = {}
    with torch.inference_mode():
        for cid, sig in sig_map.items():
            z = (sig.to("cuda", dtype=torch.float32) - mu_d) / sd_d
            out[cid] = adapter(z).to(dtype=torch.bfloat16).detach().cpu()
    return out


def _run_start_check(args) -> dict[str, Any]:
    import torch

    manifest_data, entries, manifest_sha = load_manifest(args.manifest)
    by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e in entries:
        by_split[e["split"]].append(e)
    smoke_entries = sorted(by_split["smoke"], key=lambda x: x["child_id"])
    dev_entries = sorted(by_split["dev"], key=lambda x: x["child_id"])
    entries_by_id = {e["child_id"]: e for e in entries}
    diff_quartiles = _feature_difficulty_quartiles(dev_entries)
    diff_medians = {feat: diff_quartiles[feat]["p50"] for feat in FEATURES}
    donors_smoke = build_cross_parent_donor_map(smoke_entries)
    donors_dev = build_cross_parent_donor_map(dev_entries)

    results_models = {}
    dev_parent_scores = {}
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    with gpu_lock(label="v5_study"):
        for mk in args.models:
            ckpt_path = args.cache_dir / f"start_check_{mk}.json"
            if ckpt_path.is_file():
                ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))
                if (ckpt.get("manifest_sha256") == manifest_sha
                        and ckpt.get("table_format_version") == TABLE_FORMAT_VERSION
                        and "numeric" in ckpt.get("dev_parent_scores", {})):
                    results_models[mk] = ckpt["model_result"]
                    dev_parent_scores[mk] = ckpt["dev_parent_scores"]
                    print(f"[start-check] {mk}: loaded checkpoint {ckpt_path}", flush=True)
                    continue
            t0 = time.perf_counter()
            model_dir = Path(args.model_dir) if (args.model_dir and len(args.models) == 1) else DEFAULT_MODEL_DIRS[mk]
            model, processor, snap = _load_vl_model(mk, model_dir)
            sym_ids = _check_symbol_ids(processor)
            slot_id = _select_v5_slot_token_id(model, processor)
            limit_bytes = snap["limit_bytes"]
            try:
                # Zero-padding batch=4 equivalence check across 4 cyclic shifts per (smoke_entries[i], FEATURES[i]).
                all_diffs = []
                all_match = True
                for idx_s, e in enumerate(smoke_entries[:4]):
                    rgb = _load_pil_image(args.image_dir, e)
                    feat = FEATURES[idx_s]
                    q_texts = [build_feature_question(feat, p)[0] for p in range(4)]
                    b1_t = torch.stack(
                        [_forward_last_logits_multimodal(model, processor, rgb, qt)[sym_ids] for qt in q_texts],
                        dim=0,
                    )
                    bat_t = _forward_last_logits_multimodal_batched(model, processor, [rgb] * 4, q_texts)[:, sym_ids]
                    all_diffs.append(float((b1_t - bat_t).abs().max().item()))
                    if not bool(torch.equal(b1_t.argmax(dim=-1), bat_t.argmax(dim=-1))):
                        all_match = False
                max_diff = max(all_diffs)
                arg_match = all_match
                use_bs = 4 if (arg_match and max_diff <= 0.50) else 1
                print(f"[start-check] {mk}: batch_eq_4shift max_diff={max_diff:.5f} arg_match={arg_match} use_bs={use_bs} ({time.perf_counter()-t0:.1f}s)", flush=True)

                def eval_split_direct(split_entries):
                    recs = []
                    per_q: dict[tuple[str, str], dict[int, tuple[list[float], bool, float]]] = defaultdict(dict)
                    img_cache = {e["child_id"]: _load_pil_image(args.image_dir, e) for e in split_entries}
                    for e in split_entries:
                        cid = e["child_id"]
                        rgb = img_cache[cid]
                        for feat in FEATURES:
                            q_texts = [build_feature_question(feat, p)[0] for p in range(4)]
                            if use_bs == 4:
                                fls = _forward_last_logits_multimodal_batched(model, processor, [rgb] * 4, q_texts)
                                for p in range(4):
                                    per_q[cid, feat][p] = _logits_stats(fls[p], sym_ids)
                            else:
                                for p in range(4):
                                    fl = _forward_last_logits_multimodal(model, processor, rgb, q_texts[p])
                                    per_q[cid, feat][p] = _logits_stats(fl, sym_ids)
                    for e in split_entries:
                        cid = e["child_id"]
                        for feat in FEATURES:
                            gold = e["oracles"][feat]["argmax"]
                            shifts = [per_q[cid, feat][p] for p in range(4)]
                            deb = score_cyclic_shifts([s[0] for s in shifts], gold, shift_top1_valid=[s[1] for s in shifts])
                            recs.append({
                                "child_id": cid, "parent_id": e["parent_id"], "stratum": e["stratum"],
                                "feature": feat, "gold_quadrant": gold,
                                "full_vocab_top1_is_valid": all(s[1] for s in shifts),
                                "full_vocab_valid_mass": sum(s[2] for s in shifts) / 4.0,
                                **deb,
                            })
                    return recs

                def eval_split_text(split_entries, include_table: bool):
                    recs = []
                    prompts = []
                    meta_jobs = []
                    for e in split_entries:
                        prefix = (build_numeric_table_text(e["oracles"]) + "\n") if include_table else ""
                        for feat in FEATURES:
                            for shift in range(4):
                                qt, _ = build_feature_question(feat, shift)
                                prompts.append(prefix + qt)
                                meta_jobs.append((e["child_id"], feat, shift))
                    logits_all = _forward_last_logits_text_batched(model, processor, prompts, batch_size=16)
                    per_q: dict[tuple[str, str], dict[int, tuple[list[float], bool, float]]] = defaultdict(dict)
                    for i_j, (cid, feat, shift) in enumerate(meta_jobs):
                        per_q[cid, feat][shift] = _logits_stats(logits_all[i_j], sym_ids)
                    for e in split_entries:
                        cid = e["child_id"]
                        for feat in FEATURES:
                            gold = e["oracles"][feat]["argmax"]
                            shifts = [per_q[cid, feat][p] for p in range(4)]
                            deb = score_cyclic_shifts([s[0] for s in shifts], gold, shift_top1_valid=[s[1] for s in shifts])
                            recs.append({
                                "child_id": cid, "parent_id": e["parent_id"], "stratum": e["stratum"],
                                "feature": feat, "gold_quadrant": gold,
                                "full_vocab_top1_is_valid": all(s[1] for s in shifts),
                                "full_vocab_valid_mass": sum(s[2] for s in shifts) / 4.0,
                                **deb,
                            })
                    return recs

                smoke_direct = eval_split_direct(smoke_entries)
                print(f"[start-check] {mk}: smoke_direct done ({time.perf_counter()-t0:.1f}s)", flush=True)
                dev_direct = eval_split_direct(dev_entries)
                print(f"[start-check] {mk}: dev_direct done ({time.perf_counter()-t0:.1f}s)", flush=True)
                dev_numeric = eval_split_text(dev_entries, True)
                dev_none = eval_split_text(dev_entries, False)
                print(f"[start-check] {mk}: dev_text done ({time.perf_counter()-t0:.1f}s)", flush=True)

                # Swapped sanity check on smoke & dev (vision_merger_4x4_raw).
                smoke_vm = {
                    e["child_id"]: _extract_vision_merger_4x4(model, processor, _load_pil_image(args.image_dir, e)).cpu()
                    for e in smoke_entries
                }
                dev_vm = {
                    e["child_id"]: _extract_vision_merger_4x4(model, processor, _load_pil_image(args.image_dir, e)).cpu()
                    for e in dev_entries
                }
                smoke_vm_raw = _evaluate_receiver_embeds(
                    model, processor, sym_ids, slot_id, 16, smoke_entries,
                    {k: v.to("cuda") for k, v in smoke_vm.items()},
                )
                smoke_vm_swap = _evaluate_receiver_embeds(
                    model, processor, sym_ids, slot_id, 16, smoke_entries,
                    {k: smoke_vm[donors_smoke[k]].to("cuda") for k in smoke_vm},
                )
                dev_vm_raw = _evaluate_receiver_embeds(
                    model, processor, sym_ids, slot_id, 16, dev_entries,
                    {k: v.to("cuda") for k, v in dev_vm.items()},
                )
                dev_vm_swap = _evaluate_receiver_embeds(
                    model, processor, sym_ids, slot_id, 16, dev_entries,
                    {k: dev_vm[donors_dev[k]].to("cuda") for k in dev_vm},
                )
                peak_after_eval = _check_vram(limit_bytes, f"{mk}_eval")
                print(f"[start-check] {mk}: vm_raw/swap done peak={peak_after_eval} ({time.perf_counter()-t0:.1f}s)", flush=True)

                # 8192-token sender generation VRAM stress test (1 smoke image).
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                stress_rgb = _load_pil_image(args.image_dir, smoke_entries[0])
                chat = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": STRUCTURED_JA_PROMPT}]}]
                rendered = processor.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
                s_batch = processor(text=[rendered], images=[stress_rgb], return_tensors="pt").to("cuda")
                eos_ids = _eos_token_ids(model, processor)
                with torch.inference_mode():
                    model.model.rope_deltas = None
                    gen_out = model.generate(
                        **s_batch, do_sample=False, max_new_tokens=8192, eos_token_id=eos_ids,
                        use_cache=True,
                    )
                gen_len = int(gen_out.shape[1] - s_batch["input_ids"].shape[1])
                stop_reason = "eos" if (gen_len < 8192 or int(gen_out[0, -1].item()) in eos_ids) else "max_new_tokens"
                del gen_out, s_batch
                peak_gen = _check_vram(limit_bytes, f"{mk}_gen8192")
                print(f"[start-check] {mk}: gen8192 done len={gen_len} stop={stop_reason} peak={peak_gen} ({peak_gen/snap['total_vram_bytes']*100:.1f}%) ({time.perf_counter()-t0:.1f}s)", flush=True)

                # 1 linear-adapter training step VRAM stress check (micro_batch=4, eff_batch=32 on 16 smoke entries = 64 items).
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                d_dim = int(model.config.text_config.hidden_size)
                _, step_meta = _run_linear_adapter_training(
                    model, processor, sym_ids, slot_id, 16, d_dim,
                    smoke_entries[:16], smoke_entries[:4],
                    smoke_vm, smoke_vm,
                    micro_batch=4, eff_batch=32, max_epochs=1, patience=1,
                )
                peak_train = _check_vram(limit_bytes, f"{mk}_train1")
                max_peak = max(peak_after_eval, peak_gen, peak_train)
                print(f"[start-check] {mk}: train1 done peak={peak_train} ({peak_train/snap['total_vram_bytes']*100:.1f}%) max_peak={max_peak} ({time.perf_counter()-t0:.1f}s)", flush=True)

                d_sum = _summarize_arm_records(dev_direct, entries_by_id, diff_medians, diff_quartiles)
                n_sum = _summarize_arm_records(dev_numeric, entries_by_id, diff_medians, diff_quartiles)
                z_sum = _summarize_arm_records(dev_none, entries_by_id, diff_medians, diff_quartiles)
                z_parent = _parent_scores_from_records(dev_none)
                z_pids = sorted(z_parent)
                z_boot = stratified_paired_bootstrap_bonferroni(
                    {"none_text": [z_parent[p]["mean_score"] for p in z_pids]},
                    [z_parent[p]["stratum"] for p in z_pids],
                    draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED, m_bonferroni=1,
                )["differences"]["none_text"]
                start_ok, none_bias_flag = evaluate_start_conditions(
                    d_sum["accuracy"], n_sum["accuracy"], z_sum["accuracy"], z_boot["lower95"]
                )
                per_feat_start = {
                    feat: {
                        "direct_ge_075": d_sum["per_feature_accuracy"][feat] >= 0.75,
                        "numeric_ge_090": n_sum["per_feature_accuracy"][feat] >= 0.90,
                    }
                    for feat in FEATURES
                }
                dev_parent_scores[mk] = {
                    "direct": _parent_scores_from_records(dev_direct),
                    "numeric": _parent_scores_from_records(dev_numeric),
                    "none": _parent_scores_from_records(dev_none),
                }
                results_models[mk] = {
                    "repo": snap["repo"],
                    "revision": snap["revision"],
                    "sha256": snap["sha256"],
                    "table_format_version": TABLE_FORMAT_VERSION,
                    "total_vram_bytes": snap["total_vram_bytes"],
                    "limit_bytes": limit_bytes,
                    "batch_equivalence": {
                        "batch_size_tested": 4,
                        "mode": "same_feature_4shift_zero_padding",
                        "max_abs_logit_diff": round(max_diff, 6),
                        "argmax_match": arg_match,
                        "used_batch_size": use_bs,
                    },
                    "smoke": {
                        "direct_image": _summarize_arm_records(smoke_direct, entries_by_id, diff_medians, diff_quartiles),
                        "vision_merger_4x4_raw": _summarize_arm_records(smoke_vm_raw, entries_by_id, diff_medians, diff_quartiles),
                        "vision_merger_4x4_swapped": _summarize_arm_records(smoke_vm_swap, entries_by_id, diff_medians, diff_quartiles),
                    },
                    "dev": {
                        "direct_image": d_sum,
                        "numeric_table": n_sum,
                        "none_text": z_sum,
                        "vision_merger_4x4_raw": _summarize_arm_records(dev_vm_raw, entries_by_id, diff_medians, diff_quartiles),
                        "vision_merger_4x4_swapped": _summarize_arm_records(dev_vm_swap, entries_by_id, diff_medians, diff_quartiles),
                    },
                    "start_conditions_met": start_ok,
                    "none_text_bootstrap_95": z_boot,
                    "none_text_bias_or_leakage_flag": none_bias_flag,
                    "per_feature_start_conditions": per_feat_start,
                    "vram_stress": {
                        "eval_peak_reserved_bytes": peak_after_eval,
                        "gen8192_peak_reserved_bytes": peak_gen,
                        "gen8192_generated_tokens": gen_len,
                        "gen8192_stop_reason": stop_reason,
                        "train_step_peak_reserved_bytes": peak_train,
                        "max_peak_reserved_bytes": max_peak,
                        "train_step_meta": step_meta,
                    },
                }
                _write_json_lf(ckpt_path, {
                    "manifest_sha256": manifest_sha,
                    "table_format_version": TABLE_FORMAT_VERSION,
                    "model_result": results_models[mk],
                    "dev_parent_scores": dev_parent_scores[mk],
                })
                print(f"[start-check] {mk}: saved checkpoint {ckpt_path} direct={d_sum['accuracy']:.4f} numeric={n_sum['accuracy']:.4f} none={z_sum['accuracy']:.4f} start_ok={start_ok}", flush=True)
            finally:
                del model, processor
                gc.collect()
                torch.cuda.empty_cache()

    selected = args.models[0]
    selection_reason = "single_model_requested"
    model_compare = None
    if "2b" in results_models and "4b" in results_models:
        pids = sorted(dev_parent_scores["2b"]["direct"])
        strata = [dev_parent_scores["2b"]["direct"][p]["stratum"] for p in pids]
        diff_d = [
            dev_parent_scores["4b"]["direct"][p]["mean_score"] - dev_parent_scores["2b"]["direct"][p]["mean_score"]
            for p in pids
        ]
        diff_n = [
            dev_parent_scores["4b"]["numeric"][p]["mean_score"] - dev_parent_scores["2b"]["numeric"][p]["mean_score"]
            for p in pids
        ]
        model_compare = stratified_paired_bootstrap_bonferroni(
            {"4b_minus_2b_direct": diff_d, "4b_minus_2b_numeric": diff_n},
            strata,
            primary_keys=("4b_minus_2b_direct", "4b_minus_2b_numeric"),
            m_bonferroni=1,
        )
        selected, selection_reason = select_start_check_model(results_models, model_compare)

    pids_sel = sorted(dev_parent_scores[selected]["direct"])
    sel_strata = [dev_parent_scores[selected]["direct"][p]["stratum"] for p in pids_sel]
    power_sim = estimate_v5_power(
        [dev_parent_scores[selected]["direct"][p]["mean_score"] for p in pids_sel],
        [dev_parent_scores[selected]["none"][p]["mean_score"] for p in pids_sel],
        sel_strata,
    )
    report = {
        "protocol": "v5_start_check_v1",
        "gate_verdict_allowed": False,
        "table_format_version": TABLE_FORMAT_VERSION,
        "manifest_sha256": manifest_sha,
        "python": platform.python_version(),
        "dev_difficulty_medians": diff_medians,
        "dev_difficulty_quartiles": diff_quartiles,
        "models": results_models,
        "model_comparison_dev": model_compare,
        "selected_model_key": selected,
        "selection_reason": selection_reason,
        "power_simulation_dev_direct_vs_none": power_sim,
    }
    out_path = args.out_dir / "dev_start_check.json"
    _write_json_lf(out_path, report)
    return report


def _select_v5_slot_token_id(model, processor) -> int:
    """Pick a regular single-token placeholder absent from the V5 template/symbols."""
    cfg = model.config
    tok = processor.tokenizer
    forbidden = {
        cfg.image_token_id, cfg.video_token_id,
        cfg.vision_start_token_id, cfg.vision_end_token_id,
        getattr(cfg, "eos_token_id", None), getattr(cfg, "pad_token_id", None),
        getattr(cfg.text_config, "eos_token_id", None), getattr(cfg.text_config, "pad_token_id", None),
        tok.eos_token_id, tok.pad_token_id,
    } | set(tok.all_special_ids)
    used_text = (
        "受信情報: この情報をもとに次の質問に答えてください。"
        + ANSWER_INSTRUCTION
        + "".join(SYMBOLS)
        + "".join(ja for _, ja in QUADRANTS_JA)
        + "".join(FEATURE_JA.values())
    )
    for cand in ("□", "◆", "※", "◇", "Z", "X", "あ"):
        if cand in used_text:
            continue
        enc = tok.encode(cand, add_special_tokens=False)
        if len(enc) == 1 and type(enc[0]) is int and enc[0] not in forbidden:
            return enc[0]
    return pf._select_slot_token_id(model, processor=processor)


def _serialize_bundle(bundle) -> dict[str, Any]:
    adapter, mu_d, sd_d = bundle
    return {
        "in_dim": int(adapter.in_features),
        "out_dim": int(adapter.out_features),
        "state_dict": {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()},
        "mu": mu_d.detach().cpu().clone(),
        "sd": sd_d.detach().cpu().clone(),
    }


def _deserialize_bundle(saved: Mapping[str, Any]):
    import torch
    import torch.nn as nn

    adapter = nn.Linear(
        int(saved["in_dim"]), int(saved["out_dim"]), bias=True, device="cuda", dtype=torch.float32
    )
    adapter.load_state_dict({k: v.to("cuda", dtype=torch.float32) for k, v in saved["state_dict"].items()})
    adapter.eval()
    return (
        adapter,
        saved["mu"].to("cuda", dtype=torch.float32),
        saved["sd"].to("cuda", dtype=torch.float32),
    )


def _extend_mm_token_type_ids(mm, target_len: int):
    import torch

    ext_len = int(target_len) - int(mm.shape[1])
    if ext_len < 0:
        raise ValueError("Progressive greedy state shorter than initial prompt")
    if ext_len == 0:
        return mm
    pad_mm = torch.zeros((mm.shape[0], ext_len), dtype=mm.dtype, device=mm.device)
    return torch.cat([mm, pad_mm], dim=1)


def _progressive_generate_for_image(
    model,
    processor,
    rgb,
    prompt_text: str,
    eos_ids: Sequence[int],
    *,
    stages: Sequence[int] = (512, 2048, 8192),
) -> dict[str, Any]:
    """Multi-stage progressive greedy (recomputed prefix; verified bit-for-bit against direct max_new_tokens=8192)."""
    import torch

    tok = processor.tokenizer
    chat = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt_text}]}]
    rendered = processor.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
    batch = processor(text=[rendered], images=[rgb], return_tensors="pt").to("cuda")
    prompt_len = int(batch["input_ids"].shape[1])

    def step_fn(state, delta, eos_list):
        if state is None:
            cur_batch = batch
        else:
            prev_ids, prev_mask = state
            cur_batch = {
                **batch,
                "input_ids": prev_ids,
                "attention_mask": prev_mask,
            }
            if "mm_token_type_ids" in batch and batch["mm_token_type_ids"] is not None:
                cur_batch["mm_token_type_ids"] = _extend_mm_token_type_ids(
                    batch["mm_token_type_ids"], int(prev_ids.shape[1])
                )
        with torch.inference_mode():
            model.model.rope_deltas = None
            out = model.generate(
                **cur_batch,
                do_sample=False,
                max_new_tokens=delta,
                eos_token_id=list(eos_list),
                use_cache=True,
            )
        prev_len = int(cur_batch["input_ids"].shape[1])
        chunk = out[0, prev_len:].tolist()
        hit_eos = any(t in eos_list for t in chunk)
        stop = "eos" if hit_eos else "max_new_tokens"
        if hit_eos:
            cut = next(i for i, t in enumerate(chunk) if t in eos_list)
            chunk = chunk[:cut + 1]
        new_mask = torch.ones_like(out)
        return (out[:, :prev_len + len(chunk)], new_mask[:, :prev_len + len(chunk)]), chunk, stop

    gen_ids, stop_reason, calls = progressive_greedy_generate(
        step_fn, None, stages=stages, eos_token_ids=eos_ids
    )
    # Strip trailing EOS for clean decoded text while counting exact generated tokens.
    clean_ids = gen_ids[:-1] if (gen_ids and gen_ids[-1] in eos_ids) else gen_ids
    text = tok.decode(clean_ids, skip_special_tokens=True)
    return {
        "prompt_tokens": prompt_len,
        "generated_tokens": len(gen_ids),
        "token_ids": gen_ids,
        "text": text,
        "stop_reason": stop_reason,
        "sender_forward_calls": calls,
    }


def _generate_batch_multimodal(
    model,
    processor,
    rgbs: Sequence[Any],
    prompt_text: str,
    max_new_tokens: int,
    eos_ids: Sequence[int],
    *,
    sender_forward_calls: int = 1,
    tiered_passes: int = 1,
) -> list[dict[str, Any]]:
    import torch

    tok = processor.tokenizer
    chat = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt_text}]}]
    rendered = processor.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
    orig_pad = tok.padding_side
    tok.padding_side = "left"
    try:
        batch = processor(
            text=[rendered] * len(rgbs), images=list(rgbs), padding=True, return_tensors="pt"
        ).to("cuda")
    finally:
        tok.padding_side = orig_pad
    prompt_len = int(batch["input_ids"].shape[1])
    eos_set = set(eos_ids)
    with torch.inference_mode():
        model.model.rope_deltas = None
        out = model.generate(
            **batch,
            do_sample=False,
            max_new_tokens=max_new_tokens,
            eos_token_id=list(eos_ids),
            use_cache=True,
        )
    results = []
    for b in range(len(rgbs)):
        gen_ids = out[b, prompt_len:].tolist()
        hit_eos = any(t in eos_set for t in gen_ids)
        if hit_eos:
            cut = next(i for i, t in enumerate(gen_ids) if t in eos_set)
            gen_ids = gen_ids[:cut + 1]
            stop = "eos"
        else:
            stop = "max_new_tokens"
        clean_ids = gen_ids[:-1] if (gen_ids and gen_ids[-1] in eos_set) else gen_ids
        text = tok.decode(clean_ids, skip_special_tokens=True)
        results.append({
            "prompt_tokens": prompt_len,
            "generated_tokens": len(gen_ids),
            "token_ids": gen_ids,
            "text": text,
            "stop_reason": stop,
            "sender_forward_calls": sender_forward_calls,
            "tiered_passes": tiered_passes,
        })
    return results


def _generate_batch_static(
    model,
    processor,
    rgbs: Sequence[Any],
    prompt_text: str,
    max_new_tokens: int,
    eos_ids: Sequence[int],
    *,
    sender_forward_calls: int = 1,
    tiered_passes: int = 1,
) -> list[dict[str, Any]]:
    """Greedy decode using pre-allocated StaticCache to avoid DynamicCache fragmentation."""
    import torch
    from transformers import StaticCache

    tok = processor.tokenizer
    chat = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt_text}]}]
    rendered = processor.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
    orig_pad = tok.padding_side
    tok.padding_side = "left"
    try:
        batch = processor(
            text=[rendered] * len(rgbs), images=list(rgbs), padding=True, return_tensors="pt"
        ).to("cuda")
    finally:
        tok.padding_side = orig_pad
    if int(batch["attention_mask"].min().item()) != 1:
        raise ValueError("StaticCache greedy decode requires uniform unpadded prompt lengths")
    prompt_len = int(batch["input_ids"].shape[1])
    eos_set = set(eos_ids)
    n_bs = len(rgbs)
    finished = [False] * n_bs
    gen_lists: list[list[int]] = [[] for _ in range(n_bs)]
    cache = None
    out = None
    next_tok = None
    try:
        with torch.inference_mode():
            model.model.rope_deltas = None
            cache = StaticCache(config=model.config, max_cache_len=prompt_len + max_new_tokens)
            out = model(**batch, cache=cache, use_cache=True, logits_to_keep=1)
            next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            step_ids = next_tok[:, 0].tolist()
            for b, tid in enumerate(step_ids):
                gen_lists[b].append(tid)
                if tid in eos_set:
                    finished[b] = True
            for _ in range(1, max_new_tokens):
                if all(finished):
                    break
                out = model(input_ids=next_tok, cache=cache, use_cache=True, logits_to_keep=1)
                next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                step_ids = next_tok[:, 0].tolist()
                for b, tid in enumerate(step_ids):
                    if not finished[b]:
                        gen_lists[b].append(tid)
                        if tid in eos_set:
                            finished[b] = True
    finally:
        del cache, out, next_tok, batch
        gc.collect()
        torch.cuda.empty_cache()

    results = []
    for b in range(n_bs):
        gen_ids = gen_lists[b]
        stop = "eos" if finished[b] else "max_new_tokens"
        clean_ids = gen_ids[:-1] if (gen_ids and gen_ids[-1] in eos_set) else gen_ids
        text = tok.decode(clean_ids, skip_special_tokens=True)
        results.append({
            "prompt_tokens": prompt_len,
            "generated_tokens": len(gen_ids),
            "token_ids": gen_ids,
            "text": text,
            "stop_reason": stop,
            "sender_forward_calls": sender_forward_calls,
            "tiered_passes": tiered_passes,
        })
    return results


def _tiered_gen_schedule(
    model_key: str, gen_bs: int, *, prompt_kind: str = "free_ja", split_mode: str | None = None
) -> list[tuple[int, int, int]]:
    """Return (batch_size, max_new_tokens, pass_no) tiers; pass>=2 uses StaticCache."""
    pass2_bs = 8 if model_key == "4b" else max(1, gen_bs // 2)
    if prompt_kind == "structured_ja" and split_mode == "v5_eval":
        return [(pass2_bs, 2048, 2), (1, 8192, 3)]
    return [(gen_bs, 512, 1), (pass2_bs, 2048, 2), (1, 8192, 3)]


def _expected_signal_meta(
    entry: Mapping[str, Any],
    model_key: str,
    revision: str,
    layer_indices: Sequence[int],
    *,
    tail_extraction_mode: str = TAIL_EXTRACTION_MODE,
    tail_token_ids: Sequence[int] | None = None,
) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "child_id": entry["child_id"],
        "srgb_448_sha256": entry["srgb_448_sha256"],
        "model_key": model_key,
        "revision": revision,
        "layer_indices": [int(x) for x in layer_indices],
        "tail_extraction_mode": tail_extraction_mode,
    }
    if tail_token_ids is not None:
        meta["tail_token_ids"] = [int(x) for x in tail_token_ids]
    return meta


def _expected_signal_keys(layer_indices: Sequence[int]) -> tuple[str, ...]:
    return (
        "vision_merger_4x4",
        *[f"decoder_layer{int(idx)}_4x4" for idx in layer_indices],
        "decoder_4layer_2x2",
        "post_image_tail_4x4",
    )


def _load_and_validate_signal_pt(
    pt_path: Path,
    exp_meta: Mapping[str, Any],
    expected_d_dim: int | None = None,
) -> dict[str, Any]:
    import torch

    obj = torch.load(pt_path, map_location="cpu", weights_only=True)
    if not isinstance(obj, dict) or "_meta" not in obj:
        raise ValueError(f"Signal cache missing _meta: {pt_path}")
    meta = obj["_meta"]
    if not isinstance(meta, Mapping) or dict(meta) != dict(exp_meta):
        raise ValueError(f"Signal cache metadata mismatch in {pt_path}: {meta!r} vs {dict(exp_meta)!r}")
    exp_keys = _expected_signal_keys(exp_meta["layer_indices"])
    sigs: dict[str, Any] = {}
    inferred_d = expected_d_dim
    for k in exp_keys:
        if k not in obj:
            raise ValueError(f"Signal cache missing tensor {k!r}: {pt_path}")
        t = obj[k]
        if not isinstance(t, torch.Tensor) or t.ndim != 2 or t.shape[0] != 16 or t.shape[1] <= 0:
            raise ValueError(f"Signal tensor {k!r} has invalid shape in {pt_path}: {getattr(t, 'shape', None)!r}")
        if inferred_d is None:
            inferred_d = int(t.shape[1])
        elif int(t.shape[1]) != inferred_d:
            raise ValueError(f"Signal tensor {k!r} hidden dim mismatch in {pt_path}: {t.shape[1]} vs {inferred_d}")
        if not bool(torch.isfinite(t).all().item()):
            raise ValueError(f"Signal tensor {k!r} contains non-finite values in {pt_path}")
        sigs[k] = t
    return sigs


def _validate_gen_row_meta(
    row: Mapping[str, Any],
    entry: Mapping[str, Any],
    model_key: str,
    revision: str,
    *,
    label: str = "messages.jsonl",
    allow_legacy_missing: bool = False,
) -> None:
    if row.get("child_id") != entry["child_id"]:
        raise ValueError(
            f"Generation cache metadata mismatch in {label} for {entry['child_id']}: "
            f"child_id={row.get('child_id')!r} vs expected {entry['child_id']!r}"
        )
    checks = (
        ("srgb_448_sha256", entry["srgb_448_sha256"]),
        ("model_key", model_key),
        ("revision", revision),
    )
    for field, expected in checks:
        if field not in row:
            if not allow_legacy_missing:
                raise ValueError(
                    f"Generation cache missing required metadata {field!r} in {label} for {entry['child_id']}"
                )
            continue
        if row[field] != expected:
            raise ValueError(
                f"Generation cache metadata mismatch in {label} for {entry['child_id']}: "
                f"{field}={row[field]!r} vs expected {expected!r}"
            )


def _run_extract_and_generate(args) -> dict[str, Any]:
    import torch

    _, entries, manifest_sha = load_manifest(args.manifest)
    target_splits = tuple(args.splits) if args.splits else ("train", "dev")
    sel_entries = sorted([e for e in entries if e["split"] in target_splits], key=lambda x: (x["split"], x["child_id"]))
    entries_by_id = {e["child_id"]: e for e in entries}
    mk = args.model_key
    prereg_posix: str | None = None
    prereg_sha: str | None = None
    if "v5_eval" in target_splits:
        if not args.prereg_path or not Path(args.prereg_path).is_file():
            raise ValueError("--prereg-path pointing to a frozen preregistration file is required before running extract-and-generate on v5_eval")
        prereg_posix = Path(args.prereg_path).as_posix()
        prereg_sha = _sha256_file(Path(args.prereg_path))
        dev_sel_path = args.out_dir / "dev_selection.json"
        if not dev_sel_path.is_file():
            raise FileNotFoundError(f"Missing dev_selection.json required for v5_eval extract-and-generate: {dev_sel_path}")
        dev_sel = json.loads(dev_sel_path.read_text(encoding="utf-8"))
        if dev_sel.get("manifest_sha256") != manifest_sha:
            raise ValueError("dev_selection.json manifest_sha256 mismatch")
        if dev_sel.get("model_key") != mk:
            raise ValueError(f"dev_selection.json model_key mismatch: {dev_sel.get('model_key')!r} vs {mk!r}")
    gen_bs = 16 if mk == "2b" else 8
    model_dir = Path(args.model_dir) if args.model_dir else DEFAULT_MODEL_DIRS[mk]
    cache_root = args.cache_dir / mk
    sig_dir = cache_root / "signals"
    gen_dir = cache_root / "generations"
    sig_dir.mkdir(parents=True, exist_ok=True)
    gen_dir.mkdir(parents=True, exist_ok=True)

    with gpu_lock(label="v5_study"):
        model, processor, snap = _load_vl_model(mk, model_dir)
        limit_bytes = snap["limit_bytes"]
        n_layers = int(model.config.text_config.num_hidden_layers)
        if n_layers % 4 != 0:
            raise ValueError(f"Expected num_hidden_layers divisible by 4, got {n_layers}")
        layer_indices = [n_layers // 4, n_layers // 2, (3 * n_layers) // 4, n_layers]
        d_dim = int(model.config.text_config.hidden_size)
        eos_ids = _eos_token_ids(model, processor)
        expected_tail_token_ids = resolve_expected_tail_token_ids(
            processor.tokenizer, POST_IMAGE_TAIL_PROMPT, n_tail=POST_IMAGE_TAIL_N
        )
        try:
            t0 = time.perf_counter()
            # Extract internal states (resumable per child_id; re-extract if _meta missing or mismatched).
            for i_s, e in enumerate(sel_entries):
                cid = e["child_id"]
                pt_path = sig_dir / f"{cid}.pt"
                exp_meta = _expected_signal_meta(
                    e, mk, snap["revision"], layer_indices,
                    tail_extraction_mode=TAIL_EXTRACTION_MODE,
                    tail_token_ids=expected_tail_token_ids,
                )
                need_extract = not pt_path.is_file()
                if not need_extract:
                    try:
                        _load_and_validate_signal_pt(pt_path, exp_meta, expected_d_dim=d_dim)
                    except ValueError:
                        need_extract = True
                if need_extract:
                    rgb = _load_pil_image(args.image_dir, e)
                    sigs = _extract_sender_signals(
                        model, processor, rgb, layer_indices,
                        expected_tail_token_ids=expected_tail_token_ids,
                    )
                    torch.save({"_meta": exp_meta, **sigs}, pt_path)
                if (i_s + 1) % 64 == 0 or (i_s + 1) == len(sel_entries):
                    print(f"[extract-gen] {mk}: signals {i_s + 1}/{len(sel_entries)} ({time.perf_counter()-t0:.1f}s)", flush=True)
            peak_sig = _check_vram(limit_bytes, f"{mk}_extract")

            # Load existing tiered_batched_v2 cache rows (never mix old partial rows or mismatched metadata).
            gen_path = gen_dir / "messages.jsonl"
            existing: dict[str, dict[str, Any]] = {}
            if gen_path.is_file():
                for ln in gen_path.read_text(encoding="utf-8").splitlines():
                    if ln.strip():
                        row = json.loads(ln)
                        if row.get("gen_format_version") == GEN_FORMAT_VERSION:
                            cid = row["child_id"]
                            if cid in entries_by_id:
                                try:
                                    _validate_gen_row_meta(
                                        row, entries_by_id[cid], mk, snap["revision"],
                                        label="messages.jsonl", allow_legacy_missing=False,
                                    )
                                except ValueError:
                                    existing.pop(cid, None)
                                    continue
                            existing[cid] = row

            def _vram_tag(label: str) -> str:
                pk = _check_vram(limit_bytes, label)
                alloc_mb = torch.cuda.memory_allocated() / (1024 ** 2)
                res_mb = torch.cuda.memory_reserved() / (1024 ** 2)
                return f"alloc={alloc_mb:.0f}MB res={res_mb:.0f}MB peak={pk / (1024 ** 2):.0f}MB"

            def _load_partial(part_name: str) -> dict[str, dict[str, Any]]:
                p_path = gen_dir / f"partial_{part_name}.jsonl"
                loaded: dict[str, dict[str, Any]] = {}
                if p_path.is_file():
                    for ln in p_path.read_text(encoding="utf-8").splitlines():
                        if ln.strip():
                            rec = json.loads(ln)
                            if rec.get("gen_format_version") == GEN_FORMAT_VERSION:
                                cid = rec["child_id"]
                                if cid in entries_by_id:
                                    try:
                                        _validate_gen_row_meta(
                                            rec, entries_by_id[cid], mk, snap["revision"],
                                            label=f"partial_{part_name}.jsonl", allow_legacy_missing=False,
                                        )
                                    except ValueError:
                                        loaded.pop(cid, None)
                                        continue
                                loaded[cid] = rec["record"]
                return loaded

            def run_tiered_prompt(
                part_name: str, todo_entries: list[dict[str, Any]], prompt_text: str
            ) -> dict[str, dict[str, Any]]:
                p_path = gen_dir / f"partial_{part_name}.jsonl"
                done_map = _load_partial(part_name)
                pending = [e for e in todo_entries if e["child_id"] not in done_map]
                if done_map:
                    kept = sum(1 for e in todo_entries if e["child_id"] in done_map)
                    print(f"[extract-gen] {mk}: {part_name} resumed {kept}/{len(todo_entries)} from partial cache", flush=True)
                eval_split_mode = "v5_eval" if (todo_entries and all(e["split"] == "v5_eval" for e in todo_entries)) else None
                tiers = _tiered_gen_schedule(mk, gen_bs, prompt_kind=part_name, split_mode=eval_split_mode)
                with p_path.open("a", encoding="utf-8", newline="\n") as p_stream:
                    for bs_t, lim_t, pass_no in tiers:
                        if not pending:
                            break
                        gc.collect()
                        torch.cuda.empty_cache()
                        next_pending = []
                        for first in range(0, len(pending), bs_t):
                            chunk = pending[first:first + bs_t]
                            rgbs = [_load_pil_image(args.image_dir, e) for e in chunk]
                            gen_fn = _generate_batch_static if pass_no >= 2 else _generate_batch_multimodal
                            outs = gen_fn(
                                model, processor, rgbs, prompt_text, lim_t, eos_ids,
                                sender_forward_calls=1, tiered_passes=pass_no,
                            )
                            for e, out_rec in zip(chunk, outs):
                                if out_rec["stop_reason"] == "eos" or pass_no == 3:
                                    done_map[e["child_id"]] = out_rec
                                    p_stream.write(json.dumps({
                                        "gen_format_version": GEN_FORMAT_VERSION,
                                        "child_id": e["child_id"],
                                        "srgb_448_sha256": e["srgb_448_sha256"],
                                        "model_key": mk,
                                        "revision": snap["revision"],
                                        "record": out_rec,
                                    }, ensure_ascii=False, allow_nan=False) + "\n")
                                else:
                                    next_pending.append(e)
                            p_stream.flush()
                            vtag = _vram_tag(f"{mk}_gen_{part_name}_p{pass_no}")
                            print(f"[extract-gen] {mk}: {part_name} pass={pass_no} bs={bs_t} lim={lim_t} {min(first+bs_t, len(pending))}/{len(pending)} unfinished={len(next_pending)} {vtag} ({time.perf_counter()-t0:.1f}s)", flush=True)
                        pending = next_pending
                return done_map

            todo_train = [e for e in sel_entries if e["split"] == "train" and e["child_id"] not in existing]
            todo_eval = [e for e in sel_entries if e["split"] in ("dev", "v5_eval") and e["child_id"] not in existing]

            with gen_path.open("a", encoding="utf-8", newline="\n") as stream:
                # train: max_new_tokens=256 batched, regen=None.
                for first in range(0, len(todo_train), gen_bs):
                    chunk = todo_train[first:first + gen_bs]
                    rgbs = [_load_pil_image(args.image_dir, e) for e in chunk]
                    frees = _generate_batch_multimodal(model, processor, rgbs, FREE_JA_PROMPT, 256, eos_ids, sender_forward_calls=1, tiered_passes=1)
                    structs = _generate_batch_multimodal(model, processor, rgbs, STRUCTURED_JA_PROMPT, 256, eos_ids, sender_forward_calls=1, tiered_passes=1)
                    for e, fr, st in zip(chunk, frees, structs):
                        row = {
                            "gen_format_version": GEN_FORMAT_VERSION,
                            "child_id": e["child_id"], "parent_id": e["parent_id"], "split": e["split"],
                            "srgb_448_sha256": e["srgb_448_sha256"],
                            "model_key": mk, "revision": snap["revision"],
                            "free_ja": fr, "structured_ja": st,
                            "free_ja_regen_32": None, "free_ja_regen_256": None,
                        }
                        stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                        existing[e["child_id"]] = row
                    stream.flush()
                    vtag = _vram_tag(f"{mk}_gen_train")
                    print(f"[extract-gen] {mk}: train {min(first+gen_bs, len(todo_train))}/{len(todo_train)} {vtag} ({time.perf_counter()-t0:.1f}s)", flush=True)

                # dev / v5_eval: tiered 512 -> 2048 -> 8192 + regen_32 / regen_256 (sender_forward_calls=2).
                if todo_eval:
                    free_map = run_tiered_prompt("free_ja", todo_eval, FREE_JA_PROMPT)
                    struct_map = run_tiered_prompt("structured_ja", todo_eval, STRUCTURED_JA_PROMPT)
                    gc.collect()
                    torch.cuda.empty_cache()
                    r32_map = _load_partial("free_ja_regen_32")
                    r256_map = _load_partial("free_ja_regen_256")
                    todo_regen = [e for e in todo_eval if e["child_id"] not in r32_map or e["child_id"] not in r256_map]
                    if todo_regen:
                        with (gen_dir / "partial_free_ja_regen_32.jsonl").open("a", encoding="utf-8", newline="\n") as s32, \
                             (gen_dir / "partial_free_ja_regen_256.jsonl").open("a", encoding="utf-8", newline="\n") as s256:
                            for first in range(0, len(todo_regen), gen_bs):
                                chunk = todo_regen[first:first + gen_bs]
                                rgbs = [_load_pil_image(args.image_dir, e) for e in chunk]
                                outs32 = _generate_batch_multimodal(
                                    model, processor, rgbs, f"上限32トークン以内で、{FREE_JA_PROMPT}", 32, eos_ids,
                                    sender_forward_calls=2, tiered_passes=1,
                                )
                                outs256 = _generate_batch_multimodal(
                                    model, processor, rgbs, f"上限256トークン以内で、{FREE_JA_PROMPT}", 256, eos_ids,
                                    sender_forward_calls=2, tiered_passes=1,
                                )
                                for e, o32, o256 in zip(chunk, outs32, outs256):
                                    cid = e["child_id"]
                                    r32_map[cid] = o32
                                    r256_map[cid] = o256
                                    meta_base = {
                                        "gen_format_version": GEN_FORMAT_VERSION,
                                        "child_id": cid,
                                        "srgb_448_sha256": e["srgb_448_sha256"],
                                        "model_key": mk,
                                        "revision": snap["revision"],
                                    }
                                    s32.write(json.dumps({**meta_base, "record": o32}, ensure_ascii=False, allow_nan=False) + "\n")
                                    s256.write(json.dumps({**meta_base, "record": o256}, ensure_ascii=False, allow_nan=False) + "\n")
                                s32.flush()
                                s256.flush()
                                vtag = _vram_tag(f"{mk}_gen_regen")
                                print(f"[extract-gen] {mk}: regen {min(first+gen_bs, len(todo_regen))}/{len(todo_regen)} {vtag} ({time.perf_counter()-t0:.1f}s)", flush=True)
                    for e in todo_eval:
                        cid = e["child_id"]
                        row = {
                            "gen_format_version": GEN_FORMAT_VERSION,
                            "child_id": cid, "parent_id": e["parent_id"], "split": e["split"],
                            "srgb_448_sha256": e["srgb_448_sha256"],
                            "model_key": mk, "revision": snap["revision"],
                            "free_ja": free_map[cid], "structured_ja": struct_map[cid],
                            "free_ja_regen_32": r32_map[cid], "free_ja_regen_256": r256_map[cid],
                        }
                        stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                        existing[cid] = row
                    stream.flush()

            # 16-image unprompted max_new_tokens=32/256 prefix identity check on first 16 dev images (batched).
            gc.collect()
            torch.cuda.empty_cache()
            prefix_src = [e for e in sel_entries if e["split"] == "dev"][:16]
            prefix_checks = {"32": [], "256": []}
            if prefix_src:
                p_rgbs = [_load_pil_image(args.image_dir, e) for e in prefix_src]
                for lim in (32, 256):
                    for first in range(0, len(prefix_src), gen_bs):
                        chunk_e = prefix_src[first:first + gen_bs]
                        chunk_r = p_rgbs[first:first + gen_bs]
                        chks = _generate_batch_multimodal(model, processor, chunk_r, FREE_JA_PROMPT, lim, eos_ids)
                        for e, chk in zip(chunk_e, chks):
                            ref = existing[e["child_id"]]["free_ja"]["token_ids"]
                            prefix_checks[str(lim)].append(chk["token_ids"] == ref[:lim])
            peak_gen = _check_vram(limit_bytes, f"{mk}_generate")
            gen_elapsed_sec = round(time.perf_counter() - t0, 3)
        finally:
            del model, processor
            gc.collect()
            torch.cuda.empty_cache()

    stop_counts: dict[str, dict[str, dict[str, int]]] = {}
    tiered_pass_counts: dict[str, dict[str, dict[str, int]]] = {}
    for sp in target_splits:
        sp_rows = [existing[e["child_id"]] for e in sel_entries if e["split"] == sp]
        stop_counts[sp] = {}
        tiered_pass_counts[sp] = {}
        for field in ("free_ja", "structured_ja", "free_ja_regen_32", "free_ja_regen_256"):
            recs = [r[field] for r in sp_rows if r.get(field) is not None]
            if recs:
                stop_counts[sp][field] = dict(sorted(Counter(x["stop_reason"] for x in recs).items()))
                tiered_pass_counts[sp][field] = dict(sorted(Counter(str(x.get("tiered_passes", 1)) for x in recs).items()))

    summary = {
        "protocol": "v5_extract_v1",
        "gen_format_version": GEN_FORMAT_VERSION,
        "gate_verdict_allowed": False,
        "model_key": mk,
        "gen_batch_size": gen_bs,
        "tiered_schedule": [list(t) for t in _tiered_gen_schedule(mk, gen_bs)],
        "structured_ja_v5_eval_schedule": [list(t) for t in _tiered_gen_schedule(mk, gen_bs, prompt_kind="structured_ja", split_mode="v5_eval")],
        "repo": snap["repo"],
        "revision": snap["revision"],
        "layer_indices": layer_indices,
        "tail_extraction_mode": TAIL_EXTRACTION_MODE,
        "tail_token_ids": expected_tail_token_ids,
        "manifest_sha256": manifest_sha,
        "prereg_path": prereg_posix,
        "prereg_sha256": prereg_sha,
        "splits": list(target_splits),
        "count": len(sel_entries),
        "elapsed_seconds_this_run": gen_elapsed_sec,
        "stop_counts": stop_counts,
        "tiered_pass_counts": tiered_pass_counts,
        "unprompted_prefix_identity_16": {
            k: {"matches": sum(v), "total": len(v)} for k, v in prefix_checks.items()
        },
        "peak_extract_reserved_bytes": peak_sig,
        "peak_generate_reserved_bytes": peak_gen,
        "limit_bytes": limit_bytes,
    }
    out_name = f"extract_summary_{mk}_v5_eval.json" if target_splits == ("v5_eval",) else f"extract_summary_{mk}.json"
    _write_json_lf(args.out_dir / out_name, summary)
    return summary


def _compute_text_mean_embed(model, processor, text: str):
    import torch

    tok = processor.tokenizer
    ids = tok.encode(text, add_special_tokens=False)
    if not ids:
        ids = [tok.eos_token_id or 0]
    inp = torch.tensor([ids], dtype=torch.long, device="cuda")
    emb = model.get_input_embeddings()(inp)[0].float()  # (L, D)
    # Pool into 16 slots so text-embedding linear control uses the exact same (16, D) slot interface.
    chunks = torch.tensor_split(emb, 16, dim=0)
    pooled = []
    for c in chunks:
        if c.shape[0] == 0:
            pooled.append(emb.mean(dim=0))
        else:
            pooled.append(c.mean(dim=0))
    return torch.stack(pooled, dim=0).to(dtype=torch.bfloat16).detach().cpu()


def _compute_receiver_total_input_tokens_mean(
    tok,
    msg_map: Mapping[str, Mapping[str, Any]],
    entries: Sequence[Mapping[str, Any]] | None = None,
) -> float:
    """Compute mean total receiver input tokens across all (child_id, feature, cyclic shift) prompts."""
    cids = [e["child_id"] for e in entries] if entries is not None else sorted(msg_map)
    total_len = 0
    count = 0
    for cid in cids:
        m_rec = msg_map.get(cid)
        if m_rec is None:
            continue
        m_text = m_rec["text"]
        prefix = f"送信者からの説明:\n{m_text}\n" if m_text else ""
        for feat in FEATURES:
            for shift in range(4):
                qt, _ = build_feature_question(feat, shift)
                chat = [{"role": "user", "content": prefix + qt}]
                rendered = tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
                total_len += len(tok.encode(rendered, add_special_tokens=False))
                count += 1
    return (total_len / count) if count else 0.0


def _message_variant(tok, gen_rec: Mapping[str, Any] | None, *, token_limit: int | None = None, byte_limit: int | None = None, eos_token_ids: Sequence[int] = ()) -> dict[str, Any] | None:
    if gen_rec is None:
        return None
    raw_ids = gen_rec["token_ids"]
    sender_gen_len = len(raw_ids)
    sender_stop = str(gen_rec["stop_reason"])
    sender_ended_with_eos = (sender_stop == "eos")
    hit_generation_limit = (sender_stop == "max_new_tokens")
    eos_set = {int(x) for x in eos_token_ids}
    tok_eos = getattr(tok, "eos_token_id", None)
    if type(tok_eos) is int:
        eos_set.add(tok_eos)
    if raw_ids and raw_ids[-1] in eos_set:
        body_raw_ids = raw_ids[:-1]
    elif raw_ids and sender_ended_with_eos and not eos_set:
        body_raw_ids = raw_ids[:-1]
    else:
        body_raw_ids = raw_ids
    if token_limit is not None:
        ids = raw_ids[:token_limit]
        text = tok.decode(ids, skip_special_tokens=True)
        body_ids = tok.encode(text, add_special_tokens=False)
        sender_body_stripped = len(body_raw_ids) > token_limit
        wire_bytes_truncated = False
        truncated = sender_body_stripped or (len(raw_ids) == token_limit and sender_stop != "eos")
        reached = len(raw_ids) >= token_limit
        stop = "max_new_tokens" if truncated else sender_stop
    elif byte_limit is not None:
        text, _ = truncate_utf8_bytes(gen_rec["text"], byte_limit)
        body_ids = tok.encode(text, add_special_tokens=False)
        ids = body_ids
        raw_b = len(gen_rec["text"].encode("utf-8"))
        sender_body_stripped = raw_b > byte_limit
        wire_bytes_truncated = sender_body_stripped
        truncated = sender_body_stripped
        reached = raw_b >= byte_limit
        stop = "byte_limit" if truncated else sender_stop
    else:
        ids = raw_ids
        text = gen_rec["text"]
        body_ids = tok.encode(text, add_special_tokens=False)
        sender_body_stripped = False
        wire_bytes_truncated = False
        truncated = hit_generation_limit
        reached = truncated
        stop = sender_stop
    utf8_b = len(text.encode("utf-8"))
    tok_id_b = len(ids) * 4
    return {
        "text": text,
        "token_limit": token_limit,
        "byte_limit": byte_limit,
        "generated_tokens": int(gen_rec["generated_tokens"]),
        "sender_generated_token_ids_len": sender_gen_len,
        "sender_ended_with_eos": bool(sender_ended_with_eos),
        "sender_stop_reason": sender_stop,
        "sent_tokens": len(ids),
        "receiver_read_tokens": len(ids),
        "receiver_body_tokens": len(body_ids),
        "hit_generation_limit": bool(hit_generation_limit),
        "sender_body_stripped": bool(sender_body_stripped),
        "wire_bytes_truncated": bool(wire_bytes_truncated),
        "receiver_clipped": bool(sender_body_stripped),
        "receiver_truncated": bool(truncated),
        "body_truncated_for_delivery": bool(truncated),
        "reached_limit": bool(reached),
        "stop_reason": stop,
        "utf8_bytes": utf8_b,
        "sent_utf8_bytes": utf8_b,
        "token_id_bytes": tok_id_b,
        "wire_bits": utf8_b * 8,
        "sender_forward_calls": int(gen_rec["sender_forward_calls"]),
    }


def _compute_best_ja_embed_arm(dev_sel: Mapping[str, Any]) -> str:
    arm_sum_dev = dev_sel.get("arm_summaries_dev")
    if not isinstance(arm_sum_dev, Mapping):
        raise ValueError("dev_selection.json missing arm_summaries_dev mapping")
    embed_cands = ("free_ja_256_embed_linear", "structured_ja_256_embed_linear")
    for cand in embed_cands:
        entry = arm_sum_dev.get(cand)
        if not isinstance(entry, Mapping) or "accuracy" not in entry:
            raise ValueError(f"dev_selection.json arm_summaries_dev missing accuracy for {cand!r}")
    return max(embed_cands, key=lambda k: float(arm_sum_dev[k]["accuracy"]))


def _run_train_and_eval(args) -> dict[str, Any]:
    import numpy as np
    import torch

    _, entries, manifest_sha = load_manifest(args.manifest)
    by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e in entries:
        by_split[e["split"]].append(e)
    train_entries = sorted(by_split["train"], key=lambda x: x["child_id"])
    dev_entries = sorted(by_split["dev"], key=lambda x: x["child_id"])
    eval_entries = sorted(by_split["v5_eval"], key=lambda x: x["child_id"])
    entries_by_id = {e["child_id"]: e for e in entries}
    diff_medians = _feature_difficulty_medians(dev_entries)

    split_mode = args.split
    mk = args.model_key
    prereg_sha = None
    prereg_text = None
    dev_sel = None
    dev_sel_sha = None
    if split_mode == "v5_eval":
        if not args.prereg_path or not Path(args.prereg_path).is_file():
            raise ValueError("--prereg-path pointing to a frozen preregistration file is required before running v5_eval")
        prereg_file = Path(args.prereg_path)
        prereg_sha = _sha256_file(prereg_file)
        prereg_text = prereg_file.read_text(encoding="utf-8")
        dev_sel_path = args.out_dir / "dev_selection.json"
        if not dev_sel_path.is_file():
            raise FileNotFoundError(f"Missing dev_selection.json required for v5_eval: {dev_sel_path}")
        dev_sel_raw = dev_sel_path.read_bytes()
        if b"\r" in dev_sel_raw:
            raise ValueError("CR byte found in dev_selection.json")
        dev_sel_sha = _sha256_bytes(dev_sel_raw)
        dev_sel = json.loads(dev_sel_raw.decode("utf-8"))
        if dev_sel.get("manifest_sha256") != manifest_sha:
            raise ValueError("dev_selection.json manifest_sha256 mismatch")
        if dev_sel.get("model_key") != mk:
            raise ValueError(f"dev_selection.json model_key mismatch: {dev_sel.get('model_key')!r} vs {mk!r}")
        if dev_sel_sha not in prereg_text:
            raise ValueError(f"dev_selection.json SHA-256 ({dev_sel_sha}) not recorded in preregistration markdown")
    target_entries = dev_entries if split_mode == "dev" else eval_entries
    donors = build_cross_parent_donor_map(target_entries)

    catalog = json.loads(Path(__file__).with_name("models.json").read_text(encoding="utf-8"))
    expected_rev = catalog[mk]["revision"]
    expected_model_sha = catalog[mk]["sha256"]
    model_dir = Path(args.model_dir) if args.model_dir else DEFAULT_MODEL_DIRS[mk]
    sig_dir = args.cache_dir / mk / "signals"
    gen_path = args.cache_dir / mk / "generations" / "messages.jsonl"
    raw_gens: dict[str, dict[str, Any]] = {}
    for ln in gen_path.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            row = json.loads(ln)
            if row.get("gen_format_version") == GEN_FORMAT_VERSION:
                raw_gens[row["child_id"]] = row
    needed = (train_entries + dev_entries) if split_mode == "dev" else eval_entries
    for e in needed:
        if e["child_id"] not in raw_gens:
            raise KeyError(f"Missing cached generation for {e['child_id']}")
        _validate_gen_row_meta(raw_gens[e["child_id"]], e, mk, expected_rev, label="messages.jsonl")
    adapter_cache_path = args.cache_dir / mk / f"adapters_{mk}.pt"
    saved_adapters = None
    adapters_sha: str | None = None
    if split_mode == "v5_eval":
        if not adapter_cache_path.is_file():
            raise FileNotFoundError(
                f"Missing frozen dev-trained adapter cache required for v5_eval: {adapter_cache_path}"
            )
        adapters_sha = _sha256_file(adapter_cache_path)
        if adapters_sha not in prereg_text:
            raise ValueError(
                f"Frozen adapter cache {adapter_cache_path.name} SHA-256 ({adapters_sha}) not recorded in preregistration markdown"
            )
        saved_adapters = torch.load(adapter_cache_path, map_location="cpu", weights_only=True)
        if (saved_adapters.get("manifest_sha256") != manifest_sha
                or saved_adapters.get("model_key") != mk
                or saved_adapters.get("best_1layer_key") != dev_sel["best_1layer_key"]
                or saved_adapters.get("best_decoder_arm") != dev_sel["best_decoder_arm"]):
            raise ValueError("Frozen adapter cache metadata mismatch against dev_selection.json")
        if saved_adapters.get("tail_extraction_mode") != TAIL_EXTRACTION_MODE:
            raise ValueError(
                f"Frozen adapter cache tail_extraction_mode mismatch: {saved_adapters.get('tail_extraction_mode')!r} vs {TAIL_EXTRACTION_MODE!r}"
            )

    with gpu_lock(label="v5_study"):
        model, processor, snap = _load_vl_model(mk, model_dir)
        sym_ids = _check_symbol_ids(processor)
        slot_id = _select_v5_slot_token_id(model, processor)
        limit_bytes = snap["limit_bytes"]
        n_layers = int(model.config.text_config.num_hidden_layers)
        layer_indices = [n_layers // 4, n_layers // 2, (3 * n_layers) // 4, n_layers]
        d_dim = int(model.config.text_config.hidden_size)
        if snap["revision"] != expected_rev or snap["sha256"] != expected_model_sha:
            raise ValueError("Loaded model metadata mismatch against models.json")
        expected_tail_token_ids = resolve_expected_tail_token_ids(
            processor.tokenizer, POST_IMAGE_TAIL_PROMPT, n_tail=POST_IMAGE_TAIL_N
        )
        if split_mode == "v5_eval" and saved_adapters.get("tail_token_ids") != expected_tail_token_ids:
            raise ValueError(
                f"Frozen adapter cache tail_token_ids mismatch: {saved_adapters.get('tail_token_ids')!r} vs {expected_tail_token_ids!r}"
            )
        sig_loaded = {
            e["child_id"]: _load_and_validate_signal_pt(
                sig_dir / f"{e['child_id']}.pt",
                _expected_signal_meta(
                    e, mk, snap["revision"], layer_indices,
                    tail_extraction_mode=TAIL_EXTRACTION_MODE,
                    tail_token_ids=expected_tail_token_ids,
                ),
                expected_d_dim=d_dim,
            )
            for e in needed
        }
        tok = processor.tokenizer
        t_te = time.perf_counter()
        try:
            def _vram_te(label: str) -> str:
                pk = _check_vram(limit_bytes, label)
                alloc_mb = torch.cuda.memory_allocated() / (1024 ** 2)
                res_mb = torch.cuda.memory_reserved() / (1024 ** 2)
                return f"alloc={alloc_mb:.0f}MB res={res_mb:.0f}MB peak={pk / (1024 ** 2):.0f}MB"

            def _clear_cuda():
                gc.collect()
                if hasattr(torch._C, "_cuda_clearCublasWorkspaces"):
                    torch._C._cuda_clearCublasWorkspaces()
                torch.cuda.empty_cache()

            def get_sig_map(key_name, subset):
                return {e["child_id"]: sig_loaded[e["child_id"]][key_name] for e in subset}

            def eval_text_arm(msg_map):
                recs = []
                prompts = []
                meta_jobs = []
                for e in target_entries:
                    cid = e["child_id"]
                    m_rec = msg_map.get(cid)
                    if m_rec is None:
                        continue
                    m_text = m_rec["text"]
                    prefix = f"送信者からの説明:\n{m_text}\n" if m_text else ""
                    for feat in FEATURES:
                        for shift in range(4):
                            qt, _ = build_feature_question(feat, shift)
                            prompts.append(prefix + qt)
                            meta_jobs.append((cid, feat, shift))
                stats_all = _run_text_prompts_batched(
                    model, processor, prompts, batch_size=16, max_batch_tokens=1536,
                    long_prompt_threshold=512,
                    on_row=lambda lg: _logits_stats(lg, sym_ids),
                )
                per_q: dict[tuple[str, str], dict[int, tuple[list[float], bool, float]]] = defaultdict(dict)
                for i_j, (cid, feat, shift) in enumerate(meta_jobs):
                    per_q[cid, feat][shift] = stats_all[i_j]
                for e in target_entries:
                    cid = e["child_id"]
                    if msg_map.get(cid) is None:
                        continue
                    for feat in FEATURES:
                        gold = e["oracles"][feat]["argmax"]
                        shifts = [per_q[cid, feat][p] for p in range(4)]
                        deb = score_cyclic_shifts([s[0] for s in shifts], gold, shift_top1_valid=[s[1] for s in shifts])
                        recs.append({
                            "child_id": cid, "parent_id": e["parent_id"], "stratum": e["stratum"],
                            "feature": feat, "gold_quadrant": gold,
                            "full_vocab_top1_is_valid": all(s[1] for s in shifts),
                            "full_vocab_valid_mass": sum(s[2] for s in shifts) / 4.0,
                            **deb,
                        })
                return recs

            arm_records: dict[str, list[dict[str, Any]]] = {}
            arm_summaries: dict[str, dict[str, Any]] = {}
            train_metas: dict[str, dict[str, Any]] = {}
            msg_stats: dict[str, dict[str, Any]] = {}
            fact_audits: dict[str, dict[str, Any]] = {}

            ckpt_dir = args.cache_dir / mk / f"arm_ckpts_{split_mode}"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            ckpt_meta = {
                "manifest_sha256": manifest_sha,
                "model_key": mk,
                "model_sha256": snap["sha256"],
                "split_mode": split_mode,
                "gen_format_version": GEN_FORMAT_VERSION,
                "tail_extraction_mode": TAIL_EXTRACTION_MODE,
                "tail_token_ids": expected_tail_token_ids,
                "prereg_sha256": prereg_sha,
            }
            if split_mode == "v5_eval":
                ckpt_meta["adapters_sha256"] = adapters_sha

            def _load_ckpt_pt(stem: str):
                cp = ckpt_dir / f"{stem}.pt"
                if cp.is_file():
                    obj = torch.load(cp, map_location="cpu", weights_only=True)
                    if obj.get("ckpt_meta") == ckpt_meta:
                        return obj
                return None

            def _save_ckpt_pt(stem: str, payload: dict[str, Any]) -> None:
                torch.save({"ckpt_meta": ckpt_meta, **payload}, ckpt_dir / f"{stem}.pt")

            # 1) Select best single decoder layer on dev (tie -> shallower), or reuse dev_selection.json on v5_eval.
            layer_dev_accs = {}
            step1_bundles = {}
            if split_mode == "dev":
                for idx in layer_indices:
                    kname = f"decoder_layer{idx}_4x4"
                    cached = _load_ckpt_pt(f"s1_{kname}")
                    if cached is not None:
                        ser_b, t_meta, recs_d, acc_d = cached["ser_bundle"], cached["t_meta"], cached["recs_d"], cached["acc_d"]
                        src_tag = "resumed"
                    else:
                        bundle, t_meta = _run_linear_adapter_training(
                            model, processor, sym_ids, slot_id, 16, d_dim,
                            train_entries, dev_entries,
                            get_sig_map(kname, train_entries), get_sig_map(kname, dev_entries),
                        )
                        dev_mapped = _apply_adapter_map(bundle, get_sig_map(kname, dev_entries))
                        recs_d = _evaluate_receiver_embeds(model, processor, sym_ids, slot_id, 16, dev_entries, dev_mapped)
                        acc_d = sum(r["score"] for r in recs_d) / len(recs_d)
                        ser_b = _serialize_bundle(bundle)
                        del bundle, dev_mapped
                        _save_ckpt_pt(f"s1_{kname}", {"ser_bundle": ser_b, "t_meta": t_meta, "recs_d": recs_d, "acc_d": acc_d})
                        src_tag = f"ep={t_meta['epochs_run']}"
                    layer_dev_accs[kname] = acc_d
                    train_metas[f"{kname}_linear"] = t_meta
                    arm_records[f"{kname}_linear"] = recs_d
                    step1_bundles[kname] = (ser_b, t_meta, recs_d)
                    _clear_cuda()
                    print(f"[train-eval] {mk} {split_mode}: step1 {kname} acc={acc_d:.4f} {src_tag} {_vram_te(f'{mk}_s1_{kname}')} ({time.perf_counter()-t_te:.1f}s)", flush=True)
                best_1layer_key = max(
                    [f"decoder_layer{idx}_4x4" for idx in layer_indices],
                    key=lambda k: (layer_dev_accs[k], -int(re.search(r"layer(\d+)", k).group(1))),
                )
            else:
                layer_dev_accs = dev_sel.get("layer_dev_accuracies", {})
                best_1layer_key = dev_sel["best_1layer_key"]
                best_dec_arm = dev_sel["best_decoder_arm"]
                best_ja_arm = dev_sel["best_ja_arm"]
                train_metas = dict(dev_sel.get("train_metas", {}))

            # 2) Evaluate raw + linear + swapped + zero (train on dev, reload frozen adapters on v5_eval).
            _clear_cuda()
            core_families = [
                ("vision_merger_4x4", "vision_merger_4x4"),
                ("decoder_1layer_4x4", best_1layer_key),
                ("decoder_4layer_2x2", "decoder_4layer_2x2"),
                ("post_image_tail_4x4", "post_image_tail_4x4"),
            ]
            linear_bundles = {}
            for label, key_name in core_families:
                cached = _load_ckpt_pt(f"s2_{label}")
                if cached is not None:
                    arm_records[f"{label}_raw"] = cached["raw"]
                    arm_records[f"{label}_linear"] = cached["linear"]
                    arm_records[f"{label}_swapped"] = cached["swapped"]
                    linear_bundles[label] = cached["ser_bundle"]
                    if "t_meta" in cached and cached["t_meta"] is not None:
                        train_metas[f"{label}_linear"] = cached["t_meta"]
                    acc_l = sum(r["score"] for r in arm_records[f"{label}_linear"]) / len(arm_records[f"{label}_linear"])
                    print(f"[train-eval] {mk} {split_mode}: step2 {label} lin={acc_l:.4f} resumed {_vram_te(f'{mk}_s2_{label}')} ({time.perf_counter()-t_te:.1f}s)", flush=True)
                    continue
                tg_s = get_sig_map(key_name, target_entries)
                arm_records[f"{label}_raw"] = _evaluate_receiver_embeds(
                    model, processor, sym_ids, slot_id, 16, target_entries, tg_s
                )
                t_meta_save = None
                if split_mode == "v5_eval":
                    ser_bundle = saved_adapters["linear_bundles"][label]
                    bundle = _deserialize_bundle(ser_bundle)
                    linear_bundles[label] = ser_bundle
                    tg_mapped = _apply_adapter_map(bundle, tg_s)
                    del bundle
                    arm_records[f"{label}_linear"] = _evaluate_receiver_embeds(
                        model, processor, sym_ids, slot_id, 16, target_entries, tg_mapped
                    )
                elif label == "decoder_1layer_4x4" and key_name in step1_bundles:
                    ser_bundle, t_meta, recs_reuse = step1_bundles[key_name]
                    linear_bundles[label] = ser_bundle
                    train_metas[f"{label}_linear"] = t_meta
                    t_meta_save = t_meta
                    bundle = _deserialize_bundle(ser_bundle)
                    tg_mapped = _apply_adapter_map(bundle, tg_s)
                    del bundle
                    arm_records[f"{label}_linear"] = recs_reuse
                else:
                    tr_s = get_sig_map(key_name, train_entries)
                    dv_s = get_sig_map(key_name, dev_entries)
                    bundle, t_meta = _run_linear_adapter_training(
                        model, processor, sym_ids, slot_id, 16, d_dim,
                        train_entries, dev_entries, tr_s, dv_s,
                    )
                    linear_bundles[label] = _serialize_bundle(bundle)
                    train_metas[f"{label}_linear"] = t_meta
                    t_meta_save = t_meta
                    tg_mapped = _apply_adapter_map(bundle, tg_s)
                    del bundle
                    arm_records[f"{label}_linear"] = _evaluate_receiver_embeds(
                        model, processor, sym_ids, slot_id, 16, target_entries, tg_mapped
                    )
                arm_records[f"{label}_swapped"] = _evaluate_receiver_embeds(
                    model, processor, sym_ids, slot_id, 16, target_entries,
                    {cid: tg_mapped[donors[cid]] for cid in tg_mapped},
                )
                del tg_mapped
                _save_ckpt_pt(f"s2_{label}", {
                    "raw": arm_records[f"{label}_raw"],
                    "linear": arm_records[f"{label}_linear"],
                    "swapped": arm_records[f"{label}_swapped"],
                    "ser_bundle": linear_bundles[label],
                    "t_meta": t_meta_save,
                })
                _clear_cuda()
                acc_l = sum(r["score"] for r in arm_records[f"{label}_linear"]) / len(arm_records[f"{label}_linear"])
                print(f"[train-eval] {mk} {split_mode}: step2 {label} lin={acc_l:.4f} {_vram_te(f'{mk}_s2_{label}')} ({time.perf_counter()-t_te:.1f}s)", flush=True)
            cached_zn = _load_ckpt_pt("s2_zero_none")
            if cached_zn is not None:
                arm_records["zero_slots"] = cached_zn["zero_slots"]
                arm_records["none_text"] = cached_zn["none_text"]
                src_zn = "resumed "
            else:
                zero_map = {e["child_id"]: torch.zeros(16, d_dim, dtype=torch.bfloat16) for e in target_entries}
                arm_records["zero_slots"] = _evaluate_receiver_embeds(
                    model, processor, sym_ids, slot_id, 16, target_entries, zero_map
                )
                arm_records["none_text"] = eval_text_arm({e["child_id"]: {"text": ""} for e in target_entries})
                _save_ckpt_pt("s2_zero_none", {"zero_slots": arm_records["zero_slots"], "none_text": arm_records["none_text"]})
                src_zn = ""
            _clear_cuda()
            print(f"[train-eval] {mk} {split_mode}: step2 zero+none {src_zn}{_vram_te(f'{mk}_s2_zero_none')} ({time.perf_counter()-t_te:.1f}s)", flush=True)

            # 3) Evaluate Japanese arms (free/structured x token limits, regen, byte limits) + fact reader.
            ja_arms: dict[str, dict[str, dict[str, Any]]] = {}
            for stem in ("free_ja", "structured_ja"):
                for lim in TOKEN_LIMITS:
                    name = f"{stem}_{lim}"
                    ja_arms[name] = {
                        e["child_id"]: _message_variant(tok, raw_gens[e["child_id"]][stem], token_limit=lim)
                        for e in target_entries
                    }
                for b_lim in BYTE_BUDGETS:
                    name = f"{stem}_bytes_{b_lim}"
                    ja_arms[name] = {
                        e["child_id"]: _message_variant(tok, raw_gens[e["child_id"]][stem], byte_limit=b_lim)
                        for e in target_entries
                    }
            for r_name in ("free_ja_regen_32", "free_ja_regen_256"):
                lim = 32 if r_name.endswith("32") else 256
                ja_arms[r_name] = {
                    e["child_id"]: _message_variant(tok, raw_gens[e["child_id"]][r_name], token_limit=lim)
                    for e in target_entries
                }
            for name, m_map in ja_arms.items():
                cp_j = ckpt_dir / f"s3_{name}.json"
                loaded_j = None
                if cp_j.is_file():
                    cand_j = json.loads(cp_j.read_text(encoding="utf-8"))
                    if cand_j.get("ckpt_meta") == ckpt_meta:
                        loaded_j = cand_j
                if loaded_j is not None:
                    arm_records[name] = loaded_j["records"]
                    msg_stats[name] = loaded_j["msg_stats"]
                    fact_audits[name] = loaded_j["fact_audits"]
                    src_j = "resumed "
                else:
                    arm_records[name] = eval_text_arm(m_map)
                    audits = [audit_japanese_text_facts(m_map[e["child_id"]]["text"], e["oracles"]) for e in target_entries]
                    winner_sum = summarize_winner_recovery_with_receiver(
                        target_entries, m_map, arm_records[name]
                    )
                    first_v = next(iter(m_map.values()))
                    stop_counts_j = dict(sorted(Counter(v["sender_stop_reason"] for v in m_map.values()).items()))
                    msg_stats[name] = {
                        "count": len(m_map),
                        "token_limit": first_v["token_limit"],
                        "byte_limit": first_v["byte_limit"],
                        "mean_sent_tokens": sum(v["sent_tokens"] for v in m_map.values()) / len(m_map),
                        "mean_sender_generated_token_ids_len": sum(v["sender_generated_token_ids_len"] for v in m_map.values()) / len(m_map),
                        "sender_ended_with_eos_rate": sum(v["sender_ended_with_eos"] for v in m_map.values()) / len(m_map),
                        "sender_stop_reason_counts": stop_counts_j,
                        "mean_utf8_bytes": sum(v["utf8_bytes"] for v in m_map.values()) / len(m_map),
                        "mean_sent_utf8_bytes": sum(v["sent_utf8_bytes"] for v in m_map.values()) / len(m_map),
                        "mean_wire_bits": sum(v["wire_bits"] for v in m_map.values()) / len(m_map),
                        "max_utf8_bytes": max(v["utf8_bytes"] for v in m_map.values()),
                        "hit_generation_limit_rate": sum(bool(v.get("hit_generation_limit", v.get("sender_stop_reason") == "max_new_tokens")) for v in m_map.values()) / len(m_map),
                        "sender_body_stripped_rate": sum(bool(v.get("sender_body_stripped", False)) for v in m_map.values()) / len(m_map),
                        "wire_bytes_truncated_rate": sum(bool(v.get("wire_bytes_truncated", False)) for v in m_map.values()) / len(m_map),
                        "truncated_rate": sum(v["receiver_truncated"] for v in m_map.values()) / len(m_map),
                        "body_truncated_for_delivery_rate": sum(v["body_truncated_for_delivery"] for v in m_map.values()) / len(m_map),
                        "mean_receiver_body_tokens": sum(v["receiver_body_tokens"] for v in m_map.values()) / len(m_map),
                        "receiver_total_input_tokens_mean": _compute_receiver_total_input_tokens_mean(tok, m_map, target_entries),
                        "eos_stop_rate": sum(v["stop_reason"] == "eos" for v in m_map.values()) / len(m_map),
                        "limit_stop_rate": sum(v["stop_reason"] in ("max_new_tokens", "byte_limit") for v in m_map.values()) / len(m_map),
                        "mean_sender_forward_calls": sum(v["sender_forward_calls"] for v in m_map.values()) / len(m_map),
                    }
                    fact_audits[name] = {
                        "reader": "automated_rule_reader_not_human",
                        "mean_extracted_claims": sum(a["extracted_claims"] for a in audits) / len(audits),
                        "mean_fact_recovery_rate": sum(a["fact_recovery_rate"] for a in audits) / len(audits),
                        "claim_accuracy": (
                            sum(a["claim_correct"] for a in audits) / max(1, sum(a["extracted_claims"] for a in audits))
                        ),
                        "unparseable_rate": sum(a["unparseable"] for a in audits) / len(audits),
                        "winner_recovery": winner_sum,
                    }
                    _clear_cuda()
                    vtag_j = _vram_te(f"{mk}_s3_{name}")
                    _write_json_lf(cp_j, {
                        "ckpt_meta": ckpt_meta,
                        "records": arm_records[name],
                        "msg_stats": msg_stats[name],
                        "fact_audits": fact_audits[name],
                    })
                    src_j = ""
                if loaded_j is not None:
                    _clear_cuda()
                    vtag_j = _vram_te(f"{mk}_s3_{name}")
                acc_j = sum(r["score"] for r in arm_records[name]) / len(arm_records[name])
                print(f"[train-eval] {mk} {split_mode}: step3 {name} acc={acc_j:.4f} {src_j}{vtag_j} ({time.perf_counter()-t_te:.1f}s)", flush=True)

            # 4) Matched-parameter text-embedding linear controls (free_ja_256 & structured_ja_256).
            embed_bundles = {}
            for stem in ("free_ja", "structured_ja"):
                ctrl_name = f"{stem}_256_embed_linear"
                cached_e = _load_ckpt_pt(f"s4_{ctrl_name}")
                if cached_e is not None:
                    embed_bundles[ctrl_name] = cached_e["ser_bundle"]
                    arm_records[ctrl_name] = cached_e["records"]
                    if cached_e.get("t_meta") is not None:
                        train_metas[ctrl_name] = cached_e["t_meta"]
                    acc_e = sum(r["score"] for r in arm_records[ctrl_name]) / len(arm_records[ctrl_name])
                    print(f"[train-eval] {mk} {split_mode}: step4 {ctrl_name} acc={acc_e:.4f} resumed {_vram_te(f'{mk}_s4_{ctrl_name}')} ({time.perf_counter()-t_te:.1f}s)", flush=True)
                    continue
                tg_emb = {
                    e["child_id"]: _compute_text_mean_embed(
                        model, processor, ja_arms[f"{stem}_256"][e["child_id"]]["text"]
                    )
                    for e in target_entries
                }
                t_meta_e = None
                if split_mode == "v5_eval":
                    ser_bundle = saved_adapters["embed_bundles"][ctrl_name]
                    bundle = _deserialize_bundle(ser_bundle)
                else:
                    tr_emb = {
                        e["child_id"]: _compute_text_mean_embed(
                            model, processor, _message_variant(tok, raw_gens[e["child_id"]][stem], token_limit=256)["text"]
                        )
                        for e in train_entries
                    }
                    dv_emb = {
                        e["child_id"]: _compute_text_mean_embed(
                            model, processor, _message_variant(tok, raw_gens[e["child_id"]][stem], token_limit=256)["text"]
                        )
                        for e in dev_entries
                    }
                    bundle, t_meta = _run_linear_adapter_training(
                        model, processor, sym_ids, slot_id, 16, d_dim,
                        train_entries, dev_entries, tr_emb, dv_emb,
                    )
                    train_metas[ctrl_name] = t_meta
                    t_meta_e = t_meta
                    ser_bundle = _serialize_bundle(bundle)
                embed_bundles[ctrl_name] = ser_bundle
                arm_records[ctrl_name] = _evaluate_receiver_embeds(
                    model, processor, sym_ids, slot_id, 16, target_entries, _apply_adapter_map(bundle, tg_emb)
                )
                del bundle
                _save_ckpt_pt(f"s4_{ctrl_name}", {"ser_bundle": ser_bundle, "t_meta": t_meta_e, "records": arm_records[ctrl_name]})
                _clear_cuda()
                acc_e = sum(r["score"] for r in arm_records[ctrl_name]) / len(arm_records[ctrl_name])
                print(f"[train-eval] {mk} {split_mode}: step4 {ctrl_name} acc={acc_e:.4f} {_vram_te(f'{mk}_s4_{ctrl_name}')} ({time.perf_counter()-t_te:.1f}s)", flush=True)

            # 5) Selection rules on dev (v5_eval already loaded & validated dev_selection.json before GPU load).
            if split_mode == "dev":
                dec_cands = ("decoder_1layer_4x4_linear", "decoder_4layer_2x2_linear", "post_image_tail_4x4_linear")
                best_dec_arm = max(dec_cands, key=lambda k: sum(r["score"] for r in arm_records[k]) / len(arm_records[k]))
                best_ja_arm = max(ja_arms, key=lambda k: sum(r["score"] for r in arm_records[k]) / len(arm_records[k]))

            # 6) Train-only PCA + uint8 quantization (exact 520 B / 2056 B) on dev-selected decoder signal.
            dec_sig_key = {
                "decoder_1layer_4x4_linear": best_1layer_key,
                "decoder_4layer_2x2_linear": "decoder_4layer_2x2",
                "post_image_tail_4x4_linear": "post_image_tail_4x4",
            }[best_dec_arm]
            tg_arr = np.stack([sig_loaded[e["child_id"]][dec_sig_key].float().numpy() for e in target_entries], axis=0)
            quant_stats = {}
            quant_bundles = {}
            quant_codecs = {}
            for k_dim in QUANT_DIMS:
                q_name = f"quant_{k_dim}_linear"
                cached_q = _load_ckpt_pt(f"s6_{q_name}")
                if cached_q is not None and cached_q.get("dec_sig_key") == dec_sig_key:
                    sc = cached_q["codec"]
                    quant_codecs[q_name] = {
                        "k_dim": int(sc["k_dim"]), "n_slots": int(sc["n_slots"]), "d_dim": int(sc["d_dim"]),
                        "mu": sc["mu"].numpy(), "sd": sc["sd"].numpy(), "basis": sc["basis"].numpy(),
                    }
                    quant_bundles[q_name] = cached_q["ser_bundle"]
                    arm_records[q_name] = cached_q["records"]
                    quant_stats[q_name] = cached_q["quant_stats"]
                    if cached_q.get("t_meta") is not None:
                        train_metas[q_name] = cached_q["t_meta"]
                    acc_q = sum(r["score"] for r in arm_records[q_name]) / len(arm_records[q_name])
                    print(f"[train-eval] {mk} {split_mode}: step6 {q_name} acc={acc_q:.4f} resumed {_vram_te(f'{mk}_s6_{q_name}')} ({time.perf_counter()-t_te:.1f}s)", flush=True)
                    continue
                t_meta_q = None
                if split_mode == "v5_eval":
                    sc = saved_adapters["quant_codecs"][q_name]
                    codec = {
                        "k_dim": int(sc["k_dim"]),
                        "n_slots": int(sc["n_slots"]),
                        "d_dim": int(sc["d_dim"]),
                        "mu": sc["mu"].numpy(),
                        "sd": sc["sd"].numpy(),
                        "basis": sc["basis"].numpy(),
                    }
                    q_tg, _, pkt_tg, st_tg = apply_pca_quant_codec(tg_arr, codec)
                    if {len(p) for p in pkt_tg} != {EXPECTED_QUANT_PACKET_BYTES[k_dim]}:
                        raise ValueError(f"Unexpected packet sizes for {q_name}")
                    ser_bundle = saved_adapters["quant_bundles"][q_name]
                    bundle = _deserialize_bundle(ser_bundle)
                    dev_qs = dev_sel["quant_stats"][q_name]
                    st_tr, st_dv = dev_qs["train_recon"], dev_qs["dev_recon"]
                else:
                    tr_arr = np.stack([sig_loaded[e["child_id"]][dec_sig_key].float().numpy() for e in train_entries], axis=0)
                    dv_arr = np.stack([sig_loaded[e["child_id"]][dec_sig_key].float().numpy() for e in dev_entries], axis=0)
                    codec = fit_train_pca_quant_codec(tr_arr, k_dim)
                    q_tr, _, pkt_tr, st_tr = apply_pca_quant_codec(tr_arr, codec)
                    q_dv, _, _, st_dv = apply_pca_quant_codec(dv_arr, codec)
                    q_tg, _, pkt_tg, st_tg = apply_pca_quant_codec(tg_arr, codec)
                    pkt_bytes = {len(p) for p in pkt_tr + pkt_tg}
                    if pkt_bytes != {EXPECTED_QUANT_PACKET_BYTES[k_dim]}:
                        raise ValueError(f"Unexpected packet sizes for {q_name}: {pkt_bytes!r}")
                    bundle, t_meta = _run_linear_adapter_training(
                        model, processor, sym_ids, slot_id, 16, k_dim,
                        train_entries, dev_entries,
                        {train_entries[i]["child_id"]: torch.from_numpy(q_tr[i]) for i in range(len(train_entries))},
                        {dev_entries[i]["child_id"]: torch.from_numpy(q_dv[i]) for i in range(len(dev_entries))},
                    )
                    train_metas[q_name] = t_meta
                    t_meta_q = t_meta
                    ser_bundle = _serialize_bundle(bundle)
                quant_codecs[q_name] = codec
                quant_bundles[q_name] = ser_bundle
                tg_q_map = {target_entries[i]["child_id"]: torch.from_numpy(q_tg[i]) for i in range(len(target_entries))}
                arm_records[q_name] = _evaluate_receiver_embeds(
                    model, processor, sym_ids, slot_id, 16, target_entries, _apply_adapter_map(bundle, tg_q_map)
                )
                del bundle
                quant_stats[q_name] = {
                    "k_dim": k_dim,
                    "packet_bytes": EXPECTED_QUANT_PACKET_BYTES[k_dim],
                    "wire_bits": EXPECTED_QUANT_WIRE_BITS[k_dim],
                    "train_recon": st_tr,
                    "dev_recon": st_dv,
                    "eval_recon": st_tg,
                }
                _save_ckpt_pt(f"s6_{q_name}", {
                    "dec_sig_key": dec_sig_key,
                    "codec": {
                        "k_dim": codec["k_dim"], "n_slots": codec["n_slots"], "d_dim": codec["d_dim"],
                        "mu": torch.from_numpy(codec["mu"]),
                        "sd": torch.from_numpy(codec["sd"]),
                        "basis": torch.from_numpy(codec["basis"]),
                    },
                    "ser_bundle": ser_bundle,
                    "t_meta": t_meta_q,
                    "records": arm_records[q_name],
                    "quant_stats": quant_stats[q_name],
                })
                _clear_cuda()
                acc_q = sum(r["score"] for r in arm_records[q_name]) / len(arm_records[q_name])
                print(f"[train-eval] {mk} {split_mode}: step6 {q_name} acc={acc_q:.4f} {_vram_te(f'{mk}_s6_{q_name}')} ({time.perf_counter()-t_te:.1f}s)", flush=True)
            if split_mode == "dev":
                for t_key in ("post_image_tail_4x4_linear", "quant_32_linear", "quant_128_linear"):
                    if t_key in train_metas and isinstance(train_metas[t_key], dict):
                        train_metas[t_key]["tail_extraction_mode"] = TAIL_EXTRACTION_MODE
                        train_metas[t_key]["tail_token_ids"] = expected_tail_token_ids
                adapter_cache_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save({
                    "manifest_sha256": manifest_sha,
                    "model_key": mk,
                    "tail_extraction_mode": TAIL_EXTRACTION_MODE,
                    "tail_token_ids": expected_tail_token_ids,
                    "best_1layer_key": best_1layer_key,
                    "best_decoder_arm": best_dec_arm,
                    "best_ja_arm": best_ja_arm,
                    "linear_bundles": linear_bundles,
                    "embed_bundles": embed_bundles,
                    "quant_bundles": quant_bundles,
                    "quant_codecs": {
                        k: {
                            "k_dim": c["k_dim"], "n_slots": c["n_slots"], "d_dim": c["d_dim"],
                            "mu": torch.from_numpy(c["mu"]),
                            "sd": torch.from_numpy(c["sd"]),
                            "basis": torch.from_numpy(c["basis"]),
                        }
                        for k, c in quant_codecs.items()
                    },
                }, adapter_cache_path)
            peak_vram = _check_vram(limit_bytes, f"{mk}_train_eval_{split_mode}")
        finally:
            del model, processor
            gc.collect()
            torch.cuda.empty_cache()

    for name, recs in arm_records.items():
        arm_summaries[name] = _summarize_arm_records(recs, entries_by_id, diff_medians)
        pmap = _parent_scores_from_records(recs)
        pmap_strict = _parent_scores_from_records(recs, strict_valid=True)
        arm_summaries[name]["parent_mean_accuracy"] = sum(v["mean_score"] for v in pmap.values()) / len(pmap)
        arm_summaries[name]["strict_valid_parent_mean_accuracy"] = sum(v["mean_score"] for v in pmap_strict.values()) / len(pmap_strict)

    if split_mode == "dev":
        dev_selection = {
            "protocol": "v5_dev_selection_v1",
            "gate_verdict_allowed": False,
            "model_key": mk,
            "manifest_sha256": manifest_sha,
            "tail_extraction_mode": TAIL_EXTRACTION_MODE,
            "tail_token_ids": expected_tail_token_ids,
            "best_1layer_key": best_1layer_key,
            "layer_dev_accuracies": layer_dev_accs,
            "best_decoder_arm": best_dec_arm,
            "best_ja_arm": best_ja_arm,
            "arm_summaries_dev": arm_summaries,
            "train_metas": train_metas,
            "quant_stats": quant_stats,
            "peak_reserved_bytes": peak_vram,
            "limit_bytes": limit_bytes,
        }
        _write_json_lf(args.out_dir / "dev_selection.json", dev_selection)
        return dev_selection

    # v5_eval final report + parent CSV + examples + message stats.
    parent_by_arm = {name: _parent_scores_from_records(recs) for name, recs in arm_records.items()}
    pids = sorted(parent_by_arm["none_text"])
    strata = [parent_by_arm["none_text"][p]["stratum"] for p in pids]
    best_dec_swap = best_dec_arm.replace("_linear", "_swapped")
    best_ja_embed = _compute_best_ja_embed_arm(dev_sel)
    diffs = {
        "best_decoder_minus_none": [parent_by_arm[best_dec_arm][p]["mean_score"] - parent_by_arm["none_text"][p]["mean_score"] for p in pids],
        "best_decoder_minus_swapped": [parent_by_arm[best_dec_arm][p]["mean_score"] - parent_by_arm[best_dec_swap][p]["mean_score"] for p in pids],
        "best_decoder_minus_best_ja": [parent_by_arm[best_dec_arm][p]["mean_score"] - parent_by_arm[best_ja_arm][p]["mean_score"] for p in pids],
        "best_decoder_minus_vision_merger_linear": [parent_by_arm[best_dec_arm][p]["mean_score"] - parent_by_arm["vision_merger_4x4_linear"][p]["mean_score"] for p in pids],
        "best_decoder_minus_best_ja_embed_linear": [parent_by_arm[best_dec_arm][p]["mean_score"] - parent_by_arm[best_ja_embed][p]["mean_score"] for p in pids],
        "free_ja_8192_minus_32": [parent_by_arm["free_ja_8192"][p]["mean_score"] - parent_by_arm["free_ja_32"][p]["mean_score"] for p in pids],
        "quant_32_minus_free_ja_bytes_520": [parent_by_arm["quant_32_linear"][p]["mean_score"] - parent_by_arm["free_ja_bytes_520"][p]["mean_score"] for p in pids],
        "quant_128_minus_free_ja_bytes_2056": [parent_by_arm["quant_128_linear"][p]["mean_score"] - parent_by_arm["free_ja_bytes_2056"][p]["mean_score"] for p in pids],
        "quant_32_minus_structured_ja_bytes_520": [parent_by_arm["quant_32_linear"][p]["mean_score"] - parent_by_arm["structured_ja_bytes_520"][p]["mean_score"] for p in pids],
        "quant_128_minus_structured_ja_bytes_2056": [parent_by_arm["quant_128_linear"][p]["mean_score"] - parent_by_arm["structured_ja_bytes_2056"][p]["mean_score"] for p in pids],
    }
    boot = stratified_paired_bootstrap_bonferroni(
        diffs, strata,
        primary_keys=("best_decoder_minus_none", "best_decoder_minus_swapped", "best_decoder_minus_best_ja"),
        draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED, m_bonferroni=3,
    )
    parent_strict_by_arm = {name: _parent_scores_from_records(recs, strict_valid=True) for name, recs in arm_records.items()}
    diffs_strict = {
        "best_decoder_minus_none": [parent_strict_by_arm[best_dec_arm][p]["mean_score"] - parent_strict_by_arm["none_text"][p]["mean_score"] for p in pids],
        "best_decoder_minus_swapped": [parent_strict_by_arm[best_dec_arm][p]["mean_score"] - parent_strict_by_arm[best_dec_swap][p]["mean_score"] for p in pids],
        "best_decoder_minus_best_ja": [parent_strict_by_arm[best_dec_arm][p]["mean_score"] - parent_strict_by_arm[best_ja_arm][p]["mean_score"] for p in pids],
        "best_decoder_minus_vision_merger_linear": [parent_strict_by_arm[best_dec_arm][p]["mean_score"] - parent_strict_by_arm["vision_merger_4x4_linear"][p]["mean_score"] for p in pids],
        "best_decoder_minus_best_ja_embed_linear": [parent_strict_by_arm[best_dec_arm][p]["mean_score"] - parent_strict_by_arm[best_ja_embed][p]["mean_score"] for p in pids],
        "free_ja_8192_minus_32": [parent_strict_by_arm["free_ja_8192"][p]["mean_score"] - parent_strict_by_arm["free_ja_32"][p]["mean_score"] for p in pids],
        "quant_32_minus_free_ja_bytes_520": [parent_strict_by_arm["quant_32_linear"][p]["mean_score"] - parent_strict_by_arm["free_ja_bytes_520"][p]["mean_score"] for p in pids],
        "quant_128_minus_free_ja_bytes_2056": [parent_strict_by_arm["quant_128_linear"][p]["mean_score"] - parent_strict_by_arm["free_ja_bytes_2056"][p]["mean_score"] for p in pids],
        "quant_32_minus_structured_ja_bytes_520": [parent_strict_by_arm["quant_32_linear"][p]["mean_score"] - parent_strict_by_arm["structured_ja_bytes_520"][p]["mean_score"] for p in pids],
        "quant_128_minus_structured_ja_bytes_2056": [parent_strict_by_arm["quant_128_linear"][p]["mean_score"] - parent_strict_by_arm["structured_ja_bytes_2056"][p]["mean_score"] for p in pids],
    }
    strict_boot = stratified_paired_bootstrap_bonferroni(
        diffs_strict, strata,
        primary_keys=("best_decoder_minus_none", "best_decoder_minus_swapped", "best_decoder_minus_best_ja"),
        draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED, m_bonferroni=3,
    )
    csv_rows = []
    arm_names = sorted(parent_by_arm)
    for pid in pids:
        row = {"parent_id": pid, "stratum": parent_by_arm["none_text"][pid]["stratum"]}
        for aname in arm_names:
            row[aname] = repr(float(parent_by_arm[aname][pid]["mean_score"]))
        csv_rows.append(row)
    csv_path = args.out_dir / "v5_eval_parents.csv"
    csv_sha = _write_csv_lf(csv_path, ["parent_id", "stratum", *arm_names], csv_rows)

    examples = []
    for e in target_entries[:4]:
        cid = e["child_id"]
        examples.append({
            "child_id": cid,
            "parent_id": e["parent_id"],
            "stratum": e["stratum"],
            "oracles_argmax": {f: e["oracles"][f]["argmax"] for f in FEATURES},
            "free_ja_256": ja_arms["free_ja_256"][cid]["text"],
            "structured_ja_256": ja_arms["structured_ja_256"][cid]["text"],
            "best_decoder_scores": {r["feature"]: r["score"] for r in arm_records[best_dec_arm] if r["child_id"] == cid},
            "best_ja_scores": {r["feature"]: r["score"] for r in arm_records[best_ja_arm] if r["child_id"] == cid},
        })
    _write_json_lf(args.out_dir / "v5_message_stats.json", {"protocol": "v5_message_stats_v1", "gate_verdict_allowed": False, "message_stats": msg_stats, "fact_audits": fact_audits})
    _write_json_lf(args.out_dir / "v5_examples.json", {"protocol": "v5_examples_v1", "gate_verdict_allowed": False, "examples": examples})

    summary = {
        "protocol": "v5_study_v1",
        "gate_verdict_allowed": False,
        "gate_policy_note": "All PR #4 V5 artifacts keep gate_verdict_allowed=false; formal gate verdicts require owner review of the frozen preregistration and measured intervals.",
        "model_key": mk,
        "repo": snap["repo"],
        "revision": snap["revision"],
        "model_sha256": snap["sha256"],
        "manifest_sha256": manifest_sha,
        "prereg_path": Path(args.prereg_path).as_posix(),
        "prereg_sha256": prereg_sha,
        "tail_extraction_mode": TAIL_EXTRACTION_MODE,
        "tail_token_ids": expected_tail_token_ids,
        "best_1layer_key": best_1layer_key,
        "best_decoder_arm": best_dec_arm,
        "best_decoder_swapped_arm": best_dec_swap,
        "best_ja_arm": best_ja_arm,
        "best_ja_embed_arm": best_ja_embed,
        "parents_csv": csv_path.name,
        "parents_csv_sha256": csv_sha,
        "quant_stats": quant_stats,
        "train_metas": train_metas,
        "arms": arm_summaries,
        "bootstrap": boot,
        "strict_valid_bootstrap": strict_boot,
        "peak_reserved_bytes": peak_vram,
        "limit_bytes": limit_bytes,
    }
    _write_json_lf(args.out_dir / "v5_summary.json", summary)
    return summary


def verify_v5_summary(
    summary_path: Path,
    *,
    manifest_path: Path | None = None,
    models_json_path: Path | None = None,
) -> dict[str, Any]:
    """Deterministically verify v5_summary.json, parent CSV, byte counts, and bootstrap CIs on CPU."""
    raw = summary_path.read_bytes()
    if b"\r" in raw:
        raise ValueError("CR byte found in v5_summary.json")
    meta = json.loads(raw.decode("utf-8"))
    if meta.get("protocol") != "v5_study_v1" or meta.get("gate_verdict_allowed") is not False:
        raise ValueError("Expected v5_study_v1 summary with gate_verdict_allowed=false")
    peak_v = meta.get("peak_reserved_bytes")
    limit_v = meta.get("limit_bytes")
    if type(peak_v) is not int or type(limit_v) is not int or not (0 < peak_v <= limit_v):
        raise ValueError("peak_reserved_bytes or limit_bytes invalid or out of bounds")
    for k_dim, exp_bytes in EXPECTED_QUANT_PACKET_BYTES.items():
        q_name = f"quant_{k_dim}_linear"
        qs = meta.get("quant_stats", {}).get(q_name)
        if not isinstance(qs, dict) or qs.get("packet_bytes") != exp_bytes or qs.get("wire_bits") != EXPECTED_QUANT_WIRE_BITS[k_dim]:
            raise ValueError(f"Invalid quantization accounting for {q_name}: {qs!r}")
    if models_json_path is None:
        models_json_path = Path(__file__).with_name("models.json")
    catalog = json.loads(models_json_path.read_text(encoding="utf-8"))
    mk = meta.get("model_key")
    if mk not in catalog or meta.get("model_sha256") != catalog[mk]["sha256"]:
        raise ValueError("model_sha256 mismatch against models.json")
    expected_eval_meta: dict[str, str] | None = None
    if manifest_path is not None:
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Manifest file not found: {manifest_path}")
        _, m_entries, m_sha = load_manifest(manifest_path)
        if meta.get("manifest_sha256") != m_sha:
            raise ValueError("manifest_sha256 mismatch")
        expected_eval_meta = {}
        for e in m_entries:
            if e["split"] != "v5_eval":
                continue
            pid = e["parent_id"]
            st = str(e["stratum"])
            if pid in expected_eval_meta and expected_eval_meta[pid] != st:
                raise ValueError(f"Conflicting stratum for parent_id {pid!r} in manifest v5_eval")
            expected_eval_meta[pid] = st
    prereg_p = meta.get("prereg_path")
    if not isinstance(prereg_p, str) or not prereg_p.strip():
        raise ValueError(f"Non-empty prereg_path is required in v5_summary.json, got {prereg_p!r}")
    prereg_file = Path(prereg_p)
    if not prereg_file.is_file():
        raise ValueError(f"Recorded prereg_path missing on disk: {prereg_p!r}")
    if meta.get("prereg_sha256") != _sha256_file(prereg_file):
        raise ValueError("prereg_sha256 mismatch")
    prereg_text = prereg_file.read_text(encoding="utf-8")

    dev_sel_path = summary_path.parent / "dev_selection.json"
    if not dev_sel_path.is_file():
        raise ValueError(f"Missing dev_selection.json alongside summary: {dev_sel_path}")
    dev_sel_raw = dev_sel_path.read_bytes()
    if b"\r" in dev_sel_raw:
        raise ValueError("CR byte found in dev_selection.json")
    dev_sel_sha = _sha256_bytes(dev_sel_raw)
    dev_sel = json.loads(dev_sel_raw.decode("utf-8"))
    if dev_sel.get("manifest_sha256") != meta.get("manifest_sha256"):
        raise ValueError("dev_selection.json manifest_sha256 mismatch against v5_summary.json")
    if dev_sel.get("model_key") != mk:
        raise ValueError(f"dev_selection.json model_key mismatch: {dev_sel.get('model_key')!r} vs {mk!r}")
    if dev_sel_sha not in prereg_text:
        raise ValueError(f"dev_selection.json SHA-256 ({dev_sel_sha}) not recorded in preregistration markdown")

    exp_best_1layer = dev_sel.get("best_1layer_key")
    exp_best_dec = dev_sel.get("best_decoder_arm")
    if not isinstance(exp_best_1layer, str) or not exp_best_1layer:
        raise ValueError("Invalid best_1layer_key in dev_selection.json")
    if not isinstance(exp_best_dec, str) or "_linear" not in exp_best_dec:
        raise ValueError("Invalid best_decoder_arm in dev_selection.json")
    exp_best_swap = exp_best_dec.replace("_linear", "_swapped")
    exp_best_ja = dev_sel.get("best_ja_arm")
    if not isinstance(exp_best_ja, str) or not exp_best_ja:
        raise ValueError("Invalid best_ja_arm in dev_selection.json")
    exp_best_ja_emb = _compute_best_ja_embed_arm(dev_sel)
    for field, exp_val in (
        ("best_1layer_key", exp_best_1layer),
        ("best_decoder_arm", exp_best_dec),
        ("best_decoder_swapped_arm", exp_best_swap),
        ("best_ja_arm", exp_best_ja),
        ("best_ja_embed_arm", exp_best_ja_emb),
    ):
        if meta.get(field) != exp_val:
            raise ValueError(f"{field} mismatch against dev_selection.json: {meta.get(field)!r} vs {exp_val!r}")
        if exp_val not in prereg_text:
            raise ValueError(f"{field} value {exp_val!r} not recorded in preregistration markdown")
    csv_name = meta.get("parents_csv")
    if not isinstance(csv_name, str) or Path(csv_name).name != csv_name:
        raise ValueError(f"Invalid parents_csv reference: {csv_name!r}")
    csv_path = summary_path.parent / csv_name
    csv_raw = csv_path.read_bytes()
    if b"\r" in csv_raw:
        raise ValueError("CR byte found in parents CSV")
    csv_sha = _sha256_bytes(csv_raw)
    if meta.get("parents_csv_sha256") != csv_sha:
        raise ValueError("parents_csv_sha256 mismatch")
    with csv_path.open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("Empty parents CSV")
    csv_pids = [r["parent_id"] for r in rows]
    if len(csv_pids) != len(set(csv_pids)):
        raise ValueError("Duplicate parent_id found in parents CSV")
    if expected_eval_meta is not None:
        if set(csv_pids) != set(expected_eval_meta):
            raise ValueError(
                f"Parents CSV parent_id set mismatch against manifest v5_eval: "
                f"missing={sorted(set(expected_eval_meta) - set(csv_pids))[:5]!r}, "
                f"extra={sorted(set(csv_pids) - set(expected_eval_meta))[:5]!r}"
            )
        for r in rows:
            pid = r["parent_id"]
            if str(r["stratum"]) != expected_eval_meta[pid]:
                raise ValueError(
                    f"Parents CSV stratum mismatch for {pid!r}: got {r['stratum']!r}, expected {expected_eval_meta[pid]!r}"
                )
    strata = [r["stratum"] for r in rows]
    best_dec = meta["best_decoder_arm"]
    best_swap = meta["best_decoder_swapped_arm"]
    best_ja = meta["best_ja_arm"]
    best_ja_emb = meta["best_ja_embed_arm"]
    col = lambda name: [float(r[name]) for r in rows]
    diffs = {
        "best_decoder_minus_none": [a - b for a, b in zip(col(best_dec), col("none_text"))],
        "best_decoder_minus_swapped": [a - b for a, b in zip(col(best_dec), col(best_swap))],
        "best_decoder_minus_best_ja": [a - b for a, b in zip(col(best_dec), col(best_ja))],
        "best_decoder_minus_vision_merger_linear": [a - b for a, b in zip(col(best_dec), col("vision_merger_4x4_linear"))],
        "best_decoder_minus_best_ja_embed_linear": [a - b for a, b in zip(col(best_dec), col(best_ja_emb))],
        "free_ja_8192_minus_32": [a - b for a, b in zip(col("free_ja_8192"), col("free_ja_32"))],
        "quant_32_minus_free_ja_bytes_520": [a - b for a, b in zip(col("quant_32_linear"), col("free_ja_bytes_520"))],
        "quant_128_minus_free_ja_bytes_2056": [a - b for a, b in zip(col("quant_128_linear"), col("free_ja_bytes_2056"))],
        "quant_32_minus_structured_ja_bytes_520": [a - b for a, b in zip(col("quant_32_linear"), col("structured_ja_bytes_520"))],
        "quant_128_minus_structured_ja_bytes_2056": [a - b for a, b in zip(col("quant_128_linear"), col("structured_ja_bytes_2056"))],
    }
    recomp = stratified_paired_bootstrap_bonferroni(
        diffs, strata,
        primary_keys=("best_decoder_minus_none", "best_decoder_minus_swapped", "best_decoder_minus_best_ja"),
        draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED, m_bonferroni=3,
    )
    saved_boot = meta.get("bootstrap")
    if saved_boot != recomp:
        raise ValueError("Recomputed bootstrap CIs differ from saved v5_summary.json")
    arms_meta = meta.get("arms")
    if isinstance(arms_meta, dict):
        for aname, ainfo in arms_meta.items():
            if not isinstance(ainfo, dict):
                continue
            if "parent_mean_accuracy" in ainfo:
                exp_mean = sum(col(aname)) / len(rows)
                if not math.isclose(float(ainfo["parent_mean_accuracy"]), exp_mean, rel_tol=0.0, abs_tol=1e-9):
                    raise ValueError(f"Arm parent_mean_accuracy mismatch for {aname!r}")
            if "strict_valid_accuracy" in ainfo:
                acc = float(ainfo["accuracy"])
                s_acc = float(ainfo["strict_valid_accuracy"])
                if not (0.0 <= s_acc <= acc + 1e-12):
                    raise ValueError(f"Invalid strict_valid_accuracy bounds for {aname!r}: {s_acc} vs {acc}")
                if math.isclose(float(ainfo["full_vocab_top1_is_valid_rate"]), 1.0, rel_tol=0.0, abs_tol=0.0):
                    if not math.isclose(s_acc, acc, rel_tol=0.0, abs_tol=1e-12):
                        raise ValueError(f"strict_valid_accuracy != accuracy for 100%-valid arm {aname!r}")
            if "strict_valid_parent_mean_accuracy" in ainfo:
                p_acc = float(ainfo["parent_mean_accuracy"])
                sp_acc = float(ainfo["strict_valid_parent_mean_accuracy"])
                if not (0.0 <= sp_acc <= p_acc + 1e-12):
                    raise ValueError(f"Invalid strict_valid_parent_mean_accuracy bounds for {aname!r}: {sp_acc} vs {p_acc}")
                if math.isclose(float(ainfo["full_vocab_top1_is_valid_rate"]), 1.0, rel_tol=0.0, abs_tol=0.0):
                    if not math.isclose(sp_acc, p_acc, rel_tol=0.0, abs_tol=1e-12):
                        raise ValueError(f"strict_valid_parent_mean_accuracy != parent_mean_accuracy for 100%-valid arm {aname!r}")
        if "strict_valid_bootstrap" not in meta:
            raise ValueError("Missing strict_valid_bootstrap in v5_summary.json")
    svb = meta.get("strict_valid_bootstrap")
    if svb is not None:
        if not isinstance(svb, dict):
            raise ValueError("Invalid strict_valid_bootstrap structure")
        for field in ("parents", "strata", "seed", "draws", "m_bonferroni"):
            if svb.get(field) != saved_boot.get(field):
                raise ValueError(f"strict_valid_bootstrap {field} mismatch against bootstrap")
        if set(svb.get("differences", {})) != set(saved_boot.get("differences", {})):
            raise ValueError("strict_valid_bootstrap difference keys mismatch against bootstrap")
        primary_arms = (best_dec, "none_text", best_swap, best_ja)
        if isinstance(arms_meta, dict) and all(
            a in arms_meta and math.isclose(float(arms_meta[a]["full_vocab_top1_is_valid_rate"]), 1.0, rel_tol=0.0, abs_tol=0.0)
            for a in primary_arms
        ):
            for pk in ("best_decoder_minus_none", "best_decoder_minus_swapped", "best_decoder_minus_best_ja"):
                if svb["differences"][pk] != saved_boot["differences"][pk]:
                    raise ValueError(f"strict_valid_bootstrap primary contrast mismatch for {pk!r}")
    return {
        "verified": True,
        "protocol": "v5_study_v1",
        "gate_verdict_allowed": False,
        "parents": len(rows),
        "parents_csv_sha256": csv_sha,
        "has_crlf": False,
    }


def recompute_cached_eval_summaries(
    *,
    model_key: str,
    manifest_path: Path,
    cache_dir: Path,
    out_dir: Path,
    model_dir: Path | None = None,
) -> dict[str, Any]:
    """Recompute v5_summary.json and v5_message_stats.json purely on CPU from cached v5_eval outputs."""
    import torch
    from transformers import AutoTokenizer

    _, entries, manifest_sha = load_manifest(manifest_path)
    by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e in entries:
        by_split[e["split"]].append(e)
    dev_entries = sorted(by_split["dev"], key=lambda x: x["child_id"])
    eval_entries = sorted(by_split["v5_eval"], key=lambda x: x["child_id"])
    entries_by_id = {e["child_id"]: e for e in entries}
    diff_medians = _feature_difficulty_medians(dev_entries)

    catalog = json.loads(Path(__file__).with_name("models.json").read_text(encoding="utf-8"))
    if model_key not in catalog:
        raise ValueError(f"Unknown model_key: {model_key!r}")
    expected_rev = catalog[model_key]["revision"]
    expected_model_sha = catalog[model_key]["sha256"]
    resolved_model_dir = Path(model_dir) if model_dir is not None else DEFAULT_MODEL_DIRS[model_key]

    summary_path = out_dir / "v5_summary.json"
    old_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if old_summary.get("manifest_sha256") != manifest_sha or old_summary.get("model_key") != model_key:
        raise ValueError("Existing v5_summary.json metadata mismatch")
    if old_summary.get("model_sha256") != expected_model_sha:
        raise ValueError("Existing v5_summary.json model_sha256 mismatch against models.json")
    csv_path = out_dir / old_summary["parents_csv"]
    csv_sha = _sha256_file(csv_path)
    if csv_sha != old_summary["parents_csv_sha256"]:
        raise ValueError(f"v5_eval_parents.csv SHA-256 mismatch: {csv_sha} vs {old_summary['parents_csv_sha256']}")

    gen_path = cache_dir / model_key / "generations" / "messages.jsonl"
    raw_gens = {
        json.loads(ln)["child_id"]: json.loads(ln)
        for ln in gen_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    }
    for e in eval_entries:
        if e["child_id"] not in raw_gens:
            raise KeyError(f"Missing cached generation for {e['child_id']}")
        _validate_gen_row_meta(
            raw_gens[e["child_id"]], e, model_key, expected_rev,
            label="messages.jsonl", allow_legacy_missing=True,
        )

    tok = AutoTokenizer.from_pretrained(resolved_model_dir, local_files_only=True, trust_remote_code=False)
    ckpt_dir = cache_dir / model_key / "arm_ckpts_v5_eval"

    def _check_legacy_ckpt_meta(meta_obj: Mapping[str, Any], label: str) -> None:
        if (meta_obj.get("manifest_sha256") != manifest_sha
                or meta_obj.get("model_key") != model_key
                or meta_obj.get("split_mode") != "v5_eval"
                or meta_obj.get("gen_format_version") != GEN_FORMAT_VERSION):
            raise ValueError(f"Checkpoint metadata mismatch in {label}: {meta_obj!r}")
        if "model_sha256" in meta_obj and meta_obj["model_sha256"] != expected_model_sha:
            raise ValueError(f"Checkpoint model_sha256 mismatch in {label}")
        if "prereg_sha256" in meta_obj and meta_obj["prereg_sha256"] != old_summary.get("prereg_sha256"):
            raise ValueError(f"Checkpoint prereg_sha256 mismatch in {label}")

    arm_records: dict[str, list[dict[str, Any]]] = {}
    for label in ("vision_merger_4x4", "decoder_1layer_4x4", "decoder_4layer_2x2", "post_image_tail_4x4"):
        obj = torch.load(ckpt_dir / f"s2_{label}.pt", map_location="cpu", weights_only=True)
        _check_legacy_ckpt_meta(obj["ckpt_meta"], f"s2_{label}.pt")
        arm_records[f"{label}_raw"] = obj["raw"]
        arm_records[f"{label}_linear"] = obj["linear"]
        arm_records[f"{label}_swapped"] = obj["swapped"]
    obj_zn = torch.load(ckpt_dir / "s2_zero_none.pt", map_location="cpu", weights_only=True)
    _check_legacy_ckpt_meta(obj_zn["ckpt_meta"], "s2_zero_none.pt")
    arm_records["zero_slots"] = obj_zn["zero_slots"]
    arm_records["none_text"] = obj_zn["none_text"]

    ja_arms: dict[str, dict[str, dict[str, Any]]] = {}
    for stem in ("free_ja", "structured_ja"):
        for lim in TOKEN_LIMITS:
            name = f"{stem}_{lim}"
            ja_arms[name] = {
                e["child_id"]: _message_variant(tok, raw_gens[e["child_id"]][stem], token_limit=lim)
                for e in eval_entries
            }
        for b_lim in BYTE_BUDGETS:
            name = f"{stem}_bytes_{b_lim}"
            ja_arms[name] = {
                e["child_id"]: _message_variant(tok, raw_gens[e["child_id"]][stem], byte_limit=b_lim)
                for e in eval_entries
            }
    for r_name in ("free_ja_regen_32", "free_ja_regen_256"):
        lim = 32 if r_name.endswith("32") else 256
        ja_arms[r_name] = {
            e["child_id"]: _message_variant(tok, raw_gens[e["child_id"]][r_name], token_limit=lim)
            for e in eval_entries
        }

    msg_stats: dict[str, dict[str, Any]] = {}
    fact_audits: dict[str, dict[str, Any]] = {}
    for name, m_map in ja_arms.items():
        obj_j = json.loads((ckpt_dir / f"s3_{name}.json").read_text(encoding="utf-8"))
        _check_legacy_ckpt_meta(obj_j["ckpt_meta"], f"s3_{name}.json")
        arm_records[name] = obj_j["records"]
        audits = [audit_japanese_text_facts(m_map[e["child_id"]]["text"], e["oracles"]) for e in eval_entries]
        winner_sum = summarize_winner_recovery_with_receiver(eval_entries, m_map, arm_records[name])
        first_v = next(iter(m_map.values()))
        stop_counts_j = dict(sorted(Counter(v["sender_stop_reason"] for v in m_map.values()).items()))
        msg_stats[name] = {
            "count": len(m_map),
            "token_limit": first_v["token_limit"],
            "byte_limit": first_v["byte_limit"],
            "mean_sent_tokens": sum(v["sent_tokens"] for v in m_map.values()) / len(m_map),
            "mean_sender_generated_token_ids_len": sum(v["sender_generated_token_ids_len"] for v in m_map.values()) / len(m_map),
            "sender_ended_with_eos_rate": sum(v["sender_ended_with_eos"] for v in m_map.values()) / len(m_map),
            "sender_stop_reason_counts": stop_counts_j,
            "mean_utf8_bytes": sum(v["utf8_bytes"] for v in m_map.values()) / len(m_map),
            "mean_sent_utf8_bytes": sum(v["sent_utf8_bytes"] for v in m_map.values()) / len(m_map),
            "mean_wire_bits": sum(v["wire_bits"] for v in m_map.values()) / len(m_map),
            "max_utf8_bytes": max(v["utf8_bytes"] for v in m_map.values()),
            "hit_generation_limit_rate": sum(bool(v.get("hit_generation_limit", v.get("sender_stop_reason") == "max_new_tokens")) for v in m_map.values()) / len(m_map),
            "sender_body_stripped_rate": sum(bool(v.get("sender_body_stripped", False)) for v in m_map.values()) / len(m_map),
            "wire_bytes_truncated_rate": sum(bool(v.get("wire_bytes_truncated", False)) for v in m_map.values()) / len(m_map),
            "truncated_rate": sum(v["receiver_truncated"] for v in m_map.values()) / len(m_map),
            "body_truncated_for_delivery_rate": sum(v["body_truncated_for_delivery"] for v in m_map.values()) / len(m_map),
            "mean_receiver_body_tokens": sum(v["receiver_body_tokens"] for v in m_map.values()) / len(m_map),
            "receiver_total_input_tokens_mean": _compute_receiver_total_input_tokens_mean(tok, m_map, eval_entries),
            "eos_stop_rate": sum(v["stop_reason"] == "eos" for v in m_map.values()) / len(m_map),
            "limit_stop_rate": sum(v["stop_reason"] in ("max_new_tokens", "byte_limit") for v in m_map.values()) / len(m_map),
            "mean_sender_forward_calls": sum(v["sender_forward_calls"] for v in m_map.values()) / len(m_map),
        }
        fact_audits[name] = {
            "reader": "automated_rule_reader_not_human",
            "mean_extracted_claims": sum(a["extracted_claims"] for a in audits) / len(audits),
            "mean_fact_recovery_rate": sum(a["fact_recovery_rate"] for a in audits) / len(audits),
            "claim_accuracy": (
                sum(a["claim_correct"] for a in audits) / max(1, sum(a["extracted_claims"] for a in audits))
            ),
            "unparseable_rate": sum(a["unparseable"] for a in audits) / len(audits),
            "winner_recovery": winner_sum,
        }

    for stem in ("free_ja", "structured_ja"):
        ctrl_name = f"{stem}_256_embed_linear"
        obj_e = torch.load(ckpt_dir / f"s4_{ctrl_name}.pt", map_location="cpu", weights_only=True)
        _check_legacy_ckpt_meta(obj_e["ckpt_meta"], f"s4_{ctrl_name}.pt")
        arm_records[ctrl_name] = obj_e["records"]
    for k_dim in QUANT_DIMS:
        q_name = f"quant_{k_dim}_linear"
        obj_q = torch.load(ckpt_dir / f"s6_{q_name}.pt", map_location="cpu", weights_only=True)
        _check_legacy_ckpt_meta(obj_q["ckpt_meta"], f"s6_{q_name}.pt")
        arm_records[q_name] = obj_q["records"]

    arm_summaries: dict[str, dict[str, Any]] = {}
    for name, recs in arm_records.items():
        s = _summarize_arm_records(recs, entries_by_id, diff_medians)
        pmap = _parent_scores_from_records(recs)
        pmap_strict = _parent_scores_from_records(recs, strict_valid=True)
        s["parent_mean_accuracy"] = sum(v["mean_score"] for v in pmap.values()) / len(pmap)
        s["strict_valid_parent_mean_accuracy"] = sum(v["mean_score"] for v in pmap_strict.values()) / len(pmap_strict)
        arm_summaries[name] = s

    if set(arm_summaries) != set(old_summary["arms"]):
        raise ValueError("Arm set mismatch between cached checkpoints and existing v5_summary.json")
    for aname, s in arm_summaries.items():
        old_a = old_summary["arms"][aname]
        if not math.isclose(float(s["accuracy"]), float(old_a["accuracy"]), rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(f"accuracy changed during CPU recompute for {aname!r}")
        if not math.isclose(float(s["parent_mean_accuracy"]), float(old_a["parent_mean_accuracy"]), rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(f"parent_mean_accuracy changed during CPU recompute for {aname!r}")

    parent_by_arm = {name: _parent_scores_from_records(recs) for name, recs in arm_records.items()}
    parent_strict_by_arm = {name: _parent_scores_from_records(recs, strict_valid=True) for name, recs in arm_records.items()}
    pids = sorted(parent_by_arm["none_text"])
    strata = [parent_by_arm["none_text"][p]["stratum"] for p in pids]
    best_dec = old_summary["best_decoder_arm"]
    best_swap = old_summary["best_decoder_swapped_arm"]
    best_ja = old_summary["best_ja_arm"]
    best_ja_emb = old_summary["best_ja_embed_arm"]

    def _mk_diffs(p_map):
        return {
            "best_decoder_minus_none": [p_map[best_dec][p]["mean_score"] - p_map["none_text"][p]["mean_score"] for p in pids],
            "best_decoder_minus_swapped": [p_map[best_dec][p]["mean_score"] - p_map[best_swap][p]["mean_score"] for p in pids],
            "best_decoder_minus_best_ja": [p_map[best_dec][p]["mean_score"] - p_map[best_ja][p]["mean_score"] for p in pids],
            "best_decoder_minus_vision_merger_linear": [p_map[best_dec][p]["mean_score"] - p_map["vision_merger_4x4_linear"][p]["mean_score"] for p in pids],
            "best_decoder_minus_best_ja_embed_linear": [p_map[best_dec][p]["mean_score"] - p_map[best_ja_emb][p]["mean_score"] for p in pids],
            "free_ja_8192_minus_32": [p_map["free_ja_8192"][p]["mean_score"] - p_map["free_ja_32"][p]["mean_score"] for p in pids],
            "quant_32_minus_free_ja_bytes_520": [p_map["quant_32_linear"][p]["mean_score"] - p_map["free_ja_bytes_520"][p]["mean_score"] for p in pids],
            "quant_128_minus_free_ja_bytes_2056": [p_map["quant_128_linear"][p]["mean_score"] - p_map["free_ja_bytes_2056"][p]["mean_score"] for p in pids],
            "quant_32_minus_structured_ja_bytes_520": [p_map["quant_32_linear"][p]["mean_score"] - p_map["structured_ja_bytes_520"][p]["mean_score"] for p in pids],
            "quant_128_minus_structured_ja_bytes_2056": [p_map["quant_128_linear"][p]["mean_score"] - p_map["structured_ja_bytes_2056"][p]["mean_score"] for p in pids],
        }

    boot = stratified_paired_bootstrap_bonferroni(
        _mk_diffs(parent_by_arm), strata,
        primary_keys=("best_decoder_minus_none", "best_decoder_minus_swapped", "best_decoder_minus_best_ja"),
        draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED, m_bonferroni=3,
    )
    if boot != old_summary["bootstrap"]:
        raise ValueError("Recomputed bootstrap differs from existing v5_summary.json")
    strict_boot = stratified_paired_bootstrap_bonferroni(
        _mk_diffs(parent_strict_by_arm), strata,
        primary_keys=("best_decoder_minus_none", "best_decoder_minus_swapped", "best_decoder_minus_best_ja"),
        draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED, m_bonferroni=3,
    )

    new_summary = dict(old_summary)
    new_summary["arms"] = arm_summaries
    new_summary["bootstrap"] = boot
    new_summary["strict_valid_bootstrap"] = strict_boot
    msg_doc = {
        "protocol": "v5_message_stats_v1",
        "gate_verdict_allowed": False,
        "message_stats": msg_stats,
        "fact_audits": fact_audits,
    }
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_root = Path(tmp_dir)
        shutil.copy2(csv_path, tmp_root / csv_path.name)
        shutil.copy2(out_dir / "dev_selection.json", tmp_root / "dev_selection.json")
        tmp_summary = tmp_root / "v5_summary.json"
        _write_json_lf(tmp_summary, new_summary)
        verified = verify_v5_summary(tmp_summary, manifest_path=manifest_path)
    msg_sha = _write_json_lf(out_dir / "v5_message_stats.json", msg_doc)
    sum_sha = _write_json_lf(summary_path, new_summary)
    return {
        "recomputed": True,
        "parents_csv_sha256": csv_sha,
        "v5_summary_sha256": sum_sha,
        "v5_message_stats_sha256": msg_sha,
        "verified": verified["verified"],
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--stage", choices=("start-check", "extract-and-generate", "train-and-eval", "recompute-eval-summary"))
    mode.add_argument("--verify", type=pf._non_empty_path)
    parser.add_argument("--manifest", type=pf._non_empty_path, default=DEFAULT_MANIFEST)
    parser.add_argument("--image-dir", type=pf._non_empty_path, default=DEFAULT_IMAGE_DIR)
    parser.add_argument("--out-dir", type=pf._non_empty_path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--cache-dir", type=pf._non_empty_path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--models", nargs="+", choices=("2b", "4b"), default=["2b", "4b"])
    parser.add_argument("--model-key", choices=("2b", "4b"), default="4b")
    parser.add_argument("--model-dir", type=pf._non_empty_path, default=None)
    parser.add_argument("--splits", nargs="+", choices=SPLITS, default=None)
    parser.add_argument("--split", choices=("dev", "v5_eval"), default="dev")
    parser.add_argument("--prereg-path", type=pf._non_empty_path, default=None)
    args = parser.parse_args(argv)
    if args.verify is not None:
        res = verify_v5_summary(args.verify, manifest_path=args.manifest)
    elif args.stage == "start-check":
        res = _run_start_check(args)
    elif args.stage == "extract-and-generate":
        res = _run_extract_and_generate(args)
    elif args.stage == "recompute-eval-summary":
        res = recompute_cached_eval_summaries(
            model_key=args.model_key,
            manifest_path=args.manifest,
            cache_dir=args.cache_dir,
            out_dir=args.out_dir,
            model_dir=args.model_dir,
        )
    else:
        res = _run_train_and_eval(args)
    print(json.dumps(res, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
