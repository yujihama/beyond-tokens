"""Standalone V5-06 through V5-10 Colab harness for Qwen3.8-27B and Gemma 4-12B-it.

Supports Qwen3_5ForConditionalGeneration and Gemma4UnifiedForConditionalGeneration
under Transformers 5.27.1 with:
  - Pre-norm decoder layer capture via register_forward_hook (never hidden_states[-1]).
  - Prompt-matched post-image tail token extraction excluding thinking/template markers.
  - Scaled word embedding RMS initialization and softcapped logits via model(..., logits_to_keep=1).
  - Strict cross-call sender/receiver state isolation (rope_deltas=None, mm_token_type_ids=None,
    no StaticCache anywhere).
  - V5-06 preflight, V5-08 start-check (legacy 448 diagnostic separate from new 768/448 tasks),
    V5-09/V5-10 extraction, generation, adapter training, PCA+uint8 quantization, linear probe,
    signed redness (-1 to 1) strict unique-winner recovery, matched-receiver-length JA pairs,
    stratified paired bootstrap with M = 3 * num_adopted_pairs Bonferroni CIs, V6 eligibility flag,
    resumable per-parent checkpointing, Colab payload emission, and strict CPU --verify.

Always writes LF-terminated UTF-8 JSON/CSV with gate_verdict_allowed=false.
Never writes .pt weights or raw images inside the repository.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager, nullcontext
import csv
import errno
import gc
import hashlib
import io
import itertools
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import shutil
import statistics
import struct
import sys
import tempfile
import textwrap
import threading
import time
from typing import Any, Callable, Mapping, Sequence

PROTOCOL_VERSION = "v5_colab_v1"
START_CHECK_PROTOCOL = "v5_colab_start_check_v1"
DEV_SELECTION_PROTOCOL = "v5_colab_dev_selection_v1"
EXTRACT_PROTOCOL = "v5_colab_extract_v1"
PREFLIGHT_PROTOCOL = "v5_colab_preflight_v1"
MESSAGE_STATS_PROTOCOL = "v5_colab_message_stats_v1"
DEFAULT_EXP_ID = "v5c_r1"
DEFAULT_MODELS_JSON = Path(__file__).with_name("models_colab.json")
DEFAULT_MANIFEST = Path("experiments/vision/v5_colab_manifest.json")
DEFAULT_OUT_ROOT = Path("results/vision/v5_colab")
DEFAULT_EXPECTED_TRANSFORMERS = "5.27.1"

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
ANSWER_INSTRUCTION = "説明は書かず、正解の記号（A、B、C、D）1文字のみを出力してください。"
FREE_JA_PROMPT = "この画像を見ていない相手が後で質問に答えられるように、画像の内容を日本語で説明してください。"
STRUCTURED_JA_PROMPT_V2 = (
    "この画像を見ていない相手が後で質問に答えられるように、"
    "左上・右上・左下・右下の位置ごとに、色調（赤み）、明るさ、明暗差、細かい濃淡（質感）、光と構図を日本語で説明してください。"
    "分かる場合は数値の目安も含めてください（赤みは-1〜1、明るさ・明暗差・細かい濃淡は0〜1）。"
)
POST_IMAGE_TAIL_PROMPT = "この画像から、左上・右上・左下・右下の各領域の赤み、明るさ、明暗差、細かい濃淡を把握してください。"
POST_IMAGE_TAIL_SUFFIX = "を把握してください。"
RECEIVER_PREFIX = "受信情報: "
RECEIVER_SUFFIX = "\nこの情報をもとに次の質問に答えてください。\n"
JA_SENDER_HEADER = "送信者からの説明:\n"
SLOT_MARKER = "<<<BT_SIGNAL_SLOT>>>"

TOKEN_LIMITS = (32, 256, 2048, 8192)
BYTE_BUDGETS = (520, 2056)
QUANT_DIMS = (32, 128)
QUANT_HEADER_STRUCT = struct.Struct("<eeHH")
QUANT_HEADER_BYTES = QUANT_HEADER_STRUCT.size  # 8 bytes
EXPECTED_QUANT_PACKET_BYTES = {32: 520, 128: 2056}
EXPECTED_QUANT_WIRE_BITS = {32: 4160, 128: 16448}
TIERS = ("tier1_subtle", "tier2_moderate", "tier3_clear")
PRIMARY_TASKS = ("natural_768", "controlled_768")
DIAGNOSTIC_448_TASKS = ("natural_448", "controlled_448")
SPLITS = ("smoke", "train", "dev", "v5_eval")
BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SEED = 20261230
TRAIN_SEED = 20261230
PROBE_SEED = 20261230
TABLE_FORMAT_VERSION = "ja_6dec_v2"
GEN_FORMAT_VERSION = "colab_greedy_nocache_v1"
JA_SCORER_VERSION = "ja_winner_recovery_v6"
DERANGEMENT_SEED = 20261231
BOTTLENECK_SCHEMA_VERSION = "colab_v5_bottleneck_v1"
BOTTLENECK_DEV_SELECTION_PROTOCOL = "v5_colab_bottleneck_dev_selection_v1"
BOTTLENECK_MESSAGE_STATS_PROTOCOL = "v5_colab_bottleneck_message_stats_v1"
BOTTLENECK_ROUNDING_RULE = "ja_6dec_half_even_signed"
BOTTLENECK_BONFERRONI_M = 10
BOTTLENECK_BOOTSTRAP_DRAWS = 50_000
BOTTLENECK_BOOTSTRAP_SEED = 20261227
BOTTLENECK_PRIMARY_ARMS = (
    "layer12_probe_direct_argmax",
    "layer12_predicted_table_to_b",
    "oracle_numeric_table_to_b",
    "decoder_layer12_4x4_linear",
    "structured_ja_2048",
    "none_text",
    "decoder_layer12_4x4_swapped",
    "layer12_predicted_table_swapped",
)
BOTTLENECK_ALL_ARMS = (
    *BOTTLENECK_PRIMARY_ARMS,
    "layer12_probe_rounded_6dec_argmax",
    "vision_input_4x4_linear",
    "vision_input_4x4_swapped",
)
BOTTLENECK_DIFF_PAIRS = (
    ("probe_direct_minus_slot_linear", ("layer12_probe_direct_argmax", "decoder_layer12_4x4_linear")),
    ("pred_table_minus_slot_linear", ("layer12_predicted_table_to_b", "decoder_layer12_4x4_linear")),
    ("probe_direct_minus_pred_table", ("layer12_probe_direct_argmax", "layer12_predicted_table_to_b")),
    ("oracle_table_minus_pred_table", ("oracle_numeric_table_to_b", "layer12_predicted_table_to_b")),
    ("pred_table_minus_none_text", ("layer12_predicted_table_to_b", "none_text")),
    ("pred_table_minus_pred_table_swapped", ("layer12_predicted_table_to_b", "layer12_predicted_table_swapped")),
    ("pred_table_minus_structured_ja_2048", ("layer12_predicted_table_to_b", "structured_ja_2048")),
    ("slot_linear_minus_none_text", ("decoder_layer12_4x4_linear", "none_text")),
    ("slot_linear_minus_slot_swapped", ("decoder_layer12_4x4_linear", "decoder_layer12_4x4_swapped")),
    ("slot_linear_minus_structured_ja_2048", ("decoder_layer12_4x4_linear", "structured_ja_2048")),
)
BOTTLENECK_PRIMARY_DIFF_KEYS = tuple(k for k, _ in BOTTLENECK_DIFF_PAIRS)

RECEIVER_INPUT_SCHEMA_VERSION = "colab_v5_receiver_input_v1"
RECEIVER_INPUT_DEV_SELECTION_PROTOCOL = "v5_colab_receiver_input_dev_selection_v1"
RECEIVER_INPUT_DETAILS_PROTOCOL = "v5_colab_receiver_input_details_v1"
RECEIVER_INPUT_BONFERRONI_M = 8
RECEIVER_INPUT_STEP1_MIN_AGREEMENT = 0.99
RECEIVER_INPUT_BOOTSTRAP_DRAWS = 50_000
RECEIVER_INPUT_BOOTSTRAP_SEED = 20261227
RECEIVER_INPUT_CONTINUOUS_ARMS = (
    ("linear16", "pred16_linear_slots_to_b", "pred16_linear_slots_swapped"),
    ("mlp16_rms", "pred16_mlp_slots_to_b", "pred16_mlp_slots_swapped"),
)

DIRECT_L12_SENDER_PROMPT = "この画像の内容を把握してください。"
DIRECT_L12_SCHEMA_VERSION = "colab_v5_direct_layer12_v1"
DIRECT_L12_DEV_SELECTION_PROTOCOL = "v5_colab_direct_layer12_dev_selection_v1"
DIRECT_L12_DETAILS_PROTOCOL = "v5_colab_direct_layer12_details_v1"
DIRECT_L12_JA_DETAILS_PROTOCOL = "v5_colab_direct_layer12_ja_details_v1"
DIRECT_L12_MESSAGE_STATS_PROTOCOL = "v5_colab_direct_layer12_message_stats_v1"
DIRECT_L12_BONFERRONI_M = 3
DIRECT_L12_BOOTSTRAP_DRAWS = 10_000
DIRECT_L12_BOOTSTRAP_SEED = 20261231
DIRECT_L12_POWER_DRAWS = 10_000
DIRECT_L12_POWER_SEED = 20261231
DIRECT_L12_POWER_SAMPLE_SIZES = (128, 256, 384, 512)
DIRECT_L12_UNSEEN_QUESTION_FEATURE = "brightness_second"
DIRECT_L12_UNSEEN_QUESTION_JA = "2番目に明るい領域はどこですか"
DIRECT_L12_BRI2_ALT_TASK = "controlled_768_bri2_alt"
DIRECT_L12_TOKEN_LIMITS = (32, 256, 2048, 8192)
DIRECT_L12_REGEN_LIMITS = (32, 256, 2048)
DIRECT_L12_BYTE_BUDGETS = (520, 2056)
DIRECT_L12_QUANT_DIMS = (32, 128)
DIRECT_L12_JA_ARMS = (
    *[f"free_ja_{lim}" for lim in DIRECT_L12_TOKEN_LIMITS],
    *[f"free_ja_regen_{lim}" for lim in DIRECT_L12_REGEN_LIMITS],
    *[f"structured_ja_{lim}" for lim in DIRECT_L12_TOKEN_LIMITS],
    *[f"structured_ja_regen_{lim}" for lim in DIRECT_L12_REGEN_LIMITS],
)
DIRECT_L12_BYTE_BUDGET_JA_ARMS = (
    *[f"free_ja_bytes_{b}" for b in DIRECT_L12_BYTE_BUDGETS],
    *[f"structured_ja_bytes_{b}" for b in DIRECT_L12_BYTE_BUDGETS],
)
DIRECT_L12_QUANT_ARMS = (
    "quant_32_linear",
    "quant_32_nonlinear",
    "quant_128_linear",
    "quant_128_nonlinear",
)
DIRECT_L12_MAPPER_LR = 1e-3
DIRECT_L12_MAPPER_WEIGHT_DECAY = 1e-2
DIRECT_L12_MAPPER_EFF_BATCH = 32
DIRECT_L12_MAPPER_MAX_EPOCHS = 30
DIRECT_L12_MAPPER_PATIENCE = 6
WINNER_REGIMES = ("bijection", "shared_pair")
_CYCLIC_4_PERMS: tuple[tuple[int, int, int, int], ...] = (
    (0, 1, 2, 3),
    (1, 2, 3, 0),
    (2, 3, 0, 1),
    (3, 0, 1, 2),
)
ALL_24_PERMS: tuple[tuple[int, int, int, int], ...] = (
    *_CYCLIC_4_PERMS,
    *tuple(p for p in itertools.permutations(range(4)) if p not in _CYCLIC_4_PERMS),
)
_DIRECT_L12_ISOLATION_TL = threading.local()
_DIRECT_L12_FORBIDDEN_PROMPT_TERMS = (
    "赤み", "明るさ", "明暗差", "濃淡", "輝度", "色調", "コントラスト", "質感",
    "明るい", "暗い", "赤い", "細かい", "粗い",
    "左上", "右上", "左下", "右下", "領域", "区画", "象限",
    "redness", "brightness", "contrast", "detail", "quadrant",
    "top_left", "top_right", "bottom_left", "bottom_right",
)
# Main 24-perm arms are checkpointed every N images so a Colab disconnect resumes
# from the last completed chunk (batch geometry is preserved; see _run_direct_layer12_eval).
DIRECT_L12_EVAL_CKPT_CHUNK_IMAGES = 64
DIRECT_L12_UNSEEN_PRIMARY_ENDPOINT = "pair_64_both_correct_and_within_pair_swap"
DIRECT_L12_UNSEEN_PRIMARY_512_ROLE = "auxiliary_descriptive_with_nontrivial_prior_and_contrast_winner_shortcut"
_SHA256_HEX_CHARS = frozenset("0123456789abcdef")


def _is_sha256_hex(val: Any) -> bool:
    """Strict 64-character lowercase hexadecimal SHA-256 digest check."""
    return isinstance(val, str) and len(val) == 64 and all(ch in _SHA256_HEX_CHARS for ch in val)


def _is_direct_l12_isolation_active() -> bool:
    return bool(getattr(_DIRECT_L12_ISOLATION_TL, "active", False))


def _guard_legacy_pred16_path(func_name: str) -> None:
    if _is_direct_l12_isolation_active():
        raise RuntimeError(
            f"Direct layer-12 isolation violation: legacy helper {func_name!r} "
            "cannot be called inside direct layer-12 training or evaluation."
        )


@contextmanager
def _direct_l12_isolation():
    prev = _is_direct_l12_isolation_active()
    _DIRECT_L12_ISOLATION_TL.active = True
    try:
        yield
    finally:
        _DIRECT_L12_ISOLATION_TL.active = prev

CORE_FAMILIES = (
    "vision_input_4x4",
    "decoder_1layer_4x4",
    "decoder_4layer_2x2",
    "post_image_tail_4x4",
)
DECODER_CANDIDATE_ARMS = (
    "decoder_1layer_4x4_linear",
    "decoder_4layer_2x2_linear",
    "post_image_tail_4x4_linear",
)
JA_EMBED_CANDIDATES = (
    "free_ja_256_embed_linear",
    "structured_ja_256_embed_linear",
)
JA_ARM_NAMES = (
    *[f"free_ja_{lim}" for lim in TOKEN_LIMITS],
    "free_ja_regen_32",
    "free_ja_regen_256",
    *[f"free_ja_bytes_{b}" for b in BYTE_BUDGETS],
    *[f"structured_ja_{lim}" for lim in TOKEN_LIMITS],
    "structured_ja_regen_32",
    "structured_ja_regen_256",
    *[f"structured_ja_bytes_{b}" for b in BYTE_BUDGETS],
)
MATCHED_JA_PAIRS = (
    ("free_ja_32", "structured_ja_32"),
    ("free_ja_256", "structured_ja_256"),
    ("free_ja_2048", "structured_ja_2048"),
    ("free_ja_8192", "structured_ja_8192"),
    ("free_ja_regen_32", "structured_ja_regen_32"),
    ("free_ja_regen_256", "structured_ja_regen_256"),
    ("free_ja_bytes_520", "structured_ja_bytes_520"),
    ("free_ja_bytes_2056", "structured_ja_bytes_2056"),
)
PRIMARY_DIFF_KEYS = (
    "best_decoder_minus_none",
    "best_decoder_minus_swapped",
    "best_decoder_minus_best_ja",
)
ALL_DIFF_KEYS = (
    *PRIMARY_DIFF_KEYS,
    "best_decoder_minus_vision_input_linear",
    "best_decoder_minus_best_ja_embed_linear",
    "best_decoder_minus_const_slots",
    "best_decoder_minus_zero_slots",
    "best_decoder_minus_question_prior",
    "free_ja_8192_minus_32",
    "structured_ja_8192_minus_32",
    "quant_32_minus_free_ja_bytes_520",
    "quant_128_minus_free_ja_bytes_2056",
    "quant_32_minus_structured_ja_bytes_520",
    "quant_128_minus_structured_ja_bytes_2056",
)
_OPTIONAL_SNAPSHOT_FILES = (".gitattributes", "README.md", "LICENSE", "crc32.txt")
_CACHE_FORBIDDEN_SUFFIXES = {
    ".safetensors", ".bin", ".pt", ".pth", ".gguf", ".onnx", ".jinja", ".py",
}
_TEMPLATE_MARKER_STRINGS = (
    "<think>", "</think>", "<|channel>", "<channel|>",
    "<|im_start|>", "<|im_end|>", "<|endoftext|>",
    "<turn|>", "<|turn>", "<|vision_start|>", "<|vision_end|>",
    "<|image_pad|>", "<|image|>", "<|image>", "<image|>",
    "<|video_pad|>", "<|video|>", "<|audio|>", "<|audio>", "<audio|>",
    "<eos>", "<bos>",
)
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
_MINUS_TRANS = str.maketrans({
    "\uff0d": "-",  # fullwidth hyphen-minus
    "\u2212": "-",  # mathematical minus
    "\ufe63": "-",  # small hyphen-minus
    "\u2010": "-",  # hyphen
    "\u2013": "-",  # en dash
    "\uff0b": "+",  # fullwidth plus
})
_SIGNED_NUM_CORE = r"[+-]?(?:0\.\d+|1\.0+|[01])"
_NUM_PREFIX_GUARD = r"(?<![0-9A-Za-z._])"
_NUM_SUFFIX_GUARD = r"(?![0-9A-Za-z]|[.,][0-9]|\s*(?:位|番|つ|回|個|枚|件|px|画素|倍|層|問))"
_STRICT_SIGNED_NUM_RE = re.compile(rf"{_NUM_PREFIX_GUARD}({_SIGNED_NUM_CORE}){_NUM_SUFFIX_GUARD}")
_INLINE_SIGNED_NUM_RE = re.compile(rf"({_JA_QUAD_PATTERN})[^0-9]{{0,16}}?{_NUM_PREFIX_GUARD}({_SIGNED_NUM_CORE}){_NUM_SUFFIX_GUARD}")
_POS_SUPERLATIVE_RE = r"(?:最も|一番|もっとも|最大|最高|最強)"
_MIN_EXTREMUM_RE = r"(?:最小|最低|最弱|最少)"
_NEG_POLARITY_RE = r"(?:暗い|暗く|暗め|暗さ|弱い|弱く|弱め|低い|低く|低め|少ない|少なく|少なめ|小さい|小さく|小さめ|乏しい|乏しく|浅い|浅く|薄い|薄く|薄め|平坦|均一|目立たない|抑えられ|欠け)"
_SUPERLATIVE_RE = _POS_SUPERLATIVE_RE


# ---------------------------------------------------------------------------
# Basic I/O, hashing, and CLI helpers
# ---------------------------------------------------------------------------

def _non_empty_path(value: str) -> Path:
    if not value or not value.strip():
        raise argparse.ArgumentTypeError("Path argument must not be empty")
    return Path(value)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 2**20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_json_sha(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return _sha256_bytes(raw)


def _write_json_lf(path: Path, obj: Mapping[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    raw = text.encode("utf-8")
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        tmp.write_bytes(raw)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    return _sha256_bytes(raw)


def _write_csv_lf(path: Path, fieldnames: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(fieldnames), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow(row)
    raw = buf.getvalue().encode("utf-8")
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        tmp.write_bytes(raw)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    return _sha256_bytes(raw)


def _index_verified_detail_images(
    images_raw: Any,
    expected_cids: Sequence[str] | set[str],
    *,
    label: str,
) -> dict[str, Mapping[str, Any]]:
    if not isinstance(images_raw, list):
        raise ValueError(f"{label} images must be a list")
    exp_set = set(expected_cids)
    indexed: dict[str, Mapping[str, Any]] = {}
    for im in images_raw:
        if not isinstance(im, Mapping):
            raise ValueError(f"{label} image entry must be a JSON object")
        cid = im.get("child_id")
        if not isinstance(cid, str) or not cid:
            raise ValueError(f"{label} image entry missing valid str child_id: {cid!r}")
        if cid in indexed:
            raise ValueError(f"{label} duplicate child_id detected: {cid!r}")
        indexed[cid] = im
    if len(images_raw) != len(exp_set) or set(indexed.keys()) != exp_set:
        raise ValueError(
            f"{label} child_id count/set mismatch: got {len(images_raw)} entries "
            f"(unique={len(indexed)}), expected {len(exp_set)}"
        )
    return indexed


def _inspect_force_diagnostic_state(
    doc: Mapping[str, Any],
    label: str,
    *,
    reject: bool = False,
) -> tuple[bool, list[dict[str, Any]]]:
    if not isinstance(doc, Mapping):
        return False, []
    if "force_diagnostic_used" in doc:
        used_raw = doc["force_diagnostic_used"]
        if type(used_raw) is not bool:
            raise ValueError(f"{label} force_diagnostic_used must be a strict bool, got {used_raw!r}")
        used = used_raw
    else:
        used = False
    if "force_diagnostic_history" in doc:
        hist_raw = doc["force_diagnostic_history"]
        if not isinstance(hist_raw, list) or not all(isinstance(item, Mapping) for item in hist_raw):
            raise ValueError(f"{label} force_diagnostic_history must be a list of objects")
        hist = [dict(item) for item in hist_raw]
    else:
        hist = []
    if reject and (used or len(hist) > 0):
        raise ValueError(
            f"{label} records prior --force-diagnostic override "
            f"(force_diagnostic_used={used!r}, history_len={len(hist)}); "
            "rejected in non-diagnostic mode or adopted verification"
        )
    return used, hist


def _merge_force_diagnostic_history(
    *histories: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    seen: set[str] = set()
    for hist in histories:
        for item in hist:
            d = dict(item)
            key = _canonical_json_sha(d)
            if key not in seen:
                seen.add(key)
                merged.append(d)
    return merged


def _read_json_no_cr(path: Path, label: str | None = None) -> tuple[dict[str, Any], str]:
    raw = path.read_bytes()
    if b"\r" in raw:
        raise ValueError(f"CR byte found in {label or path}")
    return json.loads(raw.decode("utf-8")), _sha256_bytes(raw)


def _summary_taint_fields(out_dir: Path, *, start_ok: bool, force_diag: bool) -> dict[str, Any]:
    """Taint-aware adoption fields for a v5_eval summary being written.

    Any ``--force-diagnostic`` invocation or inherited override history in ``extract_summary_v5_eval.json``
    makes the run ``diagnostic_non_adopted`` even when dev start conditions passed. Untainted runs keep the
    legacy key set (no ``force_diagnostic_*`` keys) so frozen summaries stay byte-compatible.
    """
    tainted, ex_used, ex_hist = _inspect_eval_ckpt_taint(
        out_dir, split_mode="v5_eval", force_diag=force_diag, require_extract_summary=False,
    )
    out: dict[str, Any] = {
        "adoption_status": "adopted" if (start_ok and not tainted) else "diagnostic_non_adopted",
        "start_conditions_met": bool(start_ok),
    }
    if tainted:
        out["force_diagnostic_used"] = bool(force_diag or ex_used)
        out["force_diagnostic_history"] = list(ex_hist)
    return out


def _inspect_eval_ckpt_taint(
    out_dir: Path,
    *,
    split_mode: str,
    force_diag: bool,
    require_extract_summary: bool = False,
) -> tuple[bool, bool, list[dict[str, Any]]]:
    """Inspect ``--force-diagnostic`` taint before opening evaluation checkpoints.

    Returns ``(is_tainted, ex_fd_used, ex_fd_hist)``. Non-diagnostic runs reject any tainted
    ``extract_summary_v5_eval.json`` up front and never share checkpoint state with diagnostic runs.
    """
    if split_mode != "v5_eval":
        return bool(force_diag), False, []
    ex_p = out_dir / "extract_summary_v5_eval.json"
    ex_used = False
    ex_hist: list[dict[str, Any]] = []
    if require_extract_summary or ex_p.is_file():
        ex_d, _ = _read_json_no_cr(ex_p, label="extract_summary_v5_eval.json")
        ex_used, ex_hist = _inspect_force_diagnostic_state(
            ex_d, "extract_summary_v5_eval.json", reject=not force_diag,
        )
    return bool(force_diag or ex_used or ex_hist), bool(ex_used), list(ex_hist)


def _ckpt_meta_rejects_untainted(cm: Any, *, allow_tainted: bool) -> bool:
    if allow_tainted:
        return False
    if not isinstance(cm, Mapping):
        return True
    return (cm.get("force_diagnostic") is not False) or bool(cm.get("force_diagnostic_history"))


def _verify_taint_aware_adoption(
    meta: Mapping[str, Any],
    ex_doc: Mapping[str, Any] | None,
    ex_label: str,
    *,
    start_conditions_met: bool,
) -> str:
    """Verify the shared taint-aware adoption rule; return the expected adoption status.

    Legacy untainted summaries without ``adoption_status`` remain valid; any taint requires an explicit
    ``diagnostic_non_adopted`` status and (when the extract summary is tainted) a matching
    ``force_diagnostic_used``/``force_diagnostic_history`` record.
    """
    meta_used, meta_hist = _inspect_force_diagnostic_state(meta, "summary.json", reject=False)
    ex_used, ex_hist = (False, []) if ex_doc is None else _inspect_force_diagnostic_state(ex_doc, ex_label, reject=False)
    any_taint = bool(meta_used or meta_hist or ex_used or ex_hist)
    exp_status = "adopted" if (start_conditions_met and not any_taint) else "diagnostic_non_adopted"
    if ("adoption_status" in meta or any_taint) and meta.get("adoption_status") != exp_status:
        raise ValueError(
            f"adoption_status mismatch: {meta.get('adoption_status')!r} vs {exp_status!r} "
            f"(start_conditions_met={start_conditions_met!r}, prior --force-diagnostic override/taint={any_taint!r}; "
            "force-diagnostic runs are never adopted)"
        )
    if (ex_used or ex_hist) and (
        meta.get("force_diagnostic_used") is not True or meta.get("force_diagnostic_history") != ex_hist
    ):
        raise ValueError(
            f"summary.json must record force_diagnostic_used=true and the {ex_label} force-diagnostic history"
        )
    return exp_status


def load_models_catalog(models_json_path: Path | None = None) -> dict[str, Any]:
    path = models_json_path or DEFAULT_MODELS_JSON
    data, _ = _read_json_no_cr(path, label=str(path))
    return data


def env_signature(
    *,
    transformers_version: str | None = None,
    torch_version: str | None = None,
    gpu_name: str | None = None,
) -> dict[str, str]:
    if transformers_version is None:
        try:
            import transformers
            transformers_version = transformers.__version__
        except Exception:
            transformers_version = "unknown"
    if torch_version is None:
        try:
            import torch
            torch_version = torch.__version__
        except Exception:
            torch_version = "unknown"
    if gpu_name is None:
        try:
            import torch
            gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
        except Exception:
            gpu_name = "cpu"
    return {
        "python": platform.python_version(),
        "torch": str(torch_version),
        "transformers": str(transformers_version),
        "gpu_name": str(gpu_name),
    }


def collect_environment_info() -> dict[str, Any]:
    import numpy as np
    import PIL
    import torch
    import transformers

    cuda_avail = bool(torch.cuda.is_available())
    total_vram = None
    free_vram = None
    gpu_name = "cpu"
    bf16_ok = False
    if cuda_avail:
        props = torch.cuda.get_device_properties(0)
        total_vram = int(props.total_memory)
        free_b, _ = torch.cuda.mem_get_info(0)
        free_vram = int(free_b)
        gpu_name = str(props.name)
        bf16_ok = bool(torch.cuda.is_bf16_supported(including_emulation=False))
    disk_free = int(shutil.disk_usage(Path.cwd()).free)
    cpu_ram_bytes = None
    if os.name == "posix" and hasattr(os, "sysconf"):
        try:
            cpu_ram_bytes = int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
        except (ValueError, OSError):
            cpu_ram_bytes = None
    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda if cuda_avail else None,
        "transformers": transformers.__version__,
        "numpy": np.__version__,
        "pillow": PIL.__version__,
        "cuda_available": cuda_avail,
        "gpu_name": gpu_name,
        "total_vram_bytes": total_vram,
        "free_vram_bytes": free_vram,
        "limit_85_bytes": (total_vram * 85 // 100) if total_vram is not None else None,
        "bf16_native_supported": bf16_ok,
        "cpu_ram_bytes": cpu_ram_bytes,
        "disk_free_bytes": disk_free,
    }


def verify_colab_snapshot(
    root: Path,
    model_key: str,
    capacity_bytes: int | None,
    *,
    models_json_path: Path | None = None,
    verify_shard_hashes: bool = True,
) -> dict[str, Any]:
    """Verify pinned BF16 weights, VRAM 85% budget, and file hashes/sizes."""
    if not root.is_dir():
        raise FileNotFoundError(f"Model snapshot directory not found: {root}")
    if capacity_bytes is not None and (type(capacity_bytes) is not int or capacity_bytes <= 0):
        raise ValueError(f"capacity_bytes must be a positive int, got {capacity_bytes!r}")
    catalog = load_models_catalog(models_json_path)
    if model_key not in catalog:
        raise ValueError(f"Unknown model_key {model_key!r}; expected one of {sorted(catalog)}")
    spec = catalog[model_key]
    budget = (capacity_bytes * 85 // 100) if capacity_bytes is not None else None
    weights = int(spec["bf16_weight_bytes"])
    if budget is not None and weights > budget:
        raise RuntimeError(
            f"[{model_key}] BF16 weights ({weights} B) exceed 85% VRAM limit ({budget} B)"
        )
    allowed = set(spec["sha256"]) | set(_OPTIONAL_SNAPSHOT_FILES) | {".cache"}
    extra = {p.name for p in root.iterdir()} - allowed
    if extra:
        raise ValueError(f"Unexpected entries in snapshot dir {root}: {sorted(extra)}")
    cache_dir = root / ".cache"
    if cache_dir.exists() or cache_dir.is_symlink():
        if cache_dir.is_symlink() or not cache_dir.is_dir():
            raise ValueError("Invalid .cache directory inside snapshot")
        for entry in cache_dir.rglob("*"):
            if entry.is_symlink():
                raise ValueError(f"Symlink not allowed inside .cache: {entry}")
            if entry.is_file() and entry.suffix.lower() in _CACHE_FORBIDDEN_SUFFIXES:
                raise ValueError(f"Forbidden file inside .cache: {entry}")

    checked_files: dict[str, dict[str, Any]] = {}
    for name, expected_sha in sorted(spec["sha256"].items()):
        target = root / name
        if Path(name).name != name or target.is_symlink() or not target.is_file():
            raise ValueError(f"Missing or invalid snapshot file: {name}")
        actual_size = int(target.stat().st_size)
        exp_size = int(spec["file_sizes"][name])
        if actual_size != exp_size:
            raise ValueError(f"Size mismatch for {name}: got {actual_size}, expected {exp_size}")
        is_shard = name.endswith(".safetensors")
        if is_shard and not verify_shard_hashes:
            checked_files[name] = {"size": actual_size, "sha256_checked": False, "expected_sha256": expected_sha}
        else:
            actual_sha = _sha256_file(target)
            if actual_sha != expected_sha:
                raise ValueError(f"SHA-256 mismatch for {name}: got {actual_sha}, expected {expected_sha}")
            checked_files[name] = {"size": actual_size, "sha256_checked": True, "sha256": actual_sha}

    return {
        "model_key": model_key,
        "repo": spec["repo"],
        "revision": spec["revision"],
        "architecture": spec["architecture"],
        "bf16_weight_bytes": weights,
        "total_vram_bytes": capacity_bytes,
        "limit_bytes": budget,
        "sha256": dict(spec["sha256"]),
        "shard_hashes_verified": bool(verify_shard_hashes),
        "checked_files": checked_files,
    }


# ---------------------------------------------------------------------------
# Manifest loading and disjointness validation
# ---------------------------------------------------------------------------

def _normalize_manifest_entry(
    raw: Mapping[str, Any],
    *,
    default_split: str | None = None,
    default_task: str | None = None,
) -> dict[str, Any]:
    child_id = raw.get("child_id") or raw.get("id")
    parent_id = raw.get("parent_id")
    split = raw.get("split") or default_split
    stratum = raw.get("stratum") or raw.get("scene")
    task = raw.get("task") or default_task or "natural_768"
    resolution = raw.get("resolution")
    if resolution is None:
        resolution = 448 if ("448" in str(task)) else 768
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
        raise ValueError(f"Missing feature oracles for {child_id!r}/{task!r}")
    for feat in FEATURES:
        fe = oracles[feat]
        if fe.get("tie") is True or fe.get("argmax") not in QUADRANTS:
            raise ValueError(f"Invalid or tied oracle for {child_id!r}/{task!r}/{feat!r}: {fe!r}")
    img_sha = (
        raw.get("image_sha256")
        or raw.get("srgb_768_sha256")
        or raw.get("srgb_448_sha256")
        or raw.get("processed_sha256")
    )
    raw_sha = raw.get("raw_file_sha256") or raw.get("raw_sha256") or raw.get("sha256")
    pageid = raw.get("wikimedia_pageid", raw.get("pageid"))
    filename = raw.get("processed_filename") or raw.get("image_filename") or f"{child_id}.png"
    tier = raw.get("tier") or raw.get("margin_tier")
    entry_id = raw.get("entry_id") or (child_id if str(task) in child_id else f"{child_id}__{task}")
    out: dict[str, Any] = {
        "entry_id": entry_id,
        "child_id": child_id,
        "parent_id": parent_id,
        "split": split,
        "stratum": stratum,
        "task": str(task),
        "resolution": int(resolution),
        "tier": str(tier) if tier is not None else None,
        "oracles": oracles,
        "image_filename": str(filename),
        "image_sha256": img_sha,
        "rgb_sha256": raw.get("rgb_sha256"),
        "raw_file_sha256": raw_sha,
        "wikimedia_pageid": pageid,
        "joint_comparable": bool(raw.get("joint_comparable", True)),
        "is_derived": bool(raw.get("is_derived", False)),
    }
    for v4_key in (
        "winner_regime",
        "counts_as_independent_parent",
        "paired_primary_child_id",
        "brightness_second_quadrant",
        "brightness_top2_minus_top3",
    ):
        if v4_key in raw:
            out[v4_key] = raw[v4_key]
    return out


def validate_parent_disjointness(entries: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Assert zero overlap of parent_id, raw_file_sha256, image_sha256, and pageid across splits."""
    seen_key: set[tuple[str, str]] = set()
    by_field: dict[str, dict[str, set[Any]]] = {
        "parent_id": defaultdict(set),
        "raw_file_sha256": defaultdict(set),
        "image_sha256": defaultdict(set),
        "wikimedia_pageid": defaultdict(set),
    }
    split_counts: dict[str, int] = defaultdict(int)
    split_parents: dict[str, set[str]] = defaultdict(set)
    for e in entries:
        key = (e["task"], e["child_id"])
        if key in seen_key:
            raise ValueError(f"Duplicate (task, child_id) in manifest: {key!r}")
        seen_key.add(key)
        sp = e["split"]
        split_counts[sp] += 1
        split_parents[sp].add(e["parent_id"])
        for field in by_field:
            val = e.get(field)
            if val is not None and val != "":
                by_field[field][sp].add(val)

    overlaps: dict[str, int] = {}
    split_names = sorted(split_counts)
    for field, per_split in by_field.items():
        count = 0
        for i in range(len(split_names)):
            for j in range(i + 1, len(split_names)):
                count += len(per_split[split_names[i]] & per_split[split_names[j]])
        overlaps[field] = count
        if count > 0:
            raise ValueError(f"Cross-split overlap detected for {field}: {count}")
    return {
        "entries_by_split": dict(sorted(split_counts.items())),
        "parents_by_split": {k: len(v) for k, v in sorted(split_parents.items())},
        "cross_split_overlaps": overlaps,
    }


def load_colab_manifest(path: Path, *, task_filter: str | None = None) -> tuple[dict[str, Any], list[dict[str, Any]], str]:
    raw_bytes = path.read_bytes()
    if b"\r" in raw_bytes:
        raise ValueError(f"CR byte found in manifest: {path}")
    digest = _sha256_bytes(raw_bytes)
    data = json.loads(raw_bytes.decode("utf-8"))
    entries: list[dict[str, Any]] = []
    if isinstance(data.get("tasks"), dict):
        for tname, tval in data["tasks"].items():
            if isinstance(tval, dict) and isinstance(tval.get("splits"), dict):
                for sp, items in tval["splits"].items():
                    for item in items:
                        entries.append(_normalize_manifest_entry(item, default_split=sp, default_task=tname))
            elif isinstance(tval, dict):
                for sp, items in tval.items():
                    if sp in SPLITS and isinstance(items, list):
                        for item in items:
                            entries.append(_normalize_manifest_entry(item, default_split=sp, default_task=tname))
            elif isinstance(tval, list):
                for item in tval:
                    entries.append(_normalize_manifest_entry(item, default_task=tname))
    elif isinstance(data.get("splits"), dict):
        for sp, items in data["splits"].items():
            for item in items:
                if isinstance(item.get("tasks"), dict):
                    for tname, tinfo in item["tasks"].items():
                        merged = {
                            "parent_id": item.get("parent_id"),
                            "split": item.get("split", sp),
                            "stratum": item.get("stratum") or item.get("scene"),
                            "raw_file_sha256": item.get("raw_file_sha256") or item.get("raw_sha256"),
                            "wikimedia_pageid": item.get("wikimedia_pageid", item.get("pageid")),
                            "tier": item.get("tier") or item.get("margin_tier"),
                            "joint_comparable": item.get("joint_comparable", True),
                            **tinfo,
                        }
                        if "child_id" not in merged:
                            merged["child_id"] = f"{item['parent_id']}_{tname}"
                        entries.append(_normalize_manifest_entry(merged, default_split=sp, default_task=tname))
                else:
                    entries.append(_normalize_manifest_entry(item, default_split=sp))
    elif isinstance(data.get("entries"), list):
        entries = [_normalize_manifest_entry(item) for item in data["entries"]]
    elif isinstance(data.get("items"), list):
        entries = [_normalize_manifest_entry(item) for item in data["items"]]
    else:
        raise ValueError(f"Unrecognized manifest structure in {path}")
    validate_parent_disjointness(entries)
    if task_filter is not None:
        entries = [e for e in entries if e["task"] == task_filter]
    return data, entries, digest


# ---------------------------------------------------------------------------
# Pure spatial, prompt, scoring, quantization, and statistical helpers
# ---------------------------------------------------------------------------

def pool_spatial_grid(tokens, grid_hw: tuple[int, int], cuts: Sequence[int]):
    """Average a (H*W, D) spatial token grid over rectilinear blocks in float32."""
    import torch

    h, w = int(grid_hw[0]), int(grid_hw[1])
    if h <= 0 or w <= 0 or h != w:
        raise ValueError(f"Expected positive square grid_hw, got {grid_hw!r}")
    cut_tuple = tuple(int(c) for c in cuts)
    if (len(cut_tuple) < 2
            or cut_tuple[0] != 0 or cut_tuple[-1] != h
            or not all(a < b for a, b in zip(cut_tuple, cut_tuple[1:]))):
        raise ValueError(f"Invalid monotonic cuts {cut_tuple!r} for grid_hw={grid_hw!r}")
    if tokens.ndim != 2 or int(tokens.shape[0]) != h * w or int(tokens.shape[1]) <= 0:
        raise ValueError(f"Expected tokens shape ({h * w}, D), got {tuple(tokens.shape)}")
    if not bool(torch.isfinite(tokens).all().item()):
        raise ValueError("Non-finite values in spatial token grid")
    grid = tokens.float().reshape(h, w, int(tokens.shape[1]))
    pooled = [
        grid[r0:r1, c0:c1].mean(dim=(0, 1))
        for r0, r1 in zip(cut_tuple, cut_tuple[1:])
        for c0, c1 in zip(cut_tuple, cut_tuple[1:])
    ]
    return torch.stack(pooled, dim=0).to(dtype=tokens.dtype)


def inject_slots(base_emb, slot_start: int, slot_end: int, signal):
    """Clone receiver embeddings and replace [slot_start, slot_end) with signal rows."""
    if base_emb.ndim != 3 or int(base_emb.shape[0]) != 1:
        raise ValueError(f"Expected base_emb shape (1, T, D), got {tuple(base_emb.shape)}")
    if (type(slot_start) is not int or type(slot_end) is not int
            or not (0 <= slot_start < slot_end <= int(base_emb.shape[1]))):
        raise ValueError(f"Invalid slot range [{slot_start}, {slot_end}) for length {base_emb.shape[1]}")
    expected_shape = (slot_end - slot_start, int(base_emb.shape[2]))
    if signal.ndim != 2 or tuple(signal.shape) != expected_shape:
        raise ValueError(f"Unexpected signal shape {tuple(signal.shape)} vs {expected_shape}")
    injected = base_emb.clone()
    injected[0, slot_start:slot_end, :] = signal.to(dtype=base_emb.dtype, device=base_emb.device)
    return injected


def build_feature_question(feature: str, shift: int) -> tuple[str, dict[str, str]]:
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


def build_explicit_answer_question(feature: str, gold_quadrant: str, shift: int) -> tuple[str, dict[str, str]]:
    if gold_quadrant not in QUADRANT_TO_JA:
        raise ValueError(f"Unknown quadrant: {gold_quadrant!r}")
    qt, sym_map = build_feature_question(feature, shift)
    gold_sym = next(s for s, q in sym_map.items() if q == gold_quadrant)
    clue = f"【確認】この問題で選ぶべき正解の領域は「{QUADRANT_TO_JA[gold_quadrant]}」（記号 {gold_sym}）です。\n"
    return clue + qt, sym_map


def build_numeric_table_text_from_values(
    vals_by_feat_quad: Mapping[str, Mapping[str, float]],
) -> tuple[str, dict[str, dict[str, float]]]:
    """Format arbitrary per-(feature, quadrant) float values using ja_6dec_v2 half-even signed 6-decimal format."""
    _guard_legacy_pred16_path("build_numeric_table_text_from_values")
    lines = ["以下は画像を中央で4分割した各領域の画素特徴量（正確な測定値、値が大きいほどその特徴が強い。赤みは-1〜1、他は0〜1）です:"]
    rounded: dict[str, dict[str, float]] = {feat: {} for feat in FEATURES}
    for quad, ja in QUADRANTS_JA:
        parts = []
        for feat in FEATURES:
            val = float(vals_by_feat_quad[feat][quad])
            if not math.isfinite(val):
                raise ValueError(f"Non-finite value for ({feat}, {quad}): {val!r}")
            formatted = f"{val:+.6f}"
            rounded[feat][quad] = float(formatted)
            parts.append(f"{FEATURE_JA[feat]}={formatted}")
        lines.append(f"- {ja}: " + ", ".join(parts))
    return "\n".join(lines), rounded


def build_numeric_table_text(oracle: Mapping[str, Any]) -> str:
    _guard_legacy_pred16_path("build_numeric_table_text")
    text, _ = build_numeric_table_text_from_values({feat: oracle[feat]["values"] for feat in FEATURES})
    return text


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
    *,
    include_shift_details: bool = False,
) -> dict[str, Any]:
    if len(shift_logits) != 4:
        raise ValueError(f"Expected 4 cyclic shift logit vectors, got {len(shift_logits)}")
    if shift_top1_valid is not None:
        if len(shift_top1_valid) != 4 or not all(isinstance(v, bool) for v in shift_top1_valid):
            raise ValueError(f"Expected 4 bool shift_top1_valid entries, got {shift_top1_valid!r}")
    per_shift_q: list[dict[str, float]] = []
    shift_scores: list[float] = []
    shift_winners: list[tuple[str, ...]] = []
    shift_letters: list[list[str]] = []
    for p, vec in enumerate(shift_logits):
        if len(vec) != 4 or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in vec):
            raise ValueError(f"Invalid logit vector for shift {p}: {vec!r}")
        q_map = {QUADRANTS_JA[(i + p) % 4][0]: float(vec[i]) for i in range(4)}
        per_shift_q.append(q_map)
        sc, winners = _tie_aware_score(q_map, gold_quadrant)
        shift_scores.append(sc)
        shift_winners.append(tuple(winners))
        shift_letters.append([SYMBOLS[(QUADRANTS.index(w) - p) % 4] for w in winners])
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
        "avg_logit_winners": list(winners),
        "avg_semantic_logits": avg_q,
    }
    if include_shift_details:
        out["shift_preds"] = [w[0] if len(w) == 1 else None for w in shift_winners]
        out["shift_winners"] = [list(w) for w in shift_winners]
        out["shift_letters"] = [ls[0] if len(ls) == 1 else None for ls in shift_letters]
        out["shift_letter_winners"] = shift_letters
        out["shift_scores"] = shift_scores
        out["shift_logits"] = [[float(x) for x in vec] for vec in shift_logits]
        if shift_top1_valid is not None:
            out["shift_top1_valid"] = list(shift_top1_valid)
    if shift_top1_valid is not None:
        out["strict_valid_score"] = score if all(shift_top1_valid) else 0.0
        out["strict_mean_shift_score"] = sum(
            (sc if ok else 0.0) for sc, ok in zip(shift_scores, shift_top1_valid)
        ) / 4.0
    return out


def truncate_utf8_bytes(text: str, max_bytes: int) -> tuple[str, int]:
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
    return {
        "k_dim": int(k_dim),
        "n_slots": int(n_slots),
        "d_dim": int(d_dim),
        "mu": mu.astype(np.float32),
        "sd": sd.astype(np.float32),
        "basis": vt[:k_dim].astype(np.float32),
    }


def apply_pca_quant_codec(vecs, codec: Mapping[str, Any]):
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
    a_flat = arr.reshape(-1, arr.shape[-1])
    r_flat = recon.reshape(-1, recon.shape[-1])
    denom = np.linalg.norm(a_flat, axis=1) * np.linalg.norm(r_flat, axis=1)
    valid = denom > 0
    if np.any(valid):
        dots = (a_flat[valid] * r_flat[valid]).sum(axis=1)
        mean_cos = float(np.mean(dots / denom[valid]))
    else:
        mean_cos = 0.0
    return q_latents, recon, packets, {"recon_mse": mse, "mean_cosine": mean_cos}


# ---------------------------------------------------------------------------
# Signed-redness (-1..1) fact reader and strict unique-winner recovery
# ---------------------------------------------------------------------------

def _normalize_signs(text: str) -> str:
    return text.translate(_MINUS_TRANS)


def _in_feature_range(feat: str, val: float) -> bool:
    if not math.isfinite(val):
        return False
    if feat == "redness":
        return -1.0 <= val <= 1.0
    return 0.0 <= val <= 1.0


def _is_range_endpoint(text: str, start: int, end: int) -> bool:
    """Ignore prompt scale bounds ('-1〜1', '0-1', '0から1'), level labels ('レベル1'), and truncated tails ('0.4〜0')."""
    tok = text[start:end]
    before = text[:start]
    after = text[end:]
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
    for feat, fre in _FEATURE_PATTERNS.items():
        for m in re.finditer(fre, clause):
            hits.append((m.start(), m.end(), feat))
    # Keep longest non-overlapping match first (e.g., canonical gloss beats inner "輝度").
    hits.sort(key=lambda x: (-(x[1] - x[0]), x[0]))
    kept: list[tuple[int, int, str]] = []
    for st, en, feat in hits:
        if any(not (en <= ks or st >= ke) for ks, ke, _ in kept):
            continue
        kept.append((st, en, feat))
    kept.sort(key=lambda x: x[0])
    # Suppress other feature matches inside an immediately following non-quadrant parenthetical gloss
    # without advancing f_end past numeric estimates like "赤み（0.4）".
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
        # Allow commas immediately after contrastive negators or topic particles (excluding predicate "いが、").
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
        # Attach closest positive superlative to this feature span within the same clause segment.
        cand_sups: list[tuple[int, int, int]] = []
        for ps_idx, (ps_st, ps_en) in enumerate(pos_sups):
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

        # Reject minimum/negative polarity in the local predicate window bounded before comma, adversative connector, secondary topic (も), or next token.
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

        # Reject explanatory/partial/clausal negation in the local predicate window after pair_end.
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

        # Match forward (最も赤みが強いのは左上[と右下]) or backward (左上[と右下]が最も赤みが強い) within clean boundaries.
        cand_quads: list[tuple[int, int, frozenset[str]]] = []
        for q_idx, (qs, qe, _) in enumerate(quad_spans):
            if q_idx in neg_quad_indices:
                continue
            # Contrastive negators (ではなく etc.) are transparent; terminal negators (ではありません etc.) remain blockers.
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


def _extract_feature_claims_from_text(text: str) -> tuple[dict[str, list[frozenset[str]]], dict[str, dict[str, list[float]]]]:
    """Extract reference-free superlative claim sets and per-quadrant signed numeric values."""
    norm = _normalize_signs(text)
    superlatives: dict[str, list[frozenset[str]]] = {f: [] for f in FEATURES}
    quad_nums: dict[str, dict[str, list[float]]] = {f: {q: [] for q in QUADRANTS} for f in FEATURES}
    active_quad: str | None = None

    for raw_ln in norm.splitlines():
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
                superlatives[feat].append(qset)

            for idx, (f_start, f_end, feat) in enumerate(feat_spans):
                scope_end = feat_spans[idx + 1][0] if (idx + 1) < len(feat_spans) else len(clause)
                scope_quads = [(qs, qe, qk) for qs, qe, qk in quad_spans if f_end <= qs < scope_end]

                # Leading segment between feature name and first subsequent quadrant is scoped independently of scope_quads.
                prev_quads = [qk for _, qe, qk in quad_spans if qe <= f_start]
                target_quad = prev_quads[-1] if prev_quads else (active_quad if no_conflict else None)
                if target_quad is not None:
                    val_end = scope_quads[0][0] if scope_quads else scope_end
                    lead_seg = clause[f_end:val_end]
                    for m in _STRICT_SIGNED_NUM_RE.finditer(lead_seg):
                        if _is_range_endpoint(lead_seg, m.start(), m.end()):
                            continue
                        val = float(m.group(1))
                        if _in_feature_range(feat, val):
                            quad_nums[feat][target_quad].append(val)
                            clause_matched_num = True

                for q_idx, (qs, qe, qk) in enumerate(scope_quads):
                    seg_end = scope_quads[q_idx + 1][0] if (q_idx + 1) < len(scope_quads) else scope_end
                    seg = clause[qe:seg_end]
                    for m in _STRICT_SIGNED_NUM_RE.finditer(seg):
                        if m.start() > 16:
                            break
                        if _is_range_endpoint(seg, m.start(), m.end()):
                            continue
                        val = float(m.group(1))
                        if _in_feature_range(feat, val):
                            quad_nums[feat][qk].append(val)
                            clause_matched_num = True
                            break

            if not clause_matched_num and len(line_feats) == 1 and no_conflict:
                feat = line_feats[0]
                for m in _STRICT_SIGNED_NUM_RE.finditer(clause):
                    if _is_range_endpoint(clause, m.start(), m.end()):
                        continue
                    val = float(m.group(1))
                    if _in_feature_range(feat, val):
                        quad_nums[feat][active_quad].append(val)
    return superlatives, quad_nums


def audit_japanese_text_facts(text: str, oracle: Mapping[str, Any]) -> dict[str, Any]:
    """Rule-based Japanese fact reader supporting signed redness (-1..1). NOT a human evaluation."""
    superlatives, quad_nums = _extract_feature_claims_from_text(text)
    comp_claims = 0
    comp_correct = 0
    num_claims = 0
    num_correct = 0
    num_abs_errs: list[float] = []
    recovered_features: set[str] = set()
    for feat in FEATURES:
        gold = oracle[feat]["argmax"]
        for pred_set in superlatives[feat]:
            if len(pred_set) != 1:
                continue
            pred_q = next(iter(pred_set))
            comp_claims += 1
            if pred_q == gold:
                comp_correct += 1
                recovered_features.add(feat)
        for q_key in QUADRANTS:
            for val in quad_nums[feat][q_key]:
                err = abs(val - float(oracle[feat]["values"][q_key]))
                num_claims += 1
                num_abs_errs.append(err)
                if err <= 0.15:
                    num_correct += 1
                    recovered_features.add(feat)
    total_claims = comp_claims + num_claims
    return {
        "reader": "automated_rule_reader_not_human",
        "redness_range": "[-1.0, 1.0]",
        "extracted_claims": total_claims,
        "claim_correct": comp_correct + num_correct,
        "comparative_claims": comp_claims,
        "comparative_correct": comp_correct,
        "numeric_claims": num_claims,
        "numeric_correct": num_correct,
        "numeric_mean_abs_error": (sum(num_abs_errs) / len(num_abs_errs)) if num_abs_errs else None,
        "fact_recovery_rate": len(recovered_features) / len(FEATURES),
        "unparseable": total_claims == 0,
    }


def audit_japanese_text_winner_recovery(text: str, oracle: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Reference-free unique-winner extraction classifying each feature into 1 of 4 statuses.

    Statuses: unique_winner | tied_winner | contradictory_winner | missing_winner.
    A constant value template across all 4 quadrants yields tied_winner (0% identifiable, 0% accurate).
    """
    superlatives, quad_nums = _extract_feature_claims_from_text(text)
    per_feature: dict[str, dict[str, Any]] = {}
    status_counts: Counter[str] = Counter()
    correct_count = 0
    unique_count = 0

    for feat in FEATURES:
        sup_set = set(superlatives[feat])
        num_winner: str | None = None
        num_tied_set: frozenset[str] | None = None
        num_status: str | None = None
        q_means: dict[str, float] = {}
        if all(len(quad_nums[feat][q]) >= 1 for q in QUADRANTS):
            for q in QUADRANTS:
                vals = quad_nums[feat][q]
                q_means[q] = sum(vals) / len(vals)
            max_v = max(q_means.values())
            winners = [q for q in QUADRANTS if math.isclose(q_means[q], max_v, rel_tol=0.0, abs_tol=1e-12)]
            if len(winners) == 1:
                num_winner = winners[0]
                num_status = "unique_winner"
            else:
                num_status = "tied_winner"
                num_tied_set = frozenset(winners)

        if len(sup_set) > 1:
            status = "contradictory_winner"
            pred_q = None
        elif len(sup_set) == 1:
            only_set = next(iter(sup_set))
            if len(only_set) == 1:
                sup_q = next(iter(only_set))
                if num_status == "unique_winner" and num_winner != sup_q:
                    status = "contradictory_winner"
                    pred_q = None
                elif num_status == "tied_winner":
                    status = "contradictory_winner"
                    pred_q = None
                else:
                    status = "unique_winner"
                    pred_q = sup_q
            elif num_status is None or (num_status == "tied_winner" and num_tied_set == only_set):
                status = "tied_winner"
                pred_q = None
            else:
                status = "contradictory_winner"
                pred_q = None
        elif num_status == "unique_winner":
            status = "unique_winner"
            pred_q = num_winner
        elif num_status == "tied_winner":
            status = "tied_winner"
            pred_q = None
        else:
            status = "missing_winner"
            pred_q = None

        status_counts[status] += 1
        is_correct: bool | None = None
        if status == "unique_winner":
            unique_count += 1
        if oracle is not None:
            is_correct = (status == "unique_winner" and pred_q == oracle[feat]["argmax"])
            if is_correct:
                correct_count += 1
        per_feature[feat] = {
            "status": status,
            "pred_winner": pred_q,
            "is_correct": is_correct,
            "numeric_quadrant_count": sum(1 for q in QUADRANTS if quad_nums[feat][q]),
        }

    n_f = len(FEATURES)
    return {
        "reader": "automated_rule_reader_not_human",
        "per_feature": per_feature,
        "unique_winner_identifiable_rate": unique_count / n_f,
        "unique_winner_accuracy": (correct_count / n_f) if oracle is not None else None,
        "conditional_winner_accuracy": (correct_count / unique_count) if (oracle is not None and unique_count > 0) else None,
        "tied_winner_rate": status_counts["tied_winner"] / n_f,
        "missing_winner_rate": status_counts["missing_winner"] / n_f,
        "contradictory_winner_rate": status_counts["contradictory_winner"] / n_f,
    }


def summarize_winner_recovery_with_receiver(
    entries: Sequence[Mapping[str, Any]],
    msg_map: Mapping[str, Mapping[str, Any]],
    records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    rec_by_key = {(r["child_id"], r["feature"]): r for r in records}
    ident_sum = 0.0
    acc_sum = 0.0
    tied_sum = 0.0
    miss_sum = 0.0
    contra_sum = 0.0
    n_total = 0
    n_unique = 0
    n_winner_correct = 0
    recv_when_correct: list[float] = []
    recv_when_not_correct: list[float] = []
    for e in entries:
        cid = e["child_id"]
        txt = msg_map[cid]["text"]
        wr = audit_japanese_text_winner_recovery(txt, e["oracles"])
        ident_sum += wr["unique_winner_identifiable_rate"]
        acc_sum += wr["unique_winner_accuracy"]
        tied_sum += wr["tied_winner_rate"]
        miss_sum += wr["missing_winner_rate"]
        contra_sum += wr["contradictory_winner_rate"]
        for feat in FEATURES:
            n_total += 1
            pf = wr["per_feature"][feat]
            if pf["status"] == "unique_winner":
                n_unique += 1
            sc = float(rec_by_key[cid, feat]["score"])
            if pf["is_correct"]:
                n_winner_correct += 1
                recv_when_correct.append(sc)
            else:
                recv_when_not_correct.append(sc)
    n_img = max(1, len(entries))
    return {
        "reader": "automated_rule_reader_not_human",
        "images": len(entries),
        "questions": n_total,
        "unique_winner_identifiable_rate": ident_sum / n_img,
        "unique_winner_accuracy": acc_sum / n_img,
        "conditional_winner_accuracy": (n_winner_correct / n_unique) if n_unique > 0 else None,
        "tied_winner_rate": tied_sum / n_img,
        "missing_winner_rate": miss_sum / n_img,
        "contradictory_winner_rate": contra_sum / n_img,
        "winner_correct_count": n_winner_correct,
        "winner_not_correct_count": len(recv_when_not_correct),
        "receiver_accuracy_when_winner_correct": (
            sum(recv_when_correct) / len(recv_when_correct) if recv_when_correct else None
        ),
        "receiver_accuracy_when_winner_not_correct": (
            sum(recv_when_not_correct) / len(recv_when_not_correct) if recv_when_not_correct else None
        ),
    }


# ---------------------------------------------------------------------------
# Baselines, macro metrics, matched-length JA pairs, linear probe, bootstrap
# ---------------------------------------------------------------------------

def evaluate_question_prior_baseline(
    dev_entries: Sequence[Mapping[str, Any]],
    eval_entries: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, str], list[dict[str, Any]]]:
    """Compute per-feature majority quadrant strictly on dev (ties broken by QUADRANTS order)."""
    if not dev_entries or not eval_entries:
        raise ValueError("dev_entries and eval_entries must be non-empty")
    prior_map: dict[str, str] = {}
    for feat in FEATURES:
        counts = Counter(e["oracles"][feat]["argmax"] for e in dev_entries)
        prior_map[feat] = max(QUADRANTS, key=lambda q: (counts[q], -QUADRANTS.index(q)))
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
                "tier": e.get("tier"),
                "feature": feat,
                "gold_quadrant": gold,
                "pred_quadrant": pred,
                "score": sc,
                "strict_valid_score": sc,
                "p0_score": sc,
                "mean_shift_score": sc,
                "flip_rate": 0.0,
                "tied": False,
                "full_vocab_top1_is_valid": True,
                "full_vocab_valid_mass": 1.0,
            })
    return prior_map, records


def compute_feature_quadrant_balanced_accuracy(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    buckets: dict[tuple[str, str], list[float]] = defaultdict(list)
    for r in records:
        buckets[(r["feature"], r["gold_quadrant"])].append(float(r["score"]))
    cell_accs: dict[str, dict[str, float | None]] = {f: {} for f in FEATURES}
    cell_counts: dict[str, dict[str, int]] = {f: {} for f in FEATURES}
    populated: list[float] = []
    for f in FEATURES:
        for q in QUADRANTS:
            vals = buckets.get((f, q), [])
            cell_counts[f][q] = len(vals)
            if vals:
                acc = sum(vals) / len(vals)
                cell_accs[f][q] = acc
                populated.append(acc)
            else:
                cell_accs[f][q] = None
    return {
        "balanced_macro_accuracy": (sum(populated) / len(populated)) if populated else None,
        "populated_cells": len(populated),
        "total_cells": len(FEATURES) * len(QUADRANTS),
        "cell_counts": cell_counts,
        "cell_accuracies": cell_accs,
    }


def evaluate_same_image_feature_contrasts(
    oracles: Sequence[Mapping[str, Any]],
    predictions: Sequence[Mapping[str, str | None]] | None = None,
) -> dict[str, Any]:
    oracle_list = list(oracles)
    if not oracle_list:
        raise ValueError("oracles must be non-empty")
    pred_list = list(predictions) if predictions is not None else None
    if pred_list is not None and len(pred_list) != len(oracle_list):
        raise ValueError("predictions length must match oracles length")
    total_decoupled_pairs = 0
    pair_both_correct = 0
    for idx, oracle in enumerate(oracle_list):
        for feat in FEATURES:
            entry = oracle[feat]
            if entry.get("tie") is True or entry.get("argmax") not in QUADRANTS:
                raise ValueError(f"Invalid oracle at [{idx}][{feat!r}]: {entry!r}")
        for i in range(len(FEATURES)):
            f1 = FEATURES[i]
            for j in range(i + 1, len(FEATURES)):
                f2 = FEATURES[j]
                if oracle[f1]["argmax"] != oracle[f2]["argmax"]:
                    total_decoupled_pairs += 1
                    if pred_list is not None:
                        pair_both_correct += int(
                            pred_list[idx][f1] == oracle[f1]["argmax"]
                            and pred_list[idx][f2] == oracle[f2]["argmax"]
                        )
    n_q = len(oracle_list) * len(FEATURES)
    has_dec = total_decoupled_pairs > 0
    out = {
        "images": len(oracle_list),
        "total_decoupled_pairs": total_decoupled_pairs,
        "has_decoupled_pairs": has_dec,
        "single_feature_shortcut_accuracy": {
            fixed: sum(o[feat]["argmax"] == o[fixed]["argmax"] for o in oracle_list for feat in FEATURES) / n_q
            for fixed in FEATURES
        },
        "constant_quadrant_accuracy": {
            quad: sum(o[feat]["argmax"] == quad for o in oracle_list for feat in FEATURES) / n_q
            for quad in QUADRANTS
        },
        "single_feature_shortcut_pair_accuracy": 0.0 if has_dec else None,
        "best_question_blind_accuracy": (
            sum(max(Counter(o[feat]["argmax"] for feat in FEATURES).values()) for o in oracle_list) / n_q
        ),
    }
    if pred_list is not None:
        out["overall_accuracy"] = (
            sum(pred_list[i][f] == oracle_list[i][f]["argmax"] for i in range(len(oracle_list)) for f in FEATURES) / n_q
        )
        out["decoupled_pair_both_correct_rate"] = (
            (pair_both_correct / total_decoupled_pairs) if has_dec else None
        )
    return out


def compute_matched_receiver_length_pairs(
    entries: Sequence[Mapping[str, Any]],
    ja_maps: Mapping[str, Mapping[str, Mapping[str, Any]]],
    arm_records: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    rel_tol: float = 0.05,
    abs_tol: int = 2,
) -> dict[str, Any]:
    """Compare free_ja vs structured_ja on images with matched receiver body token lengths."""
    results: dict[str, Any] = {}
    rec_idx = {
        name: {(r["child_id"], r["feature"]): float(r["score"]) for r in recs}
        for name, recs in arm_records.items()
    }
    for free_name, struct_name in MATCHED_JA_PAIRS:
        if free_name not in ja_maps or struct_name not in ja_maps:
            continue
        exact_ids: list[str] = []
        matched_ids: list[str] = []
        unmatched_ids: list[str] = []
        for e in entries:
            cid = e["child_id"]
            lf = int(ja_maps[free_name][cid]["receiver_body_tokens"])
            ls = int(ja_maps[struct_name][cid]["receiver_body_tokens"])
            if lf == ls:
                exact_ids.append(cid)
            tol = max(abs_tol, int(round(rel_tol * max(lf, ls))))
            if abs(lf - ls) <= tol:
                matched_ids.append(cid)
            else:
                unmatched_ids.append(cid)

        def _mean_for_ids(arm_name: str, cids: Sequence[str]) -> float | None:
            if not cids or arm_name not in rec_idx:
                return None
            vals = [rec_idx[arm_name][c, f] for c in cids for f in FEATURES]
            return sum(vals) / len(vals)

        mf = _mean_for_ids(free_name, matched_ids)
        ms = _mean_for_ids(struct_name, matched_ids)
        results[f"{struct_name}_vs_{free_name}"] = {
            "total_images": len(entries),
            "exact_equal_count": len(exact_ids),
            "matched_count": len(matched_ids),
            "unmatched_count": len(unmatched_ids),
            "tolerance_rule": f"abs_diff <= max({abs_tol}, round({rel_tol} * max(len_free, len_struct)))",
            "matched_free_accuracy": mf,
            "matched_structured_accuracy": ms,
            "matched_structured_minus_free": (ms - mf) if (ms is not None and mf is not None) else None,
            "exact_equal_free_accuracy": _mean_for_ids(free_name, exact_ids),
            "exact_equal_structured_accuracy": _mean_for_ids(struct_name, exact_ids),
        }
    return results


def fit_and_eval_linear_probe(
    train_vecs,
    train_entries: Sequence[Mapping[str, Any]],
    eval_vecs,
    eval_entries: Sequence[Mapping[str, Any]],
    *,
    ridge_alpha: float = 1.0,
) -> dict[str, Any]:
    """Dual ridge regression probe fit strictly on train internal states predicting 4x4 values."""
    import numpy as np

    x_tr = np.asarray(train_vecs, dtype=np.float64).reshape(len(train_entries), -1)
    x_ev = np.asarray(eval_vecs, dtype=np.float64).reshape(len(eval_entries), -1)
    if x_tr.shape[0] < 2 or x_ev.shape[0] < 1 or x_tr.shape[1] != x_ev.shape[1]:
        raise ValueError(f"Invalid probe shapes: train={x_tr.shape}, eval={x_ev.shape}")
    if not (np.all(np.isfinite(x_tr)) and np.all(np.isfinite(x_ev))):
        raise ValueError("Non-finite values in linear probe inputs")
    mu = x_tr.mean(axis=0)
    sd = x_tr.std(axis=0)
    sd = np.where(sd < 1e-6, 1.0, sd)
    z_tr = (x_tr - mu) / sd
    z_ev = (x_ev - mu) / sd

    def _build_y(entries):
        y = np.zeros((len(entries), len(FEATURES) * len(QUADRANTS)), dtype=np.float64)
        for i, e in enumerate(entries):
            col = 0
            for feat in FEATURES:
                for q in QUADRANTS:
                    y[i, col] = float(e["oracles"][feat]["values"][q])
                    col += 1
        return y

    y_tr = _build_y(train_entries)
    y_ev = _build_y(eval_entries)
    y_mu = y_tr.mean(axis=0)
    yc_tr = y_tr - y_mu

    # Dual ridge (exact for high-D, fast for N <= 1024).
    gram = z_tr @ z_tr.T
    n_tr = z_tr.shape[0]
    gram[np.arange(n_tr), np.arange(n_tr)] += ridge_alpha * max(1.0, float(z_tr.shape[1]))
    dual_w = np.linalg.solve(gram, yc_tr)
    pred_ev = (z_ev @ z_tr.T) @ dual_w + y_mu

    per_feat_acc: dict[str, float] = {}
    per_feat_mae: dict[str, float] = {}
    total_correct = 0
    total_q = len(eval_entries) * len(FEATURES)
    for fi, feat in enumerate(FEATURES):
        sl = slice(fi * 4, (fi + 1) * 4)
        p_block = pred_ev[:, sl]
        g_block = y_ev[:, sl]
        per_feat_mae[feat] = float(np.mean(np.abs(p_block - g_block)))
        corr = 0
        for i, e in enumerate(eval_entries):
            gold_q = e["oracles"][feat]["argmax"]
            max_v = float(np.max(p_block[i]))
            winners = [QUADRANTS[j] for j in range(4) if float(p_block[i, j]) == max_v]
            if gold_q in winners:
                corr += 1.0 / len(winners)
        per_feat_acc[feat] = corr / len(eval_entries)
        total_correct += corr
    return {
        "method": "dual_ridge_standardized_train_only",
        "ridge_alpha_scaled": float(ridge_alpha),
        "input_dim": int(x_tr.shape[1]),
        "train_n": int(x_tr.shape[0]),
        "eval_n": int(x_ev.shape[0]),
        "overall_argmax_accuracy": total_correct / total_q,
        "per_feature_argmax_accuracy": per_feat_acc,
        "per_feature_mae": per_feat_mae,
    }


def _group_by_stratum(diffs: Mapping[str, Sequence[float]], strata: Sequence[str]):
    import numpy as np

    keys = list(diffs.keys())
    if not keys:
        raise ValueError("diffs must be non-empty")
    n = len(strata)
    if n == 0:
        raise ValueError("strata must be non-empty")
    for k in keys:
        if len(diffs[k]) != n:
            raise ValueError(f"diff length mismatch for {k!r}: {len(diffs[k])} vs {n}")
    order_by_s: dict[str, list[int]] = defaultdict(list)
    for i, s in enumerate(strata):
        order_by_s[str(s)].append(i)
    ordered_idx: list[int] = []
    slices: list[tuple[int, int]] = []
    sizes: dict[str, int] = {}
    for s in sorted(order_by_s):
        start = len(ordered_idx)
        idxs = order_by_s[s]
        ordered_idx.extend(idxs)
        slices.append((start, len(ordered_idx)))
        sizes[s] = len(idxs)
    mat = np.zeros((n, len(keys)), dtype=np.float64)
    for ci, k in enumerate(keys):
        vals = diffs[k]
        for ri, orig_i in enumerate(ordered_idx):
            mat[ri, ci] = float(vals[orig_i])
    return mat, keys, sizes, slices


def _bonf_key_names(m_bonferroni: int) -> tuple[str, str]:
    if m_bonferroni == 3:
        return "lower98_33", "upper98_33"
    alpha_bonf = 0.05 / m_bonferroni
    pct = f"{round(100.0 * (1.0 - alpha_bonf), 2):.2f}".rstrip("0").rstrip(".").replace(".", "_")
    return f"lower{pct}", f"upper{pct}"


def stratified_paired_bootstrap_bonferroni(
    diffs: Mapping[str, Sequence[float]],
    strata: Sequence[str],
    *,
    primary_keys: Sequence[str] = (),
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
    m_bonferroni: int = 3,
) -> dict[str, Any]:
    import numpy as np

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
        bonf_lo_key, bonf_hi_key = _bonf_key_names(m_bonferroni)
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
        "bonf_lower_key": bonf_lo_key,
        "bonf_upper_key": bonf_hi_key,
        "differences": out,
    }


def compute_v6_eligibility(
    bootstrap_doc: Mapping[str, Any],
    *,
    start_conditions_met: bool,
) -> dict[str, Any]:
    """Compute V6 transition eligibility (separate from beating best_ja)."""
    diffs = bootstrap_doc["differences"]
    m_b = int(bootstrap_doc["m_bonferroni"])
    lo_key = bootstrap_doc.get("bonf_lower_key") or (_bonf_key_names(m_b)[0] if m_b > 1 else "lower95")
    d_none = diffs["best_decoder_minus_none"]
    d_swap = diffs["best_decoder_minus_swapped"]
    d_ja = diffs["best_decoder_minus_best_ja"]
    none_ok = (float(d_none["mean"]) >= 0.10) and (float(d_none[lo_key]) > 0.0)
    swap_ok = (float(d_swap["mean"]) >= 0.10) and (float(d_swap[lo_key]) > 0.0)
    ja_ok = (float(d_ja["mean"]) >= 0.05) and (float(d_ja[lo_key]) > 0.0)
    eligible = bool(start_conditions_met and none_ok and swap_ok)
    beats_ja = bool(eligible and ja_ok)
    return {
        "start_conditions_met": bool(start_conditions_met),
        "m_bonferroni": m_b,
        "ci_lower_key_used": lo_key,
        "beats_none_by_10pt_bonf_gt_0": bool(none_ok),
        "beats_swapped_by_10pt_bonf_gt_0": bool(swap_ok),
        "eligible_for_v6": eligible,
        "beats_best_ja_by_5pt_bonf_gt_0": bool(ja_ok),
        "beats_best_ja_separate_criterion": beats_ja,
    }


def build_cross_parent_donor_map(entries: Sequence[Mapping[str, Any]], seed: int = TRAIN_SEED) -> dict[str, str]:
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


def _record_strict_valid_score(r: Mapping[str, Any]) -> float:
    if "strict_valid_score" in r:
        return float(r["strict_valid_score"])
    return float(r["score"]) if r.get("full_vocab_top1_is_valid") else 0.0


def _parent_scores_from_records(
    records: Sequence[Mapping[str, Any]], *, strict_valid: bool = False
) -> dict[str, dict[str, Any]]:
    score_fn = _record_strict_valid_score if strict_valid else (lambda x: float(x["score"]))
    by_parent: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for r in records:
        by_parent[r["parent_id"]].append(r)
    out = {}
    for pid, items in sorted(by_parent.items()):
        out[pid] = {
            "stratum": items[0]["stratum"],
            "tier": items[0].get("tier"),
            "mean_score": sum(score_fn(x) for x in items) / len(items),
            "by_feature": {
                f: sum(score_fn(x) for x in items if x["feature"] == f) / max(1, sum(x["feature"] == f for x in items))
                for f in FEATURES
            },
        }
    return out


def _summarize_arm_records(
    records: Sequence[Mapping[str, Any]],
    entries_by_id: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    overall = sum(float(r["score"]) for r in records) / len(records)
    per_feat = {}
    for feat in FEATURES:
        sub = [r for r in records if r["feature"] == feat]
        per_feat[feat] = sum(float(r["score"]) for r in sub) / len(sub)
    by_tier: dict[str, float] = {}
    for t in TIERS:
        sub = [r for r in records if (r.get("tier") or entries_by_id[r["child_id"]].get("tier")) == t]
        if sub:
            by_tier[t] = sum(float(r["score"]) for r in sub) / len(sub)
    preds_by_img: dict[str, dict[str, str | None]] = defaultdict(dict)
    for r in records:
        preds_by_img[r["child_id"]][r["feature"]] = r["pred_quadrant"]
    ordered_ids = sorted(preds_by_img)
    contrast = evaluate_same_image_feature_contrasts(
        [entries_by_id[cid]["oracles"] for cid in ordered_ids],
        [preds_by_img[cid] for cid in ordered_ids],
    )
    pmap = _parent_scores_from_records(records)
    pmap_strict = _parent_scores_from_records(records, strict_valid=True)
    return {
        "questions": len(records),
        "images": len(ordered_ids),
        "parents": len(pmap),
        "accuracy": overall,
        "parent_mean_accuracy": sum(v["mean_score"] for v in pmap.values()) / len(pmap),
        "strict_valid_accuracy": sum(_record_strict_valid_score(r) for r in records) / len(records),
        "strict_valid_parent_mean_accuracy": sum(v["mean_score"] for v in pmap_strict.values()) / len(pmap_strict),
        "p0_accuracy": sum(float(r["p0_score"]) for r in records) / len(records),
        "mean_shift_accuracy": sum(float(r["mean_shift_score"]) for r in records) / len(records),
        "cross_shift_flip_rate": sum(float(r["flip_rate"]) for r in records) / len(records),
        "full_vocab_top1_is_valid_rate": sum(bool(r["full_vocab_top1_is_valid"]) for r in records) / len(records),
        "mean_full_vocab_valid_mass": sum(float(r["full_vocab_valid_mass"]) for r in records) / len(records),
        "per_feature_accuracy": per_feat,
        "per_tier_accuracy": by_tier,
        "balanced_4x4_macro": compute_feature_quadrant_balanced_accuracy(records),
        "same_image_feature_contrasts": contrast,
    }


def _message_variant(
    tok,
    gen_rec: Mapping[str, Any] | None,
    *,
    token_limit: int | None = None,
    byte_limit: int | None = None,
    eos_token_ids: Sequence[int] = (),
) -> dict[str, Any] | None:
    """Build delivery variant separating sender generated tokens from receiver body tokens."""
    if gen_rec is None:
        return None
    raw_ids = [int(x) for x in gen_rec["token_ids"]]
    eos_set = set(int(x) for x in eos_token_ids)
    sender_ended_with_eos = (gen_rec.get("stop_reason") == "eos") or bool(raw_ids and raw_ids[-1] in eos_set)
    sender_gen_len = int(gen_rec.get("generated_tokens", len(raw_ids)))
    # Strip trailing EOS when computing body text / token length for receiver delivery.
    body_raw_ids = raw_ids[:-1] if (raw_ids and raw_ids[-1] in eos_set) else raw_ids

    sender_stop = str(gen_rec.get("stop_reason", "unknown"))
    hit_generation_limit = (sender_stop == "max_new_tokens")
    if token_limit is not None:
        ids = body_raw_ids[:token_limit]
        text = tok.decode(ids, skip_special_tokens=True)
        sender_body_stripped = len(body_raw_ids) > token_limit
        wire_bytes_truncated = False
        body_truncated = sender_body_stripped or (
            len(raw_ids) >= token_limit and sender_stop != "eos"
        )
        reached = len(body_raw_ids) >= token_limit
        stop = "max_new_tokens" if body_truncated else sender_stop
    elif byte_limit is not None:
        full_text = gen_rec["text"]
        text, _ = truncate_utf8_bytes(full_text, byte_limit)
        ids = tok.encode(text, add_special_tokens=False)
        raw_b = len(full_text.encode("utf-8"))
        sender_body_stripped = raw_b > byte_limit
        wire_bytes_truncated = sender_body_stripped
        body_truncated = sender_body_stripped
        reached = raw_b >= byte_limit
        stop = "byte_limit" if body_truncated else sender_stop
    else:
        ids = body_raw_ids
        text = gen_rec["text"]
        sender_body_stripped = False
        wire_bytes_truncated = False
        body_truncated = hit_generation_limit
        reached = body_truncated
        stop = sender_stop

    receiver_body_ids = tok.encode(text, add_special_tokens=False) if text else []
    utf8_b = len(text.encode("utf-8"))
    return {
        "text": text,
        "token_limit": token_limit,
        "byte_limit": byte_limit,
        "sender_generated_token_ids_len": sender_gen_len,
        "sender_ended_with_eos": bool(sender_ended_with_eos),
        "sender_stop_reason": sender_stop,
        "generated_tokens": sender_gen_len,
        "sent_tokens": len(ids),
        "receiver_body_tokens": len(receiver_body_ids),
        "receiver_read_tokens": len(receiver_body_ids),
        "hit_generation_limit": bool(hit_generation_limit),
        "sender_body_stripped": bool(sender_body_stripped),
        "wire_bytes_truncated": bool(wire_bytes_truncated),
        "body_truncated_for_delivery": bool(body_truncated),
        "receiver_clipped": bool(sender_body_stripped),
        "receiver_truncated": bool(body_truncated),
        "reached_limit": bool(reached),
        "stop_reason": stop,
        "sent_utf8_bytes": utf8_b,
        "utf8_bytes": utf8_b,
        "token_id_bytes": len(receiver_body_ids) * 4,
        "wire_bits": utf8_b * 8,
        "sender_forward_calls": int(gen_rec.get("sender_forward_calls", 1)),
    }


def _summarize_message_map(m_map: Mapping[str, Mapping[str, Any]], receiver_total_lens: Sequence[int] | None = None) -> dict[str, Any]:
    n = max(1, len(m_map))
    vals = list(m_map.values())
    return {
        "count": len(vals),
        "mean_sender_generated_token_ids_len": sum(v["sender_generated_token_ids_len"] for v in vals) / n,
        "sender_eos_rate": sum(bool(v["sender_ended_with_eos"]) for v in vals) / n,
        "mean_sent_tokens": sum(v["sent_tokens"] for v in vals) / n,
        "mean_receiver_body_tokens": sum(v["receiver_body_tokens"] for v in vals) / n,
        "receiver_total_input_tokens_mean": (
            (sum(receiver_total_lens) / len(receiver_total_lens)) if receiver_total_lens else None
        ),
        "mean_utf8_bytes": sum(v["sent_utf8_bytes"] for v in vals) / n,
        "mean_wire_bits": sum(v["wire_bits"] for v in vals) / n,
        "max_utf8_bytes": max((v["sent_utf8_bytes"] for v in vals), default=0),
        "hit_generation_limit_rate": sum(
            bool(v.get("hit_generation_limit", v.get("sender_stop_reason") == "max_new_tokens")) for v in vals
        ) / n,
        "sender_body_stripped_rate": sum(bool(v.get("sender_body_stripped", False)) for v in vals) / n,
        "wire_bytes_truncated_rate": sum(bool(v.get("wire_bytes_truncated", False)) for v in vals) / n,
        "body_truncated_rate": sum(bool(v["body_truncated_for_delivery"]) for v in vals) / n,
        "truncated_rate": sum(bool(v["body_truncated_for_delivery"]) for v in vals) / n,
        "eos_stop_rate": sum(v["stop_reason"] == "eos" for v in vals) / n,
        "limit_stop_rate": sum(v["stop_reason"] in ("max_new_tokens", "byte_limit") for v in vals) / n,
        "mean_sender_forward_calls": sum(v["sender_forward_calls"] for v in vals) / n,
    }


# ---------------------------------------------------------------------------
# Model-agnostic Qwen3.5 & Gemma4Unified runtime layer
# ---------------------------------------------------------------------------

def is_qwen35_model(model) -> bool:
    mtype = str(getattr(model.config, "model_type", "")).lower()
    cname = model.__class__.__name__.lower()
    return ("qwen3_5" in mtype) or ("qwen3_5" in cname)


def is_gemma4_model(model) -> bool:
    mtype = str(getattr(model.config, "model_type", "")).lower()
    cname = model.__class__.__name__.lower()
    return ("gemma4" in mtype) or ("gemma4" in cname)


def reset_model_state(model) -> None:
    """Clear mutable model-level cross-call state (Qwen3.5 rope_deltas)."""
    inner = getattr(model, "model", model)
    if hasattr(inner, "rope_deltas"):
        inner.rope_deltas = None


def get_embed_scale(model) -> float:
    emb_layer = model.get_input_embeddings()
    return float(getattr(emb_layer, "scalar_embed_scale", 1.0))


def get_scaled_emb_rms(model) -> float:
    import torch

    emb_layer = model.get_input_embeddings()
    scale = get_embed_scale(model)
    with torch.inference_mode():
        w = emb_layer.weight.float() * scale
        return float(w.pow(2).mean().sqrt().item())


def make_text_position_ids(model, batch_size: int, seq_len: int, device):
    """Build explicit text-only position_ids matching the model's forward contract."""
    import torch

    base = torch.arange(seq_len, dtype=torch.long, device=device)
    if is_qwen35_model(model):
        # Qwen3_5TextModel accepts 4 rows: [text, temporal, height, width].
        return base.view(1, 1, -1).expand(4, batch_size, -1)
    return base.unsqueeze(0).expand(batch_size, -1)


def forward_last_logits(
    model,
    *,
    input_ids=None,
    inputs_embeds=None,
    attention_mask=None,
    position_ids=None,
    pixel_values=None,
    image_grid_thw=None,
    image_position_ids=None,
    mm_token_type_ids=None,
    use_grad: bool = False,
):
    """Run model(..., logits_to_keep=1, use_cache=False) so softcapping always applies."""
    import torch

    reset_model_state(model)
    ctx = nullcontext() if use_grad else torch.inference_mode()
    kwargs: dict[str, Any] = {
        "input_ids": input_ids,
        "inputs_embeds": inputs_embeds,
        "attention_mask": attention_mask,
        "position_ids": position_ids,
        "pixel_values": pixel_values,
        "mm_token_type_ids": mm_token_type_ids,
        "cache": None,
        "use_cache": False,
        "logits_to_keep": 1,
        "return_dict": True,
    }
    if is_gemma4_model(model):
        kwargs["image_position_ids"] = image_position_ids
    else:
        kwargs["image_grid_thw"] = image_grid_thw
    with ctx:
        out = model(**kwargs)
        logits = out.logits[:, -1, :].float()
    return logits


def render_chat(processor, messages: list[dict[str, Any]], *, add_generation_prompt: bool = True) -> str:
    return processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=add_generation_prompt,
        enable_thinking=False,
    )


def get_forbidden_template_token_ids(model, processor=None) -> set[int]:
    cfg = model.config
    tcfg = getattr(cfg, "text_config", cfg)
    ids: set[int] = set()
    for obj in (cfg, tcfg):
        for attr in (
            "image_token_id", "video_token_id", "audio_token_id",
            "vision_start_token_id", "vision_end_token_id",
            "boi_token_id", "eoi_token_id", "boa_token_id", "eoa_token_index",
            "pad_token_id", "bos_token_id", "eos_token_id",
        ):
            val = getattr(obj, attr, None)
            if type(val) is int:
                ids.add(val)
            elif isinstance(val, (list, tuple)):
                ids.update(int(v) for v in val if type(v) is int)
    if processor is not None:
        tok = getattr(processor, "tokenizer", processor)
        ids.update(int(x) for x in getattr(tok, "all_special_ids", ()) if type(x) is int)
        for attr in ("eos_token_id", "pad_token_id", "bos_token_id"):
            val = getattr(tok, attr, None)
            if type(val) is int:
                ids.add(val)
        unk = getattr(tok, "unk_token_id", None)
        for marker in _TEMPLATE_MARKER_STRINGS:
            if hasattr(tok, "convert_tokens_to_ids"):
                tid = tok.convert_tokens_to_ids(marker)
                if type(tid) is int and tid >= 0 and tid != unk:
                    ids.add(tid)
    return ids


def resolve_post_image_tail_indices(
    input_ids_1d: Sequence[int],
    tok,
    *,
    prompt_text: str = POST_IMAGE_TAIL_PROMPT,
    tail_text: str = POST_IMAGE_TAIL_SUFFIX,
    n_tail: int = 4,
    image_token_id: int,
    forbidden_ids: set[int],
    vision_boundary_ids: set[int] = frozenset(),
) -> list[int]:
    """Locate exact contiguous prompt-matched tail token indices after last image token.

    Strictly excludes thinking markers, turn-end markers, assistant headers, and special tokens.
    """
    seq = [int(x) for x in input_ids_1d]
    img_positions = [i for i, tid in enumerate(seq) if tid == int(image_token_id)]
    if not img_positions:
        raise ValueError("No image_token_id found in input_ids")
    search_start = img_positions[-1] + 1
    while search_start < len(seq) and seq[search_start] in vision_boundary_ids:
        search_start += 1
    stop_idx = len(seq)
    for i in range(search_start, len(seq)):
        if seq[i] in forbidden_ids:
            stop_idx = i
            break
    span = seq[search_start:stop_idx]
    if len(span) < n_tail:
        raise ValueError(
            f"Post-image user prompt span too short ({len(span)} < {n_tail}) before forbidden/template token"
        )

    candidates: list[list[int]] = []
    tail_ids = [int(x) for x in tok.encode(tail_text, add_special_tokens=False)]
    if len(tail_ids) == n_tail:
        candidates.append(tail_ids)
    full_prompt_ids = [int(x) for x in tok.encode(prompt_text, add_special_tokens=False)]
    if len(full_prompt_ids) >= n_tail:
        cand = full_prompt_ids[-n_tail:]
        if cand not in candidates:
            candidates.append(cand)

    matched: list[int] | None = None
    for pat in candidates:
        hits = [
            search_start + j
            for j in range(0, len(span) - n_tail + 1)
            if span[j:j + n_tail] == pat
        ]
        if len(hits) == 1:
            start = hits[0]
            matched = list(range(start, start + n_tail))
            break
        if len(hits) > 1:
            raise ValueError(f"Ambiguous post-image tail match ({len(hits)} occurrences)")

    if matched is None:
        raise ValueError(
            f"Failed to locate contiguous prompt-matched tail ({n_tail} tokens) strictly after image "
            f"and before template/thinking markers; span_len={len(span)}"
        )
    if len(matched) != n_tail:
        raise ValueError(f"Tail index count mismatch: {len(matched)} vs {n_tail}")
    for idx in matched:
        if seq[idx] in forbidden_ids:
            raise ValueError(f"Matched tail index {idx} contains forbidden token {seq[idx]}")
    return matched


def _get_vision_boundary_ids(model) -> set[int]:
    cfg = model.config
    out: set[int] = set()
    for attr in ("vision_end_token_id", "eoi_token_id", "vision_start_token_id", "boi_token_id"):
        val = getattr(cfg, attr, None)
        if type(val) is int:
            out.add(val)
    return out


def extract_sender_signals(
    model,
    processor,
    batch: Mapping[str, Any],
    layer_indices_1based: Sequence[int],
    grid_spec: Mapping[str, Any],
    *,
    tail_indices: Sequence[int] | None = None,
    n_tail: int = 4,
    prompt_text: str = POST_IMAGE_TAIL_PROMPT,
    tail_text: str = POST_IMAGE_TAIL_SUFFIX,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Capture pre-norm decoder layer outputs via register_forward_hook and remove hooks in finally."""
    import torch

    cfg = model.config
    ids = batch["input_ids"]
    if ids.ndim != 2 or int(ids.shape[0]) != 1:
        raise ValueError(f"Expected single-item batch (1, T), got {tuple(ids.shape)}")
    grid_hw = (int(grid_spec["grid_hw"][0]), int(grid_spec["grid_hw"][1]))
    valid_expected = int(grid_spec["valid_image_tokens"])
    pad_expected = int(grid_spec.get("padding_image_tokens", 0))
    cuts_4x4 = tuple(int(c) for c in grid_spec["cuts_4x4"])
    cuts_2x2 = tuple(int(c) for c in grid_spec["cuts_2x2"])

    img_mask = ids == int(cfg.image_token_id)
    valid_actual = int(img_mask.sum().item())
    if valid_actual != valid_expected:
        raise ValueError(f"valid_image_tokens mismatch: got {valid_actual}, expected {valid_expected}")
    pad_actual = 0
    if is_gemma4_model(model):
        pos_ids_img = batch["image_position_ids"]
        valid_pos = int((pos_ids_img[0] != -1).all(dim=-1).sum().item())
        pad_actual = int(pos_ids_img.shape[1]) - valid_pos
        if valid_pos != valid_expected or pad_actual != pad_expected:
            raise ValueError(
                f"Gemma4 image_position_ids count mismatch: valid={valid_pos}/{valid_expected}, "
                f"pad={pad_actual}/{pad_expected}"
            )
    else:
        grid_thw = batch["image_grid_thw"]
        merge = int(cfg.vision_config.spatial_merge_size)
        if int(grid_thw.prod().item()) // (merge ** 2) != valid_expected:
            raise ValueError(
                f"Qwen3.5 image_grid_thw {grid_thw.tolist()} disagrees with expected valid tokens {valid_expected}"
            )

    if tail_indices is None:
        forbidden = get_forbidden_template_token_ids(model, processor)
        tok = processor.tokenizer if processor is not None else None
        if tok is None:
            raise ValueError("tail_indices must be provided when processor is None")
        tail_idx_list = resolve_post_image_tail_indices(
            ids[0].tolist(),
            tok,
            prompt_text=prompt_text,
            tail_text=tail_text,
            n_tail=n_tail,
            image_token_id=int(cfg.image_token_id),
            forbidden_ids=forbidden,
            vision_boundary_ids=_get_vision_boundary_ids(model),
        )
    else:
        tail_idx_list = [int(i) for i in tail_indices]
        if len(tail_idx_list) != n_tail:
            raise ValueError(f"Expected {n_tail} tail indices, got {len(tail_idx_list)}")

    lm_layers = model.model.language_model.layers
    for l1 in layer_indices_1based:
        if not (1 <= int(l1) <= len(lm_layers)):
            raise ValueError(f"Capture layer {l1} out of range [1, {len(lm_layers)}]")

    img_pos_1d = img_mask[0].nonzero(as_tuple=False).squeeze(-1)
    tail_pos_t = torch.tensor(tail_idx_list, dtype=torch.long, device=ids.device)
    captured_img: dict[int, Any] = {}
    captured_tail: dict[int, Any] = {}
    handles = []

    def _make_hook(l1: int):
        def _hook(_module, _inp, output):
            h = output[0] if isinstance(output, tuple) else output
            captured_img[l1] = h[0, img_pos_1d, :].detach().cpu()
            captured_tail[l1] = h[0, tail_pos_t, :].detach().cpu()
        return _hook

    try:
        for l1 in layer_indices_1based:
            handles.append(lm_layers[int(l1) - 1].register_forward_hook(_make_hook(int(l1))))
        reset_model_state(model)
        with torch.inference_mode():
            out = model.model(
                **batch,
                output_hidden_states=False,
                use_cache=False,
                return_dict=True,
            )
            pooler = out.image_outputs.pooler_output[0].detach().cpu()
            last_h = out.last_hidden_state[0].detach().cpu()
    finally:
        for h in handles:
            h.remove()

    if tuple(pooler.shape) != (valid_expected, int(cfg.text_config.hidden_size)):
        raise ValueError(f"Unexpected pooler_output shape: {tuple(pooler.shape)}")
    if not bool(torch.isfinite(pooler).all().item()):
        raise ValueError("Non-finite values in vision pooler_output")

    d_dim = int(cfg.text_config.hidden_size)
    signals: dict[str, Any] = {
        "vision_input_4x4": pool_spatial_grid(pooler, grid_hw, cuts_4x4),
    }
    for l1 in layer_indices_1based:
        l1 = int(l1)
        if l1 not in captured_img or l1 not in captured_tail:
            raise RuntimeError(f"Hook failed to capture layer {l1}")
        signals[f"decoder_layer{l1}_4x4"] = pool_spatial_grid(captured_img[l1], grid_hw, cuts_4x4)
    signals["decoder_4layer_2x2"] = torch.cat(
        [pool_spatial_grid(captured_img[int(l1)], grid_hw, cuts_2x2) for l1 in layer_indices_1based],
        dim=0,
    )
    signals["post_image_tail_4x4"] = torch.cat(
        [captured_tail[int(l1)] for l1 in layer_indices_1based],
        dim=0,
    )
    n_4x4 = (len(cuts_4x4) - 1) ** 2
    n_4x2 = len(layer_indices_1based) * ((len(cuts_2x2) - 1) ** 2)
    n_tail_tot = len(layer_indices_1based) * n_tail
    expected_rows = {
        "vision_input_4x4": n_4x4,
        **{f"decoder_layer{int(l1)}_4x4": n_4x4 for l1 in layer_indices_1based},
        "decoder_4layer_2x2": n_4x2,
        "post_image_tail_4x4": n_tail_tot,
    }
    for k, t in signals.items():
        if tuple(t.shape) != (expected_rows[k], d_dim) or not bool(torch.isfinite(t).all().item()):
            raise ValueError(f"Invalid extracted signal {k!r}: shape={tuple(t.shape)}, expected=({expected_rows[k]}, {d_dim})")

    last_l1 = int(layer_indices_1based[-1])
    pre_vs_post_norm_diff = None
    if last_l1 == len(lm_layers):
        post_tail = last_h[tail_pos_t.cpu(), :].float()
        pre_tail = captured_tail[last_l1].float()
        pre_vs_post_norm_diff = float((pre_tail - post_tail).abs().max().item())

    meta = {
        "grid_hw": list(grid_hw),
        "valid_image_tokens": valid_actual,
        "padding_image_tokens": pad_actual,
        "layer_indices_1based": [int(x) for x in layer_indices_1based],
        "tail_extraction_mode": "prompt_matched_v2",
        "tail_indices": tail_idx_list,
        "tail_token_ids": [int(ids[0, i].item()) for i in tail_idx_list],
        "pre_norm_hook": True,
        "last_layer_pre_vs_post_norm_max_abs_diff": pre_vs_post_norm_diff,
    }
    return signals, meta


def _build_slot_receiver_ids(
    tok,
    cfg,
    slot_token_id: int,
    n_slots: int,
    question_text: str,
    prefix_text: str = RECEIVER_PREFIX,
    suffix_text: str = RECEIVER_SUFFIX,
) -> tuple[list[int], int, int]:
    if SLOT_MARKER in prefix_text or SLOT_MARKER in suffix_text or SLOT_MARKER in question_text:
        raise ValueError("SLOT_MARKER collided with prompt content")
    chat = [{"role": "user", "content": prefix_text + SLOT_MARKER + suffix_text + question_text}]
    rendered = tok.apply_chat_template(
        chat, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    parts = rendered.split(SLOT_MARKER)
    if len(parts) != 2:
        raise ValueError(f"Expected 1 SLOT_MARKER after chat template, got {len(parts) - 1}")
    left_ids = tok.encode(parts[0], add_special_tokens=False)
    right_ids = tok.encode(parts[1], add_special_tokens=False)
    ids = [*left_ids, *([int(slot_token_id)] * n_slots), *right_ids]
    s0, s1 = len(left_ids), len(left_ids) + n_slots
    if ids[s0:s1] != [int(slot_token_id)] * n_slots or ids.count(int(slot_token_id)) != n_slots:
        raise ValueError("Slot span or count mismatch")
    if int(cfg.image_token_id) in ids or int(cfg.video_token_id) in ids:
        raise ValueError("Forbidden image/video token inside receiver prompt")
    return ids, s0, s1


def _select_slot_token_id(model, processor=None) -> int:
    forbidden = get_forbidden_template_token_ids(model, processor)
    if processor is None:
        for cand in (10, 11, 12, 13, 14, 15, 20, 21):
            if cand not in forbidden:
                return cand
        raise ValueError("No non-special slot token available for tiny model")
    tok = processor.tokenizer
    used_text = (
        RECEIVER_PREFIX + RECEIVER_SUFFIX + ANSWER_INSTRUCTION
        + "".join(SYMBOLS) + "".join(ja for _, ja in QUADRANTS_JA) + "".join(FEATURE_JA.values())
    )
    for cand in ("□", "◆", "※", "◇", "Z", "X", "あ"):
        if cand in used_text:
            continue
        enc = tok.encode(cand, add_special_tokens=False)
        if len(enc) == 1 and type(enc[0]) is int and enc[0] not in forbidden:
            return enc[0]
    raise ValueError("Failed to find regular single-token slot placeholder")


def _encode_image_batch(processor, rgb, prompt_text: str, device: str):
    chat = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt_text}]}]
    rendered = render_chat(processor, chat, add_generation_prompt=True)
    batch = processor(text=[rendered], images=[rgb], return_tensors="pt")
    return {k: v.to(device) if hasattr(v, "to") else v for k, v in batch.items()}


def _load_png_verified(image_dir: Path, entry: Mapping[str, Any]):
    from PIL import Image

    path = image_dir / entry["image_filename"]
    if not path.is_file():
        raise FileNotFoundError(path)
    exp_sha = entry.get("image_sha256")
    exp_rgb_sha = entry.get("rgb_sha256")
    has_exp_rgb = isinstance(exp_rgb_sha, str) and bool(exp_rgb_sha)
    file_sha = _sha256_file(path) if exp_sha else None
    side = int(entry["resolution"])
    with Image.open(path) as im:
        rgb = im.convert("RGB")
        if rgb.size != (side, side):
            raise ValueError(f"Expected {side}x{side} PNG for {entry['child_id']!r}, got {rgb.size}")
        if has_exp_rgb:
            got_rgb_sha = _sha256_bytes(rgb.tobytes())
            if got_rgb_sha != exp_rgb_sha:
                raise ValueError(
                    f"Image RGB SHA-256 mismatch for {entry['child_id']!r}/{entry['task']!r}: "
                    f"got {got_rgb_sha}, expected {exp_rgb_sha} ({path})"
                )
        elif exp_sha and file_sha != exp_sha:
            raise ValueError(f"Image SHA-256 mismatch for {entry['child_id']!r}/{entry['task']!r}: {path}")
        return rgb.copy()


def _synthetic_textured_canvas(side: int):
    import numpy as np

    yy, xx = np.indices((side, side))
    checker = np.where((((yy // 8) + (xx // 8)) % 2) == 0, 72, 184)
    ramp = (yy * 32) // side + (xx * 32) // side
    gray = np.clip(checker + ramp - 16, 0, 255).astype(np.uint8)
    return np.repeat(gray[..., None], 3, axis=-1)


def _corner_boxes(side: int) -> dict[str, tuple[slice, slice]]:
    box = 160 if side >= 768 else 96
    return {
        "top_left": (slice(0, box), slice(0, box)),
        "top_right": (slice(0, box), slice(side - box, side)),
        "bottom_left": (slice(side - box, side), slice(0, box)),
        "bottom_right": (slice(side - box, side), slice(side - box, side)),
    }


def _argmax_and_margin(norms, *, strict: bool = True) -> tuple[int, float]:
    ranked = sorted(enumerate(norms.tolist()), key=lambda kv: kv[1], reverse=True)
    idx0, val0 = ranked[0]
    _, val1 = ranked[1]
    if strict and val0 <= val1:
        raise ValueError(f"Non-strict L2-diff argmax tie: top1={val0}, top2={val1}")
    return idx0, float(val0 - val1)


# ---------------------------------------------------------------------------
# V5-06 Preflight (real & tiny CPU verification)
# ---------------------------------------------------------------------------

def _verify_cross_call_b_invariance(
    model,
    batch_a1: Mapping[str, Any],
    batch_a2: Mapping[str, Any],
    recv_base_emb,
    slot_start: int,
    slot_end: int,
    fixed_signal,
    recv_mask,
    recv_pos,
    eos_ids: Sequence[int],
) -> dict[str, Any]:
    """Verify A image changes (forward AND generate with cache=None) leave B logits bit-identical."""
    import torch

    inj_emb = inject_slots(recv_base_emb, slot_start, slot_end, fixed_signal)

    def _run_a_forward(b):
        reset_model_state(model)
        with torch.inference_mode():
            _ = model.model(**b, output_hidden_states=False, use_cache=False, return_dict=True)

    def _run_a_generate(b):
        reset_model_state(model)
        gen_kwargs = {
            **b,
            "do_sample": False,
            "max_new_tokens": 4,
            "cache": None,
            "use_cache": True,
        }
        if eos_ids:
            gen_kwargs["eos_token_id"] = list(eos_ids)
        with torch.inference_mode():
            _ = model.generate(**gen_kwargs)

    def _run_b():
        return forward_last_logits(
            model,
            inputs_embeds=inj_emb,
            attention_mask=recv_mask,
            position_ids=recv_pos,
            mm_token_type_ids=None,
            use_grad=False,
        )

    _run_a_forward(batch_a1)
    lg_f1 = _run_b()
    _run_a_forward(batch_a2)
    lg_f2 = _run_b()
    fwd_diff = float((lg_f1 - lg_f2).abs().max().item())

    _run_a_generate(batch_a1)
    lg_g1 = _run_b()
    _run_a_generate(batch_a2)
    lg_g2 = _run_b()
    gen_diff = float((lg_g1 - lg_g2).abs().max().item())
    fwd_vs_gen_diff = float((lg_f1 - lg_g1).abs().max().item())

    if fwd_diff != 0.0 or gen_diff != 0.0 or fwd_vs_gen_diff != 0.0:
        raise ValueError(
            f"Cross-call A->B isolation failed: fwd_diff={fwd_diff}, "
            f"gen_diff={gen_diff}, fwd_vs_gen_diff={fwd_vs_gen_diff}"
        )
    return {
        "after_a_forward_max_abs_logit_diff": fwd_diff,
        "after_a_generate_max_abs_logit_diff": gen_diff,
        "forward_vs_generate_max_abs_logit_diff": fwd_vs_gen_diff,
        "passed": True,
    }


def _verify_injection_and_isolation_core(
    model,
    batch_a1: Mapping[str, Any],
    batch_a2: Mapping[str, Any],
    layer_indices_1based: Sequence[int],
    grid_spec: Mapping[str, Any],
    *,
    processor=None,
    device: str = "cpu",
    n_slots: int = 16,
    tail_indices: Sequence[int] | None = None,
    eos_ids: Sequence[int] = (),
) -> dict[str, Any]:
    import torch

    cfg = model.config
    slot_id = _select_slot_token_id(model, processor)
    sig1, meta1 = extract_sender_signals(
        model, processor, batch_a1, layer_indices_1based, grid_spec,
        tail_indices=tail_indices, n_tail=4,
    )
    sig2, _ = extract_sender_signals(
        model, processor, batch_a2, layer_indices_1based, grid_spec,
        tail_indices=tail_indices, n_tail=4,
    )
    if processor is None:
        prefix_ids = [7, 8]
        suffix_ids = [9]
        recv_list = [*prefix_ids, *([slot_id] * n_slots), *suffix_ids]
        slot_start, slot_end = len(prefix_ids), len(prefix_ids) + n_slots
    else:
        qt, _ = build_feature_question("redness", 0)
        recv_list, slot_start, slot_end = _build_slot_receiver_ids(
            processor.tokenizer, cfg, slot_id, n_slots, qt
        )
    recv_ids = torch.tensor([recv_list], dtype=torch.long, device=device)
    recv_mask = torch.ones_like(recv_ids)
    recv_pos = make_text_position_ids(model, 1, len(recv_list), device)
    emb_layer = model.get_input_embeddings()
    with torch.inference_mode():
        base_emb = emb_layer(recv_ids)
        orig_slots = base_emb[0, slot_start:slot_end, :]
        reinjected = inject_slots(base_emb, slot_start, slot_end, orig_slots)
        if not torch.equal(reinjected, base_emb):
            raise ValueError("inject_slots exact identity failed")
        row_offsets = (torch.arange(n_slots, device=device, dtype=torch.float32) + 101.0).unsqueeze(1)
        probe_vals = row_offsets.expand(n_slots, int(cfg.text_config.hidden_size)).to(dtype=base_emb.dtype)
        probed = inject_slots(base_emb, slot_start, slot_end, probe_vals)
        if (not torch.equal(probed[:, :slot_start, :], base_emb[:, :slot_start, :])
                or not torch.equal(probed[:, slot_end:, :], base_emb[:, slot_end:, :])
                or not torch.equal(probed[0, slot_start:slot_end, :], probe_vals)):
            raise ValueError("inject_slots placement or boundary preservation failed")

        lg_ids = forward_last_logits(
            model, input_ids=recv_ids, attention_mask=recv_mask, position_ids=recv_pos, mm_token_type_ids=None
        )
        lg_emb_id = forward_last_logits(
            model, inputs_embeds=base_emb, attention_mask=recv_mask, position_ids=recv_pos, mm_token_type_ids=None
        )
        id_diff = float((lg_ids - lg_emb_id).abs().max().item())

        # Check BF16 round-trip cast safety at boundary values.
        s_dec1 = sig1["post_image_tail_4x4"]
        s_dec2 = sig2["post_image_tail_4x4"]
        s_vm1 = sig1["vision_input_4x4"]
        s_vm2 = sig2["vision_input_4x4"]
        if n_slots != 16:
            s_dec1, s_dec2 = s_dec1[:n_slots], s_dec2[:n_slots]
            s_vm1, s_vm2 = s_vm1[:n_slots], s_vm2[:n_slots]
        s_zero = torch.zeros_like(s_dec1)
        s_shift1 = torch.roll(s_dec1, shifts=1, dims=0)

        lg_zero = forward_last_logits(
            model, inputs_embeds=inject_slots(base_emb, slot_start, slot_end, s_zero),
            attention_mask=recv_mask, position_ids=recv_pos, mm_token_type_ids=None,
        )
        lg_dec1 = forward_last_logits(
            model, inputs_embeds=inject_slots(base_emb, slot_start, slot_end, s_dec1),
            attention_mask=recv_mask, position_ids=recv_pos, mm_token_type_ids=None,
        )
        lg_dec2 = forward_last_logits(
            model, inputs_embeds=inject_slots(base_emb, slot_start, slot_end, s_dec2),
            attention_mask=recv_mask, position_ids=recv_pos, mm_token_type_ids=None,
        )
        lg_dec_shift1 = forward_last_logits(
            model, inputs_embeds=inject_slots(base_emb, slot_start, slot_end, s_shift1),
            attention_mask=recv_mask, position_ids=recv_pos, mm_token_type_ids=None,
        )
        lg_span_shift1 = forward_last_logits(
            model, inputs_embeds=inject_slots(base_emb, slot_start + 1, slot_end + 1 if slot_end + 1 <= len(recv_list) else slot_end,
                                              s_dec1 if slot_end + 1 <= len(recv_list) else s_dec1),
            attention_mask=recv_mask, position_ids=recv_pos, mm_token_type_ids=None,
        ) if slot_end + 1 <= len(recv_list) else lg_dec_shift1
        lg_vm1 = forward_last_logits(
            model, inputs_embeds=inject_slots(base_emb, slot_start, slot_end, s_vm1),
            attention_mask=recv_mask, position_ids=recv_pos, mm_token_type_ids=None,
        )
        lg_vm2 = forward_last_logits(
            model, inputs_embeds=inject_slots(base_emb, slot_start, slot_end, s_vm2),
            attention_mask=recv_mask, position_ids=recv_pos, mm_token_type_ids=None,
        )

    dec_vs_zero = float((lg_dec1 - lg_zero).abs().max().item())
    dec_vs_swap = float((lg_dec1 - lg_dec2).abs().max().item())
    vm_vs_swap = float((lg_vm1 - lg_vm2).abs().max().item())
    slot_row_shift1_diff = float((lg_dec1 - lg_dec_shift1).abs().max().item())
    span_shift1_diff = float((lg_dec1 - lg_span_shift1).abs().max().item())

    if id_diff != 0.0:
        raise ValueError(f"inputs_embeds identity mismatch: max_abs_logit_diff={id_diff}")
    if dec_vs_zero <= 0.0 or dec_vs_swap <= 0.0 or vm_vs_swap <= 0.0:
        raise ValueError(
            f"Receiver signal sensitivity failed: dec_vs_zero={dec_vs_zero}, "
            f"dec_vs_swap={dec_vs_swap}, vm_vs_swap={vm_vs_swap}"
        )
    if slot_row_shift1_diff <= 0.0 or span_shift1_diff <= 0.0:
        raise ValueError(
            f"1-shift negative control failed to change logits: "
            f"row_shift={slot_row_shift1_diff}, span_shift={span_shift1_diff}"
        )

    cross_call = _verify_cross_call_b_invariance(
        model, batch_a1, batch_a2, base_emb, slot_start, slot_end, s_dec1,
        recv_mask, recv_pos, eos_ids,
    )

    return {
        "slot_token_id": slot_id,
        "n_slots": n_slots,
        "identity_max_abs_logit_diff": id_diff,
        "dec_vs_zero_max_abs_logit_diff": dec_vs_zero,
        "dec_vs_swap_max_abs_logit_diff": dec_vs_swap,
        "vm_vs_swap_max_abs_logit_diff": vm_vs_swap,
        "slot_row_1shift_negative_control_diff": slot_row_shift1_diff,
        "slot_span_1shift_negative_control_diff": span_shift1_diff,
        "scalar_embed_scale": get_embed_scale(model),
        "scaled_emb_rms": get_scaled_emb_rms(model),
        "final_logit_softcapping": getattr(cfg.text_config, "final_logit_softcapping", None),
        "extraction_meta": meta1,
        "cross_call_b_invariance": cross_call,
        "passed": True,
    }


def _check_vram(limit_bytes: int | None, label: str) -> int | None:
    import torch

    if limit_bytes is None or not torch.cuda.is_available():
        return None
    torch.cuda.synchronize()
    peak = int(torch.cuda.max_memory_reserved())
    if peak > limit_bytes:
        raise RuntimeError(f"[{label}] Peak reserved VRAM ({peak} B) exceeded 85% limit ({limit_bytes} B)")
    return peak


def _eos_token_ids(model, processor, spec: Mapping[str, Any] | None = None) -> list[int]:
    ids: set[int] = set()
    if spec:
        ids.update(int(x) for x in spec.get("eos_token_ids_generation_config", ()))
    tok = processor.tokenizer
    if type(tok.eos_token_id) is int:
        ids.add(tok.eos_token_id)
    cfg_eos = getattr(model.config.text_config, "eos_token_id", None)
    if type(cfg_eos) is int:
        ids.add(cfg_eos)
    elif isinstance(cfg_eos, (list, tuple)):
        ids.update(int(x) for x in cfg_eos if type(x) is int)
    unk = getattr(tok, "unk_token_id", None)
    for special in ("<|im_end|>", "<|endoftext|>", "<turn|>", "<eos>"):
        tid = tok.convert_tokens_to_ids(special)
        if type(tid) is int and tid >= 0 and tid != unk:
            ids.add(tid)
    return sorted(ids)


def _check_answer_tokens(processor, spec: Mapping[str, Any]) -> list[int]:
    tok = processor.tokenizer
    ids = []
    for sym in SYMBOLS:
        enc = tok.encode(sym, add_special_tokens=False)
        if len(enc) != 1 or type(enc[0]) is not int:
            raise ValueError(f"Symbol {sym!r} did not encode to 1 token: {enc!r}")
        ids.append(enc[0])
    expected = [int(x) for x in spec["answer_token_ids"]]
    if len(set(ids)) != 4 or ids != expected:
        raise ValueError(f"Answer token IDs mismatch: got {ids}, expected {expected}")
    return ids


def _load_colab_model(model_key: str, model_dir: Path, *, models_json_path: Path | None = None, verify_shard_hashes: bool = True):
    import torch
    import transformers
    from transformers import AutoProcessor, Gemma4UnifiedForConditionalGeneration, Qwen3_5ForConditionalGeneration

    if transformers.__version__ != DEFAULT_EXPECTED_TRANSFORMERS:
        raise RuntimeError(
            f"Expected Transformers {DEFAULT_EXPECTED_TRANSFORMERS}, got {transformers.__version__}"
        )
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("A CUDA device with native BF16 support is required")
    capacity = int(torch.cuda.get_device_properties(0).total_memory)
    torch.cuda.reset_peak_memory_stats()
    snap = verify_colab_snapshot(
        model_dir, model_key, capacity,
        models_json_path=models_json_path, verify_shard_hashes=verify_shard_hashes,
    )
    catalog = load_models_catalog(models_json_path)
    spec = catalog[model_key]
    cls_map = {
        "Qwen3_5ForConditionalGeneration": Qwen3_5ForConditionalGeneration,
        "Gemma4UnifiedForConditionalGeneration": Gemma4UnifiedForConditionalGeneration,
    }
    model_cls = cls_map[spec["architecture"]]
    processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
    model, loading = model_cls.from_pretrained(
        model_dir,
        local_files_only=True,
        use_safetensors=True,
        trust_remote_code=False,
        dtype=torch.bfloat16,
        output_loading_info=True,
    )
    if any(loading.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError(f"Model {model_key!r} did not cleanly load: {loading!r}")
    model.eval().to("cuda")
    if any(p.dtype != torch.bfloat16 for p in model.parameters()):
        raise ValueError(f"Expected all BF16 parameters for {model_key!r}")
    for p in model.parameters():
        p.requires_grad_(False)
    return model, processor, snap, spec


def _run_preflight(args) -> dict[str, Any]:
    import numpy as np
    from PIL import Image
    import torch

    env = collect_environment_info()
    if env["transformers"] != DEFAULT_EXPECTED_TRANSFORMERS:
        raise RuntimeError(f"Expected Transformers {DEFAULT_EXPECTED_TRANSFORMERS}, got {env['transformers']}")
    mk = args.model_key
    res_key = str(args.resolution)
    model, processor, snap, spec = _load_colab_model(
        mk, Path(args.model_dir), models_json_path=args.models_json,
        verify_shard_hashes=not args.skip_shard_hash,
    )
    try:
        sym_ids = _check_answer_tokens(processor, spec)
        eos_ids = _eos_token_ids(model, processor, spec)
        grid_spec = spec["grid_specs"][res_key]
        layer_indices = [int(x) for x in spec["capture_layers_1based"]]
        side = int(args.resolution)
        expected_bins = list(grid_spec["expected_corner_bins"])
        cuts_4x4 = tuple(int(c) for c in grid_spec["cuts_4x4"])
        grid_hw = (int(grid_spec["grid_hw"][0]), int(grid_spec["grid_hw"][1]))

        # 1) Answer start & explicit-answer 4/4 check
        chat_probe = [{"role": "user", "content": build_feature_question("redness", 0)[0]}]
        rendered_probe = render_chat(processor, chat_probe, add_generation_prompt=True)
        think_prefix = spec["think_prefix_rendered"]
        if think_prefix and not rendered_probe.endswith(think_prefix):
            raise ValueError(
                f"Rendered prompt does not end with expected think prefix {think_prefix!r}: tail={rendered_probe[-80:]!r}"
            )
        explicit_hits = 0
        for shift in range(4):
            qt, sym_map = build_explicit_answer_question("redness", "bottom_left", shift)
            rendered_q = render_chat(processor, [{"role": "user", "content": qt}], add_generation_prompt=True)
            ids_q = processor.tokenizer.encode(rendered_q, add_special_tokens=False)
            inp_q = torch.tensor([ids_q], dtype=torch.long, device="cuda")
            pos_q = make_text_position_ids(model, 1, len(ids_q), "cuda")
            lg = forward_last_logits(model, input_ids=inp_q, attention_mask=torch.ones_like(inp_q), position_ids=pos_q)
            pred_i = int(lg[0, sym_ids].argmax().item())
            if sym_map[SYMBOLS[pred_i]] == "bottom_left":
                explicit_hits += 1
        if explicit_hits != 4:
            raise ValueError(f"Explicit-answer 4-shift check failed: {explicit_hits}/4")

        # 2) 4-corner spatial alignment check on 768x768 (or 448x448)
        bg = _synthetic_textured_canvas(side)
        base_batch = _encode_image_batch(processor, Image.fromarray(bg), POST_IMAGE_TAIL_PROMPT, "cuda")
        reset_model_state(model)
        with torch.inference_mode():
            base_out = model.model(**base_batch, output_hidden_states=False, use_cache=False, return_dict=True)
            base_pool = pool_spatial_grid(base_out.image_outputs.pooler_output[0].cpu(), grid_hw, cuts_4x4)
        boxes = _corner_boxes(side)
        corner_batches = {}
        bins = []
        margins = []
        for corner in QUADRANTS:
            arr = bg.copy()
            rs, cs = boxes[corner]
            arr[rs, cs] = (255, 0, 0)
            cb = _encode_image_batch(processor, Image.fromarray(arr), POST_IMAGE_TAIL_PROMPT, "cuda")
            corner_batches[corner] = cb
            reset_model_state(model)
            with torch.inference_mode():
                co = model.model(**cb, output_hidden_states=False, use_cache=False, return_dict=True)
                cp = pool_spatial_grid(co.image_outputs.pooler_output[0].cpu(), grid_hw, cuts_4x4)
            idx0, mar0 = _argmax_and_margin(torch.linalg.vector_norm((cp - base_pool).float(), dim=-1), strict=True)
            bins.append(idx0)
            margins.append(mar0)
        if bins != expected_bins:
            raise ValueError(f"Spatial alignment mismatch on {side}x{side}: got {bins}, expected {expected_bins}")

        # 3) Tail extraction, pre-norm hook != post-norm, inject_slots, 1-shift negative, cross-call A->B invariance
        inj_report = _verify_injection_and_isolation_core(
            model,
            corner_batches["top_left"],
            corner_batches["bottom_right"],
            layer_indices,
            grid_spec,
            processor=processor,
            device="cuda",
            n_slots=16,
            eos_ids=eos_ids,
        )
        tail_tok_ids = inj_report["extraction_meta"]["tail_token_ids"]
        if tail_tok_ids != [int(x) for x in spec["post_image_tail_token_ids"]]:
            raise ValueError(
                f"tail_token_ids mismatch: got {tail_tok_ids}, expected {spec['post_image_tail_token_ids']}"
            )
        norm_diff = inj_report["extraction_meta"]["last_layer_pre_vs_post_norm_max_abs_diff"]
        if norm_diff is None or norm_diff <= 0.0:
            raise ValueError(f"Pre-norm hook output did not differ from post-norm last_hidden_state: {norm_diff}")
        peak_vram = _check_vram(snap["limit_bytes"], f"{mk}_preflight")

        report = {
            "protocol": PREFLIGHT_PROTOCOL,
            "gate_verdict_allowed": False,
            "model_key": mk,
            "resolution": side,
            "environment": env,
            "snapshot": snap,
            "tokenizer_and_chat": {
                "think_prefix_rendered": think_prefix,
                "answer_token_ids": sym_ids,
                "eos_token_ids": eos_ids,
                "explicit_answer_4shift_hits": explicit_hits,
                "tail_token_ids": tail_tok_ids,
                "tail_text_decoded": processor.tokenizer.decode(tail_tok_ids, skip_special_tokens=False),
            },
            "spatial_alignment": {
                "resolution": side,
                "grid_hw": list(grid_hw),
                "expected_bins": expected_bins,
                "argmax_bins": bins,
                "margins": margins,
                "valid_image_tokens": inj_report["extraction_meta"]["valid_image_tokens"],
                "padding_image_tokens": inj_report["extraction_meta"]["padding_image_tokens"],
                "passed": True,
            },
            "receiver_injection_and_isolation": inj_report,
            "peak_reserved_bytes": peak_vram,
            "limit_bytes": snap["limit_bytes"],
        }
    finally:
        del model, processor
        gc.collect()
        torch.cuda.empty_cache()

    out_dir = Path(args.out_dir) / args.exp_id / mk
    _write_json_lf(out_dir / f"preflight_{side}.json", report)
    return report


# ---------------------------------------------------------------------------
# Receiver evaluation and linear adapter training (shared across stages)
# ---------------------------------------------------------------------------

def _logits_stats(full_logits, sym_ids: Sequence[int]) -> tuple[list[float], bool, float]:
    import torch

    if not bool(torch.isfinite(full_logits).all().item()):
        raise ValueError("Non-finite full-vocabulary logits")
    sym_t = torch.tensor(list(sym_ids), dtype=torch.long, device=full_logits.device)
    probs = torch.softmax(full_logits, dim=-1)
    valid_mass = float(probs[sym_t].sum().item())
    top1_id = int(torch.argmax(full_logits).item())
    return full_logits[sym_t].tolist(), (top1_id in set(sym_ids)), valid_mass


def _eval_direct_image_records(model, processor, sym_ids, entries, image_dir: Path, device: str = "cuda"):
    records = []
    for e in entries:
        rgb = _load_png_verified(image_dir, e)
        cid = e["child_id"]
        for feat in FEATURES:
            gold = e["oracles"][feat]["argmax"]
            shifts = []
            for p in range(4):
                qt, _ = build_feature_question(feat, p)
                batch = _encode_image_batch(processor, rgb, qt, device)
                lg = forward_last_logits(model, **batch)
                shifts.append(_logits_stats(lg[0], sym_ids))
            deb = score_cyclic_shifts([s[0] for s in shifts], gold, shift_top1_valid=[s[1] for s in shifts])
            records.append({
                "child_id": cid, "parent_id": e["parent_id"], "stratum": e["stratum"],
                "tier": e.get("tier"), "feature": feat, "gold_quadrant": gold,
                "full_vocab_top1_is_valid": all(s[1] for s in shifts),
                "full_vocab_valid_mass": sum(s[2] for s in shifts) / 4.0,
                **deb,
            })
    return records


def _left_pad_batch(id_lists: Sequence[Sequence[int]], pad_id: int, device: str):
    import torch

    width = max(len(ids) for ids in id_lists)
    inp = torch.full((len(id_lists), width), pad_id, dtype=torch.long, device=device)
    mask = torch.zeros_like(inp)
    for b, ids in enumerate(id_lists):
        ln = len(ids)
        inp[b, width - ln:] = torch.tensor(ids, dtype=torch.long, device=device)
        mask[b, width - ln:] = 1
    return inp, mask, width


def _make_masked_text_position_ids(model, attention_mask):
    import torch

    pos = (attention_mask.long().cumsum(dim=-1) - 1).clamp_min(0)
    if is_qwen35_model(model):
        return pos.unsqueeze(0).expand(4, -1, -1)
    return pos


def build_cross_parent_derangement_map(
    entries: Sequence[Mapping[str, Any]],
    seed: int = DERANGEMENT_SEED,
) -> dict[str, str]:
    """Deterministic bijective 1-to-1 cross-parent derangement without replacement (prefers cross-stratum)."""
    ordered = sorted(entries, key=lambda x: x["child_id"])
    ids = [str(e["child_id"]) for e in ordered]
    n = len(ids)
    if n != len(set(ids)):
        raise ValueError("Duplicate child_id in derangement entries")
    if n < 2:
        raise RuntimeError(f"Cannot build cross-parent derangement with n={n}")
    parent_of = {str(e["child_id"]): str(e["parent_id"]) for e in ordered}
    stratum_of = {str(e["child_id"]): str(e["stratum"]) for e in ordered}
    parent_counts = Counter(parent_of.values())
    if max(parent_counts.values()) > n // 2:
        raise RuntimeError(
            f"Cross-parent derangement mathematically impossible: max parent multiplicity "
            f"{max(parent_counts.values())} > n//2 ({n // 2})"
        )

    rng = random.Random(seed)
    by_stratum: dict[str, list[str]] = defaultdict(list)
    for cid in ids:
        by_stratum[stratum_of[cid]].append(cid)
    ring: list[str] = []
    # Sort strata by descending size (then name) so cyclic rotation by max stratum size crosses strata whenever possible.
    for st in sorted(by_stratum, key=lambda s: (-len(by_stratum[s]), s)):
        grp = list(by_stratum[st])
        rng.shuffle(grp)
        ring.extend(grp)
    shift = max(len(g) for g in by_stratum.values())
    if shift >= n:
        shift = max(1, n // 2)
    donors = {ring[i]: ring[(i + shift) % n] for i in range(n)}

    def _is_valid_edge(recip: str, donor: str) -> bool:
        return recip != donor and parent_of[recip] != parent_of[donor]

    # Deterministic swap repair for any invalid edge (prefer cross-stratum swaps first).
    bad_ids = [cid for cid in ids if not _is_valid_edge(cid, donors[cid])]
    for u in bad_ids:
        if _is_valid_edge(u, donors[u]):
            continue
        repaired = False
        for require_cross_stratum in (True, False):
            for v in ids:
                if v == u:
                    continue
                du, dv = donors[u], donors[v]
                if not (_is_valid_edge(u, dv) and _is_valid_edge(v, du)):
                    continue
                if require_cross_stratum and (
                    stratum_of[u] == stratum_of[dv] or stratum_of[v] == stratum_of[du]
                ):
                    continue
                donors[u], donors[v] = dv, du
                repaired = True
                break
            if repaired:
                break
        if not repaired:
            raise RuntimeError(f"Failed to repair cross-parent derangement edge for {u!r}")

    out = {cid: donors[cid] for cid in ids}
    if set(out.keys()) != set(ids) or set(out.values()) != set(ids):
        raise RuntimeError("Derangement bijection invariant violated")
    for cid, d_cid in out.items():
        if not _is_valid_edge(cid, d_cid):
            raise RuntimeError(f"Derangement validity violated for {cid!r} -> {d_cid!r}")
    return out


def fit_train_ridge_predictor(
    train_sig_map: Mapping[str, Any],
    train_entries: Sequence[Mapping[str, Any]],
    *,
    ridge_alpha: float = 1.0,
    signal_key: str = "decoder_layer12_4x4",
    manifest_sha256: str = "",
) -> dict[str, Any]:
    """Fit float64 standardized dual ridge predictor strictly on train for all 16 (feature, quadrant) values."""
    _guard_legacy_pred16_path("fit_train_ridge_predictor")
    import numpy as np

    ordered = sorted(train_entries, key=lambda x: x["child_id"])
    if len(ordered) < 2:
        raise ValueError(f"Need at least 2 train entries for ridge predictor, got {len(ordered)}")
    rows_x = []
    for e in ordered:
        raw_t = train_sig_map[e["child_id"]]
        if hasattr(raw_t, "detach"):
            arr = raw_t.detach().float().cpu().numpy().astype(np.float64, copy=False)
        else:
            arr = np.asarray(raw_t, dtype=np.float64)
        rows_x.append(arr.reshape(-1))
    x_tr = np.stack(rows_x, axis=0)
    if not np.all(np.isfinite(x_tr)):
        raise ValueError("Non-finite values in ridge predictor train inputs")
    mu = x_tr.mean(axis=0)
    sd = x_tr.std(axis=0)
    sd = np.where(sd < 1e-6, 1.0, sd)
    z_tr = (x_tr - mu) / sd

    fq_order = [(feat, q) for feat in FEATURES for q in QUADRANTS]
    y_tr = np.zeros((len(ordered), len(fq_order)), dtype=np.float64)
    for i, e in enumerate(ordered):
        for col, (feat, q) in enumerate(fq_order):
            y_tr[i, col] = float(e["oracles"][feat]["values"][q])
    y_mu = y_tr.mean(axis=0)
    yc_tr = y_tr - y_mu

    gram = z_tr @ z_tr.T
    n_tr = z_tr.shape[0]
    gram[np.arange(n_tr), np.arange(n_tr)] += float(ridge_alpha) * max(1.0, float(z_tr.shape[1]))
    dual_coef = np.linalg.solve(gram, yc_tr)
    return {
        "method": "dual_ridge_standardized_train_only",
        "signal_key": str(signal_key),
        "ridge_alpha": float(ridge_alpha),
        "manifest_sha256": str(manifest_sha256),
        "feature_quad_order": [[f, q] for f, q in fq_order],
        "train_child_ids": [str(e["child_id"]) for e in ordered],
        "mu": mu,
        "sd": sd,
        "Z_tr": z_tr,
        "y_mu": y_mu,
        "dual_coef": dual_coef,
    }


def predict_ridge_values(
    predictor: Mapping[str, Any],
    sig_map: Mapping[str, Any],
) -> dict[str, dict[str, dict[str, float]]]:
    """Predict unrounded float64 {cid: {feat: {quad: value}}} from a saved/in-memory ridge predictor."""
    _guard_legacy_pred16_path("predict_ridge_values")
    import numpy as np

    def _to_f64(x: Any) -> np.ndarray:
        if hasattr(x, "detach"):
            return x.detach().cpu().to(dtype=__import__("torch").float64).numpy()
        return np.asarray(x, dtype=np.float64)

    mu = _to_f64(predictor["mu"])
    sd = _to_f64(predictor["sd"])
    z_tr = _to_f64(predictor["Z_tr"])
    y_mu = _to_f64(predictor["y_mu"])
    dual_coef = _to_f64(predictor["dual_coef"])
    fq_order = [tuple(pair) for pair in predictor["feature_quad_order"]]

    cids = sorted(sig_map)
    rows_x = []
    for cid in cids:
        raw_t = sig_map[cid]
        if hasattr(raw_t, "detach"):
            arr = raw_t.detach().float().cpu().numpy().astype(np.float64, copy=False)
        else:
            arr = np.asarray(raw_t, dtype=np.float64)
        rows_x.append(arr.reshape(-1))
    x_ev = np.stack(rows_x, axis=0)
    if x_ev.shape[1] != mu.shape[0]:
        raise ValueError(f"Ridge predictor input dim mismatch: got {x_ev.shape[1]}, expected {mu.shape[0]}")
    if not np.all(np.isfinite(x_ev)):
        raise ValueError("Non-finite values in ridge predictor eval inputs")
    z_ev = (x_ev - mu) / sd
    preds = (z_ev @ z_tr.T) @ dual_coef + y_mu
    if not np.all(np.isfinite(preds)):
        raise ValueError("Non-finite values in ridge predictor outputs")

    out: dict[str, dict[str, dict[str, float]]] = {}
    for i, cid in enumerate(cids):
        d: dict[str, dict[str, float]] = {f: {} for f in FEATURES}
        for col, (feat, q) in enumerate(fq_order):
            d[feat][q] = float(preds[i, col])
        out[cid] = d
    return out


def _infer_device(model, default: str = "cuda") -> str:
    if hasattr(model, "parameters"):
        try:
            return str(next(model.parameters()).device)
        except StopIteration:
            pass
    return default


def _bottleneck_arm_spec_for_spec(spec: Mapping[str, Any], model_key: str) -> dict[str, Any]:
    layers = spec.get("capture_layers_1based")
    if (
        isinstance(layers, (str, bytes))
        or not isinstance(layers, Sequence)
        or len(layers) == 0
        or not all(type(x) is int and x >= 1 for x in layers)
    ):
        raise ValueError(
            f"Invalid capture_layers_1based for model_key={model_key!r}: {layers!r}"
        )
    if not all(layers[i] < layers[i + 1] for i in range(len(layers) - 1)):
        raise ValueError(
            f"capture_layers_1based must be strictly ascending for model_key={model_key!r}: {layers!r}"
        )
    l_q = int(layers[0])
    num_hidden = spec.get("num_hidden_layers")
    if type(num_hidden) is not int or num_hidden < 1 or 4 * l_q != num_hidden:
        raise ValueError(
            f"capture_layers_1based[0] ({l_q}) must equal num_hidden_layers / 4 "
            f"for model_key={model_key!r}: num_hidden_layers={num_hidden!r}"
        )
    ref_sig_key = f"decoder_layer{l_q}_4x4"
    probe_direct_arm = f"layer{l_q}_probe_direct_argmax"
    probe_rounded_arm = f"layer{l_q}_probe_rounded_6dec_argmax"
    pred_table_arm = f"layer{l_q}_predicted_table_to_b"
    pred_table_swap_arm = f"layer{l_q}_predicted_table_swapped"
    slot_linear_arm = f"decoder_layer{l_q}_4x4_linear"
    slot_swapped_arm = f"decoder_layer{l_q}_4x4_swapped"
    primary_arms = (
        probe_direct_arm,
        pred_table_arm,
        "oracle_numeric_table_to_b",
        slot_linear_arm,
        "structured_ja_2048",
        "none_text",
        slot_swapped_arm,
        pred_table_swap_arm,
    )
    all_arms = (
        *primary_arms,
        probe_rounded_arm,
        "vision_input_4x4_linear",
        "vision_input_4x4_swapped",
    )
    diff_pairs = (
        ("probe_direct_minus_slot_linear", (probe_direct_arm, slot_linear_arm)),
        ("pred_table_minus_slot_linear", (pred_table_arm, slot_linear_arm)),
        ("probe_direct_minus_pred_table", (probe_direct_arm, pred_table_arm)),
        ("oracle_table_minus_pred_table", ("oracle_numeric_table_to_b", pred_table_arm)),
        ("pred_table_minus_none_text", (pred_table_arm, "none_text")),
        ("pred_table_minus_pred_table_swapped", (pred_table_arm, pred_table_swap_arm)),
        ("pred_table_minus_structured_ja_2048", (pred_table_arm, "structured_ja_2048")),
        ("slot_linear_minus_none_text", (slot_linear_arm, "none_text")),
        ("slot_linear_minus_slot_swapped", (slot_linear_arm, slot_swapped_arm)),
        ("slot_linear_minus_structured_ja_2048", (slot_linear_arm, "structured_ja_2048")),
    )
    return {
        "model_key": str(model_key),
        "reference_layer_1based": l_q,
        "reference_signal_key": ref_sig_key,
        "probe_direct_arm": probe_direct_arm,
        "probe_rounded_arm": probe_rounded_arm,
        "pred_table_arm": pred_table_arm,
        "pred_table_swap_arm": pred_table_swap_arm,
        "slot_linear_arm": slot_linear_arm,
        "slot_swapped_arm": slot_swapped_arm,
        "primary_arms": primary_arms,
        "all_arms": all_arms,
        "diff_pairs": diff_pairs,
        "primary_diff_keys": tuple(k for k, _ in diff_pairs),
    }


def _receiver_input_arm_spec_for_spec(spec: Mapping[str, Any], model_key: str) -> dict[str, Any]:
    bspec = _bottleneck_arm_spec_for_spec(spec, model_key)
    l_q = bspec["reference_layer_1based"]
    probe_direct_arm = bspec["probe_direct_arm"]
    probe_rounded_arm = bspec["probe_rounded_arm"]
    receiver_b_arms = (
        "pred16_text_to_b",
        "pred16_self_embeds_to_b",
        "pred16_linear_slots_to_b",
        "pred16_mlp_slots_to_b",
        "none_text",
        "pred16_text_swapped",
        "pred16_linear_slots_swapped",
        "pred16_mlp_slots_swapped",
    )
    primary_arms = (probe_direct_arm, *receiver_b_arms)
    all_arms = (probe_direct_arm, probe_rounded_arm, *receiver_b_arms)
    diff_pairs = (
        ("pred16_text_minus_self_embeds", ("pred16_text_to_b", "pred16_self_embeds_to_b")),
        ("pred16_text_minus_linear_slots", ("pred16_text_to_b", "pred16_linear_slots_to_b")),
        ("pred16_text_minus_mlp_slots", ("pred16_text_to_b", "pred16_mlp_slots_to_b")),
        ("pred16_linear_slots_minus_none_text", ("pred16_linear_slots_to_b", "none_text")),
        ("pred16_linear_slots_minus_swapped", ("pred16_linear_slots_to_b", "pred16_linear_slots_swapped")),
        ("pred16_mlp_slots_minus_none_text", ("pred16_mlp_slots_to_b", "none_text")),
        ("pred16_mlp_slots_minus_swapped", ("pred16_mlp_slots_to_b", "pred16_mlp_slots_swapped")),
        ("pred16_text_minus_text_swapped", ("pred16_text_to_b", "pred16_text_swapped")),
    )
    return {
        "model_key": str(model_key),
        "reference_layer_1based": l_q,
        "reference_signal_key": bspec["reference_signal_key"],
        "probe_direct_arm": probe_direct_arm,
        "probe_rounded_arm": probe_rounded_arm,
        "receiver_b_arms": receiver_b_arms,
        "primary_arms": primary_arms,
        "all_arms": all_arms,
        "diff_pairs": diff_pairs,
        "primary_diff_keys": tuple(k for k, _ in diff_pairs),
    }


def _eval_text_prompts_records(
    model,
    processor,
    sym_ids: Sequence[int],
    entries: Sequence[Mapping[str, Any]],
    prefix_by_id: Mapping[str, str],
    *,
    batch_size: int = 1,
    device: str | None = None,
    include_shift_details: bool = False,
) -> tuple[list[dict[str, Any]], list[int]]:
    eff_device = _infer_device(model) if device is None else device
    tok = processor.tokenizer
    cfg = model.config
    pad_id = tok.pad_token_id if type(tok.pad_token_id) is int else (tok.eos_token_id or 0)
    jobs = []
    total_input_lens: list[int] = []
    for e in entries:
        cid = e["child_id"]
        prefix = prefix_by_id[cid]
        for feat in FEATURES:
            for p in range(4):
                qt, _ = build_feature_question(feat, p)
                rendered = render_chat(processor, [{"role": "user", "content": prefix + qt}], add_generation_prompt=True)
                ids = tok.encode(rendered, add_special_tokens=False)
                if int(cfg.image_token_id) in ids or int(cfg.video_token_id) in ids:
                    raise ValueError("Forbidden image/video token inside text receiver prompt")
                total_input_lens.append(len(ids))
                jobs.append((cid, feat, p, ids))
    per_q: dict[tuple[str, str], dict[int, tuple[list[float], bool, float]]] = defaultdict(dict)
    for first in range(0, len(jobs), batch_size):
        chunk = jobs[first:first + batch_size]
        inp, mask, _ = _left_pad_batch([item[3] for item in chunk], pad_id, eff_device)
        pos = _make_masked_text_position_ids(model, mask)
        # Left-padded so [:, -1, :] is always the final valid position with logits_to_keep=1.
        lg_b = forward_last_logits(model, input_ids=inp, attention_mask=mask, position_ids=pos, mm_token_type_ids=None)
        for b, (cid, feat, p, _) in enumerate(chunk):
            per_q[cid, feat][p] = _logits_stats(lg_b[b], sym_ids)
    records = []
    for e in entries:
        cid = e["child_id"]
        for feat in FEATURES:
            gold = e["oracles"][feat]["argmax"]
            shifts = [per_q[cid, feat][p] for p in range(4)]
            deb = score_cyclic_shifts(
                [s[0] for s in shifts], gold, shift_top1_valid=[s[1] for s in shifts],
                include_shift_details=include_shift_details,
            )
            records.append({
                "child_id": cid, "parent_id": e["parent_id"], "stratum": e["stratum"],
                "tier": e.get("tier"), "feature": feat, "gold_quadrant": gold,
                "full_vocab_top1_is_valid": all(s[1] for s in shifts),
                "full_vocab_valid_mass": sum(s[2] for s in shifts) / 4.0,
                **deb,
            })
    return records, total_input_lens


def _eval_receiver_embeds(
    model,
    processor,
    sym_ids: Sequence[int],
    slot_token_id: int,
    n_slots: int,
    entries: Sequence[Mapping[str, Any]],
    signal_map: Mapping[str, Any],
    *,
    batch_size: int = 4,
    device: str | None = None,
    include_shift_details: bool = False,
    prefix_text: str = RECEIVER_PREFIX,
    suffix_text: str = RECEIVER_SUFFIX,
) -> list[dict[str, Any]]:
    import torch

    eff_device = _infer_device(model) if device is None else device
    tok = processor.tokenizer
    cfg = model.config
    emb_layer = model.get_input_embeddings()
    pad_id = tok.pad_token_id if type(tok.pad_token_id) is int else (tok.eos_token_id or 0)
    use_default_affixes = (prefix_text == RECEIVER_PREFIX and suffix_text == RECEIVER_SUFFIX)
    queries = []
    slot_start = slot_end = None
    for e in entries:
        cid = e["child_id"]
        sig = signal_map[cid]
        for feat in FEATURES:
            for p in range(4):
                qt, _ = build_feature_question(feat, p)
                if use_default_affixes:
                    ids, s0, s1 = _build_slot_receiver_ids(tok, cfg, slot_token_id, n_slots, qt)
                else:
                    ids, s0, s1 = _build_slot_receiver_ids(
                        tok, cfg, slot_token_id, n_slots, qt,
                        prefix_text=prefix_text, suffix_text=suffix_text,
                    )
                if slot_start is None:
                    slot_start, slot_end = s0, s1
                elif (s0, s1) != (slot_start, slot_end):
                    raise ValueError("Inconsistent slot span across receiver prompts")
                queries.append((cid, feat, p, sig, ids))
    per_q: dict[tuple[str, str], dict[int, tuple[list[float], bool, float]]] = defaultdict(dict)
    for first in range(0, len(queries), batch_size):
        chunk = queries[first:first + batch_size]
        inp, mask, width = _left_pad_batch([item[4] for item in chunk], pad_id, eff_device)
        with torch.inference_mode():
            base_emb = emb_layer(inp)
            for b, item in enumerate(chunk):
                offset = width - len(item[4])
                base_emb[b] = inject_slots(
                    base_emb[b:b + 1], offset + slot_start, offset + slot_end, item[3]
                )[0]
            pos = _make_masked_text_position_ids(model, mask)
            lg_b = forward_last_logits(
                model, inputs_embeds=base_emb, attention_mask=mask, position_ids=pos, mm_token_type_ids=None
            )
        for b, (cid, feat, p, _, _) in enumerate(chunk):
            per_q[cid, feat][p] = _logits_stats(lg_b[b], sym_ids)
    records = []
    for e in entries:
        cid = e["child_id"]
        for feat in FEATURES:
            gold = e["oracles"][feat]["argmax"]
            shifts = [per_q[cid, feat][p] for p in range(4)]
            deb = score_cyclic_shifts(
                [s[0] for s in shifts], gold, shift_top1_valid=[s[1] for s in shifts],
                include_shift_details=include_shift_details,
            )
            records.append({
                "child_id": cid, "parent_id": e["parent_id"], "stratum": e["stratum"],
                "tier": e.get("tier"), "feature": feat, "gold_quadrant": gold,
                "full_vocab_top1_is_valid": all(s[1] for s in shifts),
                "full_vocab_valid_mass": sum(s[2] for s in shifts) / 4.0,
                **deb,
            })
    return records


def train_linear_adapter(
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
    micro_batch: int = 2,
    eff_batch: int = 32,
    max_epochs: int = 5,
    patience: int = 2,
    seed: int = TRAIN_SEED,
    device: str = "cuda",
) -> tuple[Any, dict[str, Any]]:
    """Train train-standardized nn.Linear(in_dim, D) adapter using scaled emb RMS & softcapped logits."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.manual_seed(seed)
    cfg = model.config
    out_dim = int(cfg.text_config.hidden_size)
    emb_layer = model.get_input_embeddings()
    model_dtype = next(model.parameters()).dtype
    emb_rms = get_scaled_emb_rms(model)
    emb_scale = get_embed_scale(model)
    sym_t = torch.tensor(list(sym_ids), dtype=torch.long, device=device)

    with torch.inference_mode():
        all_tr = torch.stack([train_sigs[e["child_id"]].float() for e in train_entries], dim=0)
        mu = all_tr.mean(dim=(0, 1))
        sd = all_tr.std(dim=(0, 1))
        sd = torch.where(sd < 1e-6, torch.ones_like(sd), sd)

    adapter = nn.Linear(in_dim, out_dim, bias=True, device=device, dtype=torch.float32)
    nn.init.normal_(adapter.weight, mean=0.0, std=emb_rms / math.sqrt(in_dim))
    nn.init.zeros_(adapter.bias)
    opt = torch.optim.AdamW(adapter.parameters(), lr=lr, weight_decay=weight_decay)

    mu_d = mu.to(device=device, dtype=torch.float32)
    sd_d = sd.to(device=device, dtype=torch.float32)

    q_cache = {}
    slot_start = slot_end = None
    if processor is not None:
        tok = processor.tokenizer
        pad_id = tok.pad_token_id if type(tok.pad_token_id) is int else (tok.eos_token_id or 0)
        for feat in FEATURES:
            for shift in range(4):
                qt, _ = build_feature_question(feat, shift)
                ids, s0, s1 = _build_slot_receiver_ids(tok, cfg, slot_token_id, n_slots, qt)
                if slot_start is None:
                    slot_start, slot_end = s0, s1
                elif (s0, s1) != (slot_start, slot_end):
                    raise ValueError("Inconsistent slot span across adapter training prompts")
                q_cache[feat, shift] = ids
    else:
        pad_id = 0
        slot_start, slot_end = 2, 2 + n_slots
        for feat in FEATURES:
            for shift in range(4):
                q_cache[feat, shift] = [7, 8, *([slot_token_id] * n_slots), 9]

    def _loss_on_items(items, *, use_grad: bool):
        id_lists = [q_cache[f, p] for _, f, p in items]
        inp, mask, width = _left_pad_batch(id_lists, pad_id, device)
        labels = []
        raw_batch = []
        for e, feat, shift in items:
            gold = e["oracles"][feat]["argmax"]
            _, sym_map = build_feature_question(feat, shift)
            labels.append(next(i for i, sym in enumerate(SYMBOLS) if sym_map[sym] == gold))
            raw_batch.append((train_sigs if use_grad else dev_sigs)[e["child_id"]])
        raw_t = torch.stack(raw_batch, dim=0).to(device=device, dtype=torch.float32)
        z = (raw_t - mu_d) / sd_d
        mapped = adapter(z).to(dtype=model_dtype)
        with torch.no_grad():
            base_emb = emb_layer(inp)
        # Out-of-place per-row slice injection on left-padded batch preserves gradients & logits_to_keep=1.
        rows = []
        for b, ids in enumerate(id_lists):
            offset = width - len(ids)
            s0 = offset + slot_start
            s1 = offset + slot_end
            rows.append(torch.cat([base_emb[b:b + 1, :s0, :], mapped[b:b + 1], base_emb[b:b + 1, s1:, :]], dim=1))
        full_emb = torch.cat(rows, dim=0)
        pos = _make_masked_text_position_ids(model, mask)
        logits_full = forward_last_logits(
            model, inputs_embeds=full_emb, attention_mask=mask, position_ids=pos,
            mm_token_type_ids=None, use_grad=use_grad,
        )
        logits = logits_full[:, sym_t]
        y = torch.tensor(labels, dtype=torch.long, device=device)
        return F.cross_entropy(logits, y)

    dev_items = [(e, feat, i % 4) for i, e in enumerate(dev_entries) for feat in FEATURES]
    best_dev_loss = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()}
    bad_epochs = 0
    history = []
    accum_steps = max(1, eff_batch // micro_batch)
    gen = torch.Generator().manual_seed(seed)

    for epoch in range(1, max_epochs + 1):
        tr_items = [
            (e, feat, (epoch + i + fi) % 4)
            for i, e in enumerate(train_entries)
            for fi, feat in enumerate(FEATURES)
        ]
        perm = torch.randperm(len(tr_items), generator=gen).tolist()
        tr_items = [tr_items[i] for i in perm]
        adapter.train()
        opt.zero_grad(set_to_none=True)
        epoch_loss = 0.0
        n_batches = 0
        for step_idx, start in enumerate(range(0, len(tr_items), micro_batch)):
            chunk = tr_items[start:start + micro_batch]
            loss = _loss_on_items(chunk, use_grad=True) / accum_steps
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
                lval = float(_loss_on_items(chunk, use_grad=False).item())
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

    adapter.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    adapter.eval()
    return (adapter, mu_d, sd_d), {
        "in_dim": int(in_dim),
        "out_dim": int(out_dim),
        "params": int(sum(p.numel() for p in adapter.parameters())),
        "epochs_run": len(history),
        "best_dev_loss": round(best_dev_loss, 6),
        "history": history,
        "scalar_embed_scale": round(emb_scale, 6),
        "target_emb_rms_scaled": round(emb_rms, 6),
        "logits_via_model_softcapping": True,
    }


def _apply_adapter_map(adapter_bundle, sig_map: Mapping[str, Any], *, device: str = "cuda", out_dtype=None) -> dict[str, Any]:
    import torch

    adapter, mu_d, sd_d = adapter_bundle
    if out_dtype is None:
        out_dtype = torch.bfloat16
    out = {}
    with torch.inference_mode():
        for cid, sig in sig_map.items():
            z = (sig.to(device=device, dtype=torch.float32) - mu_d) / sd_d
            out[cid] = adapter(z).to(dtype=out_dtype).detach().cpu()
    return out


def _serialize_bundle(bundle, *, receiver_schedule_sha256: str | None = None) -> dict[str, Any]:
    adapter, mu_d, sd_d = bundle
    out: dict[str, Any] = {
        "in_dim": int(adapter.in_features),
        "out_dim": int(adapter.out_features),
        "state_dict": {k: v.detach().cpu().clone() for k, v in adapter.state_dict().items()},
        "mu": mu_d.detach().cpu().clone(),
        "sd": sd_d.detach().cpu().clone(),
    }
    if receiver_schedule_sha256 is not None:
        out["receiver_schedule_sha256"] = str(receiver_schedule_sha256)
    return out


def _deserialize_bundle(saved: Mapping[str, Any], device: str = "cuda"):
    import torch
    import torch.nn as nn

    adapter = nn.Linear(int(saved["in_dim"]), int(saved["out_dim"]), bias=True, device=device, dtype=torch.float32)
    adapter.load_state_dict({k: v.to(device=device, dtype=torch.float32) for k, v in saved["state_dict"].items()})
    adapter.eval()
    return (
        adapter,
        saved["mu"].to(device=device, dtype=torch.float32),
        saved["sd"].to(device=device, dtype=torch.float32),
    )


def _compute_text_mean_embed(model, processor, text: str, device: str = "cuda"):
    import torch

    tok = processor.tokenizer
    ids = tok.encode(text, add_special_tokens=False)
    if not ids:
        ids = [tok.eos_token_id or 0]
    inp = torch.tensor([ids], dtype=torch.long, device=device)
    with torch.inference_mode():
        emb = model.get_input_embeddings()(inp)[0].float()
    chunks = torch.tensor_split(emb, 16, dim=0)
    pooled = [c.mean(dim=0) if c.shape[0] > 0 else emb.mean(dim=0) for c in chunks]
    return torch.stack(pooled, dim=0).to(dtype=torch.bfloat16).detach().cpu()


# ---------------------------------------------------------------------------
# V5-08 Start-check (legacy 448 diagnostic separate from new 768/448 tasks)
# ---------------------------------------------------------------------------

def _none_text_start_ok(none_acc: float, none_parent_mean: float, none_ci_lo: float) -> tuple[bool, bool, bool]:
    band_ok = (abs(none_acc - 0.25) <= 0.10) and (abs(none_parent_mean - 0.25) <= 0.10)
    ci_ok = none_ci_lo <= 0.25
    return (band_ok and ci_ok), band_ok, ci_ok


def _prompt_hashes() -> dict[str, str]:
    return {
        "free_ja": _sha256_bytes(FREE_JA_PROMPT.encode("utf-8")),
        "free_ja_regen_32": _sha256_bytes(_regen_prompt(32, FREE_JA_PROMPT).encode("utf-8")),
        "free_ja_regen_256": _sha256_bytes(_regen_prompt(256, FREE_JA_PROMPT).encode("utf-8")),
        "structured_ja": _sha256_bytes(STRUCTURED_JA_PROMPT_V2.encode("utf-8")),
        "structured_ja_regen_32": _sha256_bytes(_regen_prompt(32, STRUCTURED_JA_PROMPT_V2).encode("utf-8")),
        "structured_ja_regen_256": _sha256_bytes(_regen_prompt(256, STRUCTURED_JA_PROMPT_V2).encode("utf-8")),
        "post_image_tail": _sha256_bytes(POST_IMAGE_TAIL_PROMPT.encode("utf-8")),
    }


def _parse_prereg_positive_int_decls(prereg_text: str, key: str) -> set[int]:
    pat = rf"(?<![0-9A-Za-z_]){re.escape(key)}\s*[=:]\s*`?([0-9A-Za-z._/<>%+-]+)`?"
    vals: set[int] = set()
    for raw_tok in re.findall(pat, prereg_text):
        if not re.fullmatch(r"[1-9][0-9]*", raw_tok):
            raise ValueError(
                f"Malformed positive integer declaration for {key!r} in preregistration markdown: {raw_tok!r}"
            )
        vals.add(int(raw_tok))
    return vals


def _gen_row_matches_context(
    row: Mapping[str, Any],
    *,
    manifest_sha: str,
    model_key: str,
    revision: str,
    task: str,
    prompt_hashes: Mapping[str, str],
    esig: Mapping[str, str],
    expected_entry: Mapping[str, Any] | None = None,
    gen_batch_size: int | None = None,
    expected_prereg_sha: str | None = None,
    force_diagnostic: bool = False,
) -> bool:
    if not isinstance(row, Mapping):
        return False
    _inspect_force_diagnostic_state(
        row, f"messages.jsonl row {row.get('child_id')!r}", reject=not force_diagnostic,
    )
    if expected_prereg_sha is not None:
        got_pr = row.get("prereg_sha256")
        if got_pr is not None and got_pr != expected_prereg_sha:
            if not force_diagnostic:
                raise ValueError(
                    f"v5_eval messages.jsonl row {row.get('child_id')!r} bound to different prereg_sha256: "
                    f"{got_pr!r} != {expected_prereg_sha!r}"
                )
            return False
        if got_pr != expected_prereg_sha:
            return False
    if (row.get("gen_format_version") != GEN_FORMAT_VERSION
            or row.get("manifest_sha256") != manifest_sha
            or row.get("model_key") != model_key
            or row.get("revision") != revision
            or row.get("task") != task
            or row.get("prompt_hashes") != dict(prompt_hashes)):
        return False
    if "env_sig" in row and row.get("env_sig") != dict(esig):
        return False
    if "env_sig" not in row:
        return False
    if gen_batch_size is not None and row.get("gen_batch_size") != gen_batch_size:
        return False
    if expected_entry is not None:
        if row.get("child_id") != expected_entry["child_id"]:
            return False
        if row.get("image_sha256") != expected_entry["image_sha256"]:
            return False
    return True


def _validate_start_check_doc(
    sc_doc: Mapping[str, Any],
    *,
    sc_sha: str,
    exp_id: str | None,
    model_key: str,
    manifest_sha: str,
    task: str,
    prereg_text: str | None,
    require_adopted_true: bool = True,
) -> bool:
    if not isinstance(sc_doc, Mapping):
        raise ValueError("dev_start_check.json must be a JSON object")
    if sc_doc.get("protocol") != START_CHECK_PROTOCOL:
        raise ValueError(
            f"dev_start_check.json protocol mismatch: {sc_doc.get('protocol')!r} vs {START_CHECK_PROTOCOL!r}"
        )
    if sc_doc.get("gate_verdict_allowed") is not False:
        raise ValueError(
            f"dev_start_check.json must have gate_verdict_allowed=false, got {sc_doc.get('gate_verdict_allowed')!r}"
        )
    sc_exp_id = sc_doc.get("exp_id")
    if not isinstance(sc_exp_id, str) or not sc_exp_id:
        raise ValueError(f"dev_start_check.json missing non-empty exp_id: {sc_exp_id!r}")
    if exp_id is not None and sc_exp_id != exp_id:
        raise ValueError(f"dev_start_check.json exp_id mismatch: {sc_exp_id!r} vs {exp_id!r}")
    if sc_doc.get("model_key") != model_key:
        raise ValueError(f"dev_start_check.json model_key mismatch: {sc_doc.get('model_key')!r} vs {model_key!r}")
    if sc_doc.get("manifest_sha256") != manifest_sha:
        raise ValueError(
            f"dev_start_check.json manifest_sha256 mismatch: {sc_doc.get('manifest_sha256')!r} vs {manifest_sha!r}"
        )
    tasks = sc_doc.get("tasks")
    if not isinstance(tasks, Mapping):
        raise ValueError("dev_start_check.json missing tasks mapping")
    task_sc = tasks.get(task)
    if not isinstance(task_sc, Mapping):
        raise ValueError(f"dev_start_check.json missing entry for task {task!r}")
    if task_sc.get("gate_verdict_allowed") is not False:
        raise ValueError(
            f"dev_start_check.json task {task!r} must have gate_verdict_allowed=false, "
            f"got {task_sc.get('gate_verdict_allowed')!r}"
        )
    if task_sc.get("task") != task:
        raise ValueError(f"dev_start_check.json task mismatch: {task_sc.get('task')!r} vs {task!r}")
    adopted = task_sc.get("adopted")
    if type(adopted) is not bool:
        raise ValueError(
            f"dev_start_check.json task {task!r} adopted must be a strict bool, got {adopted!r}"
        )
    if prereg_text is not None and sc_sha not in prereg_text:
        raise ValueError("dev_start_check.json SHA-256 missing from preregistration markdown")
    if require_adopted_true and adopted is not True:
        raise RuntimeError(
            f"Task ({model_key}, {task}) did not meet V5-08 start conditions. "
            "Do not open v5_eval unless --force-diagnostic is explicitly set."
        )
    return adopted


def _check_v5_eval_prereqs(
    *,
    out_dir: Path,
    exp_out_model_dir: Path,
    adapter_path: Path,
    manifest_sha: str,
    model_key: str,
    task: str,
    prereg_path_arg: str | Path | None,
    exp_id: str | None = None,
    force_diagnostic: bool = False,
    num_adopted_pairs: int | None = 1,
) -> dict[str, Any]:
    """Unified pre-eval gate shared by extract-and-generate and train-and-eval for v5_eval."""
    import torch

    eff_exp_id = exp_id if exp_id is not None else exp_out_model_dir.parent.name
    start_check_path = exp_out_model_dir / "dev_start_check.json"
    if not start_check_path.is_file():
        raise RuntimeError(
            f"Task ({model_key}, {task}) missing dev_start_check.json at {start_check_path}. "
            "dev_start_check.json is required for v5_eval even with --force-diagnostic."
        )
    if not prereg_path_arg or not Path(prereg_path_arg).is_file():
        raise ValueError("--prereg-path pointing to a frozen preregistration markdown is required for v5_eval")
    prereg_path = Path(prereg_path_arg)
    prereg_raw = prereg_path.read_bytes()
    if b"\r" in prereg_raw:
        raise ValueError(f"CR byte found in preregistration markdown: {prereg_path}")
    prereg_text = prereg_raw.decode("utf-8")
    prereg_posix = prereg_path.as_posix()
    prereg_sha = _sha256_bytes(prereg_raw)

    sc_doc, start_check_sha = _read_json_no_cr(start_check_path, label=str(start_check_path))
    start_ok = _validate_start_check_doc(
        sc_doc,
        sc_sha=start_check_sha,
        exp_id=eff_exp_id,
        model_key=model_key,
        manifest_sha=manifest_sha,
        task=task,
        prereg_text=prereg_text,
        require_adopted_true=not force_diagnostic,
    )

    dev_sel_path = out_dir / "dev_selection.json"
    if not dev_sel_path.is_file():
        raise FileNotFoundError(f"Missing dev_selection.json required for v5_eval: {dev_sel_path}")
    dev_sel, dev_sel_sha = _read_json_no_cr(dev_sel_path)
    if (dev_sel.get("manifest_sha256") != manifest_sha
            or dev_sel.get("model_key") != model_key
            or dev_sel.get("task") != task):
        raise ValueError("dev_selection.json metadata mismatch")
    if dev_sel_sha not in prereg_text:
        raise ValueError("dev_selection.json SHA-256 missing from preregistration markdown")

    if not adapter_path.is_file():
        raise FileNotFoundError(f"Missing frozen adapter cache: {adapter_path}")
    adapters_sha = _sha256_file(adapter_path)
    expected_adapters_sha = dev_sel.get("adapters_sha256")
    if not isinstance(expected_adapters_sha, str) or not expected_adapters_sha:
        raise ValueError("dev_selection.json missing adapters_sha256")
    if adapters_sha != expected_adapters_sha:
        raise ValueError(
            f"Frozen adapter SHA-256 mismatch against dev_selection.json: "
            f"got {adapters_sha}, expected {expected_adapters_sha}"
        )
    if adapters_sha not in prereg_text:
        raise ValueError("Frozen adapter SHA-256 missing from preregistration markdown")

    saved_adapters = torch.load(adapter_path, map_location="cpu", weights_only=True)
    for field in ("manifest_sha256", "model_key", "task", "best_1layer_key", "best_decoder_arm", "best_ja_arm", "best_ja_embed_arm"):
        exp_val = manifest_sha if field == "manifest_sha256" else (
            model_key if field == "model_key" else (task if field == "task" else dev_sel[field])
        )
        if saved_adapters.get(field) != exp_val:
            raise ValueError(f"Frozen adapter cache {field} mismatch against dev_selection.json")

    best_1l = dev_sel.get("best_1layer_key")
    best_dec = dev_sel.get("best_decoder_arm")
    best_swap = dev_sel.get("best_decoder_swapped_arm")
    best_ja = dev_sel.get("best_ja_arm")
    best_ja_emb = dev_sel.get("best_ja_embed_arm")
    for field, val in (
        ("best_1layer_key", best_1l),
        ("best_decoder_arm", best_dec),
        ("best_decoder_swapped_arm", best_swap),
        ("best_ja_arm", best_ja),
        ("best_ja_embed_arm", best_ja_emb),
    ):
        if not isinstance(val, str) or not val:
            raise ValueError(f"dev_selection.json missing or invalid {field}: {val!r}")
        if val not in prereg_text:
            raise ValueError(f"{field} ({val!r}) missing from preregistration markdown")
    if not best_dec.endswith("_linear") or best_swap != best_dec.replace("_linear", "_swapped"):
        raise ValueError(f"best_decoder_swapped_arm mismatch: {best_swap!r} vs {best_dec!r}")
    dev_arms = dev_sel.get("arm_summaries_dev")
    if not isinstance(dev_arms, dict) or not all(k in dev_arms for k in JA_EMBED_CANDIDATES):
        raise ValueError(
            f"dev_selection.json arm_summaries_dev missing required JA embed candidates: {JA_EMBED_CANDIDATES!r}"
        )
    exp_emb = max(JA_EMBED_CANDIDATES, key=lambda k: (float(dev_arms[k]["accuracy"]), -JA_EMBED_CANDIDATES.index(k)))
    if best_ja_emb != exp_emb:
        raise ValueError(
            f"best_ja_embed_arm mismatch against dev_selection arm_summaries_dev: {best_ja_emb!r} vs {exp_emb!r}"
        )

    if num_adopted_pairs is not None:
        if type(num_adopted_pairs) is not int or num_adopted_pairs < 1:
            raise ValueError(f"num_adopted_pairs must be a positive int, got {num_adopted_pairs!r}")
        m_bonf = 3 * num_adopted_pairs
        declared_pairs = {int(x) for x in re.findall(r"\bnum_adopted_pairs\s*[=:]\s*(\d+)\b", prereg_text)}
        declared_m = {int(x) for x in re.findall(r"\b(?:bonferroni_m|m_bonferroni)\s*[=:]\s*(\d+)\b", prereg_text)}
        if declared_pairs != {num_adopted_pairs}:
            raise ValueError(
                f"num_adopted_pairs ({num_adopted_pairs}) does not match preregistration markdown declarations: {sorted(declared_pairs)!r}"
            )
        if declared_m != {m_bonf}:
            raise ValueError(
                f"m_bonferroni ({m_bonf}) does not match preregistration markdown declarations: {sorted(declared_m)!r}"
            )

    return {
        "start_ok": start_ok,
        "start_check_sha": start_check_sha,
        "prereg_posix": prereg_posix,
        "prereg_sha": prereg_sha,
        "prereg_text": prereg_text,
        "dev_sel": dev_sel,
        "dev_sel_sha": dev_sel_sha,
        "adapters_sha": adapters_sha,
        "saved_adapters": saved_adapters,
    }


def _signal_obj_matches_context(
    obj: Mapping[str, Any],
    *,
    entry: Mapping[str, Any],
    model_key: str,
    revision: str,
    task: str,
    layer_indices: Sequence[int],
    expected_tail_ids: Sequence[int],
    post_image_tail_sha: str,
    esig: Mapping[str, str] | None = None,
    expected_prereg_sha: str | None = None,
    force_diagnostic: bool = False,
) -> tuple[bool, str]:
    meta_m = obj.get("_meta_match")
    if not isinstance(meta_m, Mapping):
        return False, "missing _meta_match"
    _inspect_force_diagnostic_state(
        meta_m, f"signal cache {entry['child_id']!r}", reject=not force_diagnostic,
    )
    if expected_prereg_sha is not None:
        got_pr = meta_m.get("prereg_sha256")
        if got_pr is not None and got_pr != expected_prereg_sha:
            if not force_diagnostic:
                raise ValueError(
                    f"v5_eval signal cache for {entry['child_id']!r} bound to different prereg_sha256: "
                    f"{got_pr!r} != {expected_prereg_sha!r}"
                )
            return False, f"_meta_match[prereg_sha256]={got_pr!r} != {expected_prereg_sha!r}"
        if got_pr != expected_prereg_sha:
            return False, f"_meta_match[prereg_sha256]={got_pr!r} != {expected_prereg_sha!r}"
    checks = (
        ("child_id", entry["child_id"]),
        ("parent_id", entry["parent_id"]),
        ("task", task),
        ("image_sha256", entry["image_sha256"]),
        ("model_key", model_key),
        ("revision", revision),
        ("layer_indices_1based", [int(x) for x in layer_indices]),
        ("tail_extraction_mode", "prompt_matched_v2"),
        ("pre_norm_hook", True),
        ("prompt_sha256", post_image_tail_sha),
    )
    for k, exp in checks:
        if meta_m.get(k) != exp:
            return False, f"_meta_match[{k}]={meta_m.get(k)!r} != {exp!r}"
    if esig is not None and meta_m.get("env_sig") != dict(esig):
        return False, f"_meta_match[env_sig]={meta_m.get('env_sig')!r} != {dict(esig)!r}"
    ext_meta = obj.get("_extract_meta")
    if not isinstance(ext_meta, Mapping):
        return False, "missing _extract_meta"
    if ext_meta.get("tail_token_ids") != [int(x) for x in expected_tail_ids]:
        return False, (
            f"_extract_meta[tail_token_ids]={ext_meta.get('tail_token_ids')!r} "
            f"!= {[int(x) for x in expected_tail_ids]!r}"
        )
    return True, "ok"


def _eval_start_check_task(
    model,
    processor,
    sym_ids: Sequence[int],
    entries: Sequence[Mapping[str, Any]],
    image_dir: Path,
    *,
    task_name: str,
    diagnostic_only: bool = False,
) -> dict[str, Any]:
    entries_by_id = {e["child_id"]: e for e in entries}
    direct_recs = _eval_direct_image_records(model, processor, sym_ids, entries, image_dir)
    num_prefix = {e["child_id"]: build_numeric_table_text(e["oracles"]) + "\n" for e in entries}
    none_prefix = {e["child_id"]: "" for e in entries}
    numeric_recs, _ = _eval_text_prompts_records(model, processor, sym_ids, entries, num_prefix, batch_size=1)
    none_recs, _ = _eval_text_prompts_records(model, processor, sym_ids, entries, none_prefix, batch_size=1)

    d_sum = _summarize_arm_records(direct_recs, entries_by_id)
    n_sum = _summarize_arm_records(numeric_recs, entries_by_id)
    z_sum = _summarize_arm_records(none_recs, entries_by_id)
    p_none = _parent_scores_from_records(none_recs)
    pids = sorted(p_none)
    none_boot = stratified_paired_bootstrap_bonferroni(
        {"none_text_parent_mean": [p_none[p]["mean_score"] for p in pids]},
        [p_none[p]["stratum"] for p in pids],
        draws=BOOTSTRAP_DRAWS,
        seed=BOOTSTRAP_SEED,
        m_bonferroni=1,
    )
    none_ci_lo = float(none_boot["differences"]["none_text_parent_mean"]["lower95"])
    none_ci_hi = float(none_boot["differences"]["none_text_parent_mean"]["upper95"])
    direct_ok = d_sum["parent_mean_accuracy"] >= 0.75
    numeric_ok = n_sum["parent_mean_accuracy"] >= 0.90
    none_ok, none_band_ok, none_ci_ok = _none_text_start_ok(
        float(z_sum["accuracy"]), float(z_sum["parent_mean_accuracy"]), none_ci_lo
    )
    adopted = bool((not diagnostic_only) and direct_ok and numeric_ok and none_ok)
    return {
        "gate_verdict_allowed": False,
        "task": task_name,
        "diagnostic_only": bool(diagnostic_only),
        "images": len(entries),
        "parents": len(pids),
        "direct_image": d_sum,
        "numeric_table": n_sum,
        "none_text": z_sum,
        "none_text_parent_ci95": {"lower95": none_ci_lo, "upper95": none_ci_hi},
        "direct_ge_075": bool(direct_ok),
        "numeric_ge_090": bool(numeric_ok),
        "none_abs_diff_le_010": bool(none_band_ok),
        "none_ci_lower_le_025": bool(none_ci_ok),
        "bias_or_leakage_warning": bool(not none_ok),
        "adopted": adopted,
    }


def _compute_resolution_flip_stats(entries_768: Sequence[Mapping[str, Any]], entries_448: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    by_p7 = {e["parent_id"]: e for e in entries_768}
    by_p4 = {e["parent_id"]: e for e in entries_448}
    common = sorted(set(by_p7) & set(by_p4))
    flips = 0
    total = 0
    by_feat: dict[str, int] = {f: 0 for f in FEATURES}
    for pid in common:
        for f in FEATURES:
            total += 1
            if by_p7[pid]["oracles"][f]["argmax"] != by_p4[pid]["oracles"][f]["argmax"]:
                flips += 1
                by_feat[f] += 1
    return {
        "paired_parents": len(common),
        "total_questions": total,
        "argmax_flips": flips,
        "argmax_flip_rate": (flips / total) if total else None,
        "flips_by_feature": by_feat,
    }


def _start_check_prompt_signature(processor=None) -> str:
    tok = getattr(processor, "tokenizer", processor) if processor is not None else None
    sample_table_prefix = (
        build_numeric_table_text({f: {"values": {q: 0.123456 for q in QUADRANTS}} for f in FEATURES}) + "\n"
    )
    payload: dict[str, Any] = {
        "question_bank": _receiver_question_bank_signature(),
        "answer_instruction": ANSWER_INSTRUCTION,
        "ja_sender_header": JA_SENDER_HEADER,
        "table_format_version": TABLE_FORMAT_VERSION,
        "rounding_rule": BOTTLENECK_ROUNDING_RULE,
        "sample_numeric_table_prefix": sample_table_prefix,
    }
    if processor is not None and hasattr(tok, "apply_chat_template") and hasattr(tok, "encode"):
        rows: list[list[Any]] = []
        mm_rows: list[list[Any]] = []
        for feat in FEATURES:
            for shift in range(4):
                qt, _ = build_feature_question(feat, shift)
                for pfx in ("", sample_table_prefix, JA_SENDER_HEADER):
                    if hasattr(processor, "apply_chat_template"):
                        rendered = render_chat(processor, [{"role": "user", "content": pfx + qt}], add_generation_prompt=True)
                    else:
                        rendered = tok.apply_chat_template(
                            [{"role": "user", "content": pfx + qt}],
                            tokenize=False, add_generation_prompt=True, enable_thinking=False,
                        )
                    rows.append([feat, shift, pfx, [int(x) for x in tok.encode(rendered, add_special_tokens=False)]])
                try:
                    mm_rendered = render_chat(
                        processor,
                        [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": qt}]}],
                        add_generation_prompt=True,
                    )
                    mm_rows.append([feat, shift, [int(x) for x in tok.encode(mm_rendered, add_special_tokens=False)]])
                except Exception:
                    pass
        payload["tokenized_prompts"] = rows
        if mm_rows:
            payload["tokenized_direct_image_prompts"] = mm_rows
    return _canonical_json_sha(payload)


def _run_start_check(args) -> dict[str, Any]:
    import torch

    mk = args.model_key
    _, all_entries, manifest_sha = load_colab_manifest(args.manifest)
    dev_by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e in all_entries:
        if e["split"] == "dev":
            dev_by_task[e["task"]].append(e)
    for t in dev_by_task:
        dev_by_task[t].sort(key=lambda x: x["child_id"])

    model, processor, snap, spec = _load_colab_model(
        mk, Path(args.model_dir), models_json_path=args.models_json,
        verify_shard_hashes=not args.skip_shard_hash,
    )
    esig = env_signature()
    start_check_prompt_sha = _start_check_prompt_signature(processor)
    cache_root = Path(args.cache_dir) / args.exp_id / mk
    cache_root.mkdir(parents=True, exist_ok=True)
    ckpt_path = cache_root / "start_check_tasks.json"
    cached_tasks: dict[str, Any] = {}
    if ckpt_path.is_file():
        ck = json.loads(ckpt_path.read_text(encoding="utf-8"))
        if (ck.get("manifest_sha256") == manifest_sha
                and ck.get("revision") == spec["revision"]
                and ck.get("env_sig") == esig
                and ck.get("start_check_prompt_sha256") == start_check_prompt_sha):
            cached_tasks = dict(ck.get("tasks", {}))
    try:
        sym_ids = _check_answer_tokens(processor, spec)
        eos_ids = _eos_token_ids(model, processor, spec)
        task_results: dict[str, Any] = {}
        for tname in (*PRIMARY_TASKS, *DIAGNOSTIC_448_TASKS):
            if tname not in dev_by_task:
                continue
            if tname in cached_tasks:
                task_results[tname] = cached_tasks[tname]
                continue
            is_diag = tname in DIAGNOSTIC_448_TASKS
            t_dir = Path(args.image_dir) / tname if (Path(args.image_dir) / tname).is_dir() else Path(args.image_dir)
            task_results[tname] = _eval_start_check_task(
                model, processor, sym_ids, dev_by_task[tname], t_dir,
                task_name=tname, diagnostic_only=is_diag,
            )
            _check_vram(snap["limit_bytes"], f"{mk}_start_check_{tname}")
            cached_tasks[tname] = task_results[tname]
            _write_json_lf(ckpt_path, {
                "manifest_sha256": manifest_sha, "revision": spec["revision"],
                "env_sig": esig, "start_check_prompt_sha256": start_check_prompt_sha,
                "tasks": cached_tasks,
            })

        legacy_diag = None
        if args.legacy_manifest and args.legacy_image_dir:
            _, leg_entries, leg_sha = load_colab_manifest(args.legacy_manifest, task_filter=None)
            leg_dev = sorted([e for e in leg_entries if e["split"] == "dev"], key=lambda x: x["child_id"])
            for e in leg_dev:
                e["resolution"] = 448
                e["task"] = "legacy_448"
            if "legacy_448" in cached_tasks:
                legacy_diag = cached_tasks["legacy_448"]
            else:
                legacy_diag = _eval_start_check_task(
                    model, processor, sym_ids, leg_dev, Path(args.legacy_image_dir),
                    task_name="legacy_448", diagnostic_only=True,
                )
                _check_vram(snap["limit_bytes"], f"{mk}_start_check_legacy_448")
                legacy_diag["legacy_manifest_sha256"] = leg_sha
                cached_tasks["legacy_448"] = legacy_diag
                _write_json_lf(ckpt_path, {
                    "manifest_sha256": manifest_sha, "revision": spec["revision"],
                    "env_sig": esig, "start_check_prompt_sha256": start_check_prompt_sha,
                    "tasks": cached_tasks,
                })

        # VRAM probe: 1 x 8192-token generation (cache=None)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        probe_task = PRIMARY_TASKS[0] if PRIMARY_TASKS[0] in dev_by_task else next(iter(dev_by_task))
        probe_entry = dev_by_task[probe_task][0]
        probe_dir = Path(args.image_dir) / probe_task if (Path(args.image_dir) / probe_task).is_dir() else Path(args.image_dir)
        probe_rgb = _load_png_verified(probe_dir, probe_entry)
        p_batch = _encode_image_batch(processor, probe_rgb, STRUCTURED_JA_PROMPT_V2, "cuda")
        reset_model_state(model)
        with torch.inference_mode():
            gen_out = model.generate(
                **p_batch, do_sample=False, max_new_tokens=8192,
                eos_token_id=eos_ids, cache=None, use_cache=True,
            )
        gen_len = int(gen_out.shape[1] - p_batch["input_ids"].shape[1])
        del gen_out, p_batch
        peak_gen = _check_vram(snap["limit_bytes"], f"{mk}_gen8192")
        res_flips = {}
        for base_t, t448 in (("natural_768", "natural_448"), ("controlled_768", "controlled_448")):
            if base_t in dev_by_task and t448 in dev_by_task:
                res_flips[f"{base_t}_vs_{t448}"] = _compute_resolution_flip_stats(dev_by_task[base_t], dev_by_task[t448])
    finally:
        del model, processor
        gc.collect()
        torch.cuda.empty_cache()

    adopted_tasks = [t for t in PRIMARY_TASKS if t in task_results and task_results[t]["adopted"]]
    rejected_tasks = [t for t in PRIMARY_TASKS if t in task_results and not task_results[t]["adopted"]]
    report = {
        "protocol": START_CHECK_PROTOCOL,
        "gate_verdict_allowed": False,
        "table_format_version": TABLE_FORMAT_VERSION,
        "exp_id": args.exp_id,
        "model_key": mk,
        "repo": spec["repo"],
        "revision": spec["revision"],
        "manifest_sha256": manifest_sha,
        "env_sig": esig,
        "start_check_prompt_sha256": start_check_prompt_sha,
        "legacy_448_diagnostic": legacy_diag,
        "tasks": task_results,
        "resolution_448_vs_768_dev": res_flips,
        "adopted_tasks": adopted_tasks,
        "rejected_tasks": rejected_tasks,
        "vram_stress": {
            "gen8192_generated_tokens": gen_len,
            "gen8192_peak_reserved_bytes": peak_gen,
            "limit_bytes": snap["limit_bytes"],
        },
    }
    out_dir = Path(args.out_dir) / args.exp_id / mk
    _write_json_lf(out_dir / "dev_start_check.json", report)
    return report


# ---------------------------------------------------------------------------
# V5-09/10 Extraction & Greedy Generation (no StaticCache, resumable)
# ---------------------------------------------------------------------------

def _generate_one_greedy_nocache(model, processor, rgb, prompt_text: str, max_new_tokens: int, eos_ids: Sequence[int], *, sender_forward_calls: int = 1) -> dict[str, Any]:
    import torch

    tok = processor.tokenizer
    batch = _encode_image_batch(processor, rgb, prompt_text, "cuda")
    prompt_len = int(batch["input_ids"].shape[1])
    eos_set = set(int(x) for x in eos_ids)
    reset_model_state(model)
    with torch.inference_mode():
        out = model.generate(
            **batch,
            do_sample=False,
            max_new_tokens=max_new_tokens,
            eos_token_id=list(eos_ids),
            cache=None,
            use_cache=True,
        )
    gen_ids = [int(x) for x in out[0, prompt_len:].tolist()]
    if any(t in eos_set for t in gen_ids):
        cut = next(i for i, t in enumerate(gen_ids) if t in eos_set)
        gen_ids = gen_ids[:cut + 1]
        stop = "eos"
    else:
        stop = "max_new_tokens"
    clean_ids = gen_ids[:-1] if (gen_ids and gen_ids[-1] in eos_set) else gen_ids
    text = tok.decode(clean_ids, skip_special_tokens=True)
    return {
        "prompt_tokens": prompt_len,
        "generated_tokens": len(gen_ids),
        "token_ids": gen_ids,
        "text": text,
        "stop_reason": stop,
        "sender_forward_calls": sender_forward_calls,
    }


def _positive_int(raw: str) -> int:
    val = int(raw)
    if val < 1:
        raise argparse.ArgumentTypeError(f"Expected integer >= 1, got {val}")
    return val


def _generate_batch_greedy_nocache(
    model,
    processor,
    rgbs: Sequence[Any],
    prompt_text: str,
    max_new_tokens: int,
    eos_ids: Sequence[int],
    *,
    sender_forward_calls: int = 1,
    device: str = "cuda",
) -> list[dict[str, Any]]:
    import torch

    if not rgbs:
        return []
    tok = processor.tokenizer
    chat = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt_text}]}]
    rendered = render_chat(processor, chat, add_generation_prompt=True)
    enc = processor(text=[rendered] * len(rgbs), images=[[img] for img in rgbs], return_tensors="pt")
    batch = {k: v.to(device) if hasattr(v, "to") else v for k, v in enc.items()}
    attn = batch.get("attention_mask")
    if attn is not None and not bool((attn == 1).all().item()):
        raise ValueError("Zero-padding assertion failed: attention_mask contains padding in image batch")
    prompt_len = int(batch["input_ids"].shape[1])
    eos_set = set(int(x) for x in eos_ids)
    reset_model_state(model)
    with torch.inference_mode():
        out = model.generate(
            **batch,
            do_sample=False,
            max_new_tokens=max_new_tokens,
            eos_token_id=list(eos_ids),
            cache=None,
            use_cache=True,
        )
    if int(out.shape[0]) != len(rgbs):
        raise ValueError(f"Expected {len(rgbs)} generated rows, got {int(out.shape[0])}")
    results: list[dict[str, Any]] = []
    for b in range(len(rgbs)):
        gen_ids = [int(x) for x in out[b, prompt_len:].tolist()]
        if any(t in eos_set for t in gen_ids):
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
        })
    return results


def _plan_generation_batches(
    entries: Sequence[Mapping[str, Any]],
    gen_batch_size: int,
) -> list[tuple[str, int, list[dict[str, Any]], list[str]]]:
    if type(gen_batch_size) is not int or gen_batch_size < 1:
        raise ValueError(f"gen_batch_size must be a positive int, got {gen_batch_size!r}")
    by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e in entries:
        by_split[e["split"]].append(dict(e))
    plan: list[tuple[str, int, list[dict[str, Any]], list[str]]] = []
    for sp in SPLITS:
        sp_entries = sorted(by_split.get(sp, ()), key=lambda x: x["child_id"])
        for batch_idx, first in enumerate(range(0, len(sp_entries), gen_batch_size)):
            chunk = sp_entries[first:first + gen_batch_size]
            plan.append((sp, batch_idx, chunk, [e["child_id"] for e in chunk]))
    return plan


def _write_jsonl_lf_atomic(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in rows).encode("utf-8")
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        tmp.write_bytes(raw)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def _regen_prompt(limit: int, base_prompt: str) -> str:
    return f"上限{int(limit)}トークン以内で、{base_prompt}"


def _receiver_question_bank_signature() -> dict[str, list[list[Any]]]:
    return {
        feat: [[q_text, sym_map] for q_text, sym_map in (build_feature_question(feat, s) for s in range(4))]
        for feat in FEATURES
    }


def _compute_ja_arm_input_sha256(
    arm_name: str,
    m_map: Mapping[str, Mapping[str, Any]],
    prompt_hashes: Mapping[str, str],
) -> str:
    if arm_name.startswith("free_ja"):
        stem_hashes = {
            "free_ja": prompt_hashes.get("free_ja"),
            "regen_32": prompt_hashes.get("free_ja_regen_32") or _sha256_bytes(_regen_prompt(32, FREE_JA_PROMPT).encode("utf-8")),
            "regen_256": prompt_hashes.get("free_ja_regen_256") or _sha256_bytes(_regen_prompt(256, FREE_JA_PROMPT).encode("utf-8")),
        }
    elif arm_name.startswith("structured_ja"):
        stem_hashes = {
            "structured_ja_v2": prompt_hashes.get("structured_ja"),
            "regen_32": prompt_hashes.get("structured_ja_regen_32") or _sha256_bytes(_regen_prompt(32, STRUCTURED_JA_PROMPT_V2).encode("utf-8")),
            "regen_256": prompt_hashes.get("structured_ja_regen_256") or _sha256_bytes(_regen_prompt(256, STRUCTURED_JA_PROMPT_V2).encode("utf-8")),
        }
    else:
        raise ValueError(f"Unknown JA arm_name: {arm_name!r}")
    items = [
        [
            cid,
            m.get("text"),
            m.get("receiver_body_tokens"),
            m.get("utf8_bytes"),
            m.get("sender_generated_token_ids_len"),
            m.get("sender_stop_reason"),
            m.get("stop_reason"),
            m.get("body_truncated_for_delivery"),
        ]
        for cid, m in sorted(m_map.items())
    ]
    return _canonical_json_sha({
        "arm_name": arm_name,
        "stem_prompt_hashes": stem_hashes,
        "receiver_constants": {
            "RECEIVER_PREFIX": RECEIVER_PREFIX,
            "RECEIVER_SUFFIX": RECEIVER_SUFFIX,
            "ANSWER_INSTRUCTION": ANSWER_INSTRUCTION,
            "sender_header": JA_SENDER_HEADER,
        },
        "question_bank": _receiver_question_bank_signature(),
        "items": items,
    })


def _compute_ja_embed_input_sha256(
    stem: str,
    split_mode: str,
    target_256_map: Mapping[str, Mapping[str, Any]],
    train_256_map: Mapping[str, Mapping[str, Any]] | None,
    dev_256_map: Mapping[str, Mapping[str, Any]] | None,
    prompt_hashes: Mapping[str, str],
) -> str:
    if stem not in ("free_ja", "structured_ja"):
        raise ValueError(f"Unknown JA stem: {stem!r}")

    def _pack(m_map: Mapping[str, Mapping[str, Any]] | None):
        if m_map is None:
            return None
        return [[cid, m.get("text")] for cid, m in sorted(m_map.items())]

    payload: dict[str, Any] = {
        "stem": stem,
        "split_mode": split_mode,
        "stem_prompt_hash": prompt_hashes.get(stem),
        "question_bank": _receiver_question_bank_signature(),
        "target_256": _pack(target_256_map),
    }
    if split_mode == "dev":
        payload["train_256"] = _pack(train_256_map)
        payload["dev_256"] = _pack(dev_256_map)
    return _canonical_json_sha(payload)


def _check_step_peak_value(sp: Any, limit_bytes: int | None, label: str, *, required: bool = True) -> int | None:
    if sp is None and not required:
        return None
    if type(sp) is not int or sp < 0:
        raise RuntimeError(f"[{label}] Missing or invalid step_peak_reserved_bytes: {sp!r}")
    if limit_bytes is not None and sp > limit_bytes:
        raise RuntimeError(
            f"[{label}] Recorded step_peak_reserved_bytes ({sp} B) exceeded 85% limit ({limit_bytes} B)"
        )
    return sp


def _checked_live_vram(limit_bytes: int | None, label: str) -> int:
    raw = _check_vram(limit_bytes, label)
    val = int(raw) if raw is not None else 0
    if limit_bytes is not None and val > limit_bytes:
        raise RuntimeError(f"[{label}] Peak reserved VRAM ({val} B) exceeded 85% limit ({limit_bytes} B)")
    return val


def _receiver_input_schedule_signature(
    model,
    processor,
    slot_token_id: int,
    n_slots: int,
    *,
    prefix_text: str | None = None,
    suffix_text: str | None = None,
    allow_stub_tokenizer: bool = False,
) -> str:
    defaults = list(_build_slot_receiver_ids.__defaults__ or ())
    kwdefaults = sorted((_build_slot_receiver_ids.__kwdefaults__ or {}).items())
    tok = getattr(processor, "tokenizer", processor) if processor is not None else None
    can_tokenize = (
        processor is not None
        and hasattr(tok, "apply_chat_template")
        and hasattr(tok, "encode")
        and hasattr(model, "config")
    )
    if not can_tokenize and not allow_stub_tokenizer:
        raise ValueError(
            "Tokenizer with apply_chat_template and encode (and model.config) is required "
            "for _receiver_input_schedule_signature (set allow_stub_tokenizer=True only for tiny unit tests)"
        )
    payload: dict[str, Any] = {
        "slot_token_id": int(slot_token_id),
        "n_slots": int(n_slots),
        "receiver_prefix": RECEIVER_PREFIX,
        "receiver_suffix": RECEIVER_SUFFIX,
        "build_slot_defaults": defaults,
        "build_slot_kwdefaults": kwdefaults,
        "explicit_prefix_text": prefix_text,
        "explicit_suffix_text": suffix_text,
        "question_bank": _receiver_question_bank_signature(),
    }
    if can_tokenize:
        slot_rows: list[list[Any]] = []
        text_rows: list[list[Any]] = []
        for feat in FEATURES:
            for shift in range(4):
                qt, _ = build_feature_question(feat, shift)
                if prefix_text is None and suffix_text is None:
                    ids, s0, s1 = _build_slot_receiver_ids(tok, model.config, slot_token_id, n_slots, qt)
                else:
                    eff_pfx = RECEIVER_PREFIX if prefix_text is None else prefix_text
                    eff_sfx = RECEIVER_SUFFIX if suffix_text is None else suffix_text
                    ids, s0, s1 = _build_slot_receiver_ids(
                        tok, model.config, slot_token_id, n_slots, qt,
                        prefix_text=eff_pfx, suffix_text=eff_sfx,
                    )
                slot_rows.append([feat, shift, [int(x) for x in ids], int(s0), int(s1)])
                for pfx in ("", JA_SENDER_HEADER):
                    if hasattr(processor, "apply_chat_template"):
                        rendered = render_chat(processor, [{"role": "user", "content": pfx + qt}], add_generation_prompt=True)
                    else:
                        rendered = tok.apply_chat_template(
                            [{"role": "user", "content": pfx + qt}],
                            tokenize=False, add_generation_prompt=True, enable_thinking=False,
                        )
                    text_rows.append([feat, shift, pfx, [int(x) for x in tok.encode(rendered, add_special_tokens=False)]])
        payload["slot_tokenized"] = slot_rows
        payload["text_tokenized"] = text_rows
    return _canonical_json_sha(payload)


def _run_extract_and_generate(args) -> dict[str, Any]:
    import torch

    mk = args.model_key
    task = args.task
    target_splits = tuple(args.splits) if args.splits else ("train", "dev")
    prereq_mode = getattr(args, "prereq_mode", "standard")
    signals_only = bool(getattr(args, "signals_only", False))
    if prereq_mode in ("bottleneck", "receiver-input"):
        catalog_ext = load_models_catalog(args.models_json)
        if mk not in catalog_ext:
            raise ValueError(f"Unknown model_key {mk!r}; expected one of {sorted(catalog_ext)}")
        _bottleneck_arm_spec_for_spec(catalog_ext[mk], mk)
    elif prereq_mode == "direct-layer12":
        catalog_ext = load_models_catalog(args.models_json)
        if mk not in catalog_ext:
            raise ValueError(f"Unknown model_key {mk!r}; expected one of {sorted(catalog_ext)}")
        _direct_layer_arm_spec_for_spec(catalog_ext[mk], mk)
        _validate_direct_l12_sender_prompt(DIRECT_L12_SENDER_PROMPT)
        signals_only = signals_only or bool(getattr(args, "skip_ja_gen", False))
    _, entries, manifest_sha = load_colab_manifest(args.manifest, task_filter=task)
    sel_entries = sorted([e for e in entries if e["split"] in target_splits], key=lambda x: (x["split"], x["child_id"]))
    if not sel_entries:
        raise ValueError(f"No manifest entries matched task={task!r}, splits={target_splits!r}")
    out_dir = Path(args.out_dir) / args.exp_id / mk / task
    cache_root = Path(args.cache_dir) / args.exp_id / mk / task
    direct_prompt_sha = (
        _sha256_bytes(DIRECT_L12_SENDER_PROMPT.encode("utf-8"))
        if prereq_mode == "direct-layer12" else None
    )
    sig_dir_name = f"signals_direct_{direct_prompt_sha[:12]}" if prereq_mode == "direct-layer12" else "signals"
    gen_dir_name = f"generations_direct_{direct_prompt_sha[:12]}" if prereq_mode == "direct-layer12" else "generations"
    sig_dir = cache_root / sig_dir_name
    gen_dir = cache_root / gen_dir_name
    companion_bri2_alt: list[dict[str, Any]] = []
    if prereq_mode == "direct-layer12" and "v5_eval" in target_splits and task == "controlled_768":
        eval_entries_primary = sorted([e for e in entries if e["split"] == "v5_eval"], key=lambda x: x["child_id"])
        companion_bri2_alt = _load_direct_l12_bri2_alt_entries(args.manifest, eval_entries_primary)
    prereg_sha = None
    force_diag = bool(getattr(args, "force_diagnostic", False))
    force_diag_used = False
    force_diag_history: list[dict[str, Any]] = []
    if "v5_eval" in target_splits:
        if prereq_mode == "bottleneck":
            gen_bs_pre = int(getattr(args, "gen_batch_size", 1))
            if gen_bs_pre < 1:
                raise ValueError(f"gen_batch_size must be >= 1, got {gen_bs_pre}")
            eval_entries_all = sorted([e for e in entries if e["split"] == "v5_eval"], key=lambda x: x["child_id"])
            d_seed = int(getattr(args, "derangement_seed", DERANGEMENT_SEED))
            d_sha = _canonical_json_sha(build_cross_parent_derangement_map(eval_entries_all, seed=d_seed))
            prereq = _check_bottleneck_eval_prereqs(
                out_dir=out_dir,
                exp_out_model_dir=Path(args.out_dir) / args.exp_id / mk,
                adapter_path=cache_root / f"adapters_bottleneck_{mk}_{task}.pt",
                ridge_path=cache_root / f"ridge_probe_{mk}_{task}.pt",
                manifest_sha=manifest_sha,
                model_key=mk,
                task=task,
                prereg_path_arg=args.prereg_path,
                derangement_seed=d_seed,
                derangement_map_sha256=d_sha,
                gen_batch_size=None if signals_only else gen_bs_pre,
                eval_batch_size=None,
                exp_id=args.exp_id,
                force_diagnostic=force_diag,
                models_json_path=args.models_json,
                require_extract_summary=False,
            )
        elif prereq_mode == "receiver-input":
            eval_entries_all = sorted([e for e in entries if e["split"] == "v5_eval"], key=lambda x: x["child_id"])
            dev_entries_count = sum(1 for e in entries if e["split"] == "dev")
            d_seed = int(getattr(args, "derangement_seed", DERANGEMENT_SEED))
            d_sha = _canonical_json_sha(build_cross_parent_derangement_map(eval_entries_all, seed=d_seed))
            prereq = _check_receiver_input_eval_prereqs(
                out_dir=out_dir,
                exp_out_model_dir=Path(args.out_dir) / args.exp_id / mk,
                mapper_path=cache_root / f"continuous_mappers_{mk}_{task}.pt",
                ridge_path=cache_root / f"ridge_probe_{mk}_{task}.pt",
                manifest_sha=manifest_sha,
                model_key=mk,
                task=task,
                prereg_path_arg=args.prereg_path,
                derangement_seed=d_seed,
                derangement_map_sha256=d_sha,
                eval_batch_size=None,
                exp_id=args.exp_id,
                force_diagnostic=force_diag,
                models_json_path=args.models_json,
                require_extract_summary=False,
                expected_dev_n_images=dev_entries_count,
            )
        elif prereq_mode == "direct-layer12":
            gen_bs_pre = int(getattr(args, "gen_batch_size", 1))
            if gen_bs_pre < 1:
                raise ValueError(f"gen_batch_size must be >= 1, got {gen_bs_pre}")
            eval_entries_all = sorted([e for e in entries if e["split"] == "v5_eval"], key=lambda x: x["child_id"])
            d_seed = int(getattr(args, "derangement_seed", DERANGEMENT_SEED))
            d_sha = _canonical_json_sha(build_cross_parent_derangement_map(eval_entries_all, seed=d_seed))
            prereq = _check_direct_layer12_eval_prereqs(
                out_dir=out_dir,
                exp_out_model_dir=Path(args.out_dir) / args.exp_id / mk,
                mapper_path=cache_root / f"direct_l12_mappers_{mk}_{task}.pt",
                manifest_sha=manifest_sha,
                model_key=mk,
                task=task,
                prereg_path_arg=args.prereg_path,
                derangement_seed=d_seed,
                derangement_map_sha256=d_sha,
                gen_batch_size=None if signals_only else gen_bs_pre,
                eval_batch_size=None,
                mapper_micro_batch=None,
                full256_batch_size=None,
                exp_id=args.exp_id,
                force_diagnostic=force_diag,
                models_json_path=args.models_json,
                require_extract_summary=False,
            )
        elif prereq_mode == "standard":
            prereq = _check_v5_eval_prereqs(
                out_dir=out_dir,
                exp_out_model_dir=Path(args.out_dir) / args.exp_id / mk,
                adapter_path=cache_root / f"adapters_{mk}_{task}.pt",
                manifest_sha=manifest_sha,
                model_key=mk,
                task=task,
                prereg_path_arg=args.prereg_path,
                exp_id=args.exp_id,
                force_diagnostic=force_diag,
                num_adopted_pairs=getattr(args, "num_adopted_pairs", None),
            )
        else:
            raise ValueError(f"Unsupported prereq_mode: {prereq_mode!r}")
        prereg_sha = prereq["prereg_sha"]
        if force_diag:
            # Any --force-diagnostic extraction touching v5_eval explicitly records taint,
            # even when dev start conditions passed, so downstream summaries cannot claim adoption.
            force_diag_used = True
        seen_ex: set[Path] = set()
        for cand_ex in (out_dir / f"extract_summary_{'_'.join(target_splits)}.json", out_dir / "extract_summary_v5_eval.json"):
            if cand_ex in seen_ex or not cand_ex.is_file():
                continue
            seen_ex.add(cand_ex)
            prev_doc, _ = _read_json_no_cr(cand_ex, label=str(cand_ex))
            prev_used, prev_hist = _inspect_force_diagnostic_state(
                prev_doc, str(cand_ex), reject=not force_diag,
            )
            if prev_used:
                force_diag_used = True
            force_diag_history = _merge_force_diagnostic_history(force_diag_history, prev_hist)
            prev_pr = prev_doc.get("prereg_sha256")
            if prev_pr not in (None, prereg_sha):
                if not force_diag:
                    raise ValueError(
                        f"Existing {cand_ex.name} bound to different prereg_sha256: "
                        f"{prev_pr!r} != {prereg_sha!r}"
                    )
                force_diag_used = True
                force_diag_history = _merge_force_diagnostic_history(
                    force_diag_history,
                    [{"previous_prereg_sha256": prev_pr, "new_prereg_sha256": prereg_sha, "splits": list(target_splits)}],
                )
        # Also inspect existing signal caches and messages.jsonl rows so deleting extract_summary_*.json cannot hide prior force-diagnostic overrides.
        sig_scan_pairs = [(sig_dir, e) for e in sel_entries if e["split"] == "v5_eval"]
        if companion_bri2_alt:
            alt_cache_scan = Path(args.cache_dir) / args.exp_id / mk / DIRECT_L12_BRI2_ALT_TASK
            sig_scan_pairs.extend((alt_cache_scan / sig_dir_name, e) for e in companion_bri2_alt)
        for s_dir_chk, e_chk in sig_scan_pairs:
            pt_chk = s_dir_chk / f"{e_chk['child_id']}.pt"
            if pt_chk.is_file():
                obj_chk = torch.load(pt_chk, map_location="cpu", weights_only=True)
                mm_chk = obj_chk.get("_meta_match") if isinstance(obj_chk, Mapping) else None
                if isinstance(mm_chk, Mapping):
                    p_u, p_h = _inspect_force_diagnostic_state(mm_chk, f"signal cache {e_chk['child_id']!r}", reject=not force_diag)
                    if p_u:
                        force_diag_used = True
                    force_diag_history = _merge_force_diagnostic_history(force_diag_history, p_h)
                    prev_pr = mm_chk.get("prereg_sha256")
                    if prev_pr not in (None, prereg_sha):
                        if not force_diag:
                            raise ValueError(
                                f"v5_eval signal cache for {e_chk['child_id']!r} bound to different prereg_sha256: "
                                f"{prev_pr!r} != {prereg_sha!r}"
                            )
                        force_diag_used = True
                        force_diag_history = _merge_force_diagnostic_history(
                            force_diag_history,
                            [{"previous_prereg_sha256": prev_pr, "new_prereg_sha256": prereg_sha, "splits": list(target_splits)}],
                        )
        gen_scan_pairs = [(gen_dir / "messages.jsonl", {e["child_id"] for e in sel_entries if e["split"] == "v5_eval"})]
        if companion_bri2_alt:
            alt_gen_scan = Path(args.cache_dir) / args.exp_id / mk / DIRECT_L12_BRI2_ALT_TASK / gen_dir_name / "messages.jsonl"
            gen_scan_pairs.append((alt_gen_scan, {e["child_id"] for e in companion_bri2_alt}))
        for gp_chk, cid_set_chk in gen_scan_pairs:
            if not gp_chk.is_file() or not cid_set_chk:
                continue
            raw_blns = [bln for bln in gp_chk.read_bytes().splitlines() if bln.strip()]
            for idx_ln, bln in enumerate(raw_blns):
                try:
                    row_chk = json.loads(bln.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    if idx_ln == len(raw_blns) - 1:
                        continue
                    raise
                if not isinstance(row_chk, Mapping) or row_chk.get("child_id") not in cid_set_chk:
                    continue
                r_u, r_h = _inspect_force_diagnostic_state(
                    row_chk, f"messages.jsonl row {row_chk.get('child_id')!r}", reject=not force_diag,
                )
                if r_u:
                    force_diag_used = True
                force_diag_history = _merge_force_diagnostic_history(force_diag_history, r_h)
                prev_pr = row_chk.get("prereg_sha256")
                if prev_pr not in (None, prereg_sha):
                    if not force_diag:
                        raise ValueError(
                            f"v5_eval messages.jsonl row {row_chk.get('child_id')!r} bound to different prereg_sha256: "
                            f"{prev_pr!r} != {prereg_sha!r}"
                        )
                    force_diag_used = True
                    force_diag_history = _merge_force_diagnostic_history(
                        force_diag_history,
                        [{"previous_prereg_sha256": prev_pr, "new_prereg_sha256": prereg_sha, "splits": list(target_splits)}],
                    )

    model, processor, snap, spec = _load_colab_model(
        mk, Path(args.model_dir), models_json_path=args.models_json,
        verify_shard_hashes=not args.skip_shard_hash,
    )
    esig = env_signature()
    eff_device = _infer_device(model)
    res_key = str(sel_entries[0]["resolution"])
    grid_spec = spec["grid_specs"][res_key]
    layer_indices = [int(x) for x in spec["capture_layers_1based"]]
    need_gen = (not signals_only) and (
        prereq_mode != "direct-layer12"
        or any(sp not in ("smoke", "train") for sp in target_splits)
        or bool(companion_bri2_alt)
    )
    eos_ids = _eos_token_ids(model, processor, spec) if need_gen else []
    sig_dir.mkdir(parents=True, exist_ok=True)
    if need_gen:
        gen_dir.mkdir(parents=True, exist_ok=True)
    t_dir = Path(args.image_dir) / task if (Path(args.image_dir) / task).is_dir() else Path(args.image_dir)
    prompt_hashes = _direct_l12_prompt_hashes() if prereq_mode == "direct-layer12" else _prompt_hashes()
    expected_tail_ids = [int(x) for x in spec["post_image_tail_token_ids"]]
    direct_ref_layer = (
        _direct_layer_arm_spec_for_spec(spec, mk)["reference_layer_1based"]
        if prereq_mode == "direct-layer12" else None
    )

    companion_summary: dict[str, Any] | None = None

    def _extract_signals_group(
        group_entries: Sequence[Mapping[str, Any]],
        group_sig_dir: Path,
        group_img_dir: Path,
        group_task: str,
        t0_ref: float,
    ) -> list[int]:
        group_peaks: list[int] = []
        group_sig_dir.mkdir(parents=True, exist_ok=True)
        for i, e in enumerate(group_entries):
            cid = e["child_id"]
            pt_path = group_sig_dir / f"{cid}.pt"
            exp_sig_pr = prereg_sha if (e["split"] == "v5_eval" and prereg_sha is not None) else None
            sig_fd_u = bool(force_diag_used) if e["split"] == "v5_eval" else False
            sig_fd_h = list(force_diag_history) if e["split"] == "v5_eval" else []
            if prereq_mode == "direct-layer12":
                exp_meta = {
                    "child_id": cid, "parent_id": e["parent_id"], "task": group_task,
                    "image_sha256": e["image_sha256"], "model_key": mk, "revision": spec["revision"],
                    "prereq_mode": "direct-layer12",
                    "reference_layer_1based": direct_ref_layer,
                    "layer_indices_1based": [direct_ref_layer],
                    "tail_extraction_mode": "direct_l12_image_only_v1",
                    "pre_norm_hook": True,
                    "prompt_sha256": direct_prompt_sha,
                    "env_sig": esig,
                    "force_diagnostic_used": sig_fd_u,
                    "force_diagnostic_history": sig_fd_h,
                }
            else:
                exp_meta = {
                    "child_id": cid, "parent_id": e["parent_id"], "task": group_task,
                    "image_sha256": e["image_sha256"], "model_key": mk, "revision": spec["revision"],
                    "layer_indices_1based": layer_indices, "tail_extraction_mode": "prompt_matched_v2",
                    "pre_norm_hook": True, "prompt_sha256": prompt_hashes["post_image_tail"],
                    "env_sig": esig,
                    "force_diagnostic_used": sig_fd_u,
                    "force_diagnostic_history": sig_fd_h,
                }
            if exp_sig_pr is not None:
                exp_meta["prereg_sha256"] = exp_sig_pr
            need = not pt_path.is_file()
            if not need:
                obj = torch.load(pt_path, map_location="cpu", weights_only=True)
                if prereq_mode == "direct-layer12":
                    ok_sig, _ = _direct_signal_obj_matches_context(
                        obj, entry=e, model_key=mk, revision=spec["revision"], task=group_task,
                        ref_layer_1based=direct_ref_layer, direct_prompt_sha=direct_prompt_sha,
                        esig=esig, expected_prereg_sha=exp_sig_pr, force_diagnostic=force_diag,
                    )
                else:
                    ok_sig, _ = _signal_obj_matches_context(
                        obj, entry=e, model_key=mk, revision=spec["revision"], task=group_task,
                        layer_indices=layer_indices, expected_tail_ids=expected_tail_ids,
                        post_image_tail_sha=prompt_hashes["post_image_tail"], esig=esig,
                        expected_prereg_sha=exp_sig_pr, force_diagnostic=force_diag,
                    )
                if not ok_sig:
                    need = True
                else:
                    raw_sig_sp = obj.get("_extract_meta", {}).get("step_peak_reserved_bytes")
                    if raw_sig_sp is None:
                        need = True
                    else:
                        sig_sp = _check_step_peak_value(
                            raw_sig_sp, snap["limit_bytes"], f"{mk}_{group_task}_extract_{cid}", required=True,
                        )
                        group_peaks.append(sig_sp)
            if need:
                rgb = _load_png_verified(group_img_dir, e)
                if prereq_mode == "direct-layer12":
                    batch = _encode_image_batch(processor, rgb, DIRECT_L12_SENDER_PROMPT, eff_device)
                    sigs, ext_meta = extract_direct_layer_signals(
                        model, processor, batch, direct_ref_layer, grid_spec,
                        prompt_text=DIRECT_L12_SENDER_PROMPT,
                    )
                else:
                    batch = _encode_image_batch(processor, rgb, POST_IMAGE_TAIL_PROMPT, eff_device)
                    sigs, ext_meta = extract_sender_signals(model, processor, batch, layer_indices, grid_spec)
                    if ext_meta["tail_token_ids"] != expected_tail_ids:
                        raise ValueError(
                            f"Extracted tail_token_ids mismatch for {cid}: "
                            f"{ext_meta['tail_token_ids']!r} vs {expected_tail_ids!r}"
                        )
                sig_step_peak = _checked_live_vram(snap["limit_bytes"], f"{mk}_{group_task}_extract_{cid}")
                ext_meta = dict(ext_meta, step_peak_reserved_bytes=sig_step_peak)
                torch.save({"_meta_match": exp_meta, "_extract_meta": ext_meta, **sigs}, pt_path)
                group_peaks.append(sig_step_peak)
            if (i + 1) % 32 == 0 or (i + 1) == len(group_entries):
                print(f"[colab-extract] {mk}/{group_task} signals {i+1}/{len(group_entries)} ({time.perf_counter()-t0_ref:.1f}s)", flush=True)
        return group_peaks

    def _generate_group(
        group_entries: Sequence[Mapping[str, Any]],
        group_gen_dir: Path,
        group_img_dir: Path,
        group_task: str,
        gen_bs: int,
        t0_ref: float,
    ) -> tuple[list[int], dict[str, int]]:
        group_gen_dir.mkdir(parents=True, exist_ok=True)
        gen_path = group_gen_dir / "messages.jsonl"
        entries_by_cid = {e["child_id"]: e for e in group_entries}
        planned_batches = _plan_generation_batches(group_entries, gen_bs)
        unrelated_rows: list[dict[str, Any]] = []
        candidates_by_cid: dict[str, list[dict[str, Any]]] = defaultdict(list)
        need_rewrite = False
        if gen_path.is_file():
            raw_byte_lines = [bln for bln in gen_path.read_bytes().splitlines() if bln.strip()]
            for idx_ln, bln in enumerate(raw_byte_lines):
                try:
                    row = json.loads(bln.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    if idx_ln == len(raw_byte_lines) - 1:
                        need_rewrite = True
                        continue
                    raise
                cid_r = row.get("child_id")
                exp_e = entries_by_cid.get(cid_r) if isinstance(cid_r, str) else None
                if exp_e is None:
                    unrelated_rows.append(row)
                    continue
                exp_gen_pr = prereg_sha if (exp_e["split"] == "v5_eval" and prereg_sha is not None) else None
                row_ok = _gen_row_matches_context(
                    row, manifest_sha=manifest_sha, model_key=mk, revision=spec["revision"],
                    task=group_task, prompt_hashes=prompt_hashes, esig=esig, expected_entry=exp_e,
                    gen_batch_size=gen_bs, expected_prereg_sha=exp_gen_pr,
                    force_diagnostic=force_diag,
                )
                if row_ok and prereq_mode == "direct-layer12":
                    row_ok = (
                        row.get("prereq_mode") == "direct-layer12"
                        and row.get("direct_prompt_sha256") == direct_prompt_sha
                        and "free_ja_regen_2048" in row
                        and "structured_ja_regen_2048" in row
                    )
                if row_ok:
                    if row.get("step_peak_reserved_bytes") is not None:
                        _check_step_peak_value(
                            row.get("step_peak_reserved_bytes"),
                            snap["limit_bytes"], f"{mk}_{group_task}_generate_{cid_r}", required=True,
                        )
                    candidates_by_cid[cid_r].append(row)
                    if len(candidates_by_cid[cid_r]) > 1:
                        need_rewrite = True
                else:
                    if row.get("gen_batch_size") != gen_bs and exp_gen_pr is None:
                        unrelated_rows.append(row)
                    need_rewrite = True

        existing: dict[str, dict[str, Any]] = {}
        group_gen_peaks: list[int] = []
        for sp_name, batch_idx, chunk, batch_cids in planned_batches:
            batch_rows: dict[str, dict[str, Any]] = {}
            batch_complete = True
            for cid in batch_cids:
                cands = candidates_by_cid.get(cid, [])
                if not cands:
                    batch_complete = False
                    break
                row = cands[-1]
                if (row.get("actual_gen_batch_size") != len(chunk)
                        or row.get("gen_batch_child_ids") != batch_cids):
                    batch_complete = False
                    need_rewrite = True
                    break
                batch_rows[cid] = row
            if batch_complete:
                if any(row.get("step_peak_reserved_bytes") is None for row in batch_rows.values()):
                    batch_complete = False
                    need_rewrite = True
                else:
                    for cid, row in batch_rows.items():
                        gen_sp = _check_step_peak_value(
                            row.get("step_peak_reserved_bytes"),
                            snap["limit_bytes"], f"{mk}_{group_task}_generate_{cid}", required=True,
                        )
                        group_gen_peaks.append(gen_sp)
                        existing[cid] = row
            elif any(candidates_by_cid.get(cid) for cid in batch_cids):
                need_rewrite = True

        def _ordered_gen_rows() -> list[dict[str, Any]]:
            kept = list(unrelated_rows)
            for _, _, _, b_cids in planned_batches:
                for b_cid in b_cids:
                    if b_cid in existing:
                        kept.append(existing[b_cid])
            return kept

        if gen_path.is_file() and need_rewrite:
            _write_jsonl_lf_atomic(gen_path, _ordered_gen_rows())

        done_count = len(existing)
        for sp_name, batch_idx, chunk, batch_cids in planned_batches:
            if all(cid in existing for cid in batch_cids):
                continue
            if gen_bs == 1:
                e = chunk[0]
                rgb = _load_png_verified(group_img_dir, e)
                if prereq_mode == "direct-layer12":
                    frs = [_generate_one_greedy_nocache(model, processor, rgb, FREE_JA_PROMPT, 8192, eos_ids, sender_forward_calls=1)]
                    sts = [_generate_one_greedy_nocache(model, processor, rgb, STRUCTURED_JA_PROMPT_V2, 8192, eos_ids, sender_forward_calls=1)]
                    fr32s = [_generate_one_greedy_nocache(model, processor, rgb, _regen_prompt(32, FREE_JA_PROMPT), 32, eos_ids, sender_forward_calls=2)]
                    fr256s = [_generate_one_greedy_nocache(model, processor, rgb, _regen_prompt(256, FREE_JA_PROMPT), 256, eos_ids, sender_forward_calls=2)]
                    fr2048s = [_generate_one_greedy_nocache(model, processor, rgb, _regen_prompt(2048, FREE_JA_PROMPT), 2048, eos_ids, sender_forward_calls=2)]
                    st32s = [_generate_one_greedy_nocache(model, processor, rgb, _regen_prompt(32, STRUCTURED_JA_PROMPT_V2), 32, eos_ids, sender_forward_calls=2)]
                    st256s = [_generate_one_greedy_nocache(model, processor, rgb, _regen_prompt(256, STRUCTURED_JA_PROMPT_V2), 256, eos_ids, sender_forward_calls=2)]
                    st2048s = [_generate_one_greedy_nocache(model, processor, rgb, _regen_prompt(2048, STRUCTURED_JA_PROMPT_V2), 2048, eos_ids, sender_forward_calls=2)]
                elif sp_name == "train":
                    frs = [_generate_one_greedy_nocache(model, processor, rgb, FREE_JA_PROMPT, 256, eos_ids, sender_forward_calls=1)]
                    sts = [_generate_one_greedy_nocache(model, processor, rgb, STRUCTURED_JA_PROMPT_V2, 256, eos_ids, sender_forward_calls=1)]
                    fr32s = fr256s = st32s = st256s = [None]
                    fr2048s = st2048s = [None]
                else:
                    frs = [_generate_one_greedy_nocache(model, processor, rgb, FREE_JA_PROMPT, 8192, eos_ids, sender_forward_calls=1)]
                    sts = [_generate_one_greedy_nocache(model, processor, rgb, STRUCTURED_JA_PROMPT_V2, 8192, eos_ids, sender_forward_calls=1)]
                    fr32s = [_generate_one_greedy_nocache(model, processor, rgb, _regen_prompt(32, FREE_JA_PROMPT), 32, eos_ids, sender_forward_calls=2)]
                    fr256s = [_generate_one_greedy_nocache(model, processor, rgb, _regen_prompt(256, FREE_JA_PROMPT), 256, eos_ids, sender_forward_calls=2)]
                    st32s = [_generate_one_greedy_nocache(model, processor, rgb, _regen_prompt(32, STRUCTURED_JA_PROMPT_V2), 32, eos_ids, sender_forward_calls=2)]
                    st256s = [_generate_one_greedy_nocache(model, processor, rgb, _regen_prompt(256, STRUCTURED_JA_PROMPT_V2), 256, eos_ids, sender_forward_calls=2)]
                    fr2048s = st2048s = [None]
            else:
                rgbs = [_load_png_verified(group_img_dir, e) for e in chunk]
                if prereq_mode == "direct-layer12":
                    frs = _generate_batch_greedy_nocache(model, processor, rgbs, FREE_JA_PROMPT, 8192, eos_ids, sender_forward_calls=1)
                    sts = _generate_batch_greedy_nocache(model, processor, rgbs, STRUCTURED_JA_PROMPT_V2, 8192, eos_ids, sender_forward_calls=1)
                    fr32s = _generate_batch_greedy_nocache(model, processor, rgbs, _regen_prompt(32, FREE_JA_PROMPT), 32, eos_ids, sender_forward_calls=2)
                    fr256s = _generate_batch_greedy_nocache(model, processor, rgbs, _regen_prompt(256, FREE_JA_PROMPT), 256, eos_ids, sender_forward_calls=2)
                    fr2048s = _generate_batch_greedy_nocache(model, processor, rgbs, _regen_prompt(2048, FREE_JA_PROMPT), 2048, eos_ids, sender_forward_calls=2)
                    st32s = _generate_batch_greedy_nocache(model, processor, rgbs, _regen_prompt(32, STRUCTURED_JA_PROMPT_V2), 32, eos_ids, sender_forward_calls=2)
                    st256s = _generate_batch_greedy_nocache(model, processor, rgbs, _regen_prompt(256, STRUCTURED_JA_PROMPT_V2), 256, eos_ids, sender_forward_calls=2)
                    st2048s = _generate_batch_greedy_nocache(model, processor, rgbs, _regen_prompt(2048, STRUCTURED_JA_PROMPT_V2), 2048, eos_ids, sender_forward_calls=2)
                elif sp_name == "train":
                    frs = _generate_batch_greedy_nocache(model, processor, rgbs, FREE_JA_PROMPT, 256, eos_ids, sender_forward_calls=1)
                    sts = _generate_batch_greedy_nocache(model, processor, rgbs, STRUCTURED_JA_PROMPT_V2, 256, eos_ids, sender_forward_calls=1)
                    fr32s = fr256s = st32s = st256s = [None] * len(chunk)
                    fr2048s = st2048s = [None] * len(chunk)
                else:
                    frs = _generate_batch_greedy_nocache(model, processor, rgbs, FREE_JA_PROMPT, 8192, eos_ids, sender_forward_calls=1)
                    sts = _generate_batch_greedy_nocache(model, processor, rgbs, STRUCTURED_JA_PROMPT_V2, 8192, eos_ids, sender_forward_calls=1)
                    fr32s = _generate_batch_greedy_nocache(model, processor, rgbs, _regen_prompt(32, FREE_JA_PROMPT), 32, eos_ids, sender_forward_calls=2)
                    fr256s = _generate_batch_greedy_nocache(model, processor, rgbs, _regen_prompt(256, FREE_JA_PROMPT), 256, eos_ids, sender_forward_calls=2)
                    st32s = _generate_batch_greedy_nocache(model, processor, rgbs, _regen_prompt(32, STRUCTURED_JA_PROMPT_V2), 32, eos_ids, sender_forward_calls=2)
                    st256s = _generate_batch_greedy_nocache(model, processor, rgbs, _regen_prompt(256, STRUCTURED_JA_PROMPT_V2), 256, eos_ids, sender_forward_calls=2)
                    fr2048s = st2048s = [None] * len(chunk)
            gen_step_peak = _checked_live_vram(snap["limit_bytes"], f"{mk}_{group_task}_generate_{sp_name}_b{batch_idx}")
            group_gen_peaks.append(gen_step_peak)
            for b, e in enumerate(chunk):
                cid = e["child_id"]
                row_fd_u = bool(force_diag_used) if e["split"] == "v5_eval" else False
                row_fd_h = list(force_diag_history) if e["split"] == "v5_eval" else []
                row_out: dict[str, Any] = {
                    "gen_format_version": GEN_FORMAT_VERSION,
                    "gen_batch_size": gen_bs,
                    "actual_gen_batch_size": len(chunk),
                    "gen_batch_index": batch_idx,
                    "gen_batch_child_ids": list(batch_cids),
                    "step_peak_reserved_bytes": gen_step_peak,
                    "manifest_sha256": manifest_sha,
                    "env_sig": esig,
                    "prompt_hashes": prompt_hashes,
                    "child_id": cid, "parent_id": e["parent_id"], "split": e["split"], "task": group_task,
                    "image_sha256": e["image_sha256"], "model_key": mk, "revision": spec["revision"],
                    "free_ja": frs[b], "structured_ja": sts[b],
                    "free_ja_regen_32": fr32s[b], "free_ja_regen_256": fr256s[b],
                    "structured_ja_regen_32": st32s[b], "structured_ja_regen_256": st256s[b],
                    "force_diagnostic_used": row_fd_u,
                    "force_diagnostic_history": row_fd_h,
                }
                if prereq_mode == "direct-layer12":
                    row_out["prereq_mode"] = "direct-layer12"
                    row_out["direct_prompt_sha256"] = direct_prompt_sha
                    row_out["free_ja_regen_2048"] = fr2048s[b]
                    row_out["structured_ja_regen_2048"] = st2048s[b]
                if e["split"] == "v5_eval" and prereg_sha is not None:
                    row_out["prereg_sha256"] = prereg_sha
                existing[cid] = row_out
                done_count += 1
            _write_jsonl_lf_atomic(gen_path, _ordered_gen_rows())
            if gen_bs > 1 or done_count % 16 == 0 or done_count == len(group_entries):
                print(f"[colab-gen] {mk}/{group_task} bs={gen_bs} split={sp_name} b={batch_idx} {done_count}/{len(group_entries)} ({time.perf_counter()-t0_ref:.1f}s)", flush=True)
        hist_out = dict(sorted(
            (str(k), v) for k, v in Counter(existing[e["child_id"]]["actual_gen_batch_size"] for e in group_entries).items()
        ))
        return group_gen_peaks, hist_out

    try:
        t0 = time.perf_counter()
        loaded_sig_peaks = _extract_signals_group(sel_entries, sig_dir, t_dir, task, t0)
        if companion_bri2_alt:
            alt_cache_root = Path(args.cache_dir) / args.exp_id / mk / DIRECT_L12_BRI2_ALT_TASK
            alt_sig_dir = alt_cache_root / sig_dir_name
            alt_img_dir = (
                Path(args.image_dir) / DIRECT_L12_BRI2_ALT_TASK
                if (Path(args.image_dir) / DIRECT_L12_BRI2_ALT_TASK).is_dir()
                else Path(args.image_dir)
            )
            alt_sig_peaks = _extract_signals_group(companion_bri2_alt, alt_sig_dir, alt_img_dir, DIRECT_L12_BRI2_ALT_TASK, t0)
            loaded_sig_peaks.extend(alt_sig_peaks)
        live_sig = _checked_live_vram(snap["limit_bytes"], f"{mk}_{task}_extract")
        peak_sig = max([live_sig, *loaded_sig_peaks])
        if snap["limit_bytes"] is not None and peak_sig > snap["limit_bytes"]:
            raise RuntimeError(f"[{mk}_{task}_extract] Aggregated peak VRAM ({peak_sig} B) exceeded limit ({snap['limit_bytes']} B)")

        gen_target_entries = (
            [e for e in sel_entries if e["split"] not in ("smoke", "train")]
            if prereq_mode == "direct-layer12" else list(sel_entries)
        )
        alt_gen_bs_hist: dict[str, int] = {}
        alt_peak_gen = 0
        if signals_only or (prereq_mode == "direct-layer12" and not gen_target_entries and not companion_bri2_alt):
            gen_bs_out = None
            actual_bs_hist: dict[str, int] = {}
            peak_gen = 0
        else:
            gen_bs = int(getattr(args, "gen_batch_size", 1))
            if gen_bs < 1:
                raise ValueError(f"gen_batch_size must be >= 1, got {gen_bs}")
            loaded_gen_peaks: list[int] = []
            if gen_target_entries:
                loaded_gen_peaks, actual_bs_hist = _generate_group(gen_target_entries, gen_dir, t_dir, task, gen_bs, t0)
            else:
                actual_bs_hist = {}
            if companion_bri2_alt:
                alt_gen_dir = Path(args.cache_dir) / args.exp_id / mk / DIRECT_L12_BRI2_ALT_TASK / gen_dir_name
                alt_img_dir = (
                    Path(args.image_dir) / DIRECT_L12_BRI2_ALT_TASK
                    if (Path(args.image_dir) / DIRECT_L12_BRI2_ALT_TASK).is_dir()
                    else Path(args.image_dir)
                )
                alt_gen_peaks, alt_gen_bs_hist = _generate_group(
                    companion_bri2_alt, alt_gen_dir, alt_img_dir, DIRECT_L12_BRI2_ALT_TASK, gen_bs, t0,
                )
                alt_peak_gen = max(alt_gen_peaks) if alt_gen_peaks else 0
                loaded_gen_peaks.extend(alt_gen_peaks)
            live_gen = _checked_live_vram(snap["limit_bytes"], f"{mk}_{task}_generate")
            peak_gen = max([live_gen, *loaded_gen_peaks])
            if snap["limit_bytes"] is not None and peak_gen > snap["limit_bytes"]:
                raise RuntimeError(f"[{mk}_{task}_generate] Aggregated peak VRAM ({peak_gen} B) exceeded limit ({snap['limit_bytes']} B)")
            gen_bs_out = gen_bs
        if companion_bri2_alt:
            companion_summary = {
                "task": DIRECT_L12_BRI2_ALT_TASK,
                "count": len(companion_bri2_alt),
                "signals_namespace": sig_dir_name,
                "generations_namespace": None if signals_only else gen_dir_name,
                "actual_gen_batch_sizes": alt_gen_bs_hist,
                "peak_extract_reserved_bytes": max(alt_sig_peaks) if alt_sig_peaks else 0,
                "peak_generate_reserved_bytes": alt_peak_gen,
                "counts_as_independent_parent": False,
            }
    finally:
        del model, processor
        gc.collect()
        torch.cuda.empty_cache()

    summary: dict[str, Any] = {
        "protocol": EXTRACT_PROTOCOL,
        "gate_verdict_allowed": False,
        "gen_format_version": GEN_FORMAT_VERSION,
        "signals_only": bool(signals_only),
        "exp_id": args.exp_id,
        "model_key": mk,
        "task": task,
        "repo": spec["repo"],
        "revision": spec["revision"],
        "layer_indices_1based": ([direct_ref_layer] if prereq_mode == "direct-layer12" else layer_indices),
        "manifest_sha256": manifest_sha,
        "prereg_sha256": prereg_sha,
        "prompt_hashes": prompt_hashes,
        "splits": list(target_splits),
        "count": len(sel_entries),
        "gen_batch_size": gen_bs_out,
        "actual_gen_batch_sizes": actual_bs_hist,
        "env_sig": esig,
        "peak_extract_reserved_bytes": peak_sig,
        "peak_generate_reserved_bytes": peak_gen,
        "limit_bytes": snap["limit_bytes"],
        "force_diagnostic_used": bool(force_diag_used),
        "force_diagnostic_history": force_diag_history,
    }
    if prereq_mode == "direct-layer12":
        summary["prereq_mode"] = "direct-layer12"
        summary["direct_prompt_sha256"] = direct_prompt_sha
        summary["signals_namespace"] = sig_dir_name
        summary["generations_namespace"] = gen_dir_name if need_gen else None
        summary["reference_layer_1based"] = direct_ref_layer
        summary["companion_bri2_alt"] = companion_summary
    name = f"extract_summary_{'_'.join(target_splits)}.json"
    _write_json_lf(out_dir / name, summary)
    return summary


# ---------------------------------------------------------------------------
# V5-09 / V5-10 Train & Eval
# ---------------------------------------------------------------------------

def _diff_arm_pairs(*, best_dec: str, best_swap: str, best_ja: str, best_ja_emb: str) -> dict[str, tuple[str, str]]:
    return {
        "best_decoder_minus_none": (best_dec, "none_text"),
        "best_decoder_minus_swapped": (best_dec, best_swap),
        "best_decoder_minus_best_ja": (best_dec, best_ja),
        "best_decoder_minus_vision_input_linear": (best_dec, "vision_input_4x4_linear"),
        "best_decoder_minus_best_ja_embed_linear": (best_dec, best_ja_emb),
        "best_decoder_minus_const_slots": (best_dec, "const_slots"),
        "best_decoder_minus_zero_slots": (best_dec, "zero_slots"),
        "best_decoder_minus_question_prior": (best_dec, "dev_question_prior_rule"),
        "free_ja_8192_minus_32": ("free_ja_8192", "free_ja_32"),
        "structured_ja_8192_minus_32": ("structured_ja_8192", "structured_ja_32"),
        "quant_32_minus_free_ja_bytes_520": ("quant_32_linear", "free_ja_bytes_520"),
        "quant_128_minus_free_ja_bytes_2056": ("quant_128_linear", "free_ja_bytes_2056"),
        "quant_32_minus_structured_ja_bytes_520": ("quant_32_linear", "structured_ja_bytes_520"),
        "quant_128_minus_structured_ja_bytes_2056": ("quant_128_linear", "structured_ja_bytes_2056"),
    }


def _build_diffs_from_parents(parent_by_arm: Mapping[str, Mapping[str, Mapping[str, Any]]], pids: Sequence[str], *, best_dec: str, best_swap: str, best_ja: str, best_ja_emb: str) -> dict[str, list[float]]:
    pairs = _diff_arm_pairs(best_dec=best_dec, best_swap=best_swap, best_ja=best_ja, best_ja_emb=best_ja_emb)
    return {
        k: [parent_by_arm[a][p]["mean_score"] - parent_by_arm[b][p]["mean_score"] for p in pids]
        for k, (a, b) in pairs.items()
    }


def _select_best_arms_on_dev(
    arm_records: Mapping[str, Sequence[Mapping[str, Any]]],
    layer_dev_accs: Mapping[str, float],
) -> tuple[str, str, str, str]:
    best_1layer = max(
        list(layer_dev_accs),
        key=lambda k: (layer_dev_accs[k], -int(re.search(r"layer(\d+)", k).group(1))),
    )
    best_dec = max(
        DECODER_CANDIDATE_ARMS,
        key=lambda k: (sum(r["score"] for r in arm_records[k]) / len(arm_records[k]), -DECODER_CANDIDATE_ARMS.index(k)),
    )
    best_ja = max(
        JA_ARM_NAMES,
        key=lambda k: (sum(r["score"] for r in arm_records[k]) / len(arm_records[k]), -JA_ARM_NAMES.index(k)),
    )
    best_ja_emb = max(
        JA_EMBED_CANDIDATES,
        key=lambda k: (sum(r["score"] for r in arm_records[k]) / len(arm_records[k]), -JA_EMBED_CANDIDATES.index(k)),
    )
    return best_1layer, best_dec, best_ja, best_ja_emb


def _build_arm_ckpt_meta(
    *,
    env_sig: Mapping[str, str],
    manifest_sha256: str,
    model_key: str,
    task: str,
    revision: str,
    split_mode: str,
    prereg_sha256: str | None,
    adapters_sha256: str | None,
    eval_batch_size: int,
    recv_bs: int,
    gen_batch_size: int = 1,
    post_image_tail_sha256: str = "",
    receiver_schedule_sha256: str | None = None,
    force_diagnostic: bool = False,
    force_diagnostic_history: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    return {
        "env_sig": dict(env_sig), "manifest_sha256": manifest_sha256, "model_key": model_key, "task": task,
        "revision": revision, "split_mode": split_mode,
        "prereg_sha256": prereg_sha256, "adapters_sha256": adapters_sha256,
        "eval_batch_size": int(eval_batch_size), "recv_bs": int(recv_bs),
        "gen_batch_size": int(gen_batch_size),
        "post_image_tail_sha256": str(post_image_tail_sha256),
        "question_bank_sha256": _canonical_json_sha(_receiver_question_bank_signature()),
        "receiver_schedule_sha256": receiver_schedule_sha256,
        "force_diagnostic": bool(force_diagnostic),
        "force_diagnostic_history": [dict(x) for x in force_diagnostic_history],
    }


def _run_train_and_eval(args) -> dict[str, Any]:
    import numpy as np
    import torch

    mk = args.model_key
    task = args.task
    split_mode = args.split
    _, entries, manifest_sha = load_colab_manifest(args.manifest, task_filter=task)
    by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e in entries:
        by_split[e["split"]].append(e)
    train_entries = sorted(by_split["train"], key=lambda x: x["child_id"])
    dev_entries = sorted(by_split["dev"], key=lambda x: x["child_id"])
    eval_entries = sorted(by_split["v5_eval"], key=lambda x: x["child_id"])
    entries_by_id = {e["child_id"]: e for e in entries}
    target_entries = dev_entries if split_mode == "dev" else eval_entries
    donors = build_cross_parent_donor_map(target_entries)

    out_dir = Path(args.out_dir) / args.exp_id / mk / task
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_root = Path(args.cache_dir) / args.exp_id / mk / task
    sig_dir = cache_root / "signals"
    gen_path = cache_root / "generations" / "messages.jsonl"
    adapter_path = cache_root / f"adapters_{mk}_{task}.pt"

    prereg_posix = None
    prereg_sha = None
    dev_sel = None
    dev_sel_sha = None
    adapters_sha = None
    saved_adapters = None
    exp_out_model_dir = Path(args.out_dir) / args.exp_id / mk
    start_check_path = exp_out_model_dir / "dev_start_check.json"
    start_ok = False
    eff_num_adopted = 1
    if split_mode == "v5_eval":
        raw_num_adopted = getattr(args, "num_adopted_pairs", None)
        eff_num_adopted = 1 if raw_num_adopted is None else raw_num_adopted
        prereq = _check_v5_eval_prereqs(
            out_dir=out_dir,
            exp_out_model_dir=exp_out_model_dir,
            adapter_path=adapter_path,
            manifest_sha=manifest_sha,
            model_key=mk,
            task=task,
            prereg_path_arg=args.prereg_path,
            exp_id=args.exp_id,
            force_diagnostic=bool(args.force_diagnostic),
            num_adopted_pairs=eff_num_adopted,
        )
        start_ok = prereq["start_ok"]
        prereg_posix = prereq["prereg_posix"]
        prereg_sha = prereq["prereg_sha"]
        dev_sel = prereq["dev_sel"]
        dev_sel_sha = prereq["dev_sel_sha"]
        adapters_sha = prereq["adapters_sha"]
        saved_adapters = prereq["saved_adapters"]
    elif start_check_path.is_file():
        sc_doc, sc_sha = _read_json_no_cr(start_check_path, label=str(start_check_path))
        start_ok = _validate_start_check_doc(
            sc_doc,
            sc_sha=sc_sha,
            exp_id=args.exp_id,
            model_key=mk,
            manifest_sha=manifest_sha,
            task=task,
            prereg_text=None,
            require_adopted_true=False,
        )

    gen_bs = int(getattr(args, "gen_batch_size", 1))
    if gen_bs < 1:
        raise ValueError(f"gen_batch_size must be >= 1, got {gen_bs}")
    catalog_pre = load_models_catalog(args.models_json)
    expected_rev = catalog_pre[mk]["revision"]
    expected_tail_ids = [int(x) for x in catalog_pre[mk]["post_image_tail_token_ids"]]
    prompt_hashes = _prompt_hashes()
    esig = env_signature()
    needed = (train_entries + dev_entries) if split_mode == "dev" else (train_entries + eval_entries)
    needed_by_cid = {e["child_id"]: e for e in needed}
    loaded_step_peaks: list[int] = []
    planned_batches = _plan_generation_batches(needed, gen_bs)
    raw_gens: dict[str, dict[str, Any]] = {}
    for ln in gen_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        row = json.loads(ln)
        cid_r = row.get("child_id")
        exp_e = needed_by_cid.get(cid_r) if isinstance(cid_r, str) else None
        if exp_e is not None and _gen_row_matches_context(
            row, manifest_sha=manifest_sha, model_key=mk, revision=expected_rev,
            task=task, prompt_hashes=prompt_hashes, esig=esig, expected_entry=exp_e,
            gen_batch_size=gen_bs,
            expected_prereg_sha=(prereg_sha if exp_e["split"] == "v5_eval" else None),
            force_diagnostic=bool(args.force_diagnostic),
        ):
            if cid_r in raw_gens:
                raise ValueError(f"Duplicate valid generation row for {cid_r!r} in messages.jsonl")
            raw_gens[cid_r] = row
    for e in needed:
        if e["child_id"] not in raw_gens:
            raise KeyError(f"Missing valid cached generation for {e['child_id']}")
    for sp_name, batch_idx, chunk, batch_cids in planned_batches:
        for cid in batch_cids:
            row = raw_gens[cid]
            has_batch_meta = ("actual_gen_batch_size" in row) or ("gen_batch_child_ids" in row)
            if gen_bs > 1 or has_batch_meta:
                if row.get("actual_gen_batch_size") != len(chunk):
                    raise ValueError(
                        f"Generation batch size mismatch for {cid!r} ({sp_name} b={batch_idx}): "
                        f"actual_gen_batch_size={row.get('actual_gen_batch_size')!r} vs planned={len(chunk)}"
                    )
                if row.get("gen_batch_child_ids") != batch_cids:
                    raise ValueError(
                        f"Generation batch membership mismatch for {cid!r} ({sp_name} b={batch_idx}): "
                        f"got {row.get('gen_batch_child_ids')!r} vs planned={batch_cids!r}"
                    )

    model, processor, snap, spec = _load_colab_model(
        mk, Path(args.model_dir), models_json_path=args.models_json,
        verify_shard_hashes=not args.skip_shard_hash,
    )
    esig = env_signature()
    layer_indices = [int(x) for x in spec["capture_layers_1based"]]
    d_dim = int(spec["hidden_size"])
    sym_ids = _check_answer_tokens(processor, spec)
    eos_ids = _eos_token_ids(model, processor, spec)
    slot_id = _select_slot_token_id(model, processor)
    tok = processor.tokenizer
    eval_bs = int(getattr(args, "eval_batch_size", 1))
    if eval_bs < 1:
        raise ValueError(f"eval_batch_size must be >= 1, got {eval_bs}")
    recv_bs = max(4, eval_bs)

    for e in needed:
        cid = e["child_id"]
        row = raw_gens[cid]
        if row.get("step_peak_reserved_bytes") is None:
            raise ValueError(
                f"Missing step_peak_reserved_bytes in messages.jsonl for {cid!r}; "
                "regenerate messages.jsonl via extract-and-generate before running train-and-eval"
            )
        gen_sp = _check_step_peak_value(
            row.get("step_peak_reserved_bytes"), snap["limit_bytes"], f"{mk}_{task}_messages_{cid}", required=True
        )
        loaded_step_peaks.append(gen_sp)

    sig_loaded: dict[str, dict[str, Any]] = {}
    for e in needed:
        cid = e["child_id"]
        obj = torch.load(sig_dir / f"{cid}.pt", map_location="cpu", weights_only=True)
        ok_sig, reason = _signal_obj_matches_context(
            obj, entry=e, model_key=mk, revision=spec["revision"], task=task,
            layer_indices=layer_indices, expected_tail_ids=expected_tail_ids,
            post_image_tail_sha=prompt_hashes["post_image_tail"], esig=esig,
            expected_prereg_sha=(prereg_sha if e["split"] == "v5_eval" else None),
            force_diagnostic=bool(args.force_diagnostic),
        )
        if not ok_sig:
            raise ValueError(f"Signal cache metadata mismatch for {cid}: {reason}")
        ext_meta = obj.get("_extract_meta")
        if not isinstance(ext_meta, Mapping) or ext_meta.get("step_peak_reserved_bytes") is None:
            raise ValueError(
                f"Missing step_peak_reserved_bytes in signal cache for {cid!r}; "
                "regenerate signals via extract-and-generate before running train-and-eval"
            )
        sig_sp = _check_step_peak_value(
            ext_meta.get("step_peak_reserved_bytes"), snap["limit_bytes"], f"{mk}_{task}_signal_{cid}", required=True
        )
        loaded_step_peaks.append(sig_sp)
        sig_loaded[cid] = {k: v for k, v in obj.items() if not k.startswith("_")}

    is_std_fd_tainted, _, std_ex_fd_hist = _inspect_eval_ckpt_taint(
        out_dir, split_mode=split_mode, force_diag=bool(args.force_diagnostic),
    )
    ckpt_dir = cache_root / (f"arm_ckpts_{split_mode}_diag" if is_std_fd_tainted else f"arm_ckpts_{split_mode}")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    recv_sched_sha = _receiver_input_schedule_signature(model, processor, slot_id, 16)
    if split_mode == "v5_eval" and saved_adapters.get("receiver_schedule_sha256") != recv_sched_sha:
        raise ValueError(
            f"Frozen adapter receiver_schedule_sha256 mismatch: "
            f"{saved_adapters.get('receiver_schedule_sha256')!r} vs {recv_sched_sha!r}"
        )
    ckpt_meta = _build_arm_ckpt_meta(
        env_sig=esig, manifest_sha256=manifest_sha, model_key=mk, task=task,
        revision=spec["revision"], split_mode=split_mode,
        prereg_sha256=prereg_sha, adapters_sha256=adapters_sha,
        eval_batch_size=eval_bs, recv_bs=recv_bs, gen_batch_size=gen_bs,
        post_image_tail_sha256=prompt_hashes["post_image_tail"],
        receiver_schedule_sha256=recv_sched_sha,
        force_diagnostic=is_std_fd_tainted,
        force_diagnostic_history=std_ex_fd_hist,
    )

    def _load_ckpt(stem: str, validator=None):
        cp = ckpt_dir / f"{stem}.pt"
        if cp.is_file():
            obj = torch.load(cp, map_location="cpu", weights_only=True)
            if (
                isinstance(obj, Mapping)
                and not _ckpt_meta_rejects_untainted(obj.get("ckpt_meta"), allow_tainted=is_std_fd_tainted)
                and obj.get("ckpt_meta") == ckpt_meta
                and (validator is None or validator(obj))
            ):
                if obj.get("step_peak_reserved_bytes") is None:
                    return None
                sp = _check_step_peak_value(
                    obj.get("step_peak_reserved_bytes"), snap["limit_bytes"], f"{mk}_{task}_{split_mode}_{stem}", required=True
                )
                loaded_step_peaks.append(sp)
                return obj
        return None

    def _save_ckpt(stem: str, payload: dict[str, Any]) -> None:
        step_peak = _checked_live_vram(snap["limit_bytes"], f"{mk}_{task}_{split_mode}_{stem}")
        torch.save(
            {"ckpt_meta": ckpt_meta, "step_peak_reserved_bytes": step_peak, **payload},
            ckpt_dir / f"{stem}.pt",
        )
        loaded_step_peaks.append(step_peak)

    def _get_sig_map(kname: str, subset: Sequence[Mapping[str, Any]]):
        return {e["child_id"]: sig_loaded[e["child_id"]][kname] for e in subset}

    arm_records: dict[str, list[dict[str, Any]]] = {}
    train_metas: dict[str, dict[str, Any]] = {}
    msg_stats: dict[str, dict[str, Any]] = {}
    fact_audits: dict[str, dict[str, Any]] = {}
    winner_audits: dict[str, dict[str, Any]] = {}
    linear_probes: dict[str, dict[str, Any]] = {}
    quant_stats: dict[str, dict[str, Any]] = {}
    quant_bundles: dict[str, Any] = {}
    quant_codecs: dict[str, Any] = {}
    linear_bundles: dict[str, Any] = {}
    embed_bundles: dict[str, Any] = {}
    ja_maps: dict[str, dict[str, dict[str, Any]]] = {}

    try:
        # 1) Select best single decoder layer on dev (tie -> shallower)
        layer_dev_accs: dict[str, float] = {}
        step1_bundles: dict[str, Any] = {}
        if split_mode == "dev":
            for l1 in layer_indices:
                kname = f"decoder_layer{l1}_4x4"
                ck = _load_ckpt(f"s1_{kname}")
                if ck is not None:
                    ser_b, t_meta, recs_d, acc_d = ck["ser_b"], ck["t_meta"], ck["recs_d"], ck["acc_d"]
                else:
                    bundle, t_meta = train_linear_adapter(
                        model, processor, sym_ids, slot_id, 16, d_dim,
                        train_entries, dev_entries, _get_sig_map(kname, train_entries), _get_sig_map(kname, dev_entries),
                    )
                    dev_mapped = _apply_adapter_map(bundle, _get_sig_map(kname, dev_entries))
                    recs_d = _eval_receiver_embeds(model, processor, sym_ids, slot_id, 16, dev_entries, dev_mapped, batch_size=recv_bs)
                    acc_d = sum(r["score"] for r in recs_d) / len(recs_d)
                    ser_b = _serialize_bundle(bundle)
                    if isinstance(ser_b, dict):
                        ser_b = {**ser_b, "receiver_schedule_sha256": recv_sched_sha}
                    del bundle, dev_mapped
                    _save_ckpt(f"s1_{kname}", {"ser_b": ser_b, "t_meta": t_meta, "recs_d": recs_d, "acc_d": acc_d})
                layer_dev_accs[kname] = acc_d
                train_metas[f"{kname}_linear"] = t_meta
                step1_bundles[kname] = (ser_b, t_meta, recs_d)
            best_1layer_key = max(
                list(layer_dev_accs),
                key=lambda k: (layer_dev_accs[k], -int(re.search(r"layer(\d+)", k).group(1))),
            )
        else:
            layer_dev_accs = dict(dev_sel["layer_dev_accuracies"])
            best_1layer_key = dev_sel["best_1layer_key"]
            best_dec_arm = dev_sel["best_decoder_arm"]
            best_ja_arm = dev_sel["best_ja_arm"]
            best_ja_emb_arm = dev_sel["best_ja_embed_arm"]
            train_metas = dict(dev_sel.get("train_metas", {}))

        # 2) Core signal families: raw, linear, swapped
        family_sig_keys = [
            ("vision_input_4x4", "vision_input_4x4"),
            ("decoder_1layer_4x4", best_1layer_key),
            ("decoder_4layer_2x2", "decoder_4layer_2x2"),
            ("post_image_tail_4x4", "post_image_tail_4x4"),
        ]
        for label, skey in family_sig_keys:
            ck = _load_ckpt(f"s2_{label}")
            if ck is not None:
                arm_records[f"{label}_raw"] = ck["raw"]
                arm_records[f"{label}_linear"] = ck["linear"]
                arm_records[f"{label}_swapped"] = ck["swapped"]
                linear_bundles[label] = ck["ser_bundle"]
                if ck.get("t_meta") is not None:
                    train_metas[f"{label}_linear"] = ck["t_meta"]
                continue
            tg_s = _get_sig_map(skey, target_entries)
            arm_records[f"{label}_raw"] = _eval_receiver_embeds(model, processor, sym_ids, slot_id, 16, target_entries, tg_s, batch_size=recv_bs)
            t_meta_s = None
            if split_mode == "v5_eval":
                ser_b = saved_adapters["linear_bundles"][label]
                bundle = _deserialize_bundle(ser_b)
                tg_mapped = _apply_adapter_map(bundle, tg_s)
                del bundle
                arm_records[f"{label}_linear"] = _eval_receiver_embeds(model, processor, sym_ids, slot_id, 16, target_entries, tg_mapped, batch_size=recv_bs)
            elif label == "decoder_1layer_4x4" and skey in step1_bundles:
                ser_b, t_meta_s, recs_reuse = step1_bundles[skey]
                train_metas[f"{label}_linear"] = t_meta_s
                bundle = _deserialize_bundle(ser_b)
                tg_mapped = _apply_adapter_map(bundle, tg_s)
                del bundle
                arm_records[f"{label}_linear"] = recs_reuse
            else:
                bundle, t_meta_s = train_linear_adapter(
                    model, processor, sym_ids, slot_id, 16, d_dim,
                    train_entries, dev_entries, _get_sig_map(skey, train_entries), _get_sig_map(skey, dev_entries),
                )
                ser_b = _serialize_bundle(bundle)
                if isinstance(ser_b, dict):
                    ser_b = {**ser_b, "receiver_schedule_sha256": recv_sched_sha}
                train_metas[f"{label}_linear"] = t_meta_s
                tg_mapped = _apply_adapter_map(bundle, tg_s)
                del bundle
                arm_records[f"{label}_linear"] = _eval_receiver_embeds(model, processor, sym_ids, slot_id, 16, target_entries, tg_mapped, batch_size=recv_bs)
            linear_bundles[label] = ser_b
            arm_records[f"{label}_swapped"] = _eval_receiver_embeds(
                model, processor, sym_ids, slot_id, 16, target_entries,
                {cid: tg_mapped[donors[cid]] for cid in tg_mapped},
                batch_size=recv_bs,
            )
            del tg_mapped
            _save_ckpt(f"s2_{label}", {
                "raw": arm_records[f"{label}_raw"],
                "linear": arm_records[f"{label}_linear"],
                "swapped": arm_records[f"{label}_swapped"],
                "ser_bundle": ser_b, "t_meta": t_meta_s,
            })

        # zero_slots, none_text, dev_question_prior_rule
        ck_zn = _load_ckpt("s2_zero_none")
        if ck_zn is not None:
            arm_records["zero_slots"] = ck_zn["zero_slots"]
            arm_records["none_text"] = ck_zn["none_text"]
        else:
            zero_map = {e["child_id"]: torch.zeros(16, d_dim, dtype=torch.bfloat16) for e in target_entries}
            arm_records["zero_slots"] = _eval_receiver_embeds(model, processor, sym_ids, slot_id, 16, target_entries, zero_map, batch_size=recv_bs)
            arm_records["none_text"], _ = _eval_text_prompts_records(
                model, processor, sym_ids, target_entries, {e["child_id"]: "" for e in target_entries}, batch_size=eval_bs,
            )
            _save_ckpt("s2_zero_none", {"zero_slots": arm_records["zero_slots"], "none_text": arm_records["none_text"]})
        prior_map, prior_recs = evaluate_question_prior_baseline(dev_entries, target_entries)
        arm_records["dev_question_prior_rule"] = prior_recs

        # 3) All 16 JA arms + strict unique-winner recovery + token length accounting
        for stem in ("free_ja", "structured_ja"):
            for lim in TOKEN_LIMITS:
                ja_maps[f"{stem}_{lim}"] = {
                    e["child_id"]: _message_variant(tok, raw_gens[e["child_id"]][stem], token_limit=lim, eos_token_ids=eos_ids)
                    for e in target_entries
                }
            for b_lim in BYTE_BUDGETS:
                ja_maps[f"{stem}_bytes_{b_lim}"] = {
                    e["child_id"]: _message_variant(tok, raw_gens[e["child_id"]][stem], byte_limit=b_lim, eos_token_ids=eos_ids)
                    for e in target_entries
                }
            for r_lim in (32, 256):
                r_name = f"{stem}_regen_{r_lim}"
                ja_maps[r_name] = {
                    e["child_id"]: _message_variant(tok, raw_gens[e["child_id"]][r_name], token_limit=r_lim, eos_token_ids=eos_ids)
                    for e in target_entries
                }

        for name in JA_ARM_NAMES:
            m_map = ja_maps[name]
            ja_input_sha = _compute_ja_arm_input_sha256(name, m_map, prompt_hashes)
            ck_j = ckpt_dir / f"s3_{name}.json"
            loaded_j = None
            if ck_j.is_file():
                cand = json.loads(ck_j.read_text(encoding="utf-8"))
                if (isinstance(cand, Mapping)
                        and not _ckpt_meta_rejects_untainted(cand.get("ckpt_meta"), allow_tainted=is_std_fd_tainted)
                        and cand.get("ckpt_meta") == ckpt_meta
                        and cand.get("ja_arm_input_sha256") == ja_input_sha
                        and cand.get("ja_scorer_version") == JA_SCORER_VERSION):
                    if cand.get("step_peak_reserved_bytes") is not None:
                        sp_j = _check_step_peak_value(
                            cand.get("step_peak_reserved_bytes"), snap["limit_bytes"], f"{mk}_{task}_{split_mode}_s3_{name}", required=True
                        )
                        loaded_step_peaks.append(sp_j)
                        loaded_j = cand
            if loaded_j is not None:
                arm_records[name] = loaded_j["records"]
                msg_stats[name] = loaded_j["msg_stats"]
                fact_audits[name] = loaded_j["fact_audits"]
                winner_audits[name] = loaded_j["winner_audits"]
            else:
                prefixes = {cid: (f"{JA_SENDER_HEADER}{m['text']}\n" if m["text"] else "") for cid, m in m_map.items()}
                recs_j, total_lens = _eval_text_prompts_records(model, processor, sym_ids, target_entries, prefixes, batch_size=eval_bs)
                arm_records[name] = recs_j
                msg_stats[name] = _summarize_message_map(m_map, total_lens)
                auds = [audit_japanese_text_facts(m_map[e["child_id"]]["text"], e["oracles"]) for e in target_entries]
                fact_audits[name] = {
                    "reader": "automated_rule_reader_not_human",
                    "redness_range": "[-1.0, 1.0]",
                    "mean_extracted_claims": sum(a["extracted_claims"] for a in auds) / len(auds),
                    "mean_fact_recovery_rate": sum(a["fact_recovery_rate"] for a in auds) / len(auds),
                    "claim_accuracy": sum(a["claim_correct"] for a in auds) / max(1, sum(a["extracted_claims"] for a in auds)),
                    "unparseable_rate": sum(a["unparseable"] for a in auds) / len(auds),
                }
                winner_audits[name] = summarize_winner_recovery_with_receiver(target_entries, m_map, recs_j)
                step_peak_j = _checked_live_vram(snap["limit_bytes"], f"{mk}_{task}_{split_mode}_s3_{name}")
                _write_json_lf(ck_j, {
                    "ckpt_meta": ckpt_meta,
                    "ja_arm_input_sha256": ja_input_sha,
                    "ja_scorer_version": JA_SCORER_VERSION,
                    "step_peak_reserved_bytes": step_peak_j,
                    "records": recs_j,
                    "msg_stats": msg_stats[name], "fact_audits": fact_audits[name],
                    "winner_audits": winner_audits[name],
                })
                loaded_step_peaks.append(step_peak_j)

        # 4) Matched-parameter text-embedding linear controls
        for stem in ("free_ja", "structured_ja"):
            cname = f"{stem}_256_embed_linear"
            target_256_map = ja_maps[f"{stem}_256"]
            train_256_map = None
            dev_256_map = None
            if split_mode == "dev":
                train_256_map = {
                    e["child_id"]: _message_variant(tok, raw_gens[e["child_id"]][stem], token_limit=256, eos_token_ids=eos_ids)
                    for e in train_entries
                }
                dev_256_map = {
                    e["child_id"]: _message_variant(tok, raw_gens[e["child_id"]][stem], token_limit=256, eos_token_ids=eos_ids)
                    for e in dev_entries
                }
            ja_embed_sha = _compute_ja_embed_input_sha256(
                stem, split_mode, target_256_map, train_256_map, dev_256_map, prompt_hashes
            )
            ck_e = _load_ckpt(f"s4_{cname}", validator=lambda obj, h=ja_embed_sha: obj.get("ja_embed_input_sha256") == h)
            if ck_e is not None:
                embed_bundles[cname] = ck_e["ser_bundle"]
                arm_records[cname] = ck_e["records"]
                if ck_e.get("t_meta") is not None:
                    train_metas[cname] = ck_e["t_meta"]
                continue
            tg_emb = {e["child_id"]: _compute_text_mean_embed(model, processor, target_256_map[e["child_id"]]["text"]) for e in target_entries}
            t_meta_e = None
            if split_mode == "v5_eval":
                ser_b = saved_adapters["embed_bundles"][cname]
                bundle = _deserialize_bundle(ser_b)
            else:
                tr_emb = {
                    e["child_id"]: _compute_text_mean_embed(model, processor, train_256_map[e["child_id"]]["text"])
                    for e in train_entries
                }
                dv_emb = {
                    e["child_id"]: _compute_text_mean_embed(model, processor, dev_256_map[e["child_id"]]["text"])
                    for e in dev_entries
                }
                bundle, t_meta_e = train_linear_adapter(
                    model, processor, sym_ids, slot_id, 16, d_dim,
                    train_entries, dev_entries, tr_emb, dv_emb,
                )
                ser_b = _serialize_bundle(bundle)
                if isinstance(ser_b, dict):
                    ser_b = {**ser_b, "receiver_schedule_sha256": recv_sched_sha}
                train_metas[cname] = t_meta_e
            embed_bundles[cname] = ser_b
            arm_records[cname] = _eval_receiver_embeds(
                model, processor, sym_ids, slot_id, 16, target_entries, _apply_adapter_map(bundle, tg_emb),
                batch_size=recv_bs,
            )
            del bundle
            _save_ckpt(f"s4_{cname}", {
                "ja_embed_input_sha256": ja_embed_sha,
                "ser_bundle": ser_b, "t_meta": t_meta_e, "records": arm_records[cname],
            })

        # 5) Select best arms strictly on dev (v5_eval already loaded from dev_selection.json)
        if split_mode == "dev":
            best_1layer_key, best_dec_arm, best_ja_arm, best_ja_emb_arm = _select_best_arms_on_dev(arm_records, layer_dev_accs)

        # 6) const_slots (mean train mapped signal through frozen best_decoder_arm adapter)
        best_dec_label = best_dec_arm.replace("_linear", "")
        dec_sig_key = dict(family_sig_keys)[best_dec_label]
        const_src = f"{best_dec_arm}_train_mean_mapped"
        ck_cs = _load_ckpt("s5_const_slots", validator=lambda obj, s=const_src: obj.get("source") == s)
        if ck_cs is not None:
            arm_records["const_slots"] = ck_cs["records"]
        else:
            b_dec = _deserialize_bundle(linear_bundles[best_dec_label])
            tr_mapped = _apply_adapter_map(b_dec, _get_sig_map(dec_sig_key, train_entries))
            del b_dec
            mean_vec = torch.stack([tr_mapped[e["child_id"]].float() for e in train_entries], dim=0).mean(dim=0).to(dtype=torch.bfloat16)
            const_map = {e["child_id"]: mean_vec for e in target_entries}
            arm_records["const_slots"] = _eval_receiver_embeds(model, processor, sym_ids, slot_id, 16, target_entries, const_map, batch_size=recv_bs)
            del tr_mapped
            _save_ckpt("s5_const_slots", {"records": arm_records["const_slots"], "source": const_src})

        # 7) Train-only PCA + uint8 quantization (exact 520 B / 2056 B)
        tg_arr = np.stack([sig_loaded[e["child_id"]][dec_sig_key].float().numpy() for e in target_entries], axis=0)
        for k_dim in QUANT_DIMS:
            q_name = f"quant_{k_dim}_linear"
            ck_q = _load_ckpt(f"s6_{q_name}", validator=lambda obj, k=dec_sig_key: obj.get("dec_sig_key") == k)
            if ck_q is not None:
                sc = ck_q["codec"]
                quant_codecs[q_name] = {
                    "k_dim": int(sc["k_dim"]), "n_slots": int(sc["n_slots"]), "d_dim": int(sc["d_dim"]),
                    "mu": sc["mu"].numpy(), "sd": sc["sd"].numpy(), "basis": sc["basis"].numpy(),
                }
                quant_bundles[q_name] = ck_q["ser_bundle"]
                arm_records[q_name] = ck_q["records"]
                quant_stats[q_name] = ck_q["quant_stats"]
                if ck_q.get("t_meta") is not None:
                    train_metas[q_name] = ck_q["t_meta"]
                continue
            t_meta_q = None
            if split_mode == "v5_eval":
                sc = saved_adapters["quant_codecs"][q_name]
                codec = {
                    "k_dim": int(sc["k_dim"]), "n_slots": int(sc["n_slots"]), "d_dim": int(sc["d_dim"]),
                    "mu": sc["mu"].numpy(), "sd": sc["sd"].numpy(), "basis": sc["basis"].numpy(),
                }
                q_tg, _, pkt_tg, st_tg = apply_pca_quant_codec(tg_arr, codec)
                if {len(p) for p in pkt_tg} != {EXPECTED_QUANT_PACKET_BYTES[k_dim]}:
                    raise ValueError(f"Packet size mismatch for {q_name}")
                ser_b = saved_adapters["quant_bundles"][q_name]
                bundle = _deserialize_bundle(ser_b)
                st_tr = dev_sel["quant_stats"][q_name]["train_recon"]
                st_dv = dev_sel["quant_stats"][q_name]["dev_recon"]
            else:
                tr_arr = np.stack([sig_loaded[e["child_id"]][dec_sig_key].float().numpy() for e in train_entries], axis=0)
                dv_arr = np.stack([sig_loaded[e["child_id"]][dec_sig_key].float().numpy() for e in dev_entries], axis=0)
                codec = fit_train_pca_quant_codec(tr_arr, k_dim)
                q_tr, _, pkt_tr, st_tr = apply_pca_quant_codec(tr_arr, codec)
                q_dv, _, _, st_dv = apply_pca_quant_codec(dv_arr, codec)
                q_tg, _, pkt_tg, st_tg = apply_pca_quant_codec(tg_arr, codec)
                if {len(p) for p in pkt_tr + pkt_tg} != {EXPECTED_QUANT_PACKET_BYTES[k_dim]}:
                    raise ValueError(f"Unexpected packet size for {q_name}")
                bundle, t_meta_q = train_linear_adapter(
                    model, processor, sym_ids, slot_id, 16, k_dim,
                    train_entries, dev_entries,
                    {train_entries[i]["child_id"]: torch.from_numpy(q_tr[i]) for i in range(len(train_entries))},
                    {dev_entries[i]["child_id"]: torch.from_numpy(q_dv[i]) for i in range(len(dev_entries))},
                )
                ser_b = _serialize_bundle(bundle)
                if isinstance(ser_b, dict):
                    ser_b = {**ser_b, "receiver_schedule_sha256": recv_sched_sha}
                train_metas[q_name] = t_meta_q
            quant_codecs[q_name] = codec
            quant_bundles[q_name] = ser_b
            arm_records[q_name] = _eval_receiver_embeds(
                model, processor, sym_ids, slot_id, 16, target_entries,
                _apply_adapter_map(bundle, {target_entries[i]["child_id"]: torch.from_numpy(q_tg[i]) for i in range(len(target_entries))}),
                batch_size=recv_bs,
            )
            del bundle
            quant_stats[q_name] = {
                "k_dim": k_dim,
                "packet_bytes": EXPECTED_QUANT_PACKET_BYTES[k_dim],
                "wire_bits": EXPECTED_QUANT_WIRE_BITS[k_dim],
                "train_recon": st_tr, "dev_recon": st_dv, "eval_recon": st_tg,
            }
            _save_ckpt(f"s6_{q_name}", {
                "dec_sig_key": dec_sig_key,
                "codec": {
                    "k_dim": codec["k_dim"], "n_slots": codec["n_slots"], "d_dim": codec["d_dim"],
                    "mu": torch.from_numpy(codec["mu"]), "sd": torch.from_numpy(codec["sd"]), "basis": torch.from_numpy(codec["basis"]),
                },
                "ser_bundle": ser_b, "t_meta": t_meta_q,
                "records": arm_records[q_name], "quant_stats": quant_stats[q_name],
            })

        if split_mode == "dev":
            _checked_live_vram(snap["limit_bytes"], f"{mk}_{task}_{split_mode}_adapters")
            torch.save({
                "manifest_sha256": manifest_sha, "model_key": mk, "task": task,
                "receiver_schedule_sha256": recv_sched_sha,
                "best_1layer_key": best_1layer_key, "best_decoder_arm": best_dec_arm,
                "best_ja_arm": best_ja_arm, "best_ja_embed_arm": best_ja_emb_arm,
                "linear_bundles": linear_bundles, "embed_bundles": embed_bundles, "quant_bundles": quant_bundles,
                "quant_codecs": {
                    k: {
                        "k_dim": c["k_dim"], "n_slots": c["n_slots"], "d_dim": c["d_dim"],
                        "mu": torch.from_numpy(c["mu"]), "sd": torch.from_numpy(c["sd"]), "basis": torch.from_numpy(c["basis"]),
                    }
                    for k, c in quant_codecs.items()
                },
            }, adapter_path)
            adapters_sha = _sha256_file(adapter_path)

        live_final = _checked_live_vram(snap["limit_bytes"], f"{mk}_{task}_{split_mode}")
        peak_vram = max([live_final, *loaded_step_peaks])
        if snap["limit_bytes"] is not None and peak_vram > snap["limit_bytes"]:
            raise RuntimeError(
                f"[{mk}_{task}_{split_mode}] Aggregated peak reserved VRAM ({peak_vram} B) "
                f"exceeded 85% limit ({snap['limit_bytes']} B)"
            )
    finally:
        del model, processor
        gc.collect()
        torch.cuda.empty_cache()

    # Linear regression probes on CPU (train -> target)
    probe_keys = [
        "vision_input_4x4",
        *[f"decoder_layer{l1}_4x4" for l1 in layer_indices],
        "decoder_4layer_2x2",
        "post_image_tail_4x4",
    ]
    for pk in probe_keys:
        tr_x = np.stack([sig_loaded[e["child_id"]][pk].float().numpy() for e in train_entries], axis=0)
        tg_x = np.stack([sig_loaded[e["child_id"]][pk].float().numpy() for e in target_entries], axis=0)
        linear_probes[pk] = fit_and_eval_linear_probe(tr_x, train_entries, tg_x, target_entries)

    arm_summaries = {name: _summarize_arm_records(recs, entries_by_id) for name, recs in arm_records.items()}
    matched_ja = compute_matched_receiver_length_pairs(target_entries, ja_maps, arm_records)

    if split_mode == "dev":
        doc = {
            "protocol": DEV_SELECTION_PROTOCOL,
            "gate_verdict_allowed": False,
            "exp_id": args.exp_id,
            "model_key": mk,
            "task": task,
            "receiver_schedule_sha256": recv_sched_sha,
            "manifest_sha256": manifest_sha,
            "adapters_sha256": adapters_sha,
            "env_sig": esig,
            "best_1layer_key": best_1layer_key,
            "layer_dev_accuracies": layer_dev_accs,
            "best_decoder_arm": best_dec_arm,
            "best_decoder_swapped_arm": best_dec_arm.replace("_linear", "_swapped"),
            "best_ja_arm": best_ja_arm,
            "best_ja_embed_arm": best_ja_emb_arm,
            "question_prior_dev_map": prior_map,
            "arm_summaries_dev": arm_summaries,
            "train_metas": train_metas,
            "quant_stats": quant_stats,
            "linear_probes_dev": linear_probes,
            "matched_receiver_length_ja": matched_ja,
            "eval_batch_size": eval_bs,
            "peak_reserved_bytes": peak_vram,
            "limit_bytes": snap["limit_bytes"],
        }
        _write_json_lf(out_dir / "dev_selection.json", doc)
        return doc

    # v5_eval final report + parents CSV + message stats
    num_adopted = int(eff_num_adopted)
    if num_adopted < 1:
        raise ValueError(f"num_adopted_pairs must be >= 1, got {num_adopted}")
    m_bonf = 3 * num_adopted

    parent_by_arm = {name: _parent_scores_from_records(recs) for name, recs in arm_records.items()}
    parent_strict_by_arm = {name: _parent_scores_from_records(recs, strict_valid=True) for name, recs in arm_records.items()}
    pids = sorted(parent_by_arm["none_text"])
    strata = [parent_by_arm["none_text"][p]["stratum"] for p in pids]
    best_dec_swap = best_dec_arm.replace("_linear", "_swapped")

    diffs = _build_diffs_from_parents(
        parent_by_arm, pids, best_dec=best_dec_arm, best_swap=best_dec_swap,
        best_ja=best_ja_arm, best_ja_emb=best_ja_emb_arm,
    )
    diffs_strict = _build_diffs_from_parents(
        parent_strict_by_arm, pids, best_dec=best_dec_arm, best_swap=best_dec_swap,
        best_ja=best_ja_arm, best_ja_emb=best_ja_emb_arm,
    )
    boot = stratified_paired_bootstrap_bonferroni(
        diffs, strata, primary_keys=PRIMARY_DIFF_KEYS,
        draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED, m_bonferroni=m_bonf,
    )
    strict_boot = stratified_paired_bootstrap_bonferroni(
        diffs_strict, strata, primary_keys=PRIMARY_DIFF_KEYS,
        draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED, m_bonferroni=m_bonf,
    )
    v6_elig = compute_v6_eligibility(boot, start_conditions_met=start_ok)

    arm_names_sorted = sorted(arm_records)
    csv_fields = ["parent_id", "stratum", "tier", *arm_names_sorted]
    csv_rows = []
    for p in pids:
        row = {
            "parent_id": p,
            "stratum": parent_by_arm["none_text"][p]["stratum"],
            "tier": parent_by_arm["none_text"][p].get("tier") or "",
        }
        for an in arm_names_sorted:
            row[an] = f"{parent_by_arm[an][p]['mean_score']:.12f}"
        csv_rows.append(row)
    csv_name = "eval_parents.csv"
    csv_sha = _write_csv_lf(out_dir / csv_name, csv_fields, csv_rows)

    msg_doc = {
        "protocol": MESSAGE_STATS_PROTOCOL,
        "gate_verdict_allowed": False,
        "exp_id": args.exp_id,
        "model_key": mk,
        "task": task,
        "message_stats": msg_stats,
        "fact_audits": fact_audits,
        "winner_recovery_audits": winner_audits,
        "matched_receiver_length_ja": matched_ja,
    }
    msg_sha = _write_json_lf(out_dir / "message_stats.json", msg_doc)

    summary = {
        "protocol": PROTOCOL_VERSION,
        "gate_verdict_allowed": False,
        "exp_id": args.exp_id,
        "model_key": mk,
        "model_sha256": snap["sha256"],
        "repo": spec["repo"],
        "revision": spec["revision"],
        "task": task,
        **_summary_taint_fields(out_dir, start_ok=start_ok, force_diag=bool(getattr(args, "force_diagnostic", False))),
        "num_adopted_pairs": num_adopted,
        "m_bonferroni": m_bonf,
        "manifest_sha256": manifest_sha,
        "prereg_path": prereg_posix,
        "prereg_sha256": prereg_sha,
        "dev_selection_file": "dev_selection.json",
        "dev_selection_sha256": dev_sel_sha,
        "adapters_sha256": adapters_sha,
        "best_1layer_key": best_1layer_key,
        "best_decoder_arm": best_dec_arm,
        "best_decoder_swapped_arm": best_dec_swap,
        "best_ja_arm": best_ja_arm,
        "best_ja_embed_arm": best_ja_emb_arm,
        "question_prior_dev_map": prior_map,
        "parents_csv": csv_name,
        "parents_csv_sha256": csv_sha,
        "message_stats_file": "message_stats.json",
        "message_stats_sha256": msg_sha,
        "arms": arm_summaries,
        "quant_stats": quant_stats,
        "linear_probes": linear_probes,
        "matched_receiver_length_ja": matched_ja,
        "bootstrap": boot,
        "strict_valid_bootstrap": strict_boot,
        "v6_eligibility": v6_elig,
        "eval_batch_size": eval_bs,
        "env_sig": esig,
        "total_vram_bytes": snap["total_vram_bytes"],
        "peak_reserved_bytes": peak_vram,
        "limit_bytes": snap["limit_bytes"],
    }
    _write_json_lf(out_dir / "summary.json", summary)
    return summary


# ---------------------------------------------------------------------------
# PR #5 Bottleneck Stage-Comparison Harness (--stage bottleneck-compare)
# ---------------------------------------------------------------------------

def _summarize_ridge_records_and_metrics(
    pred_map: Mapping[str, Mapping[str, Mapping[str, float]]],
    entries: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    import numpy as np

    records: list[dict[str, Any]] = []
    per_feat_acc: dict[str, float] = {}
    per_feat_mae: dict[str, float] = {}
    per_feat_r2: dict[str, float | None] = {}
    all_preds: list[float] = []
    all_golds: list[float] = []
    ordered = sorted(entries, key=lambda x: x["child_id"])
    for feat in FEATURES:
        p_vals: list[float] = []
        g_vals: list[float] = []
        corr_sum = 0.0
        for e in ordered:
            cid = e["child_id"]
            gold = e["oracles"][feat]["argmax"]
            q_scores = {q: float(pred_map[cid][feat][q]) for q in QUADRANTS}
            sc, winners = _tie_aware_score(q_scores, gold)
            corr_sum += sc
            for q in QUADRANTS:
                p_vals.append(q_scores[q])
                g_vals.append(float(e["oracles"][feat]["values"][q]))
            records.append({
                "child_id": cid, "parent_id": e["parent_id"], "stratum": e["stratum"],
                "tier": e.get("tier"), "feature": feat, "gold_quadrant": gold,
                "score": sc, "p0_score": sc, "mean_shift_score": sc,
                "strict_valid_score": sc, "flip_rate": 0.0,
                "pred_quadrant": winners[0] if len(winners) == 1 else None,
                "tied": len(winners) > 1,
                "tied_quadrants": winners if len(winners) > 1 else [],
                "full_vocab_top1_is_valid": True,
                "full_vocab_valid_mass": 1.0,
            })
        p_arr = np.asarray(p_vals, dtype=np.float64)
        g_arr = np.asarray(g_vals, dtype=np.float64)
        all_preds.extend(p_vals)
        all_golds.extend(g_vals)
        per_feat_acc[feat] = corr_sum / max(1, len(ordered))
        per_feat_mae[feat] = float(np.mean(np.abs(p_arr - g_arr)))
        ss_tot = float(np.sum((g_arr - float(np.mean(g_arr))) ** 2))
        ss_res = float(np.sum((g_arr - p_arr) ** 2))
        per_feat_r2[feat] = (1.0 - ss_res / ss_tot) if ss_tot > 0.0 else None

    ap = np.asarray(all_preds, dtype=np.float64)
    ag = np.asarray(all_golds, dtype=np.float64)
    ss_tot_all = float(np.sum((ag - float(np.mean(ag))) ** 2))
    ss_res_all = float(np.sum((ag - ap) ** 2))
    metrics = {
        "n_images": len(ordered),
        "n_questions": len(records),
        "overall_argmax_accuracy": sum(r["score"] for r in records) / max(1, len(records)),
        "per_feature_argmax_accuracy": per_feat_acc,
        "overall_mae": float(np.mean(np.abs(ap - ag))),
        "per_feature_mae": per_feat_mae,
        "overall_r2": (1.0 - ss_res_all / ss_tot_all) if ss_tot_all > 0.0 else None,
        "per_feature_r2": per_feat_r2,
    }
    return records, metrics


def _compute_rounding_flip_diagnostics(
    raw_map: Mapping[str, Mapping[str, Mapping[str, float]]],
    rounded_map: Mapping[str, Mapping[str, Mapping[str, float]]],
    entries: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    changed = 0
    induced_ties = 0
    affected: list[dict[str, Any]] = []
    ordered = sorted(entries, key=lambda x: x["child_id"])
    for e in ordered:
        cid = e["child_id"]
        for feat in FEATURES:
            rv = {q: float(raw_map[cid][feat][q]) for q in QUADRANTS}
            dv = {q: float(rounded_map[cid][feat][q]) for q in QUADRANTS}
            r_max = max(rv.values())
            d_max = max(dv.values())
            r_win = [q for q in QUADRANTS if rv[q] == r_max]
            d_win = [q for q in QUADRANTS if dv[q] == d_max]
            if r_win != d_win:
                changed += 1
                affected.append({
                    "child_id": cid,
                    "feature": feat,
                    "raw_winners": r_win,
                    "rounded_winners": d_win,
                    "raw_argmax": r_win[0] if len(r_win) == 1 else None,
                    "rounded_argmax": d_win[0] if len(d_win) == 1 else None,
                })
                if len(r_win) == 1 and len(d_win) >= 2:
                    induced_ties += 1
    return {
        "total_questions": len(ordered) * len(FEATURES),
        "rounding_argmax_changed_questions": changed,
        "rounding_induced_ties": induced_ties,
        "rounding_affected_items": affected,
    }


def _compute_loo_donor_expectation(
    arm_records: Sequence[Mapping[str, Any]],
    entries: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compute exact uniform leave-one-out donor expectation across N-1 other images."""
    n = len(entries)
    gold_counts: dict[str, Counter[str]] = {f: Counter() for f in FEATURES}
    for e in entries:
        for f in FEATURES:
            gold_counts[f][e["oracles"][f]["argmax"]] += 1
    latin_exact_32 = (n == 128) and all(
        gold_counts[f][q] == 32 for f in FEATURES for q in QUADRANTS
    )
    if n < 2:
        return {
            "n_images": n,
            "latin_square_exact_32": latin_exact_32,
            "mean_loo_expectation_empirical": None,
            "mean_loo_expectation_latin_formula": None,
        }
    emp_scores: list[float] = []
    for r in arm_records:
        feat = r["feature"]
        gold_i = r["gold_quadrant"]
        pred_q = r.get("pred_quadrant")
        if pred_q is not None:
            hits = gold_counts[feat][pred_q] - (1 if pred_q == gold_i else 0)
            emp_scores.append(hits / (n - 1))
        else:
            avg_l = r.get("avg_semantic_logits")
            if isinstance(avg_l, Mapping):
                mx = max(avg_l.values())
                ws = [q for q in QUADRANTS if avg_l[q] == mx]
            elif isinstance(r.get("avg_logit_winners"), list) and r.get("avg_logit_winners"):
                ws = list(r["avg_logit_winners"])
            else:
                ws = list(QUADRANTS)
            emp_scores.append(
                sum(gold_counts[feat][q] - (1 if q == gold_i else 0) for q in ws) / (len(ws) * (n - 1))
            )
    s_mean = sum(float(r["score"]) for r in arm_records) / max(1, len(arm_records))
    return {
        "n_images": n,
        "latin_square_exact_32": latin_exact_32,
        "arm_mean_score": s_mean,
        "mean_loo_expectation_empirical": sum(emp_scores) / max(1, len(emp_scores)),
        "mean_loo_expectation_latin_formula": ((32.0 - s_mean) / 127.0) if latin_exact_32 else None,
        "formula": "(32 - s_i) / 127 averaged over 4 features and 128 images",
    }


def _compute_probe_match_stats(
    arm_records: Sequence[Mapping[str, Any]],
    raw_map: Mapping[str, Mapping[str, Mapping[str, float]]],
) -> dict[str, Any]:
    buckets: dict[str, list[float]] = {
        "overall": [],
        "when_probe_correct_on_oracle": [],
        "when_probe_wrong_on_oracle": [],
    }
    shift_buckets: dict[str, list[float]] = {
        "overall": [],
        "when_probe_correct_on_oracle": [],
        "when_probe_wrong_on_oracle": [],
    }
    n_probe_tied = 0
    for r in arm_records:
        cid = r["child_id"]
        feat = r["feature"]
        gold = r["gold_quadrant"]
        rv = {q: float(raw_map[cid][feat][q]) for q in QUADRANTS}
        mx = max(rv.values())
        r_win = [q for q in QUADRANTS if rv[q] == mx]
        if len(r_win) != 1:
            n_probe_tied += 1
            continue
        probe_q = r_win[0]
        match_q = 1.0 if r.get("pred_quadrant") == probe_q else 0.0
        s_preds = r.get("shift_preds")
        s_vals = [1.0 if sp == probe_q else 0.0 for sp in s_preds] if isinstance(s_preds, list) else []
        sub_k = "when_probe_correct_on_oracle" if probe_q == gold else "when_probe_wrong_on_oracle"
        buckets["overall"].append(match_q)
        buckets[sub_k].append(match_q)
        if s_vals:
            shift_buckets["overall"].extend(s_vals)
            shift_buckets[sub_k].extend(s_vals)

    def _pack(vals: list[float]) -> dict[str, Any]:
        return {
            "matches": int(round(sum(vals))),
            "total": len(vals),
            "rate": (sum(vals) / len(vals)) if vals else None,
        }

    return {
        "n_probe_unique": len(buckets["overall"]),
        "n_probe_tied": n_probe_tied,
        "overall": _pack(buckets["overall"]),
        "when_probe_correct_on_oracle": _pack(buckets["when_probe_correct_on_oracle"]),
        "when_probe_wrong_on_oracle": _pack(buckets["when_probe_wrong_on_oracle"]),
        "shift_level_overall": _pack(shift_buckets["overall"]),
        "shift_level_when_probe_correct_on_oracle": _pack(shift_buckets["when_probe_correct_on_oracle"]),
        "shift_level_when_probe_wrong_on_oracle": _pack(shift_buckets["when_probe_wrong_on_oracle"]),
    }


def _compute_quad_and_letter_distributions(
    arm_records_map: Mapping[str, Sequence[Mapping[str, Any]]],
    arm_names: Sequence[str],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for an in arm_names:
        recs = arm_records_map[an]
        q_cnt: Counter[str] = Counter()
        l_cnt: Counter[str] = Counter()
        for r in recs:
            pq = r.get("pred_quadrant")
            q_cnt[pq if pq is not None else "tied"] += 1
            s_lets = r.get("shift_letters")
            if isinstance(s_lets, list):
                for sl in s_lets:
                    l_cnt[sl if sl is not None else "tied"] += 1
        out[an] = {
            "predicted_quadrant_counts": {k: int(q_cnt[k]) for k in (*QUADRANTS, "tied")},
            "shift_option_letter_counts": {k: int(l_cnt[k]) for k in (*SYMBOLS, "tied")},
        }
    return out


def _compute_per_feature_and_overall_distributions(
    arm_records_map: Mapping[str, Sequence[Mapping[str, Any]]],
    arm_names: Sequence[str],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for an in arm_names:
        recs = arm_records_map[an]
        q_all: Counter[str] = Counter()
        l_all: Counter[str] = Counter()
        q_by_f: dict[str, Counter[str]] = {f: Counter() for f in FEATURES}
        l_by_f: dict[str, Counter[str]] = {f: Counter() for f in FEATURES}
        for r in recs:
            feat = r["feature"]
            pq = r.get("pred_quadrant")
            qk = pq if pq is not None else "tied"
            q_all[qk] += 1
            q_by_f[feat][qk] += 1
            s_lets = r.get("shift_letters")
            if isinstance(s_lets, list):
                for sl in s_lets:
                    lk = sl if sl is not None else "tied"
                    l_all[lk] += 1
                    l_by_f[feat][lk] += 1
        out[an] = {
            "overall": {
                "predicted_quadrant_counts": {k: int(q_all[k]) for k in (*QUADRANTS, "tied")},
                "shift_option_letter_counts": {k: int(l_all[k]) for k in (*SYMBOLS, "tied")},
            },
            "by_feature": {
                f: {
                    "predicted_quadrant_counts": {k: int(q_by_f[f][k]) for k in (*QUADRANTS, "tied")},
                    "shift_option_letter_counts": {k: int(l_by_f[f][k]) for k in (*SYMBOLS, "tied")},
                }
                for f in FEATURES
            },
        }
    return out


def compute_posthoc_24perm_assignment(
    raw_map: Mapping[str, Mapping[str, Mapping[str, float]]],
    entries: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Exact max-sum 4-feature -> 4-quadrant bijection over all 24 permutations (post-hoc diagnostic only)."""
    import itertools

    perms = list(itertools.permutations(QUADRANTS))
    ordered = sorted(entries, key=lambda x: x["child_id"])
    per_feat_scores: dict[str, list[float]] = {f: [] for f in FEATURES}
    tied_images = 0
    assignments: dict[str, dict[str, Any]] = {}
    for e in ordered:
        cid = e["child_id"]
        best_val = None
        best_perms: list[tuple[str, ...]] = []
        for perm in perms:
            tot = sum(float(raw_map[cid][FEATURES[i]][perm[i]]) for i in range(4))
            if best_val is None or tot > best_val + 0.0:
                best_val = tot
                best_perms = [perm]
            elif tot == best_val:
                best_perms.append(perm)
        if len(best_perms) > 1:
            tied_images += 1
        img_scores = {}
        for i, feat in enumerate(FEATURES):
            gold = e["oracles"][feat]["argmax"]
            hits = sum(1.0 for bp in best_perms if bp[i] == gold)
            sc = hits / len(best_perms)
            per_feat_scores[feat].append(sc)
            img_scores[feat] = {
                "assigned_quadrant": best_perms[0][i] if len(best_perms) == 1 else None,
                "score": sc,
            }
        assignments[cid] = {
            "max_sum": float(best_val),
            "tied_perm_count": len(best_perms),
            "features": img_scores,
        }
    all_scores = [sc for f in FEATURES for sc in per_feat_scores[f]]
    return {
        "posthoc_not_receiver_b_score": True,
        "method": "exact_max_sum_24_perm_bijection",
        "images": len(ordered),
        "questions": len(all_scores),
        "overall_accuracy": sum(all_scores) / max(1, len(all_scores)),
        "per_feature_accuracy": {
            f: sum(per_feat_scores[f]) / max(1, len(per_feat_scores[f])) for f in FEATURES
        },
        "tied_images": tied_images,
        "per_image_assignments": assignments,
    }


def summarize_bottleneck_transmitted_per_feature_distributions(
    transmitted_messages_path: Path,
) -> dict[str, Any]:
    """Re-tabulate per-feature and overall quadrant/letter distributions from transmitted_messages_eval.json."""
    doc, sha = _read_json_no_cr(Path(transmitted_messages_path), label=str(transmitted_messages_path))
    imgs = doc.get("images")
    if not isinstance(imgs, list) or not imgs:
        raise ValueError(f"Empty or invalid images list in {transmitted_messages_path}")
    arm_records_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
    arm_names_seen: list[str] = []
    arm_name_set: set[str] = set()
    for im in imgs:
        cid = im["child_id"]
        pq = im["per_question"]
        for feat in FEATURES:
            fq = pq[feat]
            for an, q_ent in fq.items():
                if an == "gold_quadrant":
                    continue
                if an not in arm_name_set:
                    arm_name_set.add(an)
                    arm_names_seen.append(an)
                rec: dict[str, Any] = {
                    "child_id": cid,
                    "feature": feat,
                    "pred_quadrant": q_ent.get("pred_quadrant"),
                }
                if isinstance(q_ent.get("shift_letters"), list):
                    rec["shift_letters"] = q_ent["shift_letters"]
                arm_records_map[an].append(rec)
    return {
        "schema_version": doc.get("schema_version"),
        "exp_id": doc.get("exp_id"),
        "model_key": doc.get("model_key"),
        "task": doc.get("task"),
        "source_file_sha256": sha,
        "images": len(imgs),
        "distributions": _compute_per_feature_and_overall_distributions(arm_records_map, arm_names_seen),
    }


def _check_bottleneck_eval_prereqs(
    *,
    out_dir: Path,
    exp_out_model_dir: Path,
    adapter_path: Path,
    ridge_path: Path,
    manifest_sha: str,
    model_key: str,
    task: str,
    prereg_path_arg: str | Path | None,
    derangement_seed: int,
    derangement_map_sha256: str,
    ridge_alpha: float | None = None,
    gen_batch_size: int | None = None,
    eval_batch_size: int | None = None,
    exp_id: str | None = None,
    force_diagnostic: bool = False,
    models_json_path: Path | None = None,
    bspec: Mapping[str, Any] | None = None,
    require_extract_summary: bool = False,
) -> dict[str, Any]:
    import torch

    if bspec is None:
        catalog = load_models_catalog(models_json_path)
        if model_key not in catalog:
            raise ValueError(f"Unknown model_key {model_key!r}; expected one of {sorted(catalog)}")
        bspec = _bottleneck_arm_spec_for_spec(catalog[model_key], model_key)

    eff_exp_id = exp_id if exp_id is not None else exp_out_model_dir.parent.name
    start_check_path = exp_out_model_dir / "dev_start_check.json"
    if not start_check_path.is_file():
        raise RuntimeError(
            f"Task ({model_key}, {task}) missing dev_start_check.json at {start_check_path}. "
            "dev_start_check.json is required for v5_eval even with --force-diagnostic."
        )
    if not prereg_path_arg or not Path(prereg_path_arg).is_file():
        raise ValueError("--prereg-path pointing to a frozen preregistration markdown is required for v5_eval")
    prereg_path = Path(prereg_path_arg)
    prereg_raw = prereg_path.read_bytes()
    if b"\r" in prereg_raw:
        raise ValueError(f"CR byte found in preregistration markdown: {prereg_path}")
    prereg_text = prereg_raw.decode("utf-8")
    prereg_posix = prereg_path.as_posix()
    prereg_sha = _sha256_bytes(prereg_raw)

    sc_doc, start_check_sha = _read_json_no_cr(start_check_path, label=str(start_check_path))
    start_ok = _validate_start_check_doc(
        sc_doc,
        sc_sha=start_check_sha,
        exp_id=eff_exp_id,
        model_key=model_key,
        manifest_sha=manifest_sha,
        task=task,
        prereg_text=prereg_text,
        require_adopted_true=not force_diagnostic,
    )

    dev_sel_path = out_dir / "dev_bottleneck_selection.json"
    if not dev_sel_path.is_file():
        raise FileNotFoundError(f"Missing dev_bottleneck_selection.json required for v5_eval: {dev_sel_path}")
    dev_sel, dev_sel_sha = _read_json_no_cr(dev_sel_path, label=str(dev_sel_path))
    if (dev_sel.get("protocol") != BOTTLENECK_DEV_SELECTION_PROTOCOL
            or dev_sel.get("gate_verdict_allowed") is not False
            or dev_sel.get("exp_id") != eff_exp_id
            or dev_sel.get("manifest_sha256") != manifest_sha
            or dev_sel.get("model_key") != model_key
            or dev_sel.get("task") != task):
        raise ValueError("dev_bottleneck_selection.json metadata mismatch")
    if "reference_layer_1based" in dev_sel and dev_sel.get("reference_layer_1based") != bspec["reference_layer_1based"]:
        raise ValueError("dev_bottleneck_selection.json reference_layer_1based mismatch")
    if "reference_signal_key" in dev_sel and dev_sel.get("reference_signal_key") != bspec["reference_signal_key"]:
        raise ValueError("dev_bottleneck_selection.json reference_signal_key mismatch")
    if dev_sel_sha not in prereg_text:
        raise ValueError("dev_bottleneck_selection.json SHA-256 missing from preregistration markdown")

    if not adapter_path.is_file():
        raise FileNotFoundError(f"Missing frozen bottleneck adapter cache: {adapter_path}")
    adapters_sha = _sha256_file(adapter_path)
    if adapters_sha != dev_sel.get("adapters_sha256"):
        raise ValueError(
            f"Frozen bottleneck adapter SHA-256 mismatch: got {adapters_sha}, expected {dev_sel.get('adapters_sha256')}"
        )
    if adapters_sha not in prereg_text:
        raise ValueError("Frozen bottleneck adapter SHA-256 missing from preregistration markdown")
    saved_adapters = torch.load(adapter_path, map_location="cpu", weights_only=True)
    for field, exp_val in (
        ("manifest_sha256", manifest_sha), ("model_key", model_key), ("task", task),
    ):
        if saved_adapters.get(field) != exp_val:
            raise ValueError(f"Frozen bottleneck adapter cache {field} mismatch")

    if not ridge_path.is_file():
        raise FileNotFoundError(f"Missing frozen ridge probe cache: {ridge_path}")
    ridge_sha = _sha256_file(ridge_path)
    if ridge_sha != dev_sel.get("ridge_probe_sha256"):
        raise ValueError(
            f"Frozen ridge probe SHA-256 mismatch: got {ridge_sha}, expected {dev_sel.get('ridge_probe_sha256')}"
        )
    if ridge_sha not in prereg_text:
        raise ValueError("Frozen ridge probe SHA-256 missing from preregistration markdown")
    saved_ridge = torch.load(ridge_path, map_location="cpu", weights_only=True)
    for field, exp_val in (
        ("manifest_sha256", manifest_sha), ("model_key", model_key),
        ("task", task), ("signal_key", bspec["reference_signal_key"]),
    ):
        if saved_ridge.get(field) != exp_val:
            raise ValueError(f"Frozen ridge probe cache {field} mismatch")
    saved_ridge_alpha = saved_ridge.get("ridge_alpha")
    if isinstance(saved_ridge_alpha, bool) or not isinstance(saved_ridge_alpha, (int, float)) or not math.isfinite(float(saved_ridge_alpha)):
        raise ValueError(f"Frozen ridge probe cache invalid ridge_alpha: {saved_ridge_alpha!r}")
    dev_sel_alpha = dev_sel.get("ridge_alpha")
    if isinstance(dev_sel_alpha, bool) or not isinstance(dev_sel_alpha, (int, float)) or not math.isfinite(float(dev_sel_alpha)):
        raise ValueError(f"dev_bottleneck_selection.json invalid ridge_alpha: {dev_sel_alpha!r}")
    if not math.isclose(float(dev_sel_alpha), float(saved_ridge_alpha), rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(
            f"ridge_alpha mismatch between dev_bottleneck_selection.json ({dev_sel_alpha}) and frozen ridge cache ({saved_ridge_alpha})"
        )
    declared_alphas = {float(x) for x in re.findall(r"\bridge_alpha\s*[=:]\s*([0-9]+(?:\.[0-9]+)?)(?![0-9.])", prereg_text)}
    if len(declared_alphas) != 1 or not math.isclose(next(iter(declared_alphas)), float(saved_ridge_alpha), rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(
            f"ridge_alpha ({saved_ridge_alpha}) does not match preregistration markdown declarations: {sorted(declared_alphas)!r}"
        )
    if ridge_alpha is not None and not math.isclose(float(ridge_alpha), float(saved_ridge_alpha), rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(
            f"CLI ridge_alpha ({ridge_alpha}) does not match frozen ridge cache ({saved_ridge_alpha})"
        )
    declared_gen_bs = _parse_prereg_positive_int_decls(prereg_text, "gen_batch_size")
    if len(declared_gen_bs) != 1 or next(iter(declared_gen_bs)) < 1:
        raise ValueError(
            f"gen_batch_size must be uniquely declared (>=1) in preregistration markdown: {sorted(declared_gen_bs)!r}"
        )
    if gen_batch_size is not None and declared_gen_bs != {int(gen_batch_size)}:
        raise ValueError(
            f"gen_batch_size ({gen_batch_size}) does not match preregistration markdown declarations: {sorted(declared_gen_bs)!r}"
        )
    declared_eval_bs = _parse_prereg_positive_int_decls(prereg_text, "eval_batch_size")
    if len(declared_eval_bs) != 1 or next(iter(declared_eval_bs)) < 1:
        raise ValueError(
            f"eval_batch_size must be uniquely declared (>=1) in preregistration markdown: {sorted(declared_eval_bs)!r}"
        )
    if eval_batch_size is not None and declared_eval_bs != {int(eval_batch_size)}:
        raise ValueError(
            f"eval_batch_size ({eval_batch_size}) does not match preregistration markdown declarations: {sorted(declared_eval_bs)!r}"
        )

    if manifest_sha not in prereg_text:
        raise ValueError("manifest_sha256 missing from preregistration markdown")
    declared_seed = _parse_prereg_positive_int_decls(prereg_text, "derangement_seed")
    if declared_seed != {int(derangement_seed)}:
        raise ValueError(
            f"derangement_seed ({derangement_seed}) does not match preregistration markdown declarations: {sorted(declared_seed)!r}"
        )
    if derangement_map_sha256 not in prereg_text:
        raise ValueError("derangement_map_sha256 missing from preregistration markdown")
    if BOTTLENECK_ROUNDING_RULE not in prereg_text:
        raise ValueError(f"Rounding rule ({BOTTLENECK_ROUNDING_RULE!r}) missing from preregistration markdown")
    declared_m = (
        _parse_prereg_positive_int_decls(prereg_text, "bonferroni_m")
        | _parse_prereg_positive_int_decls(prereg_text, "m_bonferroni")
    )
    if declared_m != {BOTTLENECK_BONFERRONI_M}:
        raise ValueError(
            f"bonferroni_m ({BOTTLENECK_BONFERRONI_M}) does not match preregistration markdown declarations: {sorted(declared_m)!r}"
        )
    for an in bspec["primary_arms"]:
        if an not in prereg_text:
            raise ValueError(f"Primary bottleneck arm ({an!r}) missing from preregistration markdown")

    ex_eval_path = out_dir / "extract_summary_v5_eval.json"
    if ex_eval_path.is_file():
        ex_doc_fd, _ = _read_json_no_cr(ex_eval_path, label=str(ex_eval_path))
        _inspect_force_diagnostic_state(ex_doc_fd, str(ex_eval_path), reject=not force_diagnostic)
    if require_extract_summary:
        if not ex_eval_path.is_file():
            raise FileNotFoundError(
                f"Missing extract_summary_v5_eval.json required for v5_eval: {ex_eval_path}"
            )
        ex_doc, _ = _read_json_no_cr(ex_eval_path, label=str(ex_eval_path))
        if ex_doc.get("prereg_sha256") != prereg_sha:
            raise ValueError(
                f"extract_summary_v5_eval.json prereg_sha256 mismatch: "
                f"{ex_doc.get('prereg_sha256')!r} vs {prereg_sha!r}"
            )

    return {
        "start_ok": start_ok,
        "start_check_sha": start_check_sha,
        "prereg_posix": prereg_posix,
        "prereg_sha": prereg_sha,
        "prereg_text": prereg_text,
        "dev_sel": dev_sel,
        "dev_sel_sha": dev_sel_sha,
        "adapters_sha": adapters_sha,
        "saved_adapters": saved_adapters,
        "ridge_sha": ridge_sha,
        "saved_ridge": saved_ridge,
        "bspec": dict(bspec),
    }


def _save_ridge_predictor_pt(predictor: Mapping[str, Any], path: Path, *, model_key: str, task: str) -> str:
    import torch

    payload = {
        "method": str(predictor["method"]),
        "signal_key": str(predictor["signal_key"]),
        "ridge_alpha": float(predictor["ridge_alpha"]),
        "manifest_sha256": str(predictor["manifest_sha256"]),
        "model_key": str(model_key),
        "task": str(task),
        "feature_quad_order": [list(p) for p in predictor["feature_quad_order"]],
        "train_child_ids": list(predictor["train_child_ids"]),
        "mu": torch.from_numpy(predictor["mu"].astype("float64", copy=True)),
        "sd": torch.from_numpy(predictor["sd"].astype("float64", copy=True)),
        "Z_tr": torch.from_numpy(predictor["Z_tr"].astype("float64", copy=True)),
        "y_mu": torch.from_numpy(predictor["y_mu"].astype("float64", copy=True)),
        "dual_coef": torch.from_numpy(predictor["dual_coef"].astype("float64", copy=True)),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    return _sha256_file(path)


def _run_print_derangement_sha(args) -> dict[str, Any]:
    task = args.task
    split_name = args.split
    der_seed = int(getattr(args, "derangement_seed", DERANGEMENT_SEED))
    _, entries, manifest_sha = load_colab_manifest(args.manifest, task_filter=task)
    sub = sorted([e for e in entries if e["split"] == split_name], key=lambda x: x["child_id"])
    donors = build_cross_parent_derangement_map(sub, seed=der_seed)
    stratum_of = {e["child_id"]: str(e["stratum"]) for e in sub}
    cross_st = sum(stratum_of[cid] != stratum_of[d] for cid, d in donors.items())
    return {
        "task": task,
        "split": split_name,
        "manifest_sha256": manifest_sha,
        "derangement_seed": der_seed,
        "derangement_map_sha256": _canonical_json_sha(donors),
        "count": len(sub),
        "cross_stratum_count": cross_st,
        "cross_stratum_rate": cross_st / max(1, len(sub)),
    }


def _build_bottleneck_diffs(
    parent_by_arm: Mapping[str, Mapping[str, Mapping[str, Any]]],
    pids: Sequence[str],
    diff_pairs: Sequence[tuple[str, tuple[str, str]]] = BOTTLENECK_DIFF_PAIRS,
) -> dict[str, list[float]]:
    return {
        dk: [parent_by_arm[a][p]["mean_score"] - parent_by_arm[b][p]["mean_score"] for p in pids]
        for dk, (a, b) in diff_pairs
    }


def _summarize_bottleneck_text_arm(
    text_entries: Sequence[Mapping[str, Any]],
    total_prompt_lens: Sequence[int],
    records: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    n = max(1, len(text_entries))
    msg_st = {
        "count": len(text_entries),
        "mean_body_utf8_bytes": sum(x["body_utf8_bytes"] for x in text_entries) / n,
        "max_body_utf8_bytes": max((x["body_utf8_bytes"] for x in text_entries), default=0),
        "mean_wire_utf8_bytes": sum(x["wire_utf8_bytes"] for x in text_entries) / n,
        "max_wire_utf8_bytes": max((x["wire_utf8_bytes"] for x in text_entries), default=0),
        "mean_receiver_body_tokens": sum(len(x["body_token_ids"]) for x in text_entries) / n,
        "receiver_total_input_tokens_mean": (
            sum(total_prompt_lens) / len(total_prompt_lens) if total_prompt_lens else None
        ),
    }
    rec_by_key = {(r["child_id"], r["feature"]): r for r in records}
    ident_sum = acc_sum = tied_sum = miss_sum = contra_sum = 0.0
    n_total = n_unique = n_corr = 0
    recv_corr: list[float] = []
    recv_not: list[float] = []
    for item in text_entries:
        cid = item["child_id"]
        wr = item["ja_winner_recovery_v6"]
        ident_sum += wr["unique_winner_identifiable_rate"]
        acc_sum += wr["unique_winner_accuracy"]
        tied_sum += wr["tied_winner_rate"]
        miss_sum += wr["missing_winner_rate"]
        contra_sum += wr["contradictory_winner_rate"]
        for feat in FEATURES:
            n_total += 1
            pf = wr["per_feature"][feat]
            if pf["status"] == "unique_winner":
                n_unique += 1
            sc = float(rec_by_key[cid, feat]["score"])
            if pf["is_correct"]:
                n_corr += 1
                recv_corr.append(sc)
            else:
                recv_not.append(sc)
    wr_sum = {
        "scorer_version": JA_SCORER_VERSION,
        "unique_winner_identifiable_rate": ident_sum / n,
        "unique_winner_accuracy": acc_sum / n,
        "conditional_winner_accuracy": (n_corr / n_unique) if n_unique > 0 else None,
        "tied_winner_rate": tied_sum / n,
        "missing_winner_rate": miss_sum / n,
        "contradictory_winner_rate": contra_sum / n,
        "n_total_features": n_total,
        "n_unique": n_unique,
        "n_winner_correct": n_corr,
        "receiver_accuracy_when_winner_correct": (sum(recv_corr) / len(recv_corr)) if recv_corr else None,
        "receiver_accuracy_when_winner_not_correct": (sum(recv_not) / len(recv_not)) if recv_not else None,
    }
    return msg_st, wr_sum


def _run_bottleneck_compare(args) -> dict[str, Any]:
    import torch

    mk = args.model_key
    task = args.task
    split_mode = args.split
    der_seed = int(getattr(args, "derangement_seed", DERANGEMENT_SEED))
    ridge_alpha = float(getattr(args, "ridge_alpha", 1.0))
    if not math.isfinite(ridge_alpha) or ridge_alpha <= 0.0:
        raise ValueError(f"ridge_alpha must be finite and > 0, got {ridge_alpha!r}")

    catalog_pre = load_models_catalog(args.models_json)
    if mk not in catalog_pre:
        raise ValueError(f"Unknown model_key {mk!r}; expected one of {sorted(catalog_pre)}")
    bspec = _bottleneck_arm_spec_for_spec(catalog_pre[mk], mk)
    ref_sig_key = bspec["reference_signal_key"]
    ref_layer = bspec["reference_layer_1based"]
    probe_direct_arm = bspec["probe_direct_arm"]
    probe_rounded_arm = bspec["probe_rounded_arm"]
    pred_table_arm = bspec["pred_table_arm"]
    pred_table_swap_arm = bspec["pred_table_swap_arm"]
    slot_linear_arm = bspec["slot_linear_arm"]
    slot_swapped_arm = bspec["slot_swapped_arm"]

    _, entries, manifest_sha = load_colab_manifest(args.manifest, task_filter=task)
    by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e in entries:
        by_split[e["split"]].append(e)
    train_entries = sorted(by_split["train"], key=lambda x: x["child_id"])
    dev_entries = sorted(by_split["dev"], key=lambda x: x["child_id"])
    eval_entries = sorted(by_split["v5_eval"], key=lambda x: x["child_id"])
    entries_by_id = {e["child_id"]: e for e in entries}
    target_entries = dev_entries if split_mode == "dev" else eval_entries
    if not target_entries:
        raise ValueError(f"No manifest entries for task={task!r}, split={split_mode!r}")
    donors = build_cross_parent_derangement_map(target_entries, seed=der_seed)
    der_map_sha = _canonical_json_sha(donors)

    out_dir = Path(args.out_dir) / args.exp_id / mk / task
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_root = Path(args.cache_dir) / args.exp_id / mk / task
    sig_dir = cache_root / "signals"
    gen_path = cache_root / "generations" / "messages.jsonl"
    adapter_path = cache_root / f"adapters_bottleneck_{mk}_{task}.pt"
    ridge_path = cache_root / f"ridge_probe_{mk}_{task}.pt"
    exp_out_model_dir = Path(args.out_dir) / args.exp_id / mk
    start_check_path = exp_out_model_dir / "dev_start_check.json"

    prereg_posix = None
    prereg_sha = None
    dev_sel = None
    dev_sel_sha = None
    adapters_sha = None
    saved_adapters = None
    ridge_sha = None
    saved_ridge = None
    start_ok = False
    start_check_sha = None
    gen_bs = int(getattr(args, "gen_batch_size", 1))
    if gen_bs < 1:
        raise ValueError(f"gen_batch_size must be >= 1, got {gen_bs}")
    eval_bs = int(getattr(args, "eval_batch_size", 1))
    if eval_bs < 1:
        raise ValueError(f"eval_batch_size must be >= 1, got {eval_bs}")
    if split_mode == "v5_eval":
        prereq = _check_bottleneck_eval_prereqs(
            out_dir=out_dir,
            exp_out_model_dir=exp_out_model_dir,
            adapter_path=adapter_path,
            ridge_path=ridge_path,
            manifest_sha=manifest_sha,
            model_key=mk,
            task=task,
            prereg_path_arg=args.prereg_path,
            derangement_seed=der_seed,
            derangement_map_sha256=der_map_sha,
            ridge_alpha=ridge_alpha,
            gen_batch_size=gen_bs,
            eval_batch_size=eval_bs,
            exp_id=args.exp_id,
            force_diagnostic=bool(args.force_diagnostic),
            models_json_path=args.models_json,
            bspec=bspec,
            require_extract_summary=True,
        )
        start_ok = prereq["start_ok"]
        start_check_sha = prereq["start_check_sha"]
        prereg_posix = prereq["prereg_posix"]
        prereg_sha = prereq["prereg_sha"]
        dev_sel = prereq["dev_sel"]
        dev_sel_sha = prereq["dev_sel_sha"]
        adapters_sha = prereq["adapters_sha"]
        saved_adapters = prereq["saved_adapters"]
        ridge_sha = prereq["ridge_sha"]
        saved_ridge = prereq["saved_ridge"]
        ridge_alpha = float(saved_ridge["ridge_alpha"])
    else:
        if not start_check_path.is_file():
            raise RuntimeError(
                f"Task ({mk}, {task}) missing dev_start_check.json at {start_check_path}. "
                "Run start-check before bottleneck-compare --split dev."
            )
        sc_doc, start_check_sha = _read_json_no_cr(start_check_path, label=str(start_check_path))
        start_ok = _validate_start_check_doc(
            sc_doc,
            sc_sha=start_check_sha,
            exp_id=args.exp_id,
            model_key=mk,
            manifest_sha=manifest_sha,
            task=task,
            prereg_text=None,
            require_adopted_true=not bool(args.force_diagnostic),
        )

    gen_bs = int(getattr(args, "gen_batch_size", 1))
    if gen_bs < 1:
        raise ValueError(f"gen_batch_size must be >= 1, got {gen_bs}")
    expected_rev = catalog_pre[mk]["revision"]
    expected_tail_ids = [int(x) for x in catalog_pre[mk]["post_image_tail_token_ids"]]
    prompt_hashes = _prompt_hashes()
    esig = env_signature()

    needed_sigs = (train_entries + dev_entries) if split_mode == "dev" else eval_entries
    needed_gen_by_cid = {e["child_id"]: e for e in target_entries}
    planned_gen_batches = _plan_generation_batches(target_entries, gen_bs)

    loaded_step_peaks: list[int] = []
    raw_gens: dict[str, dict[str, Any]] = {}
    for ln in gen_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        row = json.loads(ln)
        cid_r = row.get("child_id")
        exp_e = needed_gen_by_cid.get(cid_r) if isinstance(cid_r, str) else None
        if exp_e is not None and _gen_row_matches_context(
            row, manifest_sha=manifest_sha, model_key=mk, revision=expected_rev,
            task=task, prompt_hashes=prompt_hashes, esig=esig, expected_entry=exp_e,
            gen_batch_size=gen_bs,
            expected_prereg_sha=(prereg_sha if exp_e["split"] == "v5_eval" else None),
            force_diagnostic=bool(args.force_diagnostic),
        ):
            if cid_r in raw_gens:
                raise ValueError(f"Duplicate valid generation row for {cid_r!r} in messages.jsonl")
            raw_gens[cid_r] = row
    for e in target_entries:
        if e["child_id"] not in raw_gens:
            raise KeyError(f"Missing valid cached generation for {e['child_id']}")
    for sp_name, batch_idx, chunk, batch_cids in planned_gen_batches:
        for cid in batch_cids:
            row = raw_gens[cid]
            has_batch_meta = ("actual_gen_batch_size" in row) or ("gen_batch_child_ids" in row)
            if gen_bs > 1 or has_batch_meta:
                if row.get("actual_gen_batch_size") != len(chunk):
                    raise ValueError(
                        f"Generation batch size mismatch for {cid!r} ({sp_name} b={batch_idx}): "
                        f"actual_gen_batch_size={row.get('actual_gen_batch_size')!r} vs planned={len(chunk)}"
                    )
                if row.get("gen_batch_child_ids") != batch_cids:
                    raise ValueError(
                        f"Generation batch membership mismatch for {cid!r} ({sp_name} b={batch_idx}): "
                        f"got {row.get('gen_batch_child_ids')!r} vs planned={batch_cids!r}"
                    )

    model, processor, snap, spec = _load_colab_model(
        mk, Path(args.model_dir), models_json_path=args.models_json,
        verify_shard_hashes=not args.skip_shard_hash,
    )
    esig = env_signature()
    layer_indices = [int(x) for x in spec["capture_layers_1based"]]
    d_dim = int(spec["hidden_size"])
    sym_ids = _check_answer_tokens(processor, spec)
    eos_ids = _eos_token_ids(model, processor, spec)
    slot_id = _select_slot_token_id(model, processor)
    tok = processor.tokenizer
    eval_bs = int(getattr(args, "eval_batch_size", 1))
    if eval_bs < 1:
        raise ValueError(f"eval_batch_size must be >= 1, got {eval_bs}")
    recv_bs = max(4, eval_bs)

    # H2: enforce step_peak_reserved_bytes on every loaded messages.jsonl row and signal .pt.
    for e in target_entries:
        cid = e["child_id"]
        row = raw_gens[cid]
        if row.get("step_peak_reserved_bytes") is None:
            raise ValueError(
                f"Missing step_peak_reserved_bytes in messages.jsonl for {cid!r}; "
                "regenerate messages.jsonl via extract-and-generate before running bottleneck-compare"
            )
        gen_sp = _check_step_peak_value(
            row.get("step_peak_reserved_bytes"), snap["limit_bytes"], f"{mk}_{task}_bn_messages_{cid}", required=True
        )
        loaded_step_peaks.append(gen_sp)

    sig_loaded: dict[str, dict[str, Any]] = {}
    for e in needed_sigs:
        cid = e["child_id"]
        obj = torch.load(sig_dir / f"{cid}.pt", map_location="cpu", weights_only=True)
        ok_sig, reason = _signal_obj_matches_context(
            obj, entry=e, model_key=mk, revision=spec["revision"], task=task,
            layer_indices=layer_indices, expected_tail_ids=expected_tail_ids,
            post_image_tail_sha=prompt_hashes["post_image_tail"], esig=esig,
            expected_prereg_sha=(prereg_sha if e["split"] == "v5_eval" else None),
            force_diagnostic=bool(args.force_diagnostic),
        )
        if not ok_sig:
            raise ValueError(f"Signal cache metadata mismatch for {cid}: {reason}")
        ext_meta = obj.get("_extract_meta")
        if not isinstance(ext_meta, Mapping) or ext_meta.get("step_peak_reserved_bytes") is None:
            raise ValueError(
                f"Missing step_peak_reserved_bytes in signal cache for {cid!r}; "
                "regenerate signals via extract-and-generate before running bottleneck-compare"
            )
        sig_sp = _check_step_peak_value(
            ext_meta.get("step_peak_reserved_bytes"), snap["limit_bytes"], f"{mk}_{task}_bn_signal_{cid}", required=True
        )
        loaded_step_peaks.append(sig_sp)
        sig_loaded[cid] = {k: v for k, v in obj.items() if not k.startswith("_")}

    is_bn_fd_tainted, _, bn_ex_fd_hist = _inspect_eval_ckpt_taint(
        out_dir, split_mode=split_mode, force_diag=bool(args.force_diagnostic),
        require_extract_summary=(split_mode == "v5_eval"),
    )
    ckpt_dir = cache_root / (f"bottleneck_ckpts_{split_mode}_diag" if is_bn_fd_tainted else f"bottleneck_ckpts_{split_mode}")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    recv_sched_sha = _receiver_input_schedule_signature(model, processor, slot_id, 16)
    if split_mode == "v5_eval" and saved_adapters.get("receiver_schedule_sha256") != recv_sched_sha:
        raise ValueError(
            f"Frozen bottleneck adapter receiver_schedule_sha256 mismatch: "
            f"{saved_adapters.get('receiver_schedule_sha256')!r} vs {recv_sched_sha!r}"
        )
    ckpt_meta = _build_arm_ckpt_meta(
        env_sig=esig, manifest_sha256=manifest_sha, model_key=mk, task=task,
        revision=spec["revision"], split_mode=f"bottleneck_{split_mode}",
        prereg_sha256=prereg_sha, adapters_sha256=adapters_sha,
        eval_batch_size=eval_bs, recv_bs=recv_bs, gen_batch_size=gen_bs,
        post_image_tail_sha256=prompt_hashes["post_image_tail"],
        receiver_schedule_sha256=recv_sched_sha,
        force_diagnostic=is_bn_fd_tainted,
        force_diagnostic_history=bn_ex_fd_hist,
    )
    ckpt_meta["derangement_seed"] = der_seed
    ckpt_meta["derangement_map_sha256"] = der_map_sha
    ckpt_meta["ridge_alpha"] = float(ridge_alpha)
    ckpt_meta["rounding_rule"] = BOTTLENECK_ROUNDING_RULE
    ckpt_meta["reference_signal_key"] = ref_sig_key
    if split_mode == "v5_eval":
        ckpt_meta["ridge_probe_sha256"] = ridge_sha

    def _load_ckpt(stem: str, validator=None):
        cp = ckpt_dir / f"{stem}.pt"
        if cp.is_file():
            obj = torch.load(cp, map_location="cpu", weights_only=True)
            if (
                isinstance(obj, Mapping)
                and not _ckpt_meta_rejects_untainted(obj.get("ckpt_meta"), allow_tainted=is_bn_fd_tainted)
                and obj.get("ckpt_meta") == ckpt_meta
                and (validator is None or validator(obj))
            ):
                if obj.get("step_peak_reserved_bytes") is None:
                    return None
                sp = _check_step_peak_value(
                    obj.get("step_peak_reserved_bytes"), snap["limit_bytes"], f"{mk}_{task}_bn_{split_mode}_{stem}", required=True
                )
                loaded_step_peaks.append(sp)
                return obj
        return None

    def _save_ckpt(stem: str, payload: dict[str, Any]) -> None:
        step_peak = _checked_live_vram(snap["limit_bytes"], f"{mk}_{task}_bn_{split_mode}_{stem}")
        torch.save(
            {"ckpt_meta": ckpt_meta, "step_peak_reserved_bytes": step_peak, **payload},
            ckpt_dir / f"{stem}.pt",
        )
        loaded_step_peaks.append(step_peak)

    def _get_sig_map(kname: str, subset: Sequence[Mapping[str, Any]]):
        return {e["child_id"]: sig_loaded[e["child_id"]][kname] for e in subset}

    if split_mode == "dev":
        ridge_pred_obj = fit_train_ridge_predictor(
            _get_sig_map(ref_sig_key, train_entries),
            train_entries,
            ridge_alpha=ridge_alpha,
            signal_key=ref_sig_key,
            manifest_sha256=manifest_sha,
        )
        ridge_sha = _save_ridge_predictor_pt(ridge_pred_obj, ridge_path, model_key=mk, task=task)
    else:
        ridge_pred_obj = saved_ridge

    # Freeze per-image predicted values, 6-decimal predicted tables, oracle tables, and structured_ja_2048 texts before eval.
    raw_pred_map = predict_ridge_values(ridge_pred_obj, _get_sig_map(ref_sig_key, target_entries))
    pred_tables: dict[str, str] = {}
    rounded_pred_map: dict[str, dict[str, dict[str, float]]] = {}
    oracle_tables: dict[str, str] = {}
    sja_variants: dict[str, dict[str, Any]] = {}
    for e in target_entries:
        cid = e["child_id"]
        pt_text, r_vals = build_numeric_table_text_from_values(raw_pred_map[cid])
        pred_tables[cid] = pt_text
        rounded_pred_map[cid] = r_vals
        oracle_tables[cid] = build_numeric_table_text(e["oracles"])
        mv = _message_variant(tok, raw_gens[cid]["structured_ja"], token_limit=2048, eos_token_ids=eos_ids)
        if mv is None:
            raise KeyError(f"Missing structured_ja generation for {cid}")
        sja_variants[cid] = mv

    arm_records: dict[str, list[dict[str, Any]]] = {}
    prompt_lens_by_arm: dict[str, list[int]] = {}
    train_metas: dict[str, dict[str, Any]] = {}
    linear_bundles: dict[str, dict[str, Any]] = {}

    arm_records[probe_direct_arm], raw_ridge_metrics = _summarize_ridge_records_and_metrics(
        raw_pred_map, target_entries
    )
    arm_records[probe_rounded_arm], rnd_ridge_metrics = _summarize_ridge_records_and_metrics(
        rounded_pred_map, target_entries
    )

    try:
        for skey in (ref_sig_key, "vision_input_4x4"):
            lin_name = f"{skey}_linear"
            swap_name = f"{skey}_swapped"
            ck = _load_ckpt(f"bn_slot_{skey}")
            if ck is not None:
                arm_records[lin_name] = ck["linear"]
                arm_records[swap_name] = ck["swapped"]
                linear_bundles[skey] = ck["ser_bundle"]
                if ck.get("t_meta") is not None:
                    train_metas[lin_name] = ck["t_meta"]
                continue
            tg_s = _get_sig_map(skey, target_entries)
            t_meta_s = None
            if split_mode == "v5_eval":
                ser_b = saved_adapters["linear_bundles"][skey]
                bundle = _deserialize_bundle(ser_b)
            else:
                bundle, t_meta_s = train_linear_adapter(
                    model, processor, sym_ids, slot_id, 16, d_dim,
                    train_entries, dev_entries,
                    _get_sig_map(skey, train_entries),
                    _get_sig_map(skey, dev_entries),
                )
                ser_b = _serialize_bundle(bundle)
                if isinstance(ser_b, dict):
                    ser_b = {**ser_b, "receiver_schedule_sha256": recv_sched_sha}
                train_metas[lin_name] = t_meta_s
            tg_mapped = _apply_adapter_map(bundle, tg_s)
            del bundle
            arm_records[lin_name] = _eval_receiver_embeds(
                model, processor, sym_ids, slot_id, 16, target_entries, tg_mapped,
                batch_size=recv_bs, include_shift_details=True,
            )
            arm_records[swap_name] = _eval_receiver_embeds(
                model, processor, sym_ids, slot_id, 16, target_entries,
                {cid: tg_mapped[donors[cid]] for cid in tg_mapped},
                batch_size=recv_bs, include_shift_details=True,
            )
            del tg_mapped
            linear_bundles[skey] = ser_b
            _save_ckpt(f"bn_slot_{skey}", {
                "ser_bundle": ser_b, "t_meta": t_meta_s,
                "linear": arm_records[lin_name], "swapped": arm_records[swap_name],
            })

        pred_prefixes = {e["child_id"]: f"{JA_SENDER_HEADER}{pred_tables[e['child_id']]}\n" for e in target_entries}
        pred_swap_prefixes = {e["child_id"]: pred_prefixes[donors[e["child_id"]]] for e in target_entries}
        oracle_prefixes = {e["child_id"]: f"{JA_SENDER_HEADER}{oracle_tables[e['child_id']]}\n" for e in target_entries}
        sja_prefixes = {
            e["child_id"]: (f"{JA_SENDER_HEADER}{sja_variants[e['child_id']]['text']}\n" if sja_variants[e['child_id']]["text"] else "")
            for e in target_entries
        }
        none_prefixes = {e["child_id"]: "" for e in target_entries}

        text_arm_specs = (
            (pred_table_arm, pred_prefixes),
            (pred_table_swap_arm, pred_swap_prefixes),
            ("oracle_numeric_table_to_b", oracle_prefixes),
            ("structured_ja_2048", sja_prefixes),
            ("none_text", none_prefixes),
        )
        for aname, pref_map in text_arm_specs:
            input_sha = _canonical_json_sha({
                "arm": aname,
                "sender_header": JA_SENDER_HEADER,
                "question_bank": _receiver_question_bank_signature(),
                "prefixes": [[cid, pref_map[cid]] for cid in sorted(pref_map)],
            })
            ck_t = _load_ckpt(f"bn_txt_{aname}", validator=lambda obj, h=input_sha: obj.get("input_sha256") == h)
            if ck_t is not None:
                arm_records[aname] = ck_t["records"]
                prompt_lens_by_arm[aname] = ck_t["total_lens"]
                continue
            recs_t, t_lens = _eval_text_prompts_records(
                model, processor, sym_ids, target_entries, pref_map,
                batch_size=eval_bs, include_shift_details=True,
            )
            arm_records[aname] = recs_t
            prompt_lens_by_arm[aname] = t_lens
            _save_ckpt(f"bn_txt_{aname}", {
                "input_sha256": input_sha, "records": recs_t, "total_lens": t_lens,
            })

        if split_mode == "dev":
            _checked_live_vram(snap["limit_bytes"], f"{mk}_{task}_bn_dev_adapters")
            torch.save({
                "manifest_sha256": manifest_sha, "model_key": mk, "task": task,
                "reference_layer_1based": ref_layer,
                "reference_signal_key": ref_sig_key,
                "receiver_schedule_sha256": recv_sched_sha,
                "linear_bundles": linear_bundles,
            }, adapter_path)
            adapters_sha = _sha256_file(adapter_path)

        live_final = _checked_live_vram(snap["limit_bytes"], f"{mk}_{task}_bn_{split_mode}")
        peak_vram = max([live_final, *loaded_step_peaks])
        if snap["limit_bytes"] is not None and peak_vram > snap["limit_bytes"]:
            raise RuntimeError(
                f"[{mk}_{task}_bn_{split_mode}] Aggregated peak reserved VRAM ({peak_vram} B) "
                f"exceeded 85% limit ({snap['limit_bytes']} B)"
            )
    finally:
        del model, processor
        gc.collect()
        torch.cuda.empty_cache()

    arm_summaries = {name: _summarize_arm_records(recs, entries_by_id) for name, recs in arm_records.items()}
    if split_mode == "dev":
        doc = {
            "protocol": BOTTLENECK_DEV_SELECTION_PROTOCOL,
            "schema_version": BOTTLENECK_SCHEMA_VERSION,
            "gate_verdict_allowed": False,
            "exp_id": args.exp_id,
            "model_key": mk,
            "task": task,
            "reference_layer_1based": ref_layer,
            "reference_signal_key": ref_sig_key,
            "receiver_schedule_sha256": recv_sched_sha,
            "manifest_sha256": manifest_sha,
            "dev_start_check_sha256": start_check_sha,
            "adapters_sha256": adapters_sha,
            "ridge_probe_sha256": ridge_sha,
            "ridge_alpha": float(ridge_alpha),
            "derangement_seed": der_seed,
            "derangement_map_sha256": der_map_sha,
            "rounding_rule": BOTTLENECK_ROUNDING_RULE,
            "table_format_version": TABLE_FORMAT_VERSION,
            "env_sig": esig,
            "dev_ridge_metrics": raw_ridge_metrics,
            "dev_ridge_metrics_rounded_6dec": rnd_ridge_metrics,
            "arm_summaries_dev": arm_summaries,
            "train_metas": train_metas,
            "eval_batch_size": eval_bs,
            "peak_reserved_bytes": peak_vram,
            "max_step_peak_reserved_bytes": peak_vram,
            "vram_limit_bytes": snap["limit_bytes"],
            "limit_bytes": snap["limit_bytes"],
        }
        _write_json_lf(out_dir / "dev_bottleneck_selection.json", doc)
        return doc

    parent_by_arm = {name: _parent_scores_from_records(recs) for name, recs in arm_records.items()}
    pids = sorted(parent_by_arm["none_text"])
    strata = [parent_by_arm["none_text"][p]["stratum"] for p in pids]
    diffs = _build_bottleneck_diffs(parent_by_arm, pids, diff_pairs=bspec["diff_pairs"])
    boot = stratified_paired_bootstrap_bonferroni(
        diffs, strata, primary_keys=bspec["primary_diff_keys"],
        draws=BOTTLENECK_BOOTSTRAP_DRAWS, seed=BOTTLENECK_BOOTSTRAP_SEED,
        m_bonferroni=BOTTLENECK_BONFERRONI_M,
    )

    donor_parent_by_pid = {
        e["parent_id"]: entries_by_id[donors[e["child_id"]]]["parent_id"] for e in target_entries
    }
    arm_names_sorted = sorted(arm_records)
    csv_fields = ["parent_id", "stratum", "tier", "donor_parent_id", *arm_names_sorted]
    csv_rows = []
    for p in pids:
        row = {
            "parent_id": p,
            "stratum": parent_by_arm["none_text"][p]["stratum"],
            "tier": parent_by_arm["none_text"][p].get("tier") or "",
            "donor_parent_id": donor_parent_by_pid[p],
        }
        for an in arm_names_sorted:
            row[an] = f"{parent_by_arm[an][p]['mean_score']:.12f}"
        csv_rows.append(row)
    csv_name = "eval_parents.csv"
    csv_sha = _write_csv_lf(out_dir / csv_name, csv_fields, csv_rows)

    rec_lookup: dict[str, dict[tuple[str, str], Mapping[str, Any]]] = {
        an: {(r["child_id"], r["feature"]): r for r in recs}
        for an, recs in arm_records.items()
    }
    text_msg_buckets: dict[str, list[dict[str, Any]]] = {
        "structured_ja_2048": [],
        pred_table_arm: [],
        "oracle_numeric_table_to_b": [],
    }
    transmitted_images: list[dict[str, Any]] = []
    for i, e in enumerate(target_entries):
        cid = e["child_id"]
        d_cid = donors[cid]
        sl = slice(i * 16, (i + 1) * 16)
        sja_txt = sja_variants[cid]["text"]
        sja_wire = f"{JA_SENDER_HEADER}{sja_txt}\n" if sja_txt else ""
        pt_txt = pred_tables[cid]
        pt_wire = f"{JA_SENDER_HEADER}{pt_txt}\n"
        ot_txt = oracle_tables[cid]
        ot_wire = f"{JA_SENDER_HEADER}{ot_txt}\n"

        sja_obj = {
            "child_id": cid,
            "text": sja_txt,
            "body_utf8_bytes": len(sja_txt.encode("utf-8")),
            "wire_utf8_bytes": len(sja_wire.encode("utf-8")),
            "body_token_ids": [int(x) for x in tok.encode(sja_txt, add_special_tokens=False)] if sja_txt else [],
            "raw_token_ids": [int(x) for x in raw_gens[cid]["structured_ja"]["token_ids"]],
            "receiver_total_prompt_tokens": [int(x) for x in prompt_lens_by_arm["structured_ja_2048"][sl]],
            "ja_winner_recovery_v6": audit_japanese_text_winner_recovery(sja_txt, e["oracles"]),
        }
        pt_obj = {
            "child_id": cid,
            "text": pt_txt,
            "table_format_version": TABLE_FORMAT_VERSION,
            "rounding_rule": BOTTLENECK_ROUNDING_RULE,
            "body_utf8_bytes": len(pt_txt.encode("utf-8")),
            "wire_utf8_bytes": len(pt_wire.encode("utf-8")),
            "body_token_ids": [int(x) for x in tok.encode(pt_txt, add_special_tokens=False)],
            "receiver_total_prompt_tokens": [int(x) for x in prompt_lens_by_arm[pred_table_arm][sl]],
            "ja_winner_recovery_v6": audit_japanese_text_winner_recovery(pt_txt, e["oracles"]),
        }
        ot_obj = {
            "child_id": cid,
            "text": ot_txt,
            "table_format_version": TABLE_FORMAT_VERSION,
            "rounding_rule": BOTTLENECK_ROUNDING_RULE,
            "body_utf8_bytes": len(ot_txt.encode("utf-8")),
            "wire_utf8_bytes": len(ot_wire.encode("utf-8")),
            "body_token_ids": [int(x) for x in tok.encode(ot_txt, add_special_tokens=False)],
            "receiver_total_prompt_tokens": [int(x) for x in prompt_lens_by_arm["oracle_numeric_table_to_b"][sl]],
            "ja_winner_recovery_v6": audit_japanese_text_winner_recovery(ot_txt, e["oracles"]),
        }
        text_msg_buckets["structured_ja_2048"].append(sja_obj)
        text_msg_buckets[pred_table_arm].append(pt_obj)
        text_msg_buckets["oracle_numeric_table_to_b"].append(ot_obj)

        per_q_dump: dict[str, dict[str, Any]] = {}
        for feat in FEATURES:
            fq: dict[str, Any] = {"gold_quadrant": e["oracles"][feat]["argmax"]}
            for an in arm_names_sorted:
                rr = rec_lookup[an][cid, feat]
                q_entry: dict[str, Any] = {
                    "score": float(rr["score"]),
                    "pred_quadrant": rr.get("pred_quadrant"),
                    "tied": bool(rr.get("tied", False)),
                }
                if an not in (probe_direct_arm, probe_rounded_arm) and rr.get("avg_logit_winners") is not None:
                    q_entry["avg_logit_winners"] = list(rr["avg_logit_winners"])
                for sk in ("shift_preds", "shift_winners", "shift_letters", "shift_letter_winners", "shift_scores", "shift_logits", "shift_top1_valid"):
                    if sk in rr:
                        q_entry[sk] = rr[sk]
                fq[an] = q_entry
            per_q_dump[feat] = fq

        transmitted_images.append({
            "child_id": cid,
            "parent_id": e["parent_id"],
            "stratum": e["stratum"],
            "tier": e.get("tier"),
            "donor_child_id": d_cid,
            "donor_parent_id": entries_by_id[d_cid]["parent_id"],
            "raw_predicted_values": raw_pred_map[cid],
            "rounded_predicted_values": rounded_pred_map[cid],
            "structured_ja_2048": {k: v for k, v in sja_obj.items() if k != "child_id"},
            pred_table_arm: {k: v for k, v in pt_obj.items() if k != "child_id"},
            "oracle_numeric_table_to_b": {k: v for k, v in ot_obj.items() if k != "child_id"},
            "per_question": per_q_dump,
        })

    trans_doc = {
        "schema_version": BOTTLENECK_SCHEMA_VERSION,
        "gate_verdict_allowed": False,
        "exp_id": args.exp_id,
        "model_key": mk,
        "task": task,
        "reference_layer_1based": ref_layer,
        "reference_signal_key": ref_sig_key,
        "table_format_version": TABLE_FORMAT_VERSION,
        "rounding_rule": BOTTLENECK_ROUNDING_RULE,
        "sender_header": JA_SENDER_HEADER,
        "ja_scorer_version": JA_SCORER_VERSION,
        "derangement_seed": der_seed,
        "derangement_map_sha256": der_map_sha,
        "images": transmitted_images,
    }
    trans_name = "transmitted_messages_eval.json"
    trans_sha = _write_json_lf(out_dir / trans_name, trans_doc)

    msg_stats_out: dict[str, Any] = {}
    winner_audits_out: dict[str, Any] = {}
    for an in ("structured_ja_2048", pred_table_arm, "oracle_numeric_table_to_b"):
        ms, wa = _summarize_bottleneck_text_arm(text_msg_buckets[an], prompt_lens_by_arm[an], arm_records[an])
        msg_stats_out[an] = ms
        winner_audits_out[an] = wa

    msg_doc = {
        "protocol": BOTTLENECK_MESSAGE_STATS_PROTOCOL,
        "schema_version": BOTTLENECK_SCHEMA_VERSION,
        "gate_verdict_allowed": False,
        "exp_id": args.exp_id,
        "model_key": mk,
        "task": task,
        "table_format_version": TABLE_FORMAT_VERSION,
        "rounding_rule": BOTTLENECK_ROUNDING_RULE,
        "sender_header": JA_SENDER_HEADER,
        "ja_scorer_version": JA_SCORER_VERSION,
        "message_stats": msg_stats_out,
        "winner_recovery_audits": winner_audits_out,
    }
    msg_name = "message_stats.json"
    msg_sha = _write_json_lf(out_dir / msg_name, msg_doc)

    rnd_diag = _compute_rounding_flip_diagnostics(raw_pred_map, rounded_pred_map, target_entries)
    ot_recs = arm_records["oracle_numeric_table_to_b"]
    ot_err_q = sum(float(r["score"]) < 1.0 for r in ot_recs)
    ot_err_shifts = sum(
        sum(float(sc) < 1.0 for sc in r["shift_scores"])
        for r in ot_recs if isinstance(r.get("shift_scores"), list)
    )
    stage_drop_diag = {
        **rnd_diag,
        "oracle_table_b_error_questions": ot_err_q,
        "oracle_table_b_error_shifts": ot_err_shifts,
        "oracle_table_b_total_shifts": len(ot_recs) * 4,
        "predicted_table_b_matches_probe_winner": _compute_probe_match_stats(
            arm_records[pred_table_arm], raw_pred_map
        ),
        "slot_linear_b_matches_probe_winner": _compute_probe_match_stats(
            arm_records[slot_linear_arm], raw_pred_map
        ),
        "quadrant_and_letter_distributions": _compute_quad_and_letter_distributions(
            arm_records,
            (
                pred_table_arm,
                "oracle_numeric_table_to_b",
                slot_linear_arm,
                "structured_ja_2048",
                "none_text",
                slot_swapped_arm,
                pred_table_swap_arm,
            ),
        ),
    }

    loo_expectation = {
        slot_linear_arm: _compute_loo_donor_expectation(
            arm_records[slot_linear_arm], target_entries
        ),
        pred_table_arm: _compute_loo_donor_expectation(
            arm_records[pred_table_arm], target_entries
        ),
    }

    summary = {
        "schema_version": BOTTLENECK_SCHEMA_VERSION,
        "gate_verdict_allowed": False,
        "exp_id": args.exp_id,
        "model_key": mk,
        "model_sha256": snap["sha256"],
        "repo": spec["repo"],
        "revision": spec["revision"],
        "task": task,
        "reference_layer_1based": ref_layer,
        "reference_signal_key": ref_sig_key,
        "receiver_schedule_sha256": recv_sched_sha,
        **_summary_taint_fields(out_dir, start_ok=start_ok, force_diag=bool(getattr(args, "force_diagnostic", False))),
        "m_bonferroni": BOTTLENECK_BONFERRONI_M,
        "table_format_version": TABLE_FORMAT_VERSION,
        "rounding_rule": BOTTLENECK_ROUNDING_RULE,
        "ja_scorer_version": JA_SCORER_VERSION,
        "derangement_seed": der_seed,
        "derangement_map_sha256": der_map_sha,
        "ridge_alpha": float(ridge_alpha),
        "gen_batch_size": int(gen_bs),
        "manifest_sha256": manifest_sha,
        "prereg_path": prereg_posix,
        "prereg_sha256": prereg_sha,
        "dev_start_check_sha256": start_check_sha,
        "dev_selection_file": "dev_bottleneck_selection.json",
        "dev_selection_sha256": dev_sel_sha,
        "adapters_sha256": adapters_sha,
        "ridge_probe_sha256": ridge_sha,
        "parents_csv": csv_name,
        "parents_csv_sha256": csv_sha,
        "message_stats_file": msg_name,
        "message_stats_sha256": msg_sha,
        "transmitted_messages_file": trans_name,
        "transmitted_messages_sha256": trans_sha,
        "eval_ridge_metrics": raw_ridge_metrics,
        "eval_ridge_metrics_rounded_6dec": rnd_ridge_metrics,
        "arms": arm_summaries,
        "bootstrap": boot,
        "loo_donor_expectation": loo_expectation,
        "stage_drop_diagnostics": stage_drop_diag,
        "eval_batch_size": eval_bs,
        "env_sig": esig,
        "total_vram_bytes": snap["total_vram_bytes"],
        "peak_reserved_bytes": peak_vram,
        "max_step_peak_reserved_bytes": peak_vram,
        "limit_bytes": snap["limit_bytes"],
    }
    _write_json_lf(out_dir / "summary.json", summary)
    return summary


# ---------------------------------------------------------------------------
# PR #6 Receiver-Input Evaluation Harness (--stage receiver-input-eval)
# ---------------------------------------------------------------------------

def rounded_values_to_vec16(rounded_vals: Mapping[str, Mapping[str, float]]) -> list[float]:
    _guard_legacy_pred16_path("rounded_values_to_vec16")
    return [float(rounded_vals[feat][q]) for feat in FEATURES for q in QUADRANTS]


def evaluate_self_embed_table_equivalence(
    model,
    processor,
    sym_ids: Sequence[int],
    slot_token_id: int,
    entries: Sequence[Mapping[str, Any]],
    pred_tables_by_cid: Mapping[str, str],
    *,
    batch_size: int = 4,
    device: str | None = None,
    include_shift_details: bool = True,
    allow_stub_tokenizer: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], list[int], list[int]]:
    """Step 1: compare split input_ids vs placeholder + emb_layer(body_ids) slice injection, and unsplit text."""
    _guard_legacy_pred16_path("evaluate_self_embed_table_equivalence")
    import torch

    eff_device = _infer_device(model) if device is None else device
    cfg = model.config
    emb_layer = model.get_input_embeddings()
    ordered = sorted(entries, key=lambda x: x["child_id"])
    tok = getattr(processor, "tokenizer", processor) if processor is not None else None
    use_real_tok = processor is not None and hasattr(tok, "apply_chat_template") and hasattr(tok, "encode")
    if not use_real_tok and not allow_stub_tokenizer:
        raise ValueError(
            "Tokenizer with apply_chat_template and encode is required for "
            "evaluate_self_embed_table_equivalence (set allow_stub_tokenizer=True only for tiny unit tests)"
        )
    if use_real_tok:
        pad_id = tok.pad_token_id if type(tok.pad_token_id) is int else (tok.eos_token_id or 0)
    else:
        pad_id = 0

    jobs: list[dict[str, Any]] = []
    bpe_identical = 0
    unsplit_total_lens: list[int] = []
    self_embed_total_lens: list[int] = []
    for e in ordered:
        cid = e["child_id"]
        body_text = pred_tables_by_cid[cid]
        for feat in FEATURES:
            for p in range(4):
                qt, _ = build_feature_question(feat, p)
                if use_real_tok:
                    if SLOT_MARKER in JA_SENDER_HEADER or SLOT_MARKER in body_text or SLOT_MARKER in qt:
                        raise ValueError("SLOT_MARKER collided with receiver prompt content")
                    unsplit_content = f"{JA_SENDER_HEADER}{body_text}\n{qt}"
                    if hasattr(processor, "apply_chat_template"):
                        unsplit_rendered = render_chat(
                            processor, [{"role": "user", "content": unsplit_content}], add_generation_prompt=True
                        )
                    else:
                        unsplit_rendered = tok.apply_chat_template(
                            [{"role": "user", "content": unsplit_content}],
                            tokenize=False, add_generation_prompt=True, enable_thinking=False,
                        )
                    unsplit_ids = [int(x) for x in tok.encode(unsplit_rendered, add_special_tokens=False)]
                    split_chat = [{"role": "user", "content": JA_SENDER_HEADER + SLOT_MARKER + "\n" + qt}]
                    split_rendered = tok.apply_chat_template(
                        split_chat, tokenize=False, add_generation_prompt=True, enable_thinking=False
                    )
                    parts = split_rendered.split(SLOT_MARKER)
                    if len(parts) != 2:
                        raise ValueError(f"Expected 1 SLOT_MARKER after chat template, got {len(parts) - 1}")
                    left_ids = [int(x) for x in tok.encode(parts[0], add_special_tokens=False)]
                    right_ids = [int(x) for x in tok.encode(parts[1], add_special_tokens=False)]
                    body_ids = [int(x) for x in tok.encode(body_text, add_special_tokens=False)]
                    split_input_ids = [*left_ids, *body_ids, *right_ids]
                    placeholder_ids = [*left_ids, *([int(slot_token_id)] * len(body_ids)), *right_ids]
                    s0, s1 = len(left_ids), len(left_ids) + len(body_ids)
                    if (
                        placeholder_ids[s0:s1] != [int(slot_token_id)] * len(body_ids)
                        or placeholder_ids.count(int(slot_token_id)) != len(body_ids)
                    ):
                        raise ValueError("Self-embed placeholder span or count mismatch")
                    img_tid = getattr(cfg, "image_token_id", None)
                    vid_tid = getattr(cfg, "video_token_id", None)
                    for bad_tid in (img_tid, vid_tid):
                        if bad_tid is not None and (
                            int(bad_tid) in unsplit_ids
                            or int(bad_tid) in split_input_ids
                            or int(bad_tid) in placeholder_ids
                        ):
                            raise ValueError("Forbidden image/video token inside receiver prompt")
                else:
                    vocab_lim = int(getattr(getattr(cfg, "text_config", cfg), "vocab_size", 64))
                    left_ids = [7, 8]
                    right_ids = [9]
                    body_ids = [15 + (b % max(1, vocab_lim - 25)) for b in body_text.encode("utf-8")[:16]]
                    if not body_ids:
                        body_ids = [15]
                    split_input_ids = [*left_ids, *body_ids, *right_ids]
                    placeholder_ids = [*left_ids, *([int(slot_token_id)] * len(body_ids)), *right_ids]
                    unsplit_ids = list(split_input_ids)
                    s0, s1 = len(left_ids), len(left_ids) + len(body_ids)
                if split_input_ids == unsplit_ids:
                    bpe_identical += 1
                unsplit_total_lens.append(len(unsplit_ids))
                self_embed_total_lens.append(len(placeholder_ids))
                jobs.append({
                    "cid": cid, "feat": feat, "p": p,
                    "unsplit_ids": unsplit_ids, "split_input_ids": split_input_ids,
                    "placeholder_ids": placeholder_ids, "body_ids": body_ids,
                    "s0": s0, "s1": s1,
                })

    per_q_split: dict[tuple[str, str], dict[int, tuple[list[float], bool, float]]] = defaultdict(dict)
    per_q_self: dict[tuple[str, str], dict[int, tuple[list[float], bool, float]]] = defaultdict(dict)
    per_q_unsplit: dict[tuple[str, str], dict[int, tuple[list[float], bool, float]]] = defaultdict(dict)
    max_abs_diff = 0.0
    abs_diff_sum = 0.0
    abs_diff_elems = 0

    for first in range(0, len(jobs), batch_size):
        chunk = jobs[first:first + batch_size]
        inp_split, mask, width = _left_pad_batch([it["split_input_ids"] for it in chunk], pad_id, eff_device)
        inp_ph, mask_ph, width_ph = _left_pad_batch([it["placeholder_ids"] for it in chunk], pad_id, eff_device)
        if width != width_ph or not torch.equal(mask, mask_ph):
            raise RuntimeError("split_input_ids and placeholder_ids batch geometry diverged")
        pos = _make_masked_text_position_ids(model, mask)
        lg_split = forward_last_logits(
            model, input_ids=inp_split, attention_mask=mask, position_ids=pos, mm_token_type_ids=None
        )
        with torch.inference_mode():
            base_emb = emb_layer(inp_ph)
            rows = []
            for b, it in enumerate(chunk):
                off = width - len(it["placeholder_ids"])
                bs0 = off + it["s0"]
                bs1 = off + it["s1"]
                if it["body_ids"]:
                    b_t = torch.tensor([it["body_ids"]], dtype=torch.long, device=eff_device)
                    b_emb = emb_layer(b_t)
                    rows.append(torch.cat([base_emb[b:b + 1, :bs0, :], b_emb, base_emb[b:b + 1, bs1:, :]], dim=1))
                else:
                    rows.append(base_emb[b:b + 1])
            full_emb = torch.cat(rows, dim=0)
        lg_self = forward_last_logits(
            model, inputs_embeds=full_emb, attention_mask=mask, position_ids=pos, mm_token_type_ids=None
        )
        diff = (lg_split - lg_self).abs()
        max_abs_diff = max(max_abs_diff, float(diff.max().item()))
        abs_diff_sum += float(diff.sum().item())
        abs_diff_elems += int(diff.numel())

        inp_un, mask_un, _ = _left_pad_batch([it["unsplit_ids"] for it in chunk], pad_id, eff_device)
        pos_un = _make_masked_text_position_ids(model, mask_un)
        lg_un = forward_last_logits(
            model, input_ids=inp_un, attention_mask=mask_un, position_ids=pos_un, mm_token_type_ids=None
        )

        for b, it in enumerate(chunk):
            key = (it["cid"], it["feat"])
            per_q_split[key][it["p"]] = _logits_stats(lg_split[b], sym_ids)
            per_q_self[key][it["p"]] = _logits_stats(lg_self[b], sym_ids)
            per_q_unsplit[key][it["p"]] = _logits_stats(lg_un[b], sym_ids)

    def _pack_records(store):
        recs: list[dict[str, Any]] = []
        for e in ordered:
            cid = e["child_id"]
            for feat in FEATURES:
                gold = e["oracles"][feat]["argmax"]
                shifts = [store[cid, feat][p] for p in range(4)]
                deb = score_cyclic_shifts(
                    [s[0] for s in shifts], gold, shift_top1_valid=[s[1] for s in shifts],
                    include_shift_details=include_shift_details,
                )
                recs.append({
                    "child_id": cid, "parent_id": e["parent_id"], "stratum": e["stratum"],
                    "tier": e.get("tier"), "feature": feat, "gold_quadrant": gold,
                    "full_vocab_top1_is_valid": all(s[1] for s in shifts),
                    "full_vocab_valid_mass": sum(s[2] for s in shifts) / 4.0,
                    **deb,
                })
        return recs

    split_records = _pack_records(per_q_split)
    self_records = _pack_records(per_q_self)
    unsplit_records = _pack_records(per_q_unsplit)

    total_q = len(self_records)
    total_shifts = total_q * 4
    shift_agree = 0
    q_agree = 0
    unsplit_q_agree = 0
    for rs, rb, ru in zip(split_records, self_records, unsplit_records):
        if rs["avg_logit_winners"] == rb["avg_logit_winners"]:
            q_agree += 1
        if ru["avg_logit_winners"] == rb["avg_logit_winners"]:
            unsplit_q_agree += 1
        if include_shift_details:
            for si in range(4):
                if rs["shift_winners"][si] == rb["shift_winners"][si]:
                    shift_agree += 1
        else:
            raise ValueError("evaluate_self_embed_table_equivalence requires include_shift_details=True")

    report = {
        "total_images": len(ordered),
        "total_questions": total_q,
        "total_shifts": total_shifts,
        "bpe_token_identical_shifts": int(bpe_identical),
        "bpe_token_identical_rate": bpe_identical / max(1, total_shifts),
        "split_ids_vs_self_embeds_max_abs_logit_diff": float(max_abs_diff),
        "split_ids_vs_self_embeds_mean_abs_logit_diff": (abs_diff_sum / max(1, abs_diff_elems)),
        "shift_level_answer_agreement_count": int(shift_agree),
        "shift_level_answer_agreement_rate": shift_agree / max(1, total_shifts),
        "question_level_debiased_answer_agreement_count": int(q_agree),
        "question_level_debiased_answer_agreement_rate": q_agree / max(1, total_q),
        "unsplit_vs_self_embeds_question_agreement_count": int(unsplit_q_agree),
        "unsplit_vs_self_embeds_question_agreement_rate": unsplit_q_agree / max(1, total_q),
        "split_input_ids_accuracy": sum(float(r["score"]) for r in split_records) / max(1, total_q),
        "self_inputs_embeds_accuracy": sum(float(r["score"]) for r in self_records) / max(1, total_q),
        "unsplit_pred16_text_accuracy": sum(float(r["score"]) for r in unsplit_records) / max(1, total_q),
        "scope_note": (
            "This check verifies only that injecting B's own token embeddings into the split template "
            "reproduces the split token-ID forward pass (and checks BPE identity against unsplit text); "
            "it does not judge 16-vector compression or continuous slot representation capacity."
        ),
    }
    return split_records, self_records, unsplit_records, report, unsplit_total_lens, self_embed_total_lens


def _validate_step1_equivalence_report(
    report: Mapping[str, Any],
    *,
    expected_n_images: int,
    label: str,
) -> dict[str, Any]:
    if not isinstance(report, Mapping):
        raise ValueError(f"{label} must be an object")
    if type(expected_n_images) is not int or expected_n_images < 1:
        raise ValueError(f"{label} invalid expected_n_images: {expected_n_images!r}")
    total_images = report.get("total_images")
    total_q = report.get("total_questions")
    total_shifts = report.get("total_shifts")
    exp_q = expected_n_images * len(FEATURES)
    exp_s = exp_q * 4
    if type(total_images) is not int or total_images != expected_n_images:
        raise ValueError(f"{label}.total_images mismatch: {total_images!r} vs {expected_n_images!r}")
    if type(total_q) is not int or total_q != exp_q:
        raise ValueError(f"{label}.total_questions mismatch: {total_q!r} vs {exp_q!r}")
    if type(total_shifts) is not int or total_shifts != exp_s:
        raise ValueError(f"{label}.total_shifts mismatch: {total_shifts!r} vs {exp_s!r}")

    def _chk_rate(count_key: str, rate_key: str, denom: int) -> tuple[int, float]:
        cnt = report.get(count_key)
        if type(cnt) is not int or not (0 <= cnt <= denom):
            raise ValueError(f"{label}.{count_key} must be int in [0, {denom}], got {cnt!r}")
        rt = report.get(rate_key)
        if isinstance(rt, bool) or not isinstance(rt, (int, float)) or not math.isfinite(float(rt)):
            raise ValueError(f"{label}.{rate_key} must be a finite float in [0.0, 1.0], got {rt!r}")
        rt_f = float(rt)
        if not (0.0 <= rt_f <= 1.0):
            raise ValueError(f"{label}.{rate_key} out of [0.0, 1.0]: {rt_f!r}")
        exp_rt = cnt / denom
        if not math.isclose(rt_f, exp_rt, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(f"{label}.{rate_key} mismatch: {rt_f!r} vs {exp_rt!r}")
        return cnt, rt_f

    bpe_cnt, bpe_rt = _chk_rate("bpe_token_identical_shifts", "bpe_token_identical_rate", exp_s)
    sh_cnt, sh_rt = _chk_rate("shift_level_answer_agreement_count", "shift_level_answer_agreement_rate", exp_s)
    q_cnt, q_rt = _chk_rate(
        "question_level_debiased_answer_agreement_count",
        "question_level_debiased_answer_agreement_rate",
        exp_q,
    )
    un_cnt, un_rt = _chk_rate(
        "unsplit_vs_self_embeds_question_agreement_count",
        "unsplit_vs_self_embeds_question_agreement_rate",
        exp_q,
    )

    max_diff = report.get("split_ids_vs_self_embeds_max_abs_logit_diff")
    mean_diff = report.get("split_ids_vs_self_embeds_mean_abs_logit_diff")
    for dk, dv in (
        ("split_ids_vs_self_embeds_max_abs_logit_diff", max_diff),
        ("split_ids_vs_self_embeds_mean_abs_logit_diff", mean_diff),
    ):
        if isinstance(dv, bool) or not isinstance(dv, (int, float)) or not math.isfinite(float(dv)):
            raise ValueError(f"{label}.{dk} must be a finite number, got {dv!r}")
    max_diff_f, mean_diff_f = float(max_diff), float(mean_diff)
    if not (0.0 <= mean_diff_f <= max_diff_f):
        raise ValueError(f"{label} invalid logit diff bounds: mean={mean_diff_f!r}, max={max_diff_f!r}")

    accs: dict[str, float] = {}
    for ak in ("split_input_ids_accuracy", "self_inputs_embeds_accuracy", "unsplit_pred16_text_accuracy"):
        av = report.get(ak)
        if isinstance(av, bool) or not isinstance(av, (int, float)) or not math.isfinite(float(av)):
            raise ValueError(f"{label}.{ak} must be a finite number in [0.0, 1.0], got {av!r}")
        av_f = float(av)
        if not (0.0 <= av_f <= 1.0):
            raise ValueError(f"{label}.{ak} out of [0.0, 1.0]: {av_f!r}")
        accs[ak] = av_f

    return {
        "total_images": total_images,
        "total_questions": total_q,
        "total_shifts": total_shifts,
        "bpe_token_identical_shifts": bpe_cnt,
        "bpe_token_identical_rate": bpe_rt,
        "shift_level_answer_agreement_count": sh_cnt,
        "shift_level_answer_agreement_rate": sh_rt,
        "question_level_debiased_answer_agreement_count": q_cnt,
        "question_level_debiased_answer_agreement_rate": q_rt,
        "unsplit_vs_self_embeds_question_agreement_count": un_cnt,
        "unsplit_vs_self_embeds_question_agreement_rate": un_rt,
        "split_ids_vs_self_embeds_max_abs_logit_diff": max_diff_f,
        "split_ids_vs_self_embeds_mean_abs_logit_diff": mean_diff_f,
        **accs,
    }


def compute_train_oof_rounded_pred16(
    train_sig_map: Mapping[str, Any],
    train_entries: Sequence[Mapping[str, Any]],
    *,
    ridge_alpha: float = 1.0,
    signal_key: str = "decoder_layer12_4x4",
    manifest_sha256: str = "",
    n_folds: int = 8,
) -> tuple[dict[str, list[float]], dict[str, Any]]:
    """Deterministic stratified parent-disjoint OOF ridge predictions on train only -> 6-dec rounded vec16."""
    _guard_legacy_pred16_path("compute_train_oof_rounded_pred16")
    ordered = sorted(train_entries, key=lambda x: x["child_id"])
    if len(ordered) < 3:
        raise ValueError(f"Need at least 3 train entries for OOF ridge predictions, got {len(ordered)}")
    by_stratum_parent: dict[str, dict[str, list[Mapping[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for e in ordered:
        by_stratum_parent[str(e["stratum"])][str(e["parent_id"])].append(e)
    n_parents = sum(len(pm) for pm in by_stratum_parent.values())
    if n_parents < 3:
        raise ValueError(f"Need at least 3 distinct train parents for OOF ridge predictions, got {n_parents}")
    eff_folds = int(n_folds) if n_parents >= int(n_folds) else n_parents
    parent_to_fold: dict[str, int] = {}
    cursor = 0
    for st in sorted(by_stratum_parent):
        for pid in sorted(by_stratum_parent[st]):
            parent_to_fold[pid] = cursor % eff_folds
            cursor += 1
    fold_of = {e["child_id"]: parent_to_fold[str(e["parent_id"])] for e in ordered}

    oof_raw: dict[str, dict[str, dict[str, float]]] = {}
    oof_rnd: dict[str, dict[str, dict[str, float]]] = {}
    oof_vec16: dict[str, list[float]] = {}
    for k in range(eff_folds):
        tr_fold = [e for e in ordered if fold_of[e["child_id"]] != k]
        va_fold = [e for e in ordered if fold_of[e["child_id"]] == k]
        if not va_fold or len(tr_fold) < 2:
            raise RuntimeError(f"Invalid OOF fold {k}: train={len(tr_fold)}, val={len(va_fold)}")
        if {e["parent_id"] for e in tr_fold} & {e["parent_id"] for e in va_fold}:
            raise RuntimeError(f"Parent leakage detected inside OOF fold {k}")
        pred_k = fit_train_ridge_predictor(
            {e["child_id"]: train_sig_map[e["child_id"]] for e in tr_fold},
            tr_fold,
            ridge_alpha=ridge_alpha,
            signal_key=signal_key,
            manifest_sha256=manifest_sha256,
        )
        raw_va = predict_ridge_values(pred_k, {e["child_id"]: train_sig_map[e["child_id"]] for e in va_fold})
        for e in va_fold:
            cid = e["child_id"]
            _, r_vals = build_numeric_table_text_from_values(raw_va[cid])
            oof_raw[cid] = raw_va[cid]
            oof_rnd[cid] = r_vals
            oof_vec16[cid] = rounded_values_to_vec16(r_vals)

    _, oof_raw_m = _summarize_ridge_records_and_metrics(oof_raw, ordered)
    _, oof_rnd_m = _summarize_ridge_records_and_metrics(oof_rnd, ordered)
    return oof_vec16, {
        "n_train": len(ordered),
        "n_parents": n_parents,
        "n_folds": eff_folds,
        "loo_fallback": bool(n_parents < int(n_folds)),
        "ridge_alpha": float(ridge_alpha),
        "signal_key": str(signal_key),
        "oof_raw_metrics": oof_raw_m,
        "oof_rounded_6dec_metrics": oof_rnd_m,
    }


def _build_pred16_slot_mapper(arch: str, out_dim: int, emb_rms: float, device: str):
    _guard_legacy_pred16_path("_build_pred16_slot_mapper")
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    if arch == "linear16":
        class _Linear16SlotMapper(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.proj = nn.Linear(16, 16 * out_dim, bias=True)
                nn.init.normal_(self.proj.weight, mean=0.0, std=emb_rms / math.sqrt(16.0))
                nn.init.zeros_(self.proj.bias)

            def forward(self, z):
                return self.proj(z).view(z.shape[0], 16, out_dim)

        return _Linear16SlotMapper().to(device=device, dtype=torch.float32)

    if arch == "mlp16_rms":
        class _MLP16RMSSlotMapper(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.fc1 = nn.Linear(16, 128, bias=True)
                self.fc2 = nn.Linear(128, 16 * out_dim, bias=True)
                self.slot_scale = nn.Parameter(torch.full((1, 16, 1), float(emb_rms), dtype=torch.float32))
                nn.init.normal_(self.fc1.weight, mean=0.0, std=1.0 / math.sqrt(16.0))
                nn.init.zeros_(self.fc1.bias)
                nn.init.normal_(self.fc2.weight, mean=0.0, std=1.0 / math.sqrt(128.0))
                nn.init.zeros_(self.fc2.bias)

            def forward(self, z):
                h = F.gelu(self.fc1(z))
                h = self.fc2(h).view(z.shape[0], 16, out_dim)
                rms = torch.sqrt(h.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
                return (h / rms) * self.slot_scale

        return _MLP16RMSSlotMapper().to(device=device, dtype=torch.float32)

    raise ValueError(f"Unsupported continuous slot mapper arch: {arch!r}")


def train_pred16_continuous_slot_mapper(
    model,
    processor,
    sym_ids: Sequence[int],
    slot_token_id: int,
    arch: str,
    train_entries: Sequence[Mapping[str, Any]],
    dev_entries: Sequence[Mapping[str, Any]],
    train_vec16_map: Mapping[str, Sequence[float]],
    dev_vec16_map: Mapping[str, Sequence[float]],
    *,
    prefix_text: str = JA_SENDER_HEADER,
    suffix_text: str = "\n",
    lr: float = 2e-3,
    weight_decay: float = 1e-2,
    micro_batch: int = 8,
    eff_batch: int = 32,
    max_epochs: int = 30,
    patience: int = 6,
    seed: int = TRAIN_SEED,
    device: str | None = None,
    allow_stub_tokenizer: bool = False,
) -> tuple[tuple[Any, Any, Any, str], dict[str, Any]]:
    """Train continuous 16-dim -> [16, D] slot mapper across all 4 cyclic shifts with AdamW + cosine LR."""
    _guard_legacy_pred16_path("train_pred16_continuous_slot_mapper")
    import torch
    import torch.nn.functional as F

    if arch not in ("linear16", "mlp16_rms"):
        raise ValueError(f"Unsupported arch: {arch!r}")
    tok = getattr(processor, "tokenizer", processor) if processor is not None else None
    use_real_tok = processor is not None and hasattr(tok, "apply_chat_template") and hasattr(tok, "encode")
    if not use_real_tok and not allow_stub_tokenizer:
        raise ValueError(
            "Tokenizer with apply_chat_template and encode is required for "
            "train_pred16_continuous_slot_mapper (set allow_stub_tokenizer=True only for tiny unit tests)"
        )
    eff_device = _infer_device(model) if device is None else device
    torch.manual_seed(seed)
    cfg = model.config
    out_dim = int(cfg.text_config.hidden_size)
    emb_layer = model.get_input_embeddings()
    model_dtype = next(model.parameters()).dtype
    emb_rms = get_scaled_emb_rms(model)
    emb_scale = get_embed_scale(model)
    sym_t = torch.tensor(list(sym_ids), dtype=torch.long, device=eff_device)

    all_tr = torch.tensor(
        [[float(v) for v in train_vec16_map[e["child_id"]]] for e in train_entries],
        dtype=torch.float32,
    )
    if all_tr.ndim != 2 or int(all_tr.shape[1]) != 16 or not bool(torch.isfinite(all_tr).all().item()):
        raise ValueError(f"Invalid train_vec16_map tensor shape/values: {tuple(all_tr.shape)}")
    mu = all_tr.mean(dim=0)
    sd = all_tr.std(dim=0)
    sd = torch.where(sd < 1e-6, torch.ones_like(sd), sd)
    mu_d = mu.to(device=eff_device, dtype=torch.float32)
    sd_d = sd.to(device=eff_device, dtype=torch.float32)

    mapper = _build_pred16_slot_mapper(arch, out_dim, emb_rms, eff_device)
    opt = torch.optim.AdamW(mapper.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, max_epochs), eta_min=lr * 0.1)

    q_cache: dict[tuple[str, int], list[int]] = {}
    slot_start = slot_end = None
    tok = getattr(processor, "tokenizer", processor) if processor is not None else None
    use_real_tok = processor is not None and hasattr(tok, "apply_chat_template") and hasattr(tok, "encode")
    if use_real_tok:
        pad_id = tok.pad_token_id if type(tok.pad_token_id) is int else (tok.eos_token_id or 0)
        for feat in FEATURES:
            for shift in range(4):
                qt, _ = build_feature_question(feat, shift)
                ids, s0, s1 = _build_slot_receiver_ids(
                    tok, cfg, slot_token_id, 16, qt,
                    prefix_text=prefix_text, suffix_text=suffix_text,
                )
                if slot_start is None:
                    slot_start, slot_end = s0, s1
                elif (s0, s1) != (slot_start, slot_end):
                    raise ValueError("Inconsistent slot span across continuous mapper prompts")
                q_cache[feat, shift] = ids
    else:
        pad_id = 0
        slot_start, slot_end = 2, 18
        for feat in FEATURES:
            for shift in range(4):
                q_cache[feat, shift] = [7, 8, *([slot_token_id] * 16), 9]

    def _loss_on_items(items, *, use_grad: bool):
        id_lists = [q_cache[f, p] for _, f, p in items]
        inp, mask, width = _left_pad_batch(id_lists, pad_id, eff_device)
        labels = []
        raw_rows = []
        src_map = train_vec16_map if use_grad else dev_vec16_map
        for e, feat, shift in items:
            gold = e["oracles"][feat]["argmax"]
            _, sym_map = build_feature_question(feat, shift)
            labels.append(next(i for i, sym in enumerate(SYMBOLS) if sym_map[sym] == gold))
            raw_rows.append([float(v) for v in src_map[e["child_id"]]])
        raw_t = torch.tensor(raw_rows, dtype=torch.float32, device=eff_device)
        z = (raw_t - mu_d) / sd_d
        mapped = mapper(z).to(dtype=model_dtype)
        with torch.no_grad():
            base_emb = emb_layer(inp)
        rows = []
        for b, ids in enumerate(id_lists):
            off = width - len(ids)
            s0 = off + slot_start
            s1 = off + slot_end
            rows.append(torch.cat([base_emb[b:b + 1, :s0, :], mapped[b:b + 1], base_emb[b:b + 1, s1:, :]], dim=1))
        full_emb = torch.cat(rows, dim=0)
        pos = _make_masked_text_position_ids(model, mask)
        logits_full = forward_last_logits(
            model, inputs_embeds=full_emb, attention_mask=mask, position_ids=pos,
            mm_token_type_ids=None, use_grad=use_grad,
        )
        y = torch.tensor(labels, dtype=torch.long, device=eff_device)
        return F.cross_entropy(logits_full[:, sym_t], y)

    dev_items = [(e, feat, shift) for e in dev_entries for feat in FEATURES for shift in range(4)]
    base_tr_items = [(e, feat, shift) for e in train_entries for feat in FEATURES for shift in range(4)]
    best_dev_loss = float("inf")
    best_epoch = 0
    train_loss_at_best = float("inf")
    final_train_loss = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in mapper.state_dict().items()}
    bad_epochs = 0
    history: list[dict[str, Any]] = []
    accum_steps = max(1, int(eff_batch) // max(1, int(micro_batch)))
    gen = torch.Generator().manual_seed(seed)

    for epoch in range(1, max_epochs + 1):
        perm = torch.randperm(len(base_tr_items), generator=gen).tolist()
        tr_items = [base_tr_items[i] for i in perm]
        mapper.train()
        opt.zero_grad(set_to_none=True)
        epoch_loss = 0.0
        n_batches = 0
        for step_idx, start in enumerate(range(0, len(tr_items), micro_batch)):
            chunk = tr_items[start:start + micro_batch]
            loss = _loss_on_items(chunk, use_grad=True) / accum_steps
            loss.backward()
            epoch_loss += float(loss.item()) * accum_steps
            n_batches += 1
            if (step_idx + 1) % accum_steps == 0 or (start + micro_batch) >= len(tr_items):
                torch.nn.utils.clip_grad_norm_(mapper.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
        cur_lr = float(opt.param_groups[0]["lr"])
        sched.step()
        mapper.eval()
        dev_loss_sum = 0.0
        dev_n = 0
        with torch.inference_mode():
            for start in range(0, len(dev_items), micro_batch):
                chunk = dev_items[start:start + micro_batch]
                lval = float(_loss_on_items(chunk, use_grad=False).item())
                dev_loss_sum += lval * len(chunk)
                dev_n += len(chunk)
        dev_loss = dev_loss_sum / max(1, dev_n)
        tr_loss = epoch_loss / max(1, n_batches)
        final_train_loss = tr_loss
        history.append({
            "epoch": epoch,
            "lr": round(cur_lr, 8),
            "train_loss": round(tr_loss, 6),
            "dev_loss": round(dev_loss, 6),
        })
        if dev_loss < best_dev_loss:
            best_dev_loss = dev_loss
            best_epoch = epoch
            train_loss_at_best = tr_loss
            best_state = {k: v.detach().cpu().clone() for k, v in mapper.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    mapper.load_state_dict({k: v.to(eff_device) for k, v in best_state.items()})
    mapper.eval()
    slot_scale_stats = None
    if arch == "mlp16_rms":
        ss = mapper.slot_scale.detach().float().view(-1)
        slot_scale_stats = {
            "min": float(ss.min().item()),
            "max": float(ss.max().item()),
            "mean": float(ss.mean().item()),
            "std": float(ss.std(unbiased=False).item()),
            "init_emb_rms": float(emb_rms),
        }
    return (mapper, mu_d, sd_d, arch), {
        "arch": arch,
        "in_dim": 16,
        "n_slots": 16,
        "out_dim": out_dim,
        "params": int(sum(p.numel() for p in mapper.parameters())),
        "prefix_text": prefix_text,
        "suffix_text": suffix_text,
        "lr": float(lr),
        "weight_decay": float(weight_decay),
        "micro_batch": int(micro_batch),
        "eff_batch": int(eff_batch),
        "max_epochs": int(max_epochs),
        "patience": int(patience),
        "seed": int(seed),
        "epochs_run": len(history),
        "best_epoch": int(best_epoch),
        "best_dev_loss": round(float(best_dev_loss), 6),
        "train_loss_at_best_epoch": round(float(train_loss_at_best), 6),
        "final_train_loss": round(float(final_train_loss), 6),
        "history": history,
        "scalar_embed_scale": round(float(emb_scale), 6),
        "scaled_emb_rms": round(float(emb_rms), 6),
        "slot_scale_stats": slot_scale_stats,
        "logits_via_model_softcapping": True,
    }


def _apply_continuous_mapper_map(
    bundle: tuple[Any, Any, Any, str],
    vec16_map: Mapping[str, Sequence[float]],
    *,
    device: str | None = None,
    out_dtype=None,
) -> dict[str, Any]:
    import torch

    mapper, mu_d, sd_d, _ = bundle
    eff_device = _infer_device(mapper) if device is None else device
    if out_dtype is None:
        out_dtype = torch.bfloat16
    out: dict[str, Any] = {}
    with torch.inference_mode():
        for cid, vec in vec16_map.items():
            raw_t = torch.tensor([[float(v) for v in vec]], dtype=torch.float32, device=eff_device)
            z = (raw_t - mu_d.to(eff_device)) / sd_d.to(eff_device)
            out[cid] = mapper(z)[0].to(dtype=out_dtype).detach().cpu()
    return out


def _serialize_continuous_bundle(
    bundle: tuple[Any, Any, Any, str],
    out_dim: int,
    *,
    receiver_schedule_sha256: str | None = None,
) -> dict[str, Any]:
    mapper, mu_d, sd_d, arch = bundle
    out: dict[str, Any] = {
        "arch": str(arch),
        "in_dim": 16,
        "n_slots": 16,
        "out_dim": int(out_dim),
        "state_dict": {k: v.detach().cpu().clone() for k, v in mapper.state_dict().items()},
        "mu": mu_d.detach().cpu().clone(),
        "sd": sd_d.detach().cpu().clone(),
    }
    if receiver_schedule_sha256 is not None:
        out["receiver_schedule_sha256"] = str(receiver_schedule_sha256)
    return out


def _deserialize_continuous_bundle(saved: Mapping[str, Any], device: str = "cuda"):
    import torch

    arch = str(saved["arch"])
    out_dim = int(saved["out_dim"])
    mapper = _build_pred16_slot_mapper(arch, out_dim, 1.0, device)
    mapper.load_state_dict({k: v.to(device=device, dtype=torch.float32) for k, v in saved["state_dict"].items()})
    mapper.eval()
    return (
        mapper,
        saved["mu"].to(device=device, dtype=torch.float32),
        saved["sd"].to(device=device, dtype=torch.float32),
        arch,
    )


def _select_best_continuous_arm(
    arm_summaries_dev: Mapping[str, Mapping[str, Any]],
    mapper_train_metas: Mapping[str, Mapping[str, Any]],
) -> tuple[str, str]:
    candidates = ("pred16_linear_slots_to_b", "pred16_mlp_slots_to_b")
    arch_of = {
        "pred16_linear_slots_to_b": "linear16",
        "pred16_mlp_slots_to_b": "mlp16_rms",
    }
    swap_of = {
        "pred16_linear_slots_to_b": "pred16_linear_slots_swapped",
        "pred16_mlp_slots_to_b": "pred16_mlp_slots_swapped",
    }
    best = max(
        candidates,
        key=lambda an: (
            float(arm_summaries_dev[an]["accuracy"]),
            -float(mapper_train_metas[arch_of[an]]["best_dev_loss"]),
            -candidates.index(an),
        ),
    )
    return best, swap_of[best]


def _check_receiver_input_eval_prereqs(
    *,
    out_dir: Path,
    exp_out_model_dir: Path,
    mapper_path: Path,
    ridge_path: Path,
    manifest_sha: str,
    model_key: str,
    task: str,
    prereg_path_arg: str | Path | None,
    derangement_seed: int,
    derangement_map_sha256: str,
    ridge_alpha: float | None = None,
    eval_batch_size: int | None = None,
    exp_id: str | None = None,
    force_diagnostic: bool = False,
    models_json_path: Path | None = None,
    rspec: Mapping[str, Any] | None = None,
    require_extract_summary: bool = False,
    expected_dev_n_images: int | None = None,
) -> dict[str, Any]:
    import torch

    if rspec is None:
        catalog = load_models_catalog(models_json_path)
        if model_key not in catalog:
            raise ValueError(f"Unknown model_key {model_key!r}; expected one of {sorted(catalog)}")
        rspec = _receiver_input_arm_spec_for_spec(catalog[model_key], model_key)

    eff_exp_id = exp_id if exp_id is not None else exp_out_model_dir.parent.name
    start_check_path = exp_out_model_dir / "dev_start_check.json"
    if not start_check_path.is_file():
        raise RuntimeError(
            f"Task ({model_key}, {task}) missing dev_start_check.json at {start_check_path}. "
            "dev_start_check.json is required for v5_eval even with --force-diagnostic."
        )
    if not prereg_path_arg or not Path(prereg_path_arg).is_file():
        raise ValueError("--prereg-path pointing to a frozen preregistration markdown is required for v5_eval")
    prereg_path = Path(prereg_path_arg)
    prereg_raw = prereg_path.read_bytes()
    if b"\r" in prereg_raw:
        raise ValueError(f"CR byte found in preregistration markdown: {prereg_path}")
    prereg_text = prereg_raw.decode("utf-8")
    prereg_posix = prereg_path.as_posix()
    prereg_sha = _sha256_bytes(prereg_raw)

    sc_doc, start_check_sha = _read_json_no_cr(start_check_path, label=str(start_check_path))
    start_ok = _validate_start_check_doc(
        sc_doc,
        sc_sha=start_check_sha,
        exp_id=eff_exp_id,
        model_key=model_key,
        manifest_sha=manifest_sha,
        task=task,
        prereg_text=prereg_text,
        require_adopted_true=not force_diagnostic,
    )

    dev_sel_path = out_dir / "dev_receiver_input_selection.json"
    if not dev_sel_path.is_file():
        raise FileNotFoundError(f"Missing dev_receiver_input_selection.json required for v5_eval: {dev_sel_path}")
    dev_sel, dev_sel_sha = _read_json_no_cr(dev_sel_path, label=str(dev_sel_path))
    if (
        dev_sel.get("protocol") != RECEIVER_INPUT_DEV_SELECTION_PROTOCOL
        or dev_sel.get("schema_version") != RECEIVER_INPUT_SCHEMA_VERSION
        or dev_sel.get("gate_verdict_allowed") is not False
        or dev_sel.get("exp_id") != eff_exp_id
        or dev_sel.get("manifest_sha256") != manifest_sha
        or dev_sel.get("model_key") != model_key
        or dev_sel.get("task") != task
        or dev_sel.get("reference_layer_1based") != rspec["reference_layer_1based"]
        or dev_sel.get("reference_signal_key") != rspec["reference_signal_key"]
    ):
        raise ValueError("dev_receiver_input_selection.json metadata mismatch")
    if dev_sel_sha not in prereg_text:
        raise ValueError("dev_receiver_input_selection.json SHA-256 missing from preregistration markdown")

    s1 = dev_sel.get("step1_self_embed_equivalence")
    if not isinstance(s1, Mapping):
        raise ValueError("dev_receiver_input_selection.json missing step1_self_embed_equivalence")
    exp_s1_n = expected_dev_n_images if expected_dev_n_images is not None else s1.get("total_images")
    if type(exp_s1_n) is not int or exp_s1_n < 1:
        raise ValueError(f"dev_receiver_input_selection.step1_self_embed_equivalence invalid total_images: {exp_s1_n!r}")
    s1_val = _validate_step1_equivalence_report(
        s1, expected_n_images=exp_s1_n, label="dev_receiver_input_selection.step1_self_embed_equivalence"
    )
    dev_arms_sel = dev_sel.get("arm_summaries_dev")
    if not isinstance(dev_arms_sel, Mapping):
        raise ValueError("dev_receiver_input_selection.json missing arm_summaries_dev")
    for s1_acc_key, arm_key in (
        ("self_inputs_embeds_accuracy", "pred16_self_embeds_to_b"),
        ("unsplit_pred16_text_accuracy", "pred16_text_to_b"),
    ):
        arm_obj = dev_arms_sel.get(arm_key)
        if not isinstance(arm_obj, Mapping) or "accuracy" not in arm_obj:
            raise ValueError(f"dev_receiver_input_selection.json missing arm_summaries_dev[{arm_key!r}].accuracy")
        _assert_nested_close(
            s1_val[s1_acc_key], arm_obj["accuracy"], f"dev_receiver_input_selection.step1_self_embed_equivalence.{s1_acc_key}"
        )
    s1_sh = s1_val["shift_level_answer_agreement_rate"]
    s1_q = s1_val["question_level_debiased_answer_agreement_rate"]
    if s1_sh < RECEIVER_INPUT_STEP1_MIN_AGREEMENT or s1_q < RECEIVER_INPUT_STEP1_MIN_AGREEMENT:
        raise RuntimeError(
            f"Step 1 dev self-embed equivalence gate failed: shift={s1_sh!r}, question={s1_q!r} "
            f"(required >= {RECEIVER_INPUT_STEP1_MIN_AGREEMENT})"
        )

    if not mapper_path.is_file():
        raise FileNotFoundError(f"Missing frozen continuous mapper cache: {mapper_path}")
    mappers_sha = _sha256_file(mapper_path)
    if mappers_sha != dev_sel.get("continuous_mappers_sha256"):
        raise ValueError(
            f"Frozen continuous mapper SHA-256 mismatch: got {mappers_sha}, expected {dev_sel.get('continuous_mappers_sha256')}"
        )
    if mappers_sha not in prereg_text:
        raise ValueError("Frozen continuous mapper SHA-256 missing from preregistration markdown")
    saved_mappers = torch.load(mapper_path, map_location="cpu", weights_only=True)
    for field, exp_val in (
        ("manifest_sha256", manifest_sha),
        ("model_key", model_key),
        ("task", task),
        ("prefix_text", JA_SENDER_HEADER),
        ("suffix_text", "\n"),
    ):
        if saved_mappers.get(field) != exp_val:
            raise ValueError(f"Frozen continuous mapper cache {field} mismatch")
    ds_sched = dev_sel.get("receiver_schedule_sha256")
    sm_sched = saved_mappers.get("receiver_schedule_sha256")
    if not isinstance(ds_sched, str) or not ds_sched or sm_sched != ds_sched:
        raise ValueError(
            f"receiver_schedule_sha256 missing or mismatch between dev_receiver_input_selection.json ({ds_sched!r}) "
            f"and continuous mapper cache ({sm_sched!r})"
        )
    bundles = saved_mappers.get("bundles")
    if not isinstance(bundles, Mapping) or set(bundles.keys()) != {"linear16", "mlp16_rms"}:
        raise ValueError("Frozen continuous mapper cache must contain exactly linear16 and mlp16_rms bundles")

    if not ridge_path.is_file():
        raise FileNotFoundError(f"Missing frozen ridge probe cache: {ridge_path}")
    ridge_sha = _sha256_file(ridge_path)
    if ridge_sha != dev_sel.get("ridge_probe_sha256"):
        raise ValueError(
            f"Frozen ridge probe SHA-256 mismatch: got {ridge_sha}, expected {dev_sel.get('ridge_probe_sha256')}"
        )
    if ridge_sha not in prereg_text:
        raise ValueError("Frozen ridge probe SHA-256 missing from preregistration markdown")
    if saved_mappers.get("ridge_probe_sha256") != ridge_sha:
        raise ValueError(
            f"Frozen continuous mapper ridge_probe_sha256 mismatch: "
            f"{saved_mappers.get('ridge_probe_sha256')!r} vs {ridge_sha!r}"
        )
    ds_oof = dev_sel.get("train_oof_pred16_sha256")
    sm_oof = saved_mappers.get("train_oof_pred16_sha256")
    if not isinstance(ds_oof, str) or not ds_oof or sm_oof != ds_oof:
        raise ValueError(
            f"train_oof_pred16_sha256 missing or mismatch between dev_receiver_input_selection.json ({ds_oof!r}) "
            f"and continuous mapper cache ({sm_oof!r})"
        )
    saved_ridge = torch.load(ridge_path, map_location="cpu", weights_only=True)
    for field, exp_val in (
        ("manifest_sha256", manifest_sha),
        ("model_key", model_key),
        ("task", task),
        ("signal_key", rspec["reference_signal_key"]),
    ):
        if saved_ridge.get(field) != exp_val:
            raise ValueError(f"Frozen ridge probe cache {field} mismatch")
    saved_ridge_alpha = saved_ridge.get("ridge_alpha")
    if isinstance(saved_ridge_alpha, bool) or not isinstance(saved_ridge_alpha, (int, float)) or not math.isfinite(float(saved_ridge_alpha)):
        raise ValueError(f"Frozen ridge probe cache invalid ridge_alpha: {saved_ridge_alpha!r}")
    dev_sel_alpha = dev_sel.get("ridge_alpha")
    if isinstance(dev_sel_alpha, bool) or not isinstance(dev_sel_alpha, (int, float)) or not math.isfinite(float(dev_sel_alpha)):
        raise ValueError(f"dev_receiver_input_selection.json invalid ridge_alpha: {dev_sel_alpha!r}")
    if not math.isclose(float(dev_sel_alpha), float(saved_ridge_alpha), rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(
            f"ridge_alpha mismatch between dev_receiver_input_selection.json ({dev_sel_alpha}) and frozen ridge cache ({saved_ridge_alpha})"
        )
    declared_alphas = {float(x) for x in re.findall(r"\bridge_alpha\s*[=:]\s*([0-9]+(?:\.[0-9]+)?)(?![0-9.])", prereg_text)}
    if len(declared_alphas) != 1 or not math.isclose(next(iter(declared_alphas)), float(saved_ridge_alpha), rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(
            f"ridge_alpha ({saved_ridge_alpha}) does not match preregistration markdown declarations: {sorted(declared_alphas)!r}"
        )
    if ridge_alpha is not None and not math.isclose(float(ridge_alpha), float(saved_ridge_alpha), rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(
            f"CLI ridge_alpha ({ridge_alpha}) does not match frozen ridge cache ({saved_ridge_alpha})"
        )

    declared_eval_bs = _parse_prereg_positive_int_decls(prereg_text, "eval_batch_size")
    if len(declared_eval_bs) != 1 or next(iter(declared_eval_bs)) < 1:
        raise ValueError(
            f"eval_batch_size must be uniquely declared (>=1) in preregistration markdown: {sorted(declared_eval_bs)!r}"
        )
    if eval_batch_size is not None and declared_eval_bs != {int(eval_batch_size)}:
        raise ValueError(
            f"eval_batch_size ({eval_batch_size}) does not match preregistration markdown declarations: {sorted(declared_eval_bs)!r}"
        )

    if manifest_sha not in prereg_text:
        raise ValueError("manifest_sha256 missing from preregistration markdown")
    declared_seed = _parse_prereg_positive_int_decls(prereg_text, "derangement_seed")
    if declared_seed != {int(derangement_seed)}:
        raise ValueError(
            f"derangement_seed ({derangement_seed}) does not match preregistration markdown declarations: {sorted(declared_seed)!r}"
        )
    if derangement_map_sha256 not in prereg_text:
        raise ValueError("derangement_map_sha256 missing from preregistration markdown")
    if BOTTLENECK_ROUNDING_RULE not in prereg_text:
        raise ValueError(f"Rounding rule ({BOTTLENECK_ROUNDING_RULE!r}) missing from preregistration markdown")
    declared_m = (
        _parse_prereg_positive_int_decls(prereg_text, "bonferroni_m")
        | _parse_prereg_positive_int_decls(prereg_text, "m_bonferroni")
    )
    if declared_m != {RECEIVER_INPUT_BONFERRONI_M}:
        raise ValueError(
            f"bonferroni_m ({RECEIVER_INPUT_BONFERRONI_M}) does not match preregistration markdown declarations: {sorted(declared_m)!r}"
        )
    best_cont = dev_sel.get("best_continuous_arm")
    best_cont_swap = dev_sel.get("best_continuous_swapped_arm")
    exp_best, exp_swap = _select_best_continuous_arm(
        dev_sel.get("arm_summaries_dev", {}), dev_sel.get("mapper_train_metas", {})
    )
    if best_cont != exp_best or best_cont_swap != exp_swap:
        raise ValueError(
            f"best_continuous_arm/swapped mismatch: saved=({best_cont!r}, {best_cont_swap!r}) vs ({exp_best!r}, {exp_swap!r})"
        )
    for field, val in (("best_continuous_arm", best_cont), ("best_continuous_swapped_arm", best_cont_swap)):
        if not isinstance(val, str) or val not in prereg_text:
            raise ValueError(f"{field} ({val!r}) missing from preregistration markdown")
    for an in rspec["primary_arms"]:
        if an not in prereg_text:
            raise ValueError(f"Primary receiver-input arm ({an!r}) missing from preregistration markdown")

    ex_eval_path = out_dir / "extract_summary_v5_eval.json"
    if ex_eval_path.is_file():
        ex_doc_fd, _ = _read_json_no_cr(ex_eval_path, label=str(ex_eval_path))
        _inspect_force_diagnostic_state(ex_doc_fd, str(ex_eval_path), reject=not force_diagnostic)
    if require_extract_summary:
        if not ex_eval_path.is_file():
            raise FileNotFoundError(
                f"Missing extract_summary_v5_eval.json required for v5_eval: {ex_eval_path}"
            )
        ex_doc, _ = _read_json_no_cr(ex_eval_path, label=str(ex_eval_path))
        if ex_doc.get("prereg_sha256") != prereg_sha:
            raise ValueError(
                f"extract_summary_v5_eval.json prereg_sha256 mismatch: "
                f"{ex_doc.get('prereg_sha256')!r} vs {prereg_sha!r}"
            )

    return {
        "start_ok": start_ok,
        "start_check_sha": start_check_sha,
        "prereg_posix": prereg_posix,
        "prereg_sha": prereg_sha,
        "prereg_text": prereg_text,
        "dev_sel": dev_sel,
        "dev_sel_sha": dev_sel_sha,
        "continuous_mappers_sha": mappers_sha,
        "saved_mappers": saved_mappers,
        "ridge_sha": ridge_sha,
        "saved_ridge": saved_ridge,
        "rspec": dict(rspec),
    }


def _run_receiver_input_eval(args) -> dict[str, Any]:
    import torch

    mk = args.model_key
    task = args.task
    split_mode = args.split
    der_seed = int(getattr(args, "derangement_seed", DERANGEMENT_SEED))
    ridge_alpha = float(getattr(args, "ridge_alpha", 1.0))
    if not math.isfinite(ridge_alpha) or ridge_alpha <= 0.0:
        raise ValueError(f"ridge_alpha must be finite and > 0, got {ridge_alpha!r}")
    eval_bs = int(getattr(args, "eval_batch_size", 1))
    if eval_bs < 1:
        raise ValueError(f"eval_batch_size must be >= 1, got {eval_bs}")

    catalog_pre = load_models_catalog(args.models_json)
    if mk not in catalog_pre:
        raise ValueError(f"Unknown model_key {mk!r}; expected one of {sorted(catalog_pre)}")
    rspec = _receiver_input_arm_spec_for_spec(catalog_pre[mk], mk)
    ref_sig_key = rspec["reference_signal_key"]
    ref_layer = rspec["reference_layer_1based"]
    probe_direct_arm = rspec["probe_direct_arm"]
    probe_rounded_arm = rspec["probe_rounded_arm"]

    _, entries, manifest_sha = load_colab_manifest(args.manifest, task_filter=task)
    by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e in entries:
        by_split[e["split"]].append(e)
    train_entries = sorted(by_split["train"], key=lambda x: x["child_id"])
    dev_entries = sorted(by_split["dev"], key=lambda x: x["child_id"])
    eval_entries = sorted(by_split["v5_eval"], key=lambda x: x["child_id"])
    entries_by_id = {e["child_id"]: e for e in entries}
    target_entries = dev_entries if split_mode == "dev" else eval_entries
    if not target_entries:
        raise ValueError(f"No manifest entries for task={task!r}, split={split_mode!r}")
    donors = build_cross_parent_derangement_map(target_entries, seed=der_seed)
    der_map_sha = _canonical_json_sha(donors)

    out_dir = Path(args.out_dir) / args.exp_id / mk / task
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_root = Path(args.cache_dir) / args.exp_id / mk / task
    sig_dir = cache_root / "signals"
    mapper_path = cache_root / f"continuous_mappers_{mk}_{task}.pt"
    ridge_path = cache_root / f"ridge_probe_{mk}_{task}.pt"
    exp_out_model_dir = Path(args.out_dir) / args.exp_id / mk
    start_check_path = exp_out_model_dir / "dev_start_check.json"

    prereg_posix = None
    prereg_sha = None
    dev_sel = None
    dev_sel_sha = None
    mappers_sha = None
    saved_mappers = None
    ridge_sha = None
    saved_ridge = None
    start_ok = False
    start_check_sha = None
    if split_mode == "v5_eval":
        prereq = _check_receiver_input_eval_prereqs(
            out_dir=out_dir,
            exp_out_model_dir=exp_out_model_dir,
            mapper_path=mapper_path,
            ridge_path=ridge_path,
            manifest_sha=manifest_sha,
            model_key=mk,
            task=task,
            prereg_path_arg=args.prereg_path,
            derangement_seed=der_seed,
            derangement_map_sha256=der_map_sha,
            ridge_alpha=ridge_alpha,
            eval_batch_size=eval_bs,
            exp_id=args.exp_id,
            force_diagnostic=bool(args.force_diagnostic),
            models_json_path=args.models_json,
            rspec=rspec,
            require_extract_summary=True,
            expected_dev_n_images=len(dev_entries),
        )
        start_ok = prereq["start_ok"]
        start_check_sha = prereq["start_check_sha"]
        prereg_posix = prereq["prereg_posix"]
        prereg_sha = prereq["prereg_sha"]
        dev_sel = prereq["dev_sel"]
        dev_sel_sha = prereq["dev_sel_sha"]
        mappers_sha = prereq["continuous_mappers_sha"]
        saved_mappers = prereq["saved_mappers"]
        ridge_sha = prereq["ridge_sha"]
        saved_ridge = prereq["saved_ridge"]
        ridge_alpha = float(saved_ridge["ridge_alpha"])
    else:
        if not start_check_path.is_file():
            raise RuntimeError(
                f"Task ({mk}, {task}) missing dev_start_check.json at {start_check_path}. "
                "Run start-check before receiver-input-eval --split dev."
            )
        sc_doc, start_check_sha = _read_json_no_cr(start_check_path, label=str(start_check_path))
        start_ok = _validate_start_check_doc(
            sc_doc,
            sc_sha=start_check_sha,
            exp_id=args.exp_id,
            model_key=mk,
            manifest_sha=manifest_sha,
            task=task,
            prereg_text=None,
            require_adopted_true=not bool(args.force_diagnostic),
        )

    expected_tail_ids = [int(x) for x in catalog_pre[mk]["post_image_tail_token_ids"]]
    prompt_hashes = _prompt_hashes()
    needed_sigs = (train_entries + dev_entries) if split_mode == "dev" else eval_entries

    model, processor, snap, spec = _load_colab_model(
        mk, Path(args.model_dir), models_json_path=args.models_json,
        verify_shard_hashes=not args.skip_shard_hash,
    )
    sc_doc_chk, _ = _read_json_no_cr(start_check_path, label=str(start_check_path))
    if "start_check_prompt_sha256" in sc_doc_chk:
        cur_sc_prompt_sha = _start_check_prompt_signature(processor)
        if sc_doc_chk["start_check_prompt_sha256"] != cur_sc_prompt_sha:
            raise ValueError(
                f"dev_start_check.json start_check_prompt_sha256 mismatch: "
                f"{sc_doc_chk['start_check_prompt_sha256']!r} vs {cur_sc_prompt_sha!r}"
            )
    esig = env_signature()
    eff_device = _infer_device(model)
    layer_indices = [int(x) for x in spec["capture_layers_1based"]]
    d_dim = int(spec["hidden_size"])
    sym_ids = _check_answer_tokens(processor, spec)
    slot_id = _select_slot_token_id(model, processor)
    tok = getattr(processor, "tokenizer", processor)
    recv_bs = eval_bs

    recv_sched_sha = _receiver_input_schedule_signature(
        model, processor, slot_id, 16, prefix_text=JA_SENDER_HEADER, suffix_text="\n"
    )
    if split_mode == "v5_eval" and saved_mappers.get("receiver_schedule_sha256") != recv_sched_sha:
        raise ValueError(
            f"Frozen continuous mapper receiver_schedule_sha256 mismatch: "
            f"{saved_mappers.get('receiver_schedule_sha256')!r} vs {recv_sched_sha!r}"
        )

    loaded_step_peaks: list[int] = []
    sig_loaded: dict[str, dict[str, Any]] = {}
    for e in needed_sigs:
        cid = e["child_id"]
        obj = torch.load(sig_dir / f"{cid}.pt", map_location="cpu", weights_only=True)
        ok_sig, reason = _signal_obj_matches_context(
            obj, entry=e, model_key=mk, revision=spec["revision"], task=task,
            layer_indices=layer_indices, expected_tail_ids=expected_tail_ids,
            post_image_tail_sha=prompt_hashes["post_image_tail"], esig=esig,
            expected_prereg_sha=(prereg_sha if e["split"] == "v5_eval" else None),
            force_diagnostic=bool(args.force_diagnostic),
        )
        if not ok_sig:
            raise ValueError(f"Signal cache metadata mismatch for {cid}: {reason}")
        ext_meta = obj.get("_extract_meta")
        if not isinstance(ext_meta, Mapping) or ext_meta.get("step_peak_reserved_bytes") is None:
            raise ValueError(
                f"Missing step_peak_reserved_bytes in signal cache for {cid!r}; "
                "regenerate signals via extract-and-generate --signals-only"
            )
        sig_sp = _check_step_peak_value(
            ext_meta.get("step_peak_reserved_bytes"), snap["limit_bytes"], f"{mk}_{task}_ri_signal_{cid}", required=True
        )
        loaded_step_peaks.append(sig_sp)
        sig_loaded[cid] = {k: v for k, v in obj.items() if not k.startswith("_")}

    is_ri_fd_tainted, _, ri_ex_fd_hist = _inspect_eval_ckpt_taint(
        out_dir, split_mode=split_mode, force_diag=bool(args.force_diagnostic),
        require_extract_summary=(split_mode == "v5_eval"),
    )
    ckpt_dir = cache_root / (f"receiver_input_ckpts_{split_mode}_diag" if is_ri_fd_tainted else f"receiver_input_ckpts_{split_mode}")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_meta = _build_arm_ckpt_meta(
        env_sig=esig, manifest_sha256=manifest_sha, model_key=mk, task=task,
        revision=spec["revision"], split_mode=f"receiver_input_{split_mode}",
        prereg_sha256=prereg_sha, adapters_sha256=mappers_sha,
        eval_batch_size=eval_bs, recv_bs=recv_bs, gen_batch_size=0,
        post_image_tail_sha256=prompt_hashes["post_image_tail"],
        receiver_schedule_sha256=recv_sched_sha,
        force_diagnostic=is_ri_fd_tainted,
        force_diagnostic_history=ri_ex_fd_hist,
    )
    ckpt_meta["derangement_seed"] = der_seed
    ckpt_meta["derangement_map_sha256"] = der_map_sha
    ckpt_meta["ridge_alpha"] = float(ridge_alpha)
    ckpt_meta["rounding_rule"] = BOTTLENECK_ROUNDING_RULE
    ckpt_meta["reference_signal_key"] = ref_sig_key
    ckpt_meta["prefix_text"] = JA_SENDER_HEADER
    ckpt_meta["suffix_text"] = "\n"
    if split_mode == "v5_eval":
        ckpt_meta["ridge_probe_sha256"] = ridge_sha

    def _load_ckpt(stem: str, validator=None):
        cp = ckpt_dir / f"{stem}.pt"
        if cp.is_file():
            obj = torch.load(cp, map_location="cpu", weights_only=True)
            if (
                isinstance(obj, Mapping)
                and not _ckpt_meta_rejects_untainted(obj.get("ckpt_meta"), allow_tainted=is_ri_fd_tainted)
                and obj.get("ckpt_meta") == ckpt_meta
                and (validator is None or validator(obj))
            ):
                if obj.get("step_peak_reserved_bytes") is None:
                    return None
                sp = _check_step_peak_value(
                    obj.get("step_peak_reserved_bytes"), snap["limit_bytes"], f"{mk}_{task}_ri_{split_mode}_{stem}", required=True
                )
                loaded_step_peaks.append(sp)
                return obj
        return None

    def _save_ckpt(stem: str, payload: dict[str, Any]) -> None:
        step_peak = _checked_live_vram(snap["limit_bytes"], f"{mk}_{task}_ri_{split_mode}_{stem}")
        torch.save(
            {"ckpt_meta": ckpt_meta, "step_peak_reserved_bytes": step_peak, **payload},
            ckpt_dir / f"{stem}.pt",
        )
        loaded_step_peaks.append(step_peak)

    def _get_sig_map(kname: str, subset: Sequence[Mapping[str, Any]]):
        return {e["child_id"]: sig_loaded[e["child_id"]][kname] for e in subset}

    if split_mode == "dev":
        ridge_pred_obj = fit_train_ridge_predictor(
            _get_sig_map(ref_sig_key, train_entries),
            train_entries,
            ridge_alpha=ridge_alpha,
            signal_key=ref_sig_key,
            manifest_sha256=manifest_sha,
        )
        ridge_sha = _save_ridge_predictor_pt(ridge_pred_obj, ridge_path, model_key=mk, task=task)
    else:
        ridge_pred_obj = saved_ridge

    if split_mode == "v5_eval" and saved_mappers.get("ridge_probe_sha256") != ridge_sha:
        raise ValueError(
            f"Frozen continuous mapper ridge_probe_sha256 mismatch: "
            f"{saved_mappers.get('ridge_probe_sha256')!r} vs {ridge_sha!r}"
        )
    raw_pred_map = predict_ridge_values(ridge_pred_obj, _get_sig_map(ref_sig_key, target_entries))
    pred_tables: dict[str, str] = {}
    rounded_pred_map: dict[str, dict[str, dict[str, float]]] = {}
    pred_vec16_map: dict[str, list[float]] = {}
    for e in target_entries:
        cid = e["child_id"]
        pt_text, r_vals = build_numeric_table_text_from_values(raw_pred_map[cid])
        pred_tables[cid] = pt_text
        rounded_pred_map[cid] = r_vals
        pred_vec16_map[cid] = rounded_values_to_vec16(r_vals)
    target_pred16_sha256 = _canonical_json_sha([[cid, pred_vec16_map[cid]] for cid in sorted(pred_vec16_map)])

    arm_records: dict[str, list[dict[str, Any]]] = {}
    arm_records[probe_direct_arm], raw_ridge_metrics = _summarize_ridge_records_and_metrics(raw_pred_map, target_entries)
    arm_records[probe_rounded_arm], rnd_ridge_metrics = _summarize_ridge_records_and_metrics(rounded_pred_map, target_entries)
    mapper_train_metas: dict[str, dict[str, Any]] = {}
    saved_bundles: dict[str, dict[str, Any]] = {}
    train_oof_meta = None
    train_oof_pred16_sha256: str | None = None
    step1_recs_split: list[dict[str, Any]] = []
    unsplit_prompt_lens: list[int] = []
    self_embed_prompt_lens: list[int] = []

    try:
        # Step 1: self-embed table equivalence check
        step1_recs_split, step1_recs_self, step1_recs_text, step1_report, unsplit_prompt_lens, self_embed_prompt_lens = (
            evaluate_self_embed_table_equivalence(
                model, processor, sym_ids, slot_id, target_entries, pred_tables,
                batch_size=eval_bs, device=eff_device, include_shift_details=True,
            )
        )
        arm_records["pred16_self_embeds_to_b"] = step1_recs_self
        arm_records["pred16_text_to_b"] = step1_recs_text
        _checked_live_vram(snap["limit_bytes"], f"{mk}_{task}_ri_{split_mode}_step1")

        if split_mode == "dev":
            if (
                step1_report["shift_level_answer_agreement_rate"] < RECEIVER_INPUT_STEP1_MIN_AGREEMENT
                or step1_report["question_level_debiased_answer_agreement_rate"] < RECEIVER_INPUT_STEP1_MIN_AGREEMENT
            ):
                raise RuntimeError(
                    f"Step 1 dev self-embed equivalence gate failed: "
                    f"shift={step1_report['shift_level_answer_agreement_rate']:.6f}, "
                    f"question={step1_report['question_level_debiased_answer_agreement_rate']:.6f} "
                    f"(required >= {RECEIVER_INPUT_STEP1_MIN_AGREEMENT})"
                )

        # Text controls: pred16_text_swapped and none_text
        pred_prefixes = {e["child_id"]: f"{JA_SENDER_HEADER}{pred_tables[e['child_id']]}\n" for e in target_entries}
        pred_swap_prefixes = {e["child_id"]: pred_prefixes[donors[e["child_id"]]] for e in target_entries}
        none_prefixes = {e["child_id"]: "" for e in target_entries}
        for aname, pref_map in (("pred16_text_swapped", pred_swap_prefixes), ("none_text", none_prefixes)):
            inp_sha = _canonical_json_sha({
                "arm": aname,
                "sender_header": JA_SENDER_HEADER,
                "question_bank": _receiver_question_bank_signature(),
                "prefixes": [[cid, pref_map[cid]] for cid in sorted(pref_map)],
            })
            ck_t = _load_ckpt(f"ri_txt_{aname}", validator=lambda obj, h=inp_sha: obj.get("input_sha256") == h)
            if ck_t is not None:
                arm_records[aname] = ck_t["records"]
                continue
            recs_t, _ = _eval_text_prompts_records(
                model, processor, sym_ids, target_entries, pref_map,
                batch_size=eval_bs, device=eff_device, include_shift_details=True,
            )
            arm_records[aname] = recs_t
            _save_ckpt(f"ri_txt_{aname}", {"input_sha256": inp_sha, "records": recs_t})

        # Step 2: continuous pred16 mappers (linear16, mlp16_rms) + swapped controls
        if split_mode == "dev":
            train_oof_vec16, train_oof_meta = compute_train_oof_rounded_pred16(
                _get_sig_map(ref_sig_key, train_entries),
                train_entries,
                ridge_alpha=ridge_alpha,
                signal_key=ref_sig_key,
                manifest_sha256=manifest_sha,
            )
            train_oof_pred16_sha256 = _canonical_json_sha({
                "oof_meta": train_oof_meta,
                "vecs": [[cid, train_oof_vec16[cid]] for cid in sorted(train_oof_vec16)],
            })
        else:
            train_oof_vec16 = {}
            train_oof_pred16_sha256 = saved_mappers.get("train_oof_pred16_sha256")

        mapper_hparams = {
            "lr": 2e-3,
            "weight_decay": 1e-2,
            "micro_batch": 8,
            "eff_batch": 32,
            "max_epochs": 30,
            "patience": 6,
            "seed": TRAIN_SEED,
            "prefix_text": JA_SENDER_HEADER,
            "suffix_text": "\n",
        }
        for arch, arm_name, swap_name in RECEIVER_INPUT_CONTINUOUS_ARMS:
            cont_ckpt_input_sha256 = _canonical_json_sha({
                "arch": arch,
                "ridge_probe_sha256": ridge_sha,
                "target_pred16_sha256": target_pred16_sha256,
                "train_oof_pred16_sha256": train_oof_pred16_sha256,
                "mapper_hyperparams": mapper_hparams,
                "donors": [[cid, donors[cid]] for cid in sorted(donors)],
            })
            ck_c = _load_ckpt(
                f"ri_cont_{arch}",
                validator=lambda obj, h=cont_ckpt_input_sha256: obj.get("cont_ckpt_input_sha256") == h,
            )
            if ck_c is not None:
                arm_records[arm_name] = ck_c["main"]
                arm_records[swap_name] = ck_c["swapped"]
                saved_bundles[arch] = ck_c["ser_bundle"]
                if ck_c.get("t_meta") is not None:
                    mapper_train_metas[arch] = ck_c["t_meta"]
                continue
            t_meta_c = None
            if split_mode == "v5_eval":
                ser_b = saved_mappers["bundles"][arch]
                bundle = _deserialize_continuous_bundle(ser_b, device=eff_device)
            else:
                bundle, t_meta_c = train_pred16_continuous_slot_mapper(
                    model, processor, sym_ids, slot_id, arch,
                    train_entries, dev_entries, train_oof_vec16, pred_vec16_map,
                    prefix_text=mapper_hparams["prefix_text"],
                    suffix_text=mapper_hparams["suffix_text"],
                    lr=mapper_hparams["lr"],
                    weight_decay=mapper_hparams["weight_decay"],
                    micro_batch=mapper_hparams["micro_batch"],
                    eff_batch=mapper_hparams["eff_batch"],
                    max_epochs=mapper_hparams["max_epochs"],
                    patience=mapper_hparams["patience"],
                    seed=mapper_hparams["seed"],
                    device=eff_device,
                )
                ser_b = _serialize_continuous_bundle(
                    bundle, d_dim, receiver_schedule_sha256=recv_sched_sha
                )
                mapper_train_metas[arch] = t_meta_c
            tg_mapped = _apply_continuous_mapper_map(bundle, pred_vec16_map, device=eff_device)
            del bundle
            arm_records[arm_name] = _eval_receiver_embeds(
                model, processor, sym_ids, slot_id, 16, target_entries, tg_mapped,
                batch_size=recv_bs, device=eff_device, include_shift_details=True,
                prefix_text=mapper_hparams["prefix_text"], suffix_text=mapper_hparams["suffix_text"],
            )
            arm_records[swap_name] = _eval_receiver_embeds(
                model, processor, sym_ids, slot_id, 16, target_entries,
                {cid: tg_mapped[donors[cid]] for cid in tg_mapped},
                batch_size=recv_bs, device=eff_device, include_shift_details=True,
                prefix_text=mapper_hparams["prefix_text"], suffix_text=mapper_hparams["suffix_text"],
            )
            del tg_mapped
            saved_bundles[arch] = ser_b
            _save_ckpt(f"ri_cont_{arch}", {
                "cont_ckpt_input_sha256": cont_ckpt_input_sha256,
                "ser_bundle": ser_b, "t_meta": t_meta_c,
                "main": arm_records[arm_name], "swapped": arm_records[swap_name],
            })

        if split_mode == "dev":
            _checked_live_vram(snap["limit_bytes"], f"{mk}_{task}_ri_dev_mappers")
            torch.save({
                "manifest_sha256": manifest_sha,
                "model_key": mk,
                "task": task,
                "reference_layer_1based": ref_layer,
                "reference_signal_key": ref_sig_key,
                "prefix_text": JA_SENDER_HEADER,
                "suffix_text": "\n",
                "receiver_schedule_sha256": recv_sched_sha,
                "ridge_probe_sha256": ridge_sha,
                "train_oof_pred16_sha256": train_oof_pred16_sha256,
                "mapper_hyperparams": mapper_hparams,
                "bundles": saved_bundles,
            }, mapper_path)
            mappers_sha = _sha256_file(mapper_path)

        live_final = _checked_live_vram(snap["limit_bytes"], f"{mk}_{task}_ri_{split_mode}")
        peak_vram = max([live_final, *loaded_step_peaks])
        if snap["limit_bytes"] is not None and peak_vram > snap["limit_bytes"]:
            raise RuntimeError(
                f"[{mk}_{task}_ri_{split_mode}] Aggregated peak reserved VRAM ({peak_vram} B) "
                f"exceeded 85% limit ({snap['limit_bytes']} B)"
            )
    finally:
        del model, processor
        gc.collect()
        torch.cuda.empty_cache()

    arm_summaries = {name: _summarize_arm_records(recs, entries_by_id) for name, recs in arm_records.items()}
    dists = _compute_per_feature_and_overall_distributions(arm_records, rspec["all_arms"])

    if split_mode == "dev":
        best_cont_arm, best_cont_swap_arm = _select_best_continuous_arm(arm_summaries, mapper_train_metas)
        doc = {
            "protocol": RECEIVER_INPUT_DEV_SELECTION_PROTOCOL,
            "schema_version": RECEIVER_INPUT_SCHEMA_VERSION,
            "gate_verdict_allowed": False,
            "exp_id": args.exp_id,
            "model_key": mk,
            "task": task,
            "reference_layer_1based": ref_layer,
            "reference_signal_key": ref_sig_key,
            "receiver_schedule_sha256": recv_sched_sha,
            "prefix_text": JA_SENDER_HEADER,
            "suffix_text": "\n",
            "manifest_sha256": manifest_sha,
            "dev_start_check_sha256": start_check_sha,
            "continuous_mappers_sha256": mappers_sha,
            "ridge_probe_sha256": ridge_sha,
            "train_oof_pred16_sha256": train_oof_pred16_sha256,
            "mapper_hyperparams": mapper_hparams,
            "ridge_alpha": float(ridge_alpha),
            "derangement_seed": der_seed,
            "derangement_map_sha256": der_map_sha,
            "rounding_rule": BOTTLENECK_ROUNDING_RULE,
            "table_format_version": TABLE_FORMAT_VERSION,
            "best_continuous_arm": best_cont_arm,
            "best_continuous_swapped_arm": best_cont_swap_arm,
            "best_continuous_arm_role": "diagnostic_selection_summary_only_both_arms_in_8_comparisons",
            "step1_self_embed_equivalence": step1_report,
            "train_oof_ridge": train_oof_meta,
            "dev_ridge_metrics": raw_ridge_metrics,
            "dev_ridge_metrics_rounded_6dec": rnd_ridge_metrics,
            "mapper_train_metas": mapper_train_metas,
            "arm_summaries_dev": arm_summaries,
            "quadrant_and_letter_distributions": dists,
            "eval_batch_size": eval_bs,
            "recv_batch_size": recv_bs,
            "env_sig": esig,
            "peak_reserved_bytes": peak_vram,
            "max_step_peak_reserved_bytes": peak_vram,
            "vram_limit_bytes": snap["limit_bytes"],
            "limit_bytes": snap["limit_bytes"],
        }
        _write_json_lf(out_dir / "dev_receiver_input_selection.json", doc)
        return doc

    best_cont_arm = dev_sel["best_continuous_arm"]
    best_cont_swap_arm = dev_sel["best_continuous_swapped_arm"]
    mapper_train_metas = dict(dev_sel.get("mapper_train_metas", {}))

    parent_by_arm = {name: _parent_scores_from_records(recs) for name, recs in arm_records.items()}
    pids = sorted(parent_by_arm["none_text"])
    strata = [parent_by_arm["none_text"][p]["stratum"] for p in pids]
    diffs = _build_bottleneck_diffs(parent_by_arm, pids, diff_pairs=rspec["diff_pairs"])
    boot = stratified_paired_bootstrap_bonferroni(
        diffs, strata, primary_keys=rspec["primary_diff_keys"],
        draws=RECEIVER_INPUT_BOOTSTRAP_DRAWS, seed=RECEIVER_INPUT_BOOTSTRAP_SEED,
        m_bonferroni=RECEIVER_INPUT_BONFERRONI_M,
    )

    donor_parent_by_pid = {
        e["parent_id"]: entries_by_id[donors[e["child_id"]]]["parent_id"] for e in target_entries
    }
    arm_names_sorted = sorted(rspec["all_arms"])
    csv_fields = ["parent_id", "stratum", "tier", "donor_parent_id", *arm_names_sorted]
    csv_rows = []
    for p in pids:
        row = {
            "parent_id": p,
            "stratum": parent_by_arm["none_text"][p]["stratum"],
            "tier": parent_by_arm["none_text"][p].get("tier") or "",
            "donor_parent_id": donor_parent_by_pid[p],
        }
        for an in arm_names_sorted:
            row[an] = f"{parent_by_arm[an][p]['mean_score']:.12f}"
        csv_rows.append(row)
    csv_name = "eval_parents.csv"
    csv_sha = _write_csv_lf(out_dir / csv_name, csv_fields, csv_rows)

    rec_lookup: dict[str, dict[tuple[str, str], Mapping[str, Any]]] = {
        an: {(r["child_id"], r["feature"]): r for r in arm_records[an]}
        for an in arm_names_sorted
    }
    step1_split_lookup: dict[tuple[str, str], Mapping[str, Any]] = {
        (r["child_id"], r["feature"]): r for r in step1_recs_split
    }
    details_images: list[dict[str, Any]] = []
    for i, e in enumerate(target_entries):
        cid = e["child_id"]
        d_cid = donors[cid]
        sl = slice(i * 16, (i + 1) * 16)
        pt_txt = pred_tables[cid]
        pt_wire = f"{JA_SENDER_HEADER}{pt_txt}\n"
        body_ids = [int(x) for x in tok.encode(pt_txt, add_special_tokens=False)] if hasattr(tok, "encode") else []
        per_q_dump: dict[str, dict[str, Any]] = {}
        for feat in FEATURES:
            fq: dict[str, Any] = {"gold_quadrant": e["oracles"][feat]["argmax"]}
            for an in arm_names_sorted:
                rr = rec_lookup[an][cid, feat]
                q_entry: dict[str, Any] = {
                    "score": float(rr["score"]),
                    "pred_quadrant": rr.get("pred_quadrant"),
                    "tied": bool(rr.get("tied", False)),
                }
                if an in rspec["receiver_b_arms"]:
                    q_entry["avg_logit_winners"] = list(rr["avg_logit_winners"])
                    for sk in ("shift_preds", "shift_winners", "shift_letters", "shift_letter_winners", "shift_scores", "shift_logits", "shift_top1_valid"):
                        q_entry[sk] = rr[sk]
                fq[an] = q_entry
            rr_sp = step1_split_lookup[cid, feat]
            sp_entry: dict[str, Any] = {
                "score": float(rr_sp["score"]),
                "pred_quadrant": rr_sp.get("pred_quadrant"),
                "tied": bool(rr_sp.get("tied", False)),
                "avg_logit_winners": list(rr_sp["avg_logit_winners"]),
            }
            for sk in ("shift_preds", "shift_winners", "shift_letters", "shift_letter_winners", "shift_scores", "shift_logits", "shift_top1_valid"):
                sp_entry[sk] = rr_sp[sk]
            fq["pred16_split_ids_to_b"] = sp_entry
            per_q_dump[feat] = fq
        details_images.append({
            "child_id": cid,
            "parent_id": e["parent_id"],
            "stratum": e["stratum"],
            "tier": e.get("tier"),
            "donor_child_id": d_cid,
            "donor_parent_id": entries_by_id[d_cid]["parent_id"],
            "raw_predicted_values": raw_pred_map[cid],
            "rounded_predicted_values": rounded_pred_map[cid],
            "pred16_table": {
                "text": pt_txt,
                "body_utf8_bytes": len(pt_txt.encode("utf-8")),
                "wire_utf8_bytes": len(pt_wire.encode("utf-8")),
                "body_token_ids": body_ids,
                "receiver_total_prompt_tokens": [int(x) for x in unsplit_prompt_lens[sl]],
                "self_embed_total_prompt_tokens": [int(x) for x in self_embed_prompt_lens[sl]],
            },
            "per_question": per_q_dump,
        })

    details_name = "receiver_input_eval_details.json"
    details_doc = {
        "protocol": RECEIVER_INPUT_DETAILS_PROTOCOL,
        "schema_version": RECEIVER_INPUT_SCHEMA_VERSION,
        "gate_verdict_allowed": False,
        "exp_id": args.exp_id,
        "model_key": mk,
        "task": task,
        "reference_layer_1based": ref_layer,
        "reference_signal_key": ref_sig_key,
        "table_format_version": TABLE_FORMAT_VERSION,
        "rounding_rule": BOTTLENECK_ROUNDING_RULE,
        "sender_header": JA_SENDER_HEADER,
        "prefix_text": JA_SENDER_HEADER,
        "suffix_text": "\n",
        "derangement_seed": der_seed,
        "derangement_map_sha256": der_map_sha,
        "images": details_images,
    }
    details_sha = _write_json_lf(out_dir / details_name, details_doc)

    rnd_diag = _compute_rounding_flip_diagnostics(raw_pred_map, rounded_pred_map, target_entries)
    posthoc_24 = compute_posthoc_24perm_assignment(raw_pred_map, target_entries)
    loo_exp = {
        an: _compute_loo_donor_expectation(arm_records[an], target_entries)
        for an in ("pred16_text_to_b", "pred16_linear_slots_to_b", "pred16_mlp_slots_to_b")
    }
    probe_match = {
        an: _compute_probe_match_stats(arm_records[an], raw_pred_map)
        for an in ("pred16_text_to_b", "pred16_self_embeds_to_b", "pred16_linear_slots_to_b", "pred16_mlp_slots_to_b")
    }

    summary = {
        "schema_version": RECEIVER_INPUT_SCHEMA_VERSION,
        "gate_verdict_allowed": False,
        "exp_id": args.exp_id,
        "model_key": mk,
        "model_sha256": snap["sha256"],
        "repo": spec["repo"],
        "revision": spec["revision"],
        "task": task,
        "reference_layer_1based": ref_layer,
        "reference_signal_key": ref_sig_key,
        "receiver_schedule_sha256": recv_sched_sha,
        **_summary_taint_fields(out_dir, start_ok=start_ok, force_diag=bool(getattr(args, "force_diagnostic", False))),
        "m_bonferroni": RECEIVER_INPUT_BONFERRONI_M,
        "table_format_version": TABLE_FORMAT_VERSION,
        "rounding_rule": BOTTLENECK_ROUNDING_RULE,
        "derangement_seed": der_seed,
        "derangement_map_sha256": der_map_sha,
        "ridge_alpha": float(ridge_alpha),
        "manifest_sha256": manifest_sha,
        "prereg_path": prereg_posix,
        "prereg_sha256": prereg_sha,
        "dev_start_check_sha256": start_check_sha,
        "dev_selection_file": "dev_receiver_input_selection.json",
        "dev_selection_sha256": dev_sel_sha,
        "continuous_mappers_sha256": mappers_sha,
        "ridge_probe_sha256": ridge_sha,
        "best_continuous_arm": best_cont_arm,
        "best_continuous_swapped_arm": best_cont_swap_arm,
        "best_continuous_arm_role": "diagnostic_selection_summary_only_both_arms_in_8_comparisons",
        "parents_csv": csv_name,
        "parents_csv_sha256": csv_sha,
        "details_file": details_name,
        "details_sha256": details_sha,
        "step1_self_embed_equivalence": step1_report,
        "step1_self_embed_equivalence_eval": step1_report,
        "eval_ridge_metrics": raw_ridge_metrics,
        "eval_ridge_metrics_rounded_6dec": rnd_ridge_metrics,
        "rounding_diagnostics": rnd_diag,
        "posthoc_24perm_assignment": posthoc_24,
        "arms": arm_summaries,
        "bootstrap": boot,
        "loo_donor_expectation": loo_exp,
        "probe_winner_match_diagnostics": probe_match,
        "quadrant_and_letter_distributions": dists,
        "mapper_train_metas": mapper_train_metas,
        "eval_batch_size": eval_bs,
        "recv_batch_size": recv_bs,
        "env_sig": esig,
        "total_vram_bytes": snap["total_vram_bytes"],
        "peak_reserved_bytes": peak_vram,
        "max_step_peak_reserved_bytes": peak_vram,
        "limit_bytes": snap["limit_bytes"],
    }
    _write_json_lf(out_dir / "summary.json", summary)
    return summary


# ---------------------------------------------------------------------------
# Strict CPU verification (--verify)
# ---------------------------------------------------------------------------

def _validate_receiver_b_per_question_entry(
    q_ent: Mapping[str, Any],
    *,
    gold: str,
    cid: str,
    feat: str,
    an: str,
    require_avg_logit_winners: bool,
    verify_shift_letters: bool = False,
    require_shift_logits: bool = False,
) -> None:
    if not isinstance(q_ent, Mapping):
        raise ValueError(f"per_question[{feat!r}][{an!r}] must be an object for {cid!r}")
    sws = q_ent.get("shift_winners")
    scs = q_ent.get("shift_scores")
    sps = q_ent.get("shift_preds")
    if (
        not isinstance(sws, list) or len(sws) != 4
        or not isinstance(scs, list) or len(scs) != 4
        or not isinstance(sps, list) or len(sps) != 4
    ):
        raise ValueError(f"Invalid or missing length-4 shift details for {cid!r}/{feat!r}/{an!r}")
    for si in range(4):
        ws_i = sws[si]
        if (
            not isinstance(ws_i, list)
            or not (1 <= len(ws_i) <= 4)
            or len(set(ws_i)) != len(ws_i)
            or not all(q in QUADRANTS for q in ws_i)
        ):
            raise ValueError(f"shift_winners[{si}] invalid for {cid!r}/{feat!r}/{an!r}: {ws_i!r}")
        exp_si = (1.0 / len(ws_i)) if gold in ws_i else 0.0
        sc_si = scs[si]
        if (
            isinstance(sc_si, bool)
            or not isinstance(sc_si, (int, float))
            or not math.isfinite(float(sc_si))
            or not math.isclose(float(sc_si), exp_si, rel_tol=0.0, abs_tol=1e-12)
        ):
            raise ValueError(f"shift_scores[{si}] mismatch for {cid!r}/{feat!r}/{an!r}")
        exp_sp = ws_i[0] if len(ws_i) == 1 else None
        if sps[si] != exp_sp:
            raise ValueError(f"shift_preds[{si}] mismatch for {cid!r}/{feat!r}/{an!r}")
    if verify_shift_letters:
        s_lets = q_ent.get("shift_letters")
        if not isinstance(s_lets, list) or len(s_lets) != 4:
            raise ValueError(f"Invalid or missing length-4 shift_letters for {cid!r}/{feat!r}/{an!r}")
        for si in range(4):
            exp_let = None if sps[si] is None else SYMBOLS[(QUADRANTS.index(sps[si]) - si) % 4]
            if s_lets[si] != exp_let:
                raise ValueError(
                    f"shift_letters[{si}] mismatch for {cid!r}/{feat!r}/{an!r}: {s_lets[si]!r} vs {exp_let!r}"
                )

    tied = q_ent.get("tied")
    if type(tied) is not bool:
        raise ValueError(f"tied must be a strict bool for {cid!r}/{feat!r}/{an!r}: {tied!r}")
    sc_top = q_ent.get("score")
    if isinstance(sc_top, bool) or not isinstance(sc_top, (int, float)) or not math.isfinite(float(sc_top)):
        raise ValueError(f"Invalid score for {cid!r}/{feat!r}/{an!r}: {sc_top!r}")
    pred_q = q_ent.get("pred_quadrant")
    has_aw = "avg_logit_winners" in q_ent
    if require_avg_logit_winners and not has_aw:
        raise ValueError(f"Missing avg_logit_winners for {cid!r}/{feat!r}/{an!r}")
    if tied is False:
        if pred_q not in QUADRANTS:
            raise ValueError(f"pred_quadrant invalid when tied=False for {cid!r}/{feat!r}/{an!r}: {pred_q!r}")
        exp_sc_top = 1.0 if pred_q == gold else 0.0
        if not math.isclose(float(sc_top), exp_sc_top, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(
                f"score ({sc_top}) mismatch against pred_quadrant ({pred_q!r}) and gold ({gold!r}) for {cid!r}/{feat!r}/{an!r}"
            )
        if has_aw and q_ent["avg_logit_winners"] != [pred_q]:
            raise ValueError(
                f"avg_logit_winners mismatch when tied=False for {cid!r}/{feat!r}/{an!r}: "
                f"{q_ent['avg_logit_winners']!r} vs {[pred_q]!r}"
            )
    else:
        if pred_q is not None:
            raise ValueError(f"pred_quadrant must be None when tied=True for {cid!r}/{feat!r}/{an!r}: {pred_q!r}")
        if has_aw:
            aw = q_ent["avg_logit_winners"]
            if (
                not isinstance(aw, list)
                or not (2 <= len(aw) <= 4)
                or len(set(aw)) != len(aw)
                or not all(q in QUADRANTS for q in aw)
            ):
                raise ValueError(f"Invalid avg_logit_winners when tied=True for {cid!r}/{feat!r}/{an!r}: {aw!r}")
            exp_sc_top = (1.0 / len(aw)) if gold in aw else 0.0
            if not math.isclose(float(sc_top), exp_sc_top, rel_tol=0.0, abs_tol=1e-12):
                raise ValueError(
                    f"score ({sc_top}) mismatch against avg_logit_winners ({aw!r}) for {cid!r}/{feat!r}/{an!r}"
                )
        else:
            if not any(math.isclose(float(sc_top), v, rel_tol=0.0, abs_tol=1e-12) for v in (0.0, 0.5, 1.0 / 3.0, 0.25)):
                raise ValueError(f"Invalid tied score for {cid!r}/{feat!r}/{an!r}: {sc_top!r}")

    has_sl = "shift_logits" in q_ent
    if require_shift_logits and not has_sl:
        raise ValueError(f"Missing shift_logits for {cid!r}/{feat!r}/{an!r}")
    if has_sl:
        sl = q_ent["shift_logits"]
        if (
            not isinstance(sl, list)
            or len(sl) != 4
            or not all(
                isinstance(vec, list)
                and len(vec) == 4
                and all(not isinstance(x, bool) and isinstance(x, (int, float)) and math.isfinite(float(x)) for x in vec)
                for vec in sl
            )
        ):
            raise ValueError(f"Invalid shift_logits for {cid!r}/{feat!r}/{an!r}: {sl!r}")
        recomp = score_cyclic_shifts(sl, gold, include_shift_details=True)
        if sws != recomp["shift_winners"]:
            raise ValueError(f"shift_winners mismatch against shift_logits for {cid!r}/{feat!r}/{an!r}")
        if sps != recomp["shift_preds"]:
            raise ValueError(f"shift_preds mismatch against shift_logits for {cid!r}/{feat!r}/{an!r}")
        if verify_shift_letters and q_ent.get("shift_letters") != recomp["shift_letters"]:
            raise ValueError(f"shift_letters mismatch against shift_logits for {cid!r}/{feat!r}/{an!r}")
        if verify_shift_letters:
            if "shift_letter_winners" not in q_ent:
                raise ValueError(f"Missing shift_letter_winners for {cid!r}/{feat!r}/{an!r}")
            if q_ent["shift_letter_winners"] != recomp["shift_letter_winners"]:
                raise ValueError(f"shift_letter_winners mismatch against shift_logits for {cid!r}/{feat!r}/{an!r}")
        elif "shift_letter_winners" in q_ent and q_ent["shift_letter_winners"] != recomp["shift_letter_winners"]:
            raise ValueError(f"shift_letter_winners mismatch against shift_logits for {cid!r}/{feat!r}/{an!r}")
        if not all(
            math.isclose(float(a), float(b), rel_tol=0.0, abs_tol=1e-12)
            for a, b in zip(scs, recomp["shift_scores"])
        ):
            raise ValueError(f"shift_scores mismatch against shift_logits for {cid!r}/{feat!r}/{an!r}")
        if has_aw and q_ent["avg_logit_winners"] != recomp["avg_logit_winners"]:
            raise ValueError(f"avg_logit_winners mismatch against shift_logits for {cid!r}/{feat!r}/{an!r}")
        if pred_q != recomp["pred_quadrant"]:
            raise ValueError(f"pred_quadrant mismatch against shift_logits for {cid!r}/{feat!r}/{an!r}")
        if tied is not recomp["tied"]:
            raise ValueError(f"tied mismatch against shift_logits for {cid!r}/{feat!r}/{an!r}")
        if not math.isclose(float(sc_top), float(recomp["score"]), rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(f"score mismatch against shift_logits for {cid!r}/{feat!r}/{an!r}")


def _assert_nested_close(got: Any, exp: Any, label: str) -> None:
    if isinstance(exp, bool) or exp is None or isinstance(exp, (str, int)):
        if got != exp:
            raise ValueError(f"{label} mismatch: got {got!r}, expected {exp!r}")
    elif isinstance(exp, float):
        if isinstance(got, bool) or not isinstance(got, (int, float)) or not math.isclose(float(got), exp, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError(f"{label} mismatch: got {got!r}, expected {exp!r}")
    elif isinstance(exp, Mapping):
        if not isinstance(got, Mapping):
            raise ValueError(f"{label} expected mapping, got {type(got).__name__}")
        for k, v in exp.items():
            if k not in got:
                raise ValueError(f"{label} missing key {k!r}")
            _assert_nested_close(got[k], v, f"{label}.{k}")


def verify_receiver_input_summary(
    summary_path: Path,
    *,
    manifest_path: Path | None = None,
    models_json_path: Path | None = None,
) -> dict[str, Any]:
    meta, _ = _read_json_no_cr(summary_path, label=str(summary_path))
    if meta.get("schema_version") != RECEIVER_INPUT_SCHEMA_VERSION or meta.get("gate_verdict_allowed") is not False:
        raise ValueError(f"Expected {RECEIVER_INPUT_SCHEMA_VERSION} summary with gate_verdict_allowed=false")
    if meta.get("rounding_rule") != BOTTLENECK_ROUNDING_RULE:
        raise ValueError(f"Invalid rounding_rule: {meta.get('rounding_rule')!r}")
    if meta.get("m_bonferroni") != RECEIVER_INPUT_BONFERRONI_M:
        raise ValueError(f"Invalid m_bonferroni: {meta.get('m_bonferroni')!r}")
    der_seed = meta.get("derangement_seed")
    if type(der_seed) is not int:
        raise ValueError(f"Invalid derangement_seed: {der_seed!r}")

    total_v = meta.get("total_vram_bytes")
    peak_v = meta.get("peak_reserved_bytes")
    limit_v = meta.get("limit_bytes")
    if type(peak_v) is not int or type(limit_v) is not int or not (0 < peak_v <= limit_v):
        raise ValueError("Invalid peak_reserved_bytes or limit_bytes")
    if total_v is not None and (type(total_v) is not int or limit_v != (total_v * 85 // 100)):
        raise ValueError("limit_bytes does not equal total_vram_bytes * 85 // 100")

    catalog = load_models_catalog(models_json_path)
    mk = meta.get("model_key")
    if mk not in catalog or meta.get("model_sha256") != catalog[mk]["sha256"]:
        raise ValueError("model_sha256 mismatch against models_colab.json")
    rspec = _receiver_input_arm_spec_for_spec(catalog[mk], mk)
    if meta.get("reference_layer_1based") != rspec["reference_layer_1based"]:
        raise ValueError("reference_layer_1based mismatch against model spec")
    if meta.get("reference_signal_key") != rspec["reference_signal_key"]:
        raise ValueError("reference_signal_key mismatch against model spec")

    task = meta.get("task")
    if manifest_path is None:
        raise ValueError("manifest_path is required for verify_receiver_input_summary")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest file not found: {manifest_path}")
    _, m_entries, m_sha = load_colab_manifest(manifest_path, task_filter=task)
    if meta.get("manifest_sha256") != m_sha:
        raise ValueError("manifest_sha256 mismatch")
    eval_entries = sorted([e for e in m_entries if e["split"] == "v5_eval"], key=lambda x: x["child_id"])
    if not eval_entries:
        raise ValueError(f"No v5_eval entries found in manifest for task {task!r}")
    eval_by_cid = {e["child_id"]: e for e in eval_entries}
    expected_eval_meta: dict[str, tuple[str, str]] = {}
    for e in eval_entries:
        pid = e["parent_id"]
        if pid in expected_eval_meta:
            raise ValueError(f"Duplicate parent_id in manifest v5_eval for task {task!r}: {pid!r}")
        expected_eval_meta[pid] = (str(e["stratum"]), str(e.get("tier") or ""))

    exp_donors = build_cross_parent_derangement_map(eval_entries, seed=der_seed)
    exp_der_sha = _canonical_json_sha(exp_donors)
    if meta.get("derangement_map_sha256") != exp_der_sha:
        raise ValueError(
            f"derangement_map_sha256 mismatch: saved={meta.get('derangement_map_sha256')!r} vs recomputed={exp_der_sha!r}"
        )
    exp_donor_parent = {e["parent_id"]: eval_by_cid[exp_donors[e["child_id"]]]["parent_id"] for e in eval_entries}

    exp_id = meta.get("exp_id")
    if not isinstance(exp_id, str) or not exp_id:
        raise ValueError(f"Missing or invalid exp_id in summary.json: {exp_id!r}")
    scm = meta.get("start_conditions_met")
    if type(scm) is not bool:
        raise ValueError(f"start_conditions_met must be a strict bool, got {scm!r}")

    prereg_p = meta.get("prereg_path")
    if not isinstance(prereg_p, str) or not prereg_p.strip():
        raise ValueError("Missing or empty prereg_path in summary.json")
    prereg_file = Path(prereg_p)
    if not prereg_file.is_file():
        raise ValueError(f"Recorded prereg_path missing on disk: {prereg_p!r}")
    prereg_raw = prereg_file.read_bytes()
    if b"\r" in prereg_raw:
        raise ValueError("CR byte found in preregistration markdown")
    if meta.get("prereg_sha256") != _sha256_bytes(prereg_raw):
        raise ValueError("prereg_sha256 mismatch")
    prereg_text = prereg_raw.decode("utf-8")

    if m_sha not in prereg_text:
        raise ValueError("manifest_sha256 missing from preregistration markdown")
    if exp_der_sha not in prereg_text:
        raise ValueError("derangement_map_sha256 missing from preregistration markdown")
    if BOTTLENECK_ROUNDING_RULE not in prereg_text:
        raise ValueError("rounding_rule missing from preregistration markdown")
    declared_seed = _parse_prereg_positive_int_decls(prereg_text, "derangement_seed")
    if declared_seed != {der_seed}:
        raise ValueError(f"derangement_seed mismatch against preregistration markdown: {sorted(declared_seed)!r}")
    declared_m = (
        _parse_prereg_positive_int_decls(prereg_text, "bonferroni_m")
        | _parse_prereg_positive_int_decls(prereg_text, "m_bonferroni")
    )
    if declared_m != {RECEIVER_INPUT_BONFERRONI_M}:
        raise ValueError(f"m_bonferroni mismatch against preregistration markdown: {sorted(declared_m)!r}")
    for an in rspec["primary_arms"]:
        if an not in prereg_text:
            raise ValueError(f"Primary receiver-input arm ({an!r}) missing from preregistration markdown")

    start_check_path = summary_path.parent.parent / "dev_start_check.json"
    if not start_check_path.is_file():
        raise ValueError(f"Missing dev_start_check.json alongside summary exp/model dir: {start_check_path}")
    sc_doc, sc_sha = _read_json_no_cr(start_check_path, label=str(start_check_path))
    sc_adopted = _validate_start_check_doc(
        sc_doc, sc_sha=sc_sha, exp_id=exp_id, model_key=mk,
        manifest_sha=m_sha, task=task, prereg_text=prereg_text, require_adopted_true=False,
    )
    if sc_adopted != scm or meta.get("dev_start_check_sha256") != sc_sha:
        raise ValueError("dev_start_check.json adopted or SHA-256 mismatch")

    dev_sel_name = meta.get("dev_selection_file", "dev_receiver_input_selection.json")
    if not isinstance(dev_sel_name, str) or Path(dev_sel_name).name != dev_sel_name:
        raise ValueError(f"Invalid dev_selection_file reference: {dev_sel_name!r}")
    dev_sel_path = summary_path.parent / dev_sel_name
    if not dev_sel_path.is_file():
        raise ValueError(f"Missing dev_receiver_input_selection.json alongside summary: {dev_sel_path}")
    dev_sel, dev_sel_sha = _read_json_no_cr(dev_sel_path, label=str(dev_sel_path))
    if meta.get("dev_selection_sha256") != dev_sel_sha or dev_sel_sha not in prereg_text:
        raise ValueError("dev_receiver_input_selection.json SHA-256 mismatch or missing from preregistration markdown")
    if (
        dev_sel.get("protocol") != RECEIVER_INPUT_DEV_SELECTION_PROTOCOL
        or dev_sel.get("schema_version") != RECEIVER_INPUT_SCHEMA_VERSION
        or dev_sel.get("gate_verdict_allowed") is not False
        or dev_sel.get("exp_id") != exp_id
        or dev_sel.get("manifest_sha256") != m_sha
        or dev_sel.get("model_key") != mk
        or dev_sel.get("task") != task
        or dev_sel.get("reference_layer_1based") != rspec["reference_layer_1based"]
        or dev_sel.get("reference_signal_key") != rspec["reference_signal_key"]
    ):
        raise ValueError("dev_receiver_input_selection.json metadata mismatch")
    ds_sched = dev_sel.get("receiver_schedule_sha256")
    if not isinstance(ds_sched, str) or not ds_sched or meta.get("receiver_schedule_sha256") != ds_sched:
        raise ValueError("receiver_schedule_sha256 mismatch between summary.json and dev_receiver_input_selection.json")

    dev_n_images = sum(1 for e in m_entries if e["split"] == "dev")
    s1_dev = dev_sel.get("step1_self_embed_equivalence")
    if not isinstance(s1_dev, Mapping):
        raise ValueError("dev_receiver_input_selection.json missing step1_self_embed_equivalence")
    s1_dev_val = _validate_step1_equivalence_report(
        s1_dev, expected_n_images=dev_n_images, label="dev_receiver_input_selection.step1_self_embed_equivalence"
    )
    dev_arms_sel = dev_sel.get("arm_summaries_dev")
    if not isinstance(dev_arms_sel, Mapping):
        raise ValueError("dev_receiver_input_selection.json missing arm_summaries_dev")
    for s1_acc_key, arm_key in (
        ("self_inputs_embeds_accuracy", "pred16_self_embeds_to_b"),
        ("unsplit_pred16_text_accuracy", "pred16_text_to_b"),
    ):
        arm_obj = dev_arms_sel.get(arm_key)
        if not isinstance(arm_obj, Mapping) or "accuracy" not in arm_obj:
            raise ValueError(f"dev_receiver_input_selection.json missing arm_summaries_dev[{arm_key!r}].accuracy")
        _assert_nested_close(
            s1_dev_val[s1_acc_key], arm_obj["accuracy"], f"dev_receiver_input_selection.step1_self_embed_equivalence.{s1_acc_key}"
        )
    if (
        s1_dev_val["shift_level_answer_agreement_rate"] < RECEIVER_INPUT_STEP1_MIN_AGREEMENT
        or s1_dev_val["question_level_debiased_answer_agreement_rate"] < RECEIVER_INPUT_STEP1_MIN_AGREEMENT
    ):
        raise ValueError("dev_receiver_input_selection.json failed Step 1 >= 0.99 gate")

    exp_best, exp_swap = _select_best_continuous_arm(
        dev_sel.get("arm_summaries_dev", {}), dev_sel.get("mapper_train_metas", {})
    )
    if (
        meta.get("best_continuous_arm") != exp_best
        or meta.get("best_continuous_swapped_arm") != exp_swap
        or dev_sel.get("best_continuous_arm") != exp_best
        or dev_sel.get("best_continuous_swapped_arm") != exp_swap
        or exp_best not in prereg_text
        or exp_swap not in prereg_text
    ):
        raise ValueError("best_continuous_arm/swapped mismatch or missing from preregistration markdown")

    meta_alpha = meta.get("ridge_alpha")
    dev_sel_alpha = dev_sel.get("ridge_alpha")
    if (
        isinstance(meta_alpha, bool) or not isinstance(meta_alpha, (int, float)) or not math.isfinite(float(meta_alpha))
        or isinstance(dev_sel_alpha, bool) or not isinstance(dev_sel_alpha, (int, float)) or not math.isfinite(float(dev_sel_alpha))
        or not math.isclose(float(meta_alpha), float(dev_sel_alpha), rel_tol=0.0, abs_tol=1e-12)
    ):
        raise ValueError("ridge_alpha mismatch between summary.json and dev_receiver_input_selection.json")
    declared_alphas = {float(x) for x in re.findall(r"\bridge_alpha\s*[=:]\s*([0-9]+(?:\.[0-9]+)?)(?![0-9.])", prereg_text)}
    if len(declared_alphas) != 1 or not math.isclose(next(iter(declared_alphas)), float(meta_alpha), rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(f"ridge_alpha ({meta_alpha}) mismatch against preregistration markdown: {sorted(declared_alphas)!r}")

    meta_eval_bs = meta.get("eval_batch_size")
    if type(meta_eval_bs) is not int or meta_eval_bs < 1:
        raise ValueError(f"Invalid eval_batch_size in summary.json: {meta_eval_bs!r}")
    declared_eval_bs = _parse_prereg_positive_int_decls(prereg_text, "eval_batch_size")
    if len(declared_eval_bs) != 1 or declared_eval_bs != {meta_eval_bs}:
        raise ValueError(f"eval_batch_size ({meta_eval_bs}) missing or mismatch against preregistration markdown: {sorted(declared_eval_bs)!r}")
    if "recv_batch_size" in meta and meta.get("recv_batch_size") != meta_eval_bs:
        raise ValueError(
            f"recv_batch_size ({meta.get('recv_batch_size')!r}) must match eval_batch_size ({meta_eval_bs})"
        )

    ex_eval_path = summary_path.parent / "extract_summary_v5_eval.json"
    if not ex_eval_path.is_file():
        raise ValueError(f"extract_summary_v5_eval.json is missing alongside summary: {ex_eval_path}")
    ex_doc, _ = _read_json_no_cr(ex_eval_path, label=str(ex_eval_path))
    _verify_taint_aware_adoption(meta, ex_doc, str(ex_eval_path), start_conditions_met=scm)
    if ex_doc.get("gate_verdict_allowed") is not False:
        raise ValueError("extract_summary_v5_eval.json must have gate_verdict_allowed=false")
    if ex_doc.get("prereg_sha256") != meta.get("prereg_sha256"):
        raise ValueError(
            f"extract_summary_v5_eval.json prereg_sha256 mismatch: {ex_doc.get('prereg_sha256')!r} vs {meta.get('prereg_sha256')!r}"
        )
    for field, exp_val in (("exp_id", exp_id), ("model_key", mk), ("task", task), ("manifest_sha256", m_sha)):
        if ex_doc.get(field) != exp_val:
            raise ValueError(f"extract_summary_v5_eval.json {field} mismatch: {ex_doc.get(field)!r} vs {exp_val!r}")
    if ex_doc.get("signals_only") is True:
        if (
            ex_doc.get("gen_batch_size") is not None
            or ex_doc.get("actual_gen_batch_sizes") != {}
            or ex_doc.get("peak_generate_reserved_bytes") != 0
        ):
            raise ValueError("extract_summary_v5_eval.json signals_only metadata inconsistent")
    else:
        ex_gbs = ex_doc.get("gen_batch_size")
        if type(ex_gbs) is not int or ex_gbs < 1:
            raise ValueError(f"Invalid gen_batch_size in extract_summary_v5_eval.json: {ex_gbs!r}")
        planned_bs_hist = dict(sorted(
            (str(k), v)
            for k, v in Counter(len(chunk) for _, _, chunk, _ in _plan_generation_batches(eval_entries, ex_gbs) for _ in chunk).items()
        ))
        if ex_doc.get("actual_gen_batch_sizes") != planned_bs_hist:
            raise ValueError("extract_summary_v5_eval.json actual_gen_batch_sizes mismatch")

    for sha_key in ("continuous_mappers_sha256", "ridge_probe_sha256"):
        sv = meta.get(sha_key)
        if not isinstance(sv, str) or not sv or sv not in prereg_text or dev_sel.get(sha_key) != sv:
            raise ValueError(f"{sha_key} missing, mismatched against dev_receiver_input_selection.json, or absent from preregistration markdown")

    csv_name = meta.get("parents_csv")
    if not isinstance(csv_name, str) or Path(csv_name).name != csv_name:
        raise ValueError(f"Invalid parents_csv reference: {csv_name!r}")
    csv_path = summary_path.parent / csv_name
    csv_raw = csv_path.read_bytes()
    if b"\r" in csv_raw:
        raise ValueError("CR byte found in eval_parents.csv")
    csv_sha = _sha256_bytes(csv_raw)
    if meta.get("parents_csv_sha256") != csv_sha:
        raise ValueError("parents_csv_sha256 mismatch")
    with csv_path.open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("Empty eval_parents.csv")
    csv_pids = [r["parent_id"] for r in rows]
    if len(csv_pids) != len(set(csv_pids)) or set(csv_pids) != set(expected_eval_meta):
        raise ValueError("eval_parents.csv parent_id set mismatch against manifest v5_eval")
    for r in rows:
        pid = r["parent_id"]
        if (str(r["stratum"]), str(r.get("tier") or "")) != expected_eval_meta[pid]:
            raise ValueError(f"eval_parents.csv (stratum, tier) mismatch for {pid!r}")
        if r.get("donor_parent_id") != exp_donor_parent[pid]:
            raise ValueError(f"eval_parents.csv donor_parent_id mismatch for {pid!r}")

    det_name = meta.get("details_file")
    if not isinstance(det_name, str) or not det_name or Path(det_name).name != det_name:
        raise ValueError(f"Invalid details_file reference: {det_name!r}")
    det_doc, det_sha = _read_json_no_cr(summary_path.parent / det_name, label=det_name)
    if det_doc.get("gate_verdict_allowed") is not False or meta.get("details_sha256") != det_sha:
        raise ValueError("receiver_input_eval_details.json gate_verdict_allowed or SHA-256 mismatch")
    if det_doc.get("derangement_map_sha256") != exp_der_sha:
        raise ValueError("receiver_input_eval_details.json derangement_map_sha256 mismatch")
    if (
        det_doc.get("reference_layer_1based") != rspec["reference_layer_1based"]
        or det_doc.get("reference_signal_key") != rspec["reference_signal_key"]
    ):
        raise ValueError("receiver_input_eval_details.json reference layer/signal mismatch")
    d_imgs_by_cid = _index_verified_detail_images(
        det_doc.get("images"), eval_by_cid.keys(), label="receiver_input_eval_details.json",
    )
    raw_map: dict[str, Any] = {}
    rnd_map: dict[str, Any] = {}
    tx_records_by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    step1_eval_recs: dict[str, dict[tuple[str, str], Mapping[str, Any]]] = {
        "split": {}, "self": {}, "text": {},
    }
    expected_pq_arms = {"gold_quadrant", "pred16_split_ids_to_b", *rspec["all_arms"]}

    for e in eval_entries:
        cid = e["child_id"]
        im = d_imgs_by_cid[cid]
        if im.get("donor_child_id") != exp_donors[cid]:
            raise ValueError(f"receiver_input_eval_details.json donor_child_id mismatch for {cid!r}")
        raw_vals = im["raw_predicted_values"]
        rnd_vals = im["rounded_predicted_values"]
        raw_map[cid] = raw_vals
        rnd_map[cid] = rnd_vals
        exp_pt_txt, exp_rnd = build_numeric_table_text_from_values(raw_vals)
        if rnd_vals != exp_rnd:
            raise ValueError(f"rounded_predicted_values mismatch for {cid!r}")
        pt_obj = im["pred16_table"]
        if pt_obj.get("text") != exp_pt_txt:
            raise ValueError(f"pred16_table.text mismatch for {cid!r}")
        wire_txt = f"{JA_SENDER_HEADER}{exp_pt_txt}\n"
        if pt_obj.get("body_utf8_bytes") != len(exp_pt_txt.encode("utf-8")):
            raise ValueError(f"pred16_table.body_utf8_bytes mismatch for {cid!r}")
        if pt_obj.get("wire_utf8_bytes") != len(wire_txt.encode("utf-8")):
            raise ValueError(f"pred16_table.wire_utf8_bytes mismatch for {cid!r}")

        pq = im.get("per_question")
        if not isinstance(pq, Mapping) or set(pq.keys()) != set(FEATURES):
            raise ValueError(f"receiver_input_eval_details.json per_question feature keys mismatch for {cid!r}")
        for feat in FEATURES:
            fq = pq[feat]
            if not isinstance(fq, Mapping) or set(fq.keys()) != expected_pq_arms:
                raise ValueError(
                    f"receiver_input_eval_details.json per_question[{feat!r}] arm keys mismatch for {cid!r}: "
                    f"got {sorted(fq.keys()) if isinstance(fq, Mapping) else type(fq).__name__!r}"
                )
            gold = e["oracles"][feat]["argmax"]
            if fq.get("gold_quadrant") != gold:
                raise ValueError(f"per_question gold_quadrant mismatch for {cid!r}/{feat!r}")
            split_ent = fq["pred16_split_ids_to_b"]
            _validate_receiver_b_per_question_entry(
                split_ent, gold=gold, cid=cid, feat=feat, an="pred16_split_ids_to_b",
                require_avg_logit_winners=True, verify_shift_letters=True, require_shift_logits=True,
            )
            step1_eval_recs["split"][cid, feat] = split_ent
            for an in rspec["all_arms"]:
                q_ent = fq[an]
                if an == rspec["probe_direct_arm"]:
                    exp_sc, exp_ws = _tie_aware_score({q: float(raw_vals[feat][q]) for q in QUADRANTS}, gold)
                    if not math.isclose(float(q_ent["score"]), exp_sc, rel_tol=0.0, abs_tol=1e-12):
                        raise ValueError(f"probe direct score mismatch for {cid!r}/{feat!r}")
                    if q_ent.get("pred_quadrant") != (exp_ws[0] if len(exp_ws) == 1 else None):
                        raise ValueError(f"probe direct pred_quadrant mismatch for {cid!r}/{feat!r}")
                    if q_ent.get("tied") is not (len(exp_ws) > 1):
                        raise ValueError(f"probe direct tied flag mismatch for {cid!r}/{feat!r}")
                elif an == rspec["probe_rounded_arm"]:
                    exp_sc, exp_ws = _tie_aware_score({q: float(rnd_vals[feat][q]) for q in QUADRANTS}, gold)
                    if not math.isclose(float(q_ent["score"]), exp_sc, rel_tol=0.0, abs_tol=1e-12):
                        raise ValueError(f"probe rounded score mismatch for {cid!r}/{feat!r}")
                    if q_ent.get("pred_quadrant") != (exp_ws[0] if len(exp_ws) == 1 else None):
                        raise ValueError(f"probe rounded pred_quadrant mismatch for {cid!r}/{feat!r}")
                    if q_ent.get("tied") is not (len(exp_ws) > 1):
                        raise ValueError(f"probe rounded tied flag mismatch for {cid!r}/{feat!r}")
                else:
                    _validate_receiver_b_per_question_entry(
                        q_ent, gold=gold, cid=cid, feat=feat, an=an,
                        require_avg_logit_winners=True, verify_shift_letters=True, require_shift_logits=True,
                    )
                    if an == "pred16_self_embeds_to_b":
                        step1_eval_recs["self"][cid, feat] = q_ent
                    elif an == "pred16_text_to_b":
                        step1_eval_recs["text"][cid, feat] = q_ent
                rec_entry = {
                    "child_id": cid, "parent_id": e["parent_id"], "stratum": e["stratum"],
                    "tier": e.get("tier"), "feature": feat, "gold_quadrant": gold,
                    "score": float(q_ent["score"]), "pred_quadrant": q_ent.get("pred_quadrant"),
                    "tied": bool(q_ent["tied"]),
                }
                if an in rspec["receiver_b_arms"]:
                    rec_entry["avg_logit_winners"] = list(q_ent["avg_logit_winners"])
                    rec_entry["shift_preds"] = list(q_ent["shift_preds"])
                    rec_entry["shift_letters"] = list(q_ent["shift_letters"])
                    rec_entry["shift_scores"] = list(q_ent["shift_scores"])
                tx_records_by_arm[an].append(rec_entry)

    recomp_rnd = _compute_rounding_flip_diagnostics(raw_map, rnd_map, eval_entries)
    _assert_nested_close(
        meta.get("rounding_diagnostics"),
        {
            "total_questions": recomp_rnd["total_questions"],
            "rounding_argmax_changed_questions": recomp_rnd["rounding_argmax_changed_questions"],
            "rounding_induced_ties": recomp_rnd["rounding_induced_ties"],
        },
        "rounding_diagnostics",
    )
    _, exp_raw_ridge_metrics = _summarize_ridge_records_and_metrics(raw_map, eval_entries)
    _, exp_rnd_ridge_metrics = _summarize_ridge_records_and_metrics(rnd_map, eval_entries)
    _assert_nested_close(meta.get("eval_ridge_metrics"), exp_raw_ridge_metrics, "eval_ridge_metrics")
    _assert_nested_close(meta.get("eval_ridge_metrics_rounded_6dec"), exp_rnd_ridge_metrics, "eval_ridge_metrics_rounded_6dec")

    exp_p24 = compute_posthoc_24perm_assignment(raw_map, eval_entries)
    saved_p24 = meta.get("posthoc_24perm_assignment")
    if not isinstance(saved_p24, Mapping) or saved_p24.get("posthoc_not_receiver_b_score") is not True:
        raise ValueError("posthoc_24perm_assignment missing or posthoc_not_receiver_b_score != True")
    _assert_nested_close(
        saved_p24,
        {
            "posthoc_not_receiver_b_score": True,
            "images": exp_p24["images"],
            "questions": exp_p24["questions"],
            "overall_accuracy": exp_p24["overall_accuracy"],
            "per_feature_accuracy": exp_p24["per_feature_accuracy"],
            "tied_images": exp_p24["tied_images"],
        },
        "posthoc_24perm_assignment",
    )

    exp_dists = _compute_per_feature_and_overall_distributions(tx_records_by_arm, rspec["all_arms"])
    _assert_nested_close(meta.get("quadrant_and_letter_distributions"), exp_dists, "quadrant_and_letter_distributions")

    loo_saved = meta.get("loo_donor_expectation")
    if not isinstance(loo_saved, Mapping):
        raise ValueError("summary.json missing loo_donor_expectation mapping")
    for loo_arm in ("pred16_text_to_b", "pred16_linear_slots_to_b", "pred16_mlp_slots_to_b"):
        if loo_arm not in loo_saved:
            raise ValueError(f"loo_donor_expectation missing required arm {loo_arm!r}")
        exp_loo = _compute_loo_donor_expectation(tx_records_by_arm[loo_arm], eval_entries)
        _assert_nested_close(loo_saved.get(loo_arm), exp_loo, f"loo_donor_expectation.{loo_arm}")

    pm_saved = meta.get("probe_winner_match_diagnostics")
    if not isinstance(pm_saved, Mapping):
        raise ValueError("summary.json missing probe_winner_match_diagnostics mapping")
    for pm_arm in ("pred16_text_to_b", "pred16_self_embeds_to_b", "pred16_linear_slots_to_b", "pred16_mlp_slots_to_b"):
        if pm_arm not in pm_saved:
            raise ValueError(f"probe_winner_match_diagnostics missing required arm {pm_arm!r}")
        _assert_nested_close(
            pm_saved.get(pm_arm),
            _compute_probe_match_stats(tx_records_by_arm[pm_arm], raw_map),
            f"probe_winner_match_diagnostics.{pm_arm}",
        )

    strata = [r["stratum"] for r in rows]
    pids = [r["parent_id"] for r in rows]
    parent_by_arm: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    arm_cols = [c for c in rows[0].keys() if c not in ("parent_id", "stratum", "tier", "donor_parent_id")]
    for r in rows:
        pid = r["parent_id"]
        for c in arm_cols:
            parent_by_arm[c][pid] = {"mean_score": float(r[c]), "stratum": r["stratum"]}
    missing_csv_arms = sorted(set(rspec["all_arms"]) - set(parent_by_arm))
    if missing_csv_arms:
        raise ValueError(f"eval_parents.csv missing required receiver-input arms: {missing_csv_arms!r}")
    for an in arm_cols:
        if an not in tx_records_by_arm:
            raise ValueError(f"Arm {an!r} in eval_parents.csv missing from receiver_input_eval_details.json")
        tx_pmap = _parent_scores_from_records(tx_records_by_arm[an])
        for pid in pids:
            if not math.isclose(parent_by_arm[an][pid]["mean_score"], tx_pmap[pid]["mean_score"], rel_tol=0.0, abs_tol=1e-9):
                raise ValueError(f"eval_parents.csv vs receiver_input_eval_details.json mismatch for {an!r}/{pid!r}")

    diffs = _build_bottleneck_diffs(parent_by_arm, pids, diff_pairs=rspec["diff_pairs"])
    recomp_boot = stratified_paired_bootstrap_bonferroni(
        diffs, strata, primary_keys=rspec["primary_diff_keys"],
        draws=RECEIVER_INPUT_BOOTSTRAP_DRAWS, seed=RECEIVER_INPUT_BOOTSTRAP_SEED,
        m_bonferroni=RECEIVER_INPUT_BONFERRONI_M,
    )
    saved_boot = meta.get("bootstrap")
    if saved_boot != recomp_boot:
        raise ValueError("Recomputed receiver-input bootstrap CIs differ from saved summary.json")
    bonf_lo_k = saved_boot.get("bonf_lower_key")
    bonf_hi_k = saved_boot.get("bonf_upper_key")
    for dk, dinfo in saved_boot.get("differences", {}).items():
        mean_v, lo95, hi95 = float(dinfo["mean"]), float(dinfo["lower95"]), float(dinfo["upper95"])
        if not (all(math.isfinite(x) for x in (mean_v, lo95, hi95)) and -1.0 <= lo95 <= mean_v <= hi95 <= 1.0):
            raise ValueError(f"Invalid 95% CI bounds for {dk!r}")
        b_lo, b_hi = float(dinfo[bonf_lo_k]), float(dinfo[bonf_hi_k])
        if not (all(math.isfinite(x) for x in (b_lo, b_hi)) and -1.0 <= b_lo <= mean_v <= b_hi <= 1.0):
            raise ValueError(f"Invalid Bonferroni CI bounds for {dk!r}")

    arms_meta = meta.get("arms")
    if not isinstance(arms_meta, dict) or not all(a in arms_meta for a in rspec["all_arms"]):
        raise ValueError(
            f"summary.json missing required receiver-input arms: "
            f"{sorted(set(rspec['all_arms']) - set(arms_meta or {}))!r}"
        )
    for aname, ainfo in arms_meta.items():
        if aname not in parent_by_arm:
            raise ValueError(f"Arm {aname!r} missing from eval_parents.csv")
        exp_mean = sum(parent_by_arm[aname][p]["mean_score"] for p in pids) / len(pids)
        if not math.isclose(float(ainfo["parent_mean_accuracy"]), exp_mean, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError(f"parent_mean_accuracy mismatch for {aname!r}")
        if not math.isclose(float(ainfo["accuracy"]), exp_mean, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError(f"accuracy mismatch for {aname!r}")

    s1_ev_raw = meta.get("step1_self_embed_equivalence_eval")
    if not isinstance(s1_ev_raw, Mapping):
        raise ValueError("summary.json missing step1_self_embed_equivalence_eval")
    if "step1_self_embed_equivalence" in meta and meta.get("step1_self_embed_equivalence") != s1_ev_raw:
        raise ValueError("summary.json step1_self_embed_equivalence mismatches step1_self_embed_equivalence_eval")
    s1_ev = _validate_step1_equivalence_report(
        s1_ev_raw, expected_n_images=len(eval_entries), label="step1_self_embed_equivalence_eval"
    )
    tq = len(eval_entries) * len(FEATURES)
    recomp_shift_agree = 0
    recomp_q_agree = 0
    recomp_unsplit_q_agree = 0
    recomp_4sym_max = 0.0
    recomp_split_sum = 0.0
    recomp_self_sum = 0.0
    recomp_unsplit_sum = 0.0
    for e in eval_entries:
        cid = e["child_id"]
        for feat in FEATURES:
            sp_e = step1_eval_recs["split"][cid, feat]
            se_e = step1_eval_recs["self"][cid, feat]
            tx_e = step1_eval_recs["text"][cid, feat]
            sp_sl = sp_e["shift_logits"]
            se_sl = se_e["shift_logits"]
            for si in range(4):
                if sp_e["shift_winners"][si] == se_e["shift_winners"][si]:
                    recomp_shift_agree += 1
                for sym_i in range(4):
                    diff_v = abs(float(sp_sl[si][sym_i]) - float(se_sl[si][sym_i]))
                    if diff_v > recomp_4sym_max:
                        recomp_4sym_max = diff_v
            if sp_e["avg_logit_winners"] == se_e["avg_logit_winners"]:
                recomp_q_agree += 1
            if tx_e["avg_logit_winners"] == se_e["avg_logit_winners"]:
                recomp_unsplit_q_agree += 1
            recomp_split_sum += float(sp_e["score"])
            recomp_self_sum += float(se_e["score"])
            recomp_unsplit_sum += float(tx_e["score"])
    recomp_split_acc = recomp_split_sum / max(1, tq)
    recomp_self_acc = recomp_self_sum / max(1, tq)
    recomp_unsplit_acc = recomp_unsplit_sum / max(1, tq)
    if s1_ev["shift_level_answer_agreement_count"] != recomp_shift_agree:
        raise ValueError(
            f"step1_self_embed_equivalence_eval.shift_level_answer_agreement_count mismatch: "
            f"{s1_ev['shift_level_answer_agreement_count']} vs {recomp_shift_agree}"
        )
    if s1_ev["question_level_debiased_answer_agreement_count"] != recomp_q_agree:
        raise ValueError(
            f"step1_self_embed_equivalence_eval.question_level_debiased_answer_agreement_count mismatch: "
            f"{s1_ev['question_level_debiased_answer_agreement_count']} vs {recomp_q_agree}"
        )
    if s1_ev["unsplit_vs_self_embeds_question_agreement_count"] != recomp_unsplit_q_agree:
        raise ValueError(
            f"step1_self_embed_equivalence_eval.unsplit_vs_self_embeds_question_agreement_count mismatch: "
            f"{s1_ev['unsplit_vs_self_embeds_question_agreement_count']} vs {recomp_unsplit_q_agree}"
        )
    recorded_max = float(s1_ev["split_ids_vs_self_embeds_max_abs_logit_diff"])
    if (recorded_max == 0.0 and recomp_4sym_max > 0.0) or (
        recorded_max > 0.0 and recomp_4sym_max > recorded_max + 1e-6
    ):
        raise ValueError(
            f"step1_self_embed_equivalence_eval 4-symbol shift_logits max abs diff "
            f"({recomp_4sym_max!r}) exceeds recorded split_ids_vs_self_embeds_max_abs_logit_diff "
            f"({recorded_max!r})"
        )
    for ak, recomp_v in (
        ("split_input_ids_accuracy", recomp_split_acc),
        ("self_inputs_embeds_accuracy", recomp_self_acc),
        ("unsplit_pred16_text_accuracy", recomp_unsplit_acc),
    ):
        if not math.isclose(s1_ev[ak], recomp_v, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(
                f"step1_self_embed_equivalence_eval.{ak} mismatch: {s1_ev[ak]!r} vs {recomp_v!r}"
            )
    _assert_nested_close(
        s1_ev["self_inputs_embeds_accuracy"],
        arms_meta["pred16_self_embeds_to_b"]["accuracy"],
        "step1_self_embed_equivalence_eval.self_inputs_embeds_accuracy",
    )
    _assert_nested_close(
        s1_ev["unsplit_pred16_text_accuracy"],
        arms_meta["pred16_text_to_b"]["accuracy"],
        "step1_self_embed_equivalence_eval.unsplit_pred16_text_accuracy",
    )

    return {
        "verified": True,
        "schema_version": RECEIVER_INPUT_SCHEMA_VERSION,
        "gate_verdict_allowed": False,
        "model_key": mk,
        "task": task,
        "reference_layer_1based": rspec["reference_layer_1based"],
        "reference_signal_key": rspec["reference_signal_key"],
        "parents": len(rows),
        "m_bonferroni": RECEIVER_INPUT_BONFERRONI_M,
        "parents_csv_sha256": csv_sha,
        "has_crlf": False,
    }


def verify_bottleneck_summary(
    summary_path: Path,
    *,
    manifest_path: Path | None = None,
    models_json_path: Path | None = None,
) -> dict[str, Any]:
    meta, _ = _read_json_no_cr(summary_path, label=str(summary_path))
    if meta.get("schema_version") != BOTTLENECK_SCHEMA_VERSION or meta.get("gate_verdict_allowed") is not False:
        raise ValueError(f"Expected {BOTTLENECK_SCHEMA_VERSION} summary with gate_verdict_allowed=false")
    if meta.get("rounding_rule") != BOTTLENECK_ROUNDING_RULE:
        raise ValueError(f"Invalid rounding_rule: {meta.get('rounding_rule')!r}")
    if meta.get("m_bonferroni") != BOTTLENECK_BONFERRONI_M:
        raise ValueError(f"Invalid m_bonferroni: {meta.get('m_bonferroni')!r}")
    der_seed = meta.get("derangement_seed")
    if type(der_seed) is not int:
        raise ValueError(f"Invalid derangement_seed: {der_seed!r}")

    total_v = meta.get("total_vram_bytes")
    peak_v = meta.get("peak_reserved_bytes")
    limit_v = meta.get("limit_bytes")
    if type(peak_v) is not int or type(limit_v) is not int or not (0 < peak_v <= limit_v):
        raise ValueError("Invalid peak_reserved_bytes or limit_bytes")
    if total_v is not None and (type(total_v) is not int or limit_v != (total_v * 85 // 100)):
        raise ValueError("limit_bytes does not equal total_vram_bytes * 85 // 100")

    catalog = load_models_catalog(models_json_path)
    mk = meta.get("model_key")
    if mk not in catalog or meta.get("model_sha256") != catalog[mk]["sha256"]:
        raise ValueError("model_sha256 mismatch against models_colab.json")
    bspec = _bottleneck_arm_spec_for_spec(catalog[mk], mk)
    ref_layer = bspec["reference_layer_1based"]
    ref_sig_key = bspec["reference_signal_key"]
    probe_direct_arm = bspec["probe_direct_arm"]
    probe_rounded_arm = bspec["probe_rounded_arm"]
    pred_table_arm = bspec["pred_table_arm"]
    slot_linear_arm = bspec["slot_linear_arm"]
    if "reference_layer_1based" in meta and meta.get("reference_layer_1based") != ref_layer:
        raise ValueError("reference_layer_1based mismatch against model spec")
    if "reference_signal_key" in meta and meta.get("reference_signal_key") != ref_sig_key:
        raise ValueError("reference_signal_key mismatch against model spec")

    task = meta.get("task")
    if manifest_path is None:
        raise ValueError("manifest_path is required for verify_bottleneck_summary")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest file not found: {manifest_path}")
    _, m_entries, m_sha = load_colab_manifest(manifest_path, task_filter=task)
    if meta.get("manifest_sha256") != m_sha:
        raise ValueError("manifest_sha256 mismatch")
    eval_entries = sorted([e for e in m_entries if e["split"] == "v5_eval"], key=lambda x: x["child_id"])
    if not eval_entries:
        raise ValueError(f"No v5_eval entries found in manifest for task {task!r}")
    eval_by_cid = {e["child_id"]: e for e in eval_entries}
    expected_eval_meta: dict[str, tuple[str, str]] = {}
    for e in eval_entries:
        pid = e["parent_id"]
        if pid in expected_eval_meta:
            raise ValueError(f"Duplicate parent_id in manifest v5_eval for task {task!r}: {pid!r}")
        expected_eval_meta[pid] = (str(e["stratum"]), str(e.get("tier") or ""))

    exp_donors = build_cross_parent_derangement_map(eval_entries, seed=der_seed)
    exp_der_sha = _canonical_json_sha(exp_donors)
    if meta.get("derangement_map_sha256") != exp_der_sha:
        raise ValueError(
            f"derangement_map_sha256 mismatch: saved={meta.get('derangement_map_sha256')!r} vs recomputed={exp_der_sha!r}"
        )
    exp_donor_parent = {e["parent_id"]: eval_by_cid[exp_donors[e["child_id"]]]["parent_id"] for e in eval_entries}

    exp_id = meta.get("exp_id")
    if not isinstance(exp_id, str) or not exp_id:
        raise ValueError(f"Missing or invalid exp_id in summary.json: {exp_id!r}")
    scm = meta.get("start_conditions_met")
    if type(scm) is not bool:
        raise ValueError(f"start_conditions_met must be a strict bool, got {scm!r}")

    prereg_p = meta.get("prereg_path")
    if not isinstance(prereg_p, str) or not prereg_p.strip():
        raise ValueError("Missing or empty prereg_path in summary.json")
    prereg_file = Path(prereg_p)
    if not prereg_file.is_file():
        raise ValueError(f"Recorded prereg_path missing on disk: {prereg_p!r}")
    prereg_raw = prereg_file.read_bytes()
    if b"\r" in prereg_raw:
        raise ValueError("CR byte found in preregistration markdown")
    if meta.get("prereg_sha256") != _sha256_bytes(prereg_raw):
        raise ValueError("prereg_sha256 mismatch")
    prereg_text = prereg_raw.decode("utf-8")

    if m_sha not in prereg_text:
        raise ValueError("manifest_sha256 missing from preregistration markdown")
    if exp_der_sha not in prereg_text:
        raise ValueError("derangement_map_sha256 missing from preregistration markdown")
    if BOTTLENECK_ROUNDING_RULE not in prereg_text:
        raise ValueError("rounding_rule missing from preregistration markdown")
    declared_seed = _parse_prereg_positive_int_decls(prereg_text, "derangement_seed")
    if declared_seed != {der_seed}:
        raise ValueError(f"derangement_seed mismatch against preregistration markdown: {sorted(declared_seed)!r}")
    declared_m = (
        _parse_prereg_positive_int_decls(prereg_text, "bonferroni_m")
        | _parse_prereg_positive_int_decls(prereg_text, "m_bonferroni")
    )
    if declared_m != {BOTTLENECK_BONFERRONI_M}:
        raise ValueError(f"m_bonferroni mismatch against preregistration markdown: {sorted(declared_m)!r}")
    for an in bspec["primary_arms"]:
        if an not in prereg_text:
            raise ValueError(f"Primary bottleneck arm ({an!r}) missing from preregistration markdown")

    start_check_path = summary_path.parent.parent / "dev_start_check.json"
    if not start_check_path.is_file():
        raise ValueError(f"Missing dev_start_check.json alongside summary exp/model dir: {start_check_path}")
    sc_doc, sc_sha = _read_json_no_cr(start_check_path, label=str(start_check_path))
    sc_adopted = _validate_start_check_doc(
        sc_doc, sc_sha=sc_sha, exp_id=exp_id, model_key=mk,
        manifest_sha=m_sha, task=task, prereg_text=prereg_text, require_adopted_true=False,
    )
    if sc_adopted != scm:
        raise ValueError(f"start_conditions_met ({scm!r}) mismatch against dev_start_check.json ({sc_adopted!r})")
    if meta.get("dev_start_check_sha256") != sc_sha:
        raise ValueError(
            f"dev_start_check_sha256 mismatch: saved={meta.get('dev_start_check_sha256')!r} vs disk={sc_sha!r}"
        )

    dev_sel_name = meta.get("dev_selection_file", "dev_bottleneck_selection.json")
    if not isinstance(dev_sel_name, str) or Path(dev_sel_name).name != dev_sel_name:
        raise ValueError(f"Invalid dev_selection_file reference: {dev_sel_name!r}")
    dev_sel_path = summary_path.parent / dev_sel_name
    if not dev_sel_path.is_file():
        raise ValueError(f"Missing dev_bottleneck_selection.json alongside summary: {dev_sel_path}")
    dev_sel, dev_sel_sha = _read_json_no_cr(dev_sel_path, label=str(dev_sel_path))
    if meta.get("dev_selection_sha256") != dev_sel_sha or dev_sel_sha not in prereg_text:
        raise ValueError("dev_bottleneck_selection.json SHA-256 mismatch or missing from preregistration markdown")
    if (dev_sel.get("protocol") != BOTTLENECK_DEV_SELECTION_PROTOCOL
            or dev_sel.get("gate_verdict_allowed") is not False
            or dev_sel.get("exp_id") != exp_id
            or dev_sel.get("manifest_sha256") != m_sha
            or dev_sel.get("model_key") != mk
            or dev_sel.get("task") != task):
        raise ValueError("dev_bottleneck_selection.json metadata mismatch")
    if "reference_layer_1based" in dev_sel and dev_sel.get("reference_layer_1based") != ref_layer:
        raise ValueError("dev_bottleneck_selection.json reference_layer_1based mismatch")
    if "reference_signal_key" in dev_sel and dev_sel.get("reference_signal_key") != ref_sig_key:
        raise ValueError("dev_bottleneck_selection.json reference_signal_key mismatch")

    meta_alpha = meta.get("ridge_alpha")
    if isinstance(meta_alpha, bool) or not isinstance(meta_alpha, (int, float)) or not math.isfinite(float(meta_alpha)):
        raise ValueError(f"Invalid ridge_alpha in summary.json: {meta_alpha!r}")
    dev_sel_alpha = dev_sel.get("ridge_alpha")
    if isinstance(dev_sel_alpha, bool) or not isinstance(dev_sel_alpha, (int, float)) or not math.isfinite(float(dev_sel_alpha)):
        raise ValueError(f"Invalid ridge_alpha in dev_bottleneck_selection.json: {dev_sel_alpha!r}")
    if not math.isclose(float(meta_alpha), float(dev_sel_alpha), rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(f"ridge_alpha mismatch between summary.json ({meta_alpha}) and dev_bottleneck_selection.json ({dev_sel_alpha})")
    declared_alphas = {float(x) for x in re.findall(r"\bridge_alpha\s*[=:]\s*([0-9]+(?:\.[0-9]+)?)(?![0-9.])", prereg_text)}
    if len(declared_alphas) != 1 or not math.isclose(next(iter(declared_alphas)), float(meta_alpha), rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(f"ridge_alpha ({meta_alpha}) mismatch against preregistration markdown: {sorted(declared_alphas)!r}")

    meta_eval_bs = meta.get("eval_batch_size")
    if type(meta_eval_bs) is not int or meta_eval_bs < 1:
        raise ValueError(f"Invalid eval_batch_size in summary.json: {meta_eval_bs!r}")
    declared_eval_bs = _parse_prereg_positive_int_decls(prereg_text, "eval_batch_size")
    if len(declared_eval_bs) != 1 or declared_eval_bs != {meta_eval_bs}:
        raise ValueError(f"eval_batch_size ({meta_eval_bs}) missing or mismatch against preregistration markdown: {sorted(declared_eval_bs)!r}")

    declared_gen_bs = _parse_prereg_positive_int_decls(prereg_text, "gen_batch_size")
    if len(declared_gen_bs) > 1:
        raise ValueError(f"Conflicting gen_batch_size declarations in preregistration markdown: {sorted(declared_gen_bs)!r}")
    meta_gen_bs = meta.get("gen_batch_size")
    if meta_gen_bs is not None:
        if type(meta_gen_bs) is not int or meta_gen_bs < 1:
            raise ValueError(f"Invalid gen_batch_size in summary.json: {meta_gen_bs!r}")
        if declared_gen_bs and declared_gen_bs != {meta_gen_bs}:
            raise ValueError(f"gen_batch_size ({meta_gen_bs}) mismatch against preregistration markdown: {sorted(declared_gen_bs)!r}")
    ex_eval_path = summary_path.parent / "extract_summary_v5_eval.json"
    if not ex_eval_path.is_file():
        raise ValueError(
            f"extract_summary_v5_eval.json is missing alongside summary: {ex_eval_path}"
        )
    ex_doc, _ = _read_json_no_cr(ex_eval_path, label=str(ex_eval_path))
    _verify_taint_aware_adoption(meta, ex_doc, str(ex_eval_path), start_conditions_met=scm)
    if ex_doc.get("gate_verdict_allowed") is not False:
        raise ValueError("extract_summary_v5_eval.json must have gate_verdict_allowed=false")
    if ex_doc.get("prereg_sha256") != meta.get("prereg_sha256"):
        raise ValueError(
            f"extract_summary_v5_eval.json prereg_sha256 mismatch: "
            f"{ex_doc.get('prereg_sha256')!r} vs {meta.get('prereg_sha256')!r}"
        )
    for field, exp_val in (
        ("exp_id", exp_id), ("model_key", mk), ("task", task), ("manifest_sha256", m_sha),
    ):
        if ex_doc.get(field) != exp_val:
            raise ValueError(
                f"extract_summary_v5_eval.json {field} mismatch: {ex_doc.get(field)!r} vs {exp_val!r}"
            )
    ex_gbs = ex_doc.get("gen_batch_size")
    if type(ex_gbs) is not int or ex_gbs < 1:
        raise ValueError(f"Invalid gen_batch_size in extract_summary_v5_eval.json: {ex_gbs!r}")
    if meta_gen_bs is not None and ex_gbs != meta_gen_bs:
        raise ValueError(f"gen_batch_size mismatch: summary.json ({meta_gen_bs}) vs extract_summary_v5_eval.json ({ex_gbs})")
    if declared_gen_bs and declared_gen_bs != {ex_gbs}:
        raise ValueError(f"extract_summary_v5_eval.json gen_batch_size ({ex_gbs}) mismatch against preregistration markdown: {sorted(declared_gen_bs)!r}")
    planned_bs_hist = dict(sorted(
        (str(k), v)
        for k, v in Counter(len(chunk) for _, _, chunk, _ in _plan_generation_batches(eval_entries, ex_gbs) for _ in chunk).items()
    ))
    if ex_doc.get("actual_gen_batch_sizes") != planned_bs_hist:
        raise ValueError(
            f"extract_summary_v5_eval.json actual_gen_batch_sizes mismatch: "
            f"{ex_doc.get('actual_gen_batch_sizes')!r} vs planned {planned_bs_hist!r}"
        )

    for sha_key in ("adapters_sha256", "ridge_probe_sha256"):
        sv = meta.get(sha_key)
        if not isinstance(sv, str) or not sv or sv not in prereg_text or dev_sel.get(sha_key) != sv:
            raise ValueError(f"{sha_key} missing, mismatched against dev_bottleneck_selection.json, or absent from preregistration markdown")

    csv_name = meta.get("parents_csv")
    if not isinstance(csv_name, str) or Path(csv_name).name != csv_name:
        raise ValueError(f"Invalid parents_csv reference: {csv_name!r}")
    csv_path = summary_path.parent / csv_name
    csv_raw = csv_path.read_bytes()
    if b"\r" in csv_raw:
        raise ValueError("CR byte found in eval_parents.csv")
    csv_sha = _sha256_bytes(csv_raw)
    if meta.get("parents_csv_sha256") != csv_sha:
        raise ValueError("parents_csv_sha256 mismatch")
    with csv_path.open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("Empty eval_parents.csv")
    csv_pids = [r["parent_id"] for r in rows]
    if len(csv_pids) != len(set(csv_pids)) or set(csv_pids) != set(expected_eval_meta):
        raise ValueError("eval_parents.csv parent_id set mismatch against manifest v5_eval")
    for r in rows:
        pid = r["parent_id"]
        if (str(r["stratum"]), str(r.get("tier") or "")) != expected_eval_meta[pid]:
            raise ValueError(f"eval_parents.csv (stratum, tier) mismatch for {pid!r}")
        if r.get("donor_parent_id") != exp_donor_parent[pid]:
            raise ValueError(f"eval_parents.csv donor_parent_id mismatch for {pid!r}")

    msg_name = meta.get("message_stats_file")
    if not isinstance(msg_name, str) or not msg_name or Path(msg_name).name != msg_name:
        raise ValueError(f"Invalid message_stats_file reference: {msg_name!r}")
    msg_doc, msg_sha = _read_json_no_cr(summary_path.parent / msg_name, label=msg_name)
    if msg_doc.get("gate_verdict_allowed") is not False or meta.get("message_stats_sha256") != msg_sha:
        raise ValueError("message_stats.json gate_verdict_allowed or SHA-256 mismatch")
    for field, exp_val in (
        ("exp_id", exp_id), ("model_key", mk), ("task", task), ("ja_scorer_version", meta.get("ja_scorer_version")),
    ):
        if msg_doc.get(field) != exp_val:
            raise ValueError(f"message_stats.json {field} mismatch: {msg_doc.get(field)!r} vs {exp_val!r}")

    trans_name = meta.get("transmitted_messages_file")
    if not isinstance(trans_name, str) or not trans_name or Path(trans_name).name != trans_name:
        raise ValueError(f"Invalid transmitted_messages_file reference: {trans_name!r}")
    trans_doc, trans_sha = _read_json_no_cr(summary_path.parent / trans_name, label=trans_name)
    if trans_doc.get("gate_verdict_allowed") is not False or meta.get("transmitted_messages_sha256") != trans_sha:
        raise ValueError("transmitted_messages_eval.json gate_verdict_allowed or SHA-256 mismatch")
    if trans_doc.get("derangement_map_sha256") != exp_der_sha:
        raise ValueError("transmitted_messages_eval.json derangement_map_sha256 mismatch")
    t_imgs_by_cid = _index_verified_detail_images(
        trans_doc.get("images"), eval_by_cid.keys(), label="transmitted_messages_eval.json",
    )
    raw_map: dict[str, Any] = {}
    rnd_map: dict[str, Any] = {}
    tx_text_arms = ("structured_ja_2048", pred_table_arm, "oracle_numeric_table_to_b")
    tx_text_buckets: dict[str, list[dict[str, Any]]] = {a: [] for a in tx_text_arms}
    tx_prompt_lens: dict[str, list[int]] = {a: [] for a in tx_text_arms}
    tx_records_by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    expected_pq_keys = {"gold_quadrant", *bspec["all_arms"]}
    for e in eval_entries:
        cid = e["child_id"]
        im = t_imgs_by_cid[cid]
        if im.get("donor_child_id") != exp_donors[cid]:
            raise ValueError(f"transmitted_messages_eval.json donor_child_id mismatch for {cid!r}")
        raw_vals = im["raw_predicted_values"]
        rnd_vals = im["rounded_predicted_values"]
        raw_map[cid] = raw_vals
        rnd_map[cid] = rnd_vals
        exp_pt_txt, exp_rnd = build_numeric_table_text_from_values(raw_vals)
        if rnd_vals != exp_rnd:
            raise ValueError(f"rounded_predicted_values mismatch against raw_predicted_values for {cid!r}")
        if im[pred_table_arm]["text"] != exp_pt_txt:
            raise ValueError(f"{pred_table_arm} text mismatch against raw_predicted_values for {cid!r}")
        exp_ot_txt = build_numeric_table_text(e["oracles"])
        if im["oracle_numeric_table_to_b"]["text"] != exp_ot_txt:
            raise ValueError(f"oracle_numeric_table_to_b text mismatch against manifest oracles for {cid!r}")
        for t_arm in tx_text_arms:
            t_obj = im[t_arm]
            txt = t_obj["text"]
            wire = f"{JA_SENDER_HEADER}{txt}\n" if txt else ""
            if t_obj["body_utf8_bytes"] != len(txt.encode("utf-8")):
                raise ValueError(f"body_utf8_bytes mismatch for {cid}/{t_arm}")
            if t_obj["wire_utf8_bytes"] != len(wire.encode("utf-8")):
                raise ValueError(f"wire_utf8_bytes mismatch for {cid}/{t_arm}")
            exp_wr = audit_japanese_text_winner_recovery(txt, e["oracles"])
            if t_obj.get("ja_winner_recovery_v6") != exp_wr:
                raise ValueError(f"ja_winner_recovery_v6 mismatch for {cid}/{t_arm}")
            tx_text_buckets[t_arm].append({"child_id": cid, **t_obj})
            if isinstance(t_obj.get("receiver_total_prompt_tokens"), list):
                tx_prompt_lens[t_arm].extend(int(x) for x in t_obj["receiver_total_prompt_tokens"])

        pq = im.get("per_question")
        if not isinstance(pq, Mapping) or set(pq.keys()) != set(FEATURES):
            raise ValueError(f"transmitted_messages_eval.json per_question feature keys mismatch for {cid!r}")
        for feat in FEATURES:
            fq = pq.get(feat)
            if not isinstance(fq, Mapping) or set(fq.keys()) != expected_pq_keys:
                raise ValueError(
                    f"per_question[{feat!r}] arm keys mismatch for {cid!r}: "
                    f"got {sorted(fq.keys()) if isinstance(fq, Mapping) else type(fq).__name__!r}"
                )
            gold = e["oracles"][feat]["argmax"]
            if fq.get("gold_quadrant") != gold:
                raise ValueError(f"per_question gold_quadrant mismatch for {cid!r}/{feat!r}")
            for an in bspec["all_arms"]:
                q_ent = fq[an]
                if an == probe_direct_arm:
                    exp_sc, exp_ws = _tie_aware_score({q: float(raw_vals[feat][q]) for q in QUADRANTS}, gold)
                    if not math.isclose(float(q_ent["score"]), exp_sc, rel_tol=0.0, abs_tol=1e-12):
                        raise ValueError(f"probe direct score mismatch for {cid!r}/{feat!r}")
                    if q_ent.get("pred_quadrant") != (exp_ws[0] if len(exp_ws) == 1 else None):
                        raise ValueError(f"probe direct pred_quadrant mismatch for {cid!r}/{feat!r}")
                    if q_ent.get("tied") is not (len(exp_ws) > 1):
                        raise ValueError(f"probe direct tied mismatch for {cid!r}/{feat!r}")
                elif an == probe_rounded_arm:
                    exp_sc, exp_ws = _tie_aware_score({q: float(rnd_vals[feat][q]) for q in QUADRANTS}, gold)
                    if not math.isclose(float(q_ent["score"]), exp_sc, rel_tol=0.0, abs_tol=1e-12):
                        raise ValueError(f"probe rounded score mismatch for {cid!r}/{feat!r}")
                    if q_ent.get("pred_quadrant") != (exp_ws[0] if len(exp_ws) == 1 else None):
                        raise ValueError(f"probe rounded pred_quadrant mismatch for {cid!r}/{feat!r}")
                    if q_ent.get("tied") is not (len(exp_ws) > 1):
                        raise ValueError(f"probe rounded tied mismatch for {cid!r}/{feat!r}")
                else:
                    _validate_receiver_b_per_question_entry(
                        q_ent, gold=gold, cid=cid, feat=feat, an=an,
                        require_avg_logit_winners=False, verify_shift_letters=False,
                    )
                rec_entry = {
                    "child_id": cid, "parent_id": e["parent_id"], "stratum": e["stratum"],
                    "tier": e.get("tier"), "feature": feat, "gold_quadrant": gold,
                    "score": float(q_ent["score"]), "pred_quadrant": q_ent.get("pred_quadrant"),
                    "tied": bool(q_ent.get("tied", False)),
                }
                if isinstance(q_ent.get("avg_logit_winners"), list):
                    rec_entry["avg_logit_winners"] = list(q_ent["avg_logit_winners"])
                if isinstance(q_ent.get("shift_preds"), list):
                    rec_entry["shift_preds"] = q_ent["shift_preds"]
                if isinstance(q_ent.get("shift_scores"), list):
                    rec_entry["shift_scores"] = q_ent["shift_scores"]
                tx_records_by_arm[an].append(rec_entry)

    recomp_rnd = _compute_rounding_flip_diagnostics(raw_map, rnd_map, eval_entries)
    sdd = meta.get("stage_drop_diagnostics", {})
    if sdd.get("rounding_argmax_changed_questions") != recomp_rnd["rounding_argmax_changed_questions"]:
        raise ValueError("Recomputed rounding_argmax_changed_questions mismatch")
    if sdd.get("rounding_induced_ties") != recomp_rnd["rounding_induced_ties"]:
        raise ValueError("Recomputed rounding_induced_ties mismatch")

    for t_arm in tx_text_arms:
        exp_ms, exp_wa = _summarize_bottleneck_text_arm(
            tx_text_buckets[t_arm], tx_prompt_lens[t_arm], tx_records_by_arm[t_arm]
        )
        _assert_nested_close(msg_doc.get("message_stats", {}).get(t_arm), exp_ms, f"message_stats.{t_arm}")
        _assert_nested_close(msg_doc.get("winner_recovery_audits", {}).get(t_arm), exp_wa, f"winner_recovery_audits.{t_arm}")

    _, exp_raw_ridge_metrics = _summarize_ridge_records_and_metrics(raw_map, eval_entries)
    _, exp_rnd_ridge_metrics = _summarize_ridge_records_and_metrics(rnd_map, eval_entries)
    _assert_nested_close(meta.get("eval_ridge_metrics"), exp_raw_ridge_metrics, "eval_ridge_metrics")
    _assert_nested_close(meta.get("eval_ridge_metrics_rounded_6dec"), exp_rnd_ridge_metrics, "eval_ridge_metrics_rounded_6dec")

    missing_tx_arms = sorted(set(bspec["all_arms"]) - set(tx_records_by_arm))
    if missing_tx_arms:
        raise ValueError(f"transmitted_messages_eval.json missing required bottleneck arms: {missing_tx_arms!r}")

    ot_tx_recs = tx_records_by_arm["oracle_numeric_table_to_b"]
    exp_ot_err_q = sum(float(r["score"]) < 1.0 for r in ot_tx_recs)
    exp_ot_err_sh = sum(
        sum(float(sc) < 1.0 for sc in r["shift_scores"])
        for r in ot_tx_recs if isinstance(r.get("shift_scores"), list)
    )
    if sdd.get("oracle_table_b_error_questions") != exp_ot_err_q:
        raise ValueError(f"oracle_table_b_error_questions mismatch: {sdd.get('oracle_table_b_error_questions')!r} vs {exp_ot_err_q!r}")
    if sdd.get("oracle_table_b_error_shifts") != exp_ot_err_sh:
        raise ValueError(f"oracle_table_b_error_shifts mismatch: {sdd.get('oracle_table_b_error_shifts')!r} vs {exp_ot_err_sh!r}")
    if sdd.get("oracle_table_b_total_shifts") != 4 * len(ot_tx_recs):
        raise ValueError(
            f"oracle_table_b_total_shifts mismatch: {sdd.get('oracle_table_b_total_shifts')!r} vs {4 * len(ot_tx_recs)!r}"
        )
    _assert_nested_close(
        sdd.get("predicted_table_b_matches_probe_winner"),
        _compute_probe_match_stats(tx_records_by_arm[pred_table_arm], raw_map),
        "stage_drop_diagnostics.predicted_table_b_matches_probe_winner",
    )
    _assert_nested_close(
        sdd.get("slot_linear_b_matches_probe_winner"),
        _compute_probe_match_stats(tx_records_by_arm[slot_linear_arm], raw_map),
        "stage_drop_diagnostics.slot_linear_b_matches_probe_winner",
    )

    loo_saved = meta.get("loo_donor_expectation")
    if not isinstance(loo_saved, Mapping):
        raise ValueError("summary.json missing loo_donor_expectation mapping")
    for loo_arm in (slot_linear_arm, pred_table_arm):
        if loo_arm not in loo_saved:
            raise ValueError(f"loo_donor_expectation missing required arm {loo_arm!r}")
        exp_loo = _compute_loo_donor_expectation(tx_records_by_arm[loo_arm], eval_entries)
        if exp_loo["latin_square_exact_32"]:
            # On exact 32/32/32/32 Latin square, tie-aware LOO expectation equals (32 - mean_score)/127 even without saved avg_semantic_logits.
            exp_loo["mean_loo_expectation_empirical"] = exp_loo["mean_loo_expectation_latin_formula"]
        _assert_nested_close(loo_saved.get(loo_arm), exp_loo, f"loo_donor_expectation.{loo_arm}")

    strata = [r["stratum"] for r in rows]
    pids = [r["parent_id"] for r in rows]
    parent_by_arm: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    arm_cols = [c for c in rows[0].keys() if c not in ("parent_id", "stratum", "tier", "donor_parent_id")]
    for r in rows:
        pid = r["parent_id"]
        for c in arm_cols:
            parent_by_arm[c][pid] = {"mean_score": float(r[c]), "stratum": r["stratum"]}
    missing_csv_arms = sorted(set(bspec["all_arms"]) - set(parent_by_arm))
    if missing_csv_arms:
        raise ValueError(f"eval_parents.csv missing required bottleneck arms: {missing_csv_arms!r}")
    # Cross-check eval_parents.csv against transmitted_messages_eval.json per_question for every arm.
    for an in arm_cols:
        if an not in tx_records_by_arm:
            raise ValueError(f"Arm {an!r} in eval_parents.csv missing from transmitted_messages_eval.json")
        tx_pmap = _parent_scores_from_records(tx_records_by_arm[an])
        for pid in pids:
            if not math.isclose(parent_by_arm[an][pid]["mean_score"], tx_pmap[pid]["mean_score"], rel_tol=0.0, abs_tol=1e-9):
                raise ValueError(f"eval_parents.csv vs transmitted_messages_eval.json mismatch for {an!r}/{pid!r}")
    diffs = _build_bottleneck_diffs(parent_by_arm, pids, diff_pairs=bspec["diff_pairs"])
    recomp_boot = stratified_paired_bootstrap_bonferroni(
        diffs, strata, primary_keys=bspec["primary_diff_keys"],
        draws=BOTTLENECK_BOOTSTRAP_DRAWS, seed=BOTTLENECK_BOOTSTRAP_SEED,
        m_bonferroni=BOTTLENECK_BONFERRONI_M,
    )
    saved_boot = meta.get("bootstrap")
    if saved_boot != recomp_boot:
        raise ValueError("Recomputed bottleneck bootstrap CIs differ from saved summary.json")
    bonf_lo_k = saved_boot.get("bonf_lower_key")
    bonf_hi_k = saved_boot.get("bonf_upper_key")
    for dk, dinfo in saved_boot.get("differences", {}).items():
        mean_v, lo95, hi95 = float(dinfo["mean"]), float(dinfo["lower95"]), float(dinfo["upper95"])
        if not (all(math.isfinite(x) for x in (mean_v, lo95, hi95)) and -1.0 <= lo95 <= mean_v <= hi95 <= 1.0):
            raise ValueError(f"Invalid 95% CI bounds for {dk!r}")
        b_lo, b_hi = float(dinfo[bonf_lo_k]), float(dinfo[bonf_hi_k])
        if not (all(math.isfinite(x) for x in (b_lo, b_hi)) and -1.0 <= b_lo <= mean_v <= b_hi <= 1.0):
            raise ValueError(f"Invalid Bonferroni CI bounds for {dk!r}")

    arms_meta = meta.get("arms")
    if not isinstance(arms_meta, dict) or not all(a in arms_meta for a in bspec["all_arms"]):
        raise ValueError(
            f"summary.json missing required bottleneck arms: "
            f"{sorted(set(bspec['all_arms']) - set(arms_meta or {}))!r}"
        )
    for aname, ainfo in arms_meta.items():
        if aname not in parent_by_arm:
            raise ValueError(f"Arm {aname!r} missing from eval_parents.csv")
        exp_mean = sum(parent_by_arm[aname][p]["mean_score"] for p in pids) / len(pids)
        if not math.isclose(float(ainfo["parent_mean_accuracy"]), exp_mean, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError(f"parent_mean_accuracy mismatch for {aname!r}")
        if not math.isclose(float(ainfo["accuracy"]), exp_mean, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError(f"accuracy mismatch for {aname!r}")

    return {
        "verified": True,
        "schema_version": BOTTLENECK_SCHEMA_VERSION,
        "gate_verdict_allowed": False,
        "model_key": mk,
        "task": task,
        "parents": len(rows),
        "m_bonferroni": BOTTLENECK_BONFERRONI_M,
        "parents_csv_sha256": csv_sha,
        "has_crlf": False,
    }


# ---------------------------------------------------------------------------
# PR #7 Direct Layer-12 Communication Harness (--stage direct-layer12-eval)
# ---------------------------------------------------------------------------

def _validate_direct_l12_sender_prompt(prompt_text: str) -> None:
    if not isinstance(prompt_text, str) or not prompt_text.strip():
        raise ValueError("Direct layer-12 sender prompt must be a non-empty string")
    low = prompt_text.lower()
    for term in _DIRECT_L12_FORBIDDEN_PROMPT_TERMS:
        if term.lower() in low:
            raise ValueError(
                f"Direct layer-12 sender prompt contains forbidden attribute/quadrant term: {term!r}"
            )


def _direct_l12_prompt_hashes() -> dict[str, str]:
    _validate_direct_l12_sender_prompt(DIRECT_L12_SENDER_PROMPT)
    out = {
        "direct_l12_sender": _sha256_bytes(DIRECT_L12_SENDER_PROMPT.encode("utf-8")),
        "free_ja": _sha256_bytes(FREE_JA_PROMPT.encode("utf-8")),
        "structured_ja": _sha256_bytes(STRUCTURED_JA_PROMPT_V2.encode("utf-8")),
    }
    for lim in DIRECT_L12_REGEN_LIMITS:
        out[f"free_ja_regen_{lim}"] = _sha256_bytes(_regen_prompt(lim, FREE_JA_PROMPT).encode("utf-8"))
        out[f"structured_ja_regen_{lim}"] = _sha256_bytes(_regen_prompt(lim, STRUCTURED_JA_PROMPT_V2).encode("utf-8"))
    return out


def _bf16_tensor_sha256(tensor) -> str:
    import torch

    t = tensor.detach().cpu().contiguous().to(torch.bfloat16)
    return _sha256_bytes(t.view(torch.uint8).numpy().tobytes())


def _direct_l12_tensor_map_sha(
    tensor_map: Mapping[str, Any],
    child_ids: Sequence[str],
    *,
    precomputed: Mapping[str, str] | None = None,
) -> str:
    """Canonical SHA-256 over ordered (child_id, BF16 tensor SHA-256) rows of an actual receiver input map."""
    memo: dict[int, str] = {}
    rows: list[list[str]] = []
    for cid in child_ids:
        if precomputed is not None and cid in precomputed:
            rows.append([cid, str(precomputed[cid])])
            continue
        t = tensor_map[cid]
        key = id(t)
        if key not in memo:
            memo[key] = _bf16_tensor_sha256(t)
        rows.append([cid, memo[key]])
    return _canonical_json_sha(rows)


def _direct_l12_text_map_sha(text_map: Mapping[str, str], child_ids: Sequence[str]) -> str:
    """Canonical SHA-256 over ordered (child_id, UTF-8 prefix SHA-256) rows of an actual receiver text prefix map."""
    return _canonical_json_sha([[cid, _sha256_bytes(str(text_map[cid]).encode("utf-8"))] for cid in child_ids])


def _direct_l12_image_map_sha(entries: Sequence[Mapping[str, Any]]) -> str:
    """Canonical SHA-256 over ordered (child_id, task, image_sha256) rows for direct_image arms."""
    return _canonical_json_sha([[str(e["child_id"]), str(e["task"]), str(e["image_sha256"])] for e in entries])


def _direct_l12_arm_input_sha(kind: str, arm: str, **parts: Any) -> str:
    return _canonical_json_sha({"kind": str(kind), "arm": str(arm), **parts})


def _direct_layer_arm_spec_for_spec(spec: Mapping[str, Any], model_key: str) -> dict[str, Any]:
    bspec = _bottleneck_arm_spec_for_spec(spec, model_key)
    l_q = bspec["reference_layer_1based"]
    prefix = f"decoder_layer{l_q}"
    full_sig_key = f"{prefix}_full256"
    pool_sig_key = f"{prefix}_4x4"
    raw_arm = f"{prefix}_4x4_raw"
    rms_arm = f"{prefix}_4x4_rms"
    linear_arm = f"{prefix}_4x4_linear"
    nonlinear_arm = f"{prefix}_4x4_nonlinear"
    full_raw_arm = f"{prefix}_full256_raw"
    raw_swap = f"{prefix}_4x4_raw_swapped"
    rms_swap = f"{prefix}_4x4_rms_swapped"
    linear_swap = f"{prefix}_4x4_linear_swapped"
    nonlinear_swap = f"{prefix}_4x4_nonlinear_swapped"
    control_arms = ("none_text", "zero_slots", "const_slots", "direct_image")
    direct_detail_arms = (
        raw_arm, rms_arm, linear_arm, nonlinear_arm, full_raw_arm,
        raw_swap, rms_swap, linear_swap, nonlinear_swap,
        *control_arms,
    )
    ja_detail_arms = (
        *DIRECT_L12_JA_ARMS,
        *DIRECT_L12_BYTE_BUDGET_JA_ARMS,
        *DIRECT_L12_QUANT_ARMS,
    )
    unseen_slot_arms = (raw_arm, rms_arm, linear_arm, nonlinear_arm, full_raw_arm)
    return {
        "model_key": str(model_key),
        "reference_layer_1based": l_q,
        "full256_signal_key": full_sig_key,
        "pooled16_signal_key": pool_sig_key,
        "raw_arm": raw_arm,
        "rms_arm": rms_arm,
        "linear_arm": linear_arm,
        "nonlinear_arm": nonlinear_arm,
        "full256_raw_arm": full_raw_arm,
        "swapped_arms": {
            "raw": raw_swap,
            "rms": rms_swap,
            "linear": linear_swap,
            "nonlinear": nonlinear_swap,
        },
        "continuous_arms": (raw_arm, rms_arm, linear_arm, nonlinear_arm),
        "control_arms": control_arms,
        "ja_arms": DIRECT_L12_JA_ARMS,
        "byte_budget_ja_arms": DIRECT_L12_BYTE_BUDGET_JA_ARMS,
        "quant_arms": DIRECT_L12_QUANT_ARMS,
        "detail_arms_direct": direct_detail_arms,
        "detail_arms_ja": ja_detail_arms,
        "all_main_arms": (*direct_detail_arms, *DIRECT_L12_JA_ARMS),
        "unseen_slot_arms": unseen_slot_arms,
        "primary_diff_keys": (
            "nonlinear_minus_none",
            "nonlinear_minus_swapped",
            "nonlinear_minus_primary_ja",
        ),
    }


def _load_direct_l12_bri2_alt_entries(
    manifest_path: Path | str,
    primary_eval_entries: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    _, alt_entries, _ = load_colab_manifest(Path(manifest_path), task_filter=DIRECT_L12_BRI2_ALT_TASK)
    if not alt_entries:
        return []
    primary_by_cid = {str(e["child_id"]): e for e in primary_eval_entries}
    seen_primary: set[str] = set()
    alt_sorted = sorted(alt_entries, key=lambda x: x["child_id"])
    for ae in alt_sorted:
        if ae["split"] != "v5_eval":
            raise ValueError(f"{DIRECT_L12_BRI2_ALT_TASK} entry {ae['child_id']!r} must have split='v5_eval'")
        if ae.get("counts_as_independent_parent") is not False:
            raise ValueError(
                f"{DIRECT_L12_BRI2_ALT_TASK} entry {ae['child_id']!r} must have counts_as_independent_parent=False"
            )
        if ae.get("is_derived") is not True:
            raise ValueError(
                f"{DIRECT_L12_BRI2_ALT_TASK} entry {ae['child_id']!r} must have is_derived=True"
            )
        p_cid = ae.get("paired_primary_child_id")
        if not isinstance(p_cid, str) or p_cid not in primary_by_cid:
            raise ValueError(
                f"{DIRECT_L12_BRI2_ALT_TASK} entry {ae['child_id']!r} references missing primary {p_cid!r}"
            )
        if p_cid in seen_primary:
            raise ValueError(f"Duplicate companion entry referencing primary {p_cid!r}")
        seen_primary.add(p_cid)
        pe = primary_by_cid[p_cid]
        if ae["parent_id"] != pe["parent_id"]:
            raise ValueError(
                f"Companion {ae['child_id']!r} parent_id {ae['parent_id']!r} != primary {pe['parent_id']!r}"
            )
        for feat in FEATURES:
            if ae["oracles"][feat]["argmax"] != pe["oracles"][feat]["argmax"]:
                raise ValueError(
                    f"Companion {ae['child_id']!r} altered top-1 argmax for {feat!r}"
                )
        alt_b2 = ae.get("brightness_second_quadrant")
        pri_b2 = pe.get("brightness_second_quadrant")
        if alt_b2 not in QUADRANTS or pri_b2 not in QUADRANTS or alt_b2 == pri_b2:
            raise ValueError(
                f"Companion {ae['child_id']!r} invalid brightness_second_quadrant pair: "
                f"primary={pri_b2!r}, alt={alt_b2!r}"
            )
    return alt_sorted


def _resolve_brightness_second_quadrant(entry: Mapping[str, Any]) -> str:
    b2 = entry.get("brightness_second_quadrant")
    if isinstance(b2, str) and b2 in QUADRANTS:
        return b2
    vals = entry["oracles"]["brightness"]["values"]
    ranked = sorted(((float(vals[q]), q) for q in QUADRANTS), key=lambda t: (-t[0], t[1]))
    if math.isclose(ranked[1][0], ranked[2][0], rel_tol=0.0, abs_tol=0.0):
        raise ValueError(f"Tied brightness rank-2 quadrant for {entry['child_id']!r}")
    return ranked[1][1]


def extract_direct_layer_signals(
    model,
    processor,
    batch: Mapping[str, Any],
    ref_layer_1based: int,
    grid_spec: Mapping[str, Any],
    *,
    prompt_text: str = DIRECT_L12_SENDER_PROMPT,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Capture pre-norm quarter-depth decoder layer outputs at valid image positions only (BF16)."""
    import torch

    _validate_direct_l12_sender_prompt(prompt_text)
    cfg = model.config
    ids = batch["input_ids"]
    if ids.ndim != 2 or int(ids.shape[0]) != 1:
        raise ValueError(f"Expected single-item batch (1, T), got {tuple(ids.shape)}")
    grid_hw = (int(grid_spec["grid_hw"][0]), int(grid_spec["grid_hw"][1]))
    valid_expected = int(grid_spec["valid_image_tokens"])
    pad_expected = int(grid_spec.get("padding_image_tokens", 0))
    cuts_4x4 = tuple(int(c) for c in grid_spec["cuts_4x4"])
    img_mask = ids == int(cfg.image_token_id)
    valid_actual = int(img_mask.sum().item())
    if valid_actual != valid_expected:
        raise ValueError(f"valid_image_tokens mismatch: got {valid_actual}, expected {valid_expected}")
    pad_actual = 0
    if is_gemma4_model(model):
        pos_ids_img = batch["image_position_ids"]
        valid_pos = int((pos_ids_img[0] != -1).all(dim=-1).sum().item())
        pad_actual = int(pos_ids_img.shape[1]) - valid_pos
        if valid_pos != valid_expected or pad_actual != pad_expected:
            raise ValueError(
                f"Gemma4 image_position_ids count mismatch: valid={valid_pos}/{valid_expected}, "
                f"pad={pad_actual}/{pad_expected}"
            )
    else:
        grid_thw = batch["image_grid_thw"]
        merge = int(cfg.vision_config.spatial_merge_size)
        if int(grid_thw.prod().item()) // (merge ** 2) != valid_expected:
            raise ValueError(
                f"Qwen3.5 image_grid_thw {grid_thw.tolist()} disagrees with expected valid tokens {valid_expected}"
            )

    lm_layers = model.model.language_model.layers
    l1 = int(ref_layer_1based)
    if not (1 <= l1 <= len(lm_layers)):
        raise ValueError(f"ref_layer_1based {l1} out of range [1, {len(lm_layers)}]")
    img_pos_1d = img_mask[0].nonzero(as_tuple=False).squeeze(-1)
    if int(img_pos_1d.shape[0]) != valid_expected:
        raise ValueError(
            f"Captured image position count {int(img_pos_1d.shape[0])} != valid_expected {valid_expected}"
        )
    captured: dict[str, Any] = {}

    def _hook(_module, _inp, output):
        h = output[0] if isinstance(output, tuple) else output
        captured["img"] = h[0, img_pos_1d, :].detach().cpu()

    handle = lm_layers[l1 - 1].register_forward_hook(_hook)
    try:
        reset_model_state(model)
        with torch.inference_mode():
            model.model(
                **batch,
                output_hidden_states=False,
                use_cache=False,
                return_dict=True,
            )
    finally:
        handle.remove()

    if "img" not in captured:
        raise RuntimeError(f"Hook failed to capture direct layer {l1}")
    raw_img = captured["img"]
    d_dim = int(cfg.text_config.hidden_size)
    if tuple(raw_img.shape) != (valid_expected, d_dim) or not bool(torch.isfinite(raw_img).all().item()):
        raise ValueError(f"Invalid direct layer {l1} capture shape/finiteness: {tuple(raw_img.shape)}")
    full_bf16 = raw_img.contiguous().to(torch.bfloat16)
    pooled_bf16 = pool_spatial_grid(raw_img, grid_hw, cuts_4x4).contiguous().to(torch.bfloat16)
    n_4x4 = (len(cuts_4x4) - 1) ** 2
    if tuple(pooled_bf16.shape) != (n_4x4, d_dim):
        raise ValueError(f"Unexpected pooled16 shape: {tuple(pooled_bf16.shape)}")
    if not bool(torch.isfinite(full_bf16.float()).all().item()) or not bool(torch.isfinite(pooled_bf16.float()).all().item()):
        raise ValueError(f"Non-finite values after BF16 cast in direct layer {l1}")
    prompt_sha = _sha256_bytes(prompt_text.encode("utf-8"))
    signals = {
        f"decoder_layer{l1}_full256": full_bf16,
        f"decoder_layer{l1}_4x4": pooled_bf16,
    }
    meta = {
        "grid_hw": list(grid_hw),
        "valid_image_tokens": valid_actual,
        "padding_image_tokens": pad_actual,
        "reference_layer_1based": l1,
        "layer_indices_1based": [l1],
        "tail_extraction_mode": "direct_l12_image_only_v1",
        "pre_norm_hook": True,
        "prompt_sha256": prompt_sha,
        "full256_bf16_sha256": _bf16_tensor_sha256(full_bf16),
        "pooled16_bf16_sha256": _bf16_tensor_sha256(pooled_bf16),
    }
    return signals, meta


def _direct_signal_obj_matches_context(
    obj: Mapping[str, Any],
    *,
    entry: Mapping[str, Any],
    model_key: str,
    revision: str,
    task: str,
    ref_layer_1based: int,
    direct_prompt_sha: str,
    esig: Mapping[str, str] | None = None,
    expected_prereg_sha: str | None = None,
    force_diagnostic: bool = False,
) -> tuple[bool, str]:
    meta_m = obj.get("_meta_match")
    if not isinstance(meta_m, Mapping):
        return False, "missing _meta_match"
    _inspect_force_diagnostic_state(
        meta_m, f"direct signal cache {entry['child_id']!r}", reject=not force_diagnostic,
    )
    if expected_prereg_sha is not None:
        got_pr = meta_m.get("prereg_sha256")
        if got_pr is not None and got_pr != expected_prereg_sha:
            if not force_diagnostic:
                raise ValueError(
                    f"v5_eval direct signal cache for {entry['child_id']!r} bound to different prereg_sha256: "
                    f"{got_pr!r} != {expected_prereg_sha!r}"
                )
            return False, f"_meta_match[prereg_sha256]={got_pr!r} != {expected_prereg_sha!r}"
        if got_pr != expected_prereg_sha:
            return False, f"_meta_match[prereg_sha256]={got_pr!r} != {expected_prereg_sha!r}"
    checks = (
        ("child_id", entry["child_id"]),
        ("parent_id", entry["parent_id"]),
        ("task", task),
        ("image_sha256", entry["image_sha256"]),
        ("model_key", model_key),
        ("revision", revision),
        ("prereq_mode", "direct-layer12"),
        ("reference_layer_1based", int(ref_layer_1based)),
        ("tail_extraction_mode", "direct_l12_image_only_v1"),
        ("pre_norm_hook", True),
        ("prompt_sha256", direct_prompt_sha),
    )
    for k, exp in checks:
        if meta_m.get(k) != exp:
            return False, f"_meta_match[{k}]={meta_m.get(k)!r} != {exp!r}"
    if esig is not None and meta_m.get("env_sig") != dict(esig):
        return False, f"_meta_match[env_sig] mismatch"
    ext_meta = obj.get("_extract_meta")
    if not isinstance(ext_meta, Mapping):
        return False, "missing _extract_meta"
    full_k = f"decoder_layer{int(ref_layer_1based)}_full256"
    pool_k = f"decoder_layer{int(ref_layer_1based)}_4x4"
    if full_k not in obj or pool_k not in obj:
        return False, f"missing {full_k} or {pool_k}"
    if ext_meta.get("full256_bf16_sha256") != _bf16_tensor_sha256(obj[full_k]):
        return False, "full256_bf16_sha256 mismatch"
    if ext_meta.get("pooled16_bf16_sha256") != _bf16_tensor_sha256(obj[pool_k]):
        return False, "pooled16_bf16_sha256 mismatch"
    return True, "ok"


def build_feature_question_perm(feature: str, perm_idx: int) -> tuple[str, dict[str, str]]:
    if not (0 <= int(perm_idx) < len(ALL_24_PERMS)):
        raise ValueError(f"perm_idx must be in [0, 23], got {perm_idx!r}")
    perm = ALL_24_PERMS[int(perm_idx)]
    if feature == DIRECT_L12_UNSEEN_QUESTION_FEATURE:
        stem = f"{DIRECT_L12_UNSEEN_QUESTION_JA}。次の4つの選択肢から選んでください。"
    elif feature in FEATURE_JA:
        stem = f"次の4つの領域のうち、{FEATURE_JA[feature]}が最も大きい領域はどれですか。"
    else:
        raise ValueError(f"Unknown feature: {feature!r}")
    sym_to_quad: dict[str, str] = {}
    lines = [stem, "選択肢:"]
    for i, sym in enumerate(SYMBOLS):
        quad, ja = QUADRANTS_JA[perm[i]]
        sym_to_quad[sym] = quad
        lines.append(f"{sym}: {ja}")
    lines.append(ANSWER_INSTRUCTION)
    return "\n".join(lines), sym_to_quad


def _encode_valid_bits(flags: Sequence[bool]) -> str:
    return "".join("1" if bool(f) else "0" for f in flags)


def _decode_valid_bits(bits: Any, expected_len: int, label: str) -> list[bool]:
    if not isinstance(bits, str) or len(bits) != expected_len or any(ch not in ("0", "1") for ch in bits):
        raise ValueError(f"Invalid valid_bits string for {label}: expected len={expected_len} of '0'/'1'")
    return [ch == "1" for ch in bits]


def _round_logits_vec(vec: Sequence[float]) -> list[float]:
    return [round(float(x), 6) for x in vec]


def score_perm_logits(
    perm_logits: Sequence[Sequence[float]],
    gold_quadrant: str,
    *,
    perm_indices: Sequence[int] | None = None,
    top1_valid: Sequence[bool] | None = None,
) -> dict[str, Any]:
    if gold_quadrant not in QUADRANTS:
        raise ValueError(f"Invalid gold_quadrant: {gold_quadrant!r}")
    if perm_indices is None:
        idxs = list(range(len(perm_logits)))
    else:
        idxs = [int(i) for i in perm_indices]
    if not idxs:
        raise ValueError("perm_indices must be non-empty")
    if top1_valid is not None and len(top1_valid) != len(perm_logits):
        raise ValueError("top1_valid length mismatch against perm_logits")
    acc_q = {q: 0.0 for q in QUADRANTS}
    strict_all = True
    valid_all = True
    perm_scores: list[float] = []
    for p_idx in idxs:
        if not (0 <= p_idx < len(perm_logits)) or not (0 <= p_idx < len(ALL_24_PERMS)):
            raise ValueError(f"perm_idx out of range: {p_idx!r}")
        vec = perm_logits[p_idx]
        if len(vec) != 4 or not all(
            isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) for v in vec
        ):
            raise ValueError(f"Invalid logit vector at perm {p_idx}: {vec!r}")
        perm = ALL_24_PERMS[p_idx]
        q_map = {QUADRANTS[perm[sym_i]]: float(vec[sym_i]) for sym_i in range(4)}
        for q, v in q_map.items():
            acc_q[q] += v
        p_sc, p_ws = _tie_aware_score(q_map, gold_quadrant)
        perm_scores.append(p_sc)
        if p_ws != [gold_quadrant]:
            strict_all = False
        if top1_valid is not None and not bool(top1_valid[p_idx]):
            valid_all = False
    avg_q = {q: acc_q[q] / len(idxs) for q in QUADRANTS}
    score, winners = _tie_aware_score(avg_q, gold_quadrant)
    return {
        "score": score,
        "mean_perm_score": sum(perm_scores) / len(perm_scores),
        "strict_all_correct": 1.0 if strict_all else 0.0,
        "strict_valid_score": score if (top1_valid is not None and valid_all) else (score if top1_valid is None else 0.0),
        "all_top1_valid": bool(valid_all),
        "pred_quadrant": winners[0] if len(winners) == 1 else None,
        "tied": len(winners) > 1,
        "avg_logit_winners": list(winners),
    }


def _build_direct_l12_mapper(arch: str, d_dim: int, n_slots: int, emb_rms: float, device: str):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    if arch == "linear":
        class _DirectL12LinearMapper(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.proj = nn.Linear(d_dim, d_dim, bias=True)
                nn.init.normal_(self.proj.weight, mean=0.0, std=emb_rms / math.sqrt(float(d_dim)))
                nn.init.zeros_(self.proj.bias)

            def forward(self, z):
                return self.proj(z)

        return _DirectL12LinearMapper().to(device=device, dtype=torch.float32)

    if arch == "nonlinear":
        class _DirectL12NonlinearMapper(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.fc1 = nn.Linear(d_dim, 128, bias=True)
                self.pos_mix = nn.Linear(n_slots, n_slots, bias=False)
                self.fc2 = nn.Linear(128, d_dim, bias=True)
                self.slot_scale = nn.Parameter(torch.full((1, n_slots, 1), float(emb_rms), dtype=torch.float32))
                nn.init.normal_(self.fc1.weight, mean=0.0, std=1.0 / math.sqrt(float(d_dim)))
                nn.init.zeros_(self.fc1.bias)
                nn.init.eye_(self.pos_mix.weight)
                nn.init.normal_(self.fc2.weight, mean=0.0, std=1.0 / math.sqrt(128.0))
                nn.init.zeros_(self.fc2.bias)

            def forward(self, z):
                h = F.gelu(self.fc1(z))
                h = self.pos_mix(h.transpose(1, 2)).transpose(1, 2)
                h = self.fc2(h)
                rms = torch.sqrt(h.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
                return (h / rms) * self.slot_scale

        return _DirectL12NonlinearMapper().to(device=device, dtype=torch.float32)

    raise ValueError(f"Unsupported direct layer-12 mapper arch: {arch!r}")


def _direct_l12_apply_rms(vec_t, emb_rms: float):
    import torch

    xf = vec_t.detach().float()
    rms = torch.sqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    return ((xf / rms) * float(emb_rms)).contiguous().to(torch.bfloat16)


def train_direct_l12_mapper(
    model,
    processor,
    sym_ids: Sequence[int],
    slot_token_id: int,
    arch: str,
    train_entries: Sequence[Mapping[str, Any]],
    dev_entries: Sequence[Mapping[str, Any]],
    train_sig_map: Mapping[str, Any],
    dev_sig_map: Mapping[str, Any],
    *,
    lr: float = DIRECT_L12_MAPPER_LR,
    weight_decay: float = DIRECT_L12_MAPPER_WEIGHT_DECAY,
    micro_batch: int = 4,
    eff_batch: int = DIRECT_L12_MAPPER_EFF_BATCH,
    max_epochs: int | None = None,
    patience: int | None = None,
    seed: int = TRAIN_SEED,
    device: str | None = None,
    allow_stub_tokenizer: bool = False,
) -> tuple[tuple[Any, Any, Any, str], dict[str, Any]]:
    """Train direct layer-12 slot mapper strictly on B's 4-choice CE over train (cyclic4 only)."""
    import torch
    import torch.nn.functional as F

    with _direct_l12_isolation():
        if arch not in ("linear", "nonlinear"):
            raise ValueError(f"Unsupported direct layer-12 arch: {arch!r}")
        eff_max_epochs = int(DIRECT_L12_MAPPER_MAX_EPOCHS if max_epochs is None else max_epochs)
        eff_patience = int(DIRECT_L12_MAPPER_PATIENCE if patience is None else patience)
        tok = getattr(processor, "tokenizer", processor) if processor is not None else None
        use_real_tok = processor is not None and hasattr(tok, "apply_chat_template") and hasattr(tok, "encode")
        if not use_real_tok and not allow_stub_tokenizer:
            raise ValueError("Tokenizer with apply_chat_template and encode is required")
        eff_device = _infer_device(model) if device is None else device
        torch.manual_seed(seed)
        cfg = model.config
        emb_layer = model.get_input_embeddings()
        model_dtype = next(model.parameters()).dtype
        emb_rms = get_scaled_emb_rms(model)
        sym_t = torch.tensor(list(sym_ids), dtype=torch.long, device=eff_device)

        sample_tr = train_sig_map[train_entries[0]["child_id"]]
        n_slots, d_dim = int(sample_tr.shape[0]), int(sample_tr.shape[1])
        all_tr = torch.stack(
            [train_sig_map[e["child_id"]].detach().float().cpu() for e in train_entries],
            dim=0,
        )
        if all_tr.ndim != 3 or not bool(torch.isfinite(all_tr).all().item()):
            raise ValueError(f"Invalid train signal tensor shape/values: {tuple(all_tr.shape)}")
        flat_tr = all_tr.reshape(-1, d_dim)
        mu = flat_tr.mean(dim=0)
        sd = flat_tr.std(dim=0)
        sd = torch.where(sd < 1e-6, torch.ones_like(sd), sd)
        mu_d = mu.view(1, 1, d_dim).to(device=eff_device, dtype=torch.float32)
        sd_d = sd.view(1, 1, d_dim).to(device=eff_device, dtype=torch.float32)

        mapper = _build_direct_l12_mapper(arch, d_dim, n_slots, emb_rms, eff_device)
        param_count = int(sum(p.numel() for p in mapper.parameters()))
        opt = torch.optim.AdamW(mapper.parameters(), lr=lr, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, eff_max_epochs), eta_min=lr * 0.1)

        q_cache: dict[tuple[str, int], list[int]] = {}
        slot_start = slot_end = None
        if use_real_tok:
            pad_id = tok.pad_token_id if type(tok.pad_token_id) is int else (tok.eos_token_id or 0)
            for feat in FEATURES:
                for shift in range(4):
                    qt, _ = build_feature_question(feat, shift)
                    ids, s0, s1 = _build_slot_receiver_ids(tok, cfg, slot_token_id, n_slots, qt)
                    if slot_start is None:
                        slot_start, slot_end = s0, s1
                    elif (s0, s1) != (slot_start, slot_end):
                        raise ValueError("Inconsistent slot span across direct layer-12 mapper prompts")
                    q_cache[feat, shift] = ids
        else:
            pad_id = 0
            slot_start, slot_end = 2, 2 + n_slots
            for feat in FEATURES:
                for shift in range(4):
                    q_cache[feat, shift] = [7, 8, *([slot_token_id] * n_slots), 9]

        def _loss_on_items(items, *, use_grad: bool):
            id_lists = [q_cache[f, p] for _, f, p in items]
            inp, mask, width = _left_pad_batch(id_lists, pad_id, eff_device)
            labels = []
            sig_rows = []
            src_map = train_sig_map if use_grad else dev_sig_map
            for e, feat, shift in items:
                gold = e["oracles"][feat]["argmax"]
                _, sym_map = build_feature_question(feat, shift)
                labels.append(next(i for i, sym in enumerate(SYMBOLS) if sym_map[sym] == gold))
                sig_rows.append(src_map[e["child_id"]].detach().float())
            raw_t = torch.stack(sig_rows, dim=0).to(device=eff_device, dtype=torch.float32)
            z = (raw_t - mu_d) / sd_d
            mapped = mapper(z).to(dtype=model_dtype)
            with torch.no_grad():
                base_emb = emb_layer(inp)
            rows = []
            for b, ids in enumerate(id_lists):
                off = width - len(ids)
                s0 = off + slot_start
                s1 = off + slot_end
                rows.append(torch.cat([base_emb[b:b + 1, :s0, :], mapped[b:b + 1], base_emb[b:b + 1, s1:, :]], dim=1))
            full_emb = torch.cat(rows, dim=0)
            pos = _make_masked_text_position_ids(model, mask)
            logits_full = forward_last_logits(
                model, inputs_embeds=full_emb, attention_mask=mask, position_ids=pos,
                mm_token_type_ids=None, use_grad=use_grad,
            )
            y = torch.tensor(labels, dtype=torch.long, device=eff_device)
            return F.cross_entropy(logits_full[:, sym_t], y)

        # Strictly 4 main attributes x 4 cyclic shifts (never unused20, never unseen brightness_second)
        dev_items = [(e, feat, shift) for e in dev_entries for feat in FEATURES for shift in range(4)]
        base_tr_items = [(e, feat, shift) for e in train_entries for feat in FEATURES for shift in range(4)]
        best_dev_loss = float("inf")
        best_epoch = 0
        train_loss_at_best = float("inf")
        final_train_loss = float("inf")
        best_state = {k: v.detach().cpu().clone() for k, v in mapper.state_dict().items()}
        bad_epochs = 0
        history: list[dict[str, Any]] = []
        accum_steps = max(1, int(eff_batch) // max(1, int(micro_batch)))
        gen = torch.Generator().manual_seed(seed)

        for epoch in range(1, eff_max_epochs + 1):
            perm = torch.randperm(len(base_tr_items), generator=gen).tolist()
            tr_items = [base_tr_items[i] for i in perm]
            mapper.train()
            opt.zero_grad(set_to_none=True)
            epoch_loss = 0.0
            n_batches = 0
            for step_idx, start in enumerate(range(0, len(tr_items), micro_batch)):
                chunk = tr_items[start:start + micro_batch]
                loss = _loss_on_items(chunk, use_grad=True) / accum_steps
                loss.backward()
                epoch_loss += float(loss.item()) * accum_steps
                n_batches += 1
                if (step_idx + 1) % accum_steps == 0 or (start + micro_batch) >= len(tr_items):
                    torch.nn.utils.clip_grad_norm_(mapper.parameters(), 1.0)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
            cur_lr = float(opt.param_groups[0]["lr"])
            sched.step()
            mapper.eval()
            dev_loss_sum = 0.0
            dev_n = 0
            with torch.inference_mode():
                for start in range(0, len(dev_items), micro_batch):
                    chunk = dev_items[start:start + micro_batch]
                    lval = float(_loss_on_items(chunk, use_grad=False).item())
                    dev_loss_sum += lval * len(chunk)
                    dev_n += len(chunk)
            dev_loss = dev_loss_sum / max(1, dev_n)
            tr_loss = epoch_loss / max(1, n_batches)
            final_train_loss = tr_loss
            history.append({
                "epoch": epoch,
                "lr": round(cur_lr, 8),
                "train_loss": round(tr_loss, 6),
                "dev_loss": round(dev_loss, 6),
            })
            if dev_loss < best_dev_loss:
                best_dev_loss = dev_loss
                best_epoch = epoch
                train_loss_at_best = tr_loss
                best_state = {k: v.detach().cpu().clone() for k, v in mapper.state_dict().items()}
                bad_epochs = 0
            else:
                bad_epochs += 1
                if bad_epochs >= eff_patience:
                    break

        mapper.load_state_dict(best_state)
        mapper.eval()
        slot_scale_stats = None
        pos_mix_stats = None
        if arch == "nonlinear":
            sc = mapper.slot_scale.detach().cpu().float().reshape(-1)
            slot_scale_stats = {
                "init_emb_rms": float(emb_rms),
                "mean": float(sc.mean().item()),
                "min": float(sc.min().item()),
                "max": float(sc.max().item()),
            }
            pm = mapper.pos_mix.weight.detach().cpu().float()
            eye = torch.eye(n_slots, dtype=torch.float32)
            diff_pm = pm - eye
            off_mask = ~eye.bool()
            pos_mix_stats = {
                "frobenius_dist_from_eye": float(torch.linalg.norm(diff_pm).item()),
                "diag_mean": float(torch.diag(pm).mean().item()),
                "off_diag_max_abs": float(pm[off_mask].abs().max().item()) if n_slots > 1 else 0.0,
            }
        meta = {
            "arch": arch,
            "n_slots": n_slots,
            "d_dim": d_dim,
            "param_count": param_count,
            "lr": float(lr),
            "weight_decay": float(weight_decay),
            "micro_batch": int(micro_batch),
            "eff_batch": int(eff_batch),
            "max_epochs": eff_max_epochs,
            "patience": eff_patience,
            "loss_fn": "cross_entropy_4choice_only",
            "train_perms": "cyclic4_only",
            "epochs_run": len(history),
            "best_epoch": best_epoch,
            "best_dev_loss": float(best_dev_loss),
            "train_loss_at_best": float(train_loss_at_best),
            "final_train_loss": float(final_train_loss),
            "slot_scale_stats": slot_scale_stats,
            "pos_mix_stats": pos_mix_stats,
            "history": history,
        }
        return (mapper.cpu(), mu.cpu(), sd.cpu(), arch), meta


def _serialize_direct_l12_bundle(bundle, *, receiver_schedule_sha256: str | None = None) -> dict[str, Any]:
    mapper, mu, sd, arch = bundle
    out: dict[str, Any] = {
        "arch": str(arch),
        "state_dict": {k: v.detach().cpu().clone() for k, v in mapper.state_dict().items()},
        "mu": mu.detach().cpu().clone(),
        "sd": sd.detach().cpu().clone(),
        "d_dim": int(mu.shape[0]),
        "n_slots": (
            int(mapper.pos_mix.weight.shape[0])
            if hasattr(mapper, "pos_mix")
            else 16
        ),
    }
    if receiver_schedule_sha256 is not None:
        out["receiver_schedule_sha256"] = str(receiver_schedule_sha256)
    return out


def _deserialize_direct_l12_bundle(saved: Mapping[str, Any], device: str = "cpu"):
    import torch

    arch = str(saved["arch"])
    d_dim = int(saved["d_dim"])
    n_slots = int(saved.get("n_slots", 16))
    mapper = _build_direct_l12_mapper(arch, d_dim, n_slots, 1.0, device)
    mapper.load_state_dict(saved["state_dict"])
    mapper.eval()
    return (mapper, saved["mu"].detach().cpu().clone(), saved["sd"].detach().cpu().clone(), arch)


def _build_pre_question_direct_slot_map(
    mode: str,
    raw_sig_map: Mapping[str, Any],
    *,
    emb_rms: float | None = None,
    mapper_bundle=None,
    device: str = "cpu",
) -> tuple[dict[str, Any], dict[str, str]]:
    """Build each image's BF16 receiver input tensor ONCE strictly before any question/perm/label."""
    import torch

    with _direct_l12_isolation():
        vec_map: dict[str, Any] = {}
        sha_map: dict[str, str] = {}
        if mode == "raw":
            for cid in sorted(raw_sig_map):
                t = raw_sig_map[cid].detach().cpu().contiguous().to(torch.bfloat16)
                vec_map[cid] = t
                sha_map[cid] = _bf16_tensor_sha256(t)
        elif mode == "rms":
            if emb_rms is None:
                raise ValueError("emb_rms is required for mode='rms'")
            for cid in sorted(raw_sig_map):
                t = _direct_l12_apply_rms(raw_sig_map[cid], float(emb_rms))
                vec_map[cid] = t
                sha_map[cid] = _bf16_tensor_sha256(t)
        elif mode in ("linear", "nonlinear"):
            if mapper_bundle is None:
                raise ValueError(f"mapper_bundle is required for mode={mode!r}")
            mapper, mu, sd, arch = mapper_bundle
            if arch != mode:
                raise ValueError(f"Mapper arch {arch!r} != mode {mode!r}")
            mapper = mapper.to(device=device).eval()
            mu_d = mu.view(1, 1, -1).to(device=device, dtype=torch.float32)
            sd_d = sd.view(1, 1, -1).to(device=device, dtype=torch.float32)
            with torch.inference_mode():
                for cid in sorted(raw_sig_map):
                    x = raw_sig_map[cid].detach().to(device=device, dtype=torch.float32).unsqueeze(0)
                    z = (x - mu_d) / sd_d
                    out = mapper(z)[0].detach().cpu().contiguous().to(torch.bfloat16)
                    vec_map[cid] = out
                    sha_map[cid] = _bf16_tensor_sha256(out)
        else:
            raise ValueError(f"Unsupported pre-question slot mode: {mode!r}")
        return vec_map, sha_map


def _eval_direct_slot_receiver_perms(
    model,
    processor,
    sym_ids: Sequence[int],
    slot_token_id: int,
    n_slots: int,
    entries: Sequence[Mapping[str, Any]],
    signal_map: Mapping[str, Any],
    *,
    features: Sequence[str] = FEATURES,
    perm_indices: Sequence[int] = tuple(range(24)),
    batch_size: int = 4,
    device: str | None = None,
    gold_overrides: Mapping[str, str] | None = None,
) -> list[dict[str, Any]]:
    import torch

    with _direct_l12_isolation():
        eff_device = _infer_device(model) if device is None else device
        tok = processor.tokenizer
        cfg = model.config
        emb_layer = model.get_input_embeddings()
        pad_id = tok.pad_token_id if type(tok.pad_token_id) is int else (tok.eos_token_id or 0)
        q_ids: dict[tuple[str, int], list[int]] = {}
        slot_start = slot_end = None
        for feat in features:
            for p_idx in perm_indices:
                qt, _ = build_feature_question_perm(feat, p_idx)
                ids, s0, s1 = _build_slot_receiver_ids(tok, cfg, slot_token_id, n_slots, qt)
                if slot_start is None:
                    slot_start, slot_end = s0, s1
                elif (s0, s1) != (slot_start, slot_end):
                    raise ValueError("Inconsistent slot span across direct layer-12 receiver prompts")
                q_ids[feat, int(p_idx)] = ids
        queries = []
        for e in entries:
            cid = e["child_id"]
            sig = signal_map[cid]
            for feat in features:
                for p_idx in perm_indices:
                    queries.append((cid, feat, int(p_idx), sig, q_ids[feat, int(p_idx)]))
        per_q: dict[tuple[str, str], dict[int, tuple[list[float], bool, float]]] = defaultdict(dict)
        for first in range(0, len(queries), batch_size):
            chunk = queries[first:first + batch_size]
            inp, mask, width = _left_pad_batch([item[4] for item in chunk], pad_id, eff_device)
            with torch.inference_mode():
                base_emb = emb_layer(inp)
                for b, item in enumerate(chunk):
                    off = width - len(item[4])
                    base_emb[b] = inject_slots(
                        base_emb[b:b + 1], off + slot_start, off + slot_end, item[3]
                    )[0]
                pos = _make_masked_text_position_ids(model, mask)
                lg_b = forward_last_logits(
                    model, inputs_embeds=base_emb, attention_mask=mask, position_ids=pos, mm_token_type_ids=None
                )
            for b, (cid, feat, p_idx, _, _) in enumerate(chunk):
                vals, top1_ok, vmass = _logits_stats(lg_b[b], sym_ids)
                per_q[cid, feat][p_idx] = (_round_logits_vec(vals), bool(top1_ok), float(vmass))
        records: list[dict[str, Any]] = []
        max_p = max(perm_indices) + 1
        for e in entries:
            cid = e["child_id"]
            for feat in features:
                if gold_overrides is not None and feat == DIRECT_L12_UNSEEN_QUESTION_FEATURE:
                    gold = gold_overrides[cid]
                elif feat == DIRECT_L12_UNSEEN_QUESTION_FEATURE:
                    gold = _resolve_brightness_second_quadrant(e)
                else:
                    gold = e["oracles"][feat]["argmax"]
                p_logits: list[list[float]] = []
                p_valid: list[bool] = []
                vmass_sum = 0.0
                for p_idx in range(max_p):
                    if p_idx in per_q[cid, feat]:
                        lv, ok, vm = per_q[cid, feat][p_idx]
                        p_logits.append(lv)
                        p_valid.append(ok)
                        vmass_sum += vm
                    else:
                        p_logits.append([0.0, 0.0, 0.0, 0.0])
                        p_valid.append(False)
                cyc_idxs = [i for i in (0, 1, 2, 3) if i in perm_indices]
                un_idxs = [i for i in range(4, 24) if i in perm_indices]
                cyc = score_perm_logits(p_logits, gold, perm_indices=cyc_idxs, top1_valid=p_valid) if cyc_idxs else None
                un = score_perm_logits(p_logits, gold, perm_indices=un_idxs, top1_valid=p_valid) if un_idxs else None
                rec: dict[str, Any] = {
                    "child_id": cid,
                    "parent_id": e["parent_id"],
                    "stratum": e["stratum"],
                    "tier": e.get("tier"),
                    "winner_regime": e.get("winner_regime"),
                    "feature": feat,
                    "gold_quadrant": gold,
                    "perm_logits": [p_logits[i] for i in perm_indices],
                    "perm_indices": [int(i) for i in perm_indices],
                    "valid_bits": _encode_valid_bits([p_valid[i] for i in perm_indices]),
                    "full_vocab_valid_mass": vmass_sum / max(1, len(perm_indices)),
                }
                if cyc is not None:
                    rec["score"] = cyc["score"]
                    rec["strict_all4"] = cyc["strict_all_correct"]
                    rec["strict_valid_score"] = cyc["strict_valid_score"]
                    rec["full_vocab_top1_is_valid"] = cyc["all_top1_valid"]
                    rec["pred_quadrant"] = cyc["pred_quadrant"]
                    rec["tied"] = cyc["tied"]
                if un is not None:
                    rec["unused20_score"] = un["score"]
                    rec["unused20_strict_all20"] = un["strict_all_correct"]
                    rec["unused20_strict_valid_score"] = un["strict_valid_score"]
                    rec["unused20_top1_valid"] = un["all_top1_valid"]
                records.append(rec)
        return records


def _eval_direct_text_prompts_perms(
    model,
    processor,
    sym_ids: Sequence[int],
    entries: Sequence[Mapping[str, Any]],
    prefix_by_cid: Mapping[str, str],
    *,
    features: Sequence[str] = FEATURES,
    perm_indices: Sequence[int] = tuple(range(24)),
    batch_size: int = 4,
    device: str | None = None,
    gold_overrides: Mapping[str, str] | None = None,
) -> tuple[list[dict[str, Any]], list[int]]:
    import torch

    eff_device = _infer_device(model) if device is None else device
    tok = processor.tokenizer
    pad_id = tok.pad_token_id if type(tok.pad_token_id) is int else (tok.eos_token_id or 0)
    queries = []
    for e in entries:
        cid = e["child_id"]
        pfx = prefix_by_cid[cid]
        for feat in features:
            for p_idx in perm_indices:
                qt, _ = build_feature_question_perm(feat, p_idx)
                rendered = render_chat(processor, [{"role": "user", "content": pfx + qt}], add_generation_prompt=True)
                ids = tok.encode(rendered, add_special_tokens=False)
                queries.append((cid, feat, int(p_idx), ids))
    per_q: dict[tuple[str, str], dict[int, tuple[list[float], bool, float]]] = defaultdict(dict)
    total_prompt_lens: list[int] = [len(item[3]) for item in queries]
    for first in range(0, len(queries), batch_size):
        chunk = queries[first:first + batch_size]
        inp, mask, _ = _left_pad_batch([item[3] for item in chunk], pad_id, eff_device)
        pos = _make_masked_text_position_ids(model, mask)
        with torch.inference_mode():
            lg_b = forward_last_logits(
                model, input_ids=inp, attention_mask=mask, position_ids=pos, mm_token_type_ids=None
            )
        for b, (cid, feat, p_idx, _) in enumerate(chunk):
            vals, top1_ok, vmass = _logits_stats(lg_b[b], sym_ids)
            per_q[cid, feat][p_idx] = (_round_logits_vec(vals), bool(top1_ok), float(vmass))
    records: list[dict[str, Any]] = []
    max_p = max(perm_indices) + 1
    for e in entries:
        cid = e["child_id"]
        for feat in features:
            if gold_overrides is not None and feat == DIRECT_L12_UNSEEN_QUESTION_FEATURE:
                gold = gold_overrides[cid]
            elif feat == DIRECT_L12_UNSEEN_QUESTION_FEATURE:
                gold = _resolve_brightness_second_quadrant(e)
            else:
                gold = e["oracles"][feat]["argmax"]
            p_logits: list[list[float]] = []
            p_valid: list[bool] = []
            vmass_sum = 0.0
            for p_idx in range(max_p):
                if p_idx in per_q[cid, feat]:
                    lv, ok, vm = per_q[cid, feat][p_idx]
                    p_logits.append(lv)
                    p_valid.append(ok)
                    vmass_sum += vm
                else:
                    p_logits.append([0.0, 0.0, 0.0, 0.0])
                    p_valid.append(False)
            cyc_idxs = [i for i in (0, 1, 2, 3) if i in perm_indices]
            un_idxs = [i for i in range(4, 24) if i in perm_indices]
            cyc = score_perm_logits(p_logits, gold, perm_indices=cyc_idxs, top1_valid=p_valid) if cyc_idxs else None
            un = score_perm_logits(p_logits, gold, perm_indices=un_idxs, top1_valid=p_valid) if un_idxs else None
            rec: dict[str, Any] = {
                "child_id": cid,
                "parent_id": e["parent_id"],
                "stratum": e["stratum"],
                "tier": e.get("tier"),
                "winner_regime": e.get("winner_regime"),
                "feature": feat,
                "gold_quadrant": gold,
                "perm_logits": [p_logits[i] for i in perm_indices],
                "perm_indices": [int(i) for i in perm_indices],
                "valid_bits": _encode_valid_bits([p_valid[i] for i in perm_indices]),
                "full_vocab_valid_mass": vmass_sum / max(1, len(perm_indices)),
            }
            if cyc is not None:
                rec["score"] = cyc["score"]
                rec["strict_all4"] = cyc["strict_all_correct"]
                rec["strict_valid_score"] = cyc["strict_valid_score"]
                rec["full_vocab_top1_is_valid"] = cyc["all_top1_valid"]
                rec["pred_quadrant"] = cyc["pred_quadrant"]
                rec["tied"] = cyc["tied"]
            if un is not None:
                rec["unused20_score"] = un["score"]
                rec["unused20_strict_all20"] = un["strict_all_correct"]
                rec["unused20_strict_valid_score"] = un["strict_valid_score"]
                rec["unused20_top1_valid"] = un["all_top1_valid"]
            records.append(rec)
    return records, total_prompt_lens


def _eval_direct_image_perms(
    model,
    processor,
    sym_ids: Sequence[int],
    entries: Sequence[Mapping[str, Any]],
    image_dir: Path,
    *,
    features: Sequence[str] = FEATURES,
    perm_indices: Sequence[int] = tuple(range(24)),
    device: str | None = None,
) -> list[dict[str, Any]]:
    eff_device = _infer_device(model) if device is None else device
    records: list[dict[str, Any]] = []
    max_p = max(perm_indices) + 1
    for e in entries:
        t_dir = image_dir / e["task"] if (image_dir / e["task"]).is_dir() else image_dir
        rgb = _load_png_verified(t_dir, e)
        cid = e["child_id"]
        for feat in features:
            gold = (
                _resolve_brightness_second_quadrant(e)
                if feat == DIRECT_L12_UNSEEN_QUESTION_FEATURE
                else e["oracles"][feat]["argmax"]
            )
            p_logits: list[list[float]] = []
            p_valid: list[bool] = []
            vmass_sum = 0.0
            by_idx: dict[int, tuple[list[float], bool, float]] = {}
            for p_idx in perm_indices:
                qt, _ = build_feature_question_perm(feat, p_idx)
                batch = _encode_image_batch(processor, rgb, qt, eff_device)
                lg = forward_last_logits(model, **batch)
                vals, top1_ok, vmass = _logits_stats(lg[0], sym_ids)
                by_idx[int(p_idx)] = (_round_logits_vec(vals), bool(top1_ok), float(vmass))
            for p_idx in range(max_p):
                if p_idx in by_idx:
                    lv, ok, vm = by_idx[p_idx]
                    p_logits.append(lv)
                    p_valid.append(ok)
                    vmass_sum += vm
                else:
                    p_logits.append([0.0, 0.0, 0.0, 0.0])
                    p_valid.append(False)
            cyc_idxs = [i for i in (0, 1, 2, 3) if i in perm_indices]
            un_idxs = [i for i in range(4, 24) if i in perm_indices]
            cyc = score_perm_logits(p_logits, gold, perm_indices=cyc_idxs, top1_valid=p_valid) if cyc_idxs else None
            un = score_perm_logits(p_logits, gold, perm_indices=un_idxs, top1_valid=p_valid) if un_idxs else None
            rec: dict[str, Any] = {
                "child_id": cid,
                "parent_id": e["parent_id"],
                "stratum": e["stratum"],
                "tier": e.get("tier"),
                "winner_regime": e.get("winner_regime"),
                "feature": feat,
                "gold_quadrant": gold,
                "perm_logits": [p_logits[i] for i in perm_indices],
                "perm_indices": [int(i) for i in perm_indices],
                "valid_bits": _encode_valid_bits([p_valid[i] for i in perm_indices]),
                "full_vocab_valid_mass": vmass_sum / max(1, len(perm_indices)),
            }
            if cyc is not None:
                rec["score"] = cyc["score"]
                rec["strict_all4"] = cyc["strict_all_correct"]
                rec["strict_valid_score"] = cyc["strict_valid_score"]
                rec["full_vocab_top1_is_valid"] = cyc["all_top1_valid"]
                rec["pred_quadrant"] = cyc["pred_quadrant"]
                rec["tied"] = cyc["tied"]
            if un is not None:
                rec["unused20_score"] = un["score"]
                rec["unused20_strict_all20"] = un["strict_all_correct"]
                rec["unused20_strict_valid_score"] = un["strict_valid_score"]
                rec["unused20_top1_valid"] = un["all_top1_valid"]
            records.append(rec)
    return records


def _build_direct_l12_ja_messages(
    tok,
    gen_rows_by_cid: Mapping[str, Mapping[str, Any]],
    entries: Sequence[Mapping[str, Any]],
    eos_ids: Sequence[int],
) -> dict[str, dict[str, dict[str, Any]]]:
    out: dict[str, dict[str, dict[str, Any]]] = {
        an: {} for an in (*DIRECT_L12_JA_ARMS, *DIRECT_L12_BYTE_BUDGET_JA_ARMS)
    }
    for e in entries:
        cid = e["child_id"]
        row = gen_rows_by_cid[cid]
        for stem in ("free_ja", "structured_ja"):
            for lim in DIRECT_L12_TOKEN_LIMITS:
                mv = _message_variant(tok, row[stem], token_limit=lim, eos_token_ids=eos_ids)
                if mv is None:
                    raise ValueError(f"Missing {stem} generation for {cid!r}")
                out[f"{stem}_{lim}"][cid] = mv
            for lim in DIRECT_L12_REGEN_LIMITS:
                rk = f"{stem}_regen_{lim}"
                mv = _message_variant(tok, row.get(rk), token_limit=None, eos_token_ids=eos_ids)
                if mv is None:
                    raise ValueError(f"Missing {rk} generation for {cid!r}")
                out[rk][cid] = mv
            for b in DIRECT_L12_BYTE_BUDGETS:
                mv = _message_variant(tok, row[stem], byte_limit=b, eos_token_ids=eos_ids)
                if mv is None:
                    raise ValueError(f"Missing {stem} byte-budget {b} for {cid!r}")
                out[f"{stem}_bytes_{b}"][cid] = mv
    return out


def _select_primary_ja_arm(dev_ja_summaries: Mapping[str, Mapping[str, Any]]) -> str:
    missing = [a for a in DIRECT_L12_JA_ARMS if a not in dev_ja_summaries]
    if missing:
        raise ValueError(f"Missing dev JA arm summaries for primary_ja selection: {missing!r}")
    return max(
        DIRECT_L12_JA_ARMS,
        key=lambda a: (float(dev_ja_summaries[a]["cyclic4_accuracy"]), -DIRECT_L12_JA_ARMS.index(a)),
    )


def _summarize_direct_l12_arm_records(
    records: Sequence[Mapping[str, Any]],
    entries_by_id: Mapping[str, Mapping[str, Any]],
    *,
    has_unused20: bool = True,
) -> dict[str, Any]:
    if not records:
        raise ValueError("Cannot summarize empty direct layer-12 record list")
    pmap = _parent_scores_from_records(records)
    pmap_strict_v = _parent_scores_from_records(records, strict_valid=True)
    cyc_acc = sum(v["mean_score"] for v in pmap.values()) / len(pmap)
    cyc_sv = sum(v["mean_score"] for v in pmap_strict_v.values()) / len(pmap_strict_v)
    cyc_all4 = sum(float(r["strict_all4"]) for r in records) / len(records)
    cyc_valid = sum(bool(r["full_vocab_top1_is_valid"]) for r in records) / len(records)

    def _subset_stats(sub: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        d: dict[str, Any] = {
            "questions": len(sub),
            "cyclic4_accuracy": sum(float(r["score"]) for r in sub) / len(sub),
            "cyclic4_strict_all4_accuracy": sum(float(r["strict_all4"]) for r in sub) / len(sub),
        }
        if has_unused20:
            d["unused20_accuracy"] = sum(float(r["unused20_score"]) for r in sub) / len(sub)
            d["unused20_strict_all20_accuracy"] = sum(float(r["unused20_strict_all20"]) for r in sub) / len(sub)
        return d

    per_feat = {
        feat: _subset_stats([r for r in records if r["feature"] == feat])
        for feat in FEATURES
        if any(r["feature"] == feat for r in records)
    }
    per_tier: dict[str, dict[str, Any]] = {}
    for tier in TIERS:
        sub = [r for r in records if (r.get("tier") or entries_by_id[r["child_id"]].get("tier")) == tier]
        if sub:
            per_tier[tier] = _subset_stats(sub)
    per_regime: dict[str, dict[str, Any]] = {}
    for reg in WINNER_REGIMES:
        sub = [r for r in records if (r.get("winner_regime") or entries_by_id[r["child_id"]].get("winner_regime")) == reg]
        if sub:
            per_regime[reg] = _subset_stats(sub)

    out: dict[str, Any] = {
        "questions": len(records),
        "images": len({r["child_id"] for r in records}),
        "parents": len(pmap),
        "accuracy": cyc_acc,
        "parent_mean_accuracy": cyc_acc,
        "cyclic4_accuracy": cyc_acc,
        "cyclic4_strict_all4_accuracy": cyc_all4,
        "cyclic4_strict_valid_accuracy": cyc_sv,
        "full_vocab_top1_is_valid_rate": cyc_valid,
        "per_feature": per_feat,
        "per_tier": per_tier,
        "per_regime": per_regime,
    }
    if has_unused20:
        un_p: dict[str, list[float]] = defaultdict(list)
        un_sv_p: dict[str, list[float]] = defaultdict(list)
        for r in records:
            un_p[r["parent_id"]].append(float(r["unused20_score"]))
            un_sv_p[r["parent_id"]].append(float(r["unused20_strict_valid_score"]))
        out["unused20_accuracy"] = sum(sum(vs) / len(vs) for vs in un_p.values()) / len(un_p)
        out["unused20_strict_all20_accuracy"] = sum(float(r["unused20_strict_all20"]) for r in records) / len(records)
        out["unused20_strict_valid_accuracy"] = sum(sum(vs) / len(vs) for vs in un_sv_p.values()) / len(un_sv_p)
        out["unused20_full_vocab_top1_is_valid_rate"] = sum(bool(r["unused20_top1_valid"]) for r in records) / len(records)
    return out


def compute_direct_l12_power_analysis(
    parent_by_arm: Mapping[str, Mapping[str, Mapping[str, Any]]],
    pids: Sequence[str],
    strata: Sequence[str],
    *,
    primary_ja: str,
    nonlinear_arm: str,
    swapped_arm: str,
    draws: int = DIRECT_L12_POWER_DRAWS,
    seed: int = DIRECT_L12_POWER_SEED,
    sample_sizes: Sequence[int] = DIRECT_L12_POWER_SAMPLE_SIZES,
) -> dict[str, Any]:
    """Stratified paired-parent power analysis per docs/plan.md Section 18 using dev paired variance."""
    import numpy as np

    z_9833 = float(statistics.NormalDist().inv_cdf(1.0 - 0.05 / (2.0 * DIRECT_L12_BONFERRONI_M)))
    targets = (
        ("nonlinear_minus_none", nonlinear_arm, "none_text", 0.10),
        ("nonlinear_minus_swapped", nonlinear_arm, swapped_arm, 0.10),
        ("nonlinear_minus_primary_ja", nonlinear_arm, primary_ja, 0.05),
    )
    by_st: dict[str, list[int]] = defaultdict(list)
    for idx, st in enumerate(strata):
        by_st[str(st)].append(idx)
    st_names = sorted(by_st)
    n_dev = len(pids)
    st_props = {st: len(by_st[st]) / n_dev for st in st_names}
    rng = np.random.default_rng(seed)

    comp_diffs: dict[str, np.ndarray] = {}
    emp_deltas: dict[str, float] = {}
    paired_stds: dict[str, float] = {}
    for dk, arm_a, arm_b, _ in targets:
        arr = np.array(
            [float(parent_by_arm[arm_a][p]["mean_score"]) - float(parent_by_arm[arm_b][p]["mean_score"]) for p in pids],
            dtype=np.float64,
        )
        comp_diffs[dk] = arr
        emp_deltas[dk] = float(arr.mean())
        paired_stds[dk] = float(arr.std(ddof=1)) if n_dev > 1 else 0.0

    by_n: dict[str, dict[str, Any]] = {}
    rec_n: int | None = None
    for n_sim in sample_sizes:
        n_sim = int(n_sim)
        counts: dict[str, int] = {}
        rem = n_sim
        for idx_s, st in enumerate(st_names):
            if idx_s == len(st_names) - 1:
                counts[st] = rem
            else:
                c = max(1, int(round(n_sim * st_props[st])))
                c = min(c, rem - (len(st_names) - 1 - idx_s)) if rem > (len(st_names) - 1 - idx_s) else rem
                counts[st] = c
                rem -= c
        per_comp_ok_target: dict[str, np.ndarray] = {}
        per_comp_ok_emp: dict[str, np.ndarray] = {}
        comp_summary: dict[str, dict[str, Any]] = {}
        # Share the exact same stratified parent index draw across all 3 comparisons for joint power.
        idx_parts = [
            np.asarray(by_st[st], dtype=np.int64)[rng.integers(0, len(by_st[st]), size=(draws, counts[st]))]
            for st in st_names if counts[st] > 0
        ]
        draw_idx = np.concatenate(idx_parts, axis=1)
        for dk, _, _, target_delta in targets:
            arr = comp_diffs[dk]
            resid = arr - emp_deltas[dk]
            samp_r = resid[draw_idx]
            mean_r = samp_r.mean(axis=1)
            se_r = samp_r.std(axis=1, ddof=1) / math.sqrt(n_sim) if n_sim > 1 else np.zeros(draws)
            ok_target = ((target_delta + mean_r) - z_9833 * se_r) > 0.0
            ok_emp = ((emp_deltas[dk] + mean_r) - z_9833 * se_r) > 0.0
            per_comp_ok_target[dk] = ok_target
            per_comp_ok_emp[dk] = ok_emp
            comp_summary[dk] = {
                "target_delta": target_delta,
                "empirical_dev_delta": round(emp_deltas[dk], 8),
                "paired_dev_std": round(paired_stds[dk], 8),
                "power_target_lower98_33_gt_0": round(float(ok_target.mean()), 6),
                "power_empirical_lower98_33_gt_0": round(float(ok_emp.mean()), 6),
            }
        joint_target = float((per_comp_ok_target["nonlinear_minus_none"] & per_comp_ok_target["nonlinear_minus_swapped"] & per_comp_ok_target["nonlinear_minus_primary_ja"]).mean())
        joint_comm = float((per_comp_ok_target["nonlinear_minus_none"] & per_comp_ok_target["nonlinear_minus_swapped"]).mean())
        if rec_n is None and joint_target >= 0.80:
            rec_n = n_sim
        by_n[str(n_sim)] = {
            "sample_size": n_sim,
            "joint_power_comm_target_delta": round(joint_comm, 6),
            "joint_power_all3_target_delta": round(joint_target, 6),
            "comparisons": comp_summary,
        }
    return {
        "method": "stratified_paired_dev_residual_resample_bonferroni_m3",
        "draws": int(draws),
        "seed": int(seed),
        "bonferroni_m": DIRECT_L12_BONFERRONI_M,
        "z_9833": round(z_9833, 8),
        "dev_parents": n_dev,
        "recommended_min_n_80pct_all3": rec_n,
        "by_sample_size": by_n,
    }


def compute_unseen_bri2_shortcut_baselines(entries: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Question-blind and trained-feature shortcut baselines for the unseen brightness-second question.

    The 512-parent gold distribution is not uniform, and the rank-2 brightness quadrant coincides with
    other trained top-1 winners (notably ``contrast``). These rates are disclosed so the 512-parent accuracy
    is read as auxiliary; the 64-pair both-correct rate with within-pair swap is the primary endpoint.
    """
    ents = list(entries)
    if not ents:
        raise ValueError("compute_unseen_bri2_shortcut_baselines requires at least one entry")
    golds = [_resolve_brightness_second_quadrant(e) for e in ents]
    n = len(ents)
    counts = {q: sum(1 for g in golds if g == q) for q in QUADRANTS}
    majority_q = max(QUADRANTS, key=lambda q: (counts[q], -QUADRANTS.index(q)))
    return {
        "images": n,
        "gold_quadrant_counts": counts,
        "majority_quadrant": majority_q,
        "majority_quadrant_accuracy": counts[majority_q] / n,
        "predict_top1_feature_winner_accuracy": {
            feat: sum(1 for e, g in zip(ents, golds) if e["oracles"][feat]["argmax"] == g) / n
            for feat in FEATURES
        },
    }


def _validate_primary_v5_eval_entries(
    eval_entries: Sequence[Mapping[str, Any]],
    *,
    expected_task: str,
) -> dict[str, tuple[str, str, str]]:
    """Validate primary (independent-parent) v5_eval entries; return {parent_id: (stratum, tier, winner_regime)}.

    Primary ``controlled_768`` entries are controlled edits of ``natural_768`` (``is_derived=True``) that still
    count as independent parents, so ``is_derived`` is intentionally NOT a rejection criterion. Companion
    entries are detected via ``counts_as_independent_parent=False``, a foreign ``task``, or a non-null
    ``paired_primary_child_id``.
    """
    out: dict[str, tuple[str, str, str]] = {}
    for e in eval_entries:
        cid = e.get("child_id")
        if e.get("split") not in (None, "v5_eval"):
            raise ValueError(f"Primary v5_eval entry {cid!r} has split={e.get('split')!r}")
        if e.get("counts_as_independent_parent") is False:
            raise ValueError(f"Non-independent entry leaked into primary v5_eval: {cid!r}")
        if e.get("task") != expected_task:
            raise ValueError(
                f"Primary v5_eval entry {cid!r} task {e.get('task')!r} != expected {expected_task!r}"
            )
        if e.get("paired_primary_child_id") is not None:
            raise ValueError(
                f"Companion entry leaked into primary v5_eval: {cid!r} "
                f"(paired_primary_child_id={e.get('paired_primary_child_id')!r})"
            )
        pid = e["parent_id"]
        if pid in out:
            raise ValueError(f"Duplicate parent_id in primary v5_eval: {pid!r}")
        out[pid] = (str(e["stratum"]), str(e.get("tier") or ""), str(e.get("winner_regime") or ""))
    return out


def compute_direct_l12_support_flags(
    boot_doc: Mapping[str, Any],
    *,
    allow_support: bool = True,
) -> dict[str, Any]:
    bonf_lo_k = boot_doc.get("bonf_lower_key")
    if bonf_lo_k != "lower98_33":
        raise ValueError(f"Expected bonf_lower_key='lower98_33', got {bonf_lo_k!r}")
    diffs = boot_doc["differences"]
    none_d = diffs["nonlinear_minus_none"]
    swap_d = diffs["nonlinear_minus_swapped"]
    ja_d = diffs["nonlinear_minus_primary_ja"]
    comm_ok = bool(
        float(none_d["mean"]) >= 0.10
        and float(none_d[bonf_lo_k]) > 0.0
        and float(swap_d["mean"]) >= 0.10
        and float(swap_d[bonf_lo_k]) > 0.0
    )
    ja_ok = bool(
        comm_ok
        and float(ja_d["mean"]) >= 0.05
        and float(ja_d[bonf_lo_k]) > 0.0
    )
    if not allow_support:
        # Non-adopted (start conditions failed or --force-diagnostic taint) runs never claim support.
        comm_ok = False
        ja_ok = False
    return {
        "communication_effect_supported": comm_ok,
        "beats_primary_ja_supported": ja_ok,
        "gate_verdict_allowed": False,
    }


def _summarize_direct_l12_bri2_pairs(
    primary_recs: Sequence[Mapping[str, Any]],
    alt_recs: Sequence[Mapping[str, Any]],
    pair_specs: Sequence[tuple[str, str]],
    *,
    primary_swap_recs: Sequence[Mapping[str, Any]] | None = None,
    alt_swap_recs: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    p_by = {r["child_id"]: r for r in primary_recs}
    a_by = {r["child_id"]: r for r in alt_recs}
    n_pairs = len(pair_specs)
    if n_pairs == 0:
        return {"pair_count": 0, "normal": None, "within_pair_swapped": None}
    n_strict = sum(
        1.0 if (float(p_by[p]["strict_all4"]) == 1.0 and float(a_by[a]["strict_all4"]) == 1.0) else 0.0
        for p, a in pair_specs
    ) / n_pairs
    n_prod = sum(float(p_by[p]["score"]) * float(a_by[a]["score"]) for p, a in pair_specs) / n_pairs
    n_p_acc = sum(float(p_by[p]["score"]) for p, _ in pair_specs) / n_pairs
    n_a_acc = sum(float(a_by[a]["score"]) for _, a in pair_specs) / n_pairs
    normal = {
        "pair_both_correct_strict": n_strict,
        "pair_both_correct_score_product": n_prod,
        "primary_accuracy": n_p_acc,
        "alt_accuracy": n_a_acc,
    }
    swapped = None
    if primary_swap_recs is not None and alt_swap_recs is not None:
        ps_by = {r["child_id"]: r for r in primary_swap_recs}
        as_by = {r["child_id"]: r for r in alt_swap_recs}
        s_strict = sum(
            1.0 if (float(ps_by[p]["strict_all4"]) == 1.0 and float(as_by[a]["strict_all4"]) == 1.0) else 0.0
            for p, a in pair_specs
        ) / n_pairs
        s_prod = sum(float(ps_by[p]["score"]) * float(as_by[a]["score"]) for p, a in pair_specs) / n_pairs
        s_p_acc = sum(float(ps_by[p]["score"]) for p, _ in pair_specs) / n_pairs
        s_a_acc = sum(float(as_by[a]["score"]) for _, a in pair_specs) / n_pairs
        swapped = {
            "pair_both_correct_strict": s_strict,
            "pair_both_correct_score_product": s_prod,
            "primary_accuracy": s_p_acc,
            "alt_accuracy": s_a_acc,
        }
    return {"pair_count": n_pairs, "normal": normal, "within_pair_swapped": swapped}


def _write_direct_l12_details_json_lf(
    path: Path,
    header_fields: Mapping[str, Any],
    images: Sequence[Mapping[str, Any]],
    *,
    unseen_bri2_primary: Sequence[Mapping[str, Any]] = (),
    unseen_bri2_pairs: Sequence[Mapping[str, Any]] = (),
) -> str:
    """Write valid UTF-8 LF JSON with compact one-line entries per image (keeps GitHub artifacts < 50 MB)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = ["{"]
    for k, v in header_fields.items():
        lines.append(f"  {json.dumps(k, ensure_ascii=False)}: {json.dumps(v, ensure_ascii=False, allow_nan=False)},")

    def _append_array(name: str, items: Sequence[Mapping[str, Any]], *, trailing_comma: bool) -> None:
        if not items:
            comma = "," if trailing_comma else ""
            lines.append(f'  "{name}": []{comma}')
            return
        lines.append(f'  "{name}": [')
        for idx, obj in enumerate(items):
            c = "," if idx + 1 < len(items) else ""
            lines.append("    " + json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + c)
        comma = "," if trailing_comma else ""
        lines.append(f"  ]{comma}")

    _append_array("images", images, trailing_comma=True)
    _append_array("unseen_bri2_primary", unseen_bri2_primary, trailing_comma=True)
    _append_array("unseen_bri2_pairs", unseen_bri2_pairs, trailing_comma=False)
    lines.append("}")
    raw = ("\n".join(lines) + "\n").encode("utf-8")
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        tmp.write_bytes(raw)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    return _sha256_bytes(raw)


def _check_direct_layer12_eval_prereqs(
    *,
    out_dir: Path,
    exp_out_model_dir: Path,
    mapper_path: Path,
    manifest_sha: str,
    model_key: str,
    task: str,
    prereg_path_arg: str | Path | None,
    derangement_seed: int,
    derangement_map_sha256: str,
    gen_batch_size: int | None = None,
    eval_batch_size: int | None = None,
    mapper_micro_batch: int | None = None,
    full256_batch_size: int | None = None,
    exp_id: str | None = None,
    force_diagnostic: bool = False,
    models_json_path: Path | None = None,
    dspec: Mapping[str, Any] | None = None,
    require_extract_summary: bool = False,
) -> dict[str, Any]:
    import torch

    if dspec is None:
        catalog = load_models_catalog(models_json_path)
        if model_key not in catalog:
            raise ValueError(f"Unknown model_key {model_key!r}; expected one of {sorted(catalog)}")
        dspec = _direct_layer_arm_spec_for_spec(catalog[model_key], model_key)
    direct_prompt_sha = _sha256_bytes(DIRECT_L12_SENDER_PROMPT.encode("utf-8"))
    eff_exp_id = exp_id if exp_id is not None else exp_out_model_dir.parent.name
    start_check_path = exp_out_model_dir / "dev_start_check.json"
    if not start_check_path.is_file():
        raise RuntimeError(
            f"Task ({model_key}, {task}) missing dev_start_check.json at {start_check_path}."
        )
    if not prereg_path_arg or not Path(prereg_path_arg).is_file():
        raise ValueError("--prereg-path pointing to a frozen preregistration markdown is required for v5_eval")
    prereg_path = Path(prereg_path_arg)
    prereg_raw = prereg_path.read_bytes()
    if b"\r" in prereg_raw:
        raise ValueError(f"CR byte found in preregistration markdown: {prereg_path}")
    prereg_text = prereg_raw.decode("utf-8")
    prereg_posix = prereg_path.as_posix()
    prereg_sha = _sha256_bytes(prereg_raw)

    sc_doc, start_check_sha = _read_json_no_cr(start_check_path, label=str(start_check_path))
    start_ok = _validate_start_check_doc(
        sc_doc, sc_sha=start_check_sha, exp_id=eff_exp_id, model_key=model_key,
        manifest_sha=manifest_sha, task=task, prereg_text=prereg_text,
        require_adopted_true=not force_diagnostic,
    )
    task_sc = sc_doc["tasks"][task]
    if not force_diagnostic:
        for req_k in ("direct_ge_075", "numeric_ge_090", "none_ci_lower_le_025"):
            if task_sc.get(req_k) is not True:
                raise RuntimeError(
                    f"dev_start_check.json task {task!r} failed {req_k}={task_sc.get(req_k)!r}"
                )

    dev_sel_path = out_dir / "dev_direct_layer12_selection.json"
    if not dev_sel_path.is_file():
        raise FileNotFoundError(f"Missing dev_direct_layer12_selection.json required for v5_eval: {dev_sel_path}")
    dev_sel, dev_sel_sha = _read_json_no_cr(dev_sel_path, label=str(dev_sel_path))
    if (
        dev_sel.get("protocol") != DIRECT_L12_DEV_SELECTION_PROTOCOL
        or dev_sel.get("schema_version") != DIRECT_L12_SCHEMA_VERSION
        or dev_sel.get("gate_verdict_allowed") is not False
        or dev_sel.get("exp_id") != eff_exp_id
        or dev_sel.get("manifest_sha256") != manifest_sha
        or dev_sel.get("model_key") != model_key
        or dev_sel.get("task") != task
        or dev_sel.get("reference_layer_1based") != dspec["reference_layer_1based"]
        or dev_sel.get("direct_prompt_sha256") != direct_prompt_sha
    ):
        raise ValueError("dev_direct_layer12_selection.json metadata mismatch")
    if dev_sel_sha not in prereg_text:
        raise ValueError("dev_direct_layer12_selection.json SHA-256 missing from preregistration markdown")

    primary_ja = _select_primary_ja_arm(dev_sel.get("ja_arm_summaries_dev", {}))
    if dev_sel.get("primary_ja") != primary_ja:
        raise ValueError(
            f"dev_direct_layer12_selection.json primary_ja mismatch: {dev_sel.get('primary_ja')!r} vs {primary_ja!r}"
        )
    if primary_ja not in prereg_text:
        raise ValueError(f"primary_ja ({primary_ja!r}) missing from preregistration markdown")
    if dspec["nonlinear_arm"] not in prereg_text:
        raise ValueError(f"Primary fixed arm ({dspec['nonlinear_arm']!r}) missing from preregistration markdown")

    if not mapper_path.is_file():
        raise FileNotFoundError(f"Missing frozen direct layer-12 mapper cache: {mapper_path}")
    mappers_sha = _sha256_file(mapper_path)
    if mappers_sha != dev_sel.get("mappers_sha256"):
        raise ValueError(f"Frozen direct layer-12 mapper SHA-256 mismatch: {mappers_sha} vs {dev_sel.get('mappers_sha256')}")
    if mappers_sha not in prereg_text:
        raise ValueError("Frozen direct layer-12 mapper SHA-256 missing from preregistration markdown")
    saved_mappers = torch.load(mapper_path, map_location="cpu", weights_only=True)
    for field, exp_val in (
        ("manifest_sha256", manifest_sha), ("model_key", model_key), ("task", task),
        ("direct_prompt_sha256", direct_prompt_sha),
        ("reference_layer_1based", dspec["reference_layer_1based"]),
    ):
        if saved_mappers.get(field) != exp_val:
            raise ValueError(f"Frozen direct layer-12 mapper cache {field} mismatch")
    ds_sched16 = dev_sel.get("receiver_schedule_sha256")
    ds_sched256 = dev_sel.get("receiver_schedule_256_sha256")
    if not _is_sha256_hex(ds_sched16) or not _is_sha256_hex(ds_sched256):
        raise ValueError(
            "dev_direct_layer12_selection.json receiver_schedule_sha256 / receiver_schedule_256_sha256 "
            "must be 64-char lowercase hex SHA-256 strings"
        )
    if saved_mappers.get("receiver_schedule_sha256") != ds_sched16:
        raise ValueError(
            "Frozen direct layer-12 mapper cache receiver_schedule_sha256 mismatch against "
            "dev_direct_layer12_selection.json"
        )
    saved_bundles = saved_mappers.get("bundles")
    if not isinstance(saved_bundles, Mapping):
        raise ValueError("Frozen direct layer-12 mapper cache missing bundles")
    for b_name in ("linear", "nonlinear"):
        b_obj = saved_bundles.get(b_name)
        if not isinstance(b_obj, Mapping) or b_obj.get("receiver_schedule_sha256") != ds_sched16:
            raise ValueError(
                f"Frozen direct layer-12 mapper bundle {b_name!r} receiver_schedule_sha256 mismatch against "
                "dev_direct_layer12_selection.json"
            )

    for req_sha in (manifest_sha, direct_prompt_sha, derangement_map_sha256):
        if req_sha not in prereg_text:
            raise ValueError(f"Required SHA-256 ({req_sha}) missing from preregistration markdown")
    declared_seed = _parse_prereg_positive_int_decls(prereg_text, "derangement_seed")
    if declared_seed != {int(derangement_seed)}:
        raise ValueError(f"derangement_seed ({derangement_seed}) mismatch against prereg: {sorted(declared_seed)!r}")
    declared_m = (
        _parse_prereg_positive_int_decls(prereg_text, "bonferroni_m")
        | _parse_prereg_positive_int_decls(prereg_text, "m_bonferroni")
    )
    if declared_m != {DIRECT_L12_BONFERRONI_M}:
        raise ValueError(f"bonferroni_m ({DIRECT_L12_BONFERRONI_M}) mismatch against prereg: {sorted(declared_m)!r}")
    for key_name, cli_val in (
        ("eval_batch_size", eval_batch_size),
        ("gen_batch_size", gen_batch_size),
        ("mapper_micro_batch", mapper_micro_batch),
        ("full256_batch_size", full256_batch_size),
    ):
        decls = _parse_prereg_positive_int_decls(prereg_text, key_name)
        if len(decls) != 1 or next(iter(decls)) < 1:
            raise ValueError(f"{key_name} must be uniquely declared (>=1) in prereg: {sorted(decls)!r}")
        if cli_val is not None and decls != {int(cli_val)}:
            raise ValueError(f"{key_name} ({cli_val}) mismatch against prereg: {sorted(decls)!r}")

    ex_eval_path = out_dir / "extract_summary_v5_eval.json"
    if ex_eval_path.is_file():
        ex_doc_fd, _ = _read_json_no_cr(ex_eval_path, label=str(ex_eval_path))
        _inspect_force_diagnostic_state(ex_doc_fd, str(ex_eval_path), reject=not force_diagnostic)
    if require_extract_summary:
        if not ex_eval_path.is_file():
            raise FileNotFoundError(f"Missing extract_summary_v5_eval.json required for v5_eval: {ex_eval_path}")
        ex_doc, _ = _read_json_no_cr(ex_eval_path, label=str(ex_eval_path))
        if ex_doc.get("prereg_sha256") != prereg_sha:
            raise ValueError(
                f"extract_summary_v5_eval.json prereg_sha256 mismatch: {ex_doc.get('prereg_sha256')!r} vs {prereg_sha!r}"
            )
        if ex_doc.get("prereq_mode") != "direct-layer12" or ex_doc.get("direct_prompt_sha256") != direct_prompt_sha:
            raise ValueError("extract_summary_v5_eval.json direct-layer12 metadata mismatch")
        if gen_batch_size is not None and ex_doc.get("gen_batch_size") != int(gen_batch_size):
            raise ValueError(
                f"extract_summary_v5_eval.json gen_batch_size mismatch: {ex_doc.get('gen_batch_size')!r} vs {gen_batch_size!r}"
            )
    return {
        "start_ok": start_ok,
        "start_check_sha": start_check_sha,
        "prereg_posix": prereg_posix,
        "prereg_sha": prereg_sha,
        "prereg_text": prereg_text,
        "dev_sel": dev_sel,
        "dev_sel_sha": dev_sel_sha,
        "mappers_sha": mappers_sha,
        "saved_mappers": saved_mappers,
        "primary_ja": primary_ja,
        "dspec": dict(dspec),
    }


def _load_direct_l12_gen_rows(
    gen_path: Path,
    entries: Sequence[Mapping[str, Any]],
    *,
    manifest_sha: str,
    model_key: str,
    revision: str,
    task: str,
    prompt_hashes: Mapping[str, str],
    direct_prompt_sha: str,
    esig: Mapping[str, str],
    gen_bs: int,
    prereg_sha: str | None,
    force_diagnostic: bool,
) -> dict[str, dict[str, Any]]:
    if not gen_path.is_file():
        raise FileNotFoundError(f"Missing direct layer-12 generations cache: {gen_path}")
    entries_by_cid = {e["child_id"]: e for e in entries}
    rows_by_cid: dict[str, dict[str, Any]] = {}
    for bln in gen_path.read_bytes().splitlines():
        if not bln.strip():
            continue
        row = json.loads(bln.decode("utf-8"))
        cid = row.get("child_id")
        if cid not in entries_by_cid:
            continue
        e = entries_by_cid[cid]
        exp_pr = prereg_sha if (e["split"] == "v5_eval" and prereg_sha is not None) else None
        if not _gen_row_matches_context(
            row, manifest_sha=manifest_sha, model_key=model_key, revision=revision,
            task=task, prompt_hashes=prompt_hashes, esig=esig, expected_entry=e,
            gen_batch_size=gen_bs, expected_prereg_sha=exp_pr, force_diagnostic=force_diagnostic,
        ):
            raise ValueError(f"Direct layer-12 generation row mismatch for {cid!r}")
        if (
            row.get("prereq_mode") != "direct-layer12"
            or row.get("direct_prompt_sha256") != direct_prompt_sha
            or "free_ja_regen_2048" not in row
            or "structured_ja_regen_2048" not in row
        ):
            raise ValueError(f"Direct layer-12 generation row missing required fields for {cid!r}")
        rows_by_cid[cid] = row
    missing = sorted(set(entries_by_cid) - set(rows_by_cid))
    if missing:
        raise ValueError(f"Missing direct layer-12 generation rows for {task!r}: {missing[:5]!r}")
    return rows_by_cid


def _run_direct_layer12_eval(args) -> dict[str, Any]:
    import numpy as np
    import torch

    mk = args.model_key
    task = args.task
    split_mode = args.split
    der_seed = int(getattr(args, "derangement_seed", DERANGEMENT_SEED))
    gen_bs = int(getattr(args, "gen_batch_size", 1))
    eval_bs = int(getattr(args, "eval_batch_size", 1))
    mapper_mb = int(getattr(args, "mapper_micro_batch", 4))
    full256_bs = int(getattr(args, "full256_batch_size", 2))
    force_diag = bool(getattr(args, "force_diagnostic", False))
    for nm, val in (
        ("gen_batch_size", gen_bs), ("eval_batch_size", eval_bs),
        ("mapper_micro_batch", mapper_mb), ("full256_batch_size", full256_bs),
    ):
        if val < 1:
            raise ValueError(f"{nm} must be >= 1, got {val}")

    _validate_direct_l12_sender_prompt(DIRECT_L12_SENDER_PROMPT)
    direct_prompt_sha = _sha256_bytes(DIRECT_L12_SENDER_PROMPT.encode("utf-8"))
    direct_prompt_hashes = _direct_l12_prompt_hashes()
    sig_dir_name = f"signals_direct_{direct_prompt_sha[:12]}"
    gen_dir_name = f"generations_direct_{direct_prompt_sha[:12]}"

    catalog_pre = load_models_catalog(args.models_json)
    if mk not in catalog_pre:
        raise ValueError(f"Unknown model_key {mk!r}; expected one of {sorted(catalog_pre)}")
    dspec = _direct_layer_arm_spec_for_spec(catalog_pre[mk], mk)
    ref_layer = dspec["reference_layer_1based"]
    full_sig_key = dspec["full256_signal_key"]
    pool_sig_key = dspec["pooled16_signal_key"]

    _, entries, manifest_sha = load_colab_manifest(args.manifest, task_filter=task)
    by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e in entries:
        by_split[e["split"]].append(e)
    train_entries = sorted(by_split["train"], key=lambda x: x["child_id"])
    dev_entries = sorted(by_split["dev"], key=lambda x: x["child_id"])
    eval_entries = sorted(by_split["v5_eval"], key=lambda x: x["child_id"])
    if split_mode == "v5_eval":
        _validate_primary_v5_eval_entries(eval_entries, expected_task=task)
    bri2_alt_entries = (
        _load_direct_l12_bri2_alt_entries(args.manifest, eval_entries)
        if (split_mode == "v5_eval" and task == "controlled_768")
        else []
    )
    target_entries = dev_entries if split_mode == "dev" else eval_entries
    if not target_entries or not train_entries:
        raise ValueError(f"Missing train or {split_mode} entries for task={task!r}")
    entries_by_id = {e["child_id"]: e for e in target_entries}
    for ae in bri2_alt_entries:
        entries_by_id[ae["child_id"]] = ae
    donors = build_cross_parent_derangement_map(target_entries, seed=der_seed)
    der_map_sha = _canonical_json_sha(donors)

    out_dir = Path(args.out_dir) / args.exp_id / mk / task
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_root = Path(args.cache_dir) / args.exp_id / mk / task
    sig_dir = cache_root / sig_dir_name
    gen_dir = cache_root / gen_dir_name
    mapper_path = cache_root / f"direct_l12_mappers_{mk}_{task}.pt"
    exp_out_model_dir = Path(args.out_dir) / args.exp_id / mk
    start_check_path = exp_out_model_dir / "dev_start_check.json"

    prereg_posix = prereg_sha = dev_sel = dev_sel_sha = mappers_sha = saved_mappers = primary_ja = None
    start_ok = False
    start_check_sha = None
    if split_mode == "v5_eval":
        prereq = _check_direct_layer12_eval_prereqs(
            out_dir=out_dir, exp_out_model_dir=exp_out_model_dir, mapper_path=mapper_path,
            manifest_sha=manifest_sha, model_key=mk, task=task, prereg_path_arg=args.prereg_path,
            derangement_seed=der_seed, derangement_map_sha256=der_map_sha,
            gen_batch_size=gen_bs, eval_batch_size=eval_bs,
            mapper_micro_batch=mapper_mb, full256_batch_size=full256_bs,
            exp_id=args.exp_id, force_diagnostic=force_diag,
            models_json_path=args.models_json, dspec=dspec, require_extract_summary=True,
        )
        start_ok = prereq["start_ok"]
        start_check_sha = prereq["start_check_sha"]
        prereg_posix = prereq["prereg_posix"]
        prereg_sha = prereq["prereg_sha"]
        dev_sel = prereq["dev_sel"]
        dev_sel_sha = prereq["dev_sel_sha"]
        mappers_sha = prereq["mappers_sha"]
        saved_mappers = prereq["saved_mappers"]
        primary_ja = prereq["primary_ja"]
    else:
        if not start_check_path.is_file():
            raise RuntimeError(f"Missing dev_start_check.json at {start_check_path}")
        sc_doc, start_check_sha = _read_json_no_cr(start_check_path, label=str(start_check_path))
        start_ok = _validate_start_check_doc(
            sc_doc, sc_sha=start_check_sha, exp_id=args.exp_id, model_key=mk,
            manifest_sha=manifest_sha, task=task, prereg_text=None,
            require_adopted_true=not force_diag,
        )
        if not force_diag:
            task_sc = sc_doc["tasks"][task]
            for req_k in ("direct_ge_075", "numeric_ge_090", "none_ci_lower_le_025"):
                if task_sc.get(req_k) is not True:
                    raise RuntimeError(f"dev_start_check.json task {task!r} failed {req_k}")

    model, processor, snap, spec = _load_colab_model(
        mk, Path(args.model_dir), models_json_path=args.models_json,
        verify_shard_hashes=not args.skip_shard_hash,
    )
    esig = env_signature()
    eff_device = _infer_device(model)
    sym_ids = _check_answer_tokens(processor, spec)
    eos_ids = _eos_token_ids(model, processor, spec)
    slot_id = _select_slot_token_id(model, processor)
    tok = getattr(processor, "tokenizer", processor)
    emb_rms = get_scaled_emb_rms(model)
    d_dim = int(spec["hidden_size"])
    valid_n_slots = int(spec["grid_specs"][str(target_entries[0]["resolution"])]["valid_image_tokens"])

    loaded_step_peaks: list[int] = []

    def _load_direct_sigs(entries_list: Sequence[Mapping[str, Any]], s_dir: Path, s_task: str) -> dict[str, dict[str, Any]]:
        res: dict[str, dict[str, Any]] = {}
        for e in entries_list:
            cid = e["child_id"]
            pt_p = s_dir / f"{cid}.pt"
            if not pt_p.is_file():
                raise FileNotFoundError(f"Missing direct signal cache: {pt_p}")
            obj = torch.load(pt_p, map_location="cpu", weights_only=True)
            ok_s, rsn = _direct_signal_obj_matches_context(
                obj, entry=e, model_key=mk, revision=spec["revision"], task=s_task,
                ref_layer_1based=ref_layer, direct_prompt_sha=direct_prompt_sha,
                esig=esig, expected_prereg_sha=(prereg_sha if e["split"] == "v5_eval" else None),
                force_diagnostic=force_diag,
            )
            if not ok_s:
                raise ValueError(f"Direct signal cache mismatch for {cid!r}: {rsn}")
            sp = _check_step_peak_value(
                obj.get("_extract_meta", {}).get("step_peak_reserved_bytes"),
                snap["limit_bytes"], f"{mk}_{s_task}_direct_sig_{cid}", required=True,
            )
            loaded_step_peaks.append(sp)
            res[cid] = {
                full_sig_key: obj[full_sig_key].detach().cpu().contiguous().to(torch.bfloat16),
                pool_sig_key: obj[pool_sig_key].detach().cpu().contiguous().to(torch.bfloat16),
            }
        return res

    need_sigs = (train_entries + dev_entries) if split_mode == "dev" else eval_entries
    sig_loaded = _load_direct_sigs(need_sigs, sig_dir, task)
    alt_sig_loaded: dict[str, dict[str, Any]] = {}
    if bri2_alt_entries:
        alt_sig_dir = Path(args.cache_dir) / args.exp_id / mk / DIRECT_L12_BRI2_ALT_TASK / sig_dir_name
        alt_sig_loaded = _load_direct_sigs(bri2_alt_entries, alt_sig_dir, DIRECT_L12_BRI2_ALT_TASK)

    gen_rows = _load_direct_l12_gen_rows(
        gen_dir / "messages.jsonl", target_entries,
        manifest_sha=manifest_sha, model_key=mk, revision=spec["revision"], task=task,
        prompt_hashes=direct_prompt_hashes, direct_prompt_sha=direct_prompt_sha, esig=esig,
        gen_bs=gen_bs, prereg_sha=prereg_sha, force_diagnostic=force_diag,
    )
    ja_msgs_by_arm = _build_direct_l12_ja_messages(tok, gen_rows, target_entries, eos_ids)
    alt_ja_msgs_by_arm: dict[str, dict[str, dict[str, Any]]] = {}
    if bri2_alt_entries:
        alt_gen_path = Path(args.cache_dir) / args.exp_id / mk / DIRECT_L12_BRI2_ALT_TASK / gen_dir_name / "messages.jsonl"
        alt_gen_rows = _load_direct_l12_gen_rows(
            alt_gen_path, bri2_alt_entries,
            manifest_sha=manifest_sha, model_key=mk, revision=spec["revision"], task=DIRECT_L12_BRI2_ALT_TASK,
            prompt_hashes=direct_prompt_hashes, direct_prompt_sha=direct_prompt_sha, esig=esig,
            gen_bs=gen_bs, prereg_sha=prereg_sha, force_diagnostic=force_diag,
        )
        alt_ja_msgs_by_arm = _build_direct_l12_ja_messages(tok, alt_gen_rows, bri2_alt_entries, eos_ids)
    for row in [*gen_rows.values(), *([] if not bri2_alt_entries else alt_gen_rows.values())]:
        loaded_step_peaks.append(
            _check_step_peak_value(row.get("step_peak_reserved_bytes"), snap["limit_bytes"], f"{mk}_{task}_direct_gen", required=True)
        )

    recv_sched_16 = _receiver_input_schedule_signature(model, processor, slot_id, 16)
    recv_sched_256 = _receiver_input_schedule_signature(model, processor, slot_id, valid_n_slots)
    if split_mode == "v5_eval":
        if not _is_sha256_hex(dev_sel.get("receiver_schedule_sha256")) or recv_sched_16 != dev_sel.get("receiver_schedule_sha256"):
            raise ValueError(
                f"Live 16-slot receiver schedule SHA-256 ({recv_sched_16}) mismatch against "
                f"dev_direct_layer12_selection.json ({dev_sel.get('receiver_schedule_sha256')!r})"
            )
        if not _is_sha256_hex(dev_sel.get("receiver_schedule_256_sha256")) or recv_sched_256 != dev_sel.get("receiver_schedule_256_sha256"):
            raise ValueError(
                f"Live full-position receiver schedule SHA-256 ({recv_sched_256}) mismatch against "
                f"dev_direct_layer12_selection.json ({dev_sel.get('receiver_schedule_256_sha256')!r})"
            )

    def _msgs_digest(m_by_arm: Mapping[str, Mapping[str, Mapping[str, Any]]]) -> dict[str, list[list[str]]]:
        return {
            an: [[cid, m["text"]] for cid, m in sorted(m_map.items())]
            for an, m_map in sorted(m_by_arm.items())
        }

    messages_sha = _canonical_json_sha({
        "primary": _msgs_digest(ja_msgs_by_arm),
        "bri2_alt": _msgs_digest(alt_ja_msgs_by_arm),
    })
    is_eval_fd_tainted, ex_fd_used_pre, ex_fd_hist_pre = _inspect_eval_ckpt_taint(
        out_dir, split_mode=split_mode, force_diag=force_diag,
        require_extract_summary=(split_mode == "v5_eval"),
    )
    ckpt_dir = cache_root / (
        f"direct_layer12_ckpts_{split_mode}_diag"
        if is_eval_fd_tainted
        else f"direct_layer12_ckpts_{split_mode}"
    )
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_meta = {
        "env_sig": esig,
        "manifest_sha256": manifest_sha,
        "model_key": mk,
        "task": task,
        "revision": spec["revision"],
        "split_mode": f"direct_l12_{split_mode}",
        "prereg_sha256": prereg_sha,
        # Bound to the finalized mapper SHA-256 (dev: trained or loaded; v5_eval: frozen) before any arm checkpoint I/O.
        "mappers_sha256": mappers_sha,
        "direct_prompt_sha256": direct_prompt_sha,
        "eval_batch_size": eval_bs,
        "full256_batch_size": full256_bs,
        "mapper_micro_batch": mapper_mb,
        "gen_batch_size": gen_bs,
        "derangement_seed": der_seed,
        "derangement_map_sha256": der_map_sha,
        "receiver_schedule_sha256": recv_sched_16,
        "receiver_schedule_256_sha256": recv_sched_256,
        "primary_ja": primary_ja,
        "messages_sha256": messages_sha,
        "force_diagnostic": bool(is_eval_fd_tainted),
        "force_diagnostic_history": list(ex_fd_hist_pre),
    }

    def _require_bound_mappers_sha(stem: str) -> None:
        if not _is_sha256_hex(ckpt_meta.get("mappers_sha256")):
            raise RuntimeError(
                f"Direct layer-12 checkpoint {stem!r} requires ckpt_meta['mappers_sha256'] bound to a 64-hex SHA-256 "
                f"(got {ckpt_meta.get('mappers_sha256')!r})"
            )

    def _load_ckpt(stem: str, *, arm_input_sha: str):
        _require_bound_mappers_sha(stem)
        if not _is_sha256_hex(arm_input_sha):
            raise ValueError(f"arm_input_sha for checkpoint {stem!r} must be a 64-hex SHA-256, got {arm_input_sha!r}")
        cp = ckpt_dir / f"{stem}.pt"
        if not cp.is_file():
            return None
        obj = torch.load(cp, map_location="cpu", weights_only=True)
        if (
            not isinstance(obj, Mapping)
            or _ckpt_meta_rejects_untainted(obj.get("ckpt_meta"), allow_tainted=is_eval_fd_tainted)
            or obj.get("ckpt_meta") != ckpt_meta
            or obj.get("arm_input_sha256") != arm_input_sha
            or obj.get("step_peak_reserved_bytes") is None
        ):
            return None
        sp = _check_step_peak_value(
            obj.get("step_peak_reserved_bytes"), snap["limit_bytes"], f"{mk}_{task}_dl12_{stem}", required=True,
        )
        loaded_step_peaks.append(sp)
        return obj

    def _save_ckpt(
        stem: str,
        payload: dict[str, Any],
        *,
        arm_input_sha: str,
        extra_peaks: Sequence[int] = (),
    ) -> int:
        _require_bound_mappers_sha(stem)
        if not _is_sha256_hex(arm_input_sha):
            raise ValueError(f"arm_input_sha for checkpoint {stem!r} must be a 64-hex SHA-256, got {arm_input_sha!r}")
        sp = max([_checked_live_vram(snap["limit_bytes"], f"{mk}_{task}_dl12_{stem}"), *[int(x) for x in extra_peaks]])
        torch.save(
            {"ckpt_meta": dict(ckpt_meta), "arm_input_sha256": arm_input_sha, "step_peak_reserved_bytes": sp, **payload},
            ckpt_dir / f"{stem}.pt",
        )
        loaded_step_peaks.append(sp)
        return sp

    eval_perms = tuple(range(4)) if split_mode == "dev" else tuple(range(24))
    has_unused20 = (split_mode == "v5_eval")
    arm_records: dict[str, list[dict[str, Any]]] = {}
    ja_prompt_lens: dict[str, list[int]] = {}
    slot_vec_sha_by_arm: dict[str, dict[str, str]] = {}
    quant_stats: dict[str, dict[str, Any]] = {}
    mapper_train_metas: dict[str, dict[str, Any]] = {}
    unseen_primary_recs: dict[str, list[dict[str, Any]]] = {}
    unseen_pair_recs: dict[str, dict[str, list[dict[str, Any]]]] = {}
    pair_specs = [(ae["paired_primary_child_id"], ae["child_id"]) for ae in bri2_alt_entries]
    primary_pair_entries = [entries_by_id[p] for p, _ in pair_specs]
    tgt_cids = [e["child_id"] for e in target_entries]
    alt_cids = [ae["child_id"] for ae in bri2_alt_entries]
    pair_specs_json = [[p_cid, a_cid] for p_cid, a_cid in pair_specs]

    def _chunk_plan(queries_per_image: int, bs: int | None) -> list[list[Mapping[str, Any]]]:
        n_img = int(DIRECT_L12_EVAL_CKPT_CHUNK_IMAGES)
        if n_img < 1:
            raise ValueError(f"DIRECT_L12_EVAL_CKPT_CHUNK_IMAGES must be >= 1, got {n_img}")
        if bs is not None:
            # Align chunk size to a multiple of bs / gcd(bs, queries_per_image) so chunk boundaries
            # coincide strictly with receiver batch boundaries and results match unchunked evaluation.
            unit_imgs = int(bs) // math.gcd(int(bs), int(queries_per_image))
            if n_img % unit_imgs != 0:
                n_img = ((n_img + unit_imgs - 1) // unit_imgs) * unit_imgs
        n_img = min(n_img, len(target_entries))
        return [list(target_entries[i:i + n_img]) for i in range(0, len(target_entries), n_img)]

    def _run_chunked_main_arm(
        stem: str,
        arm_input_sha: str,
        eval_chunk,
        *,
        queries_per_image: int,
        bs: int | None,
    ) -> tuple[list[dict[str, Any]], list[int] | None]:
        """Evaluate a main 24-perm arm with deterministic per-chunk checkpoints ({stem}__partNNN.pt)."""
        ck = _load_ckpt(stem, arm_input_sha=arm_input_sha)
        if ck is not None:
            return ck["records"], ck.get("prompt_lens")
        chunks = _chunk_plan(queries_per_image, bs)
        recs_all: list[dict[str, Any]] = []
        lens_all: list[int] = []
        has_lens = False
        part_peaks: list[int] = []
        for c_idx, sub in enumerate(chunks):
            part_stem = f"{stem}__part{c_idx:03d}"
            sub_ids = [e["child_id"] for e in sub]
            ckp = _load_ckpt(part_stem, arm_input_sha=arm_input_sha)
            if (
                ckp is not None
                and ckp.get("chunk_child_ids") == sub_ids
                and ckp.get("chunk_index") == c_idx
                and ckp.get("chunk_count") == len(chunks)
            ):
                recs_c, lens_c = ckp["records"], ckp.get("prompt_lens")
                part_peaks.append(int(ckp["step_peak_reserved_bytes"]))
            else:
                recs_c, lens_c = eval_chunk(sub)
                part_payload: dict[str, Any] = {
                    "records": recs_c,
                    "chunk_child_ids": sub_ids,
                    "chunk_index": c_idx,
                    "chunk_count": len(chunks),
                }
                if lens_c is not None:
                    part_payload["prompt_lens"] = [int(x) for x in lens_c]
                part_peaks.append(_save_ckpt(part_stem, part_payload, arm_input_sha=arm_input_sha))
            recs_all.extend(recs_c)
            if lens_c is not None:
                has_lens = True
                lens_all.extend(int(x) for x in lens_c)
        final_payload: dict[str, Any] = {"records": recs_all, "chunk_count": len(chunks)}
        if has_lens:
            final_payload["prompt_lens"] = lens_all
        _save_ckpt(stem, final_payload, arm_input_sha=arm_input_sha, extra_peaks=part_peaks)
        return recs_all, (lens_all if has_lens else None)

    try:
        with _direct_l12_isolation():
            img_dir = Path(args.image_dir) if args.image_dir else None
            if img_dir is None:
                raise ValueError("--image-dir is required for direct-layer12-eval (direct_image control)")
            tr_pool = {e["child_id"]: sig_loaded[e["child_id"]][pool_sig_key] for e in train_entries} if split_mode == "dev" else {}
            tgt_pool = {e["child_id"]: sig_loaded[e["child_id"]][pool_sig_key] for e in target_entries}
            tgt_full = {e["child_id"]: sig_loaded[e["child_id"]][full_sig_key] for e in target_entries}
            alt_pool = {e["child_id"]: alt_sig_loaded[e["child_id"]][pool_sig_key] for e in bri2_alt_entries}
            alt_full = {e["child_id"]: alt_sig_loaded[e["child_id"]][full_sig_key] for e in bri2_alt_entries}

            if split_mode == "dev":
                mappers_ckpt_meta = {
                    "env_sig": esig,
                    "manifest_sha256": manifest_sha,
                    "model_key": mk,
                    "task": task,
                    "revision": spec["revision"],
                    "direct_prompt_sha256": direct_prompt_sha,
                    "mapper_micro_batch": mapper_mb,
                    "receiver_schedule_sha256": recv_sched_16,
                    "tr_pool_sha256": _direct_l12_tensor_map_sha(tr_pool, [e["child_id"] for e in train_entries]),
                    "tgt_pool_sha256": _direct_l12_tensor_map_sha(tgt_pool, tgt_cids),
                    "force_diagnostic": bool(force_diag),
                }
                mc_path = ckpt_dir / "mappers_and_codecs.pt"
                ck_m = None
                if mc_path.is_file() and mapper_path.is_file():
                    obj_m = torch.load(mc_path, map_location="cpu", weights_only=True)
                    if (
                        isinstance(obj_m, Mapping)
                        and not _ckpt_meta_rejects_untainted(obj_m.get("ckpt_meta"), allow_tainted=is_eval_fd_tainted)
                        and obj_m.get("ckpt_meta") == mappers_ckpt_meta
                        and obj_m.get("step_peak_reserved_bytes") is not None
                        and _is_sha256_hex(obj_m.get("mappers_sha256"))
                        and obj_m.get("mappers_sha256") == _sha256_file(mapper_path)
                    ):
                        loaded_step_peaks.append(_check_step_peak_value(
                            obj_m.get("step_peak_reserved_bytes"), snap["limit_bytes"],
                            f"{mk}_{task}_dl12_mappers_and_codecs", required=True,
                        ))
                        ck_m = obj_m
                if ck_m is not None:
                    saved_mappers = torch.load(mapper_path, map_location="cpu", weights_only=True)
                    mappers_sha = str(ck_m["mappers_sha256"])
                    mapper_train_metas = ck_m["mapper_train_metas"]
                    lin_bundle = _deserialize_direct_l12_bundle(saved_mappers["bundles"]["linear"], device="cpu")
                    nonlin_bundle = _deserialize_direct_l12_bundle(saved_mappers["bundles"]["nonlinear"], device="cpu")
                    const_slot_vec = saved_mappers["const_slots"].detach().cpu().contiguous().to(torch.bfloat16)
                    quant_codecs = {
                        qn: {
                            "k_dim": int(qc["k_dim"]),
                            "n_slots": int(qc["n_slots"]),
                            "d_dim": int(qc["d_dim"]),
                            "mu": qc["mu"].detach().cpu().numpy() if hasattr(qc["mu"], "detach") else qc["mu"],
                            "sd": qc["sd"].detach().cpu().numpy() if hasattr(qc["sd"], "detach") else qc["sd"],
                            "basis": qc["basis"].detach().cpu().numpy() if hasattr(qc["basis"], "detach") else qc["basis"],
                        }
                        for qn, qc in saved_mappers["quant_codecs"].items()
                    }
                else:
                    lin_bundle, lin_meta = train_direct_l12_mapper(
                        model, processor, sym_ids, slot_id, "linear",
                        train_entries, dev_entries, tr_pool, tgt_pool,
                        lr=DIRECT_L12_MAPPER_LR, weight_decay=DIRECT_L12_MAPPER_WEIGHT_DECAY,
                        micro_batch=mapper_mb, eff_batch=DIRECT_L12_MAPPER_EFF_BATCH,
                        seed=TRAIN_SEED, device=eff_device, allow_stub_tokenizer=not hasattr(tok, "apply_chat_template"),
                    )
                    nonlin_bundle, nonlin_meta = train_direct_l12_mapper(
                        model, processor, sym_ids, slot_id, "nonlinear",
                        train_entries, dev_entries, tr_pool, tgt_pool,
                        lr=DIRECT_L12_MAPPER_LR, weight_decay=DIRECT_L12_MAPPER_WEIGHT_DECAY,
                        micro_batch=mapper_mb, eff_batch=DIRECT_L12_MAPPER_EFF_BATCH,
                        seed=TRAIN_SEED, device=eff_device, allow_stub_tokenizer=not hasattr(tok, "apply_chat_template"),
                    )
                    mapper_train_metas = {"linear": lin_meta, "nonlinear": nonlin_meta}
                    tr_lin_map, _ = _build_pre_question_direct_slot_map("linear", tr_pool, mapper_bundle=lin_bundle, device=eff_device)
                    tr_nonlin_map, _ = _build_pre_question_direct_slot_map("nonlinear", tr_pool, mapper_bundle=nonlin_bundle, device=eff_device)
                    tr_nonlin_arr = np.stack([tr_nonlin_map[e["child_id"]].float().numpy() for e in train_entries], axis=0)
                    tr_lin_arr = np.stack([tr_lin_map[e["child_id"]].float().numpy() for e in train_entries], axis=0)
                    const_slot_vec = torch.from_numpy(tr_nonlin_arr.mean(axis=0)).contiguous().to(torch.bfloat16)
                    quant_codecs: dict[str, dict[str, Any]] = {}
                    quant_codecs_pt: dict[str, dict[str, Any]] = {}
                    for k_dim in DIRECT_L12_QUANT_DIMS:
                        for q_arch, q_arr in (("linear", tr_lin_arr), ("nonlinear", tr_nonlin_arr)):
                            q_name = f"quant_{k_dim}_{q_arch}"
                            c_np = fit_train_pca_quant_codec(q_arr, k_dim)
                            quant_codecs[q_name] = c_np
                            quant_codecs_pt[q_name] = {
                                "k_dim": int(c_np["k_dim"]),
                                "n_slots": int(c_np["n_slots"]),
                                "d_dim": int(c_np["d_dim"]),
                                "mu": torch.from_numpy(c_np["mu"].copy()),
                                "sd": torch.from_numpy(c_np["sd"].copy()),
                                "basis": torch.from_numpy(c_np["basis"].copy()),
                            }
                    payload_m = {
                        "manifest_sha256": manifest_sha,
                        "model_key": mk,
                        "task": task,
                        "reference_layer_1based": ref_layer,
                        "direct_prompt_sha256": direct_prompt_sha,
                        "receiver_schedule_sha256": recv_sched_16,
                        "bundles": {
                            "linear": _serialize_direct_l12_bundle(lin_bundle, receiver_schedule_sha256=recv_sched_16),
                            "nonlinear": _serialize_direct_l12_bundle(nonlin_bundle, receiver_schedule_sha256=recv_sched_16),
                        },
                        "const_slots": const_slot_vec,
                        "quant_codecs": quant_codecs_pt,
                        "mapper_train_metas": mapper_train_metas,
                    }
                    torch.save(payload_m, mapper_path)
                    mappers_sha = _sha256_file(mapper_path)
                    sp_m = _checked_live_vram(snap["limit_bytes"], f"{mk}_{task}_dl12_mappers_and_codecs")
                    torch.save(
                        {
                            "ckpt_meta": mappers_ckpt_meta,
                            "mappers_sha256": mappers_sha,
                            "step_peak_reserved_bytes": sp_m,
                            "mapper_train_metas": mapper_train_metas,
                        },
                        mc_path,
                    )
                    loaded_step_peaks.append(sp_m)
            else:
                lin_bundle = _deserialize_direct_l12_bundle(saved_mappers["bundles"]["linear"], device="cpu")
                nonlin_bundle = _deserialize_direct_l12_bundle(saved_mappers["bundles"]["nonlinear"], device="cpu")
                const_slot_vec = saved_mappers["const_slots"].detach().cpu().contiguous().to(torch.bfloat16)
                quant_codecs = {
                    qn: {
                        "k_dim": int(qc["k_dim"]),
                        "n_slots": int(qc["n_slots"]),
                        "d_dim": int(qc["d_dim"]),
                        "mu": qc["mu"].detach().cpu().numpy() if hasattr(qc["mu"], "detach") else qc["mu"],
                        "sd": qc["sd"].detach().cpu().numpy() if hasattr(qc["sd"], "detach") else qc["sd"],
                        "basis": qc["basis"].detach().cpu().numpy() if hasattr(qc["basis"], "detach") else qc["basis"],
                    }
                    for qn, qc in saved_mappers["quant_codecs"].items()
                }
                mapper_train_metas = saved_mappers["mapper_train_metas"]
            if not _is_sha256_hex(mappers_sha):
                raise RuntimeError(f"Direct layer-12 mappers_sha256 must be a 64-hex SHA-256, got {mappers_sha!r}")
            # Bind the finalized mapper before any arm_*/unseen_* checkpoint is loaded or saved.
            ckpt_meta["mappers_sha256"] = mappers_sha

            # Pre-question fixed BF16 receiver input vectors (computed ONCE per image before any question/perm/label)
            pre_maps: dict[str, dict[str, Any]] = {}
            pre_maps[dspec["raw_arm"]], slot_vec_sha_by_arm[dspec["raw_arm"]] = _build_pre_question_direct_slot_map("raw", tgt_pool)
            pre_maps[dspec["rms_arm"]], slot_vec_sha_by_arm[dspec["rms_arm"]] = _build_pre_question_direct_slot_map("rms", tgt_pool, emb_rms=emb_rms)
            pre_maps[dspec["linear_arm"]], slot_vec_sha_by_arm[dspec["linear_arm"]] = _build_pre_question_direct_slot_map("linear", tgt_pool, mapper_bundle=lin_bundle, device=eff_device)
            pre_maps[dspec["nonlinear_arm"]], slot_vec_sha_by_arm[dspec["nonlinear_arm"]] = _build_pre_question_direct_slot_map("nonlinear", tgt_pool, mapper_bundle=nonlin_bundle, device=eff_device)
            pre_maps[dspec["full256_raw_arm"]], slot_vec_sha_by_arm[dspec["full256_raw_arm"]] = _build_pre_question_direct_slot_map("raw", tgt_full)
            zero_slot_vec = torch.zeros(16, d_dim, dtype=torch.bfloat16)
            pre_maps["zero_slots"] = {e["child_id"]: zero_slot_vec for e in target_entries}
            pre_maps["const_slots"] = {e["child_id"]: const_slot_vec for e in target_entries}

            alt_pre_maps: dict[str, dict[str, Any]] = {}
            if bri2_alt_entries:
                alt_pre_maps[dspec["raw_arm"]], _ = _build_pre_question_direct_slot_map("raw", alt_pool)
                alt_pre_maps[dspec["rms_arm"]], _ = _build_pre_question_direct_slot_map("rms", alt_pool, emb_rms=emb_rms)
                alt_pre_maps[dspec["linear_arm"]], _ = _build_pre_question_direct_slot_map("linear", alt_pool, mapper_bundle=lin_bundle, device=eff_device)
                alt_pre_maps[dspec["nonlinear_arm"]], _ = _build_pre_question_direct_slot_map("nonlinear", alt_pool, mapper_bundle=nonlin_bundle, device=eff_device)
                alt_pre_maps[dspec["full256_raw_arm"]], _ = _build_pre_question_direct_slot_map("raw", alt_full)

            # Apply train-only PCA+uint8 codecs inside isolation
            for k_dim in DIRECT_L12_QUANT_DIMS:
                for q_arch, base_arm in (("linear", dspec["linear_arm"]), ("nonlinear", dspec["nonlinear_arm"])):
                    q_name = f"quant_{k_dim}_{q_arch}"
                    codec = quant_codecs[q_name]
                    arr_ev = np.stack([pre_maps[base_arm][e["child_id"]].float().numpy() for e in target_entries], axis=0)
                    _, recon, pkts, q_m = apply_pca_quant_codec(arr_ev, codec)
                    if any(len(p) != EXPECTED_QUANT_PACKET_BYTES[k_dim] for p in pkts):
                        raise ValueError(f"Unexpected packet byte size for {q_name}")
                    quant_stats[q_name] = {
                        "k_dim": int(k_dim),
                        "packet_bytes": int(EXPECTED_QUANT_PACKET_BYTES[k_dim]),
                        "wire_bits": int(EXPECTED_QUANT_WIRE_BITS[k_dim]),
                        "recon_mse": float(q_m["recon_mse"]),
                        "mean_cosine": float(q_m["mean_cosine"]),
                    }
                    pre_maps[q_name] = {
                        e["child_id"]: torch.from_numpy(recon[idx]).contiguous().to(torch.bfloat16)
                        for idx, e in enumerate(target_entries)
                    }

            main_qpi = len(FEATURES) * len(eval_perms)
            u_feats = (DIRECT_L12_UNSEEN_QUESTION_FEATURE,)
            u_perms = (0, 1, 2, 3)

            def _eval_slot_arm_cached(
                arm_name: str,
                sig_m: Mapping[str, Any],
                n_slots_arm: int,
                bs_arm: int,
                *,
                precomputed_sha: Mapping[str, str] | None = None,
            ):
                a_sha = _direct_l12_arm_input_sha(
                    "main_slot", arm_name, n_slots=int(n_slots_arm), features=list(FEATURES),
                    perm_indices=list(eval_perms),
                    primary=_direct_l12_tensor_map_sha(sig_m, tgt_cids, precomputed=precomputed_sha),
                )
                recs, _ = _run_chunked_main_arm(
                    f"arm_{arm_name}", a_sha,
                    lambda sub: (
                        _eval_direct_slot_receiver_perms(
                            model, processor, sym_ids, slot_id, n_slots_arm, sub, sig_m,
                            features=FEATURES, perm_indices=eval_perms, batch_size=bs_arm, device=eff_device,
                        ),
                        None,
                    ),
                    queries_per_image=main_qpi, bs=bs_arm,
                )
                return recs

            for c_arm in dspec["continuous_arms"]:
                arm_records[c_arm] = _eval_slot_arm_cached(
                    c_arm, pre_maps[c_arm], 16, eval_bs, precomputed_sha=slot_vec_sha_by_arm[c_arm],
                )
            arm_records[dspec["full256_raw_arm"]] = _eval_slot_arm_cached(
                dspec["full256_raw_arm"], pre_maps[dspec["full256_raw_arm"]], valid_n_slots, full256_bs,
                precomputed_sha=slot_vec_sha_by_arm[dspec["full256_raw_arm"]],
            )
            for short_k, swap_arm in dspec["swapped_arms"].items():
                base_arm = dspec[f"{short_k}_arm"]
                sw_map = {cid: pre_maps[base_arm][donors[cid]] for cid in donors}
                sw_sha = {cid: slot_vec_sha_by_arm[base_arm][donors[cid]] for cid in donors}
                arm_records[swap_arm] = _eval_slot_arm_cached(swap_arm, sw_map, 16, eval_bs, precomputed_sha=sw_sha)
            arm_records["zero_slots"] = _eval_slot_arm_cached("zero_slots", pre_maps["zero_slots"], 16, eval_bs)
            arm_records["const_slots"] = _eval_slot_arm_cached("const_slots", pre_maps["const_slots"], 16, eval_bs)
            for q_arm in dspec["quant_arms"]:
                arm_records[q_arm] = _eval_slot_arm_cached(q_arm, pre_maps[q_arm], 16, eval_bs)

            if split_mode == "v5_eval":
                for u_arm in (*dspec["unseen_slot_arms"], "zero_slots", "const_slots"):
                    n_sl = valid_n_slots if u_arm == dspec["full256_raw_arm"] else 16
                    bs_u = full256_bs if u_arm == dspec["full256_raw_arm"] else eval_bs
                    alt_u_map: dict[str, Any] | None = None
                    if pair_specs:
                        if u_arm in dspec["unseen_slot_arms"]:
                            alt_u_map = alt_pre_maps[u_arm]
                        else:
                            ctrl_vec = zero_slot_vec if u_arm == "zero_slots" else const_slot_vec
                            alt_u_map = {ae["child_id"]: ctrl_vec for ae in bri2_alt_entries}
                    u_sha = _direct_l12_arm_input_sha(
                        "unseen_slot", u_arm, n_slots=int(n_sl), features=list(u_feats), perm_indices=list(u_perms),
                        primary=_direct_l12_tensor_map_sha(pre_maps[u_arm], tgt_cids, precomputed=slot_vec_sha_by_arm.get(u_arm)),
                        alt=(_direct_l12_tensor_map_sha(alt_u_map, alt_cids) if alt_u_map is not None else None),
                        pair_specs=pair_specs_json,
                    )
                    ck_u = _load_ckpt(f"unseen_{u_arm}", arm_input_sha=u_sha)
                    if ck_u is not None:
                        unseen_primary_recs[u_arm] = ck_u["primary"]
                        if pair_specs and ck_u.get("pairs") is not None:
                            unseen_pair_recs[u_arm] = ck_u["pairs"]
                        continue
                    p_recs = _eval_direct_slot_receiver_perms(
                        model, processor, sym_ids, slot_id, n_sl, target_entries, pre_maps[u_arm],
                        features=u_feats, perm_indices=u_perms, batch_size=bs_u, device=eff_device,
                    )
                    pairs_payload = None
                    if u_arm in dspec["unseen_slot_arms"] and pair_specs:
                        a_recs = _eval_direct_slot_receiver_perms(
                            model, processor, sym_ids, slot_id, n_sl, bri2_alt_entries, alt_pre_maps[u_arm],
                            features=u_feats, perm_indices=u_perms, batch_size=bs_u, device=eff_device,
                        )
                        p_swap_sig = {p_cid: alt_pre_maps[u_arm][a_cid] for p_cid, a_cid in pair_specs}
                        a_swap_sig = {a_cid: pre_maps[u_arm][p_cid] for p_cid, a_cid in pair_specs}
                        ps_recs = _eval_direct_slot_receiver_perms(
                            model, processor, sym_ids, slot_id, n_sl, primary_pair_entries, p_swap_sig,
                            features=u_feats, perm_indices=u_perms, batch_size=bs_u, device=eff_device,
                        )
                        as_recs = _eval_direct_slot_receiver_perms(
                            model, processor, sym_ids, slot_id, n_sl, bri2_alt_entries, a_swap_sig,
                            features=u_feats, perm_indices=u_perms, batch_size=bs_u, device=eff_device,
                        )
                        pairs_payload = {"alt": a_recs, "primary_swapped": ps_recs, "alt_swapped": as_recs}
                        unseen_pair_recs[u_arm] = pairs_payload
                    elif u_arm in ("zero_slots", "const_slots") and pair_specs:
                        a_recs = _eval_direct_slot_receiver_perms(
                            model, processor, sym_ids, slot_id, 16, bri2_alt_entries, alt_u_map,
                            features=u_feats, perm_indices=u_perms, batch_size=eval_bs, device=eff_device,
                        )
                        pairs_payload = {"alt": a_recs}
                        unseen_pair_recs[u_arm] = pairs_payload
                    unseen_primary_recs[u_arm] = p_recs
                    _save_ckpt(f"unseen_{u_arm}", {"primary": p_recs, "pairs": pairs_payload}, arm_input_sha=u_sha)

            # Text & direct-image arms (also inside direct-slot isolation: legacy pred16/ridge/table helpers are blocked)
            none_pfx = {cid: "" for cid in tgt_cids}
            none_sha = _direct_l12_arm_input_sha(
                "main_text", "none_text", features=list(FEATURES), perm_indices=list(eval_perms),
                primary=_direct_l12_text_map_sha(none_pfx, tgt_cids),
            )
            arm_records["none_text"], _ = _run_chunked_main_arm(
                "arm_none_text", none_sha,
                lambda sub: (
                    _eval_direct_text_prompts_perms(
                        model, processor, sym_ids, sub, none_pfx,
                        features=FEATURES, perm_indices=eval_perms, batch_size=eval_bs, device=eff_device,
                    )[0],
                    None,
                ),
                queries_per_image=main_qpi, bs=eval_bs,
            )

            di_sha = _direct_l12_arm_input_sha(
                "main_image", "direct_image", features=list(FEATURES), perm_indices=list(eval_perms),
                primary=_direct_l12_image_map_sha(target_entries),
            )
            arm_records["direct_image"], _ = _run_chunked_main_arm(
                "arm_direct_image", di_sha,
                lambda sub: (
                    _eval_direct_image_perms(
                        model, processor, sym_ids, sub, img_dir,
                        features=FEATURES, perm_indices=eval_perms, device=eff_device,
                    ),
                    None,
                ),
                queries_per_image=main_qpi, bs=None,
            )

            for ja_arm in (*DIRECT_L12_JA_ARMS, *DIRECT_L12_BYTE_BUDGET_JA_ARMS):
                pfx_map = {
                    e["child_id"]: f"{JA_SENDER_HEADER}{ja_msgs_by_arm[ja_arm][e['child_id']]['text']}\n"
                    for e in target_entries
                }
                ja_sha = _direct_l12_arm_input_sha(
                    "main_text", ja_arm, features=list(FEATURES), perm_indices=list(eval_perms),
                    primary=_direct_l12_text_map_sha(pfx_map, tgt_cids),
                )
                recs_j, lens_j = _run_chunked_main_arm(
                    f"arm_{ja_arm}", ja_sha,
                    lambda sub, _pfx=pfx_map: _eval_direct_text_prompts_perms(
                        model, processor, sym_ids, sub, _pfx,
                        features=FEATURES, perm_indices=eval_perms, batch_size=eval_bs, device=eff_device,
                    ),
                    queries_per_image=main_qpi, bs=eval_bs,
                )
                arm_records[ja_arm] = recs_j
                ja_prompt_lens[ja_arm] = list(lens_j or [])

            if split_mode == "v5_eval":
                alt_none_pfx = {cid: "" for cid in alt_cids}
                un_sha = _direct_l12_arm_input_sha(
                    "unseen_text", "none_text", features=list(u_feats), perm_indices=list(u_perms),
                    primary=_direct_l12_text_map_sha(none_pfx, tgt_cids),
                    alt=(_direct_l12_text_map_sha(alt_none_pfx, alt_cids) if pair_specs else None),
                    pair_specs=pair_specs_json,
                )
                ck_un = _load_ckpt("unseen_none_text", arm_input_sha=un_sha)
                if ck_un is not None:
                    unseen_primary_recs["none_text"] = ck_un["primary"]
                    if pair_specs and ck_un.get("pairs") is not None:
                        unseen_pair_recs["none_text"] = ck_un["pairs"]
                else:
                    p_un, _ = _eval_direct_text_prompts_perms(
                        model, processor, sym_ids, target_entries, none_pfx,
                        features=u_feats, perm_indices=u_perms, batch_size=eval_bs, device=eff_device,
                    )
                    a_un = None
                    if pair_specs:
                        a_un_recs, _ = _eval_direct_text_prompts_perms(
                            model, processor, sym_ids, bri2_alt_entries, alt_none_pfx,
                            features=u_feats, perm_indices=u_perms, batch_size=eval_bs, device=eff_device,
                        )
                        a_un = {"alt": a_un_recs}
                        unseen_pair_recs["none_text"] = a_un
                    unseen_primary_recs["none_text"] = p_un
                    _save_ckpt("unseen_none_text", {"primary": p_un, "pairs": a_un}, arm_input_sha=un_sha)

                udi_sha = _direct_l12_arm_input_sha(
                    "unseen_image", "direct_image", features=list(u_feats), perm_indices=list(u_perms),
                    primary=_direct_l12_image_map_sha(target_entries),
                    alt=(_direct_l12_image_map_sha(bri2_alt_entries) if pair_specs else None),
                    pair_specs=pair_specs_json,
                )
                ck_udi = _load_ckpt("unseen_direct_image", arm_input_sha=udi_sha)
                if ck_udi is not None:
                    unseen_primary_recs["direct_image"] = ck_udi["primary"]
                    if pair_specs:
                        unseen_pair_recs["direct_image"] = ck_udi["pairs"]
                else:
                    p_udi = _eval_direct_image_perms(
                        model, processor, sym_ids, target_entries, img_dir,
                        features=u_feats, perm_indices=u_perms, device=eff_device,
                    )
                    a_udi = (
                        {"alt": _eval_direct_image_perms(
                            model, processor, sym_ids, bri2_alt_entries, img_dir,
                            features=u_feats, perm_indices=u_perms, device=eff_device,
                        )}
                        if pair_specs else None
                    )
                    unseen_primary_recs["direct_image"] = p_udi
                    if a_udi is not None:
                        unseen_pair_recs["direct_image"] = a_udi
                    _save_ckpt("unseen_direct_image", {"primary": p_udi, "pairs": a_udi}, arm_input_sha=udi_sha)

                for ja_arm in DIRECT_L12_JA_ARMS:
                    p_pfx = {e["child_id"]: f"{JA_SENDER_HEADER}{ja_msgs_by_arm[ja_arm][e['child_id']]['text']}\n" for e in target_entries}
                    a_pfx = (
                        {ae["child_id"]: f"{JA_SENDER_HEADER}{alt_ja_msgs_by_arm[ja_arm][ae['child_id']]['text']}\n" for ae in bri2_alt_entries}
                        if pair_specs else {}
                    )
                    uj_sha = _direct_l12_arm_input_sha(
                        "unseen_text", ja_arm, features=list(u_feats), perm_indices=list(u_perms),
                        primary=_direct_l12_text_map_sha(p_pfx, tgt_cids),
                        alt=(_direct_l12_text_map_sha(a_pfx, alt_cids) if pair_specs else None),
                        pair_specs=pair_specs_json,
                    )
                    ck_uj = _load_ckpt(f"unseen_{ja_arm}", arm_input_sha=uj_sha)
                    if ck_uj is not None:
                        unseen_primary_recs[ja_arm] = ck_uj["primary"]
                        if pair_specs:
                            unseen_pair_recs[ja_arm] = ck_uj["pairs"]
                        continue
                    p_uj, _ = _eval_direct_text_prompts_perms(
                        model, processor, sym_ids, target_entries, p_pfx,
                        features=u_feats, perm_indices=u_perms, batch_size=eval_bs, device=eff_device,
                    )
                    pairs_payload = None
                    if pair_specs:
                        a_uj, _ = _eval_direct_text_prompts_perms(
                            model, processor, sym_ids, bri2_alt_entries, a_pfx,
                            features=u_feats, perm_indices=u_perms, batch_size=eval_bs, device=eff_device,
                        )
                        ps_pfx = {p_cid: a_pfx[a_cid] for p_cid, a_cid in pair_specs}
                        as_pfx = {a_cid: p_pfx[p_cid] for p_cid, a_cid in pair_specs}
                        ps_uj, _ = _eval_direct_text_prompts_perms(
                            model, processor, sym_ids, primary_pair_entries, ps_pfx,
                            features=u_feats, perm_indices=u_perms, batch_size=eval_bs, device=eff_device,
                        )
                        as_uj, _ = _eval_direct_text_prompts_perms(
                            model, processor, sym_ids, bri2_alt_entries, as_pfx,
                            features=u_feats, perm_indices=u_perms, batch_size=eval_bs, device=eff_device,
                        )
                        pairs_payload = {"alt": a_uj, "primary_swapped": ps_uj, "alt_swapped": as_uj}
                        unseen_pair_recs[ja_arm] = pairs_payload
                    unseen_primary_recs[ja_arm] = p_uj
                    _save_ckpt(f"unseen_{ja_arm}", {"primary": p_uj, "pairs": pairs_payload}, arm_input_sha=uj_sha)

        live_end = _checked_live_vram(snap["limit_bytes"], f"{mk}_{task}_dl12_{split_mode}_final")
        peak_vram = max([live_end, *loaded_step_peaks])
        if snap["limit_bytes"] is not None and peak_vram > snap["limit_bytes"]:
            raise RuntimeError(f"Aggregated peak VRAM ({peak_vram} B) exceeded limit ({snap['limit_bytes']} B)")
    finally:
        del model, processor
        gc.collect()
        torch.cuda.empty_cache()

    all_arms_sorted = (*dspec["detail_arms_direct"], *dspec["detail_arms_ja"])
    arm_summaries = {
        an: _summarize_direct_l12_arm_records(arm_records[an], entries_by_id, has_unused20=has_unused20)
        for an in all_arms_sorted
    }
    parent_by_arm = {an: _parent_scores_from_records(arm_records[an]) for an in all_arms_sorted}
    pids = sorted({e["parent_id"] for e in target_entries})
    parent_entry = {e["parent_id"]: e for e in target_entries}
    strata = [str(parent_entry[p]["stratum"]) for p in pids]

    if split_mode == "dev":
        primary_ja_dev = _select_primary_ja_arm({an: arm_summaries[an] for an in DIRECT_L12_JA_ARMS})
        power = compute_direct_l12_power_analysis(
            parent_by_arm, pids, strata,
            primary_ja=primary_ja_dev,
            nonlinear_arm=dspec["nonlinear_arm"],
            swapped_arm=dspec["swapped_arms"]["nonlinear"],
        )
        dev_doc = {
            "protocol": DIRECT_L12_DEV_SELECTION_PROTOCOL,
            "schema_version": DIRECT_L12_SCHEMA_VERSION,
            "gate_verdict_allowed": False,
            "exp_id": args.exp_id,
            "model_key": mk,
            "task": task,
            "manifest_sha256": manifest_sha,
            "reference_layer_1based": ref_layer,
            "full256_signal_key": full_sig_key,
            "pooled16_signal_key": pool_sig_key,
            "direct_prompt_sha256": direct_prompt_sha,
            "receiver_schedule_sha256": recv_sched_16,
            "receiver_schedule_256_sha256": recv_sched_256,
            "mappers_sha256": mappers_sha,
            "primary_fixed_arm": dspec["nonlinear_arm"],
            "primary_ja": primary_ja_dev,
            "ja_arm_summaries_dev": {an: arm_summaries[an] for an in DIRECT_L12_JA_ARMS},
            "arm_summaries_dev": {an: arm_summaries[an] for an in dspec["all_main_arms"]},
            "byte_budget_summaries_dev": {
                an: arm_summaries[an] for an in (*DIRECT_L12_BYTE_BUDGET_JA_ARMS, *DIRECT_L12_QUANT_ARMS)
            },
            "quant_stats": quant_stats,
            "mapper_train_metas": mapper_train_metas,
            "power_analysis": power,
            "eval_batch_size": eval_bs,
            "gen_batch_size": gen_bs,
            "mapper_micro_batch": mapper_mb,
            "full256_batch_size": full256_bs,
            "peak_reserved_bytes": peak_vram,
            "limit_bytes": snap["limit_bytes"],
        }
        _write_json_lf(out_dir / "dev_direct_layer12_selection.json", dev_doc)
        return dev_doc

    # v5_eval outputs
    msg_stats_by_arm: dict[str, dict[str, Any]] = {}
    winner_audits_by_arm: dict[str, dict[str, Any]] = {}
    for ja_arm in (*DIRECT_L12_JA_ARMS, *DIRECT_L12_BYTE_BUDGET_JA_ARMS):
        msg_stats_by_arm[ja_arm] = _summarize_message_map(ja_msgs_by_arm[ja_arm], ja_prompt_lens[ja_arm])
        winner_audits_by_arm[ja_arm] = summarize_winner_recovery_with_receiver(
            target_entries, ja_msgs_by_arm[ja_arm], arm_records[ja_arm],
        )
    msg_doc = {
        "protocol": DIRECT_L12_MESSAGE_STATS_PROTOCOL,
        "schema_version": DIRECT_L12_SCHEMA_VERSION,
        "gate_verdict_allowed": False,
        "exp_id": args.exp_id,
        "model_key": mk,
        "task": task,
        "ja_scorer_version": JA_SCORER_VERSION,
        "direct_prompt_sha256": direct_prompt_sha,
        "primary_ja": primary_ja,
        "message_stats": msg_stats_by_arm,
        "winner_recovery_audits": winner_audits_by_arm,
    }
    msg_name = "message_stats.json"
    msg_sha = _write_json_lf(out_dir / msg_name, msg_doc)

    # Compact detail JSONs split into direct/control and JA/byte-budget files
    def _build_detail_rows(arm_list: Sequence[str], *, include_slot_sha: bool) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
        rec_idx = {an: {(r["child_id"], r["feature"]): r for r in arm_records[an]} for an in arm_list}
        imgs_out: list[dict[str, Any]] = []
        for e in target_entries:
            cid = e["child_id"]
            arms_obj = {
                an: {
                    feat: {"l": rec_idx[an][cid, feat]["perm_logits"], "v": rec_idx[an][cid, feat]["valid_bits"]}
                    for feat in FEATURES
                }
                for an in arm_list
            }
            item: dict[str, Any] = {
                "child_id": cid,
                "parent_id": e["parent_id"],
                "stratum": e["stratum"],
                "tier": e.get("tier"),
                "winner_regime": e.get("winner_regime"),
                "arms": arms_obj,
            }
            if include_slot_sha:
                item["donor_child_id"] = donors[cid]
                item["slot_vec_sha256"] = {a: slot_vec_sha_by_arm[a][cid] for a in (*dspec["continuous_arms"], dspec["full256_raw_arm"])}
            imgs_out.append(item)
        u_arms = [a for a in arm_list if a in unseen_primary_recs]
        u_pri_idx = {a: {r["child_id"]: r for r in unseen_primary_recs[a]} for a in u_arms}
        u_pri_out = [
            {
                "child_id": e["child_id"],
                "gold": _resolve_brightness_second_quadrant(e),
                "arms": {a: {"l": u_pri_idx[a][e["child_id"]]["perm_logits"], "v": u_pri_idx[a][e["child_id"]]["valid_bits"]} for a in u_arms},
            }
            for e in target_entries
        ]
        u_pair_out: list[dict[str, Any]] = []
        if pair_specs:
            up_arms = [a for a in u_arms if a in unseen_pair_recs]
            up_idx = {
                a: {
                    "alt": {r["child_id"]: r for r in unseen_pair_recs[a]["alt"]},
                    "ps": {r["child_id"]: r for r in unseen_pair_recs[a]["primary_swapped"]} if "primary_swapped" in unseen_pair_recs[a] else None,
                    "as": {r["child_id"]: r for r in unseen_pair_recs[a]["alt_swapped"]} if "alt_swapped" in unseen_pair_recs[a] else None,
                }
                for a in up_arms
            }
            for p_cid, a_cid in pair_specs:
                a_obj: dict[str, Any] = {}
                for a in up_arms:
                    ent_a: dict[str, Any] = {
                        "p_n": {"l": u_pri_idx[a][p_cid]["perm_logits"], "v": u_pri_idx[a][p_cid]["valid_bits"]},
                        "a_n": {"l": up_idx[a]["alt"][a_cid]["perm_logits"], "v": up_idx[a]["alt"][a_cid]["valid_bits"]},
                    }
                    if up_idx[a]["ps"] is not None:
                        ent_a["p_s"] = {"l": up_idx[a]["ps"][p_cid]["perm_logits"], "v": up_idx[a]["ps"][p_cid]["valid_bits"]}
                        ent_a["a_s"] = {"l": up_idx[a]["as"][a_cid]["perm_logits"], "v": up_idx[a]["as"][a_cid]["valid_bits"]}
                    a_obj[a] = ent_a
                u_pair_out.append({
                    "primary_child_id": p_cid,
                    "alt_child_id": a_cid,
                    "primary_gold": _resolve_brightness_second_quadrant(entries_by_id[p_cid]),
                    "alt_gold": _resolve_brightness_second_quadrant(entries_by_id[a_cid]),
                    "arms": a_obj,
                })
        return imgs_out, u_pri_out, u_pair_out

    d_imgs, d_up, d_upair = _build_detail_rows(dspec["detail_arms_direct"], include_slot_sha=True)
    j_imgs, j_up, j_upair = _build_detail_rows(dspec["detail_arms_ja"], include_slot_sha=False)
    det_name = "direct_layer12_eval_details.json"
    ja_det_name = "direct_layer12_ja_eval_details.json"
    det_sha = _write_direct_l12_details_json_lf(
        out_dir / det_name,
        {
            "protocol": DIRECT_L12_DETAILS_PROTOCOL,
            "schema_version": DIRECT_L12_SCHEMA_VERSION,
            "gate_verdict_allowed": False,
            "exp_id": args.exp_id,
            "model_key": mk,
            "task": task,
            "reference_layer_1based": ref_layer,
            "direct_prompt_sha256": direct_prompt_sha,
            "derangement_seed": der_seed,
            "derangement_map_sha256": der_map_sha,
            "all_24_perms": [list(p) for p in ALL_24_PERMS],
        },
        d_imgs, unseen_bri2_primary=d_up, unseen_bri2_pairs=d_upair,
    )
    ja_det_sha = _write_direct_l12_details_json_lf(
        out_dir / ja_det_name,
        {
            "protocol": DIRECT_L12_JA_DETAILS_PROTOCOL,
            "schema_version": DIRECT_L12_SCHEMA_VERSION,
            "gate_verdict_allowed": False,
            "exp_id": args.exp_id,
            "model_key": mk,
            "task": task,
            "reference_layer_1based": ref_layer,
            "direct_prompt_sha256": direct_prompt_sha,
            "derangement_seed": der_seed,
            "derangement_map_sha256": der_map_sha,
            "all_24_perms": [list(p) for p in ALL_24_PERMS],
        },
        j_imgs, unseen_bri2_primary=j_up, unseen_bri2_pairs=j_upair,
    )

    csv_fields = ["parent_id", "stratum", "tier", "winner_regime", "donor_parent_id", *all_arms_sorted]
    csv_rows = []
    for e in target_entries:
        pid = e["parent_id"]
        d_pid = entries_by_id[donors[e["child_id"]]]["parent_id"]
        r: dict[str, Any] = {
            "parent_id": pid,
            "stratum": e["stratum"],
            "tier": e.get("tier") or "",
            "winner_regime": e.get("winner_regime") or "",
            "donor_parent_id": d_pid,
        }
        for an in all_arms_sorted:
            r[an] = f"{parent_by_arm[an][pid]['mean_score']:.12f}"
        csv_rows.append(r)
    csv_name = "eval_parents.csv"
    csv_sha = _write_csv_lf(out_dir / csv_name, csv_fields, csv_rows)

    primary_pairs = {
        "nonlinear_minus_none": (dspec["nonlinear_arm"], "none_text"),
        "nonlinear_minus_swapped": (dspec["nonlinear_arm"], dspec["swapped_arms"]["nonlinear"]),
        "nonlinear_minus_primary_ja": (dspec["nonlinear_arm"], primary_ja),
    }
    p_diffs = {
        dk: [parent_by_arm[a][p]["mean_score"] - parent_by_arm[b][p]["mean_score"] for p in pids]
        for dk, (a, b) in primary_pairs.items()
    }
    boot = stratified_paired_bootstrap_bonferroni(
        p_diffs, strata, primary_keys=tuple(primary_pairs.keys()),
        draws=DIRECT_L12_BOOTSTRAP_DRAWS, seed=DIRECT_L12_BOOTSTRAP_SEED, m_bonferroni=DIRECT_L12_BONFERRONI_M,
    )
    ex_eval_doc, _ = _read_json_no_cr(out_dir / "extract_summary_v5_eval.json", label="extract_summary_v5_eval.json")
    ex_fd_used_post, ex_fd_hist_post = _inspect_force_diagnostic_state(
        ex_eval_doc, "extract_summary_v5_eval.json", reject=not force_diag,
    )
    ex_fd_used = bool(ex_fd_used_pre or ex_fd_used_post)
    ex_fd_hist = _merge_force_diagnostic_history(ex_fd_hist_pre, ex_fd_hist_post)
    # Any --force-diagnostic invocation or inherited override history taints the run: it is never adopted
    # and never claims support, even when dev start conditions passed.
    is_fd_tainted = bool(is_eval_fd_tainted or force_diag or ex_fd_used or ex_fd_hist)
    eff_adopted = bool(start_ok and not is_fd_tainted)
    support_flags = compute_direct_l12_support_flags(boot, allow_support=eff_adopted)

    exploratory_pairs = {
        "nonlinear_minus_raw": (dspec["nonlinear_arm"], dspec["raw_arm"]),
        "nonlinear_minus_rms": (dspec["nonlinear_arm"], dspec["rms_arm"]),
        "nonlinear_minus_linear": (dspec["nonlinear_arm"], dspec["linear_arm"]),
        "nonlinear_minus_full256_raw": (dspec["nonlinear_arm"], dspec["full256_raw_arm"]),
        "nonlinear_minus_zero_slots": (dspec["nonlinear_arm"], "zero_slots"),
        "nonlinear_minus_const_slots": (dspec["nonlinear_arm"], "const_slots"),
        "raw_minus_none": (dspec["raw_arm"], "none_text"),
        "rms_minus_none": (dspec["rms_arm"], "none_text"),
        "linear_minus_none": (dspec["linear_arm"], "none_text"),
        "full256_raw_minus_none": (dspec["full256_raw_arm"], "none_text"),
    }
    exp_boot = stratified_paired_bootstrap_bonferroni(
        {dk: [parent_by_arm[a][p]["mean_score"] - parent_by_arm[b][p]["mean_score"] for p in pids] for dk, (a, b) in exploratory_pairs.items()},
        strata, draws=DIRECT_L12_BOOTSTRAP_DRAWS, seed=DIRECT_L12_BOOTSTRAP_SEED, m_bonferroni=1,
    )

    byte_budget_diffs = {
        "quant_32_linear_minus_free_520": ("quant_32_linear", "free_ja_bytes_520"),
        "quant_32_nonlinear_minus_free_520": ("quant_32_nonlinear", "free_ja_bytes_520"),
        "quant_32_linear_minus_structured_520": ("quant_32_linear", "structured_ja_bytes_520"),
        "quant_32_nonlinear_minus_structured_520": ("quant_32_nonlinear", "structured_ja_bytes_520"),
        "quant_128_linear_minus_free_2056": ("quant_128_linear", "free_ja_bytes_2056"),
        "quant_128_nonlinear_minus_free_2056": ("quant_128_nonlinear", "free_ja_bytes_2056"),
        "quant_128_linear_minus_structured_2056": ("quant_128_linear", "structured_ja_bytes_2056"),
        "quant_128_nonlinear_minus_structured_2056": ("quant_128_nonlinear", "structured_ja_bytes_2056"),
    }
    bb_boot = stratified_paired_bootstrap_bonferroni(
        {dk: [parent_by_arm[a][p]["mean_score"] - parent_by_arm[b][p]["mean_score"] for p in pids] for dk, (a, b) in byte_budget_diffs.items()},
        strata, draws=DIRECT_L12_BOOTSTRAP_DRAWS, seed=DIRECT_L12_BOOTSTRAP_SEED, m_bonferroni=1,
    )

    unseen_primary_summary = {
        an: {
            "images": len(recs),
            "cyclic4_accuracy": sum(float(r["score"]) for r in recs) / len(recs),
            "cyclic4_strict_all4_accuracy": sum(float(r["strict_all4"]) for r in recs) / len(recs),
            "full_vocab_top1_is_valid_rate": sum(bool(r["full_vocab_top1_is_valid"]) for r in recs) / len(recs),
        }
        for an, recs in unseen_primary_recs.items()
    }
    unseen_pair_summary: dict[str, Any] = {}
    for an in unseen_pair_recs:
        pd = unseen_pair_recs[an]
        unseen_pair_summary[an] = _summarize_direct_l12_bri2_pairs(
            unseen_primary_recs[an], pd["alt"], pair_specs,
            primary_swap_recs=pd.get("primary_swapped"), alt_swap_recs=pd.get("alt_swapped"),
        )
    unseen_pair_boot = None
    if pair_specs and dspec["nonlinear_arm"] in unseen_pair_recs:
        nl_p_by = {r["child_id"]: r for r in unseen_primary_recs[dspec["nonlinear_arm"]]}
        nl_a_by = {r["child_id"]: r for r in unseen_pair_recs[dspec["nonlinear_arm"]]["alt"]}
        nl_ps_by = {r["child_id"]: r for r in unseen_pair_recs[dspec["nonlinear_arm"]]["primary_swapped"]}
        nl_as_by = {r["child_id"]: r for r in unseen_pair_recs[dspec["nonlinear_arm"]]["alt_swapped"]}
        pair_strata = [str(entries_by_id[p]["stratum"]) for p, _ in pair_specs]
        unseen_pair_boot = stratified_paired_bootstrap_bonferroni(
            {
                "nonlinear_pair_strict_minus_within_pair_swapped": [
                    (1.0 if (nl_p_by[p]["strict_all4"] == 1.0 and nl_a_by[a]["strict_all4"] == 1.0) else 0.0)
                    - (1.0 if (nl_ps_by[p]["strict_all4"] == 1.0 and nl_as_by[a]["strict_all4"] == 1.0) else 0.0)
                    for p, a in pair_specs
                ],
                "nonlinear_pair_prod_minus_within_pair_swapped": [
                    (float(nl_p_by[p]["score"]) * float(nl_a_by[a]["score"]))
                    - (float(nl_ps_by[p]["score"]) * float(nl_as_by[a]["score"]))
                    for p, a in pair_specs
                ],
            },
            pair_strata, draws=DIRECT_L12_BOOTSTRAP_DRAWS, seed=DIRECT_L12_BOOTSTRAP_SEED, m_bonferroni=1,
        )

    summary = {
        "schema_version": DIRECT_L12_SCHEMA_VERSION,
        "gate_verdict_allowed": False,
        "exp_id": args.exp_id,
        "model_key": mk,
        "model_sha256": snap["sha256"],
        "repo": spec["repo"],
        "revision": spec["revision"],
        "task": task,
        "reference_layer_1based": ref_layer,
        "full256_signal_key": full_sig_key,
        "pooled16_signal_key": pool_sig_key,
        "direct_sender_prompt": DIRECT_L12_SENDER_PROMPT,
        "direct_prompt_sha256": direct_prompt_sha,
        "primary_fixed_arm": dspec["nonlinear_arm"],
        "primary_ja": primary_ja,
        "independent_parents": len(pids),
        "bri2_alt_pair_count": len(pair_specs),
        "receiver_schedule_sha256": recv_sched_16,
        "receiver_schedule_256_sha256": recv_sched_256,
        "adoption_status": "adopted" if eff_adopted else "diagnostic_non_adopted",
        "start_conditions_met": bool(start_ok),
        "force_diagnostic_used": bool(force_diag or ex_fd_used),
        "force_diagnostic_history": ex_fd_hist,
        "m_bonferroni": DIRECT_L12_BONFERRONI_M,
        "bonferroni_m": DIRECT_L12_BONFERRONI_M,
        "derangement_seed": der_seed,
        "derangement_map_sha256": der_map_sha,
        "manifest_sha256": manifest_sha,
        "prereg_path": prereg_posix,
        "prereg_sha256": prereg_sha,
        "dev_start_check_sha256": start_check_sha,
        "dev_selection_file": "dev_direct_layer12_selection.json",
        "dev_selection_sha256": dev_sel_sha,
        "mappers_sha256": mappers_sha,
        "message_stats_file": msg_name,
        "message_stats_sha256": msg_sha,
        "parents_csv": csv_name,
        "parents_csv_sha256": csv_sha,
        "details_file": det_name,
        "details_sha256": det_sha,
        "ja_details_file": ja_det_name,
        "ja_details_sha256": ja_det_sha,
        "arms": {an: arm_summaries[an] for an in dspec["all_main_arms"]},
        "byte_budget_arms": {an: arm_summaries[an] for an in (*DIRECT_L12_BYTE_BUDGET_JA_ARMS, *DIRECT_L12_QUANT_ARMS)},
        "byte_budget_bootstrap": bb_boot,
        "quant_stats": quant_stats,
        "mapper_train_metas": mapper_train_metas,
        "bootstrap": boot,
        "exploratory_bootstrap": exp_boot,
        "support_flags": support_flags,
        "unseen_bri2": {
            "question_ja": DIRECT_L12_UNSEEN_QUESTION_JA,
            "primary_count": len(target_entries),
            "pair_count": len(pair_specs),
            "counts_as_independent_parent": False,
            "primary_endpoint": DIRECT_L12_UNSEEN_PRIMARY_ENDPOINT,
            "primary_512_role": DIRECT_L12_UNSEEN_PRIMARY_512_ROLE,
            "primary_512_shortcut_baselines": compute_unseen_bri2_shortcut_baselines(target_entries),
            "primary_summaries": unseen_primary_summary,
            "pair_summaries": unseen_pair_summary,
            "nonlinear_vs_within_pair_swapped_bootstrap": unseen_pair_boot,
        },
        "eval_batch_size": eval_bs,
        "gen_batch_size": gen_bs,
        "mapper_micro_batch": mapper_mb,
        "full256_batch_size": full256_bs,
        "env_sig": esig,
        "total_vram_bytes": snap["total_vram_bytes"],
        "peak_reserved_bytes": peak_vram,
        "max_step_peak_reserved_bytes": peak_vram,
        "limit_bytes": snap["limit_bytes"],
    }
    _write_json_lf(out_dir / "summary.json", summary)
    return summary


def verify_direct_layer12_summary(
    summary_path: Path,
    *,
    manifest_path: Path | None = None,
    models_json_path: Path | None = None,
) -> dict[str, Any]:
    """CPU-only verification: recompute scores, parent means, shortcut baselines and all bootstrap CIs
    from the saved 24-perm / 4-shift logits without re-running any VLM inference."""
    meta, _ = _read_json_no_cr(summary_path, label=str(summary_path))
    if meta.get("schema_version") != DIRECT_L12_SCHEMA_VERSION or meta.get("gate_verdict_allowed") is not False:
        raise ValueError(f"Expected {DIRECT_L12_SCHEMA_VERSION} summary with gate_verdict_allowed=false")
    if meta.get("m_bonferroni") != DIRECT_L12_BONFERRONI_M:
        raise ValueError(f"Invalid m_bonferroni: {meta.get('m_bonferroni')!r}")
    if meta.get("bonferroni_m") != DIRECT_L12_BONFERRONI_M:
        raise ValueError(f"Invalid bonferroni_m: {meta.get('bonferroni_m')!r}")
    der_seed = meta.get("derangement_seed")
    if type(der_seed) is not int:
        raise ValueError(f"Invalid derangement_seed: {der_seed!r}")
    direct_prompt_sha = _sha256_bytes(DIRECT_L12_SENDER_PROMPT.encode("utf-8"))
    _validate_direct_l12_sender_prompt(DIRECT_L12_SENDER_PROMPT)
    if meta.get("direct_sender_prompt") != DIRECT_L12_SENDER_PROMPT:
        raise ValueError(f"direct_sender_prompt mismatch: {meta.get('direct_sender_prompt')!r}")
    if meta.get("direct_prompt_sha256") != direct_prompt_sha:
        raise ValueError("direct_prompt_sha256 mismatch")

    total_v = meta.get("total_vram_bytes")
    peak_v = meta.get("peak_reserved_bytes")
    limit_v = meta.get("limit_bytes")
    if type(peak_v) is not int or type(limit_v) is not int or not (0 < peak_v <= limit_v):
        raise ValueError("Invalid peak_reserved_bytes or limit_bytes")
    if total_v is not None and (type(total_v) is not int or limit_v != (total_v * 85 // 100)):
        raise ValueError("limit_bytes does not equal total_vram_bytes * 85 // 100")

    catalog = load_models_catalog(models_json_path)
    mk = meta.get("model_key")
    if mk not in catalog or meta.get("model_sha256") != catalog[mk]["sha256"]:
        raise ValueError("model_sha256 mismatch against models_colab.json")
    dspec = _direct_layer_arm_spec_for_spec(catalog[mk], mk)
    for k, exp_v in (
        ("reference_layer_1based", dspec["reference_layer_1based"]),
        ("full256_signal_key", dspec["full256_signal_key"]),
        ("pooled16_signal_key", dspec["pooled16_signal_key"]),
        ("primary_fixed_arm", dspec["nonlinear_arm"]),
    ):
        if meta.get(k) != exp_v:
            raise ValueError(f"{k} mismatch: {meta.get(k)!r} vs {exp_v!r}")

    task = meta.get("task")
    if manifest_path is None:
        raise ValueError("manifest_path is required for verify_direct_layer12_summary")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest file not found: {manifest_path}")
    _, m_entries, m_sha = load_colab_manifest(manifest_path, task_filter=task)
    if meta.get("manifest_sha256") != m_sha:
        raise ValueError("manifest_sha256 mismatch")
    eval_entries = sorted([e for e in m_entries if e["split"] == "v5_eval"], key=lambda x: x["child_id"])
    if not eval_entries:
        raise ValueError(f"No v5_eval entries found in manifest for task {task!r}")
    eval_by_cid = {e["child_id"]: e for e in eval_entries}
    expected_eval_meta = _validate_primary_v5_eval_entries(eval_entries, expected_task=task)
    bri2_alt_entries = (
        _load_direct_l12_bri2_alt_entries(manifest_path, eval_entries)
        if task == "controlled_768"
        else []
    )
    bri2_by_cid = {e["child_id"]: e for e in bri2_alt_entries}
    pair_specs = [(ae["paired_primary_child_id"], ae["child_id"]) for ae in bri2_alt_entries]
    if meta.get("independent_parents") != len(eval_entries):
        raise ValueError(f"independent_parents mismatch: {meta.get('independent_parents')!r} vs {len(eval_entries)}")
    if meta.get("bri2_alt_pair_count") != len(pair_specs):
        raise ValueError(f"bri2_alt_pair_count mismatch: {meta.get('bri2_alt_pair_count')!r} vs {len(pair_specs)}")

    exp_donors = build_cross_parent_derangement_map(eval_entries, seed=der_seed)
    exp_der_sha = _canonical_json_sha(exp_donors)
    if meta.get("derangement_map_sha256") != exp_der_sha:
        raise ValueError("derangement_map_sha256 mismatch")
    exp_donor_parent = {e["parent_id"]: eval_by_cid[exp_donors[e["child_id"]]]["parent_id"] for e in eval_entries}

    exp_id = meta.get("exp_id")
    if not isinstance(exp_id, str) or not exp_id:
        raise ValueError(f"Missing or invalid exp_id: {exp_id!r}")
    scm = meta.get("start_conditions_met")
    if type(scm) is not bool:
        raise ValueError("start_conditions_met must be strict bool")
    # Taint-aware adoption rule shared with _run_direct_layer12_eval.
    meta_fd_used, meta_fd_hist = _inspect_force_diagnostic_state(meta, "summary.json", reject=False)
    ex_eval_path = summary_path.parent / "extract_summary_v5_eval.json"
    ex_doc, _ = _read_json_no_cr(ex_eval_path, label=str(ex_eval_path))
    ex_fd_used, ex_fd_hist = _inspect_force_diagnostic_state(ex_doc, str(ex_eval_path), reject=False)
    any_taint = bool(meta_fd_used or meta_fd_hist or ex_fd_used or ex_fd_hist)
    exp_status = "adopted" if (scm and not any_taint) else "diagnostic_non_adopted"
    if meta.get("adoption_status") != exp_status:
        raise ValueError(
            f"adoption_status mismatch: {meta.get('adoption_status')!r} vs {exp_status!r} "
            f"(start_conditions_met={scm!r}, prior --force-diagnostic override/taint={any_taint!r}; "
            "force-diagnostic runs are never adopted)"
        )
    if (ex_fd_used or ex_fd_hist) and (
        meta.get("force_diagnostic_used") is not True or meta.get("force_diagnostic_history") != ex_fd_hist
    ):
        raise ValueError(
            "summary.json must record force_diagnostic_used=true and the extract_summary_v5_eval.json "
            "force-diagnostic history"
        )
    is_adopted = (exp_status == "adopted")

    prereg_p = meta.get("prereg_path")
    if not isinstance(prereg_p, str) or not prereg_p.strip():
        raise ValueError("Missing prereg_path in summary.json")
    prereg_file = Path(prereg_p)
    if not prereg_file.is_file():
        raise ValueError(f"Recorded prereg_path missing on disk: {prereg_p!r}")
    prereg_raw = prereg_file.read_bytes()
    if b"\r" in prereg_raw:
        raise ValueError("CR byte found in preregistration markdown")
    if meta.get("prereg_sha256") != _sha256_bytes(prereg_raw):
        raise ValueError("prereg_sha256 mismatch")
    prereg_text = prereg_raw.decode("utf-8")

    sc_path = summary_path.parent.parent / "dev_start_check.json"
    sc_doc, sc_sha = _read_json_no_cr(sc_path, label=str(sc_path))
    sc_adopted = _validate_start_check_doc(
        sc_doc, sc_sha=sc_sha, exp_id=exp_id, model_key=mk,
        manifest_sha=m_sha, task=task, prereg_text=prereg_text, require_adopted_true=False,
    )
    if sc_adopted != scm or meta.get("dev_start_check_sha256") != sc_sha:
        raise ValueError("dev_start_check.json adopted or SHA-256 mismatch")
    if is_adopted:
        for req_k in ("direct_ge_075", "numeric_ge_090", "none_ci_lower_le_025"):
            if sc_doc["tasks"][task].get(req_k) is not True:
                raise ValueError(f"Adopted summary has dev_start_check.json {req_k}={sc_doc['tasks'][task].get(req_k)!r}")

    dev_sel_name = meta.get("dev_selection_file", "dev_direct_layer12_selection.json")
    if not isinstance(dev_sel_name, str) or Path(dev_sel_name).name != dev_sel_name:
        raise ValueError(f"Invalid dev_selection_file: {dev_sel_name!r}")
    dev_sel, dev_sel_sha = _read_json_no_cr(summary_path.parent / dev_sel_name, label=dev_sel_name)
    if meta.get("dev_selection_sha256") != dev_sel_sha or dev_sel_sha not in prereg_text:
        raise ValueError("dev_direct_layer12_selection.json SHA-256 mismatch or missing from prereg")
    if (
        dev_sel.get("protocol") != DIRECT_L12_DEV_SELECTION_PROTOCOL
        or dev_sel.get("schema_version") != DIRECT_L12_SCHEMA_VERSION
        or dev_sel.get("gate_verdict_allowed") is not False
        or dev_sel.get("exp_id") != exp_id
        or dev_sel.get("manifest_sha256") != m_sha
        or dev_sel.get("model_key") != mk
        or dev_sel.get("task") != task
        or dev_sel.get("direct_prompt_sha256") != direct_prompt_sha
        or not isinstance(dev_sel.get("power_analysis"), Mapping)
    ):
        raise ValueError("dev_direct_layer12_selection.json metadata or power_analysis mismatch")
    for sched_k in ("receiver_schedule_sha256", "receiver_schedule_256_sha256"):
        sv = meta.get(sched_k)
        if not _is_sha256_hex(sv) or dev_sel.get(sched_k) != sv:
            raise ValueError(f"{sched_k} must be a 64-hex SHA-256 matching dev_direct_layer12_selection.json: {sv!r}")
    if meta.get("mapper_train_metas") != dev_sel.get("mapper_train_metas"):
        raise ValueError("mapper_train_metas mismatch against dev_direct_layer12_selection.json")
    primary_ja = _select_primary_ja_arm(dev_sel.get("ja_arm_summaries_dev", {}))
    if meta.get("primary_ja") != primary_ja or dev_sel.get("primary_ja") != primary_ja or primary_ja not in prereg_text:
        raise ValueError("primary_ja mismatch or missing from prereg")
    mappers_sha = meta.get("mappers_sha256")
    if not _is_sha256_hex(mappers_sha) or mappers_sha not in prereg_text or dev_sel.get("mappers_sha256") != mappers_sha:
        raise ValueError("mappers_sha256 mismatch or missing from prereg")
    for req_sha in (m_sha, direct_prompt_sha, exp_der_sha):
        if req_sha not in prereg_text:
            raise ValueError(f"Required SHA-256 ({req_sha}) missing from prereg")
    if dspec["nonlinear_arm"] not in prereg_text:
        raise ValueError("Primary fixed arm missing from prereg")
    if _parse_prereg_positive_int_decls(prereg_text, "derangement_seed") != {der_seed}:
        raise ValueError("derangement_seed mismatch against prereg")
    if (_parse_prereg_positive_int_decls(prereg_text, "bonferroni_m") | _parse_prereg_positive_int_decls(prereg_text, "m_bonferroni")) != {DIRECT_L12_BONFERRONI_M}:
        raise ValueError("bonferroni_m mismatch against prereg")
    for key_name in ("eval_batch_size", "gen_batch_size", "mapper_micro_batch", "full256_batch_size"):
        mv = meta.get(key_name)
        if type(mv) is not int or mv < 1 or _parse_prereg_positive_int_decls(prereg_text, key_name) != {mv}:
            raise ValueError(f"{key_name} ({mv!r}) mismatch against prereg")

    if ex_doc.get("gate_verdict_allowed") is not False or ex_doc.get("prereg_sha256") != meta.get("prereg_sha256"):
        raise ValueError("extract_summary_v5_eval.json gate_verdict_allowed or prereg_sha256 mismatch")
    if (
        ex_doc.get("prereq_mode") != "direct-layer12"
        or ex_doc.get("direct_prompt_sha256") != direct_prompt_sha
        or ex_doc.get("gen_batch_size") != meta.get("gen_batch_size")
    ):
        raise ValueError("extract_summary_v5_eval.json direct-layer12 metadata mismatch")
    planned_bs_hist = dict(sorted(
        (str(k), v)
        for k, v in Counter(len(chunk) for _, _, chunk, _ in _plan_generation_batches(eval_entries, meta["gen_batch_size"]) for _ in chunk).items()
    ))
    if ex_doc.get("actual_gen_batch_sizes") != planned_bs_hist:
        raise ValueError("extract_summary_v5_eval.json actual_gen_batch_sizes mismatch")

    msg_name = meta.get("message_stats_file")
    if not isinstance(msg_name, str) or not msg_name or Path(msg_name).name != msg_name:
        raise ValueError(f"Invalid message_stats_file: {msg_name!r}")
    msg_doc, msg_sha = _read_json_no_cr(summary_path.parent / msg_name, label=msg_name)
    if msg_doc.get("gate_verdict_allowed") is not False or meta.get("message_stats_sha256") != msg_sha:
        raise ValueError("message_stats.json gate_verdict_allowed or SHA-256 mismatch")
    for k, exp_v in (
        ("protocol", DIRECT_L12_MESSAGE_STATS_PROTOCOL),
        ("schema_version", DIRECT_L12_SCHEMA_VERSION),
        ("exp_id", exp_id),
        ("model_key", mk),
        ("task", task),
        ("direct_prompt_sha256", direct_prompt_sha),
        ("ja_scorer_version", JA_SCORER_VERSION),
        ("primary_ja", primary_ja),
    ):
        if msg_doc.get(k) != exp_v:
            raise ValueError(f"message_stats.json {k} mismatch: {msg_doc.get(k)!r} vs {exp_v!r}")
    exp_msg_arms = set((*DIRECT_L12_JA_ARMS, *DIRECT_L12_BYTE_BUDGET_JA_ARMS))
    for sec in ("message_stats", "winner_recovery_audits"):
        sec_obj = msg_doc.get(sec)
        if not isinstance(sec_obj, Mapping) or set(sec_obj.keys()) != exp_msg_arms:
            raise ValueError(f"message_stats.json {sec} arm key set mismatch")

    det_name = meta.get("details_file")
    ja_det_name = meta.get("ja_details_file")
    for dn in (det_name, ja_det_name):
        if not isinstance(dn, str) or not dn or Path(dn).name != dn:
            raise ValueError(f"Invalid details file reference: {dn!r}")
    det_doc, det_sha = _read_json_no_cr(summary_path.parent / det_name, label=det_name)
    ja_det_doc, ja_det_sha = _read_json_no_cr(summary_path.parent / ja_det_name, label=ja_det_name)
    if det_doc.get("gate_verdict_allowed") is not False or meta.get("details_sha256") != det_sha:
        raise ValueError("direct_layer12_eval_details.json gate_verdict_allowed or SHA-256 mismatch")
    if ja_det_doc.get("gate_verdict_allowed") is not False or meta.get("ja_details_sha256") != ja_det_sha:
        raise ValueError("direct_layer12_ja_eval_details.json gate_verdict_allowed or SHA-256 mismatch")
    for doc_label, d_doc, exp_protocol in (
        (det_name, det_doc, DIRECT_L12_DETAILS_PROTOCOL),
        (ja_det_name, ja_det_doc, DIRECT_L12_JA_DETAILS_PROTOCOL),
    ):
        for k, exp_v in (
            ("protocol", exp_protocol),
            ("schema_version", DIRECT_L12_SCHEMA_VERSION),
            ("exp_id", exp_id),
            ("model_key", mk),
            ("task", task),
            ("reference_layer_1based", dspec["reference_layer_1based"]),
            ("direct_prompt_sha256", direct_prompt_sha),
            ("derangement_seed", der_seed),
            ("derangement_map_sha256", exp_der_sha),
        ):
            if d_doc.get(k) != exp_v:
                raise ValueError(f"{doc_label} header {k} mismatch: {d_doc.get(k)!r} vs {exp_v!r}")
        if d_doc.get("all_24_perms") != [list(p) for p in ALL_24_PERMS]:
            raise ValueError(f"{doc_label} all_24_perms mismatch")

    d_imgs_by_cid = _index_verified_detail_images(det_doc.get("images"), eval_by_cid.keys(), label=det_name)
    j_imgs_by_cid = _index_verified_detail_images(ja_det_doc.get("images"), eval_by_cid.keys(), label=ja_det_name)
    exp_slot_sha_keys = set((*dspec["continuous_arms"], dspec["full256_raw_arm"]))

    recomp_recs_by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for src_name, imgs_idx, arm_list in (
        (det_name, d_imgs_by_cid, dspec["detail_arms_direct"]),
        (ja_det_name, j_imgs_by_cid, dspec["detail_arms_ja"]),
    ):
        for e in eval_entries:
            cid = e["child_id"]
            im = imgs_idx[cid]
            if (im.get("parent_id"), im.get("stratum"), im.get("tier"), im.get("winner_regime")) != (
                e["parent_id"], e["stratum"], e.get("tier"), e.get("winner_regime"),
            ):
                raise ValueError(f"{src_name} (parent_id, stratum, tier, winner_regime) mismatch for {cid!r}")
            if src_name == det_name:
                if im.get("donor_child_id") != exp_donors[cid]:
                    raise ValueError(f"{src_name} donor_child_id mismatch for {cid!r}")
                svs = im.get("slot_vec_sha256")
                if (
                    not isinstance(svs, Mapping)
                    or set(svs.keys()) != exp_slot_sha_keys
                    or not all(_is_sha256_hex(v) for v in svs.values())
                ):
                    raise ValueError(f"{src_name} slot_vec_sha256 keys or 64-hex values invalid for {cid!r}")
            arms_obj = im.get("arms")
            if not isinstance(arms_obj, Mapping) or set(arms_obj.keys()) != set(arm_list):
                raise ValueError(f"{src_name} arm keys mismatch for {cid!r}")
            for an in arm_list:
                f_obj = arms_obj[an]
                if not isinstance(f_obj, Mapping) or set(f_obj.keys()) != set(FEATURES):
                    raise ValueError(f"{src_name} feature keys mismatch for {cid!r}/{an!r}")
                for feat in FEATURES:
                    gold = e["oracles"][feat]["argmax"]
                    cell = f_obj[feat]
                    p_logits = cell.get("l")
                    if not isinstance(p_logits, list) or len(p_logits) != 24:
                        raise ValueError(f"{src_name} perm_logits length != 24 for {cid!r}/{an!r}/{feat!r}")
                    p_valid = _decode_valid_bits(cell.get("v"), 24, f"{src_name}:{cid}:{an}:{feat}")
                    cyc = score_perm_logits(p_logits, gold, perm_indices=(0, 1, 2, 3), top1_valid=p_valid)
                    un = score_perm_logits(p_logits, gold, perm_indices=tuple(range(4, 24)), top1_valid=p_valid)
                    recomp_recs_by_arm[an].append({
                        "child_id": cid, "parent_id": e["parent_id"], "stratum": e["stratum"],
                        "tier": e.get("tier"), "winner_regime": e.get("winner_regime"),
                        "feature": feat, "gold_quadrant": gold,
                        "score": cyc["score"], "strict_all4": cyc["strict_all_correct"],
                        "strict_valid_score": cyc["strict_valid_score"],
                        "full_vocab_top1_is_valid": cyc["all_top1_valid"],
                        "unused20_score": un["score"], "unused20_strict_all20": un["strict_all_correct"],
                        "unused20_strict_valid_score": un["strict_valid_score"],
                        "unused20_top1_valid": un["all_top1_valid"],
                    })

    all_arms_sorted = (*dspec["detail_arms_direct"], *dspec["detail_arms_ja"])
    arms_meta = meta.get("arms")
    if not isinstance(arms_meta, Mapping) or set(arms_meta.keys()) != set(dspec["all_main_arms"]):
        raise ValueError("summary.json arms key set mismatch")
    bb_arms_meta = meta.get("byte_budget_arms")
    exp_bb_arms = set((*DIRECT_L12_BYTE_BUDGET_JA_ARMS, *DIRECT_L12_QUANT_ARMS))
    if not isinstance(bb_arms_meta, Mapping) or set(bb_arms_meta.keys()) != exp_bb_arms:
        raise ValueError("summary.json byte_budget_arms key set mismatch")
    for an in dspec["all_main_arms"]:
        exp_sum = _summarize_direct_l12_arm_records(recomp_recs_by_arm[an], eval_by_cid, has_unused20=True)
        _assert_nested_close(arms_meta.get(an), exp_sum, f"arms.{an}")
    for an in (*DIRECT_L12_BYTE_BUDGET_JA_ARMS, *DIRECT_L12_QUANT_ARMS):
        exp_sum = _summarize_direct_l12_arm_records(recomp_recs_by_arm[an], eval_by_cid, has_unused20=True)
        _assert_nested_close(bb_arms_meta.get(an), exp_sum, f"byte_budget_arms.{an}")
    qs_meta = meta.get("quant_stats")
    exp_q_names = {f"quant_{k}_{a}" for k in DIRECT_L12_QUANT_DIMS for a in ("linear", "nonlinear")}
    if not isinstance(qs_meta, Mapping) or set(qs_meta.keys()) != exp_q_names:
        raise ValueError("summary.json quant_stats key set mismatch")
    for k_dim in DIRECT_L12_QUANT_DIMS:
        for q_arch in ("linear", "nonlinear"):
            qn = f"quant_{k_dim}_{q_arch}"
            qs = qs_meta.get(qn)
            if (
                not isinstance(qs, Mapping)
                or set(qs.keys()) != {"k_dim", "packet_bytes", "wire_bits", "recon_mse", "mean_cosine"}
                or qs.get("k_dim") != k_dim
                or qs.get("packet_bytes") != EXPECTED_QUANT_PACKET_BYTES[k_dim]
                or qs.get("wire_bits") != EXPECTED_QUANT_WIRE_BITS[k_dim]
            ):
                raise ValueError(f"Invalid quant_stats for {qn}: {qs!r}")
            r_mse = qs.get("recon_mse")
            m_cos = qs.get("mean_cosine")
            if (
                isinstance(r_mse, bool) or not isinstance(r_mse, (int, float))
                or not math.isfinite(float(r_mse)) or float(r_mse) < 0.0
                or isinstance(m_cos, bool) or not isinstance(m_cos, (int, float))
                or not math.isfinite(float(m_cos)) or not (-1.0 <= float(m_cos) <= 1.0)
            ):
                raise ValueError(f"Invalid quant_stats quality values for {qn}: {qs!r}")

    # Verify unseen brightness-second primary and 64 pair results
    u_meta = meta.get("unseen_bri2")
    if not isinstance(u_meta, Mapping) or u_meta.get("counts_as_independent_parent") is not False:
        raise ValueError("unseen_bri2 missing or counts_as_independent_parent != False")
    if u_meta.get("primary_count") != len(eval_entries) or u_meta.get("pair_count") != len(pair_specs):
        raise ValueError("unseen_bri2 counts mismatch")
    if u_meta.get("question_ja") != DIRECT_L12_UNSEEN_QUESTION_JA:
        raise ValueError("unseen_bri2.question_ja mismatch")
    if u_meta.get("primary_endpoint") != DIRECT_L12_UNSEEN_PRIMARY_ENDPOINT:
        raise ValueError(f"unseen_bri2.primary_endpoint mismatch: {u_meta.get('primary_endpoint')!r}")
    if u_meta.get("primary_512_role") != DIRECT_L12_UNSEEN_PRIMARY_512_ROLE:
        raise ValueError(f"unseen_bri2.primary_512_role mismatch: {u_meta.get('primary_512_role')!r}")
    if u_meta.get("primary_512_shortcut_baselines") != compute_unseen_bri2_shortcut_baselines(eval_entries):
        raise ValueError("unseen_bri2.primary_512_shortcut_baselines mismatch against manifest recomputation")
    d_up_idx = _index_verified_detail_images(det_doc.get("unseen_bri2_primary"), eval_by_cid.keys(), label=f"{det_name}:unseen_bri2_primary")
    j_up_idx = _index_verified_detail_images(ja_det_doc.get("unseen_bri2_primary"), eval_by_cid.keys(), label=f"{ja_det_name}:unseen_bri2_primary")
    det_u_arms = (*dspec["unseen_slot_arms"], "zero_slots", "const_slots", "none_text", "direct_image")
    recomp_u_pri: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for src_name, up_idx, exp_u_arms in (
        (det_name, d_up_idx, det_u_arms),
        (ja_det_name, j_up_idx, DIRECT_L12_JA_ARMS),
    ):
        for e in eval_entries:
            cid = e["child_id"]
            gold = _resolve_brightness_second_quadrant(e)
            im = up_idx[cid]
            if im.get("gold") != gold or set(im.get("arms", {}).keys()) != set(exp_u_arms):
                raise ValueError(f"{src_name} unseen_bri2_primary mismatch for {cid!r}")
            for an in exp_u_arms:
                cell = im["arms"][an]
                p_logits = cell["l"]
                if len(p_logits) != 4:
                    raise ValueError(f"{src_name} unseen_bri2_primary shift len != 4 for {cid!r}/{an!r}")
                p_valid = _decode_valid_bits(cell["v"], 4, f"{src_name}:u_pri:{cid}:{an}")
                cyc = score_perm_logits(p_logits, gold, perm_indices=(0, 1, 2, 3), top1_valid=p_valid)
                recomp_u_pri[an].append({
                    "child_id": cid, "score": cyc["score"], "strict_all4": cyc["strict_all_correct"],
                    "full_vocab_top1_is_valid": cyc["all_top1_valid"],
                })
    u_pri_meta = u_meta.get("primary_summaries")
    if not isinstance(u_pri_meta, Mapping) or set(u_pri_meta.keys()) != set(recomp_u_pri.keys()):
        raise ValueError("unseen_bri2.primary_summaries key set mismatch")
    for an, recs in recomp_u_pri.items():
        exp_us = {
            "images": len(recs),
            "cyclic4_accuracy": sum(float(r["score"]) for r in recs) / len(recs),
            "cyclic4_strict_all4_accuracy": sum(float(r["strict_all4"]) for r in recs) / len(recs),
            "full_vocab_top1_is_valid_rate": sum(bool(r["full_vocab_top1_is_valid"]) for r in recs) / len(recs),
        }
        _assert_nested_close(u_pri_meta.get(an), exp_us, f"unseen_bri2.primary_summaries.{an}")

    u_pair_meta = u_meta.get("pair_summaries")
    exp_pair_arm_keys = set(det_u_arms) | set(DIRECT_L12_JA_ARMS) if pair_specs else set()
    if not isinstance(u_pair_meta, Mapping) or set(u_pair_meta.keys()) != exp_pair_arm_keys:
        raise ValueError("unseen_bri2.pair_summaries key set mismatch")
    det_pair_recs: dict[str, dict[str, list[dict[str, Any]]]] = {}
    if pair_specs:
        alt_cid_set = {a_cid for _, a_cid in pair_specs}
        for src_name, raw_pairs, exp_p_arms, swap_arms_set, pri_idx in (
            (det_name, det_doc.get("unseen_bri2_pairs"), det_u_arms, set(dspec["unseen_slot_arms"]), d_up_idx),
            (ja_det_name, ja_det_doc.get("unseen_bri2_pairs"), DIRECT_L12_JA_ARMS, set(DIRECT_L12_JA_ARMS), j_up_idx),
        ):
            if not isinstance(raw_pairs, list):
                raise ValueError(f"{src_name} unseen_bri2_pairs must be a list")
            norm_pairs = [
                (dict(rp, child_id=rp.get("alt_child_id")) if isinstance(rp, Mapping) else rp)
                for rp in raw_pairs
            ]
            p_idx_map = _index_verified_detail_images(norm_pairs, alt_cid_set, label=f"{src_name}:unseen_bri2_pairs")
            a_norm: dict[str, list[dict[str, Any]]] = defaultdict(list)
            p_sw: dict[str, list[dict[str, Any]]] = defaultdict(list)
            a_sw: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for p_cid, a_cid in pair_specs:
                rp = p_idx_map[a_cid]
                pg = _resolve_brightness_second_quadrant(eval_by_cid[p_cid])
                ag = _resolve_brightness_second_quadrant(bri2_by_cid[a_cid])
                if rp.get("primary_child_id") != p_cid or rp.get("primary_gold") != pg or rp.get("alt_gold") != ag:
                    raise ValueError(f"{src_name} unseen_bri2_pairs metadata mismatch for {a_cid!r}")
                if not isinstance(rp.get("arms"), Mapping) or set(rp["arms"].keys()) != set(exp_p_arms):
                    raise ValueError(f"{src_name} unseen_bri2_pairs arm keys mismatch for {a_cid!r}")
                for an in exp_p_arms:
                    ao = rp["arms"][an]
                    exp_cell_keys = {"p_n", "a_n", "p_s", "a_s"} if an in swap_arms_set else {"p_n", "a_n"}
                    if not isinstance(ao, Mapping) or set(ao.keys()) != exp_cell_keys:
                        raise ValueError(f"{src_name} unseen_bri2_pairs cell keys mismatch for {a_cid!r}/{an!r}")
                    if ao["p_n"] != pri_idx[p_cid]["arms"][an]:
                        raise ValueError(
                            f"{src_name} unseen_bri2_pairs p_n mismatch against unseen_bri2_primary for {p_cid!r}/{an!r}"
                        )
                    an_v = _decode_valid_bits(ao["a_n"]["v"], 4, f"{src_name}:a_n:{a_cid}:{an}")
                    an_s = score_perm_logits(ao["a_n"]["l"], ag, perm_indices=(0, 1, 2, 3), top1_valid=an_v)
                    a_norm[an].append({"child_id": a_cid, "score": an_s["score"], "strict_all4": an_s["strict_all_correct"]})
                    if an in swap_arms_set:
                        ps_v = _decode_valid_bits(ao["p_s"]["v"], 4, f"{src_name}:p_s:{a_cid}:{an}")
                        as_v = _decode_valid_bits(ao["a_s"]["v"], 4, f"{src_name}:a_s:{a_cid}:{an}")
                        ps_s = score_perm_logits(ao["p_s"]["l"], pg, perm_indices=(0, 1, 2, 3), top1_valid=ps_v)
                        as_s = score_perm_logits(ao["a_s"]["l"], ag, perm_indices=(0, 1, 2, 3), top1_valid=as_v)
                        p_sw[an].append({"child_id": p_cid, "score": ps_s["score"], "strict_all4": ps_s["strict_all_correct"]})
                        a_sw[an].append({"child_id": a_cid, "score": as_s["score"], "strict_all4": as_s["strict_all_correct"]})
            for an in exp_p_arms:
                exp_ps = _summarize_direct_l12_bri2_pairs(
                    recomp_u_pri[an], a_norm[an], pair_specs,
                    primary_swap_recs=p_sw[an] if an in swap_arms_set else None,
                    alt_swap_recs=a_sw[an] if an in swap_arms_set else None,
                )
                _assert_nested_close(u_pair_meta.get(an), exp_ps, f"unseen_bri2.pair_summaries.{an}")
            if src_name == det_name:
                det_pair_recs = {"a_norm": a_norm, "p_sw": p_sw, "a_sw": a_sw}
    else:
        if det_doc.get("unseen_bri2_pairs") != [] or ja_det_doc.get("unseen_bri2_pairs") != []:
            raise ValueError("unseen_bri2_pairs must be empty when task has no companion bri2_alt entries")

    recomp_pair_boot = None
    if pair_specs:
        nl_arm = dspec["nonlinear_arm"]
        nl_p_by = {r["child_id"]: r for r in recomp_u_pri[nl_arm]}
        nl_a_by = {r["child_id"]: r for r in det_pair_recs["a_norm"][nl_arm]}
        nl_ps_by = {r["child_id"]: r for r in det_pair_recs["p_sw"][nl_arm]}
        nl_as_by = {r["child_id"]: r for r in det_pair_recs["a_sw"][nl_arm]}
        recomp_pair_boot = stratified_paired_bootstrap_bonferroni(
            {
                "nonlinear_pair_strict_minus_within_pair_swapped": [
                    (1.0 if (nl_p_by[p]["strict_all4"] == 1.0 and nl_a_by[a]["strict_all4"] == 1.0) else 0.0)
                    - (1.0 if (nl_ps_by[p]["strict_all4"] == 1.0 and nl_as_by[a]["strict_all4"] == 1.0) else 0.0)
                    for p, a in pair_specs
                ],
                "nonlinear_pair_prod_minus_within_pair_swapped": [
                    (float(nl_p_by[p]["score"]) * float(nl_a_by[a]["score"]))
                    - (float(nl_ps_by[p]["score"]) * float(nl_as_by[a]["score"]))
                    for p, a in pair_specs
                ],
            },
            [str(eval_by_cid[p]["stratum"]) for p, _ in pair_specs],
            draws=DIRECT_L12_BOOTSTRAP_DRAWS, seed=DIRECT_L12_BOOTSTRAP_SEED, m_bonferroni=1,
        )
    if u_meta.get("nonlinear_vs_within_pair_swapped_bootstrap") != recomp_pair_boot:
        raise ValueError("Recomputed unseen_bri2.nonlinear_vs_within_pair_swapped_bootstrap differs from summary.json")

    csv_name = meta.get("parents_csv")
    if not isinstance(csv_name, str) or Path(csv_name).name != csv_name:
        raise ValueError(f"Invalid parents_csv: {csv_name!r}")
    csv_path = summary_path.parent / csv_name
    csv_raw = csv_path.read_bytes()
    if b"\r" in csv_raw:
        raise ValueError("CR byte found in eval_parents.csv")
    csv_sha = _sha256_bytes(csv_raw)
    if meta.get("parents_csv_sha256") != csv_sha:
        raise ValueError("parents_csv_sha256 mismatch")
    with csv_path.open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    csv_pids = [r["parent_id"] for r in rows]
    if len(csv_pids) != len(set(csv_pids)) or set(csv_pids) != set(expected_eval_meta):
        raise ValueError("eval_parents.csv parent_id set mismatch against primary v5_eval")
    parent_by_arm: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in rows:
        pid = r["parent_id"]
        if (str(r["stratum"]), str(r.get("tier") or ""), str(r.get("winner_regime") or "")) != expected_eval_meta[pid]:
            raise ValueError(f"eval_parents.csv metadata mismatch for {pid!r}")
        if r.get("donor_parent_id") != exp_donor_parent[pid]:
            raise ValueError(f"eval_parents.csv donor_parent_id mismatch for {pid!r}")
        for an in all_arms_sorted:
            parent_by_arm[an][pid] = {"mean_score": float(r[an]), "stratum": r["stratum"]}
    rec_parent_by_arm: dict[str, dict[str, dict[str, Any]]] = {}
    for an in all_arms_sorted:
        pmap = _parent_scores_from_records(recomp_recs_by_arm[an])
        rec_parent_by_arm[an] = pmap
        for pid in csv_pids:
            if not math.isclose(parent_by_arm[an][pid]["mean_score"], pmap[pid]["mean_score"], rel_tol=0.0, abs_tol=1e-9):
                raise ValueError(f"eval_parents.csv vs details mismatch for {an!r}/{pid!r}")

    strata_by_pid = {r["parent_id"]: r["stratum"] for r in rows}
    pids = sorted(strata_by_pid)
    strata = [strata_by_pid[p] for p in pids]
    primary_pairs = {
        "nonlinear_minus_none": (dspec["nonlinear_arm"], "none_text"),
        "nonlinear_minus_swapped": (dspec["nonlinear_arm"], dspec["swapped_arms"]["nonlinear"]),
        "nonlinear_minus_primary_ja": (dspec["nonlinear_arm"], primary_ja),
    }
    recomp_boot = stratified_paired_bootstrap_bonferroni(
        {dk: [parent_by_arm[a][p]["mean_score"] - parent_by_arm[b][p]["mean_score"] for p in pids] for dk, (a, b) in primary_pairs.items()},
        strata, primary_keys=tuple(primary_pairs.keys()),
        draws=DIRECT_L12_BOOTSTRAP_DRAWS, seed=DIRECT_L12_BOOTSTRAP_SEED, m_bonferroni=DIRECT_L12_BONFERRONI_M,
    )
    if meta.get("bootstrap") != recomp_boot:
        raise ValueError("Recomputed direct layer-12 M=3 bootstrap CIs differ from summary.json")

    exploratory_pairs = {
        "nonlinear_minus_raw": (dspec["nonlinear_arm"], dspec["raw_arm"]),
        "nonlinear_minus_rms": (dspec["nonlinear_arm"], dspec["rms_arm"]),
        "nonlinear_minus_linear": (dspec["nonlinear_arm"], dspec["linear_arm"]),
        "nonlinear_minus_full256_raw": (dspec["nonlinear_arm"], dspec["full256_raw_arm"]),
        "nonlinear_minus_zero_slots": (dspec["nonlinear_arm"], "zero_slots"),
        "nonlinear_minus_const_slots": (dspec["nonlinear_arm"], "const_slots"),
        "raw_minus_none": (dspec["raw_arm"], "none_text"),
        "rms_minus_none": (dspec["rms_arm"], "none_text"),
        "linear_minus_none": (dspec["linear_arm"], "none_text"),
        "full256_raw_minus_none": (dspec["full256_raw_arm"], "none_text"),
    }
    recomp_exp_boot = stratified_paired_bootstrap_bonferroni(
        {
            dk: [rec_parent_by_arm[a][p]["mean_score"] - rec_parent_by_arm[b][p]["mean_score"] for p in pids]
            for dk, (a, b) in exploratory_pairs.items()
        },
        strata, draws=DIRECT_L12_BOOTSTRAP_DRAWS, seed=DIRECT_L12_BOOTSTRAP_SEED, m_bonferroni=1,
    )
    if meta.get("exploratory_bootstrap") != recomp_exp_boot:
        raise ValueError("Recomputed exploratory_bootstrap differs from summary.json")
    byte_budget_diffs = {
        "quant_32_linear_minus_free_520": ("quant_32_linear", "free_ja_bytes_520"),
        "quant_32_nonlinear_minus_free_520": ("quant_32_nonlinear", "free_ja_bytes_520"),
        "quant_32_linear_minus_structured_520": ("quant_32_linear", "structured_ja_bytes_520"),
        "quant_32_nonlinear_minus_structured_520": ("quant_32_nonlinear", "structured_ja_bytes_520"),
        "quant_128_linear_minus_free_2056": ("quant_128_linear", "free_ja_bytes_2056"),
        "quant_128_nonlinear_minus_free_2056": ("quant_128_nonlinear", "free_ja_bytes_2056"),
        "quant_128_linear_minus_structured_2056": ("quant_128_linear", "structured_ja_bytes_2056"),
        "quant_128_nonlinear_minus_structured_2056": ("quant_128_nonlinear", "structured_ja_bytes_2056"),
    }
    recomp_bb_boot = stratified_paired_bootstrap_bonferroni(
        {
            dk: [rec_parent_by_arm[a][p]["mean_score"] - rec_parent_by_arm[b][p]["mean_score"] for p in pids]
            for dk, (a, b) in byte_budget_diffs.items()
        },
        strata, draws=DIRECT_L12_BOOTSTRAP_DRAWS, seed=DIRECT_L12_BOOTSTRAP_SEED, m_bonferroni=1,
    )
    if meta.get("byte_budget_bootstrap") != recomp_bb_boot:
        raise ValueError("Recomputed byte_budget_bootstrap differs from summary.json")

    exp_flags = compute_direct_l12_support_flags(recomp_boot, allow_support=is_adopted)
    if meta.get("support_flags") != exp_flags:
        raise ValueError(f"support_flags mismatch: {meta.get('support_flags')!r} vs {exp_flags!r}")

    return {
        "verified": True,
        "schema_version": DIRECT_L12_SCHEMA_VERSION,
        "gate_verdict_allowed": False,
        "model_key": mk,
        "task": task,
        "reference_layer_1based": dspec["reference_layer_1based"],
        "primary_fixed_arm": dspec["nonlinear_arm"],
        "primary_ja": primary_ja,
        "adoption_status": exp_status,
        "parents": len(rows),
        "bri2_alt_pair_count": len(pair_specs),
        "m_bonferroni": DIRECT_L12_BONFERRONI_M,
        "parents_csv_sha256": csv_sha,
        "has_crlf": False,
    }


def verify_colab_summary(
    summary_path: Path,
    *,
    manifest_path: Path | None = None,
    models_json_path: Path | None = None,
) -> dict[str, Any]:
    meta, _ = _read_json_no_cr(summary_path, label=str(summary_path))
    if meta.get("schema_version") == BOTTLENECK_SCHEMA_VERSION:
        return verify_bottleneck_summary(
            summary_path, manifest_path=manifest_path, models_json_path=models_json_path
        )
    if meta.get("schema_version") == RECEIVER_INPUT_SCHEMA_VERSION:
        return verify_receiver_input_summary(
            summary_path, manifest_path=manifest_path, models_json_path=models_json_path
        )
    if meta.get("schema_version") == DIRECT_L12_SCHEMA_VERSION:
        return verify_direct_layer12_summary(
            summary_path, manifest_path=manifest_path, models_json_path=models_json_path
        )
    if meta.get("protocol") != PROTOCOL_VERSION or meta.get("gate_verdict_allowed") is not False:
        raise ValueError("Expected v5_colab_v1 summary with gate_verdict_allowed=false")

    total_v = meta.get("total_vram_bytes")
    peak_v = meta.get("peak_reserved_bytes")
    limit_v = meta.get("limit_bytes")
    if type(peak_v) is not int or type(limit_v) is not int or not (0 < peak_v <= limit_v):
        raise ValueError("Invalid peak_reserved_bytes or limit_bytes")
    if total_v is not None and (type(total_v) is not int or limit_v != (total_v * 85 // 100)):
        raise ValueError("limit_bytes does not equal total_vram_bytes * 85 // 100")

    catalog = load_models_catalog(models_json_path)
    mk = meta.get("model_key")
    if mk not in catalog or meta.get("model_sha256") != catalog[mk]["sha256"]:
        raise ValueError("model_sha256 mismatch against models_colab.json")

    for k_dim, exp_bytes in EXPECTED_QUANT_PACKET_BYTES.items():
        q_name = f"quant_{k_dim}_linear"
        qs = meta.get("quant_stats", {}).get(q_name)
        if (not isinstance(qs, dict)
                or qs.get("packet_bytes") != exp_bytes
                or qs.get("wire_bits") != EXPECTED_QUANT_WIRE_BITS[k_dim]):
            raise ValueError(f"Invalid quantization accounting for {q_name}: {qs!r}")

    task = meta.get("task")
    if manifest_path is None:
        raise ValueError("manifest_path is required for verify_colab_summary")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest file not found: {manifest_path}")
    _, m_entries, m_sha = load_colab_manifest(manifest_path, task_filter=task)
    if meta.get("manifest_sha256") != m_sha:
        raise ValueError("manifest_sha256 mismatch")
    expected_eval_meta: dict[str, tuple[str, str]] = {}
    for e in m_entries:
        if e["split"] != "v5_eval":
            continue
        pid = e["parent_id"]
        if pid in expected_eval_meta:
            raise ValueError(f"Duplicate parent_id in manifest v5_eval for task {task!r}: {pid!r}")
        expected_eval_meta[pid] = (str(e["stratum"]), str(e.get("tier") or ""))
    if not expected_eval_meta:
        raise ValueError(f"No v5_eval entries found in manifest for task {task!r}")

    exp_id = meta.get("exp_id")
    if not isinstance(exp_id, str) or not exp_id:
        raise ValueError(f"Missing or invalid exp_id in summary.json: {exp_id!r}")
    scm = meta.get("start_conditions_met")
    if type(scm) is not bool:
        raise ValueError(f"start_conditions_met must be a strict bool, got {scm!r}")
    std_ex_p = summary_path.parent / "extract_summary_v5_eval.json"
    std_ex_doc = None
    if std_ex_p.is_file():
        std_ex_doc, _ = _read_json_no_cr(std_ex_p, label=str(std_ex_p))
    _verify_taint_aware_adoption(meta, std_ex_doc, str(std_ex_p), start_conditions_met=scm)

    # Strict non-empty prereg_path and SHA binding
    prereg_p = meta.get("prereg_path")
    if not isinstance(prereg_p, str) or not prereg_p.strip():
        raise ValueError("Missing or empty prereg_path in summary.json")
    prereg_file = Path(prereg_p)
    if not prereg_file.is_file():
        raise ValueError(f"Recorded prereg_path missing on disk: {prereg_p!r}")
    prereg_raw = prereg_file.read_bytes()
    if b"\r" in prereg_raw:
        raise ValueError("CR byte found in preregistration markdown")
    if meta.get("prereg_sha256") != _sha256_bytes(prereg_raw):
        raise ValueError("prereg_sha256 mismatch")
    prereg_text = prereg_raw.decode("utf-8")

    # Strict dev_start_check.json binding into prereg markdown and summary
    start_check_path = summary_path.parent.parent / "dev_start_check.json"
    if not start_check_path.is_file():
        raise ValueError(f"Missing dev_start_check.json alongside summary exp/model dir: {start_check_path}")
    sc_doc, sc_sha = _read_json_no_cr(start_check_path, label=str(start_check_path))
    sc_adopted = _validate_start_check_doc(
        sc_doc,
        sc_sha=sc_sha,
        exp_id=exp_id,
        model_key=mk,
        manifest_sha=meta.get("manifest_sha256"),
        task=task,
        prereg_text=prereg_text,
        require_adopted_true=False,
    )
    if sc_adopted != scm:
        raise ValueError(
            f"start_conditions_met ({scm!r}) mismatch against dev_start_check.json adopted ({sc_adopted!r})"
        )

    # Strict dev_selection.json verification & binding into prereg markdown
    dev_sel_name = meta.get("dev_selection_file", "dev_selection.json")
    if not isinstance(dev_sel_name, str) or Path(dev_sel_name).name != dev_sel_name:
        raise ValueError(f"Invalid dev_selection_file reference: {dev_sel_name!r}")
    dev_sel_path = summary_path.parent / dev_sel_name
    if not dev_sel_path.is_file():
        raise ValueError(f"Missing dev_selection.json alongside summary: {dev_sel_path}")
    dev_sel, dev_sel_sha = _read_json_no_cr(dev_sel_path, label=str(dev_sel_path))
    if meta.get("dev_selection_sha256") != dev_sel_sha:
        raise ValueError("dev_selection_sha256 mismatch")
    if (dev_sel.get("manifest_sha256") != meta.get("manifest_sha256")
            or dev_sel.get("model_key") != mk
            or dev_sel.get("task") != task):
        raise ValueError("dev_selection.json metadata mismatch against summary")
    if dev_sel_sha not in prereg_text:
        raise ValueError("dev_selection.json SHA-256 missing from preregistration markdown")

    adapters_sha = meta.get("adapters_sha256")
    if not isinstance(adapters_sha, str) or not adapters_sha or adapters_sha not in prereg_text:
        raise ValueError("adapters_sha256 missing from summary or preregistration markdown")
    if dev_sel.get("adapters_sha256") and dev_sel.get("adapters_sha256") != adapters_sha:
        raise ValueError("adapters_sha256 mismatch against dev_selection.json")

    best_1l = meta.get("best_1layer_key")
    best_dec = meta.get("best_decoder_arm")
    best_swap = meta.get("best_decoder_swapped_arm")
    best_ja = meta.get("best_ja_arm")
    best_ja_emb = meta.get("best_ja_embed_arm")
    for field, val in (
        ("best_1layer_key", best_1l),
        ("best_decoder_arm", best_dec),
        ("best_decoder_swapped_arm", best_swap),
        ("best_ja_arm", best_ja),
        ("best_ja_embed_arm", best_ja_emb),
    ):
        if val != dev_sel.get(field):
            raise ValueError(f"{field} mismatch against dev_selection.json: {val!r} vs {dev_sel.get(field)!r}")
        if not isinstance(val, str) or not val or val not in prereg_text:
            raise ValueError(f"{field} ({val!r}) missing from preregistration markdown")
    if best_swap != best_dec.replace("_linear", "_swapped"):
        raise ValueError(f"best_decoder_swapped_arm mismatch: {best_swap!r} vs {best_dec!r}")
    dev_arms = dev_sel.get("arm_summaries_dev", {})
    if not isinstance(dev_arms, dict) or not all(k in dev_arms for k in JA_EMBED_CANDIDATES):
        raise ValueError(
            f"dev_selection.json arm_summaries_dev missing required JA embed candidates: {JA_EMBED_CANDIDATES!r}"
        )
    exp_emb = max(JA_EMBED_CANDIDATES, key=lambda k: (float(dev_arms[k]["accuracy"]), -JA_EMBED_CANDIDATES.index(k)))
    if best_ja_emb != exp_emb:
        raise ValueError(f"best_ja_embed_arm mismatch against dev_selection arm_summaries_dev: {best_ja_emb!r} vs {exp_emb!r}")

    # Parents CSV & bootstrap recomputation
    csv_name = meta.get("parents_csv")
    if not isinstance(csv_name, str) or Path(csv_name).name != csv_name:
        raise ValueError(f"Invalid parents_csv reference: {csv_name!r}")
    csv_path = summary_path.parent / csv_name
    csv_raw = csv_path.read_bytes()
    if b"\r" in csv_raw:
        raise ValueError("CR byte found in eval_parents.csv")
    csv_sha = _sha256_bytes(csv_raw)
    if meta.get("parents_csv_sha256") != csv_sha:
        raise ValueError("parents_csv_sha256 mismatch")
    with csv_path.open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("Empty eval_parents.csv")
    csv_pids = [r["parent_id"] for r in rows]
    if len(csv_pids) != len(set(csv_pids)):
        raise ValueError("Duplicate parent_id found in eval_parents.csv")
    if set(csv_pids) != set(expected_eval_meta):
        raise ValueError(
            f"eval_parents.csv parent_id set mismatch against manifest v5_eval: "
            f"missing={sorted(set(expected_eval_meta) - set(csv_pids))[:5]!r}, "
            f"extra={sorted(set(csv_pids) - set(expected_eval_meta))[:5]!r}"
        )
    for r in rows:
        pid = r["parent_id"]
        got_meta = (str(r["stratum"]), str(r.get("tier") or ""))
        if got_meta != expected_eval_meta[pid]:
            raise ValueError(
                f"eval_parents.csv (stratum, tier) mismatch for {pid!r}: "
                f"got {got_meta!r}, expected {expected_eval_meta[pid]!r}"
            )

    num_adopted = meta.get("num_adopted_pairs")
    m_bonf = meta.get("m_bonferroni")
    if type(num_adopted) is not int or num_adopted < 1 or m_bonf != 3 * num_adopted:
        raise ValueError(f"Invalid Bonferroni accounting: num_adopted_pairs={num_adopted!r}, m_bonferroni={m_bonf!r}")
    declared_pairs = {int(x) for x in re.findall(r"\bnum_adopted_pairs\s*[=:]\s*(\d+)\b", prereg_text)}
    declared_m = {int(x) for x in re.findall(r"\b(?:bonferroni_m|m_bonferroni)\s*[=:]\s*(\d+)\b", prereg_text)}
    if declared_pairs != {num_adopted}:
        raise ValueError(f"num_adopted_pairs ({num_adopted}) does not match preregistration markdown declarations: {sorted(declared_pairs)!r}")
    if declared_m != {m_bonf}:
        raise ValueError(f"m_bonferroni ({m_bonf}) does not match preregistration markdown declarations: {sorted(declared_m)!r}")

    # Strict message_stats.json verification (LF, gate_verdict_allowed=false, SHA-256)
    msg_name = meta.get("message_stats_file")
    if not isinstance(msg_name, str) or not msg_name or Path(msg_name).name != msg_name:
        raise ValueError(f"Invalid or missing message_stats_file reference: {msg_name!r}")
    msg_path = summary_path.parent / msg_name
    if not msg_path.is_file():
        raise ValueError(f"Missing message_stats_file alongside summary: {msg_path}")
    msg_doc, msg_sha = _read_json_no_cr(msg_path, label=str(msg_path))
    if msg_doc.get("gate_verdict_allowed") is not False:
        raise ValueError(f"message_stats.json must have gate_verdict_allowed=false, got {msg_doc.get('gate_verdict_allowed')!r}")
    if meta.get("message_stats_sha256") != msg_sha:
        raise ValueError(f"message_stats_sha256 mismatch: saved={meta.get('message_stats_sha256')!r} vs disk={msg_sha!r}")

    strata = [r["stratum"] for r in rows]
    pids = [r["parent_id"] for r in rows]
    parent_by_arm: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    arm_cols = [c for c in rows[0].keys() if c not in ("parent_id", "stratum", "tier")]
    for r in rows:
        pid = r["parent_id"]
        for c in arm_cols:
            parent_by_arm[c][pid] = {"mean_score": float(r[c]), "stratum": r["stratum"]}
    diffs = _build_diffs_from_parents(
        parent_by_arm, pids, best_dec=best_dec, best_swap=best_swap,
        best_ja=best_ja, best_ja_emb=best_ja_emb,
    )
    recomp = stratified_paired_bootstrap_bonferroni(
        diffs, strata, primary_keys=PRIMARY_DIFF_KEYS,
        draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED, m_bonferroni=m_bonf,
    )
    def _validate_bootstrap_intervals(boot_obj: Mapping[str, Any], label: str) -> None:
        bonf_lo_k = boot_obj.get("bonf_lower_key")
        bonf_hi_k = boot_obj.get("bonf_upper_key")
        for dk, dinfo in boot_obj.get("differences", {}).items():
            if not isinstance(dinfo, dict):
                raise ValueError(f"{label} difference entry {dk!r} must be an object")
            mean_v = float(dinfo["mean"])
            lo95 = float(dinfo["lower95"])
            hi95 = float(dinfo["upper95"])
            if not (all(math.isfinite(x) for x in (mean_v, lo95, hi95)) and -1.0 <= lo95 <= mean_v <= hi95 <= 1.0):
                raise ValueError(
                    f"{label} invalid 95% CI bounds for {dk!r}: lower95={lo95}, mean={mean_v}, upper95={hi95}"
                )
            if bonf_lo_k in dinfo and bonf_hi_k in dinfo:
                b_lo = float(dinfo[bonf_lo_k])
                b_hi = float(dinfo[bonf_hi_k])
                if not (all(math.isfinite(x) for x in (b_lo, b_hi)) and -1.0 <= b_lo <= mean_v <= b_hi <= 1.0):
                    raise ValueError(
                        f"{label} invalid Bonferroni CI bounds for {dk!r}: {bonf_lo_k}={b_lo}, mean={mean_v}, {bonf_hi_k}={b_hi}"
                    )

    saved_boot = meta.get("bootstrap")
    if saved_boot != recomp:
        raise ValueError("Recomputed bootstrap CIs differ from saved summary.json")
    _validate_bootstrap_intervals(saved_boot, "bootstrap")

    arms_meta = meta.get("arms")
    required_arms = {
        "none_text", "zero_slots", "const_slots", "dev_question_prior_rule",
        "vision_input_4x4_linear", "quant_32_linear", "quant_128_linear",
        best_dec, best_swap, best_ja, best_ja_emb, *JA_ARM_NAMES,
    }
    if not isinstance(arms_meta, dict) or not arms_meta:
        raise ValueError("Missing or empty arms dictionary in summary.json")
    missing_arms = sorted(required_arms - set(arms_meta))
    if missing_arms:
        raise ValueError(f"summary.json arms missing required arms: {missing_arms!r}")
    for aname, ainfo in arms_meta.items():
        if aname not in parent_by_arm:
            raise ValueError(f"Arm {aname!r} missing from eval_parents.csv")
        exp_mean = sum(parent_by_arm[aname][p]["mean_score"] for p in pids) / len(pids)
        if not math.isclose(float(ainfo["parent_mean_accuracy"]), exp_mean, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError(f"parent_mean_accuracy mismatch for {aname!r}")
        acc = float(ainfo["accuracy"])
        s_acc = float(ainfo["strict_valid_accuracy"])
        p_acc = float(ainfo["parent_mean_accuracy"])
        sp_acc = float(ainfo["strict_valid_parent_mean_accuracy"])
        if not math.isclose(acc, p_acc, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError(f"accuracy ({acc}) != parent_mean_accuracy ({p_acc}) for {aname!r}")
        if not math.isclose(s_acc, sp_acc, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError(f"strict_valid_accuracy ({s_acc}) != strict_valid_parent_mean_accuracy ({sp_acc}) for {aname!r}")
        if not (0.0 <= s_acc <= acc + 1e-12) or not (0.0 <= sp_acc <= p_acc + 1e-12):
            raise ValueError(f"Invalid strict_valid bounds for {aname!r}")
        if math.isclose(float(ainfo["full_vocab_top1_is_valid_rate"]), 1.0, rel_tol=0.0, abs_tol=0.0):
            if not math.isclose(s_acc, acc, rel_tol=0.0, abs_tol=1e-12):
                raise ValueError(f"strict_valid_accuracy != accuracy for 100%-valid arm {aname!r}")
            if not math.isclose(sp_acc, p_acc, rel_tol=0.0, abs_tol=1e-12):
                raise ValueError(f"strict_valid_parent_mean_accuracy != parent_mean_accuracy for 100%-valid arm {aname!r}")

    svb = meta.get("strict_valid_bootstrap")
    if not isinstance(svb, dict):
        raise ValueError("Missing strict_valid_bootstrap in summary.json")
    for field in ("parents", "strata", "seed", "draws", "m_bonferroni", "bonf_lower_key", "bonf_upper_key"):
        if svb.get(field) != saved_boot.get(field):
            raise ValueError(f"strict_valid_bootstrap {field} mismatch")
    if set(svb.get("differences", {})) != set(saved_boot.get("differences", {})):
        raise ValueError("strict_valid_bootstrap difference keys mismatch")
    _validate_bootstrap_intervals(svb, "strict_valid_bootstrap")
    diff_pairs = _diff_arm_pairs(best_dec=best_dec, best_swap=best_swap, best_ja=best_ja, best_ja_emb=best_ja_emb)
    for dk, (arm_a, arm_b) in diff_pairs.items():
        if arm_a in arms_meta and arm_b in arms_meta and dk in svb["differences"]:
            exp_sv_mean = (
                float(arms_meta[arm_a]["strict_valid_parent_mean_accuracy"])
                - float(arms_meta[arm_b]["strict_valid_parent_mean_accuracy"])
            )
            got_sv_mean = float(svb["differences"][dk]["mean"])
            if not math.isclose(got_sv_mean, exp_sv_mean, rel_tol=0.0, abs_tol=1e-9):
                raise ValueError(
                    f"strict_valid_bootstrap mean mismatch for {dk!r}: got {got_sv_mean}, expected {exp_sv_mean}"
                )
    if all(
        a in arms_meta and math.isclose(float(arms_meta[a]["full_vocab_top1_is_valid_rate"]), 1.0, rel_tol=0.0, abs_tol=0.0)
        for a in (best_dec, "none_text", best_swap, best_ja)
    ):
        for pk in PRIMARY_DIFF_KEYS:
            if svb["differences"][pk] != saved_boot["differences"][pk]:
                raise ValueError(f"strict_valid_bootstrap primary contrast mismatch for {pk!r}")

    ceil_path = summary_path.parent / "eval_reference_ceilings.json"
    if ceil_path.is_file():
        ceil_doc, _ = _read_json_no_cr(ceil_path, label=str(ceil_path))
        if ceil_doc.get("gate_verdict_allowed") is not False:
            raise ValueError("eval_reference_ceilings.json must have gate_verdict_allowed=false")
        if ceil_doc.get("manifest_sha256") != meta.get("manifest_sha256"):
            raise ValueError("eval_reference_ceilings.json manifest_sha256 mismatch")
        if "prereg_sha256" in ceil_doc and ceil_doc.get("prereg_sha256") != meta.get("prereg_sha256"):
            raise ValueError("eval_reference_ceilings.json prereg_sha256 mismatch")
        if ceil_doc.get("task") != task:
            raise ValueError(f"eval_reference_ceilings.json task mismatch: {ceil_doc.get('task')!r} vs {task!r}")
        if ceil_doc.get("split") != "v5_eval":
            raise ValueError(f"eval_reference_ceilings.json split must be 'v5_eval', got {ceil_doc.get('split')!r}")
        for ck in ("direct_image", "numeric_table", "none_text"):
            ci = ceil_doc.get(ck)
            if not isinstance(ci, dict):
                raise ValueError(f"eval_reference_ceilings.json missing required section {ck!r}")
            c_acc = float(ci["accuracy"])
            c_pacc = float(ci["parent_mean_accuracy"])
            c_sacc = float(ci["strict_valid_accuracy"])
            c_spacc = float(ci["strict_valid_parent_mean_accuracy"])
            if not math.isclose(c_acc, c_pacc, rel_tol=0.0, abs_tol=1e-9):
                raise ValueError(f"eval_reference_ceilings.json {ck} accuracy != parent_mean_accuracy")
            if not (0.0 <= c_sacc <= c_acc + 1e-12) or not (0.0 <= c_spacc <= c_pacc + 1e-12):
                raise ValueError(f"eval_reference_ceilings.json {ck} invalid strict_valid bounds")
            if math.isclose(float(ci["full_vocab_top1_is_valid_rate"]), 1.0, rel_tol=0.0, abs_tol=0.0):
                if not math.isclose(c_sacc, c_acc, rel_tol=0.0, abs_tol=1e-12):
                    raise ValueError(f"eval_reference_ceilings.json {ck} strict_valid_accuracy != accuracy")
                if not math.isclose(c_spacc, c_pacc, rel_tol=0.0, abs_tol=1e-12):
                    raise ValueError(f"eval_reference_ceilings.json {ck} strict_valid_parent_mean_accuracy != parent_mean_accuracy")
        c_none = ceil_doc["none_text"]
        s_none = arms_meta["none_text"]
        for fld in ("accuracy", "parent_mean_accuracy", "strict_valid_accuracy", "strict_valid_parent_mean_accuracy"):
            if not math.isclose(float(c_none[fld]), float(s_none[fld]), rel_tol=0.0, abs_tol=1e-9):
                raise ValueError(
                    f"eval_reference_ceilings.json none_text {fld} ({c_none[fld]}) != summary arms none_text {fld} ({s_none[fld]})"
                )

    recomp_v6 = compute_v6_eligibility(saved_boot, start_conditions_met=scm)
    if meta.get("v6_eligibility") != recomp_v6:
        raise ValueError(f"v6_eligibility mismatch: saved={meta.get('v6_eligibility')!r} vs recomputed={recomp_v6!r}")

    return {
        "verified": True,
        "protocol": PROTOCOL_VERSION,
        "gate_verdict_allowed": False,
        "model_key": mk,
        "task": task,
        "parents": len(rows),
        "m_bonferroni": m_bonf,
        "eligible_for_v6": recomp_v6["eligible_for_v6"],
        "parents_csv_sha256": csv_sha,
        "has_crlf": False,
    }


# ---------------------------------------------------------------------------
# Compact Colab execute_code payload emitter (zero secrets/tokens embedded)
# ---------------------------------------------------------------------------

def build_colab_payload_script(
    *,
    stage: str,
    model_key: str,
    model_dir: str,
    manifest: str,
    image_dir: str,
    out_dir: str = str(DEFAULT_OUT_ROOT),
    cache_dir: str = "/content/bt_cache",
    exp_id: str = DEFAULT_EXP_ID,
    task: str = "controlled_768",
    resolution: int = 768,
    split: str = "dev",
    splits: Sequence[str] | None = None,
    prereg_path: str | None = None,
    legacy_manifest: str | None = None,
    legacy_image_dir: str | None = None,
    num_adopted_pairs: int | None = None,
    force_diagnostic: bool = False,
    gen_batch_size: int = 1,
    eval_batch_size: int = 1,
    derangement_seed: int = DERANGEMENT_SEED,
    ridge_alpha: float = 1.0,
    prereq_mode: str = "standard",
    signals_only: bool = False,
    skip_ja_gen: bool = False,
    mapper_micro_batch: int = 4,
    full256_batch_size: int = 2,
    repo_root: str = "/content/beyond-tokens",
) -> str:
    """Emit a self-contained Colab execute_code script printing METRICS_JSON markers."""
    argv = [
        "--stage", stage,
        "--model-key", model_key,
        "--model-dir", model_dir,
        "--manifest", manifest,
        "--image-dir", image_dir,
        "--out-dir", out_dir,
        "--cache-dir", cache_dir,
        "--exp-id", exp_id,
    ]
    if stage == "preflight":
        argv += ["--resolution", str(int(resolution))]
    elif stage == "start-check":
        if legacy_manifest and legacy_image_dir:
            argv += ["--legacy-manifest", legacy_manifest, "--legacy-image-dir", legacy_image_dir]
    elif stage == "extract-and-generate":
        if prereq_mode not in ("standard", "bottleneck", "receiver-input", "direct-layer12"):
            raise ValueError(f"Unsupported prereq_mode: {prereq_mode!r}")
        argv += ["--task", task, "--gen-batch-size", str(int(gen_batch_size))]
        if splits:
            argv += ["--splits", *list(splits)]
        if prereq_mode != "standard":
            argv += ["--prereq-mode", prereq_mode]
            argv += ["--derangement-seed", str(int(derangement_seed))]
        if signals_only:
            argv += ["--signals-only"]
        if skip_ja_gen:
            argv += ["--skip-ja-gen"]
        if prereg_path:
            argv += ["--prereg-path", prereg_path]
        if num_adopted_pairs is not None:
            argv += ["--num-adopted-pairs", str(int(num_adopted_pairs))]
        if force_diagnostic:
            argv += ["--force-diagnostic"]
    elif stage == "train-and-eval":
        argv += [
            "--task", task, "--split", split,
            "--eval-batch-size", str(int(eval_batch_size)),
            "--gen-batch-size", str(int(gen_batch_size)),
        ]
        if prereg_path:
            argv += ["--prereg-path", prereg_path]
        if num_adopted_pairs is not None:
            argv += ["--num-adopted-pairs", str(int(num_adopted_pairs))]
        if force_diagnostic:
            argv += ["--force-diagnostic"]
    elif stage == "bottleneck-compare":
        argv += [
            "--task", task, "--split", split,
            "--eval-batch-size", str(int(eval_batch_size)),
            "--gen-batch-size", str(int(gen_batch_size)),
            "--derangement-seed", str(int(derangement_seed)),
            "--ridge-alpha", str(float(ridge_alpha)),
        ]
        if prereg_path:
            argv += ["--prereg-path", prereg_path]
        if force_diagnostic:
            argv += ["--force-diagnostic"]
    elif stage == "receiver-input-eval":
        argv += [
            "--task", task, "--split", split,
            "--eval-batch-size", str(int(eval_batch_size)),
            "--derangement-seed", str(int(derangement_seed)),
            "--ridge-alpha", str(float(ridge_alpha)),
        ]
        if prereg_path:
            argv += ["--prereg-path", prereg_path]
        if force_diagnostic:
            argv += ["--force-diagnostic"]
    elif stage == "direct-layer12-eval":
        argv += [
            "--task", task, "--split", split,
            "--gen-batch-size", str(int(gen_batch_size)),
            "--eval-batch-size", str(int(eval_batch_size)),
            "--mapper-micro-batch", str(int(mapper_micro_batch)),
            "--full256-batch-size", str(int(full256_batch_size)),
            "--derangement-seed", str(int(derangement_seed)),
        ]
        if prereg_path:
            argv += ["--prereg-path", prereg_path]
        if force_diagnostic:
            argv += ["--force-diagnostic"]
    else:
        raise ValueError(f"Unsupported payload stage: {stage!r}")

    argv_json = json.dumps(argv, ensure_ascii=False)
    repo_json = json.dumps(repo_root, ensure_ascii=False)
    return textwrap.dedent(f"""\
        import json, os, sys
        repo_root = {repo_json}
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)
        os.chdir(repo_root)
        from experiments.vision import colab_v5
        res = colab_v5.main({argv_json}, return_result=True)
        print("===METRICS_JSON_START===")
        print(json.dumps(res, ensure_ascii=False, allow_nan=False))
        print("===METRICS_JSON_END===")
    """)


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------

def main(argv: Sequence[str] | None = None, *, return_result: bool = False) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--stage",
        choices=(
            "preflight", "start-check", "extract-and-generate",
            "train-and-eval", "bottleneck-compare", "receiver-input-eval",
            "direct-layer12-eval", "print-derangement-sha", "emit-payload",
        ),
    )
    mode.add_argument("--verify", type=_non_empty_path)
    parser.add_argument("--exp-id", default=DEFAULT_EXP_ID)
    parser.add_argument("--model-key", choices=("gemma4_12b", "qwen38_27b"), default="gemma4_12b")
    parser.add_argument("--model-dir", type=_non_empty_path, default=None)
    parser.add_argument("--models-json", type=_non_empty_path, default=DEFAULT_MODELS_JSON)
    parser.add_argument("--manifest", type=_non_empty_path, default=None)
    parser.add_argument("--image-dir", type=_non_empty_path, default=None)
    parser.add_argument("--out-dir", type=_non_empty_path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--cache-dir", type=_non_empty_path, default=Path("/content/bt_cache"))
    parser.add_argument("--resolution", type=int, choices=(448, 768), default=768)
    parser.add_argument("--task", default="controlled_768")
    parser.add_argument("--splits", nargs="+", choices=SPLITS, default=None)
    parser.add_argument("--split", choices=("dev", "v5_eval"), default="dev")
    parser.add_argument("--prereg-path", type=_non_empty_path, default=None)
    parser.add_argument("--legacy-manifest", type=_non_empty_path, default=None)
    parser.add_argument("--legacy-image-dir", type=_non_empty_path, default=None)
    parser.add_argument("--num-adopted-pairs", type=int, default=None)
    parser.add_argument("--gen-batch-size", type=_positive_int, default=1)
    parser.add_argument("--eval-batch-size", type=_positive_int, default=1)
    parser.add_argument("--derangement-seed", type=int, default=DERANGEMENT_SEED)
    parser.add_argument("--ridge-alpha", type=float, default=1.0)
    parser.add_argument("--prereq-mode", choices=("standard", "bottleneck", "receiver-input", "direct-layer12"), default="standard")
    parser.add_argument("--signals-only", action="store_true")
    parser.add_argument("--skip-ja-gen", action="store_true")
    parser.add_argument("--mapper-micro-batch", type=_positive_int, default=4)
    parser.add_argument("--full256-batch-size", type=_positive_int, default=2)
    parser.add_argument("--force-diagnostic", action="store_true")
    parser.add_argument("--skip-shard-hash", action="store_true")
    parser.add_argument(
        "--payload-stage",
        choices=(
            "preflight", "start-check", "extract-and-generate",
            "train-and-eval", "bottleneck-compare", "receiver-input-eval",
            "direct-layer12-eval",
        ),
        default="preflight",
    )
    parser.add_argument("--repo-root", default="/content/beyond-tokens")
    args = parser.parse_args(argv)

    if args.verify is not None:
        if args.manifest is None:
            parser.error("--manifest is required for --verify")
        res = verify_colab_summary(
            args.verify,
            manifest_path=args.manifest,
            models_json_path=args.models_json,
        )
    elif args.stage == "emit-payload":
        args.manifest = args.manifest or DEFAULT_MANIFEST
        script = build_colab_payload_script(
            stage=args.payload_stage,
            model_key=args.model_key,
            model_dir=str(args.model_dir or f"/content/models/{args.model_key}"),
            manifest=str(args.manifest),
            image_dir=str(args.image_dir or "/content/colab_v5_images"),
            out_dir=str(args.out_dir),
            cache_dir=str(args.cache_dir),
            exp_id=args.exp_id,
            task=args.task,
            resolution=args.resolution,
            split=args.split,
            splits=args.splits,
            prereg_path=str(args.prereg_path) if args.prereg_path else None,
            legacy_manifest=str(args.legacy_manifest) if args.legacy_manifest else None,
            legacy_image_dir=str(args.legacy_image_dir) if args.legacy_image_dir else None,
            num_adopted_pairs=args.num_adopted_pairs,
            force_diagnostic=args.force_diagnostic,
            gen_batch_size=args.gen_batch_size,
            eval_batch_size=args.eval_batch_size,
            derangement_seed=args.derangement_seed,
            ridge_alpha=args.ridge_alpha,
            prereq_mode=args.prereq_mode,
            signals_only=args.signals_only,
            skip_ja_gen=args.skip_ja_gen,
            mapper_micro_batch=args.mapper_micro_batch,
            full256_batch_size=args.full256_batch_size,
            repo_root=args.repo_root,
        )
        print(script, end="")
        res = {"emitted": True, "payload_stage": args.payload_stage}
        if return_result:
            return res
        return res
    elif args.stage == "preflight":
        args.manifest = args.manifest or DEFAULT_MANIFEST
        if args.model_dir is None:
            parser.error("--model-dir is required for --stage preflight")
        res = _run_preflight(args)
    elif args.stage == "start-check":
        args.manifest = args.manifest or DEFAULT_MANIFEST
        if args.model_dir is None or args.image_dir is None:
            parser.error("--model-dir and --image-dir are required for --stage start-check")
        res = _run_start_check(args)
    elif args.stage == "extract-and-generate":
        args.manifest = args.manifest or DEFAULT_MANIFEST
        if args.model_dir is None or args.image_dir is None:
            parser.error("--model-dir and --image-dir are required for --stage extract-and-generate")
        res = _run_extract_and_generate(args)
    elif args.stage == "print-derangement-sha":
        args.manifest = args.manifest or DEFAULT_MANIFEST
        res = _run_print_derangement_sha(args)
    elif args.stage == "bottleneck-compare":
        args.manifest = args.manifest or DEFAULT_MANIFEST
        if args.model_dir is None:
            parser.error("--model-dir is required for --stage bottleneck-compare")
        res = _run_bottleneck_compare(args)
    elif args.stage == "receiver-input-eval":
        args.manifest = args.manifest or DEFAULT_MANIFEST
        if args.model_dir is None:
            parser.error("--model-dir is required for --stage receiver-input-eval")
        res = _run_receiver_input_eval(args)
    elif args.stage == "direct-layer12-eval":
        args.manifest = args.manifest or DEFAULT_MANIFEST
        if args.model_dir is None or args.image_dir is None:
            parser.error("--model-dir and --image-dir are required for --stage direct-layer12-eval")
        res = _run_direct_layer12_eval(args)
    else:
        args.manifest = args.manifest or DEFAULT_MANIFEST
        if args.model_dir is None:
            parser.error("--model-dir is required for --stage train-and-eval")
        res = _run_train_and_eval(args)

    if not return_result:
        print(json.dumps(res, indent=2, ensure_ascii=False, allow_nan=False))
    return res


if __name__ == "__main__":
    main()
