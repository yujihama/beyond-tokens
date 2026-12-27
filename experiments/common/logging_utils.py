"""Template-compliant JSONL loggers for message and trial records."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
MESSAGE_TEMPLATE_PATH = REPO_ROOT / "protocol" / "message_template.jsonl"
TRIAL_TEMPLATE_PATH = REPO_ROOT / "protocol" / "trial_template.jsonl"


def _load_template(path: Path) -> dict[str, Any]:
    lines = path.read_text(encoding="utf-8").splitlines()
    if len(lines) != 1:
        raise ValueError(f"Expected exactly 1 line in template {path}, got {len(lines)}.")
    obj = json.loads(lines[0])
    if not isinstance(obj, dict):
        raise ValueError(f"Template {path} must contain a JSON object.")
    return obj


MESSAGE_TEMPLATE = _load_template(MESSAGE_TEMPLATE_PATH)
TRIAL_TEMPLATE = _load_template(TRIAL_TEMPLATE_PATH)
FACT_REVIEW_KEYS = frozenset(MESSAGE_TEMPLATE["fact_review"].keys())
MESSAGE_KEYS = frozenset(MESSAGE_TEMPLATE.keys())
TRIAL_KEYS = frozenset(TRIAL_TEMPLATE.keys())


def utc_now_iso() -> str:
    """Return ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).isoformat()


def make_message_record(fact_review: dict[str, Any] | None = None, **fields: Any) -> dict[str, Any]:
    """Build a record matching protocol/message_template.jsonl."""
    unknown = set(fields) - MESSAGE_KEYS
    if unknown:
        raise ValueError(f"Unknown message record fields: {sorted(unknown)}")
    rec = {k: None for k in MESSAGE_TEMPLATE}
    rec["record_type"] = "message"
    rec.update(fields)
    fr = {k: None for k in MESSAGE_TEMPLATE["fact_review"]}
    if fact_review is not None:
        unknown_fr = set(fact_review) - FACT_REVIEW_KEYS
        if unknown_fr:
            raise ValueError(f"Unknown fact_review fields: {sorted(unknown_fr)}")
        fr.update(fact_review)
    rec["fact_review"] = fr
    return rec


def make_trial_record(**fields: Any) -> dict[str, Any]:
    """Build a record matching protocol/trial_template.jsonl."""
    unknown = set(fields) - TRIAL_KEYS
    if unknown:
        raise ValueError(f"Unknown trial record fields: {sorted(unknown)}")
    rec = {k: None for k in TRIAL_TEMPLATE}
    rec["record_type"] = "trial"
    rec["recorded_at"] = utc_now_iso()
    rec.update(fields)
    return rec


class JsonlWriter:
    """Append or overwrite JSONL files with strict no-blank-line dict enforcement."""

    def __init__(self, path: str | Path, mode: str = "w", fsync: bool = False) -> None:
        if mode not in {"w", "a", "x"}:
            raise ValueError(f"Unsupported mode: {mode!r}")
        self.path = Path(path)
        self.mode = mode
        self.fsync = fsync
        self._fp = None
        self.count = 0

    def open(self) -> "JsonlWriter":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fp = self.path.open(self.mode, encoding="utf-8", newline="\n")
        return self

    def write(self, record: dict[str, Any]) -> None:
        if not isinstance(record, dict):
            raise TypeError(f"JSONL record must be dict, got {type(record).__name__}.")
        if self._fp is None:
            raise RuntimeError("JsonlWriter is not open.")
        line = json.dumps(record, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        self._fp.write(line + "\n")
        self.count += 1
        if self.fsync:
            self._fp.flush()

    def write_all(self, records) -> None:
        for rec in records:
            self.write(rec)

    def close(self) -> None:
        if self._fp is not None:
            self._fp.close()
            self._fp = None

    def __enter__(self) -> "JsonlWriter":
        return self.open()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def validate_jsonl_file(path: str | Path, required_keys: set[str] | frozenset[str] | None = None) -> int:
    """Verify every line parses as a JSON object with no blank lines."""
    p = Path(path)
    raw = p.read_text(encoding="utf-8")
    if not raw:
        return 0
    lines = raw.splitlines()
    for idx, line in enumerate(lines, 1):
        if not line.strip():
            raise ValueError(f"Blank line in {p} at line {idx}.")
        obj = json.loads(line)
        if not isinstance(obj, dict):
            raise ValueError(f"Line {idx} in {p} is not a JSON object.")
        if required_keys is not None:
            missing = required_keys - set(obj.keys())
            if missing:
                raise ValueError(f"Line {idx} in {p} missing keys: {sorted(missing)}")
    return len(lines)


def write_json(path: str | Path, data: Any, indent: int = 2) -> None:
    """Write strictly valid JSON (allow_nan=False) encoded as UTF-8."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, ensure_ascii=False, indent=indent, allow_nan=False) + "\n"
    p.write_text(text, encoding="utf-8", newline="\n")
