"""Run local Qwen receiver screening; never update the experiment tracker."""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.common.gpu_lock import gpu_lock
from .cases import build_cases, case_digest, compare, SEEDS, N_PARENTS
from .inference import MODELS, run_model


def check_capacity(names, total_bytes: int) -> None:
    for name in names:
        if MODELS[name]["bf16_weight_bytes"] > 0.85 * total_bytes:
            raise RuntimeError(f"{name} weights alone exceed 85% of GPU memory. "
                               "Omit the optional model or use a larger GPU.")


def _non_empty_path(value: str) -> Path:
    if not value.strip():
        raise argparse.ArgumentTypeError("Path argument must not be empty")
    return Path(value)


def run(paths, out_dir: Path, batch_size: int, cases, summary):
    import torch

    if out_dir.exists() or out_dir.is_symlink():
        raise FileExistsError(out_dir)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A BF16-capable CUDA device is required for model screening")
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    predictions = {}
    metadata = {}
    with TemporaryDirectory(dir=out_dir.parent, prefix=".screen-") as temp:
        stage = Path(temp)
        with gpu_lock(label="model_screening"):
            check_capacity(paths, torch.cuda.get_device_properties(0).total_memory)
            for name, root in paths.items():
                print(f"Evaluating {MODELS[name]['repo']}", flush=True)
                try:
                    rows, metadata[name] = run_model(name, root, cases, batch_size)
                finally:
                    gc.collect()
                    torch.cuda.empty_cache()
                predictions[name] = [r["predicted"] for r in rows]
                with (stage / f"{name}.jsonl").open("x", encoding="utf-8") as stream:
                    for row in rows:
                        stream.write(json.dumps(row, allow_nan=False) + "\n")
        report = dict(summary, models=metadata, results=compare(cases, predictions))
        (stage / "summary.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
        )
        if out_dir.exists() or out_dir.is_symlink():
            raise FileExistsError(out_dir)
        stage.rename(out_dir)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Generate only the development cases")
    parser.add_argument("--baseline", type=_non_empty_path, help=MODELS["baseline"]["repo"])
    parser.add_argument("--qwen4b", type=_non_empty_path, help=MODELS["4b"]["repo"])
    parser.add_argument("--qwen8b", type=_non_empty_path, help=MODELS["8b"]["repo"] + " (optional)")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--out-dir", type=_non_empty_path)
    args = parser.parse_args(argv)
    if args.check and any((args.out_dir, args.baseline, args.qwen4b, args.qwen8b)):
        parser.error("--check does not load models or write scores")
    if not args.check and not all((args.out_dir, args.baseline, args.qwen4b)):
        parser.error("Specify --check or provide --baseline, --qwen4b and --out-dir")
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    cases = build_cases()
    summary = dict(protocol="receiver_dev_v1", gate_verdict_allowed=False, seeds=SEEDS,
                   parents_per_study=N_PARENTS, prompts_per_model=len(cases),
                   cases_sha256=case_digest(cases))
    if args.check:
        print(json.dumps(summary, indent=2))
        return
    paths = {"baseline": args.baseline, "4b": args.qwen4b}
    if args.qwen8b:
        paths["8b"] = args.qwen8b
    report = run(paths, args.out_dir, args.batch_size, cases, summary)
    print(json.dumps(report["results"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
