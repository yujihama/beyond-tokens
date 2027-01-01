"""Unit tests for V5-07 v4 dataset builder, regimes, stimulus v3, and reconstruction."""
from __future__ import annotations

from collections import Counter
import itertools
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image, ImageOps

from experiments.vision import colab_dataset as cd
from experiments.vision import preflight


def _make_synthetic_rgb(side: int = 800, *, offset: int = 0) -> Image.Image:
    yi, xi = np.mgrid[0:side, 0:side]
    yy, xx = yi.astype(np.float32), xi.astype(np.float32)
    arr = np.zeros((side, side, 3), dtype=np.uint8)
    arr[..., 0] = np.clip(45 + (xx * 170.0 / side) + ((yy * 2 + offset * 7) % 31), 0, 255).astype(np.uint8)
    arr[..., 1] = np.clip(55 + (yy * 150.0 / side) + ((xx * 3 + offset * 11) % 29), 0, 255).astype(np.uint8)
    arr[..., 2] = np.clip(65 + ((xx + yy) * 80.0 / side) + ((xi ^ yi) % 23) + (offset % 17), 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


class TestPortablePathsAndAuditHelpers(unittest.TestCase):
    def test_portable_path_label_hides_user_home_and_keeps_repo_relative(self) -> None:
        home_p = Path.home() / ".cache" / "beyond-tokens-vision-data" / "colab_v5_v4"
        self.assertEqual(cd._portable_path_label(home_p), "~/.cache/beyond-tokens-vision-data/colab_v5_v4")
        self.assertNotIn(Path.home().name, cd._portable_path_label(home_p / "commons_metadata_cache.json"))
        repo_p = cd.REPO_ROOT / "experiments" / "vision" / "v5_colab_v4_manifest.json"
        self.assertEqual(cd._portable_path_label(repo_p), "experiments/vision/v5_colab_v4_manifest.json")
        self.assertEqual(cd._portable_path_label(Path("/content/colab_v5_v4")), "/content/colab_v5_v4")

    def test_unknown_artist_and_unseen_shortcut_audit_helpers(self) -> None:
        parents = [
            {"split": "train", "artist": ""}, {"split": "train", "artist": "A"},
            {"split": "v5_eval", "artist": "  "}, {"split": "dev", "artist": "B"},
        ]
        counts = cd.compute_unknown_artist_parents_by_split(
            parents, lambda e: cd._normalize_artist_key(str(e.get("artist") or "")), ["smoke", "train", "dev", "v5_eval"],
        )
        self.assertEqual(counts, {"smoke": 0, "train": 1, "dev": 0, "v5_eval": 1})

        def _ora(winners):
            return {f: {"argmax": winners[f]} for f in cd.FEATURES}

        entries = [
            {"split": "v5_eval", "task": "controlled_768", "child_id": "p0_c768", "brightness_second_quadrant": "top_left",
             "oracles": _ora({"redness": "top_left", "brightness": "top_right", "contrast": "top_left", "detail": "bottom_left"})},
            {"split": "v5_eval", "task": "controlled_768", "child_id": "p1_c768", "brightness_second_quadrant": "top_left",
             "oracles": _ora({"redness": "bottom_right", "brightness": "bottom_left", "contrast": "top_left", "detail": "top_right"})},
            {"split": "v5_eval", "task": "controlled_768", "child_id": "p2_c768", "brightness_second_quadrant": "bottom_right",
             "oracles": _ora({"redness": "top_left", "brightness": "top_left", "contrast": "top_right", "detail": "bottom_right"})},
        ]
        audit = cd.compute_unseen_512_brightness_second_shortcut_audit(entries)
        self.assertEqual(audit["images"], 3)
        self.assertEqual(audit["gold_quadrant_counts"], {"top_left": 2, "top_right": 0, "bottom_left": 0, "bottom_right": 1})
        self.assertEqual(audit["majority_quadrant"], "top_left")
        self.assertAlmostEqual(audit["majority_quadrant_accuracy"], 2 / 3)
        self.assertEqual(audit["predict_top1_feature_winner_counts"], {"redness": 1, "brightness": 0, "contrast": 2, "detail": 1})
        self.assertEqual(audit["pair_count"], 0)
        self.assertFalse(audit["pair_balanced_per_quadrant"])


class TestQueriesAndRegimeGenerators(unittest.TestCase):
    def test_search_queries_v4_has_50_plus_unique_per_stratum(self) -> None:
        for stratum in cd.STRATA:
            qs = cd.SEARCH_QUERIES_V4[stratum]
            self.assertGreaterEqual(len(qs), 50, stratum)
            self.assertEqual(len(qs), len(set(qs)), f"Duplicate query in {stratum}")

    def test_shared_pair_assignments_exact_uniformity_and_all_pairs(self) -> None:
        with self.assertRaises(ValueError):
            cd.generate_shared_pair_assignments(6, seed=1)
        perms = cd.generate_shared_pair_assignments(24, seed=42)
        self.assertEqual(len(perms), 24)
        pair_counts: Counter[tuple[str, str]] = Counter()
        for p in perms:
            self.assertEqual(len(set(p.values())), 3, f"Expected 3 distinct quadrants: {p}")
            by_q: dict[str, list[str]] = {}
            for f, q in p.items():
                by_q.setdefault(q, []).append(f)
            shared = [tuple(sorted(fs)) for fs in by_q.values() if len(fs) == 2]
            self.assertEqual(len(shared), 1, f"Expected exactly 1 shared pair: {p}")
            pair_counts[shared[0]] += 1
        for feat in cd.FEATURES:
            self.assertEqual(
                Counter(p[feat] for p in perms),
                {q: 6 for q in cd.QUADRANTS},
            )
        expected_pairs = set(itertools.combinations(sorted(cd.FEATURES), 2))
        self.assertEqual(set(pair_counts.keys()), expected_pairs)
        self.assertTrue(all(v == 4 for v in pair_counts.values()), pair_counts)

    def test_regime_assignments_match_all_v4_split_tier_cells(self) -> None:
        with self.assertRaises(ValueError):
            cd.generate_regime_assignments(12, seed=1)
        for split_name, tiers_map in cd.SPLIT_TIER_STRATUM_TARGETS_V4.items():
            for tier_name, st_map in tiers_map.items():
                n = sum(st_map.values())
                self.assertEqual(n % 8, 0, f"{split_name}/{tier_name}={n}")
                assignments = cd.generate_regime_assignments(n, seed=2027)
                self.assertEqual(len(assignments), n)
                self.assertEqual(
                    Counter(reg for reg, _ in assignments),
                    {"bijection": n // 2, "shared_pair": n // 2},
                )
                for reg in ("bijection", "shared_pair"):
                    perms = [p for r, p in assignments if r == reg]
                    for p in perms:
                        self.assertEqual(len(set(p.values())), 4 if reg == "bijection" else 3)
                    for feat in cd.FEATURES:
                        self.assertEqual(
                            Counter(p[feat] for p in perms),
                            {q: n // 8 for q in cd.QUADRANTS},
                            f"{split_name}/{tier_name}/{reg}/{feat}",
                        )


class TestStimulusV3AndBri2Alt(unittest.TestCase):
    def test_brightness_rank_info_exact_tie_detection(self) -> None:
        arr = np.zeros((4, 4, 3), dtype=np.uint8)
        arr[:2, :2] = 200  # TL highest
        arr[:2, 2:] = 100  # TR tied 2nd
        arr[2:, :2] = 100  # BL tied 2nd
        arr[2:, 2:] = 20   # BR lowest
        info = cd.brightness_rank_info_from_arr(arr)
        self.assertFalse(info["rank1_tie"])
        self.assertTrue(info["rank2_tie"])
        self.assertIsNone(info["second_quadrant"])
        self.assertEqual(info["top2_minus_top3"], 0.0)

        arr[2:, :2] = 60  # Break rank-2 tie
        info2 = cd.brightness_rank_info_from_arr(arr)
        self.assertFalse(info2["rank2_tie"])
        self.assertEqual(info2["second_quadrant"], "top_right")
        self.assertAlmostEqual(info2["top2_minus_top3"], 40.0 / 255.0, places=12)
        oracle2 = preflight.quadrant_pixel_features(arr, allowed_sides=None)
        info2_o = cd.brightness_rank_info_from_oracle(oracle2)
        self.assertEqual(info2_o["second_quadrant"], "top_right")
        self.assertAlmostEqual(info2_o["top2_minus_top3"], info2["top2_minus_top3"], places=12)

    def test_solver_v3_handles_bijection_and_all_six_shared_pairs(self) -> None:
        base = _make_synthetic_rgb(side=768, offset=5)
        cases: list[tuple[str, str, dict[str, str]]] = [
            (
                "bijection",
                "tier1_subtle",
                {
                    "redness": "top_left",
                    "brightness": "top_right",
                    "contrast": "bottom_left",
                    "detail": "bottom_right",
                },
            ),
        ]
        for idx, (a, b) in enumerate(itertools.combinations(cd.FEATURES, 2)):
            rem = [f for f in cd.FEATURES if f not in (a, b)]
            perm = {a: "top_left", b: "top_left", rem[0]: "top_right", rem[1]: "bottom_left"}
            cases.append((f"shared_{a}_{b}", cd.TIER_NAMES[idx % 3], perm))

        for label, tier, perm in cases:
            img, oracle, meta = cd.build_controlled_stimulus(
                base,
                perm,
                tier,
                f"P_test_{label}",
                seed=777,
                stimulus_version="v3",
                min_bri2_margin=cd.BRI2_MIN_MARGIN_PRIMARY,
            )
            arr = np.asarray(img, dtype=np.uint8)
            ok, _ = cd._check_controlled_oracle(oracle, perm, cd.MARGIN_TIERS_V2[tier])
            self.assertTrue(ok, f"Oracle check failed for {label}: {oracle}")
            self.assertEqual(set(oracle.keys()), set(cd.FEATURES))
            for f in cd.FEATURES:
                self.assertEqual(set(oracle[f].keys()), {"values", "argmax", "tie", "top1_minus_top2"})
            bri2 = cd.brightness_rank_info_from_arr(arr)
            self.assertFalse(bri2["rank2_tie"], label)
            self.assertGreaterEqual(bri2["top2_minus_top3"], cd.BRI2_MIN_MARGIN_PRIMARY, label)
            self.assertEqual(meta["brightness_second_quadrant"], bri2["second_quadrant"])

            # Synthesize bri2_alt switching brightness 2nd place while preserving all 4 top-1 argmaxes.
            q_bri1 = perm["brightness"]
            q_bri2_prim = bri2["second_quadrant"]
            q_alt = next(q for q in cd.QUADRANTS if q not in (q_bri1, q_bri2_prim))
            alt_img, alt_oracle, alt_meta = cd.build_controlled_stimulus(
                base,
                perm,
                tier,
                f"P_test_{label}",
                seed=777,
                stimulus_version="v3",
                min_bri2_margin=cd.BRI2_MIN_MARGIN_ALT,
                target_bri2_quadrant=q_alt,
            )
            alt_arr = np.asarray(alt_img, dtype=np.uint8)
            ok_alt, _ = cd._check_controlled_oracle(alt_oracle, perm, cd.MARGIN_TIERS_V2[tier])
            self.assertTrue(ok_alt, f"Alt oracle failed for {label}")
            for f in cd.FEATURES:
                self.assertEqual(alt_oracle[f]["argmax"], oracle[f]["argmax"], f"{label}:{f}")
            alt_bri2 = cd.brightness_rank_info_from_arr(alt_arr)
            self.assertFalse(alt_bri2["rank2_tie"], label)
            self.assertEqual(alt_bri2["second_quadrant"], q_alt, label)
            self.assertNotEqual(alt_bri2["second_quadrant"], q_bri2_prim, label)
            self.assertGreaterEqual(alt_bri2["top2_minus_top3"], cd.BRI2_MIN_MARGIN_ALT, label)
            self.assertEqual(alt_meta["target_bri2_quadrant"], q_alt)

    def test_select_bri2_alt_pairs_exact_balance(self) -> None:
        cands = []
        idx = 0
        for reg in cd.WINNER_REGIMES:
            for q2_idx, q2 in enumerate(cd.QUADRANTS):
                for st in cd.STRATA:
                    for tr in cd.TIER_NAMES:
                        for rep in range(2):
                            q1 = cd.QUADRANTS[(q2_idx + 1 + rep) % 4]
                            cands.append(
                                {
                                    "parent_id": f"P_{idx:03d}",
                                    "winner_regime": reg,
                                    "stratum": st,
                                    "margin_tier": tr,
                                    "bri1": q1,
                                    "bri2": q2,
                                }
                            )
                            idx += 1
        selected = cd._select_bri2_alt_pairs_v4(cands, seed=20270101, pair_count=64)
        self.assertEqual(len(selected), 64)
        self.assertEqual(len({s["parent_id"] for s in selected}), 64)
        self.assertEqual(Counter(s["winner_regime"] for s in selected), {"bijection": 32, "shared_pair": 32})
        self.assertEqual(Counter(s["bri2"] for s in selected), {q: 16 for q in cd.QUADRANTS})
        self.assertEqual(Counter(s["target_bri2_quadrant"] for s in selected), {q: 16 for q in cd.QUADRANTS})
        for s in selected:
            self.assertNotEqual(s["target_bri2_quadrant"], s["bri2"])
            self.assertNotEqual(s["target_bri2_quadrant"], s["bri1"])


class TestV4HistoricalExclusion(unittest.TestCase):
    def test_loads_all_951_unique_historical_pageids_from_repo_manifests(self) -> None:
        hist = cd.load_all_historical_records_v4(
            v1_cache_root=None, v2_cache_root=None, v3_cache_root=None
        )
        self.assertEqual(len(hist["all_pageids"]), 951)
        self.assertEqual(len(hist["per_study_pageids"]["v5_initial"]), 384)
        self.assertEqual(len(hist["per_study_pageids"]["v5_colab_v1"]), 416)
        self.assertEqual(len(hist["per_study_pageids"]["v5_colab_v2"]), 416)
        self.assertEqual(len(hist["per_study_pageids"]["v5_colab_v3"]), 416)
        self.assertGreater(len(hist["all_raw_sha256"]), 900)
        self.assertGreater(len(hist["all_srgb_448_sha256"]), 576)
        self.assertGreater(len(hist["all_srgb_768_sha256"]), 600)

    def test_v4_blocks_every_historical_link_even_for_non_eval(self) -> None:
        records = [
            {"wikimedia_pageid": 100, "title": "File:Historical Gallery Room MET DT100.jpg"},
            {"wikimedia_pageid": 101, "title": "File:Alt unlinked name.jpg"},  # other_versions -> 100
            {"wikimedia_pageid": 102, "title": "File:Historical Gallery Room MET DP200.jpg"},  # accession+stem -> 100
            {"wikimedia_pageid": 103, "title": "File:Separate upload same artist.jpg"},  # adj pageid -> 100
            {"wikimedia_pageid": 900, "title": "File:Brand new park bench photo.jpg"},  # clean
            {"wikimedia_pageid": 901, "title": "File:Brand new park bench photo, cropped.jpg"},  # cluster with 900
        ]
        meta = {
            "100": {"wikitext": "{{Artwork|accession number=11.22.33}}", "extmetadata": {"Artist": "Jane Doe"}},
            "101": {"wikitext": "{{Information|other versions={{Cropped|File:Historical Gallery Room MET DT100.jpg}}}}", "extmetadata": {}},
            "102": {"wikitext": "{{Artwork|accession number=11.22.33}}", "extmetadata": {}},
            "103": {"wikitext": "", "extmetadata": {"Artist": "Jane Doe"}},
            "900": {"wikitext": "", "extmetadata": {"Artist": "Fresh Shooter"}},
            "901": {"wikitext": "{{Information|other versions={{Cropped|File:Brand new park bench photo.jpg}}}}", "extmetadata": {}},
        }
        info = cd.build_dedup_clusters(records, meta, adjacent_pageid_gap=100)
        n2c = info["node_to_cluster"]
        roles = {n2c["pid:100"]: {"hist_all"}}
        for blocked_pid in (100, 101, 102, 103):
            ok, reason = cd._check_v4_candidate_cluster_eligibility(
                blocked_pid, n2c[f"pid:{blocked_pid}"], roles, used_clusters=set()
            )
            self.assertFalse(ok, f"pid={blocked_pid} must be blocked")
            self.assertEqual(reason, "linked_to_historical_951")

        ok900, _ = cd._check_v4_candidate_cluster_eligibility(900, n2c["pid:900"], roles, used_clusters=set())
        self.assertTrue(ok900)
        ok901, reason901 = cd._check_v4_candidate_cluster_eligibility(
            901, n2c["pid:901"], roles, used_clusters={n2c["pid:900"]}
        )
        self.assertFalse(ok901)
        self.assertEqual(reason901, "cluster_already_used_in_v4")

    def test_seed_commons_cache_readonly_preserves_source_and_skips_unverified(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            seed_p = Path(tmp) / "seed.json"
            dst_p = Path(tmp) / "dst.json"
            seed_payload = {
                "schema_version": 1,
                "pages": {
                    "1": {
                        "pageid": 1,
                        "title": "File:Good.jpg",
                        "missing": False,
                        "has_revisions_content": True,
                        "has_imageinfo_extmetadata": True,
                        "wikitext": "",
                        "extmetadata": {},
                    },
                    "2": {
                        "pageid": 2,
                        "title": "File:LegacyEmpty.jpg",
                        "missing": False,
                        "wikitext": "",
                        "extmetadata": {},
                    },
                    "3": {
                        "pageid": 3,
                        "title": "File:Err.jpg",
                        "missing": False,
                        "fetch_error": "http 503",
                        "has_revisions_content": False,
                        "has_imageinfo_extmetadata": False,
                        "wikitext": "",
                        "extmetadata": {},
                    },
                },
            }
            seed_bytes = (json.dumps(seed_payload, indent=2) + "\n").encode("utf-8")
            seed_p.write_bytes(seed_bytes)

            copied = cd._seed_commons_metadata_cache_readonly(seed_p, dst_p)
            self.assertEqual(copied, 1)
            self.assertEqual(seed_p.read_bytes(), seed_bytes)
            dst_data = json.loads(dst_p.read_text(encoding="utf-8"))
            self.assertEqual(dst_data["schema_version"], 2)
            self.assertEqual(list(dst_data["pages"].keys()), ["1"])


class TestReconstructV4Manifest(unittest.TestCase):
    def _build_v4_fixture(self, root: Path) -> tuple[Path, Path]:
        seed = 2027019999
        raw_dir = root / "raw_src"
        build_dir = root / "build_src"
        raw_dir.mkdir(parents=True, exist_ok=True)

        specs = [
            {
                "split": "smoke",
                "stratum": "indoor",
                "parent_id": "P_c5v4_smoke_indoor_000",
                "pageid": 91001,
                "regime": "bijection",
                "tier": "tier1_subtle",
                "perm": {"redness": "top_left", "brightness": "top_right", "contrast": "bottom_left", "detail": "bottom_right"},
                "offset": 1,
                "with_448": False,
                "with_bri2_alt": False,
            },
            {
                "split": "train",
                "stratum": "street",
                "parent_id": "P_c5v4_train_street_000",
                "pageid": 91002,
                "regime": "shared_pair",
                "tier": "tier2_moderate",
                "perm": {"redness": "top_left", "brightness": "top_left", "contrast": "bottom_left", "detail": "bottom_right"},
                "offset": 11,
                "with_448": False,
                "with_bri2_alt": False,
            },
            {
                "split": "dev",
                "stratum": "nature",
                "parent_id": "P_c5v4_dev_nature_000",
                "pageid": 91003,
                "regime": "bijection",
                "tier": "tier1_subtle",
                "perm": {"redness": "bottom_right", "brightness": "top_left", "contrast": "top_right", "detail": "bottom_left"},
                "offset": 23,
                "with_448": True,
                "with_bri2_alt": False,
            },
            {
                "split": "v5_eval",
                "stratum": "indoor",
                "parent_id": "P_c5v4_v5_eval_indoor_000",
                "pageid": 91004,
                "regime": "shared_pair",
                "tier": "tier3_clear",
                "perm": {"redness": "top_right", "brightness": "bottom_left", "contrast": "top_left", "detail": "top_left"},
                "offset": 37,
                "with_448": False,
                "with_bri2_alt": True,
            },
        ]

        entries: list[dict[str, object]] = []
        rgb_map: dict[str, dict[str, dict[str, str]]] = {
            "smoke": {}, "train": {}, "dev": {}, "v5_eval": {},
        }
        for sp in specs:
            raw_path = raw_dir / f"{sp['stratum']}_{sp['pageid']}.png"
            raw_img = _make_synthetic_rgb(side=800, offset=int(sp["offset"]))
            cd._save_lossless_png(raw_img, raw_path)
            raw_sha = cd._sha256_file(raw_path)

            crop_sq = cd.load_validated_srgb_rgb(raw_path, side=None, min_side=768)
            nat_768 = crop_sq.resize((768, 768), Image.Resampling.BICUBIC)
            nat_rel = f"natural_768/{sp['parent_id']}_n768.png"
            nat_sha = cd._save_lossless_png(nat_768, build_dir / nat_rel)
            nat_arr = np.asarray(nat_768, dtype=np.uint8)
            nat_rgb_sha = cd._sha256_bytes(nat_arr.tobytes())
            nat_oracle = preflight.quadrant_pixel_features(nat_arr)
            nat_bri2 = cd.brightness_rank_info_from_arr(nat_arr)

            base_meta = {
                "parent_id": sp["parent_id"],
                "split": sp["split"],
                "stratum": sp["stratum"],
                "margin_tier": sp["tier"],
                "winner_regime": sp["regime"],
                "wikimedia_pageid": sp["pageid"],
                "raw_file_sha256": raw_sha,
                "download_url": f"https://example.invalid/{sp['pageid']}.png",
                "download_kind": "original",
                "mime": "image/png",
                "mirrored": False,
                "dataset_version": "v4",
                "stimulus_version": "v3",
            }
            entries.append(
                {
                    **base_meta,
                    "child_id": f"{sp['parent_id']}_n768",
                    "task": "natural_768",
                    "relpath": nat_rel,
                    "png_sha256": nat_sha,
                    "rgb_sha256": nat_rgb_sha,
                    "is_derived": False,
                    "counts_as_independent_parent": True,
                    "paired_primary_child_id": None,
                    "brightness_second_quadrant": nat_bri2["second_quadrant"],
                    "brightness_top2_minus_top3": nat_bri2["top2_minus_top3"],
                    "edit_meta": None,
                    "oracles": nat_oracle,
                }
            )
            rgb_map[str(sp["split"])].setdefault("natural_768", {})[f"{sp['parent_id']}_n768"] = nat_rgb_sha

            ctrl_768, ctrl_oracle, ctrl_meta = cd.build_controlled_stimulus(
                nat_768,
                dict(sp["perm"]),
                str(sp["tier"]),
                str(sp["parent_id"]),
                seed,
                stimulus_version="v3",
                min_bri2_margin=cd.BRI2_MIN_MARGIN_PRIMARY,
            )
            ctrl_rel = f"controlled_768/{sp['parent_id']}_c768.png"
            ctrl_sha = cd._save_lossless_png(ctrl_768, build_dir / ctrl_rel)
            ctrl_arr = np.asarray(ctrl_768, dtype=np.uint8)
            ctrl_rgb_sha = cd._sha256_bytes(ctrl_arr.tobytes())
            ctrl_bri2 = cd.brightness_rank_info_from_arr(ctrl_arr)
            entries.append(
                {
                    **base_meta,
                    "child_id": f"{sp['parent_id']}_c768",
                    "task": "controlled_768",
                    "relpath": ctrl_rel,
                    "png_sha256": ctrl_sha,
                    "rgb_sha256": ctrl_rgb_sha,
                    "is_derived": True,
                    "counts_as_independent_parent": True,
                    "paired_primary_child_id": None,
                    "brightness_second_quadrant": ctrl_bri2["second_quadrant"],
                    "brightness_top2_minus_top3": ctrl_bri2["top2_minus_top3"],
                    "edit_meta": ctrl_meta,
                    "oracles": ctrl_oracle,
                }
            )
            rgb_map[str(sp["split"])].setdefault("controlled_768", {})[f"{sp['parent_id']}_c768"] = ctrl_rgb_sha

            if sp["with_448"]:
                for task_448, img_src, suf in (
                    ("natural_448", crop_sq.resize((448, 448), Image.Resampling.BICUBIC), "n448"),
                    ("controlled_448", ctrl_768.resize((448, 448), Image.Resampling.BICUBIC), "c448"),
                ):
                    rel_448 = f"{task_448}/{sp['parent_id']}_{suf}.png"
                    sha_448 = cd._save_lossless_png(img_src, build_dir / rel_448)
                    arr_448 = np.asarray(img_src, dtype=np.uint8)
                    rgb_448 = cd._sha256_bytes(arr_448.tobytes())
                    o_448 = preflight.quadrant_pixel_features(arr_448)
                    b2_448 = cd.brightness_rank_info_from_arr(arr_448)
                    entries.append(
                        {
                            **base_meta,
                            "child_id": f"{sp['parent_id']}_{suf}",
                            "task": task_448,
                            "relpath": rel_448,
                            "png_sha256": sha_448,
                            "rgb_sha256": rgb_448,
                            "is_derived": True,
                            "counts_as_independent_parent": True,
                            "paired_primary_child_id": None,
                            "brightness_second_quadrant": b2_448["second_quadrant"],
                            "brightness_top2_minus_top3": b2_448["top2_minus_top3"],
                            "edit_meta": None,
                            "oracles": o_448,
                        }
                    )
                    rgb_map[str(sp["split"])].setdefault(task_448, {})[f"{sp['parent_id']}_{suf}"] = rgb_448

            if sp["with_bri2_alt"]:
                q_bri1 = dict(sp["perm"])["brightness"]
                q_alt = next(q for q in cd.QUADRANTS if q not in (q_bri1, ctrl_bri2["second_quadrant"]))
                alt_img, alt_oracle, alt_meta = cd.build_controlled_stimulus(
                    nat_768,
                    dict(sp["perm"]),
                    str(sp["tier"]),
                    str(sp["parent_id"]),
                    seed,
                    stimulus_version="v3",
                    min_bri2_margin=cd.BRI2_MIN_MARGIN_ALT,
                    target_bri2_quadrant=q_alt,
                )
                alt_rel = f"controlled_768_bri2_alt/{sp['parent_id']}_c768_bri2alt.png"
                alt_sha = cd._save_lossless_png(alt_img, build_dir / alt_rel)
                alt_arr = np.asarray(alt_img, dtype=np.uint8)
                alt_rgb_sha = cd._sha256_bytes(alt_arr.tobytes())
                alt_bri2 = cd.brightness_rank_info_from_arr(alt_arr)
                entries.append(
                    {
                        **base_meta,
                        "child_id": f"{sp['parent_id']}_c768_bri2alt",
                        "task": "controlled_768_bri2_alt",
                        "relpath": alt_rel,
                        "png_sha256": alt_sha,
                        "rgb_sha256": alt_rgb_sha,
                        "is_derived": True,
                        "counts_as_independent_parent": False,
                        "paired_primary_child_id": f"{sp['parent_id']}_c768",
                        "brightness_second_quadrant": alt_bri2["second_quadrant"],
                        "brightness_top2_minus_top3": alt_bri2["top2_minus_top3"],
                        "edit_meta": alt_meta,
                        "oracles": alt_oracle,
                    }
                )
                rgb_map[str(sp["split"])].setdefault("controlled_768_bri2_alt", {})[
                    f"{sp['parent_id']}_c768_bri2alt"
                ] = alt_rgb_sha

        manifest_path = root / "v5_colab_v4_manifest.json"
        manifest = {
            "schema_version": 2,
            "dataset_id": cd.DATASET_ID_V4,
            "dataset_version": "v4",
            "stimulus_version": "v3",
            "seed": seed,
            "image_side_main": 768,
            "image_side_dev_small": 448,
            **{
                f"{sp}_rgb_merkle_sha256": {t: cd.canonical_rgb_merkle_sha256(d) for t, d in tm.items()}
                for sp, tm in rgb_map.items()
            },
            "entries": entries,
        }
        cd._write_json_lf(manifest_path, manifest)
        return manifest_path, raw_dir

    def test_reconstruct_v4_full_reuse_filtered_and_tamper_guards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest_path, raw_dir = self._build_v4_fixture(root)
            out_dir = root / "recon"

            # Full rebuild from raw files only.
            res = cd.reconstruct_from_manifest(
                manifest_path,
                out_dir,
                raw_cache_dirs=[raw_dir],
                fetch_missing_raw=False,
            )
            self.assertEqual(res["total_requested"], 11)
            self.assertEqual(res["rebuilt_entries"], 11)
            self.assertEqual(res["reused_entries"], 0)
            self.assertEqual(res["downloaded_raw_files"], 0)
            self.assertIn("smoke_rgb_merkle_sha256", res["verified_merkle_roots"])
            self.assertIn("train_rgb_merkle_sha256", res["verified_merkle_roots"])
            self.assertIn("dev_rgb_merkle_sha256", res["verified_merkle_roots"])
            self.assertIn("controlled_768_bri2_alt", res["verified_merkle_roots"]["v5_eval_rgb_merkle_sha256"])

            # Second run reuses all 11 PNGs cleanly.
            res2 = cd.reconstruct_from_manifest(
                manifest_path,
                out_dir,
                raw_cache_dirs=[raw_dir],
                fetch_missing_raw=False,
            )
            self.assertEqual(res2["rebuilt_entries"], 0)
            self.assertEqual(res2["reused_entries"], 11)

            # Filtered rebuild of controlled_768_bri2_alt only.
            out_alt = root / "recon_alt"
            res_alt = cd.reconstruct_from_manifest(
                manifest_path,
                out_alt,
                raw_cache_dirs=[raw_dir],
                splits=["v5_eval"],
                tasks=["controlled_768_bri2_alt"],
                fetch_missing_raw=False,
            )
            self.assertEqual(res_alt["rebuilt_entries"], 1)
            self.assertIn("controlled_768_bri2_alt", res_alt["verified_merkle_roots"]["v5_eval_rgb_merkle_sha256"])

            # Tamper guards: bad bri2alt Merkle root and bad brightness_second_quadrant.
            manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
            bad_merkle = json.loads(json.dumps(manifest_data))
            bad_merkle["v5_eval_rgb_merkle_sha256"]["controlled_768_bri2_alt"] = "0" * 64
            bad_merkle_p = root / "bad_merkle.json"
            cd._write_json_lf(bad_merkle_p, bad_merkle)
            with self.assertRaisesRegex(RuntimeError, "Merkle SHA-256 mismatch"):
                cd.reconstruct_from_manifest(bad_merkle_p, out_dir, raw_cache_dirs=[raw_dir], fetch_missing_raw=False)

            bad_bri2 = json.loads(json.dumps(manifest_data))
            for e in bad_bri2["entries"]:
                if e["task"] == "controlled_768_bri2_alt":
                    e["brightness_second_quadrant"] = next(
                        q for q in cd.QUADRANTS if q != e["brightness_second_quadrant"]
                    )
            bad_bri2_p = root / "bad_bri2.json"
            cd._write_json_lf(bad_bri2_p, bad_bri2)
            with self.assertRaisesRegex(RuntimeError, "Brightness 2nd quadrant mismatch"):
                cd.reconstruct_from_manifest(bad_bri2_p, out_alt, raw_cache_dirs=[raw_dir], fetch_missing_raw=False)


if __name__ == "__main__":
    unittest.main()
