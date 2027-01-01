"""Unit tests for PR #5 v3 pre-split Commons/museum/series deduplication helpers."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from experiments.vision import colab_dataset as cd


class TestCommonsOtherVersionsLinking(unittest.TestCase):
    def test_normalize_commons_filename(self) -> None:
        self.assertEqual(
            cd.normalize_commons_filename("File:Midstate_trail_blaze,_cropped.jpg|thumb|desc"),
            "midstate trail blaze, cropped.jpg",
        )
        self.assertEqual(
            cd.normalize_commons_filename(":Image:Foo%20Bar_01.PNG#section"),
            "foo bar 01.png",
        )
        self.assertEqual(cd.normalize_commons_filename("NotAFileName"), "")

    def test_extract_commons_linked_files_templates_and_sections(self) -> None:
        wt_crop = """
        {{Information
        |description={{en|1=Trail blaze photo}}
        |other versions={{Cropped|File:Midstate_trail_blaze_attached_to_tree_trunk.jpg}}
        }}
        """
        self.assertEqual(
            cd.extract_commons_linked_files(
                wt_crop,
                self_title="File:Midstate trail blaze attached to tree trunk, cropped.jpg",
            ),
            {"midstate trail blaze attached to tree trunk.jpg"},
        )

        wt_nested = """
        {{Information
        |other_versions={{Cropped version|Image:Parent_View.JPG}}
          {{Extracted from|Detail_Source.png}}
          {{Derived from|1=Base_Shot.jpg|2=Overlay_Shot.jpg}}
        }}
        == Other versions ==
        <gallery>
        File:Gallery_Sibling.jpg|Sibling view
        </gallery>
        """
        self.assertEqual(
            cd.extract_commons_linked_files(wt_nested, self_title="File:Derived_Final.jpg"),
            {
                "parent view.jpg",
                "detail source.png",
                "base shot.jpg",
                "overlay shot.jpg",
                "gallery sibling.jpg",
            },
        )

    def test_transitive_component_linking_via_unseen_intermediate(self) -> None:
        records = [
            {"wikimedia_pageid": 101, "title": "File:Alpha scene.jpg"},
            {"wikimedia_pageid": 102, "title": "File:Beta crop.jpg"},
            {"wikimedia_pageid": 103, "title": "File:Unrelated park.jpg"},
        ]
        meta = {
            "101": {
                "wikitext": "{{Information|other versions={{Retouched|File:Bridge_Intermediate.jpg}}}}",
                "extmetadata": {},
            },
            "102": {
                "wikitext": "{{Information|other versions={{Extracted from|File:Bridge Intermediate.jpg}}}}",
                "extmetadata": {},
            },
            "103": {
                "wikitext": "{{Information|other versions=}}",
                "extmetadata": {},
            },
        }
        info = cd.build_dedup_clusters(records, meta)
        self.assertEqual(
            info["other_versions_component"]["pid:101"],
            info["other_versions_component"]["pid:102"],
        )
        self.assertEqual(info["node_to_cluster"]["pid:101"], info["node_to_cluster"]["pid:102"])
        self.assertNotEqual(info["node_to_cluster"]["pid:101"], info["node_to_cluster"]["pid:103"])

    def test_bidirectional_crop_link_clusters(self) -> None:
        records = [
            {"wikimedia_pageid": 177419561, "title": "File:Midstate trail blaze attached to tree trunk.jpg"},
            {"wikimedia_pageid": 177419560, "title": "File:Midstate trail blaze attached to tree trunk, cropped.jpg"},
        ]
        meta = {
            "177419561": {
                "wikitext": "{{Information|other versions={{Cropped version|File:Midstate trail blaze attached to tree trunk, cropped.jpg}}}}",
                "extmetadata": {},
            },
            "177419560": {
                "wikitext": "{{Information|other versions={{Cropped|File:Midstate trail blaze attached to tree trunk.jpg}}}}",
                "extmetadata": {},
            },
        }
        info = cd.build_dedup_clusters(records, meta)
        self.assertEqual(len(info["clusters"]), 1)
        self.assertEqual(
            info["other_versions_component"]["pid:177419560"],
            info["other_versions_component"]["pid:177419561"],
        )


class TestMuseumAccessionAndObjectBlocking(unittest.TestCase):
    def test_accession_extraction_variants(self) -> None:
        wt_sagredo = """
        {{Artwork
        |title = Bedroom from the Sagredo Palace
        |accession number = 06.1335.1a–d
        |source = https://www.metmuseum.org/art/collection/search/189164{{Template:TheMet}}
        |wikidata = Q12345
        }}
        """
        ids = cd.extract_museum_accession_ids("File:Bedroom from the Sagredo Palace MET ES8335.jpg", wt_sagredo, {})
        self.assertIn("acc:06.1335.1a-d", ids)
        self.assertIn("acc_base:06.1335.1", ids)
        self.assertIn("met_url:189164", ids)
        self.assertIn("met_cat:es8335", ids)
        self.assertIn("wikidata:q12345", ids)

        ids_ap = cd.extract_museum_accession_ids(
            "File:Brook and Meadow MET ap50.130.80j.jpg",
            "",
            {"AccessionNumber": "50.130.80j"},
        )
        self.assertIn("acc:50.130.80j", ids_ap)
        self.assertIn("acc_base:50.130.80", ids_ap)

        # Parent accession 08.201.1 links with child 08.201.1b.
        ids_parent = cd.extract_museum_accession_ids("File:Raemkai chapel.jpg", "{{Artwork|accession number=08.201.1}}", {})
        ids_child = cd.extract_museum_accession_ids("File:Raemkai south wall.jpg", "{{Artwork|accession number=08.201.1b}}", {})
        self.assertTrue("acc:08.201.1" in ids_parent and "acc_base:08.201.1" in ids_child)

        # ISO-style dot date must not be treated as a museum accession number.
        ids_date = cd.extract_museum_accession_ids("File:Park walk 2024.05.12.jpg", "", {})
        self.assertEqual(ids_date, set())

        # Mapped JSON fallback inside Commons MET GWToolset comments.
        wt_json = '<!-- <metadata_mapped_json>{"accession number":"35.3.78"}</metadata_mapped_json> -->'
        self.assertIn("acc:35.3.78", cd.extract_museum_accession_ids("File:Bowl photo.jpg", wt_json, {}))

    def test_museum_object_name_only_for_museum_records(self) -> None:
        # Museum artwork emits normalized ObjectName.
        obj_museum = cd.extract_museum_object_names(
            "File:The Swiss Room MET DT2633.jpg",
            "{{Artwork|title={{en|The Swiss Room}}|accession number=06.968.1}}",
            {"ObjectName": "The Swiss Room", "Categories": "Artworks with known accession number"},
        )
        self.assertIn("obj:swiss room", obj_museum)

        # Ordinary street photo must not emit obj: keys.
        obj_photo = cd.extract_museum_object_names(
            "File:Downtown crosswalk Tokyo 2024.jpg",
            "{{Information|description=Street crossing}}",
            {"ObjectName": "Downtown crosswalk Tokyo 2024", "Categories": "CC-Zero|Streets in Tokyo"},
        )
        self.assertEqual(obj_photo, set())

        # Two different MET photos of the same accession cluster together even without other_versions links.
        records = [
            {"wikimedia_pageid": 60900294, "title": "File:Marsh-Bowl of Rennefer MET DP116073.jpg"},
            {"wikimedia_pageid": 60900295, "title": "File:Marsh-Bowl of Rennefer MET DP116072.jpg"},
        ]
        meta = {
            "60900294": {"wikitext": "{{Artwork|title={{en|Marsh-Bowl of Rennefer}}|accession number=35.3.78}}", "extmetadata": {}},
            "60900295": {"wikitext": "{{Artwork|title={{en|Marsh-Bowl of Rennefer}}|accession number=35.3.78}}", "extmetadata": {}},
        }
        info = cd.build_dedup_clusters(records, meta)
        self.assertEqual(len(info["clusters"]), 1)
        self.assertGreaterEqual(info["union_merges_by_reason"]["museum_accession"], 1)


class TestSeriesStemNormalization(unittest.TestCase):
    def test_strips_catalog_crop_view_and_date_suffixes(self) -> None:
        self.assertEqual(
            cd.normalize_series_stem("File:Bedroom from the Sagredo Palace MET ES8335.jpg"),
            cd.normalize_series_stem("File:Bedroom from the Sagredo Palace MET DP248831.jpg"),
        )
        self.assertEqual(
            cd.normalize_series_stem("File:The Swiss Room MET DT2633.jpg"),
            cd.normalize_series_stem("File:The Swiss Room MET ES8145.jpg"),
        )
        self.assertEqual(
            cd.normalize_series_stem("File:Brook and Meadow MET ap50.130.80j.jpg"),
            cd.normalize_series_stem("File:Brook and Meadow MET APS3587.jpg"),
        )
        self.assertEqual(
            cd.normalize_series_stem("File:Midstate trail blaze attached to tree trunk, cropped.jpg"),
            cd.normalize_series_stem("File:Midstate trail blaze attached to tree trunk.jpg"),
        )
        self.assertEqual(
            cd.normalize_series_stem("File:Downtown Alley, View 2 (2023-05-11).jpg"),
            cd.normalize_series_stem("File:Downtown Alley, east view 01.jpg"),
        )
        self.assertEqual(
            cd.normalize_series_stem("File:Shenzhen Jiangtang Road N13P 20240101 01.jpg"),
            cd.normalize_series_stem("File:Shenzhen Jiangtang Road N13P 20240101 02.jpg"),
        )

    def test_preserves_distinct_locations_and_directions(self) -> None:
        self.assertNotEqual(
            cd.normalize_series_stem("File:Main Street Tokyo.jpg"),
            cd.normalize_series_stem("File:Main Street Boston.jpg"),
        )
        self.assertNotEqual(
            cd.normalize_series_stem("File:North Street Crossing.jpg"),
            cd.normalize_series_stem("File:South Street Crossing.jpg"),
        )

    def test_series_prefix_blocks_same_site_variants(self) -> None:
        self.assertEqual(
            cd.extract_series_prefix("File:Babcock Theatre Building, Upstairs Hallway 1, Billings MT, 2026.jpg"),
            cd.extract_series_prefix("File:Babcock Theatre Building, Apartment Lobby, Billings MT, 2026.jpg"),
        )
        self.assertEqual(
            cd.extract_series_prefix("File:Banstead Woods, Narnia trail, The wardrobe.jpg"),
            cd.extract_series_prefix("File:Banstead Woods, Narnia trail, the lamppost.jpg"),
        )
        self.assertEqual(
            cd.extract_series_prefix("File:Valley Stream Hospital, North Valley Stream, New York December 30, 2022 A.jpg"),
            cd.extract_series_prefix("File:Valley Stream Hospital, North Valley Stream, New York December 30, 2022 B.jpg"),
        )
        self.assertNotEqual(
            cd.extract_series_prefix("File:Main Street Tokyo, View 1.jpg"),
            cd.extract_series_prefix("File:Main Street Boston, View 2.jpg"),
        )
        self.assertEqual(cd.extract_series_prefix("File:View of the small old bridge.jpg"), "")

    def test_adjacent_pageid_same_artist_blocking(self) -> None:
        records = [
            {"wikimedia_pageid": 200010, "title": "File:Smuz evening terrace.jpg"},
            {"wikimedia_pageid": 200011, "title": "File:Smuz house beer.jpg"},
            {"wikimedia_pageid": 200012, "title": "File:Unrelated park.jpg"},
            {"wikimedia_pageid": 200500, "title": "File:Later distant trip.jpg"},
        ]
        meta = {
            "200010": {"wikitext": "", "extmetadata": {"Artist": "Alice Example"}},
            "200011": {"wikitext": "", "extmetadata": {"Artist": "Alice Example"}},
            "200012": {"wikitext": "", "extmetadata": {"Artist": "Bob Example"}},
            "200500": {"wikitext": "", "extmetadata": {"Artist": "Alice Example"}},
        }
        info = cd.build_dedup_clusters(records, meta, adjacent_pageid_gap=100)
        self.assertEqual(info["node_to_cluster"]["pid:200010"], info["node_to_cluster"]["pid:200011"])
        self.assertNotEqual(info["node_to_cluster"]["pid:200010"], info["node_to_cluster"]["pid:200012"])
        self.assertNotEqual(info["node_to_cluster"]["pid:200010"], info["node_to_cluster"]["pid:200500"])
        self.assertEqual(info["union_merges_by_reason"]["adjacent_pageid_same_artist"], 1)


class TestPreSplitHistoricalExclusion(unittest.TestCase):
    def test_v5_eval_and_non_eval_blocking_rules(self) -> None:
        hist = {
            "v5_pageids": {1, 2},
            "v5_eval_pageids": {2},
            "v2_pageids": {3, 4},
            "v2_eval_pageids": {4},
            "all_pageids": {1, 2, 3, 4},
        }
        records = [
            {"wikimedia_pageid": 1, "title": "File:V5 train museum piece MET DT100.jpg"},
            {"wikimedia_pageid": 2, "title": "File:V5 eval lake view.jpg"},
            {"wikimedia_pageid": 3, "title": "File:V2 train gallery room MET ES200.jpg"},
            {"wikimedia_pageid": 4, "title": "File:V2 eval river bank.jpg"},
            # Candidates:
            {"wikimedia_pageid": 10, "title": "File:Alt shot of train piece.jpg"},  # other_versions -> pid:1 (v5_train)
            {"wikimedia_pageid": 11, "title": "File:V5 eval lake view, cropped.jpg"},  # stem -> pid:2 (v5_eval)
            {"wikimedia_pageid": 12, "title": "File:V2 train gallery room MET DP999.jpg"},  # stem+acc -> pid:3 (v2_train)
            {"wikimedia_pageid": 13, "title": "File:Different title linked to eval.jpg"},  # other_versions -> pid:4 (v2_eval)
            {"wikimedia_pageid": 14, "title": "File:Brand new bridge photo.jpg"},  # clean
            {"wikimedia_pageid": 15, "title": "File:Brand new bridge photo, retouched.jpg"},  # cluster with 14
        ]
        meta = {
            "1": {"wikitext": "{{Artwork|accession number=10.20.30}}", "extmetadata": {}},
            "2": {"wikitext": "", "extmetadata": {}},
            "3": {"wikitext": "{{Artwork|accession number=40.50.60}}", "extmetadata": {}},
            "4": {"wikitext": "", "extmetadata": {}},
            "10": {"wikitext": "{{Information|other versions={{Cropped|File:V5 train museum piece MET DT100.jpg}}}}", "extmetadata": {}},
            "11": {"wikitext": "", "extmetadata": {}},
            "12": {"wikitext": "{{Artwork|accession number=40.50.60}}", "extmetadata": {}},
            "13": {"wikitext": "{{Information|other versions={{Derived from|File:V2 eval river bank.jpg}}}}", "extmetadata": {}},
            "14": {"wikitext": "", "extmetadata": {}},
            "15": {"wikitext": "{{Information|other versions={{Retouched|File:Brand new bridge photo.jpg}}}}", "extmetadata": {}},
        }
        info = cd.build_dedup_clusters(records, meta)
        n2c = info["node_to_cluster"]
        roles = cd._compute_cluster_roles(n2c, hist)

        # v5_eval blocks anything linked to ANY of the 4 historical parents (1, 2, 3, 4).
        for blocked_pid in (10, 11, 12, 13):
            ok, reason = cd._check_v3_candidate_cluster_eligibility(
                blocked_pid, n2c[f"pid:{blocked_pid}"], roles, for_v5_eval=True, used_clusters=set()
            )
            self.assertFalse(ok, f"pid {blocked_pid} must be blocked for v5_eval")
            self.assertEqual(reason, "eval_linked_to_historical_800")

        # Clean pid 14 passes for v5_eval, and once its cluster is used, sibling pid 15 is blocked across all of v3.
        ok14, _ = cd._check_v3_candidate_cluster_eligibility(
            14, n2c["pid:14"], roles, for_v5_eval=True, used_clusters=set()
        )
        self.assertTrue(ok14)
        ok15, reason15 = cd._check_v3_candidate_cluster_eligibility(
            15, n2c["pid:15"], roles, for_v5_eval=False, used_clusters={n2c["pid:14"]}
        )
        self.assertFalse(ok15)
        self.assertEqual(reason15, "cluster_already_used_in_v3")

        # non_eval blocks v5_initial links (10, 11) and v2_eval links (13).
        ok10_ne, r10 = cd._check_v3_candidate_cluster_eligibility(
            10, n2c["pid:10"], roles, for_v5_eval=False, used_clusters=set()
        )
        self.assertFalse(ok10_ne)
        self.assertEqual(r10, "linked_to_v5_initial")

        ok11_ne, r11 = cd._check_v3_candidate_cluster_eligibility(
            11, n2c["pid:11"], roles, for_v5_eval=False, used_clusters=set()
        )
        self.assertFalse(ok11_ne)
        self.assertEqual(r11, "linked_to_v5_initial")

        ok13_ne, r13 = cd._check_v3_candidate_cluster_eligibility(
            13, n2c["pid:13"], roles, for_v5_eval=False, used_clusters=set()
        )
        self.assertFalse(ok13_ne)
        self.assertEqual(r13, "linked_to_v2_eval")

        # non_eval allows AT MOST 1 member from a v2_train cluster (pid 3 vs pid 12).
        ok3_ne, _ = cd._check_v3_candidate_cluster_eligibility(
            3, n2c["pid:3"], roles, for_v5_eval=False, used_clusters=set()
        )
        self.assertTrue(ok3_ne)
        ok12_ne, r12 = cd._check_v3_candidate_cluster_eligibility(
            12, n2c["pid:12"], roles, for_v5_eval=False, used_clusters={n2c["pid:3"]}
        )
        self.assertFalse(ok12_ne)
        self.assertEqual(r12, "cluster_already_used_in_v3")


class TestCommonsMetadataCacheAndMerkle(unittest.TestCase):
    def test_fetch_commons_metadata_batches_and_caches(self) -> None:
        calls: list[str] = []

        def fake_api(params: dict[str, str]) -> dict[str, object]:
            calls.append(params["pageids"])
            return {
                "query": {
                    "pages": [
                        {
                            "pageid": 1001,
                            "title": "File:Sample.jpg",
                            "revisions": [{"slots": {"main": {"content": "{{Artwork|accession number=12.34.56}}"}}}],
                            "imageinfo": [{"extmetadata": {"ObjectName": {"value": "<div>Sample Obj</div>"}}}],
                        }
                    ]
                }
            }

        with tempfile.TemporaryDirectory() as tmp:
            cache_path = Path(tmp) / "commons_cache.json"
            pages = cd.fetch_commons_metadata(
                [1001, 1002], cache_path, batch_size=40, sleep_sec=0.0, api_query_fn=fake_api, strict=False
            )
            self.assertEqual(len(calls), 1)
            self.assertEqual(pages["1001"]["extmetadata"]["ObjectName"], "Sample Obj")
            self.assertTrue(pages["1002"]["missing"])
            self.assertEqual(pages["1002"]["fetch_error"], "omitted_from_response")
            # Pure LF check.
            self.assertNotIn(b"\r", cache_path.read_bytes())

            # Second call for valid cached page 1001 hits cache with zero API requests.
            pages2 = cd.fetch_commons_metadata([1001], cache_path, batch_size=40, sleep_sec=0.0, api_query_fn=fake_api)
            self.assertEqual(len(calls), 1)
            self.assertEqual(pages2["1001"]["wikitext"], "{{Artwork|accession number=12.34.56}}")

    def test_fetch_commons_metadata_strict_fails_closed_on_missing_or_error(self) -> None:
        def omitted_api(params: dict[str, str]) -> dict[str, object]:
            return {
                "query": {
                    "pages": [
                        {
                            "pageid": 1001,
                            "title": "File:Sample.jpg",
                            "revisions": [{"slots": {"main": {"content": "{{Information}}"}}}],
                            "imageinfo": [{"extmetadata": {"Artist": {"value": "Alice"}}}],
                        }
                    ]
                }
            }

        def missing_revs_api(params: dict[str, str]) -> dict[str, object]:
            return {
                "query": {
                    "pages": [
                        {
                            "pageid": 1003,
                            "title": "File:NoRevs.jpg",
                            "imageinfo": [{"extmetadata": {"Artist": {"value": "Bob"}}}],
                        }
                    ]
                }
            }

        def failing_api(params: dict[str, str]) -> dict[str, object]:
            raise RuntimeError("http 503")

        with tempfile.TemporaryDirectory() as tmp:
            cache1 = Path(tmp) / "c1.json"
            with self.assertRaisesRegex(RuntimeError, "1002"):
                cd.fetch_commons_metadata([1001, 1002], cache1, sleep_sec=0.0, api_query_fn=omitted_api, strict=True)
            saved1 = json.loads(cache1.read_text(encoding="utf-8"))
            self.assertEqual(saved1["pages"]["1002"]["fetch_error"], "omitted_from_response")

            cache2 = Path(tmp) / "c2.json"
            with self.assertRaisesRegex(RuntimeError, "1003"):
                cd.fetch_commons_metadata([1003], cache2, sleep_sec=0.0, api_query_fn=missing_revs_api, strict=True)
            saved2 = json.loads(cache2.read_text(encoding="utf-8"))
            self.assertEqual(saved2["pages"]["1003"]["fetch_error"], "missing_revisions")

            cache3 = Path(tmp) / "c3.json"
            with self.assertRaisesRegex(RuntimeError, "1004"):
                cd.fetch_commons_metadata([1004], cache3, sleep_sec=0.0, api_query_fn=failing_api, strict=True)
            saved3 = json.loads(cache3.read_text(encoding="utf-8"))
            self.assertIn("http 503", saved3["pages"]["1004"]["fetch_error"])

            def empty_rev_content_api(params: dict[str, str]) -> dict[str, object]:
                return {
                    "query": {
                        "pages": [
                            {
                                "pageid": 1005,
                                "title": "File:EmptyRev.jpg",
                                "revisions": [{}],
                                "imageinfo": [{"extmetadata": {"Artist": {"value": "Eve"}}}],
                            }
                        ]
                    }
                }

            def empty_imageinfo_em_api(params: dict[str, str]) -> dict[str, object]:
                return {
                    "query": {
                        "pages": [
                            {
                                "pageid": 1006,
                                "title": "File:EmptyII.jpg",
                                "revisions": [{"slots": {"main": {"content": "{{Information}}"}}}],
                                "imageinfo": [{}],
                            }
                        ]
                    }
                }

            cache4 = Path(tmp) / "c4.json"
            with self.assertRaisesRegex(RuntimeError, "1005"):
                cd.fetch_commons_metadata([1005], cache4, sleep_sec=0.0, api_query_fn=empty_rev_content_api, strict=True)
            saved4 = json.loads(cache4.read_text(encoding="utf-8"))
            self.assertEqual(saved4["pages"]["1005"]["fetch_error"], "missing_revisions_content")

            cache5 = Path(tmp) / "c5.json"
            with self.assertRaisesRegex(RuntimeError, "1006"):
                cd.fetch_commons_metadata([1006], cache5, sleep_sec=0.0, api_query_fn=empty_imageinfo_em_api, strict=True)
            saved5 = json.loads(cache5.read_text(encoding="utf-8"))
            self.assertEqual(saved5["pages"]["1006"]["fetch_error"], "missing_imageinfo_extmetadata")

    def test_build_v3_dataset_fails_closed_on_incomplete_commons_meta(self) -> None:
        from unittest import mock

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            fake_cache = tmp_p / "v3_cache"
            fake_cache.mkdir()
            bad_commons = tmp_p / "commons_bad.json"
            bad_commons.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "pages": {
                            "10": {
                                "pageid": 10,
                                "title": "File:Broken.jpg",
                                "missing": False,
                                "fetch_error": "http 500",
                                "wikitext": "",
                                "extmetadata": {},
                            }
                        },
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            fake_hist = {
                "v5_records": [{"wikimedia_pageid": 10, "title": "File:Broken.jpg", "split": "train"}],
                "v2_records": [],
                "all_pageids": {10},
            }
            fake_cands = [{"pageid": 20, "title": "File:Fresh.jpg", "stratum": "indoor"}]
            with (
                mock.patch.object(cd, "load_initial_v5_bans", return_value={"raw_file_sha256": set(), "srgb_448_sha256": set()}),
                mock.patch.object(cd, "load_historical_parent_records", return_value=fake_hist),
                mock.patch.object(cd, "_load_v2_natural_vectors", return_value={}),
                mock.patch.object(cd, "_merge_candidate_ledgers", return_value=fake_cands),
            ):
                with self.assertRaisesRegex(RuntimeError, "10.*fetch_error|20.*not_in_cache"):
                    cd.build_v3_dataset(
                        cache_root=fake_cache,
                        manifest_out=tmp_p / "m.json",
                        audit_out=tmp_p / "a.json",
                        commons_cache_path=bad_commons,
                        dedup_commons_api=False,
                        require_complete_commons_meta=True,
                    )

    def test_canonical_rgb_merkle_sha256_order_invariant(self) -> None:
        h1 = cd.canonical_rgb_merkle_sha256({"b": "222", "a": "111"})
        h2 = cd.canonical_rgb_merkle_sha256({"a": "111", "b": "222"})
        self.assertEqual(h1, h2)
        self.assertEqual(len(h1), 64)

    def test_legacy_empty_commons_cache_triggers_refetch_and_schema_v2(self) -> None:
        calls: list[str] = []

        def valid_empty_api(params: dict[str, str]) -> dict[str, object]:
            calls.append(params["pageids"])
            return {
                "query": {
                    "pages": [
                        {
                            "pageid": 42,
                            "title": "File:Legacy.jpg",
                            "revisions": [{"slots": {"main": {"content": ""}}}],
                            "imageinfo": [{"extmetadata": {}}],
                        }
                    ]
                }
            }

        def unverified_api(params: dict[str, str]) -> dict[str, object]:
            return {
                "query": {
                    "pages": [
                        {
                            "pageid": 42,
                            "title": "File:Legacy.jpg",
                            "revisions": [{}],
                            "imageinfo": [{}],
                        }
                    ]
                }
            }

        legacy_payload = {
            "schema_version": 1,
            "pages": {
                "42": {
                    "pageid": 42,
                    "title": "File:Legacy.jpg",
                    "missing": False,
                    "wikitext": "",
                    "extmetadata": {},
                }
            },
        }
        self.assertEqual(
            cd._validate_complete_commons_metadata([42], legacy_payload["pages"]),
            [(42, "unverified_empty_legacy_entry")],
        )

        with tempfile.TemporaryDirectory() as tmp:
            cache_path = Path(tmp) / "legacy.json"
            cache_path.write_text(json.dumps(legacy_payload) + "\n", encoding="utf-8")

            pages = cd.fetch_commons_metadata(
                [42], cache_path, sleep_sec=0.0, api_query_fn=valid_empty_api, strict=True
            )
            self.assertEqual(calls, ["42"])
            self.assertTrue(pages["42"]["has_revisions_content"])
            self.assertTrue(pages["42"]["has_imageinfo_extmetadata"])
            raw_bytes = cache_path.read_bytes()
            self.assertNotIn(b"\r", raw_bytes)
            saved = json.loads(raw_bytes.decode("utf-8"))
            self.assertEqual(saved["schema_version"], 2)
            self.assertTrue(saved["pages"]["42"]["has_revisions_content"])
            self.assertTrue(saved["pages"]["42"]["has_imageinfo_extmetadata"])

            # Second call hits cache with zero API requests and still passes strict=True.
            pages2 = cd.fetch_commons_metadata(
                [42], cache_path, sleep_sec=0.0, api_query_fn=valid_empty_api, strict=True
            )
            self.assertEqual(calls, ["42"])
            self.assertEqual(pages2["42"]["wikitext"], "")

            # Legacy cache where API still returns empty revisions=[{}] / imageinfo=[{}] fails closed.
            bad_cache_path = Path(tmp) / "legacy_still_bad.json"
            bad_cache_path.write_text(json.dumps(legacy_payload) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "42"):
                cd.fetch_commons_metadata(
                    [42], bad_cache_path, sleep_sec=0.0, api_query_fn=unverified_api, strict=True
                )
            bad_saved = json.loads(bad_cache_path.read_text(encoding="utf-8"))
            self.assertEqual(bad_saved["schema_version"], 1)
            self.assertFalse(bad_saved["pages"]["42"]["has_revisions_content"])
            self.assertFalse(bad_saved["pages"]["42"]["has_imageinfo_extmetadata"])

            # Mixed cache (1 verified + 1 unverified legacy entry) keeps schema_version=1 on save (strict=False).
            mixed_cache_path = Path(tmp) / "mixed.json"
            mixed_cache_path.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "pages": {
                            "99": {
                                "pageid": 99,
                                "title": "File:LegacyOther.jpg",
                                "missing": False,
                                "wikitext": "",
                                "extmetadata": {},
                            }
                        },
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            cd.fetch_commons_metadata(
                [42], mixed_cache_path, sleep_sec=0.0, api_query_fn=valid_empty_api, strict=False
            )
            mixed_saved = json.loads(mixed_cache_path.read_text(encoding="utf-8"))
            self.assertEqual(mixed_saved["schema_version"], 1)
            self.assertTrue(mixed_saved["pages"]["42"]["has_revisions_content"])
            self.assertTrue(mixed_saved["pages"]["42"]["has_imageinfo_extmetadata"])

    def test_single_sided_empty_legacy_and_non_bool_flags_rejected(self) -> None:
        cases = [
            (
                "missing_extmetadata_flag_empty_em",
                {
                    "pageid": 51,
                    "title": "File:OnlyWiki.jpg",
                    "missing": False,
                    "wikitext": "{{Information|description=hello}}",
                    "extmetadata": {},
                },
                51,
                "missing_imageinfo_extmetadata",
                lambda p: {
                    "query": {
                        "pages": [
                            {
                                "pageid": 51,
                                "title": "File:OnlyWiki.jpg",
                                "revisions": [{"slots": {"main": {"content": "{{Information|description=hello}}"}}}],
                                "imageinfo": [{}],
                            }
                        ]
                    }
                },
            ),
            (
                "missing_revisions_flag_empty_wikitext",
                {
                    "pageid": 52,
                    "title": "File:OnlyEM.jpg",
                    "missing": False,
                    "wikitext": "",
                    "extmetadata": {"Artist": "A"},
                },
                52,
                "missing_revisions_content",
                lambda p: {
                    "query": {
                        "pages": [
                            {
                                "pageid": 52,
                                "title": "File:OnlyEM.jpg",
                                "revisions": [{}],
                                "imageinfo": [{"extmetadata": {"Artist": {"value": "A"}}}],
                            }
                        ]
                    }
                },
            ),
        ]

        with tempfile.TemporaryDirectory() as tmp:
            for name, entry, pid, expected_err, bad_api in cases:
                self.assertTrue(cd._is_unverified_empty_commons_entry(entry), name)
                self.assertEqual(
                    cd._validate_complete_commons_metadata([pid], {str(pid): entry}),
                    [(pid, "unverified_empty_legacy_entry")],
                )
                calls: list[str] = []

                def counting_bad_api(params: dict[str, str], _fn=bad_api, _calls=calls) -> dict[str, object]:
                    _calls.append(params["pageids"])
                    return _fn(params)

                cache_path = Path(tmp) / f"{name}.json"
                cache_path.write_text(
                    json.dumps({"schema_version": 1, "pages": {str(pid): entry}}) + "\n",
                    encoding="utf-8",
                )
                with self.assertRaisesRegex(RuntimeError, f"{pid}.*{expected_err}"):
                    cd.fetch_commons_metadata(
                        [pid], cache_path, sleep_sec=0.0, api_query_fn=counting_bad_api, strict=True
                    )
                self.assertEqual(calls, [str(pid)], name)

            # New-format entry with True flags and empty wikitext/extmetadata hits cache without re-fetch.
            valid_empty_entry = {
                "pageid": 53,
                "title": "File:VerifiedEmpty.jpg",
                "missing": False,
                "has_revisions_content": True,
                "has_imageinfo_extmetadata": True,
                "wikitext": "",
                "extmetadata": {},
            }
            self.assertFalse(cd._is_unverified_empty_commons_entry(valid_empty_entry))
            valid_calls: list[str] = []
            valid_cache = Path(tmp) / "verified_empty.json"
            valid_cache.write_text(
                json.dumps({"schema_version": 2, "pages": {"53": valid_empty_entry}}) + "\n",
                encoding="utf-8",
            )
            cd.fetch_commons_metadata(
                [53],
                valid_cache,
                sleep_sec=0.0,
                api_query_fn=lambda p: (valid_calls.append(p["pageids"]), {})[1],
                strict=True,
            )
            self.assertEqual(valid_calls, [])

            # Non-bool values (None, "yes") must be rejected and trigger re-fetch.
            for bad_val in (None, "yes"):
                bad_entry = {
                    **valid_empty_entry,
                    "pageid": 54,
                    "has_revisions_content": bad_val,
                }
                self.assertTrue(cd._is_unverified_empty_commons_entry(bad_entry))
                self.assertEqual(
                    cd._validate_complete_commons_metadata([54], {"54": bad_entry}),
                    [(54, "unverified_empty_legacy_entry")],
                )


class TestReconstructFromManifest(unittest.TestCase):
    @staticmethod
    def _make_synthetic_raw_png(path: Path, *, offset: int) -> str:
        import numpy as np
        from PIL import Image

        side = 800
        yi, xi = np.mgrid[0:side, 0:side]
        yy, xx = yi.astype(np.float32), xi.astype(np.float32)
        arr = np.zeros((side, side, 3), dtype=np.uint8)
        arr[..., 0] = np.clip(40 + (xx * 180.0 / side) + ((yy + offset) % 29), 0, 255).astype(np.uint8)
        arr[..., 1] = np.clip(50 + (yy * 160.0 / side) + ((xx * 3 + offset) % 23), 0, 255).astype(np.uint8)
        arr[..., 2] = np.clip(60 + ((xx + yy) * 85.0 / side) + ((xi ^ yi) % 19) + offset, 0, 255).astype(np.uint8)
        img = Image.fromarray(arr, mode="RGB")
        path.parent.mkdir(parents=True, exist_ok=True)
        return cd._save_lossless_png(img, path)

    def _build_two_parent_fixture(self, root: Path) -> tuple[Path, Path, dict[str, bytes]]:
        import numpy as np
        from PIL import Image, ImageOps
        from experiments.vision import preflight

        raw_dir = root / "raw_src"
        build_dir = root / "build_src"
        seed = 2026123199
        specs = [
            {
                "split": "dev",
                "stratum": "indoor",
                "parent_id": "P_syn_dev_indoor_000",
                "pageid": 90001,
                "mirrored": False,
                "tier": "tier2_moderate",
                "perm": {
                    "redness": "top_left",
                    "brightness": "top_right",
                    "contrast": "bottom_left",
                    "detail": "bottom_right",
                },
                "offset": 3,
            },
            {
                "split": "v5_eval",
                "stratum": "street",
                "parent_id": "P_syn_v5_eval_street_000",
                "pageid": 90002,
                "mirrored": True,
                "tier": "tier1_subtle",
                "perm": {
                    "redness": "bottom_right",
                    "brightness": "bottom_left",
                    "contrast": "top_right",
                    "detail": "top_left",
                },
                "offset": 17,
            },
        ]

        entries: list[dict[str, object]] = []
        dev_hashes: dict[str, dict[str, str]] = {t: {} for t in ("natural_768", "controlled_768", "natural_448", "controlled_448")}
        eval_hashes: dict[str, dict[str, str]] = {t: {} for t in ("natural_768", "controlled_768")}
        raw_bytes_by_url: dict[str, bytes] = {}

        for sp in specs:
            raw_path = raw_dir / f"{sp['pageid']}_sample.png"
            raw_sha = self._make_synthetic_raw_png(raw_path, offset=int(sp["offset"]))
            dl_url = f"https://example.invalid/{sp['pageid']}_sample.png"
            raw_bytes_by_url[dl_url] = raw_path.read_bytes()

            crop_sq = cd.load_validated_srgb_rgb(
                raw_path, side=None, min_side=cd.IMAGE_SIDE_MAIN, max_aspect=cd.MAX_ASPECT_RATIO, center_square=True
            )
            if sp["mirrored"]:
                crop_sq = ImageOps.mirror(crop_sq)
            crop_sq.info.pop("icc_profile", None)
            nat_768 = crop_sq.resize((cd.IMAGE_SIDE_MAIN, cd.IMAGE_SIDE_MAIN), Image.Resampling.BICUBIC)
            nat_768.info.pop("icc_profile", None)
            ctrl_768, _, ctrl_meta = cd.build_controlled_stimulus(
                nat_768, sp["perm"], str(sp["tier"]), str(sp["parent_id"]), seed, stimulus_version="v2"
            )

            task_imgs = {
                "natural_768": (nat_768, f"natural_768/{sp['parent_id']}_n768.png", f"{sp['parent_id']}_n768", None),
                "controlled_768": (ctrl_768, f"controlled_768/{sp['parent_id']}_c768.png", f"{sp['parent_id']}_c768", ctrl_meta),
            }
            if sp["split"] == "dev":
                nat_448 = crop_sq.resize((cd.IMAGE_SIDE_DEV_SMALL, cd.IMAGE_SIDE_DEV_SMALL), Image.Resampling.BICUBIC)
                nat_448.info.pop("icc_profile", None)
                ctrl_448 = ctrl_768.resize((cd.IMAGE_SIDE_DEV_SMALL, cd.IMAGE_SIDE_DEV_SMALL), Image.Resampling.BICUBIC)
                ctrl_448.info.pop("icc_profile", None)
                task_imgs["natural_448"] = (nat_448, f"natural_448/{sp['parent_id']}_n448.png", f"{sp['parent_id']}_n448", None)
                task_imgs["controlled_448"] = (
                    ctrl_448,
                    f"controlled_448/{sp['parent_id']}_c448.png",
                    f"{sp['parent_id']}_c448",
                    {"assigned_permutation": dict(sp["perm"]), "tier": sp["tier"], "stimulus_version": "v2"},
                )

            for task, (img, relpath, child_id, edit_meta) in task_imgs.items():
                out_path = build_dir / relpath
                png_sha = cd._save_lossless_png(img, out_path)
                with Image.open(out_path) as im_chk:
                    arr = np.asarray(im_chk.convert("RGB"), dtype=np.uint8)
                rgb_sha = cd._sha256_bytes(arr.tobytes())
                oracle = preflight.quadrant_pixel_features(arr)
                if sp["split"] == "dev":
                    dev_hashes[task][child_id] = rgb_sha
                else:
                    eval_hashes[task][child_id] = rgb_sha
                entries.append(
                    {
                        "parent_id": sp["parent_id"],
                        "child_id": child_id,
                        "split": sp["split"],
                        "stratum": sp["stratum"],
                        "task": task,
                        "margin_tier": sp["tier"],
                        "wikimedia_pageid": sp["pageid"],
                        "download_url": dl_url,
                        "download_kind": "original",
                        "mime": "image/png",
                        "raw_file_sha256": raw_sha,
                        "mirrored": sp["mirrored"],
                        "relpath": relpath,
                        "png_sha256": png_sha,
                        "rgb_sha256": rgb_sha,
                        "edit_meta": edit_meta,
                        "oracles": oracle,
                    }
                )

        manifest_path = root / "synthetic_manifest.json"
        manifest = {
            "schema_version": 2,
            "stimulus_version": "v2",
            "seed": seed,
            "image_side_main": cd.IMAGE_SIDE_MAIN,
            "image_side_dev_small": cd.IMAGE_SIDE_DEV_SMALL,
            "dev_rgb_merkle_sha256": {t: cd.canonical_rgb_merkle_sha256(d) for t, d in dev_hashes.items()},
            "v5_eval_rgb_merkle_sha256": {t: cd.canonical_rgb_merkle_sha256(d) for t, d in eval_hashes.items()},
            "entries": entries,
        }
        cd._write_json_lf(manifest_path, manifest)
        return manifest_path, raw_dir, raw_bytes_by_url

    def test_reconstruct_from_manifest_cli_reuse_download_and_tamper_guards(self) -> None:
        import contextlib
        import io
        import shutil
        import numpy as np
        from PIL import Image

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest_path, raw_dir, raw_bytes_by_url = self._build_two_parent_fixture(root)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

            out_root = root / "recon_out"
            res = cd.reconstruct_from_manifest(
                manifest_path,
                out_root,
                raw_cache_dirs=[raw_dir],
                fetch_missing_raw=False,
                sleep_sec=0.0,
            )
            self.assertEqual(res["total_requested"], 6)
            self.assertEqual(res["rebuilt_entries"], 6)
            self.assertEqual(res["reused_entries"], 0)
            self.assertEqual(res["downloaded_raw_files"], 0)
            self.assertFalse(res["gate_verdict_allowed"])
            self.assertEqual(res["verified_merkle_roots"]["dev_rgb_merkle_sha256"], manifest["dev_rgb_merkle_sha256"])
            self.assertEqual(res["verified_merkle_roots"]["v5_eval_rgb_merkle_sha256"], manifest["v5_eval_rgb_merkle_sha256"])
            for entry in manifest["entries"]:
                with Image.open(out_root / entry["relpath"]) as im_chk:
                    arr = np.asarray(im_chk.convert("RGB"), dtype=np.uint8)
                self.assertEqual(cd._sha256_bytes(arr.tobytes()), entry["rgb_sha256"])

            # Subset task reconstruction (only controlled_448) accesses controlled_768 edit_meta.
            subset_root = root / "recon_subset"
            subset_res = cd.reconstruct_from_manifest(
                manifest_path,
                subset_root,
                raw_cache_dirs=[raw_dir],
                splits=["dev"],
                tasks=["controlled_448"],
                fetch_missing_raw=False,
                sleep_sec=0.0,
            )
            self.assertEqual(subset_res["total_requested"], 1)
            self.assertEqual(subset_res["rebuilt_entries"], 1)
            self.assertEqual(
                subset_res["verified_merkle_roots"],
                {"dev_rgb_merkle_sha256": {"controlled_448": manifest["dev_rgb_merkle_sha256"]["controlled_448"]}},
            )

            # Empty filter raises ValueError.
            with self.assertRaises(ValueError):
                cd.reconstruct_from_manifest(
                    manifest_path,
                    root / "recon_empty",
                    splits=["v5_eval"],
                    tasks=["natural_448"],
                    fetch_missing_raw=False,
                )

            # Tampered local raw bytes raise RuntimeError when fetch_missing_raw=False.
            tampered_raw = root / "tampered_raw"
            shutil.copytree(raw_dir, tampered_raw)
            first_raw = next(tampered_raw.glob("90001_*"))
            first_raw.write_bytes(first_raw.read_bytes() + b"tampered")
            with self.assertRaisesRegex(RuntimeError, "SHA-256 mismatch"):
                cd.reconstruct_from_manifest(
                    manifest_path,
                    root / "recon_tampered_raw",
                    raw_cache_dirs=[tampered_raw],
                    fetch_missing_raw=False,
                    sleep_sec=0.0,
                )

            # Tampered manifest rgb_sha256 raises RuntimeError.
            tampered_manifest = json.loads(json.dumps(manifest))
            tampered_manifest["entries"][0]["rgb_sha256"] = "0" * 64
            tampered_manifest_path = root / "tampered_manifest.json"
            cd._write_json_lf(tampered_manifest_path, tampered_manifest)
            with self.assertRaisesRegex(RuntimeError, "RGB SHA-256 mismatch"):
                cd.reconstruct_from_manifest(
                    tampered_manifest_path,
                    root / "recon_tampered_manifest",
                    raw_cache_dirs=[raw_dir],
                    fetch_missing_raw=False,
                    sleep_sec=0.0,
                )

            # Tampered Merkle root in manifest raises RuntimeError even when PNGs match.
            tampered_merkle = json.loads(json.dumps(manifest))
            tampered_merkle["dev_rgb_merkle_sha256"]["natural_768"] = "f" * 64
            tampered_merkle_path = root / "tampered_merkle.json"
            cd._write_json_lf(tampered_merkle_path, tampered_merkle)
            with self.assertRaisesRegex(RuntimeError, "Merkle SHA-256 mismatch"):
                cd.reconstruct_from_manifest(
                    tampered_merkle_path,
                    out_root,
                    fetch_missing_raw=False,
                    sleep_sec=0.0,
                )

            # Download path succeeds with valid bytes and fails closed on tampered downloaded bytes.
            dl_root = root / "recon_dl"
            dl_res = cd.reconstruct_from_manifest(
                manifest_path,
                dl_root,
                fetch_missing_raw=True,
                sleep_sec=0.0,
                download_fn=lambda url: raw_bytes_by_url[url],
            )
            self.assertEqual(dl_res["downloaded_raw_files"], 2)
            self.assertEqual(dl_res["rebuilt_entries"], 6)

            bad_dl_root = root / "recon_bad_dl"
            with self.assertRaisesRegex(RuntimeError, "Downloaded raw file SHA-256 mismatch"):
                cd.reconstruct_from_manifest(
                    manifest_path,
                    bad_dl_root,
                    fetch_missing_raw=True,
                    sleep_sec=0.0,
                    download_fn=lambda url: b"corrupt",
                )
            self.assertEqual(list((bad_dl_root / "raw").glob("*")), [])

            # Remove raw_dir completely: missing out_root raises FileNotFoundError, existing out_root reuses via CLI.
            shutil.rmtree(raw_dir)
            with self.assertRaises(FileNotFoundError):
                cd.reconstruct_from_manifest(
                    manifest_path,
                    root / "recon_missing",
                    fetch_missing_raw=False,
                    sleep_sec=0.0,
                )

            stdout_buf = io.StringIO()
            with contextlib.redirect_stdout(stdout_buf):
                cd.main(
                    [
                        "reconstruct-from-manifest",
                        "--manifest",
                        str(manifest_path),
                        "--cache-root",
                        str(out_root),
                        "--no-fetch-missing-raw",
                    ]
                )
            cli_res = json.loads(stdout_buf.getvalue())
            self.assertEqual(cli_res["total_requested"], 6)
            self.assertEqual(cli_res["rebuilt_entries"], 0)
            self.assertEqual(cli_res["reused_entries"], 6)
            self.assertEqual(cli_res["verified_merkle_roots"]["dev_rgb_merkle_sha256"], manifest["dev_rgb_merkle_sha256"])
            self.assertEqual(cli_res["verified_merkle_roots"]["v5_eval_rgb_merkle_sha256"], manifest["v5_eval_rgb_merkle_sha256"])

    def test_reconstruct_full_scan_handles_multiple_non_pageid_filenames(self) -> None:
        import contextlib
        import io
        import shutil

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest_path, raw_dir, _ = self._build_two_parent_fixture(root)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

            renamed_raw = root / "arbitrary_raw"
            renamed_raw.mkdir()
            shutil.copy2(next(raw_dir.glob("90001_*")), renamed_raw / "custom_alpha.bin")
            shutil.copy2(next(raw_dir.glob("90002_*")), renamed_raw / "custom_beta.bin")
            shutil.rmtree(raw_dir)

            out_root = root / "recon_arbitrary"
            stdout_buf = io.StringIO()
            with contextlib.redirect_stdout(stdout_buf):
                cd.main(
                    [
                        "reconstruct-from-manifest",
                        "--manifest",
                        str(manifest_path),
                        "--cache-root",
                        str(out_root),
                        "--raw-cache-dirs",
                        str(renamed_raw),
                        "--no-fetch-missing-raw",
                    ]
                )
            cli_res = json.loads(stdout_buf.getvalue())
            self.assertEqual(cli_res["total_requested"], 6)
            self.assertEqual(cli_res["rebuilt_entries"], 6)
            self.assertEqual(cli_res["reused_entries"], 0)
            self.assertEqual(cli_res["downloaded_raw_files"], 0)
            self.assertEqual(cli_res["verified_merkle_roots"]["dev_rgb_merkle_sha256"], manifest["dev_rgb_merkle_sha256"])
            self.assertEqual(cli_res["verified_merkle_roots"]["v5_eval_rgb_merkle_sha256"], manifest["v5_eval_rgb_merkle_sha256"])

    def test_reconstruct_rejects_path_traversal_and_unverified_merkle_on_full_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest_path, raw_dir, _ = self._build_two_parent_fixture(root)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

            for bad_rel in ("../escape.png", "", str(root / "abs.png")):
                bad_m = json.loads(json.dumps(manifest))
                bad_m["entries"][0]["relpath"] = bad_rel
                bad_m_path = root / "bad_rel_manifest.json"
                cd._write_json_lf(bad_m_path, bad_m)
                with self.assertRaises(ValueError, msg=bad_rel):
                    cd.reconstruct_from_manifest(
                        bad_m_path,
                        root / "recon_escape",
                        raw_cache_dirs=[raw_dir],
                        fetch_missing_raw=False,
                        sleep_sec=0.0,
                    )

            # Unfiltered reconstruction raises RuntimeError if a manifest Merkle root has zero matching entries.
            missing_task_m = json.loads(json.dumps(manifest))
            missing_task_m["entries"] = [
                e for e in missing_task_m["entries"] if not (e["split"] == "dev" and e["task"] == "natural_448")
            ]
            missing_task_path = root / "missing_task_manifest.json"
            cd._write_json_lf(missing_task_path, missing_task_m)
            with self.assertRaisesRegex(RuntimeError, "Unfiltered reconstruction skipped Merkle verification"):
                cd.reconstruct_from_manifest(
                    missing_task_path,
                    root / "recon_missing_task",
                    raw_cache_dirs=[raw_dir],
                    fetch_missing_raw=False,
                    sleep_sec=0.0,
                )

            # Deleting v5_eval_rgb_merkle_sha256 or its controlled_768 key fails closed.
            no_eval_merkle_m = json.loads(json.dumps(manifest))
            del no_eval_merkle_m["v5_eval_rgb_merkle_sha256"]
            no_eval_merkle_path = root / "no_eval_merkle_manifest.json"
            cd._write_json_lf(no_eval_merkle_path, no_eval_merkle_m)
            with self.assertRaisesRegex(RuntimeError, "Manifest missing v5_eval_rgb_merkle_sha256"):
                cd.reconstruct_from_manifest(
                    no_eval_merkle_path,
                    root / "recon_no_eval_merkle",
                    raw_cache_dirs=[raw_dir],
                    fetch_missing_raw=False,
                    sleep_sec=0.0,
                )

            no_ctrl_key_m = json.loads(json.dumps(manifest))
            del no_ctrl_key_m["v5_eval_rgb_merkle_sha256"]["controlled_768"]
            no_ctrl_key_path = root / "no_ctrl_key_manifest.json"
            cd._write_json_lf(no_ctrl_key_path, no_ctrl_key_m)
            with self.assertRaisesRegex(RuntimeError, r"Manifest missing v5_eval_rgb_merkle_sha256\['controlled_768'\]"):
                cd.reconstruct_from_manifest(
                    no_ctrl_key_path,
                    root / "recon_no_ctrl_key",
                    raw_cache_dirs=[raw_dir],
                    fetch_missing_raw=False,
                    sleep_sec=0.0,
                )

    @staticmethod
    def _build_single_jpeg_fixture(
        root: Path,
        *,
        pageid: int = 59495275,
        stratum: str = "indoor",
    ) -> tuple[Path, bytes, str]:
        import numpy as np
        from PIL import Image
        from experiments.vision import preflight

        src_dir = root / "jpeg_src"
        src_dir.mkdir(parents=True, exist_ok=True)
        raw_path = src_dir / f"{pageid}_sample.jpg"
        side = 800
        yi, xi = np.mgrid[0:side, 0:side]
        yy, xx = yi.astype(np.float32), xi.astype(np.float32)
        arr = np.zeros((side, side, 3), dtype=np.uint8)
        arr[..., 0] = np.clip(35 + (xx * 185.0 / side) + ((yy + 7) % 29), 0, 255).astype(np.uint8)
        arr[..., 1] = np.clip(45 + (yy * 165.0 / side) + ((xx * 3 + 7) % 23), 0, 255).astype(np.uint8)
        arr[..., 2] = np.clip(55 + ((xx + yy) * 90.0 / side) + ((xi ^ yi) % 19) + 7, 0, 255).astype(np.uint8)
        Image.fromarray(arr, mode="RGB").save(raw_path, format="JPEG", quality=95)
        raw_bytes = raw_path.read_bytes()
        raw_sha = cd._sha256_bytes(raw_bytes)

        seed = 2026123199
        parent_id = f"P_syn_v5_eval_{stratum}_000"
        perm = {
            "redness": "top_left",
            "brightness": "top_right",
            "contrast": "bottom_left",
            "detail": "bottom_right",
        }
        tier = "tier2_moderate"
        crop_sq = cd.load_validated_srgb_rgb(
            raw_path, side=None, min_side=cd.IMAGE_SIDE_MAIN, max_aspect=cd.MAX_ASPECT_RATIO, center_square=True
        )
        crop_sq.info.pop("icc_profile", None)
        nat_768 = crop_sq.resize((cd.IMAGE_SIDE_MAIN, cd.IMAGE_SIDE_MAIN), Image.Resampling.BICUBIC)
        nat_768.info.pop("icc_profile", None)
        ctrl_768, _, ctrl_meta = cd.build_controlled_stimulus(
            nat_768, perm, tier, parent_id, seed, stimulus_version="v2"
        )

        dl_url = f"https://example.invalid/{pageid}_sample.jpg"
        build_dir = root / "jpeg_build"
        entries: list[dict[str, object]] = []
        eval_hashes: dict[str, dict[str, str]] = {"natural_768": {}, "controlled_768": {}}
        for task, img, relpath, child_id, edit_meta in (
            ("natural_768", nat_768, f"natural_768/{parent_id}_n768.png", f"{parent_id}_n768", None),
            ("controlled_768", ctrl_768, f"controlled_768/{parent_id}_c768.png", f"{parent_id}_c768", ctrl_meta),
        ):
            out_path = build_dir / relpath
            png_sha = cd._save_lossless_png(img, out_path)
            with Image.open(out_path) as im_chk:
                out_arr = np.asarray(im_chk.convert("RGB"), dtype=np.uint8)
            rgb_sha = cd._sha256_bytes(out_arr.tobytes())
            eval_hashes[task][child_id] = rgb_sha
            entries.append(
                {
                    "parent_id": parent_id,
                    "child_id": child_id,
                    "split": "v5_eval",
                    "stratum": stratum,
                    "task": task,
                    "margin_tier": tier,
                    "wikimedia_pageid": pageid,
                    "download_url": dl_url,
                    "download_kind": "thumb_1024",
                    "mime": "image/jpeg",
                    "raw_file_sha256": raw_sha,
                    "mirrored": False,
                    "relpath": relpath,
                    "png_sha256": png_sha,
                    "rgb_sha256": rgb_sha,
                    "edit_meta": edit_meta,
                    "oracles": preflight.quadrant_pixel_features(out_arr),
                }
            )

        manifest_path = root / "synthetic_jpg_manifest.json"
        manifest = {
            "schema_version": 2,
            "stimulus_version": "v2",
            "seed": seed,
            "image_side_main": cd.IMAGE_SIDE_MAIN,
            "image_side_dev_small": cd.IMAGE_SIDE_DEV_SMALL,
            "v5_eval_rgb_merkle_sha256": {t: cd.canonical_rgb_merkle_sha256(d) for t, d in eval_hashes.items()},
            "entries": entries,
        }
        cd._write_json_lf(manifest_path, manifest)
        return manifest_path, raw_bytes, raw_sha

    def test_reconstruct_download_mismatch_preserves_existing_raw_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest_path, _raw_bytes, _raw_sha = self._build_single_jpeg_fixture(
                root, pageid=59495275, stratum="indoor"
            )
            out_root = root / "recon_mismatch"
            raw_dir = out_root / "raw"
            raw_dir.mkdir(parents=True, exist_ok=True)
            existing_path = raw_dir / "indoor_59495275.jpg"
            original_bytes = b"existing-different-version-jpg-bytes"
            existing_path.write_bytes(original_bytes)

            with self.assertRaisesRegex(RuntimeError, "Downloaded raw file SHA-256 mismatch"):
                cd.reconstruct_from_manifest(
                    manifest_path,
                    out_root,
                    fetch_missing_raw=True,
                    sleep_sec=0.0,
                    download_fn=lambda url: b"corrupt-download-bytes",
                )
            self.assertEqual(existing_path.read_bytes(), original_bytes)
            self.assertEqual(sorted(p.name for p in raw_dir.iterdir()), ["indoor_59495275.jpg"])

    def test_reconstruct_download_collision_uses_sha12_and_fast_glob_rediscovery(self) -> None:
        import shutil
        from unittest import mock

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest_path, raw_bytes, raw_sha = self._build_single_jpeg_fixture(
                root, pageid=59495275, stratum="indoor"
            )
            out_root = root / "recon_sha12"
            raw_dir = out_root / "raw"
            raw_dir.mkdir(parents=True, exist_ok=True)
            existing_path = raw_dir / "indoor_59495275.jpg"
            original_bytes = b"existing-different-version-jpg-bytes"
            existing_path.write_bytes(original_bytes)

            res = cd.reconstruct_from_manifest(
                manifest_path,
                out_root,
                fetch_missing_raw=True,
                sleep_sec=0.0,
                download_fn=lambda url: raw_bytes,
            )
            self.assertEqual(res["downloaded_raw_files"], 1)
            self.assertEqual(res["rebuilt_entries"], 2)
            self.assertEqual(res["reused_entries"], 0)
            self.assertEqual(existing_path.read_bytes(), original_bytes)
            sha12_path = raw_dir / f"indoor_59495275_{raw_sha[:12]}.jpg"
            self.assertTrue(sha12_path.is_file())
            self.assertEqual(cd._sha256_file(sha12_path), raw_sha)
            self.assertEqual(
                sorted(p.name for p in raw_dir.iterdir()),
                sorted(["indoor_59495275.jpg", sha12_path.name]),
            )

            shutil.rmtree(out_root / "natural_768")
            shutil.rmtree(out_root / "controlled_768")
            raw_dir_resolved = raw_dir.resolve()
            real_iterdir = Path.iterdir
            scanned_raw: list[Path] = []

            def guarded_iterdir(path_self: Path):
                if path_self.resolve() == raw_dir_resolved:
                    scanned_raw.append(path_self)
                return real_iterdir(path_self)

            with mock.patch.object(Path, "iterdir", autospec=True, side_effect=guarded_iterdir):
                res2 = cd.reconstruct_from_manifest(
                    manifest_path,
                    out_root,
                    fetch_missing_raw=False,
                    sleep_sec=0.0,
                )
            self.assertEqual(scanned_raw, [])
            self.assertEqual(res2["downloaded_raw_files"], 0)
            self.assertEqual(res2["rebuilt_entries"], 2)
            self.assertEqual(res2["reused_entries"], 0)
            self.assertEqual(existing_path.read_bytes(), original_bytes)

    def test_reconstruct_download_double_collision_falls_back_to_sha64(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest_path, raw_bytes, raw_sha = self._build_single_jpeg_fixture(
                root, pageid=59495275, stratum="indoor"
            )
            out_root = root / "recon_sha64"
            raw_dir = out_root / "raw"
            raw_dir.mkdir(parents=True, exist_ok=True)
            base_path = raw_dir / "indoor_59495275.jpg"
            sha12_path = raw_dir / f"indoor_59495275_{raw_sha[:12]}.jpg"
            orig_base = b"existing-base-collision"
            orig_sha12 = b"existing-sha12-collision"
            base_path.write_bytes(orig_base)
            sha12_path.write_bytes(orig_sha12)

            res = cd.reconstruct_from_manifest(
                manifest_path,
                out_root,
                fetch_missing_raw=True,
                sleep_sec=0.0,
                download_fn=lambda url: raw_bytes,
            )
            self.assertEqual(res["downloaded_raw_files"], 1)
            self.assertEqual(res["rebuilt_entries"], 2)
            self.assertEqual(base_path.read_bytes(), orig_base)
            self.assertEqual(sha12_path.read_bytes(), orig_sha12)
            sha64_path = raw_dir / f"indoor_59495275_{raw_sha}.jpg"
            self.assertTrue(sha64_path.is_file())
            self.assertEqual(cd._sha256_file(sha64_path), raw_sha)
            self.assertEqual(
                sorted(p.name for p in raw_dir.iterdir()),
                sorted([base_path.name, sha12_path.name, sha64_path.name]),
            )

    def test_reconstruct_download_triple_collision_raises_runtime_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest_path, raw_bytes, raw_sha = self._build_single_jpeg_fixture(
                root, pageid=59495275, stratum="indoor"
            )
            out_root = root / "recon_triple"
            raw_dir = out_root / "raw"
            raw_dir.mkdir(parents=True, exist_ok=True)
            base_path = raw_dir / "indoor_59495275.jpg"
            sha12_path = raw_dir / f"indoor_59495275_{raw_sha[:12]}.jpg"
            sha64_path = raw_dir / f"indoor_59495275_{raw_sha}.jpg"
            orig_base = b"existing-base-collision"
            orig_sha12 = b"existing-sha12-collision"
            orig_sha64 = b"existing-sha64-collision"
            base_path.write_bytes(orig_base)
            sha12_path.write_bytes(orig_sha12)
            sha64_path.write_bytes(orig_sha64)

            with self.assertRaisesRegex(RuntimeError, "all candidate paths collided"):
                cd.reconstruct_from_manifest(
                    manifest_path,
                    out_root,
                    fetch_missing_raw=True,
                    sleep_sec=0.0,
                    download_fn=lambda url: raw_bytes,
                )
            self.assertEqual(base_path.read_bytes(), orig_base)
            self.assertEqual(sha12_path.read_bytes(), orig_sha12)
            self.assertEqual(sha64_path.read_bytes(), orig_sha64)
            self.assertEqual(
                sorted(p.name for p in raw_dir.iterdir()),
                sorted([base_path.name, sha12_path.name, sha64_path.name]),
            )


if __name__ == "__main__":
    unittest.main()
