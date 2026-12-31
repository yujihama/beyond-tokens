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


if __name__ == "__main__":
    unittest.main()
