# V5 ボトルネック段階比較（PR #5）実測報告

本報告は、事前分割で重複を排除した `v3` データ群（`v5_07_wikimedia_cc0_pd_colab_v3`）と凍結済み [事前登録票](preregistration_V5_bottleneck_pr5.md)（`v5c_pr5`）に基づき、`google/gemma-4-12B-it`（`gemma4_12b`）の視覚属性情報の低下段階を切り分けた実測記録である。全成果物で `gate_verdict_allowed=false` を保持し、双方向通信 V6 の移行判定は保留を維持する。

## 目的と PR #4 からの位置づけを示す

PR #4（`study/visual-communication-pr4`、コミット `54b1682c0684265128318010e37432bb0da7871c`、無変更で維持）では、`v5c_r2` の `gemma4_12b`（`controlled_768`）において第12層リッジ回帰プローブが `0.947266`、`structured_ja_2048` が `0.835938` を示した一方、1層線形変換器経由で凍結受信側 B へ連続スロットを注入した `decoder_1layer_4x4_linear` が `0.264648` にとどまり、`eligible_for_v6=false` となった（[visual_v5_colab_pr4.md](visual_v5_colab_pr4.md)）。

PR #5（`study/v5-bottleneck-pr5`）では、`v5_eval` を開く前に次の6件の事前修正を反映したうえで、同一の第12層信号から得た予測値を数値表テキストとして受信側 B へ渡す比較試験 `bottleneck-compare` を実施した。

- H1（`post_image_tail_sha256` 結合）: `_build_arm_ckpt_meta` と実行パスに `post_image_tail` プロンプトハッシュを結合し、変更時のキャッシュ失効・再計算を強制（[colab_v5.py](../experiments/vision/colab_v5.py)）
- H2（`step_peak_reserved_bytes` 必須検査）: 読み込み済み `messages.jsonl` および `signals/*.pt` の `step_peak_reserved_bytes` 欠落を `ValueError`、不正値または85%上限超過を `RuntimeError` として拒否（[colab_v5.py](../experiments/vision/colab_v5.py)）
- H3a（再現手順整備）: `colab_dataset fetch` / `build` の `--cache-root`・`--raw-cache-root` 指定、および `dev` 完了後・`v5_eval` 開始前の事前登録票記入項目を明文化（[README.md](../experiments/vision/README.md)）
- H3b（`v5_eval` 前提ゲート強化）: `--force-diagnostic` 指定時を含めて `dev_start_check.json` と5アーム名・`best_ja_embed_arm` 一致を必須化し、`extract-and-generate` に `--prereq-mode bottleneck` を追加（[colab_v5.py](../experiments/vision/colab_v5.py)）
- F1（日本語首位復元パーサ更新）: 説明否定（`わけではありませんが` 等）の誤切断防止と並列象限表現の集合処理を追加し、`JA_SCORER_VERSION` を `ja_winner_recovery_v6` へ更新（[colab_v5.py](../experiments/vision/colab_v5.py)、[v5_study.py](../experiments/vision/v5_study.py)）
- F2（`00145d1` パーサ内訳訂正）: PR #4 報告の「`redness` 以外未検出」を、`redness` `128/128` 正解・他3属性は各 `91` 未検出（`missing_winner`）＋`37` 誤検出（識別率 `(128 + 3 × 37) / 512 = 46.68%`、正答率 `25.00%`）へ訂正（[visual_v5_colab_pr4.md](visual_v5_colab_pr4.md)）

以降の段階比較では、経路を次の記号で区別する。

- `①`: `layer12_probe_direct_argmax`（第12層リッジ回帰の生予測値による首位）
- `①'`: `layer12_probe_rounded_6dec_argmax`（符号付き小数6桁・偶数丸め後の首位）
- `②`: `layer12_predicted_table_to_b`（丸め後予測値を固定数値表テキストとして受信側 B へ入力）
- `③`: `oracle_numeric_table_to_b`（正解数値表テキストを受信側 B へ入力）
- `④`: `decoder_layer12_4x4_linear`（第12層16ベクトルを1層線形変換器で受信側 B の連続スロットへ注入）

## 分割前重複排除データセット（`v3`）の監査結果を示す

研究者は `colab_dataset.py` の `fetch-v3` と `build-v3 --dedup-commons-api` で [v5_colab_v3_manifest.json](../experiments/vision/v5_colab_v3_manifest.json)（`416` 親・`1,088` エントリー、`v2` 加工刺激仕様）と [dataset_audit_v3.json](../results/vision/v5_colab/dataset_audit_v3.json) を構築した。Wikimedia Commons API の wikitext と `extmetadata` は `1,299` 件のユニーク `pageid` すべてについて取得済みであり、`915` 候補を走査して重複・近接クラスタを分割前に統合した。

- クラスタ統合内訳（全 `1,299` ノード → `1,164` クラスタ、複数構成クラスタ `109` 件、過去 `800` 親を含む複数クラスタ `84` 件）: `other_versions=2`、`museum_accession=23`、`museum_object_name=6`、`series_stem=5`、`series_prefix=38`、`adjacent_pageid_same_artist=61`（閾値 `100`）、各 SHA-256 一致 `0`
- 選抜時の除外件数: `grayscale_or_tie=39`、`eval_linked_to_historical_800=18`、`cluster_already_used_in_v3=15`、`linked_to_v2_eval=12`、`linked_to_v5_initial=10`、`eval_perceptual_near_dup=9`、`corrupt_icc_or_size=4`、`perceptual_near_dup=2`
- 分割構成と由来: `smoke=32`（`indoor=11`/`street=11`/`nature=10`、`v2` 再利用 `24`・未使用キャッシュ `3`・新規取得 `5`）、`train=128`（`43`/`43`/`42`、再利用 `122`・新規 `6`）、`dev=128`（`43`/`43`/`42`、再利用 `119`・未使用キャッシュ `3`・新規 `6`）、`v5_eval=128`（`43`/`43`/`42`、全件新規、`unused_raw_cache=36`・新規取得 `92`）
- 難易度帯（`controlled_768`）: `train`/`dev`/`v5_eval` 各 `tier1_subtle=44`・`tier2_moderate=44`・`tier3_clear=40`（`smoke`: `12`/`12`/`8`）
- ラテン方格均衡: `train`/`dev`/`v5_eval` の全4属性で各象限 `32/32/32/32` 均等（`question_only_prior=0.25`、`best_question_blind=0.25`）
- 刺激生成収束: `416/416` 収束（失敗 `0`、試行回数 `{1: 408, 2: 6, 3: 2}`、平均反復 `9.1875`、最大 `30`）

重複検査4表（`within_v3_overlaps`、`v3_eval_overlaps_vs_historical_800`、`v3_non_eval_overlaps_vs_prior_eval_224`、`v3_non_eval_overlaps_vs_v5_initial_384`）では、`wikimedia_pageid`、`dedup_cluster_id`、`other_versions_component`、`museum_accession`、`museum_object_name`、`series_stem`、`series_prefix`、および該当する SHA-256 項目のすべてで重複 `0` 件が記録された。16×16×3 知覚特徴の境界値（閾値 `cosine <= 0.985` かつ `MAD >= 12.0`）は、全 `v3` 対初回 V5 が `max_cosine=0.984809` / `min_mad=20.696615`、`v3` 非 `eval` 対 `v2` `eval` が `0.982555` / `21.817708`、`v3` `eval` 対全 `v2` および `v3` 内部異親対がいずれも `0.983935` / `18.662760` であった。

CPU 上の固定プロセッサ照合（`Qwen/Qwen3.8-27B`・`google/gemma-4-12B-it`）では、`natural_768` と `controlled_768` の両方が `416/416` 共同比較可能・両モデルとも `exact_uint8_match=416/416`・反転 `0` 件・同点 `0` 件であった（`Qwen`: `576` トークン、`Gemma`: 有効 `256`・パディング `24`）。`dev` 専用 `controlled_448` は `128/128` 共同比較可能で `448` 対 `768` 反転 `0/128`、`natural_448` は `Gemma` 側で `3` 件反転し `125/128` 共同比較可能・`448` 対 `768` 反転 `24/128`（`contrast=8`、`detail=17`）であった。

- `dev_rgb_merkle_sha256`: `natural_768=3a9dbdece048b212138d1a41bc4778fa1313d13ed25517003292b6ffe7bea7c8`、`controlled_768=f6f736c34f9032b837e0c07037a316d832ef56058abb780a2994471393837588`、`natural_448=a9585bc16f8f83c96e4bd37e69651b0e2356cec15b1eabaf1cb2b9c2e97112c6`、`controlled_448=4a9adbe3b403725f59a5c8f9835a441a43b5816697def4d2b14a32cd63b7422d`
- `v5_eval_rgb_merkle_sha256`: `natural_768=5655658b1dc7b76a900aed4aea8cbe05ef5df82a7dcbaf99b78f89921a42d816`、`controlled_768=928173bbcb4f46dd1a8fc8157d87a5f0139a55a8b5992c42fe017471e3b2d7bc`
- 評価群完全攪乱順列（`eval_parents.csv` 照合済み）: `derangement_seed=20261231`、`128` 親中 `128` 親で全単射・不動点 `0`・異場面 `128/128`、`derangement_map_sha256=dab643d8c2bd3aa39859a7a9fabf4847b716d2fcd6e0fdc3c1488eabf98757b5`
- 事後読み取り専用監査（Commons API キャッシュ・分割間作者重複）: `commons_metadata_cache.json` の全 `1,299` `pageid` について API 取得エラー `0` 件・欠損 `0` 件を確認済み（Round 1 修正後の `colab_dataset.py` は不完全メタデータを `RuntimeError` で拒否）。同一作者の分割間共有数（`shared_artist_cross_split`）は `v5_eval` 対 `train+dev` が `24` 作者・`29` 評価親、`v5_eval` 対 `train+dev+smoke` が `25` 作者・`31` 評価親、`train` 対 `dev` が `23` 作者（ただし同作者で `pageid` 差 `<=100` の組は `adjacent_pageid_same_artist=0`）。

## 実行環境・事前登録・VRAM 管理を記録する

- 実行環境: Google Colab `NVIDIA A100-SXM4-40GB`（総 VRAM `42,405,855,232` B、85%上限 `36,044,976,947` B、`bf16_native_supported=true`）、Linux `6.6.159+`、Python `3.13.18`、PyTorch `2.14.1+cu130`（CUDA `13.0`）、Transformers `5.27.1`、NumPy `2.4.6`、Pillow `13.0.0`
- 対象モデル（本体凍結・BF16 非量子化）: `google/gemma-4-12B-it`（revision `43c9d014b231474fa7212dbb48a762566c2b255d`、`Gemma4UnifiedForConditionalGeneration`、`bf16_weight_bytes=23,919,549,408` B、配布全7ファイル SHA-256 は [models_colab.json](../experiments/vision/models_colab.json) および [summary.json](../results/vision/v5_colab/v5c_pr5/gemma4_12b/controlled_768/summary.json) と全件一致）
- Stage C 凍結コミット: `f68fbe7362c6a0e896d3e65888c15da412b89d3d`（[preregistration_V5_bottleneck_pr5.md](preregistration_V5_bottleneck_pr5.md) SHA-256 `1aace592cbc5d7a66c33aceb9657d6eddcc3cfb5195f4b9016c2ddfb772d93dc` は `summary.json` の `prereg_sha256` と一致するバイト凍結版として維持）
- `zlib` 差への対応と事前検証の範囲開示: Windows ローカル作成環境（`zlib 1.3.1`）と Colab Linux（`zlib 1.3`）の圧縮差により可逆 PNG のバイト列ハッシュが異なったため、全画像の復号 RGB `uint8` ハッシュ（`rgb_sha256`）とマークル SHA-256 で画素完全一致を確認した。Stage A/B は `colab_v5.py`（`6e0d1800...`）上でメモリ上ラッパーにより復号 RGB 照合を実施し、Stage D（コミット `19a968e`）ではネイティブ `rgb_sha256` 検証を組み込んだ凍結版 `colab_v5.py`（`6b9e414f...`）をラッパーなしで直接実行した。なお Stage D 時点で `v5_eval_rgb_merkle_sha256` は事前再構成スクリプト側で照合され、`colab_v5.py` 内にはマークル計算関数は含まれず `_load_png_verified` による画像単位の `rgb_sha256` 検証が実行された。また Round 1 外部レビュー対応で `_check_bottleneck_eval_prereqs` へ `ridge_alpha`・`gen_batch_size`・`eval_batch_size` の事前登録照合が追加された。
- VRAM 断片化と各段階の最大予約量（上限 `36,044,976,947` B）:
  - Stage A `preflight_768`: `32,440,844,288` B
  - Stage A `dev_start_check`（`gen8192`、`776` トークン生成）: `24,660,410,368` B
  - Stage B `extract-and-generate`（`train`/`dev`、`actual_gen_batch_sizes={"4": 256}`）: 抽出 `24,320,671,744` B、生成 `26,797,408,256` B
  - Stage B `bottleneck-compare --split dev`（`eval_batch_size=4`）: 初回は同一プロセス内で `bn_slot_vision_input_4x4` が断片化により `36,362,518,528` B へ達して自動停止したため、`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` を指定した新規プロセスで保存済みチェックポイントを再利用して完走し、`32,335,986,688` B（総 VRAM 比 `76.25%`）に収まった。
  - Stage D `extract-and-generate`（`v5_eval`、`actual_gen_batch_sizes={"4": 128}`）: 抽出 `23,997,710,336` B、生成 `25,572,671,488` B
  - Stage D `bottleneck-compare --split v5_eval`（`eval_batch_size=4`、`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`）: `25,572,671,488` B（総 VRAM 比 `60.30%`）
- ランタイム破棄: Stage D の取得・検証後に `delete_session` および `delete_runtime` が実行され、`list_runtimes` が `{}` であることが確認された。

## 開発群（`dev`）の開始確認と選定結果を示す

[dev_start_check.json](../results/vision/v5_colab/v5c_pr5/gemma4_12b/dev_start_check.json)（各128親・512問、`table_format_version=ja_6dec_v2`）では `controlled_768` のみが採用基準を満たした。解像度反転（512問）は `natural_768` 対 `natural_448` が `25/512`（`contrast=8`、`detail=17`）、`controlled_768` 対 `controlled_448` が `0/512` であった。

| 課題（`v3` `dev`） | `direct_image` | `numeric_table` | `none_text`（95%CI） | 属性別 `direct_image`（`red`/`bri`/`con`/`det`） | 難易度別（`t1`/`t2`/`t3`） | 採用 |
| --- | ---: | ---: | --- | --- | --- | --- |
| `natural_768` | `0.416992` | `0.992188` | `0.242188`（`[0.207031, 0.277344]`） | `0.390625`/`0.460938`/`0.355469`/`0.460938` | `0.389205`/`0.448864`/`0.412500` | `false` |
| `controlled_768` | `0.804688` | `1.000000` | `0.250000`（`[0.218750, 0.281250]`） | `0.976562`/`0.570312`/`0.921875`/`0.750000` | `0.715909`/`0.829545`/`0.875000` | `true` |
| `natural_448`（診断） | `0.417969` | `0.994141` | `0.251953`（`[0.216797, 0.287109]`） | `0.394531`/`0.437500`/`0.351562`/`0.488281` | `0.389205`/`0.440341`/`0.425000` | `false` |
| `controlled_448`（診断） | `0.744141` | `1.000000` | `0.250000`（`[0.218750, 0.281250]`） | `0.945312`/`0.500000`/`0.960938`/`0.570312` | `0.681818`/`0.767045`/`0.787500` | `false` |

[dev_bottleneck_selection.json](../results/vision/v5_colab/v5c_pr5/gemma4_12b/controlled_768/dev_bottleneck_selection.json)（`controlled_768`、`dev` 128親・512問、`ridge_alpha=1.0`、`derangement_map_sha256=eaddde7eb85db3a55901878eb40f1301e187f04686f8d0d246684ce87a017cbd`）の11条件実測値を以下に示す。`fit_train_ridge_predictor`（`colab_v5.py`）の双対リッジ回帰は標準化特徴グラム行列へ `ridge_alpha × D = 1.0 × 61,440 = 61,440` の対角正則化を加える仕様であり（`D = 16 × 3,840`）、`dev` 回帰指標は生値で `MAE=0.060125`・`R^2=0.863302`（丸め後 `MAE=0.060125`・`R^2=0.863301`）であった。線形変換器（各 `14,749,440` パラメータ、5エポック、`scalar_embed_scale=61.967734`）の最終エポック `train_loss` と最良 `dev_loss` は、`decoder_layer12_4x4_linear` が `2.129915` / `2.017093`、`vision_input_4x4_linear` が `2.015788` / `1.950890` であった（いずれも4択一様分布の交差エントロピー `ln 4 ≈ 1.386294` を上回った）。

| 条件（`dev` `controlled_768`） | `accuracy` | `strict_valid` | `flip` | `valid_top1` | `valid_mass` | 属性別（`red`/`bri`/`con`/`det`） |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `layer12_probe_direct_argmax`（`①`） | `0.943359` | `0.943359` | `0.000000` | `1.000000` | `1.000000` | `0.929688`/`0.867188`/`0.976562`/`1.000000` |
| `layer12_probe_rounded_6dec_argmax`（`①'`） | `0.943359` | `0.943359` | `0.000000` | `1.000000` | `1.000000` | `0.929688`/`0.867188`/`0.976562`/`1.000000` |
| `layer12_predicted_table_to_b`（`②`） | `0.941406` | `0.941406` | `0.004557` | `1.000000` | `1.000000` | `0.929688`/`0.867188`/`0.968750`/`1.000000` |
| `oracle_numeric_table_to_b`（`③`） | `1.000000` | `1.000000` | `0.000000` | `1.000000` | `1.000000` | `1.000000`/`1.000000`/`1.000000`/`1.000000` |
| `structured_ja_2048` | `0.859375` | `0.859375` | `0.017578` | `1.000000` | `0.999996` | `0.960938`/`0.781250`/`0.882812`/`0.812500` |
| `decoder_layer12_4x4_linear`（`④`） | `0.244141` | `0.098633` | `0.897135` | `0.330078` | `0.416616` | `0.238281`/`0.238281`/`0.250000`/`0.250000` |
| `decoder_layer12_4x4_swapped` | `0.244141` | `0.073242` | `0.897135` | `0.330078` | `0.416616` | `0.195312`/`0.285156`/`0.246094`/`0.250000` |
| `layer12_predicted_table_swapped` | `0.234375` | `0.234375` | `0.004557` | `1.000000` | `1.000000` | `0.226562`/`0.226562`/`0.250000`/`0.234375` |
| `vision_input_4x4_linear`（補助） | `0.248047` | `0.000000` | `0.714844` | `0.000000` | `0.000708` | `0.242188`/`0.250000`/`0.250000`/`0.250000` |
| `vision_input_4x4_swapped`（補助） | `0.251953` | `0.000000` | `0.714844` | `0.000000` | `0.000708` | `0.257812`/`0.250000`/`0.250000`/`0.250000` |
| `none_text` | `0.250000` | `0.000000` | `0.833333` | `0.000000` | `0.001091` | `0.250000`/`0.250000`/`0.250000`/`0.250000` |

## 評価群（`v5_eval`）の主結果を示す

新規評価群 `v5_eval`（`controlled_768`、`128` 親・`512` 問・`2,048` シフト、[summary.json](../results/vision/v5_colab/v5c_pr5/gemma4_12b/controlled_768/summary.json)）における全11条件の実測値を示す。第12層リッジ回帰予測器の `v5_eval` 回帰指標は、生値で `MAE=0.062387`・`R^2=0.845951`（属性別 `R^2`: `red=0.609972`、`bri=0.493855`、`con=0.674102`、`det=0.800995`、丸め後 `MAE=0.062387`・`R^2=0.845951`）であった。

| 条件（`v5_eval` `controlled_768`） | `accuracy` | `strict_valid` | `flip` | `valid_top1` | `valid_mass` | 属性別（`red`/`bri`/`con`/`det`） |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `oracle_numeric_table_to_b`（`③`） | `1.000000` | `1.000000` | `0.000000` | `1.000000` | `1.000000` | `1.000000`/`1.000000`/`1.000000`/`1.000000` |
| `layer12_probe_direct_argmax`（`①`） | `0.949219` | `0.949219` | `0.000000` | `1.000000` | `1.000000` | `0.945312`/`0.906250`/`0.945312`/`1.000000` |
| `layer12_probe_rounded_6dec_argmax`（`①'`） | `0.949219` | `0.949219` | `0.000000` | `1.000000` | `1.000000` | `0.945312`/`0.906250`/`0.945312`/`1.000000` |
| `layer12_predicted_table_to_b`（`②`） | `0.943359` | `0.943359` | `0.003255` | `1.000000` | `1.000000` | `0.929688`/`0.906250`/`0.937500`/`1.000000` |
| `structured_ja_2048` | `0.871094` | `0.871094` | `0.015625` | `1.000000` | `0.999999` | `0.921875`/`0.812500`/`0.882812`/`0.867188` |
| `decoder_layer12_4x4_linear`（`④`） | `0.255859` | `0.111328` | `0.886719` | `0.402344` | `0.461168` | `0.269531`/`0.257812`/`0.246094`/`0.250000` |
| `decoder_layer12_4x4_swapped` | `0.252930` | `0.100586` | `0.886719` | `0.402344` | `0.461168` | `0.277344`/`0.242188`/`0.242188`/`0.250000` |
| `layer12_predicted_table_swapped` | `0.244141` | `0.244141` | `0.003255` | `1.000000` | `1.000000` | `0.242188`/`0.226562`/`0.250000`/`0.257812` |
| `vision_input_4x4_linear`（補助） | `0.250000` | `0.001953` | `0.724609` | `0.005859` | `0.006595` | `0.250000`/`0.250000`/`0.250000`/`0.250000` |
| `vision_input_4x4_swapped`（補助） | `0.253906` | `0.001953` | `0.724609` | `0.005859` | `0.006595` | `0.257812`/`0.257812`/`0.250000`/`0.250000` |
| `none_text` | `0.250000` | `0.000000` | `0.833333` | `0.000000` | `0.001091` | `0.250000`/`0.250000`/`0.250000`/`0.250000` |

- 全127他親留去の交換期待値（`(32 - s_i) / 127`、厳密成立 `latin_square_exact_32=true`）: `decoder_layer12_4x4_linear=0.249954`（実測 `0.255859` との差 `+0.005906`）、`layer12_predicted_table_to_b=0.244540`（実測 `0.943359` との差 `+0.698819`）
- 同一画像分離対（`768` 対）両問正答率: `③=1.000000`、`①=0.907552`、`②=0.895833`、`structured_ja_2048=0.777344`、`④=0.039062`、`decoder_layer12_4x4_swapped=0.036458`、`none_text=0.041667`

## 画像単位の対応付き差と信頼区間（`M=10`）を示す

場面層別（`indoor=43`、`street=43`、`nature=42`）の親事例対応ブートストラップ（`50,000` 回、`seed=20261227`、`M=10` 両側 `99.5%` Bonferroni CI）の結果を以下に示す。

| 比較ID | 比較内容 | 平均差 | 95%CI | 99.5% Bonferroni CI |
| --- | --- | ---: | --- | --- |
| 1 | `probe_direct_minus_slot_linear`（`① - ④`） | `+0.693359` | `[+0.654297, +0.731445]` | `[+0.636719, +0.747070]` |
| 2 | `pred_table_minus_slot_linear`（`② - ④`） | `+0.687500` | `[+0.647461, +0.726562]` | `[+0.630859, +0.742188]` |
| 3 | `probe_direct_minus_pred_table`（`① - ②`） | `+0.005859` | `[+0.000000, +0.013672]` | `[+0.000000, +0.017578]` |
| 4 | `oracle_table_minus_pred_table`（`③ - ②`） | `+0.056641` | `[+0.035156, +0.080078]` | `[+0.027344, +0.091797]` |
| 5 | `pred_table_minus_none_text`（`② - none`） | `+0.693359` | `[+0.654297, +0.730469]` | `[+0.636719, +0.746094]` |
| 6 | `pred_table_minus_pred_table_swapped` | `+0.699219` | `[+0.654297, +0.742188]` | `[+0.634766, +0.759766]` |
| 7 | `pred_table_minus_structured_ja_2048` | `+0.072266` | `[+0.037109, +0.107422]` | `[+0.023438, +0.123047]` |
| 8 | `slot_linear_minus_none_text`（`④ - none`） | `+0.005859` | `[-0.029297, +0.040039]` | `[-0.044922, +0.054688]` |
| 9 | `slot_linear_minus_slot_swapped` | `+0.002930` | `[-0.019531, +0.025391]` | `[-0.029297, +0.035156]` |
| 10 | `slot_linear_minus_structured_ja_2048` | `-0.615234` | `[-0.660156, -0.569336]` | `[-0.679688, -0.549805]` |

事前登録の判定保留規則に基づき、99.5% CI が `0` をまたぐ比較8（`④ - none`）と比較9（`④ - swapped`）は差の方向が未判定であり、比較3（`① - ②`）の下限は `0.000000` に接している。一方、比較1・2・4・5・6・7・10 の 99.5% CI は `0` を含まない。

## 段階別の低下分解と保存済み本文・バイト数分析を示す

全 `128` 評価画像の保存済み本文・トークン ID・生予測値・丸め後予測値・シフト別選択は [transmitted_messages_eval.json](../results/vision/v5_colab/v5c_pr5/gemma4_12b/controlled_768/transmitted_messages_eval.json) に記録されている。

- `① → ①'`（6桁丸め）: `rounding_argmax_changed_questions=0`、`rounding_induced_ties=0`（低下 `0.000000`）
- `③`（正解数値表の読解）: 誤答 `0/512` 問、`0/2,048` シフト（受信側 B の数値表読解エラーなし）
- `②` と `①` の一致率: `509/512`（`0.994141`、シフト単位 `2,037/2,048 = 0.994629`）。`①` 正解時は `483/486`（`0.993827`）、`①` 不正解時は `26/26`（`1.000000`）であり、予測表を経由してもプローブ誤答時の予測がそのまま再現された。
- `②` が `①` と不一致であった3問（いずれも `①`・`①'`・`ja_winner_recovery_v6` は正解象限を特定済みで、B 側読み出しのみ誤答）:
  - `P_c5v3_v5_eval_indoor_003_c768` / `contrast`: 正解・予測首位 `top_left`（`+0.331197` 対次点 `bottom_right` `+0.185643`、差 `0.145554`）に対し B は `bottom_right`（シフト `['bottom_right', 'bottom_right', 'bottom_right', 'top_left']`）
  - `P_c5v3_v5_eval_nature_084_c768` / `redness`: 正解・予測首位 `bottom_right`（`+0.092518` 対次点 `bottom_left` `+0.057327`、差 `0.035191`）に対し B は `bottom_left`（シフト `['bottom_left', 'bottom_right', 'bottom_left', 'bottom_left']`）
  - `P_c5v3_v5_eval_street_092_c768` / `redness`: 正解・予測首位 `top_left`（`-0.027613` 対次点 `bottom_right` `-0.035124`、差 `0.007511`）に対し B は `bottom_right`（シフト `['bottom_right', 'bottom_right', 'bottom_right', 'bottom_right']`）
- `②` の `ja_winner_recovery_v6` 非特定3件の原因: クリップなしのリッジ回帰予測値全 `2,048` 要素（`128 × 4 × 4`）のうち、`detail` の非首位象限3要素のみが負値（許容範囲 `[0, 1]` 外）となったため、規則読取パーサが当該数値を除外し `numeric_quadrant_count=3`（`missing_winner`）と分類した。丸めによる同点発生ではなく、受信側 B は3問とも全4シフトで正解象限を選択した（`receiver_accuracy_when_winner_not_correct = 3/29 = 0.103448`）。
  - `P_c5v3_v5_eval_nature_063_c768` / `detail`（`bottom_right`）: `-0.001084`（生値 `-0.001083775073411869`、首位・正解 `top_left` `+0.086568`）
  - `P_c5v3_v5_eval_street_103_c768` / `detail`（`top_left`）: `-0.002233`（生値 `-0.0022330463056710395`、首位・正解 `bottom_left` `+0.103866`）
  - `P_c5v3_v5_eval_street_112_c768` / `detail`（`top_left`）: `-0.000357`（生値 `-0.0003574260521033712`、首位・正解 `bottom_right` `+0.110267`）
- `④` と `①` の一致率と象限崩壊: 一致率は `123/512`（`0.240234`、`①` 正解時 `119/486`、不正解時 `4/26`、シフト単位 `500/2,048 = 0.244141`）。予測象限は `top_left=353`、`top_right=146`、`bottom_left=0`、`bottom_right=1`、`tied=12` へ偏り、配置入替時の回答反転率 `flip` は `0.886719`、シフト記号分布は `A=1`/`B=497`/`C=189`/`D=1,294`/`tied=67` であった（`none_text` は `top_left=128`/`top_right=384`/`bottom_left=0`/`bottom_right=0`、`A=0`/`B=640`/`C=0`/`D=1,280`/`tied=128`）。対照的に `②` は `top_left=126`/`top_right=123`/`bottom_left=131`/`bottom_right=132`（`tied=0`）、`A=511`/`B=511`/`C=514`/`D=512` であった。

[message_stats.json](../results/vision/v5_colab/v5c_pr5/gemma4_12b/controlled_768/message_stats.json)（ワイヤー追加分 `27` B = 送信ヘッダー `送信者からの説明:\n` `26` B ＋ 末尾改行 `\n` `1` B、`ja_winner_recovery_v6`）による長さと首位復元の比較を示す。`structured_ja_2048` の送信生成長は最小 `592`・最大 `1,028`・平均 `732.88` トークンであり、`2,048` 上限到達は `0/128` 件であった。

| 条件 | 本文 / ワイヤー UTF-8 バイト（平均 / 最大） | 受信本文トークン（平均） | 受信総トークン（平均） | 首位特定可能率 | 首位復元正答率（条件付き） | B 正答率（復元正 / 非正） |
| --- | --- | ---: | ---: | ---: | --- | --- |
| `structured_ja_2048` | `2,871.63` / `4,360` B、wire `2,898.63` / `4,387` B | `731.87` | `826.37` | `0.900391`（`461/512`） | `0.804688`（`412/461=0.893709`） | `0.987864` / `0.390000` |
| `layer12_predicted_table_to_b`（`②`） | `939.00` / `939` B、wire `966.00` / `966` B | `381.00` | `475.50` | `0.994141`（`509/512`） | `0.943359`（`483/509=0.948919`） | `0.993789` / `0.103448` |
| `oracle_numeric_table_to_b`（`③`） | `939.00` / `939` B、wire `966.00` / `966` B | `381.00` | `475.50` | `1.000000`（`512/512`） | `1.000000`（`512/512=1.000000`） | `1.000000` / 該当なし |

`structured_ja_2048` の `ja_winner_recovery_v6` 属性別内訳は、`redness` が `unique=115`（正解 `111`）・`missing=13`、`brightness` が `unique=106`（正解 `88`）・`missing=20`・`tied=2`、`contrast` が `unique=124`（正解 `109`）・`missing=4`、`detail` が `unique=116`（正解 `104`）・`missing=10`・`tied=2`（全属性で `contradictory=0`、計 `unique=461`・`missing=47`・`tied=4`・正解 `412`）であった。`②` は `structured_ja_2048` より平均送信ワイヤーバイトが `1,932.63` B 短く（`structured_ja_2048` 比 `33.33%`、`66.67%` 減）、正答率で `+0.072266`（`99.5%` CI `[+0.023438, +0.123047]`）上回った。

## 実測結果・仮説・未実施の計画・判断できない範囲を分ける

### 実測した結果を示す

- 事前分割で重複排除された新規 `v3` `v5_eval`（`128` 親・`512` 問）において、`gemma4_12b` 第12層から抽出して線形回帰した値の直接正答率 `①` は `0.949219`、丸め後 `①'` も `0.949219`（反転 `0`・同点 `0`）、同じ予測値を固定数値表テキストとして受信側 B へ渡した `②` は `0.943359`、正解数値表 `③` は `1.000000`（誤答 `0/512`）、`structured_ja_2048` は `0.871094` であった。
- 同じ第12層信号を1層線形変換器で受信側 B の連続スロットへ入力した `④`（5エポック、`train_loss=2.129915`、`best_dev_loss=2.017093` > `ln 4 ≈ 1.386294`）は `0.255859`（`strict_valid=0.111328`、`flip=0.886719`、象限 `top_left=353`/`top_right=146`/`bottom_left=0`/`bottom_right=1`）にとどまり、`vision_input_4x4_linear`（`0.250000`）と同様に機会水準付近であった。なお本評価設計には機会水準を上回る連続スロットの陽性対照条件は含まれない。`① - ④ = +0.693359`（`99.5%` CI `[+0.636719, +0.747070]`）、`② - ④ = +0.687500`（`99.5%` CI `[+0.630859, +0.742188]`）の差が観測された。
- V6 移行判定の前提は変更しておらず、`gate_verdict_allowed=false` として V6 は保留を継続する。

### 仮説を示す

- 同一の128画像・512問で `①`（`0.949219`）・`②`（`0.943359`）・`③`（`1.000000`）が高水準を維持する一方、`④`（`0.255859`、`valid_top1=0.402344`、`valid_mass=0.461168`、`flip=0.886719`）が機会水準付近にとどまった観測は、第12層抽出・6桁丸め・数値表読解ではなく連続スロット入力変換経路に低下要因が存在する仮説と整合的である。
- さらに `④` と `vision_input_4x4_linear` の双方が `best_dev_loss > ln 4` を示した点は、1層線形変換器（`train` `128` 親・`5` エポック）の最適化・表現力不足、凍結受信側 B の埋め込み空間と連続スロットの非線形・ノルム・位置整合の不一致、または連続スロット実装上の未知の欠陥のいずれとも整合的である。ただし本試験だけではこれらを分離できない。

### 未実施の計画を示す

- 受信側連続入力変換の再設計検証: 事前登録と対象分割の固定が完了した段階で、非線形変換器、学習データ拡張または反復数増加、受信側プレフィックス・LoRA 等の適応手法、あるいは層間 KV 注入を同一の `②`・`structured_ja_2048` 比較基準上で検証する。
- `Qwen/Qwen3.8-27B` の同条件測定: 非量子化 BF16 で85%上限を満たす 80 GB 級以上の GPU ランタイムを確保できた段階で、同一の `v3` マニフェスト（`v5_colab_v3_manifest.json`）上で `bottleneck-compare` を実施する。
- 人手5名以上による印象評価および双方向通信 V6 は未実施である。

### 実験結果から判断できない範囲を示す

- 機会水準を上回る連続スロットの陽性対照が未実施のため、連続スロット経路自体の原理的上限、1層線形変換器の学習不足・容量不足、表現空間・位置整合の不一致、および連続スロット評価ハーネスの未知の欠陥の寄与比率は判断できない。
- 4属性の固定数値表による成功結果だけから、自然言語一般の表現限界や無加工自然写真（`natural_768`、`dev` で不採用）への一般化は判断できない。
- `②` の実送信 `966` B と `structured_ja_2048` の平均 `2,898.63` B では情報形式と長さが同時に異なるため、同バイト数に揃えた自然言語対数値表の優劣は判断できない。
- `Qwen/Qwen3.8-27B` を含む他モデル・別層（12層以外）・別解像度・他タスクで同様の段階差が生じるかは判断できない。
- `④ - none_text`（`99.5%` CI `[-0.044922, +0.054688]`）および `④ - swapped`（`[-0.029297, +0.035156]`）の差の方向は判断できない。

## CPU 検証コマンドと成果物ハッシュを記録する

以下のコマンドで凍結済み `v5c_pr5` を CPU 照合できる。Round 2 までの修正を経た `verify_bottleneck_summary` は、純粋 LF、全 JSON/CSV・事前登録票・マニフェストの SHA-256、git 管理外 `.pt` キャッシュ（`adapters_bottleneck_*`・`ridge_probe_*`）の記録済み SHA-256 結合、`dev_start_check_sha256`、`ridge_alpha`（`(?![0-9.])` 境界照合）、`eval_batch_size` および `gen_batch_size`（`summary.json` 欠落時は `extract_summary_v5_eval.json` を必須化し `exp_id`・`model_key`・`task`・`manifest_sha256` を照合）、`raw_predicted_values` からの6桁丸め予測表およびマニフェスト `oracles` からの正解表の再生成、`eval_ridge_metrics`・`eval_ridge_metrics_rounded_6dec` の再計算、`ja_winner_recovery_v6` および `message_stats.json` のメタデータ（`exp_id`・`model_key`・`task`・`ja_scorer_version`）・統計値再計算、`BOTTLENECK_ALL_ARMS` 全11条件の `arms`・`eval_parents.csv`・`transmitted_messages_eval.json` 存在検査、`per_question` と全11条件の `accuracy`・`parent_mean_accuracy`、`oracle_table_b_total_shifts` を含む `stage_drop_diagnostics` 集計値、`loo_donor_expectation` 必須2条件（凍結済み `transmitted_messages_eval.json` に `avg_semantic_logits` が保存されていないため厳密均衡下の `(32 - s_i) / 127` 恒等式で照合）、置換写像の全単射性、ならびに `M=10` ブートストラップ CI を検査する。一方、生モデルロジットを要する指標や本検査の対象外集計（`strict_valid_accuracy`、`cross_shift_flip_rate`、`full_vocab_top1_is_valid_rate`、`mean_full_vocab_valid_mass`、`mean_shift_accuracy`、`p0_accuracy`、および `stage_drop_diagnostics.quadrant_and_letter_distributions`）は CPU では再計算されない。

```sh
python -m experiments.vision.colab_v5 --verify results/vision/v5_colab/v5c_pr5/gemma4_12b/controlled_768/summary.json --manifest experiments/vision/v5_colab_v3_manifest.json
```

| ファイル | サイズ（B） | SHA-256 |
| --- | ---: | --- |
| [colab_v5.py](../experiments/vision/colab_v5.py) | `354,657` | `c80d9c1c458e5853dfb84a25050e7c20d8606e5edd4b747788116c6a06992d70` |
| [v5_study.py](../experiments/vision/v5_study.py) | `227,753` | `28a13826bd8db3abae642c726df5e1747e164c6616ba10f1155f257869c87319` |
| [colab_dataset.py](../experiments/vision/colab_dataset.py) | `247,881` | `cb99ffb491891d44ba22b062e56ed85b85926abdfe28a2142ebe0ac653a1cb6f` |
| [v5_colab_v3_manifest.json](../experiments/vision/v5_colab_v3_manifest.json) | `6,766,105` | `2abc5bc25142729623e4f2247abfc969a00eea3af69a05624912e37551caed0e` |
| [dataset_audit_v3.json](../results/vision/v5_colab/dataset_audit_v3.json) | `51,038` | `2f309735b868c51ee33d2d8dfd90f45a9f02a9fa1e7394ca3c50a6514f10c4d3` |
| [preregistration_V5_bottleneck_pr5.md](preregistration_V5_bottleneck_pr5.md) | `17,968` | `1aace592cbc5d7a66c33aceb9657d6eddcc3cfb5195f4b9016c2ddfb772d93dc` |
| [preflight_768.json](../results/vision/v5_colab/v5c_pr5/gemma4_12b/preflight_768.json) | `5,192` | `5ad3e3698e1d42d62a64ebe414fd1a75d3acfc4d7583d97a5e9416d037e6f1d5` |
| [dev_start_check.json](../results/vision/v5_colab/v5c_pr5/gemma4_12b/dev_start_check.json) | `41,806` | `6620fceac104daed50398ee8bade718079f977340c3766588375baea3ada716f` |
| [extract_summary_train_dev.json](../results/vision/v5_colab/v5c_pr5/gemma4_12b/controlled_768/extract_summary_train_dev.json) | `1,541` | `4a44ecbb2df12070113a03b482864920546fe033c303e50b0f827fc278ea961a` |
| [dev_bottleneck_selection.json](../results/vision/v5_colab/v5c_pr5/gemma4_12b/controlled_768/dev_bottleneck_selection.json) | `37,060` | `6a57b7d1d425130fe914d1739d969702bebec65ef7d7fdc2bbbec1f10d47ab19` |
| [extract_summary_v5_eval.json](../results/vision/v5_colab/v5c_pr5/gemma4_12b/controlled_768/extract_summary_v5_eval.json) | `1,594` | `9bc563fe168fed461b4c11d5fb5c0e524a3423bc6704f9f1d9b0b2ff4d086d11` |
| [summary.json](../results/vision/v5_colab/v5c_pr5/gemma4_12b/controlled_768/summary.json) | `44,681` | `532cf200de5a6062cf0b3d4120fdd777e9ef4199e746b96ad1a68b90638a706f` |
| [eval_parents.csv](../results/vision/v5_colab/v5c_pr5/gemma4_12b/controlled_768/eval_parents.csv) | `30,705` | `c8752b83b33e9e0a820474b11c0e9dcdf177a3ba8a456d8b1d886d26a251953e` |
| [message_stats.json](../results/vision/v5_colab/v5c_pr5/gemma4_12b/controlled_768/message_stats.json) | `3,031` | `b8ba5520503ae9b5b55a0ee1322054efa2cd4557240c9e7373eb4678e43e3a25` |
| [transmitted_messages_eval.json](../results/vision/v5_colab/v5c_pr5/gemma4_12b/controlled_768/transmitted_messages_eval.json) | `12,394,453` | `922b030e46e834a01d248ddcb94a93d11870150045b33492865e8c6e7cfc0c4e` |

- git 管理外の凍結キャッシュ（`dev_bottleneck_selection.json`・`summary.json` 照合済み）: `adapters_bottleneck_gemma4_12b_controlled_768.pt`（`118,061,281` B、`16711a128ff6a297732861bcf8910f5a4434d1c12a057652d94242182b458a88`）、`ridge_probe_gemma4_12b_controlled_768.pt`（`63,922,211` B、`e4838b03f700bddfe147b69def8bc8dc741bd2388ac5eb1c197df59cb36fa21e`）
