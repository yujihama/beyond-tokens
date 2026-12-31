# PR #5 外部レビュー対応記録

PR #5（`study/v5-bottleneck-pr5`、差分: `54b1682c0684265128318010e37432bb0da7871c..19a968ee41bbcae9bf1030d417ed90388c6584a9`）に対する Round 1 外部レビュー2件の指摘計11件（`GPT-6.3-Astra` 4件、`Claude Fable 5.2` 7件）、およびコミット `2a1d8205b759a6dbca897372c1460bc8f8b28309` に対する Round 2 差分レビュー2件の残指摘への対応方針と検証結果を記録します。GPU 再測定、凍結済み PR #5 のデータ・事前登録票・評価結果（`experiments/vision/v5_colab_v3_manifest.json`、`records/preregistration_V5_bottleneck_pr5.md`、`results/vision/v5_colab/dataset_audit_v3.json`、`results/vision/v5_colab/v5c_pr5/**`）、および凍結済み PR #1〜#4 の成果物は変更されていません。外部レビューは2ラウンドで完了し、Round 3 は実施しません。Round 2 最終修正コミットは `git log` の `2a1d8205b759a6dbca897372c1460bc8f8b28309..HEAD` に記録されます。

## 対象レビュー（原文リンク）

- [PR #5 Review R1 (GPT-6.3-Astra)](t3-thread://v2/02339952-7e5d-419f-93de-fe40a3f60db8/mcp:launch:3a3a1541631744dee796b3151455cb89ed4f1ea56af032607c71a8f5a3ee2837)
- [PR #5 Review R1 (Claude Fable 5.2)](t3-thread://v2/02339952-7e5d-419f-93de-fe40a3f60db8/mcp:launch:f56c1a38384f736dd3645bc8b27813b895b38c26e11d9eebf9847e9d8f2ae35b)

## Round 1 指摘と対応一覧

重要度の原文表記は各スレッドを参照してください。

| ID | レビュー元 | 対象・概要 | 判定 | 根拠と修正・検証内容 |
| --- | --- | --- | --- | --- |
| `R1-A1` (`P1-1`) | Astra | `v5_eval` 開始前の `ridge_alpha`・`gen_batch_size`・`eval_batch_size` の事前登録票結合不足 | 採択・作業ツリー修正済み | [colab_v5.py](../../experiments/vision/colab_v5.py) の `_check_bottleneck_eval_prereqs` に `ridge_alpha`・`gen_batch_size`・`eval_batch_size` を追加し、`ridge_probe_*.pt`・`dev_bottleneck_selection.json`・事前登録票・CLI 値の一致を強制。`extract-and-generate`（`prereq_mode="bottleneck"`）から `gen_batch_size`、`bottleneck-compare` から3引数すべてを渡し、以後の `v5_eval` `summary.json` へ `ridge_alpha` と `gen_batch_size` を記録。[test_vision_colab.py](../../tests/test_vision_colab.py) に不一致拒否テストを追加し通過。 |
| `R1-A2` (`P1-2`) | Astra | `verify_bottleneck_summary` の改ざん検出・再計算範囲不足 | 採択・作業ツリー修正済み | [colab_v5.py](../../experiments/vision/colab_v5.py) で `dev_start_check_sha256`、`ridge_alpha`、`eval_batch_size`、`gen_batch_size`（`extract_summary_v5_eval.json` 照合）、`raw_predicted_values` からの6桁丸め予測表およびマニフェストからの正解表の再生成、`ja_winner_recovery_v6` 全3テキスト条件×128画像、`message_stats.json`、`per_question` と全11条件の `accuracy`・`parent_mean_accuracy`、`stage_drop_diagnostics`、`loo_donor_expectation` の検証を追加。[test_vision_colab.py](../../tests/test_vision_colab.py) に改ざん拒否テストを追加し通過。 |
| `R1-A3` (`P2-1`) | Astra | `fetch_commons_metadata` / `build_v3_dataset` が API 失敗・欠損ページで空メタデータのまま継続する恐れ | 採択・作業ツリー修正済み | [colab_dataset.py](../../experiments/vision/colab_dataset.py) に `_validate_complete_commons_metadata`、`fetch_commons_metadata(..., strict=True)`、`build_v3_dataset(..., require_complete_commons_meta=True)` を追加し、失敗・欠損 `pageid` に `fetch_error` を付与して `RuntimeError` で停止する実装へ更新。凍結済み `commons_metadata_cache.json` の全 `1,299` `pageid` でエラー `0` 件・欠損 `0` 件を読み取り専用で確認済み。[test_vision_colab_dataset_v3.py](../../tests/test_vision_colab_dataset_v3.py) の失敗停止テスト通過。 |
| `R1-A4` (`P2-2`) | Astra | 日本語首位復元パーサの否定表現（`わけではありません`・`とは言えません`・`とは限りません` 等）および肯定慣用句（`間違いありません`・`ではないでしょうか`）の誤判定 | 採択・作業ツリー修正済み | [colab_v5.py](../../experiments/vision/colab_v5.py) と [v5_study.py](../../experiments/vision/v5_study.py) の `_TERMINAL_NEG_QUAD_SUFFIX_RE` および `_PREDICATE_NEG_RE` を更新。凍結済み `v5c_pr5` 全 `384` 本文に対する差分は `0` 件のため `JA_SCORER_VERSION = "ja_winner_recovery_v6"` を維持。両テストファイルへ新規回帰文を追加し通過。 |
| `R1-F1` (`#1`) | Fable | `visual_v5_bottleneck_pr5.md` の `実測した結果` における因果断定の行き過ぎ | 採択・作業ツリー修正済み | [visual_v5_bottleneck_pr5.md](../visual_v5_bottleneck_pr5.md) の `実測した結果` を同一128画像・512問での観測値（`①`・`②`・`③` が高水準、`④` と `vision_input_4x4_linear` が `best_dev_loss > ln 4` かつ機会水準付近、陽性対照なし）へ限定し、段階要因や連続スロット経路・最適化不足・ハーネス欠陥の切り分けを `仮説` および `実験結果から判断できない範囲` へ移動。 |
| `R1-F2` (`#2`) | Fable | `verify_bottleneck_summary` の検証範囲表現と実実装の乖離 | 採択・作業ツリー修正済み | `R1-A2` の検証強化とあわせ、[visual_v5_bottleneck_pr5.md](../visual_v5_bottleneck_pr5.md) 9節に検査項目（`.pt` の記録済み SHA-256 結合、`extract_summary_v5_eval.json` 照合、`avg_semantic_logits` 不在時の `(32 - s_i) / 127` 恒等式照合を含む）を明記。 |
| `R1-F3a` (`#3a`) | Fable | `v5_eval_rgb_merkle_sha256` 検査主体の開示と事前登録票の凍結状態 | 採択・作業ツリー修正済み | [visual_v5_bottleneck_pr5.md](../visual_v5_bottleneck_pr5.md) 3節で、[preregistration_V5_bottleneck_pr5.md](../preregistration_V5_bottleneck_pr5.md)（`1aace592...`）をバイト凍結版として維持した旨と、Stage D 時点でマークル SHA-256 は事前再構成スクリプト側で検証され、`colab_v5.py` 内では `_load_png_verified` が画像単位の `rgb_sha256` を検査した旨を開示。 |
| `R1-F3b` (`#3b`) | Fable | `ridge_alpha`・`gen_batch_size`・`eval_batch_size` の事前登録・`summary.json`・`verify` 結合 | 採択・作業ツリー修正済み | `R1-A1`・`R1-A2` により事前登録票照合・`summary.json` 記録・`extract_summary_v5_eval.json` 経由の `verify` 照合を統一実装。 |
| `R1-F4` (`#4`) | Fable | `experiments/vision/README.md` の凍結 `v3` 評価再現と新規 `v3` 再構築の混在 | 採択・作業ツリー修正済み | [README.md](../../experiments/vision/README.md) を「凍結済み `v5_colab_v3_manifest.json` を使って GPU 評価を再現する」と「`v3` 候補マニフェストを新規に再構築する」に分割し、必須履歴入力引数（`--base-ledger`・`--initial-manifest`・`--initial-processed-dir`・`--v2-manifest`・`--v2-cache-root`）、`--cache-root` と `--image-dir` の整合、ライブ API 変動、および取得失敗時の停止動作を明記。 |
| `R1-F5` (`#5`) | Fable | `v3` の分割間作者共有数と `adjacent_pageid_same_artist`・API エラー数の明示不足 | 採択・作業ツリー修正済み | [colab_dataset.py](../../experiments/vision/colab_dataset.py) の今後の監査出力へ `commons_metadata_fetch_error_count`、`disjointness_audit.adjacent_pageid_same_artist`、`shared_artist_cross_split` を追加。凍結済み `v5_colab_v3_manifest.json` の実測（`v5_eval` 対 `train+dev`: `24` 作者・`29` 親、`v5_eval` 対 `train+dev+smoke`: `25` 作者・`31` 親、`train` 対 `dev`: `23` 作者、`adjacent_pageid_same_artist=0`）を [visual_v5_bottleneck_pr5.md](../visual_v5_bottleneck_pr5.md) 2節へ追記。 |
| `R1-F6` (`#6`) | Fable | `左上が最も明るく影も少ない。` 等の副次 `も` 節境界による誤取り込み | 採択・作業ツリー修正済み | [colab_v5.py](../../experiments/vision/colab_v5.py) と [v5_study.py](../../experiments/vision/v5_study.py) に `_SECONDARY_TOPIC_MO_RE` を追加し、`pair_end` 後の `win_end` を非否定逆接および副次 `も` 節の手前で区切るよう制限（`_FEATURE_PATTERNS` 非拡張、凍結済み `384` 本文の差分 `0` 件）。 |
| `R1-F7` (`#7`) | Fable | 双対リッジ回帰における実効正則化係数（`ridge_alpha × D`）の未記載 | 採択・作業ツリー修正済み | [visual_v5_bottleneck_pr5.md](../visual_v5_bottleneck_pr5.md) 4節に、`fit_train_ridge_predictor` が標準化特徴グラム行列へ `ridge_alpha × D = 1.0 × 61,440 = 61,440` の対角正則化を加える仕様を明記。 |

## Round 2 差分レビュー（`2a1d820`）への対応記録

- [PR #5 Review R2 Delta (GPT-6.3-Astra)](t3-thread://v2/02339952-7e5d-419f-93de-fe40a3f60db8/mcp:launch:ed8ac6a7f12506cd7d9daaa396eca702ab5cd1074f7d67706fa4fa7493a0507f)
- [PR #5 Review R2 Delta (Claude Fable 5.2)](t3-thread://v2/02339952-7e5d-419f-93de-fe40a3f60db8/mcp:launch:d0753ae023352a87d955428d78b93703691116bf49d85d49ea4e1dcd6078c4b0)

Round 1 修正コミットは `2a1d8205b759a6dbca897372c1460bc8f8b28309` です。Round 2 差分レビューの指摘および非ブロッキング注記への対応は以下のとおりです。

| ID | レビュー元 | 対象・概要 | 判定 | 根拠と修正・検証内容 |
| --- | --- | --- | --- | --- |
| `R2-A1`・`R2-FB2` | Astra `#1` / Fable `B2` | `verify_bottleneck_summary` の欠落時バイパス・正規表現境界・補助指標照合不足 | 採択・修正済み | [colab_v5.py](../../experiments/vision/colab_v5.py) で `BOTTLENECK_ALL_ARMS` 全11条件の `arms`・`eval_parents.csv`・`transmitted_messages_eval.json` 必須化、`summary.json` が `gen_batch_size` を欠き事前登録票に宣言がある場合の `extract_summary_v5_eval.json` 必須化とメタデータ照合、`loo_donor_expectation` 必須化、`message_stats.json` トップレベルメタデータ（`exp_id`・`model_key`・`task`・`ja_scorer_version`）照合、`oracle_table_b_total_shifts == 4 * len(ot_tx_recs)`、`eval_ridge_metrics`・`eval_ridge_metrics_rounded_6dec` 再計算、および `ridge_alpha` 正規表現 `(?![0-9.])` を追加。[test_vision_colab.py](../../tests/test_vision_colab.py) に4件の拒否テストを追加し通過。 |
| `R2-A2` | Astra `#2` | `fetch_commons_metadata` が `revisions=[{}]` や `imageinfo=[{}]` の空辞書を許容する恐れ | 採択・修正済み | [colab_dataset.py](../../experiments/vision/colab_dataset.py) で `revs[0]` の文字列本文フィールド欠落を `missing_revisions_content`、`ii_list[0]` の `extmetadata` 写像欠落を `missing_imageinfo_extmetadata` として `fetch_error` に設定し、`strict=True` および `_validate_complete_commons_metadata` で `RuntimeError` を送出。凍結済み `commons_metadata_cache.json` の全 `1,299` `pageid` は `validate_bad=0`・空 `wikitext=0`・空 `extmetadata=0` を確認。[test_vision_colab_dataset_v3.py](../../tests/test_vision_colab_dataset_v3.py) に両拒否テストを追加し通過。 |
| `R2-A3`・`R2-FB1` | Astra `#3` / Fable `B1` | 動詞・可能形否定（`とは思えない`・`とは断言できない`・`わけがない` 等）および肯定表現（`間違いない`）の取りこぼし | 採択・修正済み | [colab_v5.py](../../experiments/vision/colab_v5.py) と [v5_study.py](../../experiments/vision/v5_study.py) の `_PREDICATE_NEG_RE` および `_TERMINAL_NEG_QUAD_SUFFIX_RE` を更新し、9件の新規回帰文を両テストファイルで検証（凍結済み `v5c_pr5` 全 `384` 本文の差分は `0` 件、`JA_SCORER_VERSION = "ja_winner_recovery_v6"` 維持）。 |
| `R2-FN` | Fable 非ブロッキング注記 | `strict_valid_accuracy`・`mean_full_vocab_valid_mass` 等の CPU 非再計算範囲の明示、および隔離ワークツリーの `torch` DLL 制約 | 記録・対応済み | [visual_v5_bottleneck_pr5.md](../visual_v5_bottleneck_pr5.md) 9節に CPU 非再計算指標（`strict_valid_accuracy`、`cross_shift_flip_rate`、`full_vocab_top1_is_valid_rate`、`mean_full_vocab_valid_mass`、`mean_shift_accuracy`、`p0_accuracy`、`quadrant_and_letter_distributions`）を明記。`torch` 依存テスト群はローカル仮想環境 `C:\Users\nyham\.cache\beyond-tokens-vision-venv\Scripts\python.exe` で全件通過を確認。 |

## 検証結果（Round 2 最終修正後）

- `tests/test_vision_colab.py` + `tests/test_vision_v5.py`: `45/45` 通過
- `tests/test_vision_colab_dataset_v3.py`: `15/15` 通過
- 凍結済み `v5c_pr5` 全 `384` 本文に対する `ja_winner_recovery_v6` 差分: `colab_v5.py` `0` 件、`v5_study.py` `0` 件
- `--verify` 照合（全3件 `verified=true`・`has_crlf=false`）: `v5_study`（`parents=96`）、`v5c_r2`（`parents=128`、`m_bonferroni=6`）、`v5c_pr5`（`parents=128`、`m_bonferroni=10`）
- 凍結済み `colab_v5_v3/commons_metadata_cache.json`: 全 `1,299` `pageid` で `validate_bad=0`・エラー `0` 件・欠損 `0` 件
- Round 2 最終修正対象コードのバイトサイズ・SHA-256（純粋 LF `cr=0`）:
  - `experiments/vision/colab_v5.py`: `354,657` B、`c80d9c1c458e5853dfb84a25050e7c20d8606e5edd4b747788116c6a06992d70`
  - `experiments/vision/v5_study.py`: `227,753` B、`28a13826bd8db3abae642c726df5e1747e164c6616ba10f1155f257869c87319`
  - `experiments/vision/colab_dataset.py`: `247,881` B、`cb99ffb491891d44ba22b062e56ed85b85926abdfe28a2142ebe0ac653a1cb6f`
