# PR #6 外部レビュー対応記録

PR #6（`study/v5-receiver-input-pr6`、起点: `0de1cf41e86876f3b6f647f5837dfd0c16d50f4a`）では、PR #5 オーナーレビュー（`pullrequestreview-6573050766`）のインライン指摘6件および受信側B入力方法検証ハーネスをコミット `8059ad67a269eb5d9e859b4a047da55b37d3bf5f` で実装し、Round 1 外部コードレビュー2件（コミット `3183d6c971aa7882667161ea9e2542de77a197fa`）と Round 2 差分コードレビュー2件（コミット `b575fa368444d1120f515f35ce0c4725fe535c9c`）で全指摘を解消したうえで、Stage C 事前登録票をコミット `3739077f442ecf573e1c6fc8c7a7e8eb2fa0ee0c` として凍結した。Stage D の `v5_eval` 実測および Stage E 実測報告コミット（`e134b7dadc17df74cd35d88106dd25575a2b0012`）の後、事後監査2件を実施して報告書の表記指摘を反映した。凍結済み PR #1〜#5 の全成果物およびブランチ（`study/visual-communication-pr4`、`study/v5-bottleneck-pr5`）は変更されていない。

## 対象レビュー（原文リンク）

- [PR #6 Code Review R1 (GPT-6.3-Astra)](t3-thread://v2/02339952-7e5d-419f-93de-fe40a3f60db8/mcp:launch:c31b27a3d04a45f11fafdabd956c7bba29433e78159e4a2097bff66e8726e671)
- [PR #6 Code Review R1 (Claude Fable 5.2)](t3-thread://v2/02339952-7e5d-419f-93de-fe40a3f60db8/mcp:launch:84367a1e367bce09e365ce0bb18b912a8f1f05a688dce8be8fe51793feb49ded)
- [PR #6 Code Review R2 Delta (GPT-6.3-Astra)](t3-thread://v2/02339952-7e5d-419f-93de-fe40a3f60db8/mcp:launch:15914f2d15aff46388742cc1db60ad58f9b6efafb50f87c9a67231867f5f2b97)
- [PR #6 Code Review R2 Delta (Claude Fable 5.2)](t3-thread://v2/02339952-7e5d-419f-93de-fe40a3f60db8/mcp:launch:15aed58434e8bf15a0f3d0f0fba5ef6321633fff4c8664aadc7b91a0b37b0a06)
- [PR #6 Post-GPU Artifact Audit (GPT-6.3-Astra)](t3-thread://v2/02339952-7e5d-419f-93de-fe40a3f60db8/mcp:launch:b5450878ea0222fc5a206f0057ca3d9dceac16923af2ddb8e727238ce906c432)
- [PR #6 Post-GPU Artifact Audit (Claude Fable 5.2)](t3-thread://v2/02339952-7e5d-419f-93de-fe40a3f60db8/mcp:launch:8303f00ce75f028a2cc5c22db4840edd73ef2139a0f01900763dd5c53c18536c)

## PR #5 オーナーレビュー（`pullrequestreview-6573050766`）6件への初期対応（`8059ad67`）

| コメントID | 概要 | 対応内容 |
| --- | --- | --- |
| `RC 5108257984` | `qwen38_27b` の第16層とハードコード第12層の不整合 | `_bottleneck_arm_spec_for_spec` により相対1/4深さ（`layer12` / `layer16`）を導出し、未対応構成での抽出前停止を実装 |
| `RC 5108257990` | 抽出前の `eval_batch_size` 宣言と `extract_summary_v5_eval.json["prereg_sha256"]` 照合不足 | `_check_bottleneck_eval_prereqs`・`_check_receiver_input_eval_prereqs`・`--verify` の双方で一意な正整数 `eval_batch_size` と `extract_summary_v5_eval.json["prereg_sha256"]` を必須化 |
| `RC 5108257993` | 画像×属性単位のアーム完備性・4シフト記録・予測対得点の検証不足 | `avg_logit_winners` 保存および `_validate_receiver_b_per_question_entry` による完備性・4シフト・予測対得点の照合を追加 |
| `RC 5108258000` | 受信側指示文変更時の学習済み変換器・採点結果キャッシュ誤再利用 | `_receiver_input_schedule_signature`（4属性×4配置の入力ID列とスロット範囲）を `receiver_schedule_sha256` として全チェックポイント・バンドルへ結合 |
| `RC 5108258006` | 旧形式 Commons キャッシュでの空応答と取得失敗の判別不能 | `schema_version=2` 形式へ `has_revisions_content`・`has_imageinfo_extmetadata` を保存し、`_is_unverified_empty_commons_entry` で再取得対象化 |
| `RC 5108258011` | 凍結済み `v3` 画像群の再現 CLI 不足 | [colab_dataset.py](../../experiments/vision/colab_dataset.py) へ `reconstruct-from-manifest` CLI を追加し、[README.md](../../experiments/vision/README.md) へ復元コマンドを記載 |

## Round 1 外部コードレビュー指摘と対応（`3183d6c9`）

| ID | レビュー元 | 指摘概要 | 判定・修正内容 |
| --- | --- | --- | --- |
| `R1-A1` (`P1-1`) | Astra | `v5_eval` 抽出キャッシュの事前登録票変更時再利用リスク | 採択・修正済み。`extract_summary_*.json` の既存 `prereg_sha256` 不一致拒否、`signals/*.pt` および `messages.jsonl` 行への `prereg_sha256` 刻印と照合を実装 |
| `R1-A2` (`P1-2`) | Astra | Step 1 等価検査結果の CPU `--verify` 再計算不能 | 採択・修正済み。`pred16_split_ids_to_b` を `receiver_input_eval_details.json` に保存し、`_validate_step1_equivalence_report` と再計算照合を追加 |
| `R1-A3` (`P1-3`) | Astra | Step 2 変換器チェックポイントへの16値予測ベクトル・ハイパーパラメータ未結合 | 採択・修正済み。`target_pred16_sha256`・`train_oof_pred16_sha256`・`ridge_probe_sha256`・`mapper_hyperparams`・`donors` を `cont_ckpt_input_sha256` へ結合 |
| `R1-A4` (`P2-4`) | Astra | `4 * layers[0] == num_hidden_layers` の未検査 | 採択・修正済み。`_bottleneck_arm_spec_for_spec` に厳密正整数・4倍比率検査を追加 |
| `R1-A5` (`P2-5`) | Astra | `eval_batch_size=4.5`・`-2` 等の不正宣言見落とし | 採択・修正済み。`_parse_prereg_positive_int_decls` を導入し、全検証経路で一意正整数以外を `ValueError` で拒否 |
| `R1-A6` (`P2-6`) | Astra | `start_check_tasks.json` への質問テンプレート署名未結合 | 採択・修正済み。`_start_check_prompt_signature` を追加し `start_check_prompt_sha256` を保存・照合（旧 PR #4/#5 互換維持） |
| `R1-A7` (`P2-7`) | Astra | 片側のみ空の旧形式 Commons キャッシュの見落とし | 採択・修正済み。`_is_unverified_empty_commons_entry` で `has_revisions_content` と `has_imageinfo_extmetadata` を独立判定 |
| `R1-A8` (`P2-8`) | Astra | `_find_local_raw` の全走査途中での早期リターンによる `full_scan_done` 誤確定 | 採択・修正済み。両ループ完了後にのみ `full_scan_done = True` を設定する実装へ変更 |
| `R1-A9` (`#9`) | Astra | `README.md` の実行ブロック内プレースホルダと Step 1 開始条件記載不足 | 採択・修正済み。[README.md](../../experiments/vision/README.md) を具体実行コマンド化、`>= 0.99` `RuntimeError` 停止条件および `4 * capture_layers_1based[0] == num_hidden_layers` 制約を明記 |
| `R1-F1` (`P2-1`) | Fable | `capture_layers_1based` の厳密昇順未検査 | 採択・修正済み。`layers[i] < layers[i + 1]` 検査と負例テストを追加 |
| `R1-F2` (`P2-2`) | Fable | `shift_logits` からの全シフト勝者・得点再計算不足 | 採択・修正済み。`require_shift_logits=True` で `score_cyclic_shifts` 再計算一致を検証 |
| `R1-F3` (`P2-3`) | Fable | 未検証エントリ残存時に `schema_version=2` で保存される恐れ | 採択・修正済み。全エントリ検証通過時のみ `schema_version=2`、残存時は `1` を保持 |
| `R1-F4` (`P2-4`) | Fable | テスト用スタブトークナイザへの暗黙フォールバック | 採択・修正済み。`allow_stub_tokenizer: bool = False` 既定拒否へ変更 |
| `R1-F5` (`P2-5`, `P3-3`, `P3-5`, `P3-9`) | Fable | 未実施表記・`dev` 楽観バイアス・重複記述・`thumb_1024` 推奨・VRAM 正確下限・`pred16_*` 定義 | 採択・修正済み。[README.md](../../experiments/vision/README.md) で全項目を反映 |
| `R1-F6` (`P3-2`, `P3-4`) | Fable | 無フィルタ再構成時のマークル未検証スキップ、および `relpath` パストラバーサル | 採択・修正済み。`_safe_cache_output_path` と全マークル必須検査を追加 |
| `R1-F7` (`P3-6`, `P3-8`) | Fable | `recv_bs = max(4, eval_bs)` と `best_continuous_arm` 位置づけの曖昧さ | 採択・修正済み。`recv_bs = eval_bs`・`recv_batch_size` 記録、および `best_continuous_arm_role` を追加 |

## Round 2 差分レビュー指摘と最終対応（`b575fa36`）

| ID | レビュー元 | 指摘概要 | 判定・修正内容 |
| --- | --- | --- | --- |
| `R2-A1` (`P1-1`) | Astra | 評価時の `signals/*.pt` および `messages.jsonl` 読込で `expected_prereg_sha` 未渡し | 採択・修正済み。`_run_train_and_eval`・`_run_bottleneck_compare`・`_run_receiver_input_eval` の全読込箇所へ `expected_prereg_sha` と `force_diagnostic` を伝播 |
| `R2-A2` (`P1-2`) | Astra | `_start_check_prompt_signature` における数値表形式・`direct_image` テンプレートの欠落 | 採択・修正済み。`table_format_version`・`rounding_rule`・`sample_numeric_table_prefix` およびマルチモーダル `render_chat` ハッシュを追加 |
| `R2-A3` (`P2-3`) | Astra | `_parse_prereg_positive_int_decls` の末尾文字取りこぼし（`8e1`・`8_000`・`8foo`・`8/2` 等） | 採択・修正済み。捕捉文字クラスを `[0-9A-Za-z._/<>%+-]+` へ拡張し負例テストを追加 |
| `R2-A4` (`P2-4`) | Astra | `reconstruct_from_manifest` でマークル辞書・課題キー欠落時にスキップする恐れ | 採択・修正済み。対象全 `(split, task)` で `expected_map[task_name]` の非空文字列と一致を必須化（無フィルタ時は余剰キーも拒否） |
| `R2-A5` (`P2-5`) | Astra | `shift_letter_winners` の再計算照合不足 | 採択・修正済み。`verify_shift_letters=True` 時に `shift_letter_winners` 存在と `recomp` 一致を強制 |
| `R2-F1` (`P2-1`) | Fable | バッククォート囲み値（``eval_batch_size: `8` ``）の検出漏れ | 採択・修正済み。任意の両側バッククォートを許容し競合宣言を検出 |
| `R2-F2` (`P2-2`) | Fable | `env_sig`・`gen_batch_size` 同時不一致時に `prereg_sha256` 不一致が隠蔽される順序 | 採択・修正済み。`_gen_row_matches_context` と `_signal_obj_matches_context` の先頭で `expected_prereg_sha` を検査 |
| `R2-F3` (`P2-3`) | Fable | `receiver-input-eval` 開始時の `start_check_prompt_sha256` 未照合 | 採択・修正済み。`_load_colab_model` 直後に `dev_start_check.json` の署名一致を検査（旧 PR #4/#5 互換維持） |

## Stage D/E 成果物・実測報告の事後監査指摘と対応

| ID | レビュー元 | 指摘概要 | 判定・修正内容 |
| --- | --- | --- | --- |
| `PG-A1` (`P2-1`) | Astra | [visual_v5_receiver_input_pr6.md](../visual_v5_receiver_input_pr6.md) の変換器学習データ表記（`dev` 上）の不正確さ | 採択・修正済み。`train` 8分割親非重複 OOF 丸め後予測値16個で学習し `dev` 損失で早期停止・選定した旨へ修正 |
| `PG-A2` (`P2-2`) | Astra | CPU `--verify` 照合範囲の表記（全 SHA-256）と実検査対象の乖離 | 採択・修正済み。バイト列 SHA-256 再計算対象、`extract_summary_v5_eval.json` のメタ項目照合、および管理外 `.pt` 2件の記録ハッシュ一致検査を区別して明記 |
| `PG-F0` (`0` 件) | Fable | 成果物・数値・再計算の総合監査（P0〜P2 欠陥なし） | 確認済み。管理14ファイル SHA-256、`--verify`、全10条件、`m=8` 20万回再計算、属性別分布、置換 `shift_logits`、事後24順列 `492/512`、PR #5 不変性を確認 |
| `PG-F1` (`P3-2`) | Fable | `pred16_text_minus_mlp_slots` の未判定記述が表直後と判断できない範囲で重複 | 採択・修正済み。ブートストラップ表直後の重複段落を削除し、表と判断できない範囲の各1回へ整理 |
| `PG-F2` (`P3-3`) | Fable | `linear16` が上限 `epochs_run=30`（`best_epoch=30`）で終了した制約の未記載 | 採択・修正済み。26〜30エポックの `dev` 損失 `1.609682`→`1.607145` を実データで確認し、判断できない範囲へ追記 |

## 検証結果（`b575fa36` 時点・および Stage D 後）

- Python 全単体テスト（`unittest discover -s tests -v`）: `152/152` 通過
- Node.js トラッカーテスト（`node tests/test_tracker.js`）: 通過
- 凍結済み3件の `--verify`（`v5_study`・`v5c_r2`・`v5c_pr5`）: 全件 `verified=true`・`has_crlf=false`・`gate_verdict_allowed=false`
- PR #6 Stage D `v5c_pr6` `--verify`（Colab およびローカル CPU）: `verified=true`・`schema_version=colab_v5_receiver_input_v1`・`parents=128`・`m_bonferroni=8`・`has_crlf=false`・`gate_verdict_allowed=false`

## PR #6 オーナーレビュー（`pullrequestreview-6577234190`）マージ前指摘への対応

Phase 1 では、オーナーレビュー `pullrequestreview-6577234190` のうちマージ前修正対象 `RC 5111542220` を `study/v5-receiver-input-pr6` 上で修正した。残る3件（`RC 5111542228`、`RC 5111542232`、`RC 5111542237`）は、`study/v5-direct-layer12-pr7` 上で実施する Phase 2 の未実施計画へ繰り越した。

| コメントID | 対象 | 修正・対応内容 |
| --- | --- | --- |
| `RC 5111542220` | [colab_dataset.py](../../experiments/vision/colab_dataset.py)・[test_vision_colab_dataset_v3.py](../../tests/test_vision_colab_dataset_v3.py) | `reconstruct_from_manifest` のダウンロード処理を、メモリ上で `_sha256_bytes` 照合を終えてから `raw_dir` を作成・原子置換する非破壊手順へ変更。不一致時は既存ファイルを変更せず `RuntimeError` を送出。競合時は `{stratum}_{pageid}{ext}` → `{stratum}_{pageid}_{sha12}{ext}` → `{stratum}_{pageid}_{sha64}{ext}` の順に保存し、全3候補が別内容または通常ファイル以外で衝突した場合は `RuntimeError` を送出。`_find_local_raw` の高速 glob を `{stratum}_{pageid}_*` と `*_{pageid}_*` を含む5パターンへ拡張 |
| `RC 5111542228` | 未実施（Phase 2） | `study/v5-direct-layer12-pr7` で対応予定 |
| `RC 5111542232` | 未実施（Phase 2） | `study/v5-direct-layer12-pr7` で対応予定 |
| `RC 5111542237` | 未実施（Phase 2） | `study/v5-direct-layer12-pr7` で対応予定 |

### 追加した単体テストと検証結果（`RC 5111542220` 修正後）

- `TestReconstructFromManifest`（[test_vision_colab_dataset_v3.py](../../tests/test_vision_colab_dataset_v3.py)）に追加した4件:
  - `test_reconstruct_download_mismatch_preserves_existing_raw_file`: `raw/indoor_59495275.jpg` を別バイト列で事前配置した状態で不一致バイト列が返された場合、`RuntimeError` が送出され既存ファイルのバイト列が保持されることを確認
  - `test_reconstruct_download_collision_uses_sha12_and_fast_glob_rediscovery`: 既存 `raw/indoor_59495275.jpg` が保持されたまま `raw/indoor_59495275_{sha12}.jpg` へ保存され、出力 PNG 削除後の `fetch_missing_raw=False` 再実行で `raw/` 全走査（`Path.iterdir`）を伴わずに `downloaded_raw_files == 0` で再構築されることを確認
  - `test_reconstruct_download_double_collision_falls_back_to_sha64`: `{stratum}_{pageid}{ext}` と `{stratum}_{pageid}_{sha12}{ext}` が双方とも別バイト列で占有された場合、両ファイルが保持されたまま `{stratum}_{pageid}_{sha64}{ext}` へ保存されることを確認
  - `test_reconstruct_download_triple_collision_raises_runtime_error`: 3候補すべてが別バイト列で衝突した場合、全ファイルが保持されたまま `RuntimeError` が送出されることを確認
- 実行したテスト結果（`python -m unittest tests.test_vision_colab_dataset_v3 -v`）: `24/24` 通過（`18.406s`）
- 更新後のファイルサイズと SHA-256（[visual_v5_receiver_input_pr6.md](../visual_v5_receiver_input_pr6.md) の該当2行のみ更新済み）:
  - `experiments/vision/colab_dataset.py`: `267,005` B、`b13b371105659891add247bfd79e34d7bfd7258467a3a9ccf5768d931995e47a`
  - `tests/test_vision_colab_dataset_v3.py`: `65,600` B、`bef1a80eb575fa013a928f8935fe7b04e9e330b3539a50bcfa66b94e8d43c621`
