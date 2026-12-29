# PR #3 外部レビュー対応記録

2026-12-29 に受領した Round 1 外部レビュー2件（基準 HEAD: `9fd853485ad2ab3c573dd6180ca080dd420fed56`）の指摘9件への対応方針と検証結果を記録します。両スレッドとも `P0=0`、数値表・信頼区間の一致（34,304行、不一致0件）、GPU測定の無効化なしと判定されました。GPU再測定、公式判定、`results/model_screening/*`、および保護された評価用分割は変更されていません。コードとテストの修正はコミット `e5b9f21`（`e5b9f215c051eb234af2b58c4a14248ac1fb72de`）に反映されました。

## 対象レビュー（原文リンク）

- [Review PR3 R1 (GPT-6.3-Astra): Receiver Controls \& Paired Recheck](t3-thread://v2/02339952-7e5d-419f-93de-fe40a3f60db8/mcp:launch:e85be59cf57426e38274a19e09370a8e9ebd171cbacd09c96c13f851fd989785)
- [Review PR3 R1 (Claude Fable 5.2): Receiver Controls \& Paired Recheck](t3-thread://v2/02339952-7e5d-419f-93de-fe40a3f60db8/mcp:launch:e95baf8aa9795856979df9ff1b7140382fbb2a7f9039fc006b87220e1d4e5521)

## Round 1 指摘と対応一覧

重要度の原文表記は各スレッドを参照してください。

| ID | 対象・概要 | 判定 | 根拠と修正・検証内容 |
|---|---|---|---|
| `R1-A1` | ⑤の4配置例表における `01_swapped` と `10_swapped` の説明反転 | 採択・完了 | `_bridges()` 実装と逆だった説明を修正し、元配置が `0: はい`・`1: いいえ`（`yes_button=0`、256問中128問）の1例である旨を [receiver_controls_pr3.md](../receiver_controls_pr3.md) に補記。`01_swapped` を2要素同時変更、`10_swapped` を回答記号変更に修正。 |
| `R1-A2` | 公開処理の排他制御・ハードリンク事前検査・リンク直後割り込み時の保持 | 採択・完了 | `diagnostics.py` に `_check_hardlink_support`（`gpu_lock` 取得前に3箇所で実行）と `_publish_lock`（`RLock` と一時ディレクトリ内のOSロック）を追加。`_publish_diagnostics` を `with gpu_lock(...)` の内側へ移し、`out_path` が `tmp_json` へリンク済みなら `BaseException` 発生時でも `rows_path` を保持するよう修正。単体テスト (a)〜(d) を追加し `tests` 61/61、`pilot` 16/16、`experiments` 68/68 通過。 |
| `R1-A3` | `--verify` のヘッダー・全語彙欄・各アーム集計再計算の検証強化 | 採択・完了 | `controls.py` の `_read_verified_rows` / `_validate_extra_row_fields` と `recheck.py` `verify_saved_recheck` で、`total_rows_two_models`、`models[m]` ヘッダー（`inference.MODELS` 照合）、必須5欄 `full_vocab_*` と `full_vocab_top1_is_valid`、各アーム集計および `full_vocab_calibration` 全欄（`valid_button_texts` はトークナイザー不要の型・長さ検査）の再計算照合と改変負例テストを追加。保存済み2ファイルとも `--verify` 通過。 |
| `R1-A4` | ⑥ `11` の「感度が見られませんでした」表現の限定 | 採択・完了 | `receiver_controls_v1/summary_rows.jsonl` を再確認し、2配置統合後の判定変化は両モデルとも `0/256` 問、単独配置の予測反転は `baseline` が `0/256` 問（元・入替とも）、`4b` が元配置 `1/256` 問・入替配置 `2/256` 問、ロジット差自体は全 `256` 問で変化していた事実を確認。[receiver_controls_pr3.md](../receiver_controls_pr3.md) を2配置統合後の判定変化なし・単独反転1問/2問・ロジット差変化256問の記述へ限定。 |
| `R1-A5` | `paired.py` の `diagnostics_v2.json` 依存除去と入力ダイジェスト固定 | 採択・完了 | `paired.py` に `CASES_SHA256`（`2d8ccccb1783b4572e5c89b3bae6aeadedc050d33a95363ac6fff3424d9ae8bb`）と `MODELS = ("baseline", "4b")` を固定し、`diagnostics_v2_rows.jsonl` のみを読むよう修正。`tests/test_paired.py` も同方針へ更新し通過。 |
| `R1-F1` | `R1-A1` と同じ⑤の4配置例表の説明反転 | 採択・完了 | `R1-A1` と同一修正で [receiver_controls_pr3.md](../receiver_controls_pr3.md) を更新。 |
| `R1-F2` | `R1-A3` と同じ `--verify` 検証範囲の不足 | 採択・完了 | `R1-A3` と同一修正および改変負例テストで完了。保存済み2ファイルとも `--verify` 通過。 |
| `R1-F3` | `receiver_recheck_v1` の `h5_none`・`h5_explicit` 重複の明記と解釈限定 | 採択・完了 | 実データ照合で `h5_none`（6種類、PR #2・対照実験とも `256/256` 問・`6/6` 種類一致）、`h5_explicit`（98種類、PR #2と `244/256` 問・`90/98` 種類、対照実験と `250/256` 問・`94/98` 種類一致）、`h5_full`・`h6_none`・`h6_full`・`h6_explicit`（各 `0/256` 問）を確認。[receiver_controls_pr3.md](../receiver_controls_pr3.md) と [README.md](../../experiments/model_screening/README.md) に、未見文面での独立再現性の証拠にならない旨と `full < 0.75` が独立に `candidate_for_retest=null` を決定した旨を追記。 |
| `R1-F4` | `R1-A2` と同じ公開処理・ハードリンク検査・割り込み耐性 | 採択・完了 | `R1-A2` と同一修正および単体テスト (a)〜(d) で完了。 |

## Round 2 差分レビュの採否記録

2026-12-29 に受領した Round 2 差分レビュー2件（差分: `9fd8534..4d5cf63`、全5項目）への対応を記録します。両スレッドとも `P0=0`、保存済み開発用ログ34,304行の数値一致、GPU測定の無効化なしと判定されました。コードとテストの修正はコミット `c353c8b`（`c353c8b3dafd1f302f47084b435fd2301e27a4f0`）に反映されました。初期実装に対する外部レビューは2ラウンドで収束し、Round 3 は `ef83f93` 後のオーナーレビュー対応差分のみを確認しました。

- [Review PR3 R2 (GPT-6.3-Astra): Delta Verification](t3-thread://v2/02339952-7e5d-419f-93de-fe40a3f60db8/mcp:launch:fda5a1b570304cc9b250d0e9936425c2e9975b1ba8fc170eca6ed2f047acb759)
- [Review PR3 R2 (Claude Fable 5.2): Delta Verification](t3-thread://v2/02339952-7e5d-419f-93de-fe40a3f60db8/mcp:launch:442a90dc6652ea6fb6650684671ad39ded5461498285e693ab995aab644d6e4f)

重要度の原文表記および Fable 5.2 スレッド内の原文表記番号（`R2-A1`・`R2-A2`）は各スレッドを参照してください。

| ID | 対象・概要 | 判定 | 根拠と修正・検証内容 |
|---|---|---|---|
| `R2-A1` | `paired.py` における15条件 `ARM_SHA256` 固定と照合 | 採択・完了 | `paired.py` に15条件の `ARM_SHA256` を固定し（`diagnostics_v2.json["arm_sha256"]` と一致確認）、`replay()` 内で `hashes != ARM_SHA256` を `ValueError` で拒否。`tests/test_paired.py` に改変負例テストを追加し通過。 |
| `R2-A2` | `_link_diagnostic(tmp_rows, rows_path)` の `try:` 内移動 | 採択・完了 | `diagnostics.py` `_publish_diagnostics` で `rows_path` リンク作成を `try:` ブロックの内側へ移し、リンク直後の `KeyboardInterrupt` でも `rows_path` が削除されるよう修正。`tests/test_model_screening.py` に割り込みロールバックテスト `(b2)` を追加し通過。 |
| `R2-A3` | `full_vocab_top1_is_valid=True` 時の `top1_id` と `full_vocab_btn_logits` 整合検査 | 採択・完了 | `controls.py` `_validate_extra_row_fields` で `flogits[top_idx] != max(flogits)` および同点時の最小ID規約違反を `ValueError` で拒否。`tests/test_receiver_controls.py` と `tests/test_recheck.py` に負例テストを追加し通過（`tests` 62/62、`pilot` 16/16、`experiments` 68/68、両 `--verify` 通過）。 |
| `R2-F1`（原文 `R2-A1`） | `receiver_recheck_v1` の `h5_explicit_original` 重複比較対象と入替配置合算の明示 | 採択・完了 | 比較対象条件名を明記し、PR #2の `explicit` と `244/256` 問（`90/98` 種類）、対照実験の `h5_explicit_01_original` と `250/256` 問（`94/98` 種類）、各入替配置（`h5_explicit_swapped` / `h5_explicit_01_swapped`）を含めると両方とも `256/256` 問（`98/98` 種類）が既出である事実を [receiver_controls_pr3.md](../receiver_controls_pr3.md) と [README.md](../../experiments/model_screening/README.md) に追記。 |
| `R2-F2`（原文 `R2-A2`） | `R2-A1` と同じ `paired.py` の診断アームダイジェスト固定 | 採択・完了 | `R2-A1` と同一修正および改変負例テストで完了。 |

## オーナーレビュー（ef83f93）への対応記録

2026-12-29 に受領したオーナーレビュー（[`pullrequestreview-6539020576`](https://github.com/yujihama/beyond-tokens/pull/3#pullrequestreview-6539020576)、`PRR_kwDOWjsp3M8AAAABhcGJIA`、対象 HEAD: `ef83f93`）の全6項目（インライン5件・本文1件）への対応を記録します。GPU再測定、`results/model_screening/*` の変更、および公式判定の変更は行っていません。コードとテストの修正はコミット `a2a4ee4`（`a2a4ee46890a5a66c14892c9e1a86e82cea1872d`）に反映されました。

| ID | 対象・概要 | 判定 | 根拠と修正・検証内容 |
|---|---|---|---|
| `5081020103` | `[P2]` ⑤の対象区画無視規則による選定基準通過例と異区画対検査 | 採択・完了 | `recheck.py` に任意の `area_contrast_scores`・`min_area_contrast=0.5`（既定 `None` で後方互換維持、Round 3 の `2b7b153` で `("full", "explicit")` の非空部分集合へ限定）と `audit_area_blind_shortcut_and_pairs` を追加。`full`・`explicit` 各 `202/256`（`78.91%`）、`explicit` トークン長同値（1.5B: `149`、4B: `128`）、無制限時 `+0.2891 [0.2539, 0.3242]`（`eligible=true`）、`explicit` 同一本文18組（4B: `16/18`、1.5B: `11/18`、規則: `0/18`）、`full` は256種類すべて異なり同一地図対 `0` 組で未測定、`explicit` のみ制限有効時 `eligible=false` を `tests/test_recheck.py` で検証。[receiver_controls_pr3.md](../receiver_controls_pr3.md) と [README.md](../../experiments/model_screening/README.md) に検査例としての限定と次回⑤確認条件を追記。 |
| `5081020107` | `[P3]` PR #2と⑤ `full` の地図構造一致と除外後正答率 | 採択・完了 | `tests/test_recheck.py` で `d5.unlabeled_incidence_signature` 一致 `2/256`（`PC8DECAC6`↔`PB44151B9` 対応含む、対照実験とは `0/256`）、`d5.coarse_labeled_signature` 一致 `12` 親事例、除外後4B `full` = `144/232`（`62.07%`）を検証。両文書に入力文一致と地図構造一致を分けて明記し、`candidate_for_retest=null` 不変を追記。 |
| `5081020112` | `[P3]` ⑥ `other` 条件の提示部品番号一致率の併記 | 採択・完了 | `tests/test_receiver_controls.py` で提示番号一致数（1.5B: `234, 202, 128, 128/256`、`00` 変化126問は `7/126` 対 `119/126`、4B: `143, 175, 129, 128/256`、`00` 変化126問は `59/126` 対 `67/126`）を検証。[receiver_controls_pr3.md](../receiver_controls_pr3.md) に元番号基準の明記と一致率表を追加。 |
| `5081020117` | `[P3]` 同点0件の主採点限定と `full_vocab_btn_logits` 同点件数 | 採択・完了 | `tests/test_receiver_controls.py`・`tests/test_recheck.py` で全語彙ボタン同点件数（`receiver_controls_v1`: 1.5B `158`・4B `29` 計 `187`、`receiver_recheck_v1`: 1.5B `5`・4B `10` 計 `15`）および非同点不一致 `0` 件を検証。[receiver_controls_pr3.md](../receiver_controls_pr3.md) の「同点0件」を主採点・統合判定へ限定し、較正表へ同点列を追記。 |
| `5081020121` | `[P3]` `--verify` の `template_sha256` / `model_artifact_sha256` 期待値固定 | 採択・完了 | `controls.py` `_validate_model_header` に `EXPECTED_TEMPLATE_SHA256` と `EXPECTED_MODEL_ARTIFACT_SHA256` を固定し、`baseline`・`4b` 入れ替えを拒否する負例テストを `tests/test_receiver_controls.py`・`tests/test_recheck.py` に追加し通過。 |
| 本文 | ⑥の再確認における「はい」偏り内訳の明記 | 採択・完了 | `tests/test_recheck.py` で `receiver_recheck_v1` の `H6` 全3条件・両モデルとも2配置統合回答が `256/256` 問「はい」（「はい」正解 `128/128`、「いいえ」正解 `0/128`）を検証し、[receiver_controls_pr3.md](../receiver_controls_pr3.md) と [README.md](../../experiments/model_screening/README.md) に追記。 |

## Round 3 オーナーレビュー対応差分の確認記録

2026-12-29 に受領した Round 3 差分確認レビュー2件（差分: `ef83f93..67ad547`）への対応を記録します。コードとテストの修正はコミット `2b7b153`（`2b7b153d35102a575854c6a1d2acf1c6902a9143`）に反映されました。GPU再測定および `results/model_screening/*` の変更は行っていません。

- [Review PR3 R3 (GPT-6.3-Astra): Owner Review Feedback Delta](t3-thread://v2/02339952-7e5d-419f-93de-fe40a3f60db8/mcp:launch:1ea6953af607a12ae03a26ce855a94373776c6fadc5925eec1719643506382a2)
- [Review PR3 R3 (Claude Fable 5.2): Owner Review Feedback Delta](t3-thread://v2/02339952-7e5d-419f-93de-fe40a3f60db8/mcp:launch:e19fbfd94bdf14a41392b37d71f9cc23b1d230227444e3bc1a57e9f2056bddb6)

| ID | 対象・概要 | 判定 | 根拠と修正・検証内容 |
|---|---|---|---|
| `R3-A1`・`R3-F1` | `explicit` 同一本文18組の `h5_full` への誤適用防止と `area_contrast_scores` の部分集合対応 | 採択・完了 | `recheck.py` `compare_recheck` で `area_contrast_scores` を `("full", "explicit")` の非空部分集合に検証・限定し、`audit_area_blind_shortcut_and_pairs` で `unique_full_body_count=256` と `same_full_map_pair_count=0` を検証・返却して `area_scores` を `"explicit"` のみに限定。`tests/test_recheck.py` に部分集合・異常系テストを追加し通過（`tests` 62/62、`pilot` 16/16、`experiments` 68/68、両 `--verify` 通過）。両文書に `full` の同一地図・異区画感度は未測定である旨を明記。 |
| `R3-F2` | `h6_*_other` 提示部品番号一致率表の `—` 6セル補完 | 採択・完了 | `receiver_controls_v1/summary_rows.jsonl` から全4文脈×2モデルの所属変化126問内訳を再計算し、[receiver_controls_pr3.md](../receiver_controls_pr3.md) に記入（1.5B: `01` `23/126 / 103/126`、`10` `63/126 / 63/126`、`11` `63/126 / 63/126`、4B: `01` `44/126 / 82/126`、`10` `62/126 / 64/126`、`11` `63/126 / 63/126`）。 |

## オーナー追加レビュー（51acd73）への対応記録

2026-12-29 に受領したオーナー追加レビュー（[`pullrequestreview-6539828273`](https://github.com/yujihama/beyond-tokens/pull/3#pullrequestreview-6539828273)、`PRR_kwDOWjsp3M8AAAABhc3cMQ`、対象 HEAD: `51acd73`）の全2項目への対応を記録します。GPU再測定、`results/model_screening/*` の変更、および公式判定の変更は行っていません。コードとテストの修正はコミット `17aa1af`（`17aa1af5383019f14a5faf36b60763b871496731`）に反映されました。

| ID | 対象・概要 | 判定 | 根拠と修正・検証内容 |
|---|---|---|---|
| `5081706219` | `[P2]` `compare_recheck`・`recheck.run()` における `"full"`・`"explicit"` 両条件の異区画対必須化 | 採択・完了 | `recheck.py` に `_area_contrast_pairs`・`_extract_area_contrast_scores` を追加。`area_contrast_scores=None` 時は保存済み `receiver_recheck_v1` との互換性を維持し、非 `None` 時と `recheck.run()` では `"full"` と `"explicit"` の両方に非空対があり平均 `>= min_area_contrast`（既定 `0.5`）であることを必須化（`area_contrast_pairs`・`area_contrast_mean`・`min_area_contrast` を記録し、`verify_saved_recheck` でモデル間の有無不整合を拒否）。`audit_area_blind_shortcut_and_pairs` に `full_only_area_blind_4b`（`full=202/256`、`explicit=246/256`［`16/18`］、無制限 `"4b"`、`full` 欠如／`[0.0]` で `None`）を追加し、`tests/test_recheck.py` で検証。 |
| `5081706221` | `[P3]` `gpu_lock` 取得前の全候補モデル `model_artifact_sha256` 事前検証 | 採択・完了 | `controls.py` に `_preflight_model_artifacts`（`verify_files` と `compute_model_artifact_sha256 == EXPECTED_MODEL_ARTIFACT_SHA256[name]`）を追加し、`controls.run()` と `recheck.run()` で `gpu_lock` 取得・モデル推論開始前に呼び出し、推論直後かつ公開前に `_validate_model_header` を実行。追加・改変 `generation_config.json` の事前拒否テストと `4b` ヘッダー不一致時の未公開テストを `tests/test_receiver_controls.py`・`tests/test_recheck.py` に追加し通過（`tests` 64/64、`pilot` 16/16、`experiments` 68/68、両 `--verify` 通過）。 |

### オーナー追加レビュー対応の差分確認記録

2026-12-29 に受領した差分確認レビュー2件で、`5081706219` および `5081706221` の解消が確認されました（PR #3 上で `P0=0`、`P1=0`、`P2=0`）。追加の外部レビューラウンドは実施しません。

- [Review PR3 \& PR4 Owner-Feedback Delta (GPT-6.3-Astra)](t3-thread://v2/02339952-7e5d-419f-93de-fe40a3f60db8/mcp:launch:3bb2658088a5b1a1a60464a212dad8a0b5540d008906908033becc220ad9fc62)
- [Review PR3 \& PR4 Owner-Feedback Delta (Claude Fable 5.2)](t3-thread://v2/02339952-7e5d-419f-93de-fe40a3f60db8/mcp:launch:3826353f36de91baefbf66a5e7533e14b5844b20f27b1a56e707578cb1fb0d17)
