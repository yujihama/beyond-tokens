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
