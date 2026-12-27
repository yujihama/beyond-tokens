# Wave 2 外部レビュ指摘の採否記録

研究者は Wave 2 の成果物（`G1_v2`・H5・L5・H6・L6）に対する外部2モデルのレビュ結果を確認し、全10件の指摘について分類・根拠・採否・対応先を確定した。本記録は採否の決定と対応方針を管理する。

## 対象レビュ

- [Review Wave 2 (GPT-6.3-Astra): G1\_v2, H5, L5, H6, L6](t3-thread://v2/02339952-7e5d-419f-93de-fe40a3f60db8/mcp:385ef1b1-0a8c-40be-89d2-1ca0ece89716)
- [Review Wave 2 (Claude Fable 5.2): G1\_v2, H5, L5, H6, L6](t3-thread://v2/02339952-7e5d-419f-93de-fe40a3f60db8/mcp:06a506db-b78b-4773-87db-d29426c45690)

## 指摘と採否の一覧

| ID | レビュ元 | 重要度 | 採否 | 対象担当 | 分類 | 根拠（確認事項） | 対応方針・完了条件 |
|---|---|---|---|---|---|---|---|
| A2-1 | GPT-6.3-Astra | P0 | 採択 | study5 | 事前登録原本ハッシュ | 評価後に `records/preregistration_H5_L5.md` へ参照履歴が追記され、現行ファイルの SHA-256 が `h5_summary.json` / `l5_summary.json` 記録値 `cdee50068ca797a7...` と一致しなくなった。 | 追記された参照履歴を `records/gate_H5.md` と `records/gate_L5.md` へ移設し、原本 SHA-256 の一致を復元する。 |
| A2-2 | GPT-6.3-Astra | P0 | 採択 | study5 | L5抽出器漏れ | 両抽出器が `不明` のときに本文に橋ID（`B[0-9A-F]{8}`）や有無表現があっても第三抽出器が呼ばれず、`rule_presence` の `有無は「なし」`（240/720区画）が未抽出であった。 | 第三抽出器の呼出条件拡張と `なし` → `0` 本の抽出を追加する。事前登録抽出器の主集計を保持したまま `results/L5/L5_rescored.csv` 等で CPU 再採点を実施し併記する。 |
| A2-3 | GPT-6.3-Astra | P0 | 採択 | study6 | H6テンソル照合・記録整合 | `run_h6.py` で最終質問第1問の `e3` 以外は実注入スライスが未照合であり、実行済み `results/H6/messages.jsonl`（512行）は自己複製検査の状態で `tensor_match=true` が記録されていた。 | 両質問（`q0`・`q1`）の `e1`・`e3` および一方向両質問の実注入スライス照合と故障注入回帰テストを追加する。既存512行の `tensor_match` は `null` へ更新し、理由を `records/gate_H6.md` に明記する。 |
| A2-4 | GPT-6.3-Astra | P1 | 採択 | study6 | L6抽出器矛盾検出 | 最終送信の明示部品番号（`results/L6/messages.jsonl` 396/492/657行の「部品0」等）と初回表からの導出値（15等）が食い違う場合を `"矛盾"` と検出していなかった。長文不一致53件中35件で第1が `不明` の際に第2が採用された事実の区別も不足していた。 | 明示値と導出値の矛盾検出および回帰テストを追加する。主集計を保持したまま `results/L6/L6_rescored.csv` 等へ CPU 再採点し、候補選択規則と第三者独立抽出の違いを `records/gate_L6.md` に明記する。 |
| A2-5 | GPT-6.3-Astra | P1 | 採択 | study6 | 参照整合性・未保存範囲 | H6 `trials.jsonl` の4,608/6,144行および L6 `trials.jsonl` の512/1,024行で参照先 `message_id` が未保存であった。 | `experiments/study6/protocol_harness.py` に `trials` から `messages` への `message_id` 参照整合検査関数を追加し、次回実行経路を整えたうえで未保存範囲を `records/gate_H6.md`・`records/gate_L6.md` に明記する。 |
| F2-1 | Claude Fable 5.2 | P0 | 採択 | study5 | L5複数行解析・事実訂正 | 見出し行と経路行が改行・箇条書きで分かれた書式と `→`/`->` 矢印形式（`specified_512` で387/720区画・3,148/5,880経路組以上、`free_2048` で11/720区画・3地図全一致等）が未解析であった。また `W3F8D4845`・`W3FDB2D14` が「偶然の一致」と誤記されていた（原入力 `sender_A.jsonl` 609行・959行の中央区画8橋IDと順序が例示形式で再現）。 | `l5_pipeline.py`・`l5_text.py` を修正して回帰テストと CPU 再採点を実施し、`records/gate_L5.md` の誤記を実測事実へ訂正する。 |
| F2-2 | Claude Fable 5.2 | P1 | 採択 | foundation | G1判定分離・事後制約明記 | `G1_v1` の `eval` 実測が公式判定 `未達` の根拠である一方、`G1_v2` は `dev` ハードゲート未充足のため `eval_v2` 未実行（未使用予備保護）であった。また440秒打ち切り（`epochs_completed=1`）、2構成限定、ハードゲート基準は事前登録外の事後運用制約であった。 | `records/gate_G1.md` で `G1_v1`（未達）と `G1_v2`（未評価・`eval_v2` 保護）を書き分け、事後運用制約を「事前登録と異なる処理」に明記する。 |
| F2-3 | Claude Fable 5.2 | P1 | 採択 | study5 / study6 | 照合範囲・構成同値性 | H5 の `tensor_match 1,200/1,200` は標準化後送信テンソル（CPU）とGPU転送後・変換器入力前の往復一致であり、変換器出力後の `inputs_embeds` スライス照合ではない。H6 の `one_way_compute_matched` は追加順伝播出力を破棄するため構成上 `control1` と同値になる。 | `records/gate_H5.md` L24 に照合範囲を、`records/gate_H6.md` L26 に構成上の同値性（計算回数増加単独の効果は未測定）を明記する。 |
| F2-4 | Claude Fable 5.2 | P1 | 採択 | study6 | L6再計算範囲 | `one_long` 等の試行記録が未保存であり、`one_long` 親事例別値は `L6.csv` のみに残るため試行記録からは再計算できない。`messages.jsonl` に `mid128`・`mid512` が未収録であった。 | `records/gate_L6.md` に未保存・再計算不可の範囲を正確に明記し、次回実行経路で全条件の通信・試行記録を書き出す構成へ整える。 |
| F2-5 | Claude Fable 5.2 | P1 | 採択 | foundation / extensions | 公式判定区分表記統一 | `records/gate_G1.md` と `records/reviews/wave1_triage.md` の「G2以降は保留」「Wave 3 の拡張試験」表記が、G1未達時の公式判定区分と不整合であった。 | G2〜G5 の公式ゲート判定を `未評価` に統一し、Wave 3 は未使用予備データを参照しない別ディレクトリ上の探索的パイプライン検証として分離する。 |

## 実測・未実施の区別と判断できない範囲

本トリアージ記録の作成時点では、Wave 2 指摘10件はすべて採択済みであるが、各担当の修正完了と `verifier` の再検査は進行中または未完了である。本記録だけからは、修正・再採点後の最終数値や、未使用予備データ（`eval_v2` 512件、`eval_pairs` 残392対、`eval_h6` 残384件、`eval_l6` 512件）上での挙動は判断できない。

## 段階と開始条件

1. `extensions` は本記録と `records/reviews/wave1_triage.md` L34 の修正を反映した後に、未使用予備データ非参照の探索的データ・事前登録ハッシュ固定を経て Wave 3 探索的パイプライン検証を開始する。
2. `foundation`・`study5`・`study6` は GPU 不使用で各自の修正・CPU再採点・注記更新を実施し、`verifier` の再検査を受ける。
3. `results/Signal_Tracker_state.json` と `results/Signal_Tracker_export.csv` の確定版生成は、`foundation`・`study5`・`study6` の Wave 2 修正完了後に実行する。
