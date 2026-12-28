# Wave 3 外部レビュ指摘の採否記録

研究者は Wave 3 の成果物（G2〜G6・概念カード・進捗表・総括報告書）に対する外部2モデルのレビュ結果を確認し、全10件の指摘について分類・根拠・採否・対応方針を確定した。発散防止のため第4波の外部レビュは開かず、全10件の反映・差分 GPU 再計測・`verifier` の最終検査を完了した。

## 対象レビュ

- [Review Wave 3 (GPT-6.3-Astra): G2-G6, Tracker \& REPORT](t3-thread://v2/02339952-7e5d-419f-93de-fe40a3f60db8/mcp:77c29c05-e73d-4394-9723-21259fb957e9)
- [Review Wave 3 (Claude Fable 5.2): G2-G6, Tracker \& REPORT](t3-thread://v2/02339952-7e5d-419f-93de-fe40a3f60db8/mcp:1ecbc80f-9442-44c3-adde-ddc6f6f76cdc)

## 指摘と採否の一覧

| ID | レビュ元 | 重要度 | 採否・状態 | 対象 | 分類 | 根拠（確認事項） | 実施した対応・検証結果 |
|---|---|---|---|---|---|---|---|
| A3-1 | GPT-6.3-Astra | P0 | 採択・完了 | `run_g4_g5_exploratory.py` / G5 | 埋め込み復元バグ | `emb_g3.weight[sig_ids].copy_(...)` が Python `list` の advanced indexing により一時コピーを更新しており、本体が未学習埋め込みのまま D群・Q群が評価されていた（CPU検算で更新0行、直接代入で8行一致）。 | 行単位直接 `copy_()`＋`torch.equal` アサートへ修正し、`fix_wave3_g4_g5.py` で D群・Q群を GPU 再計測した（復元ノルム変化 `22.973828`、`D_lexical TOKEN=0.527344`、`D_two_hop TOKEN=0.515625`、`Q TOKEN=0.529297`）。修正前値も `g5_summary.json` と `gate_G5.md` に監査履歴として併記した。 |
| A3-2 | GPT-6.3-Astra | P0 | 採択・完了 | `data_audit.json` / `REPORT.md` / 各判定票 | 保護データ読込範囲・鳩の巣原理 | Wave 3 の実行経路では保護4分割が遮断されたが、Wave 2 では H5・H6 の全件読込後抽出および L5 再採点の送信側全行解析が行われていた。また、`000` 型全216構造のうち `pilot+train+dev` が152構造、`eval_v2` が残り64構造を占めるため、`exp_eval` の `000` 型16件は全件が構造重複する。 | `data_audit.json`・`gate_G2.md`〜`gate_G5.md`・`REPORT.md` で、全Wave未読込・Wave 2 抽出/索引時のみファイル読込かつ全Waveモデル未評価・Wave 3 遮断の3区分と、`000` 型 `16/16` 件の構造重複（全ID非重複）を明記した。 |
| A3-3 | GPT-6.3-Astra | P1 | 採択・完了 | `run_g4_g5_exploratory.py` / `gate_G4.md` | 質問変更定義 | `v1` の `change_question` に基準 `q_local=0` 自身の無変化比較（`IV040`・`IV046`、評価27/768件・探索47件で変化量 `0.0`）が混入していた。 | 真の質問変更12件（`1..5` 対 `0` および `2` 対 `1`）へ修正した `v2_clean_question_change/` を併設実行し（`ai_c=0.404948`、`fixed=0.425781`、`random=0.407552`）、`v1` と並べて `gate_G4.md`・`REPORT.md` へ記録した。 |
| A3-4 | GPT-6.3-Astra | P1 | 採択・完了 | `gate_G5.md` / `REPORT.md` / `g5_summary.json` | 定数回答解釈・モデル別不変性 | `D_two_hop FULL`（`0.484375`）は定数回答（`0.500000`）と異なり、Q群 `FULL` の定数一致率も未保存であった。既存256問と再読込検査は `QWEN_15B` のみで実施され、`QWEN_05B` は既存入力行と `lm_head` の不変性のみ検査済みであった。 | `g5_summary.json` に `D_two_hop`・`Q` 全条件の定数一致率・`NONE` 一致率を保存し、`gate_G5.md`・`REPORT.md` で `D_two_hop FULL` の非定数応答および `QWEN_15B`/`QWEN_05B` の検査範囲を書き分けた。 |
| A3-5 | GPT-6.3-Astra | P1 | 採択・完了 | `gate_G2.md` / `C-001.md` | 学習率・シード記載 | 事前登録 `codebook_lr=0.01` に対し、`DIST`/`REF` は実装で `0.025` が使用されており、記録上の `101/202/303` は実乱数シードと異なる対応付けラベルであった。 | 原本ハッシュを保持したまま、コード実値（`DIST`/`REF`=`0.025`、`SEND`/`DIRECT`=`0.01`、`DIST_k8=20261235`、`REF_k8=20261307/20261429/20261530`、`SEND_k8=20262027/20261429/20261530`、`DIRECT_k8=101/202/303`）を `gate_G2.md`・`C-001.md` へ明記した。 |
| F3-1 | Claude Fable 5.2 | P0 | 採択・完了 | `g4_harness.py` / `prediction_lock.json` / `gate_G4.md` / `test_experiments.py` | 予測ロック追記・再現性・正解保存 | `v1` の `prediction_lock.json` に探索3フラグが `2026-12-28 07:34:38+09:00` に事後追記され、現行コードからの再生成と一致しなかった。また、`gt_by_env` が未保存であった（`predictions_locked.jsonl` は `07:27:56.280+09:00` から無改変で SHA-256 `a8546e4b...` 一致）。 | `freeze_predictions` に `extra_manifest` 引数を追加して `v2` では `META_BASE` を直接出力させた。`v1` 4ファイルは未変更のまま事後追記時刻を `gate_G4.md` に記録し、`ground_truth_eval_v1.jsonl` を保存して `score_locked_predictions()` オフライン再現テストを `tests/test_experiments.py` に追加した。 |
| F3-2 | Claude Fable 5.2 | P1 | 採択・完了 | `REPORT.md` / `gate_G5.md` | 保存データとの裏付け一致 | `REPORT.md` L29 が既存256問・再読込検査を `QWEN_15B`/`QWEN_05B` 双方で実測と記載し、`gate_G5.md` L41 が未保存の Q群 `FULL` 定数1一致率を `1.000000` と記載していた。 | `A3-4` と共通対応として、`REPORT.md` L29 でモデル別に実施範囲を分離し、`g5_summary.json` に Q群 `FULL` を含む全条件の定数一致率・`NONE` 一致率を保存して `gate_G5.md` の数値を裏付けた。 |
| F3-3 | Claude Fable 5.2 | P1 | 採択・完了 | `build_tracker_state.py` / 進捗表 | 作業メモ精度・G5理由 | `T49`・`T68`・`T69` に一部未実施条件の補足がなく、`G5` の判定理由が「G1・G3未達のため」と記載されていた（G3 の公式判定は `未評価`）。 | `T49`・`T68`・`T69` に個別 `tnote` を設定し、`G5` 判定理由を「G1未達・G3未評価のため」へ訂正して `Signal_Tracker_state.json`・`Signal_Tracker_export.csv` を再生成した（`validate()`・`makeCSV()` 通過）。 |
| F3-4 | Claude Fable 5.2 | P1 | 採択・完了 | `prereg_config.json` / `gate_G2.md`〜`gate_G5.md` | タイムゾーン誤記 | `prereg_config.json` の `recorded_at`（`2026-12-28T07:05:00+00:00`）は評価記録（`2026-12-27T22:04:32Z`〜`22:28:49Z`）より後を示していた（JST 時刻に `+00:00` を付した誤表記と推定）。 | SHA-256（`482f5e63...`）維持のため原本は未変更とし、`gate_G2.md`〜`gate_G5.md` の設定ハッシュ項に誤表記と評価前固定根拠（更新時刻 `2026-12-28 07:01 +09:00` および `raw_exploratory_summary.json` の同一ハッシュ）を追記した。 |
| F3-5 | Claude Fable 5.2 | P2 | 採択・完了 | `REPORT.md` | 保護データ記述・実ファイル名 | `REPORT.md` L43 が4群すべてを「一度も読み込まれていない」と記載し、L47〜48 がディレクトリ表記 `eval_h6`・`eval_l6` を用いていた。 | `A3-2` と共通対応として、`REPORT.md` でファイル読込履歴区分を正確化し、実ファイル名 `eval_h6_*.jsonl`・`eval_l6_*.jsonl` 表記へ修正した。 |

## 実測・完了事実と判断できない範囲

全10件の反映、`fix_wave3_g4_g5.py` による差分 GPU 再計測（`166.57` 秒、ピークVRAM `4165.60 MiB`）、`Signal_Tracker_state.json` / `Signal_Tracker_export.csv` 再生成、`tests`（`18/18 OK`）・`pilot`（`16/16 OK`）・`node tests/test_tracker.js`・`verifier` 最終検査（掲示板 `#107`）がすべて完了した。凍結ハッシュ（`preregistration_G2_G5.md`: `abb8af7f...`、`prereg_config.json`: `482f5e63...`、`G4 v1 predictions_locked.jsonl`: `a8546e4b...`、`G4 v2 predictions_locked.jsonl`: `3a5a5171...`）は維持され、`git diff --name-only` は空である。

なお、コード実値照合で確認した差異（`DIRECT_k8` 学習率: コード実値 `0.01` 対 統合指示時メモ `0.02`、`SEND_k8` / `DIRECT_k8` 実シード: コード実値 `20262027/20261429/20261530`・`101/202/303`）については、コード実値を正として `gate_G2.md`・`C-001.md` に記録した。本記録から、保護対象データ上の性能、`QWEN_05B` での既存256問保持・一時保存再読込結果、他系列モデル・他言語・独立評価者検討・人手採点・実参加者試験の結果は判断できない。
