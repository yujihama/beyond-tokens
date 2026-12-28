# H6 判定記録

判定者は[実証計画書](../docs/plan.md)のH6規定と[事前登録票](preregistration_H6_L6.md)を照合し、本記録に実測結果と判定を記載する。

- 段階: H6
- 試験ID: `h6_qwen15b_v1`
- 判定者: `study6`
- 事前登録票の版: `h6_l6_prereg_v1`（`records/preregistration_H6_L6.md`, SHA-256 `22c00d20a81a48662e723ea34628e17c3cc5ec5c77b52ce42f248907a948d804`）
- 事前登録設定JSON: `results/H6/prereg_config.json`（SHA-256 `81e582c3c92f5365180ff2f05bd895d485eb1fe2c7eb2b3a435605af5cc4dc36`）
- モデル: `QWEN_15B`（`Qwen2.5-1.5B-Instruct`, revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, `bfloat16`, 重み凍結）
- 抽出仕様: 4層 `[6, 13, 20, 27]` × 末尾4位置 `[4, 8, 12, 16]`（各送信16ベクトル・計48ベクトル、BF16換算 `147,456` バイト、1送信 `49,152` バイト）。一方向48ベクトル対照は同4層 × 末尾12位置 `[5..16]`。
- 結果ファイル: `results/H6/H6.csv`（129行: 見出し1行＋親事例128件）、`results/H6/paired_analysis_H6.json`、`results/H6/h6_summary.json`、`results/H6/h6_parent_scores.json`、`results/H6/messages.jsonl`（512行）、`results/H6/trials.jsonl`（6,144行）
- 再現手順: リポジトリルートで `C:\Users\nyham\evidence_gpu\venv\Scripts\python.exe scripts/paired_analysis.py H6 results/H6/H6.csv` を実行する。

## 主要比較と対照結果

層別ブートストラップは出発区画 `s00..s15`（各8件、計128親事例）を層として `10,000` 回・乱数シード `20261227` で算出された。3初期値（`0, 1, 2`）および各親事例2問（`subset`・`complement`）が親事例単位で平均された。

| 指標 | 比較方向・閾値 | 推定値 | 95%信頼区間 | 有効数／予定数 | 判定 |
|---|---|---|---|---|---|
| 主要指標 `main`（3送信48ベクトル） | 正答率 | `0.480469` | 区間未算出（単群平均） | 128 / 128 | 観測値 |
| 対照1 `control1`（一方向48ベクトル） | 正答率 | `0.479167` | 区間未算出（単群平均） | 128 / 128 | 観測値 |
| 対照2 `control2`（`m1` 遮断事前返信） | 正答率 | `0.492188` | 区間未算出（単群平均） | 128 / 128 | 観測値 |
| `main - control1` | 平均 `>= +0.05` かつ下限 `> 0` | `+0.001302` | `[-0.020833, +0.024740]` | 128 / 128 | 未達 |
| `main - control2` | 平均 `>= +0.05` かつ下限 `> 0` | `-0.011719` | `[-0.033854, +0.010417]` | 128 / 128 | 未達 |
| 計算回数揃え一方向 `one_way_compute_matched` | 正答率（`main` との差） | `0.479167`（`+0.001302`） | `[-0.020833, +0.024740]` | 128 / 128 | 未評価（計算効果分離不可） |
| 補助一方向16ベクトル `aux_one_way_16` | 正答率（`main` との差） | `0.486979`（`-0.006510`） | `[-0.031250, +0.018229]` | 128 / 128 | 参考 |
| ゼロ返信 `reply_zero` | 正答率（`main` との差） | `0.484375`（`-0.003906`） | `[-0.027344, +0.019531]` | 128 / 128 | 参考 |
| 別事例返信交換 `reply_replaced_recompute` | 正答率（`main` との差） | `0.489583`（`-0.009115`） | `[-0.032552, +0.013021]` | 128 / 128 | 参考 |
| 最終信号固定 `reply_replaced_fixed_m3` | `main` との `p_yes` 最大絶対誤差 `0.0` | `0.0`（不一致 `0` 件） | 区間対象外（決定的検査） | 3 / 3 初期値 | 合格 |
| 既存モデル凍結・端から端勾配確認 | `adapter1..3 > 0` かつ凍結LLM勾配 `0` | 全3初期値で非ゼロ・凍結LLM `0` | 区間対象外（勾配検査） | 3 / 3 初期値 | 合格 |
| 送受信テンソル実照合 | 形状・dtype・順序・`torch.equal` | `2,688 / 2,688` 一致（注記参照: 自己複製検査） | 区間対象外（決定的検査） | 512 / 512 記録行 | 保留（要注記） |
| 再現性（3初期値 `main`） | 各初期値の `eval_acc` | `0.488281`, `0.488281`, `0.464844` | 区間対象外（初期値別値） | 3 / 3 初期値 | 観測値 |

## 実装検査と勾配伝播の確認

- 学習経路 `m1 -> adapter1 -> B -> m2 -> adapter2 -> A -> m3 -> adapter3 -> B` では `.detach()` および `no_grad` が使用されず、最終二択損失のみから全3変換器へ勾配が伝播した。
- 初回ステップの勾配ノルムは `main` seed 0 で `adapter1=21.595852`、`adapter2=6.529589`、`adapter3=1.818405`、seed 1 で `27.788510`、`7.512448`、`1.561174`、seed 2 で `23.925989`、`8.113179`、`1.798443` であり、凍結LLMの勾配テンソル数は全初期値で `0` であった。
- 学習可能パラメーター数は `main=589,827`、`control2=589,827`、`control1=589,825`（線形層は完全一致し、スカラー `gain` の3個対1個のみ差 `2`）、`aux_one_way_16=196,609` であった。
- 別事例返信交換（`reply_replaced_recompute`）では128件中118件でドナー橋番号が元事例と異なった。該当118件の正答率は seed 0 で `0.483051`、seed 1 で `0.483051`、seed 2 で `0.504237` であった。
- `h6_qwen15b_v1` の `tensor_checks 2,688/2,688` は、実行時点のコードで自己複製 `t_src.clone()` と `t_src` 由来の形状・型を比較した検査結果であり、独立な送信元対デバイス転送後受信入力の照合は未実施である。Wave 1 A-2 規則（未検査行は `null`）と整合させるため、`results/H6/messages.jsonl` の全512行の `tensor_match` を `null` に更新した。差し戻し後に `experiments/study6/run_h6.py` を修正し、固定期待形状（`[16, d]` / `[48, d]`）・固定期待型（`model_dtype`）で、両質問（`q0`, `q1`）の `e1` と `e3`（および `b2`/`a3` 注入スライス、一方向条件の両質問）をデコーダー入力テンソルから独立照合するよう変更した（故障注入回帰テスト追加済み、GPU再実行は未実施）。
- `one_way_compute_matched` は追加順伝播出力を破棄する構成（`_ = ...`）のため、構成上 `control1` と同値となり、計算回数増加単独の効果は測れていない。
- `results/H6/trials.jsonl` と `results/H6/messages.jsonl` の `message_id` 参照整合性: 6,144試行中 `1,536` 行が参照先に存在し、`4,608` 行（seed 1・2 の `main`/`control1`、`control2` 全初期値、`aux_one_way_16` 全初期値）は参照先メッセージ未保存である。次回実行経路（`run_h6.py`）では全条件・全初期値のメッセージ保存へ修正済みである。
- ピークVRAMは `8490.25 MiB`（上限12 GiB未満）、実行時間は `1457.69` 秒であった。

## 判定と理由

- 判定: **保留**（`scripts/paired_analysis.py H6` 出力 `candidate="保留"`、`manual_review_required=true`）
- 判定の根拠: `main - control1`（`+0.001302`, `[-0.020833, +0.024740]`）および `main - control2`（`-0.011719`, `[-0.033854, +0.010417]`）のいずれも、平均差 `+0.05` 以上および95%信頼区間下限 `> 0` の双方を満たさなかった。全条件が機会水準（`0.479〜0.492`）付近に留まり、双方向化や返信交換による有意な差は検出されなかった。
- 事前登録と異なる処理: なし（評価実行前の `prereg_config.json` および `preregistration_H6_L6.md` の SHA-256 と一致）。事前登録ハッシュ `22c00d20a81a48662e723ea34628e17c3cc5ec5c77b52ce42f248907a948d804` を保つため、`records/preregistration_H6_L6.md` の評価用データ参照履歴の `未実施` 表記はそのまま保持されている。また、初回起動プロセスは `main` seed 0 完了直後のログ出力キー誤記 `meta["revision"]` により終了したため、評価集計出力前に `meta["model_revision"]` へ修正し最初から再実行した。
- 実行失敗数・無効出力数・除外数: 本実行（`h6_qwen15b_v1`）で失敗 `0` 件、無効出力 `0` 件、除外 `0` 件。
- 競合する説明と適用範囲: 事前登録時の `dev` オラクル検査で `QWEN_15B` は `s` と `f(g(s))` を自然文で明示しても二択正答率 `0.5000`（`A` 予測率 `0.65625`）であった。したがって本結果から双方向内部表現通信一般の無効性は判断できない。また、学習事例数 `n_train=128`・エポック数 `2`・初期値 `3` の条件での結果であるため、より大規模なモデル・学習量・長期学習・直接読解可能な受信器での挙動は未検証である。
- 次に進む段階: 仕様固定と主要実装検査（勾配非切断・`m3` 固定漏洩 `0.0`）を完了したため、L6の結果を [gate_L6.md](gate_L6.md) に記録する。H6の達成判定には、より強い受信器または学習規模での再検証および未使用予備群（`eval_h6` 残余 `384` 件・`eval_l6` 全 `512` 件）による新規評価が必要である。

## ロール整合・完全記録再実験（`h6_qwen15b_v1_aligned`）

旧版 `h6_qwen15b_v1` では、`format_b_private(b_in) + "\n\n"` へ先に `apply_chat_template` を適用していたため、受信潜在ベクトルおよび質問本文の前に `<|im_end|>\n<|im_start|>assistant\n` が閉じられるロール境界差が存在した。再実験 `h6_qwen15b_v1_aligned` では、`experiments/study6/data_h6_l6.py` の `build_b_query_token_affixes` を用いて表 `g`・受信潜在ベクトル・質問本文・`回答:` を同一の `user` ロール内へ収め、末尾に `<|im_end|>\n<|im_start|>assistant\n` を配置した。既存 `results/H6/` の主集計・記録・事前登録票原本は変更せずに保持し、再実験結果は `results/H6_aligned/` へ分離保存した。

- 試験ID: `h6_qwen15b_v1_aligned`（`--query-role-mode aligned`）
- 事前登録設定JSON・事前登録票: `h6_qwen15b_v1` と同一（`prereg_config.json` SHA-256 `81e582c3c92f5365180ff2f05bd895d485eb1fe2c7eb2b3a435605af5cc4dc36`、`preregistration_H6_L6.md` SHA-256 `22c00d20a81a48662e723ea34628e17c3cc5ec5c77b52ce42f248907a948d804`）
- 学習・開発・評価親事例: 同一の `n_train=128`、`n_dev=64`、`eval_h6` 128親事例（`s00..s15` 各8件）、3初期値 `[0, 1, 2]`（`eval_h6` 残余 `384` 件および `eval_l6` 全 `512` 件は未使用のまま保持）
- 新保存先: `results/H6_aligned/H6.csv`、`results/H6_aligned/paired_analysis_H6_aligned.json`、`results/H6_aligned/h6_summary.json`、`results/H6_aligned/h6_parent_scores.json`、`results/H6_aligned/messages.jsonl`（6,912行）、`results/H6_aligned/trials.jsonl`（6,144行）、`results/H6_aligned/checkpoints/main_seed0.pt`、`results/H6_aligned/checkpoints/control1_ow48_seed0.pt`
- 再現手順: リポジトリルートで `C:\Users\nyham\evidence_gpu\venv\Scripts\python.exe scripts/paired_analysis.py H6 results/H6_aligned/H6.csv` を実行する。

| 指標 | 比較方向・閾値 | 推定値 | 95%信頼区間 | 有効数／予定数 | 判定 |
|---|---|---|---|---|---|
| 主要指標 `main`（3送信48ベクトル） | 正答率 | `0.485677` | 区間未算出（単群平均） | 128 / 128 | 観測値 |
| 対照1 `control1`（一方向48ベクトル） | 正答率 | `0.502604` | 区間未算出（単群平均） | 128 / 128 | 観測値 |
| 対照2 `control2`（`m1` 遮断事前返信） | 正答率 | `0.471354` | 区間未算出（単群平均） | 128 / 128 | 観測値 |
| `main - control1` | 平均 `>= +0.05` かつ下限 `> 0` | `-0.016927` | `[-0.045573, +0.011719]` | 128 / 128 | 未達 |
| `main - control2` | 平均 `>= +0.05` かつ下限 `> 0` | `+0.014323` | `[-0.011719, +0.040365]` | 128 / 128 | 未達 |
| 計算回数揃え一方向 `one_way_compute_matched` | 正答率（`main` との差） | `0.502604`（`-0.016927`） | `[-0.045573, +0.011719]` | 128 / 128 | 未評価（構成上 `control1` と同値） |
| 補助一方向16ベクトル `aux_one_way_16` | 正答率（`main` との差） | `0.472656`（`+0.013021`） | `[-0.010417, +0.036458]` | 128 / 128 | 参考 |
| ゼロ返信 `reply_zero` | 正答率（`main` との差） | `0.476562`（`+0.009115`） | `[-0.011719, +0.029948]` | 128 / 128 | 参考 |
| 別事例返信交換 `reply_replaced_recompute` | 正答率（`main` との差） | `0.475260`（`+0.010417`） | `[-0.013021, +0.033854]` | 128 / 128 | 参考 |
| 最終信号固定 `reply_replaced_fixed_m3` | `main` との `p_yes` 最大絶対誤差 `0.0` | `0.0`（不一致 `0` 件） | 区間対象外（決定的検査） | 3 / 3 初期値 | 合格 |
| 独立送受信テンソル実照合 | 固定期待形状・型・両質問注入スライス | `6,528 / 6,528` 一致（`messages.jsonl` 総 `6,912` 行中 `true=6,528`, `null=384`, `false=0`） | 区間対象外（決定的検査） | 6,528 / 6,528（未注入 `384`） | 合格 |
| 強化版参照・連鎖・ドナー整合検査 | `parent_id`/`seed`/`condition`/全3送信連鎖/`donor_message_id` | 全件一致（全誤り `0` 件） | 区間対象外（決定的検査） | 6,144 / 6,144 試行 | 合格 |
| 再現性（3初期値 `main`） | 各初期値の `eval_acc` | `0.507812`, `0.496094`, `0.453125` | 区間対象外（初期値別値） | 3 / 3 初期値 | 観測値 |

- 強化版 `check_trial_message_integrity(..., require_full_chain=True)` を旧版 `h6_qwen15b_v1` に適用すると `passed=false`（`matched=1,536`、`missing_count=4,608`、`metadata_mismatch_count=1,280`、`donor_error_count=512`、`chain_error_count=0`）が検出された。一方 `h6_qwen15b_v1_aligned` では全条件・全3送信（`control2` の `m2` は `sender_visible_messages=[]`）が条件固有IDおよび `donor_message_id` 付きで記録され、`total_trials=6,144`、`total_messages=6,912`、`matched=6,144`、`missing_count=0`、`metadata_mismatch_count=0`、`chain_error_count=0`、`donor_error_count=0`、`passed=true` が確認された。
- 初回ステップ勾配ノルムは `main` seed 0 で `adapter1=62.986835`、`adapter2=21.985543`、`adapter3=5.118239`、seed 1 で `76.353819`、`21.576090`、`2.666771`、seed 2 で `42.142598`、`8.346819`、`2.126282` であり、凍結LLM勾配テンソル数は全初期値で `0` であった。
- `reply_replaced_recompute` のドナー橋番号不一致 `118` 件の正答率は seed 0 で `0.478814`、seed 1 で `0.491525`、seed 2 で `0.449153` であった。
- `results/H6_aligned/h6_summary.json` の初回出力時は `aux_one_way_16` の `384` 件が `tensor_checks` 集計から漏れていた（`6,144` 件計上）。保存済み `results/H6_aligned/messages.jsonl` から再集計し、`tensor_checks` フィールドのみ `6,528 / 6,528`（総送信 `6,912`、照合済 `true=6,528`、未注入 `null=384`［`reply_replaced_fixed_m3` ターン2］、`false=0`）へ更新した（他の全数値・ハッシュは不変）。`experiments/study6/run_h6.py` にも `ev_16["tensor_checks"]` の加算を追加済みである。
- ピークVRAMは `8498.59 MiB`、実行時間は `913.54` 秒であった。
- 再実験の判定も **保留**（`scripts/paired_analysis.py H6` 出力 `candidate="保留"`、`manual_review_required=true`）であり、旧版 `h6_qwen15b_v1` から判定は変化しなかった。ロール整合・独立テンソル実照合・強化版参照整合を揃えても正答率は機会水準（`0.471〜0.503`）に留まった。大規模モデル・学習量・直接読解可能な受信器での挙動は本結果から判断できない。
