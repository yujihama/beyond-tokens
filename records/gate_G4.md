# G4 判定記録（探索的パイプライン検証・公式判定は未評価）

研究者は G1 公式判定が未達であることを踏まえ、G4 の公式ゲート判定を `未評価` に維持したまま、保護対象外の `exp_eval` に由来する実モデル介入（`QWEN_15B` `RAW_exploratory` 通信系）の独立32環境上で探索的パイプライン検証を実施した。

- 段階・区分: `G4`（T61〜T66）、`exploratory_pipeline_verification = true`、`gate_verdict_allowed = false`
- 判定者: `extensions`
- 事前登録票・設定ハッシュ: [preregistration_G2_G5.md](preregistration_G2_G5.md)（SHA-256 `abb8af7fee608f92f193f2d419027f6beb756697f297a4715014392ef21473ec`）、[prereg_config.json](../results/exploratory_g2_g5/prereg_config.json)（SHA-256 `482f5e638542869255df06da213e6c93d0d8a1ab678e349ad8395c5db7e065b9`）。なお、`prereg_config.json` 内の `recorded_at`（`2026-12-28T07:05:00+00:00`）は JST 時刻に `+00:00` を付した誤記であり、評価前固定の根拠はファイル更新時刻（`2026-12-28 07:01 +09:00`）および `raw_exploratory_summary.json`（`2026-12-27T22:04:32+00:00`）の同一 SHA-256 記録である（ハッシュ維持のため原本は未変更）。また、`exp_eval` の `000` 型 `16/16` 件は（IDは非重複ながら）区画ラベル付き長さ三つ組全 `6^3=216` 通りの鳩の巣原理により、区画ラベル付き構造として `eval_v2` に必ず含まれる。
- 実行スクリプト: [g4_harness.py](../experiments/extensions/g4_harness.py)、[run_g4_g5_exploratory.py](../experiments/extensions/run_g4_g5_exploratory.py)、[fix_wave3_g4_g5.py](../experiments/extensions/fix_wave3_g4_g5.py)
- 結果ファイル（`v1` 監査証跡・無改変保持、正解JSONLは `one_intervention` と `intervention_spec_version` を付与済み）: [g4_real_summary.json](../results/G4/exploratory/g4_real_summary.json)、`results/G4/exploratory/research_agent.jsonl`（1,920行）、`results/G4/exploratory/predictions_locked.jsonl`（2,304行、SHA-256 `a8546e4b...` 無改変）、[prediction_lock.json](../results/G4/exploratory/prediction_lock.json)、`results/G4/exploratory/ground_truth_eval_v1.jsonl`（768行、`g4_v1`）
- 結果ファイル（`v2` クリーン質問変更・併設、正解JSONLは `one_intervention` と `intervention_spec_version` を付与済み）: [g4_real_v2_summary.json](../results/G4/exploratory/v2_clean_question_change/g4_real_v2_summary.json)、`results/G4/exploratory/v2_clean_question_change/research_agent.jsonl`（1,920行）、`results/G4/exploratory/v2_clean_question_change/predictions_locked.jsonl`（2,304行、SHA-256 `3a5a5171...` 無改変）、[prediction_lock.json](../results/G4/exploratory/v2_clean_question_change/prediction_lock.json)、`results/G4/exploratory/v2_clean_question_change/ground_truth_eval.jsonl`（768行、`g4_v2`）
- 結果ファイル（`v3` 23次元特徴量・文言追加なし位置変更・併設）: [g4_real_v3_summary.json](../results/G4/exploratory/v3_clean_features_and_position/g4_real_v3_summary.json)、`results/G4/exploratory/v3_clean_features_and_position/research_agent.jsonl`（1,920行）、`results/G4/exploratory/v3_clean_features_and_position/predictions_locked.jsonl`（2,304行、SHA-256 `ea906c1a...`）、[prediction_lock.json](../results/G4/exploratory/v3_clean_features_and_position/prediction_lock.json)、`results/G4/exploratory/v3_clean_features_and_position/ground_truth_eval.jsonl`（768行、`g4_v3`）
- 結果ファイル（Wave 1 合成ハーネス検証・実モデル評価外）: [harness_validation_summary.json](../results/G4/harness_validation_summary.json)

## `v1`（監査証跡）・`v2`（クリーン質問変更）・`v3`（23次元特徴量・位置変更修正）の比較結果

`v1` の `prediction_lock.json` では、予測本体（`predictions_locked.jsonl`、`2026-12-28 07:27:56.280+09:00` 作成・以後無改変、SHA-256 `a8546e4b8214f73fb23b2306dd62958eec9bd620d5c3003a0ca11b1a8dea3992`）の後に探索3フラグが `2026-12-28 07:34:38+09:00` に事後追記された。差分確認スクリプトで `ground_truth_eval_v1.jsonl`（768行）を保存し、`one_intervention` と `intervention_spec_version="g4_v1"` を付与した上で、`score_locked_predictions()` のオフライン再計算が `g4_real_summary.json`（`up=243, flat=301, down=224`、`ai_c=0.381510`、`fixed=0.398438`、`random=0.386719`）と完全一致することを確認した。また、`v1` の `change_question` には基準質問 `q_local=0` 自身の無変化比較（探索47件: `ai_c=24 / fixed=5 / random=18`、評価 `27/768` 件）が含まれていた。

`v2` では `q_local=0` 自己比較を排除した12件構成（`1..5` 対 `0` および `2` 対 `1` を自地図・ドナー地図で各6件）で再実行し、`freeze_predictions(..., extra_manifest=META_BASE)` により探索3フラグ込みで直接ロックした（SHA-256 `3a5a51712f8ea3f9e1f5312745acd99f0d21bd3efb40c0a12fec8110de2f2c96`、凍結 `2026-12-27T22:49:15.879624+00:00` → 採点 `2026-12-27T22:49:15.900752+00:00`）。

`v3` では、変更前質問（区画 one-hot 3＋極性1）と変更後質問（区画 one-hot 3＋極性1）および変化フラグ2次元を含む23次元特徴量を自地図・ドナー地図へ導入し、`change_position`（`pos_mode in (0, 1, 2)`）から `\n情報:` の文言追加を廃止して同一 `base_token_ids` 内への1ベクトル挿入へ統一した。さらに、`prediction_lock.json` に `intervention_spec_version="g4_v3"` と `eval_interventions_sha256`（`fb5d38766044b6b991048d76a58c036f86c96e2f99375c891741e0d0347b22fe`）を記録し、採点前に版タグと全768件の `one_intervention` 完全一致を検証する仕様へ改修した（予測本体 SHA-256 `ea906c1ae2c04afc21aad8a3ee1fb8bd1dc52df573e5ca7d4e942fa89becd947`、凍結 `2026-12-28T00:37:42.289430+00:00` → 採点 `2026-12-28T00:37:42.319057+00:00`）。`ENV11_IV041`（`0->2`）と `ENV11_IV045`（`1->2`）の特徴量L2差は `1.414214` であり、全3条件で予測確率分布が区別された（`ai_c`: `[0.357423, 0.368970, 0.273608]` 対 `[0.519149, 0.067239, 0.413612]`）。

| 版・3分類分布（`up / flat / down`） | 条件 | 正答率（768件） | 均衡精度 | Brier誤差（二乗和平均） | 計算ops |
| --- | --- | --- | --- | --- | --- |
| `v1`（`243 / 301 / 224`、常時 `flat` `0.391927`） | `ai_c` | `0.381510` | `0.393637` | `0.805220` | `3,828,672` |
| `v1` | `fixed` | `0.398438` | `0.419262` | `0.826995` | `406,912` |
| `v1` | `random` | `0.386719` | `0.404231` | `0.824121` | `406,912` |
| `v2`（`268 / 263 / 237`、常時 `flat` `0.342448`） | `ai_c` | `0.404948` | `0.408597` | `0.797661` | `3,828,672` |
| `v2` | `fixed` | `0.425781` | `0.429214` | `0.810579` | `406,912` |
| `v2` | `random` | `0.407552` | `0.411035` | `0.810087` | `406,912` |
| `v3`（`276 / 256 / 236`、常時 `flat` `0.333333`） | `ai_c` | `0.423177` | `0.425053` | `0.802010` | `7,008,192` |
| `v3` | `fixed` | `0.430990` | `0.432000` | `0.796277` | `744,832` |
| `v3` | `random` | `0.403646` | `0.404230` | `0.794743` | `744,832` |

| 版・比較 | 平均差 | 95%信頼区間（32環境単位・10,000回） | 探索参照閾値 | 充足状況 |
| --- | --- | --- | --- | --- |
| `v1` `ai_c - fixed` | `-0.016927` | `[-0.046875, +0.013021]` | `>= +0.10` かつ下限 `> 0` | 未充足 |
| `v1` `ai_c - random` | `-0.005208` | `[-0.039063, +0.027344]` | `>= +0.10` かつ下限 `> 0` | 未充足 |
| `v2` `ai_c - fixed` | `-0.020833` | `[-0.049479, +0.006510]` | `>= +0.10` かつ下限 `> 0` | 未充足 |
| `v2` `ai_c - random` | `-0.002604` | `[-0.042969, +0.036458]` | `>= +0.10` かつ下限 `> 0` | 未充足 |
| `v3` `ai_c - fixed` | `-0.007813` | `[-0.033854, +0.018229]` | `>= +0.10` かつ下限 `> 0` | 未充足 |
| `v3` `ai_c - random` | `+0.019531` | `[-0.015625, +0.054688]` | `>= +0.10` かつ下限 `> 0` | 未充足 |

- 合成ハーネス検証値との区別: Wave 1 の合成環境（`flat` 比率 `0.9375`）では `ai_c=0.9948` / `fixed=0.9831` / `random=0.9857` であったが、実モデル介入環境（`v1`〜`v3`）では `flat` 比率が `0.333〜0.392` と均衡しており、傾向が異なった。
- 隔離・予測ロック・計算資源: 評価24件の探索時アクセス遮断、単一介入強制、全16キー JSONL 形式、SHA-256 予測ロック一致、異版間採点拒否（`v2` 対 `v1`、`v3` 対 `v2`）が確認された。`v1` 実行時間 `128.28` 秒（ピークVRAM `4196.69 MiB`）、`v2`・G5 再評価合計 `166.57` 秒（ピークVRAM `4165.60 MiB`）、`v3` 実行時間 `63.83` 秒（ピークVRAM `4165.60 MiB`）であった。

## 質問変更の極性反転監査と32環境独立性監査（CPU 監査）

研究者は `G4 v3` 評価対象に対する追加の CPU 監査2件を実施し、`change_question_polarity_audit.json` と `environment_independence_audit.json` を `results/G4/exploratory/v3_clean_features_and_position/` に保存した。

- 事前登録票「質問極性反転」との差異（[preregistration_G2_G5.md](preregistration_G2_G5.md) 22行、原本は無改変）: `G4 v3` の評価対象 `change_question` 162件を `results/G2/exploratory/g2_trials.jsonl` の `(world_id, question_id)` と全件照合した結果、区画変化を伴う項目が `135/162` 件、ボタン順変化を伴う項目が `98/162` 件、極性変化を伴う項目が `113/162` 件であった。内訳は、区画＋極性＋ボタン順変化 `48` 件、区画＋極性変化 `38` 件、区画＋ボタン順変化 `33` 件、極性＋ボタン順変化 `17` 件（例: `ENV00_IV046` は北の質問極性反転に加え、`['いいえ','はい']` から `['はい','いいえ']` へのボタン順反転を伴い、`observed_delta_yes=-0.388666`）、区画のみ変化 `16` 件、区画・ボタン順を固定した純粋極性反転 `10` 件であった。純粋極性反転 `10` 件の部分集合では全3条件の正答率が `7/10 = 0.700000`（Brier 誤差: `ai_c=0.343035`, `fixed=0.528301`, `random=0.471756`）であったが、標本数が小さいため条件間の優劣は判定できない。
- 32環境間の独立性制約: `seed=20261227` の環境構築を CPU 上で再現監査した結果、32環境の基準地図は32固有地図で非重複である一方、384個のドナー枠は124固有地図から重複抽出されており（最大再利用 `8` 回）、うち `31` 地図が他環境の基準地図と重複していた。異なる環境間で同一の `(context_world_id, kind, q_before_local, q_after_local)` を共有する項目は `80` 組あり、ボタン順と `observed_delta_yes` まで完全一致した組が `3` 組存在した（`ENV01_IV047` と `ENV21_IV041`: `W0A01D94E` `q 0->2`, `-0.509953`、`ENV08_IV049` と `ENV22_IV043`: `W1C3AB5CB` `q 0->4`, `-0.573245`、`ENV05_IV044` と `ENV14_IV050`: `W276BDCCE` `q 0->5`, `+0.254824`）。`g4_harness.py` の環境単位ブートストラップ95%信頼区間は32環境間の独立性を仮定するため、本記録の信頼区間は独立標本下の厳密な区間推定ではなく探索的参照値として扱う。

## 判定と適用範囲

- 公式判定: **`未評価`**（G1 公式判定が未達であり開始条件を満たしていないため）
- 実行失敗数・無効出力数・除外数: `0 / 0 / 0`
- 探索結果の要点と判断できない範囲: `v1`・`v2` では `ai_c` が Brier 誤差を最小化した一方（`v1: 0.805220`、`v2: 0.797661`）、`v3` では `random`（`0.794743`）および `fixed`（`0.796277`）が `ai_c`（`0.802010`）を下回った。3分類方向予測正答率はいずれの版でも `fixed` を上回らず、探索参照閾値（平均差 `+0.10` 以上かつ95%信頼区間下限 `> 0`）も全版で未充足であった。`v3` の選択計算量は `fixed`・`random` の約9.4倍であった。本検証は17次元（`v1`/`v2`）または23次元（`v3`）のガウス・リッジ事後モデル（`QWEN_15B` `RAW_exploratory` 基準）に限定されるため、LLM 自体を研究用AI `C` に用いた場合や G1 本来の高正答率チャネル下での G4 成否は判断できない。なお、G6（人対象予備試験）の開始条件は G5 達成および所属先手続き確認であり、G4 の本結果からは G6 実施可否は判断できない。
