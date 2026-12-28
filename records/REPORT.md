# ローカルLLM通信検証の総括報告

研究者はローカルLLM2種（`Qwen2.5-0.5B-Instruct`・`Qwen2.5-1.5B-Instruct`、オフライン固定）を用い、全11段階（80作業）の検証・記録・監査を実施した。本報告書は実測された公式判定、探索的パイプライン検証の結果、解明された技術的知見、外部レビュ履歴、および未評価範囲を区別して整理する。

## 全11段階の判定一覧

進捗表の確定状態（[Signal_Tracker_state.json](../results/Signal_Tracker_state.json)、[Signal_Tracker_export.csv](../results/Signal_Tracker_export.csv)）は、完了作業 `76 / 80`（うち T45〜T74 は探索範囲での実施で一部未実施条件を各作業メモに明記、未着手は G6 実参加者作業 T77〜T80）、公式判定 `達成 1 / 未達 1 / 保留 4 / 未評価 5` である。

| 段階 | 区分 | 公式判定 | 主な実測値 | 判定票 |
| --- | --- | --- | --- | --- |
| G0 | 事前検査 | **達成** | T01 配布CSVとバイト一致（最大差 `0.0`）。全32組で BF16/FP32 全64方向対照誤差 `0.0`、順方向 `QWEN_05B` 28/32・`QWEN_15B` 26/32。 | [gate_G0.md](gate_G0.md) |
| G1 | 事前検査 | **未達** | `G1_v1` `eval`（512親地図・5初期値・層27 `linear`、構造重複192/512件あり）で `RAW=0.499023`、`NONE=0.500000`、`SHUFFLE=0.501367`、`FULL=0.500000`。`G1_v2`（構造分離済み）は `eval_v2` 未実行につき `未評価`（未使用予備保護）。 | [gate_G1.md](gate_G1.md) |
| H5 | 主試験 | **保留** | `eval_pairs` 120対（5初期値）で `main=0.506667`、`control1=0.500833`、`control2=0.508333`（`main-control1=+0.005833` `[-0.010000,+0.020833]`、`main-control2=-0.001667` `[-0.020000,+0.015833]`）。`FULL` 開始検査未通過。 | [gate_H5.md](gate_H5.md) |
| L5 | 主試験 | **保留** | `free_32=0.500000`（32.0 tok）、`free_2048=0.504167`（173.25 tok、到達 `0.0`）、`latent=0.506667`。`short-latent` 上限および `long-short` 下限が未充足。`v2` 再採点（`L5_rescored.csv`）・`v3` 矛盾優先再採点（`results/L5/v3_contradiction_first/L5_rescored_v3.csv`、`specified_512=0.531944`・`free_2048=0.015278`・全9対象条件で `contradiction_districts=0`）とも `保留` 不変。 | [gate_L5.md](gate_L5.md) |
| H6 | 主試験 | **保留** | `eval_h6` 128親事例（3初期値）で旧 `v1`: `main=0.480469`、`control1=0.479167`、`control2=0.492188`。ロール整合・全送信連鎖記録の `H6_aligned`（`main=0.485677`、`control1=0.502604`、`control2=0.471354`、`tensor_checks 6,528/6,528`［総送信 `6,912`・`null=384`=`reply_replaced_fixed_m3` ターン2・`false=0`］、`referential_integrity passed=true`）も `保留` 不変。 | [gate_H6.md](gate_H6.md) |
| L6 | 主試験 | **保留** | 旧 `v1`: `short=0.488281`（32.0 tok）、`long=0.488281`（734.45 tok）、`interaction=+0.009115` `[-0.026042,+0.044271]`。`v2` 再採点（`results/L6/v2_rescored/L6_rescored_v2.csv`、`long=0.330729`）・ロール整合 `L6_aligned`（`interaction=-0.009115` `[-0.049479,+0.031250]`、`mixed_reply_text=0.488281` / `mixed_reply_latent=0.511719`）とも `保留` 不変。 | [gate_L6.md](gate_L6.md) |
| G2 | 追加（探索実施） | **未評価** | 別データ `exp_eval`（128親地図）上で `RAW_exploratory=0.614583`、`SEND_k2=0.604167`、`SEND_k4=0.578125`、`SEND_k8=0.571615`（`DIST_k2=0.500000` は定数崩壊）。 | [gate_G2.md](gate_G2.md) |
| G3 | 追加（探索実施） | **未評価** | `<SIG_0>〜<SIG_7>` 分離更新で既存 `embed_tokens`・`lm_head` 誤差 `0.0`、既存256問低下 `0.0`、再読込差 `0.0`。`TOKEN=0.513021`、`WRONG_OPPOSITE=0.497396`。 | [gate_G3.md](gate_G3.md) |
| G4 | 追加（探索実施） | **未評価** | 実モデル介入32環境・768件で `v1`（自己質問比較あり、SHA-256 `a8546e4b...`）は `ai_c=0.381510` / `fixed=0.398438` / `random=0.386719`（Brier `0.805220`）。`v2`（クリーン質問変更、SHA-256 `3a5a5171...`）は `ai_c=0.404948` / `fixed=0.425781` / `random=0.407552`（Brier `0.797661`）。`v3`（23次元特徴量・文言追加なし位置挿入、SHA-256 `ea906c1a...`）は `ai_c=0.423177` / `fixed=0.430990` / `random=0.403646`（Brier `0.802010` / `0.796277` / `0.794743`）。 | [gate_G4.md](gate_G4.md) |
| G5 | 追加（探索実施） | **未評価** | `M_fewshot_8=0.580729`（`QWEN_05B`、既存重み誤差 `0.0`、`+0.080729` 対 `M_none`）。埋め込み復元修正後の `D_lexical TOKEN=0.527344`（`+0.027344` 対 `NONE`）、`D_two_hop TOKEN=0.515625`・`FULL=0.484375`（`NONE=0.500000` と非同一）。`Q TOKEN=0.529297`・`NONE`・`FULL` は定数ボタン1へ崩壊。 | [gate_G5.md](gate_G5.md) |
| G6 | 追加（準備検査のみ） | **未評価** | 等文字数（756文字）・等例数（4例）教材P/Q草稿と模擬データ集計検査のみ完了。実参加者試験は未実施。 | [gate_G6.md](gate_G6.md) |

## 検証と改善ループで解明された技術的知見

- 隠れ状態の共通平均支配と深さ別線形識別性: `QWEN_15B` 層27の隠れ状態では共通平均がエネルギー99.66%（ペア余弦 `0.9966`）を占め、`train` 統計標準化で0.44%（余弦 `0.0020`）へ低下した。線形プローブは層27で `0.8021〜0.8099`、層20（深さ75%）で `0.8711〜0.8724` に達した。
- 凍結受信側の読解能力と端から端最適化の分離: 真の3ビット連続ベクトル注入は2エポックで `0.9375` に達した一方、1,536次元実隠れ状態からの単一位置変換器学習は `0.496〜0.525` に停滞した。探索的2段階チャネル（層20 Ridge 3次元連続射影＋`Linear(3,1536)` RMS正規化）では `exp_eval` 正答率が `0.614583`（`NONE` 比 `+0.114583`、`SHUFFLE` 比 `+0.151042`）へ上昇した。
- 自然文の生成挙動と受信側推論のボトルネック: L5 の完全規則文（`rule_full`）は独立復元器で `1.000000` 復元できたが、受信側 `QWEN_15B` の追加質問正答率は `0.516667` に留まった。一方、欠落していた共通橋の本数を明記して追記すると `0.770833`（`rule_presence`）・`0.733333`（`free_32`）へ上昇した。L6 でも完全規則文と全3事実オラクル注入の正答率はともに `0.500000` であった。
- 離散化方式と定数崩壊の診断: G2 探索検証では、回答確率距離に基づく `REF`・`SEND` が `DIST`・`DIRECT` を上回ったが、`DIST_k2` や G3 対照群、G5 Q群では定数ボタン1（一致率 `1.000000`）への崩壊が発生した。正答率単独ではなく定数回答一致率と `NONE` 一致率を併記したことで、見かけの正答率（例: G5 Q群 `0.529297`）と非定数応答（例: `D_two_hop FULL=0.484375`・定数1一致率 `0.765625`、修正後 `D_lexical TOKEN=0.527344`・定数1一致率 `0.886719`）を識別できた。
- 重み共有解除と厳密不変性: Qwen2.5 の `tie_word_embeddings=True` に対し、読込後に `lm_head.weight` を複製分離してから新規8入力行を勾配マスク更新する手順により、`QWEN_15B` では既存 `embed_tokens` 行・`lm_head` 全行の最大絶対差 `0.0`・既存256問ロジット差 `0.0`・一時保存再読込差 `0.0` が実測された。`QWEN_05B`（G5 M群）では既存 `embed_tokens` 行・`lm_head` 全行の最大絶対差 `0.0` のみ実測され、既存256問保持と一時保存再読込検査は未実施である。
- 実モデル介入における予測較正と正答率の乖離・監査上の制約: G4 探索検証の `v1`・`v2` では期待情報利得最大選択（`ai_c`）が Brier 誤差を最小化した一方、23次元特徴量と同一トークン列位置挿入へ修正した `v3` では `random`（`0.794743`）・`fixed`（`0.796277`）が `ai_c`（`0.802010`）を下回った。3分類方向予測正答率はいずれの版でも `fixed` を上回らなかった。さらに、事前登録票（[preregistration_G2_G5.md](preregistration_G2_G5.md) 22行）の「質問極性反転」に対し、`v3` 評価対象 `change_question` 162件では区画変化 `135` 件・ボタン順変化 `98` 件が混在し、純粋極性反転は `10` 件（全3条件 `7/10=0.700000`、標本数が小さく優劣判定不可）に限られた。また、32環境のドナー384枠が124固有地図から重複抽出され（基準地図重複 `31` 地図、環境間の完全一致介入 `3` 組: 例 `ENV01_IV047` と `ENV21_IV041` の `-0.509953`）、環境単位ブートストラップ95%信頼区間は独立標本下の厳密な区間推定ではなく探索的参照値である。
- 概念の帰属: 探索検証で観測された記号割当（[C-001.md](concept_cards/C-001.md)）は既存概念（単一障害点／共通依存先の有無）で説明可能であり、未知の新規概念としては分類されない。

## 外部レビュと監査対応の履歴

研究者は Wave 1〜3 で各波2モデル（計6スレッド・計30件）の外部レビュを実施し、全30件を採択・記録した。

- Wave 1 採否記録: [wave1_triage.md](reviews/wave1_triage.md)（10件: `G1_v1` 構造重複追補、テンソル照合 `null` 規則、H5 評価分離、L5/L6 抽出器否定・範囲・不確実除外、L6 一方向上限修正、事前登録ハッシュ固定など）
- Wave 2 採否記録: [wave2_triage.md](reviews/wave2_triage.md)（10件: `preregistration_H5_L5.md` 原本ハッシュ復元、L5/L6 抽出器修正と CPU 再採点、H6 両質問実注入スライス照合と `messages.jsonl` `null` 整合、`one_way_compute_matched` 分離不可注記、H6/L6 参照整合性と未保存範囲明記、`G1_v1`/`G1_v2` 判定分離、G2〜G5 `未評価` 表記統一など）
- Wave 3 採否記録: [wave3_triage.md](reviews/wave3_triage.md)（10件: G5 埋め込み行単位直接コピー修正と D/Q 再計測、G4 `v1` 正解保存と `v2` クリーン質問変更併設、`freeze_predictions` の `extra_manifest` 対応、タイムゾーン誤記注記、保護データ読込履歴区分と `000` 鳩の巣原理注記、G2 学習率・シード実値記載、G5 定数一致率保存、進捗表 T49/T68/T69・G5 理由修正、`REPORT.md` 書き分け、回帰テスト追加）
- PR #1 レビュー指摘13件（P1×4・P2×9）対応: `study5`（`l5_auto_blind_v3` 矛盾優先判定と `results/L5/v3_contradiction_first/` 分離、`run_l5.py` 出力先/版ガード、`load_or_extract_sender_cache` 7項目検証、`verify_prereg_matches_h5` 事前照合）、`study6`（`build_b_query_token_affixes` によるロール/採点位置統一、`iter_parent_subbatches` バッチ刻み一致、全送信連鎖記録と強化版 `check_trial_message_integrity`、`l6_auto_blind_v2` 分離と H6 書換切離し、`results/H6_aligned/`・`results/L6_aligned/` 再実験）、`extensions`（G4 版別出力先・採点前 `intervention_spec_version`/`one_intervention` 照合、G4 `v3` 23次元特徴量と文言追加なし位置挿入、`g6_materials.py` 出自完全検証、`build_tracker_state.py` `strict_campaign_verify` 厳格検証）を実施し、既存主集計・旧ロック本体はすべて無改変で保持した。なお、G4 `v1`/`v2` の `ground_truth_eval*.jsonl` には照合用の `one_intervention` と `intervention_spec_version` を付与した（`predictions_locked.jsonl` SHA-256 `a8546e4b...` / `3a5a5171...` は無改変）。
- PR #1 再レビュー指摘11件（P1×3・P2×7・P3×1、CPU のみ対応）: `experiments/common/models.py` の環境可搬化に加え、`study5`（`rescore_l5_cpu.py` の既定一意出力先＋一括確定、`l5_pipeline.py` `v3` 同一節の明記本数＋ID列挙矛盾検出・保存済み2,160件影響 `0` 件確認）、`study6`（`run_l6.py` 既定 `--h6-dir results/H6_aligned`＋`verify_h6_source_for_l6`＋`L6_EVAL_SEED=0`、`rescore_wave2_cpu.py` 一意出力先＋一括確定、`check_trial_message_integrity` 強化、`h6_summary.json` `tensor_checks` の `6,528/6,528` 再集計反映、BPE結合モックトークナイザーテスト可搬化）、`extensions`（`freeze_predictions` 既存ファイル・重複キー拒否、`score_locked_predictions` 重複キー拒否、`run_g2_g5_exploratory.py` `--out-root` 非上書き化と `v3` 揃い、`change_question_polarity_audit.json` と `environment_independence_audit.json` の CPU 監査生成、`build_tracker_state.py` の0バイト/不正ファイル拒否・4修正版必須化・数値の完全動的読込）を実施した。
- PR #1 追加レビュー指摘8件（P1×2・P2×6、CPU のみ対応）: `experiments/common/models.py` でローカル重み・設定ファイルの SHA-256 指紋検証と `model_revision` への非固定識別子付与を行い、`study5`（`load_or_extract_sender_cache` への `model_artifact_sha256` 8項目目追加、`l5_pipeline.py` `v3` の括弧列挙スコープ限定・保存済み3,120件の節差分 `0` 件確認）、`study6`（`run_l6.py aligned-from-text` の `--rescored-csv` 追加、`verify_h6_source_for_l6` での `H6.csv`・`h6_parent_scores.json`・`arm_means` 照合と `run_h6.py` の今後のハッシュ記録、`protocol_harness.py` での非 `control2` ターン2送信者 `m1` 参照検査追加）、`extensions`（`run_g2_g5_exploratory.py` の G5 バケット構築 `KeyError` 修正、`g4_harness.py` の `load_and_verify_locked_predictions` 共通化、`fix_wave3_g4_g5.py audit_v3_cpu` でのロック/重複/仕様版検証・`--out-dir` 反映・既存監査JSON保護）を実施した。
- 主な未改変保護・再採点対応: `results/G1/`・`results/H5/`・`results/L5/{L5.csv, L5_rescored.csv, paired_analysis_L5*.json, l5_*summary.json}`・`results/H6/`・`results/L6/{L6.csv, L6_rescored.csv, paired_analysis_L6*.json, l6_*summary.json}`・`results/G4/exploratory/{predictions_locked.jsonl, prediction_lock.json, research_agent.jsonl, g4_real_summary.json}`・`results/G4/exploratory/v2_clean_question_change/{predictions_locked.jsonl, prediction_lock.json, research_agent.jsonl, g4_real_v2_summary.json}` は監査証跡として保持され、再採点・再実験結果は別ディレクトリへ分離保存された。

## 未評価範囲・保護データ・次の段階

保護対象データの読込履歴区分は以下のとおりである。

- 全 Wave で未読込かつモデル未評価: `results/G1_v2/data/eval_v2`（512親地図）、`results/H6/data/eval_l6_*.jsonl`（512親事例）
- Wave 2 の分割抽出・CPU再採点索引作成時にファイル読込されたが、全 Wave でモデル推論・学習・採点に未使用かつ Wave 3 で読込遮断: `results/H5/data/eval_pairs` 残余392対、`results/H6/data/eval_h6_*.jsonl` 残余384親事例
- `exp_eval` の `000` 型構造重複注記: `world_id`・`bridge_id`・`question_id` は全分割で非重複であるが、区画ラベル付き長さ三つ組 `6^3=216` 通りの鳩の巣原理により、`exp_eval` の `000` 型 `16/16` 件は区画ラベル付き構造として `eval_v2` に必ず含まれる。

本報告時点では、以下の事項は未実施であり、既存の結果から判断できない。

- `G1_v2` 構成の多エポック学習完走および `eval_v2` 上での性能
- `results/L5_v3`・`results/L6_v2` での新規自然文生成やり直し、および `results/H5/cache/*.pt` のメタ付き再作成
- `FULL` で基本課題・追加課題・集合照合を高正答率で解ける大規模モデルや別アーキテクチャにおける H5・L5・H6・L6 の優劣
- 人手の独立採点者2名＋第三裁定者による L5・L6 記述の精査、同一バッチ形状での T24 再検証、実トークン数を厳密一致させた T25 比較、等バイト数・等計算量範囲が重複する条件での L6 比較
- 独立評価者2名による概念カード `C-001` の検討、道路表示順に不変な送信表現、経路変更可能性など既存3ビットで予測できない課題（[discovery.md](../protocol/discovery.md)）での新規概念検証
- G2〜G5 の公式ゲート判定（G1 達成後に新規事前登録・未使用評価群での再実施が開始条件）、および G6 の実参加者試験（G5 達成・所属先手続き確認・同意取得が開始条件）
- 配布元リポジトリのテスト対象外となる変更禁止ファイルは全工程を通じて無改変である
