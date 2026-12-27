# G0 判定記録: 内部状態の測定方法を検証する

本記録では、段階 G0（作業 T01〜T04）の検証結果と判定を記す。研究者は [実証計画書](../docs/plan.md) と [事前手順](../protocol/gate_record.md) に基づき、配布済みスクリプトとローカルLLM2種を検証した。

- 段階: G0
- 判定者: foundation
- 検証日: 2026-12-27
- 計画書: `docs/plan.md`（同梱版）
- 実行スクリプト: [run_g0.py](../experiments/g0_g1/run_g0.py)
- 集計結果: [g0_summary.json](../results/G0/g0_summary.json)
- 小型ネットワーク再計算結果: [t01_baseline_verification.json](../results/G0/t01_baseline_verification.json)

## 実行環境とモデル仕様を記録した

研究者はオフライン環境変数（`HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`、`HF_HUB_DISABLE_TELEMETRY=1`、`DO_NOT_TRACK=1`）を設定し、ローカルキャッシュからモデルを読み込んだ。環境情報は自動処理によって以下として取得された。

- OS・Python: Windows-11-10.0.26300-SP0 / Python 3.13.12
- 主要ライブラリ: PyTorch 2.11.0+cu128、Transformers 5.24.1、Safetensors 0.8.0、NumPy 2.5.4、Accelerate 1.16.0
- GPU: NVIDIA GeForce RTX 5060 Ti（VRAM 16310.56 MiB、Compute Capability 12.0、BF16対応）
- `QWEN_05B`: `Qwen2.5-0.5B-Instruct`（リビジョン `7ae557604adf67be50417f59c2c2f167def9a775`、形式 `qwen2`、24層、隠れ次元 896、語彙 151936、`tie_word_embeddings=True`）
- `QWEN_15B`: `Qwen2.5-1.5B-Instruct`（リビジョン `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`、形式 `qwen2`、28層、隠れ次元 1536、語彙 151936、`tie_word_embeddings=True`）

層別の出力検査（T02）は `en-01` および `ja-01` に対して BF16 で実施され、全層で非有限値なしの `[seq_len, hidden]` テンソルとして保存された（[t02_layer_inspection_QWEN_05B.json](../results/G0/t02_layer_inspection_QWEN_05B.json)、[t02_layer_inspection_QWEN_15B.json](../results/G0/t02_layer_inspection_QWEN_15B.json)）。

## T01 の小型ネットワーク25試行を照合した

研究者は `baseline/splits.py` および `baseline/train.py` を一時ディレクトリへ複製して実行し、配布済みの `baseline/runs.csv`、`baseline/splits.csv`、`baseline/layouts.csv` を変更せずに照合した。再計算された3ファイルはいずれもバイト単位で一致し、浮動小数点差の最大値は `0.0` であった。

- `runs.csv`: 25行一致（平均 `raw=82.2917%`、`s8=81.2917%`、`match_s8=89.0833%`、`match_f8=97.0833%`）
- `splits.csv`: 5行一致
- `layouts.csv`: 5行一致
- 所要時間: 11393.49 ms

## T03・T04 の両方向置換と許容誤差を検証した

研究者は [pairs_candidates.jsonl](../local_llm/pairs_candidates.jsonl) の全32組（英語数字16組、日本語記号16組）を、順方向（`base` へ `ref` を注入）および逆方向（候補順を固定したまま `base` と `ref` を交換）の両方で測定した。各モデルで BF16（許容上限 `0.05`）および FP32（許容上限 `0.001`）を実行した。

| モデル・精度 | 入力条件合格 | 順方向 `S_ref > S_base` | 逆方向 `S_swapped < S_orig` | 対照合格数 | 最大誤差（同一値／共通接頭／最終非末尾／最終末尾） | 最大VRAM (MiB) | 処理時間 (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `QWEN_05B` / BF16 | 32 / 32 | 28 / 32（英16・日12） | 28 / 32 | 64 / 64 | 0.0 / 0.0 / 0.0 / 0.0 | 961.33 | 75125.61 |
| `QWEN_05B` / FP32 | 32 / 32 | 28 / 32（英16・日12） | 28 / 32 | 64 / 64 | 0.0 / 0.0 / 0.0 / 0.0 | 1897.99 | 59158.20 |
| `QWEN_15B` / BF16 | 32 / 32 | 26 / 32（英16・日10） | 26 / 32 | 64 / 64 | 0.0 / 0.0 / 0.0 / 0.0 | 2957.59 | 86432.33 |
| `QWEN_15B` / FP32 | 32 / 32 | 26 / 32（英16・日10） | 26 / 32 | 64 / 64 | 0.0 / 0.0 / 0.0 / 0.0 | 5904.55 | 88969.09 |

各組の個別数値は [g0_pairs_QWEN_05B_bfloat16.jsonl](../results/G0/g0_pairs_QWEN_05B_bfloat16.jsonl)、[g0_pairs_QWEN_05B_float32.jsonl](../results/G0/g0_pairs_QWEN_05B_float32.jsonl)、[g0_pairs_QWEN_15B_bfloat16.jsonl](../results/G0/g0_pairs_QWEN_15B_bfloat16.jsonl)、[g0_pairs_QWEN_15B_float32.jsonl](../results/G0/g0_pairs_QWEN_15B_float32.jsonl) に保存された。代表ヒートマップHTMLは `results/G0/heatmaps/` 配下に6件出力された（`QWEN_05B` および `QWEN_15B` の BF16 における `en-01` 順方向、`ja-01` 順方向、`ja-01` 逆方向）。

## 予測と逆方向に動いた組を記録した

英語の16組は両モデルで全組が順方向に `S_ref > S_base` を満たした。一方、日本語記号の組の一部では `S_ref < S_base` が観測されたが、判定基準に従い除外せず全件を保持した。

- `QWEN_05B` BF16 の逆方向組（4組）: `ja-05`（`S_ref - S_base = -6.9375`）、`ja-06`（`-2.5625`）、`ja-13`（`-2.375`）、`ja-14`（`-1.0`）
- `QWEN_15B` BF16 の逆方向組（6組）: `ja-01`（`-1.6875`）、`ja-04`（`-2.625`）、`ja-05`（`-1.875`）、`ja-13`（`-3.0625`）、`ja-14`（`-1.9375`）、`ja-16`（`-0.0625`）

日本語記号プロンプトではチャットテンプレートなしの状態で文字間の事前バイアスまたは反転傾向が作用したという仮説が考えられる。本試験だけでは原因を切り分けられない。

## 判定と適用範囲を記録する

| 指標 | 比較方向・閾値 | 推定値 | 95%信頼区間 | 有効数／予定数 | 判定 |
| --- | --- | --- | --- | --- | --- |
| T01 配布CSV再計算 | 最大絶対差 `<= 1e-12` | `0.0`（バイト一致） | 対象外（決定論的照合） | 25 / 25 試行 | 達成 |
| 入力・候補トークン条件 | 32 / 32 組一致 | `QWEN_05B` 32、`QWEN_15B` 32 | 対象外（全件決定検査） | 32 / 32 組（各モデル） | 達成 |
| 置換対照誤差（BF16） | 全絶対誤差 `<= 0.05` | `0.0` | 対象外（最大値検査） | 64 / 64 方向（各モデル） | 達成 |
| 置換対照誤差（FP32） | 全絶対誤差 `<= 0.001` | `0.0` | 対象外（最大値検査） | 64 / 64 方向（各モデル） | 達成 |
| 順方向 `S_ref > S_base` | `>= 24 / 32` 組 | `QWEN_05B` 28、`QWEN_15B` 26 | 対象外（件数基準） | 32 / 32 組（各モデル） | 達成 |

信頼区間を算出していない理由は、G0の達成条件が全件の決定論的整合性・最大誤差・固定32組の件数閾値として定義されているためである。

- 判定: **達成**
- 事前登録と異なる処理: なし（`local_llm/pairs_candidates.jsonl` の全32組を差し替えなしで実行した）
- 実行失敗数・無効出力数・除外数: 0 / 0 / 0
- 判断できない範囲: G0の合格は単一モデル内の隠れ状態フック抽出および置換の数値整合性を示すにとどまり、モデル間の通信学習や地図課題の伝達可能性を証明しない
- 次に進む段階: G1（作業 T05〜T12）へ進む
