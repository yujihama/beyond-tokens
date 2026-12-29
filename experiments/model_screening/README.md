# ⑤・⑥の再試験に使う受信モデルを選ぶ

[PR #1 の結果](../../records/REPORT.md)では、⑤で地図全体を渡した場合も、⑥で対象の部品を教えた場合も、二択の正答率は約50%でした。ここでは受信側だけを検査します。⑤と⑥のどちらを再試験できるかを課題別に判断します。内部ベクトルの送受信、自然文の生成、公式判定の変更はこの検査に含めません。

## 比較するモデルを決める

| 役割 | モデル | BF16の重みの概算 | 選定理由 |
|---|---|---:|---|
| 基準 | [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) | 2.88 GiB | PR #1のモデルを同じ開発例で再測定する |
| 第一候補 | [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) | 7.49 GiB | 16 GiBのGPUを想定する。思考文を生成しない指示調整版で、回答の先頭を比較できる |
| 追加候補 | [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) | 15.26 GiB | 24 GiB級の環境で、より大きなモデルでも同じ二択を試す |

容量はパラメーター数に2バイトを掛けた概算です。実行時には中間状態などの領域も必要です。3モデルを同時にGPUへ載せる処理はありません。4Bと8Bでは指示調整の条件も異なるため、差の原因をパラメーター数だけに限定できません。

## 開発用の問題を検査する

リポジトリのルートで次のコマンドを実行します。問題の検査にはPythonとNumPyを使います。

```sh
python -m experiments.model_screening --check
python -m unittest discover -s tests -p test_model_screening.py
```

⑤では地図128対、⑥では128事例が新たに生成されます。各親事例に正解ボタンが異なる2問があり、各問を3条件で測定します。合計は1モデルあたり1,536入力です。既存の評価用ファイルは読み込まれません。⑤の評価対の生成数は0、⑥の生成対象は開発用だけです。新しい開発例と過去の評価例で類似の地図構造が現れる可能性は残ります。今回の例を本評価に流用しません。

| 条件 | ⑤ 共通の橋が2本以上あるか | ⑥ 対象の部品が指定集合に含まれるか |
|---|---|---|
| 通信なし（none） | 質問と選択肢 | 受信側の区画から橋への対応表、質問と選択肢 |
| 元の情報をすべて提示（full） | 3区画の全経路を提示 | 送信側の出発区画と橋から部品への対応表も提示 |
| 必要な事実を明示（explicit） | 3区画それぞれの共通橋の本数を提示 | 初回の出発区画と最終の部品番号を提示 |

各条件で同じ質問と選択肢を使います。⑥の2問は互いに補集合です。採点に使う正解ボタンをプロンプトに追加する処理はありません。各モデルのチャットテンプレートに同じユーザー文を渡し、思考モードを無効にします。最後の有効な入力位置から、⑤は0と1、⑥はAとBのロジットを比べます。同点なら先頭のボタンを選びます。自由生成の性能は測定しません。

## GPUで比較する

実測環境は Python 3.13.12、NumPy 2.5.5、PyTorch 2.11.0+cu128（CUDA 12.8）、Transformers 5.27.1、safetensors 0.8.0、accelerate 1.16.0、huggingface_hub 2.8.0、regex 2026.5.9、NVIDIA GeForce RTX 5060 Ti（16,311 MiB、17,102,864,384 bytes、compute capability 12.0）です。Windows のアプリケーション制御ポリシーで `regex==2026.12.31` の `_regex` がブロックされたため、システム環境に導入済みの `regex==2026.5.9` を固定しました。[モデル一覧](models.json)の各 `revision` に対応する公式スナップショットを非量子化のまま手元に用意します。公式スナップショットには `models.json` の照合対象に加え、`generation_config.json`、`merges.txt`、`vocab.json` などの配布ファイルが含まれます。モデル本体は同梱されず、実行時に外部から取得されることもありません。ローカルの保存先を指定し、実行ごとに未使用の出力先を選びます。

```sh
python -m experiments.model_screening --baseline models/Qwen2.5-1.5B-Instruct --qwen4b models/Qwen3-4B-Instruct-2507 --batch-size 4 --out-dir runs/receiver-dev-4b
```

8Bも比較する場合は、次のように指定します。

```sh
python -m experiments.model_screening --baseline models/Qwen2.5-1.5B-Instruct --qwen4b models/Qwen3-4B-Instruct-2507 --qwen8b models/Qwen3-8B --batch-size 4 --out-dir runs/receiver-dev-4b-8b
```

- 重みだけでGPU容量の85%を超える候補がある場合は、最初のモデルの推論前に処理が停止します。実測したPyTorchの最大予約量が85%を超えた場合は、バッチサイズを半分にして全条件を再測定してください。
- 設定、トークナイザー、重みと分割索引のSHA-256がモデルごとに照合されます。照合元は指定版の配布ファイルとHugging Faceが公開する重みのLFSメタデータです。別のチャットテンプレートやアダプターを追加したディレクトリ、未登録の `model.safetensors.index.json`、`*.bin`、サブディレクトリ内の `*.safetensors`、必須ファイル欠損は拒否されます。
- 推論開始前に、チャットテンプレートが非空文字列であること、および全パラメーターと出力層重みがBF16であることが確認されます。
- 全モデルの処理が終わると、各問のロジット、予測、正解、入力長がモデル別のJSONLに保存されます。`summary.json` に問題のハッシュ、モデルの版、テンプレートのハッシュ、`button_ids`、`pad_token_id`、主要ライブラリの版、GPU、最大予約量、採点時間、集計結果が記録されます。途中で失敗した場合は、既存の結果は維持され、部分的な集計は公開されません。

## 分解診断を実行する

再試験候補が残らない場合は、同じ開発用128親事例だけを使って失敗箇所を分解します。既存の評価用ファイルは読み込まれず、公式判定は変更されません。

```sh
python -m experiments.model_screening.diagnostics --baseline models/Qwen2.5-1.5B-Instruct --qwen4b models/Qwen3-4B-Instruct-2507 --batch-size 4 --out runs/diagnostics-dev-4b.json --rows-out runs/diagnostics-dev-4b_rows.jsonl
```

`--rows-out` を省略すると、`--out` と同じディレクトリに `<out_stem>_rows.jsonl` が作成されます。既存の `--out` および `--rows-out`（壊れたシンボリックリンクを含む）は `gpu_lock` の取得前に `FileExistsError` で拒否されます。全15分解アームと元4条件の全語彙ボタン確率質量・2ボタン内積と全語彙射影の不一致件数・`by_yes_button` 2×2内訳・`unique_prompts`・短い greedy 生成（明示的な `GenerationConfig`、`max_new_tokens=16`）が保存されます。

## 対照実験と独立開発群の再確認を実行する

PR #2 の保存記録を再集計する `paired`（`gate_verdict_allowed=false` を標準出力へ出力し、`--out` は持たない）、⑤と⑥の36条件対照実験 `controls`、および別シードの開発群で推論回数を2回にそろえて再確認する `recheck` が追加されました。`controls` と `recheck` は `gate_verdict_allowed=false` で結果を保存し、未使用の `--out` パスを要求します。リポジトリのルートで次を実行してください。

```sh
python -m experiments.model_screening.paired
python -m experiments.model_screening.controls --check
python -m experiments.model_screening.controls --verify results/model_screening/receiver_controls_v1/summary.json
python -m experiments.model_screening.recheck --check
python -m experiments.model_screening.recheck --verify results/model_screening/receiver_recheck_v1/summary.json
```

## 再試験の候補を判断する

以下はモデル選定用に新しく設けた基準です。[元のロードマップ](../../protocol/roadmap.json)の達成条件は変えません。⑤と⑥のそれぞれで、次のすべてを満たす候補を残します。

1. 元の情報をすべて提示した場合と必要な事実を明示した場合の両方で、正答率が75%以上になる。
2. 両条件で通信なしを10ポイント以上上回り、各差の95%信頼区間の下限が0を超える。
3. 元の情報をすべて提示した場合に、基準モデルとの差の95%信頼区間の下限が0を超える。

同じ親事例の2問を平均し、親事例単位の対応を保って層別ブートストラップを10,000回実行します。複数の候補が残った場合は全情報での正答率が高い方を、同率なら4Bを選びます。該当がなければ `candidate_for_retest` は `null` になります。候補選択に使った開発群の区間は探索用です。

- 事実を明示した場合だけ解けたら、⑤の経路照合と⑥の表の参照を個別に検査します。
- 事実を明示しても解けなければ、選択肢の順序、指示文、採点位置、集合への所属判定を確認します。
- 候補が残った課題では、モデルとテンプレートを固定し、G0の置換検査とG1の通信検査を再実施します。⑤・⑥の本試験では、モデルに合わせて層と変換器を設定し、自然文の実トークン数、事実の再現率、最終正答率を分けて記録します。今回の選定結果だけで内部通信の効果は判断できません。

## 実測結果の要約

2026-12-29 の開発群（[summary.json](../../results/model_screening/receiver_dev_v1/summary.json)）では、`Qwen3-8B` は 16 GiB VRAM の 85% 上限により推論前に拒否されました。`Qwen2.5-1.5B-Instruct` と `Qwen3-4B-Instruct-2507` を比較した結果、⑤・⑥ともに `candidate_for_retest` は `null` でした。`batch_size=4` と `1` の比較で少数の予測反転が確認され、`float32` 検証は `baseline` のみで実施されました（`4b` は BF16 のみ測定済みで、`float32` は未測定）。正答率・信頼区間・分解診断の詳細は [PR #2 実測・診断記録](../../records/model_screening_pr2.md) および [Round 1 レビュー対応記録](../../records/reviews/pr2_triage.md) を参照してください。

同日に `batch_size=1` で対照実験（[receiver_controls_v1](../../results/model_screening/receiver_controls_v1/summary.json)）および独立開発群の再確認（[receiver_recheck_v1](../../results/model_screening/receiver_recheck_v1/summary.json)）が追加実施されました。`receiver_recheck_v1` では⑤・⑥・両モデルとも `passes_task_criteria=false` かつ `candidate_for_retest` は `null` でした。なお⑤の `none`（6種類全一致）と `h5_explicit_original`（98種類中、PR #2の `explicit` と90種類・244/256問、対照実験の `h5_explicit_01_original` と94種類・250/256問一致、入替配置 `h5_explicit_swapped` / `h5_explicit_01_swapped` を含めると両方とも98/98種類・256/256問既出）は未見文面での独立な再現性の証拠になりません。`h5_full` は入力文一致 `0/256` 問ですが、地図構造（`d5.unlabeled_incidence_signature`）ではPR #2と `2/256` 問が一致し（対照実験とは `0/256` 問）、`d5.coarse_labeled_signature` 一致 `12` 親事例を除いた `4B` `full` は `144/232`（`62.07%`）で `candidate_for_retest=null` は変わりません。⑥ `H6` では両モデルとも全3条件で2配置統合後の回答が `256/256` 問「はい」（「はい」正解 `128/128`、「いいえ」正解 `0/128`）でした。⑤の選定基準検査例（対象区画無視規則: `202/256` = `78.91%`、差 `+28.91`ポイント・`+25.39〜+32.42`ポイント、実モデルが同規則を使ったとは判断不能、`explicit` 同一本文18組で `4B` `16/18`・`1.5B` `11/18`・同規則 `0/18`、`full` の同一地図・異区画対は `0` 組で未測定）を含む全指標は [PR #3 実測記録](../../records/receiver_controls_pr3.md)、外部レビューおよびオーナーレビュー対応は [PR #3 外部レビュー対応記録](../../records/reviews/pr3_triage.md) を参照してください。`compare_recheck` に `area_contrast_scores` を渡した場合と新規の `recheck.run()` では、`"full"` と `"explicit"` の両方に非空の異区画・逆正解対があり両平均が `min_area_contrast`（既定 `0.5`）以上であることを要求します（`full` が `0` 組のとき、および `full` のみ対象区画無視規則 `202/256`＋`explicit` 実測 `246/256`［`16/18`］の混合検査では `candidate_for_retest=null`、保存済み `receiver_recheck_v1` の再生には `area_contrast_scores=None` を維持）。また `controls.run()` と `recheck.run()` は `gpu_lock` 取得と推論開始の前に全候補モデルの `verify_files` と `model_artifact_sha256` を検証し、公開前に `_validate_model_header` を通します。
