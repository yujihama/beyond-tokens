# 画像を見たモデルから、言葉にしなかった特徴が伝わるか検証する

研究者は画像を理解する言語モデル（VLM）を2つの役割に分けます。Aだけに画像を見せ、送信後にBに質問を示します。Bが色調や質感、構図をどこまで答えられるか、日本語の説明、視覚特徴、言語モデルの内部状態で比較します。

| 実施単位 | 検証すること |
| --- | --- |
| PR #4・⑤ 一方向（V5） | Google ColabでQwen3.8-27BとGemma 4-12Bを個別に検証します。画像を直接見た場合と正しい数値表を読んだ場合の正答率を確かめてから、日本語と内部状態を比較します。 |
| PR #5・⑥ 双方向（V6） | V5で信号の内容が回答に役立ったモデルと課題に限り、Bの返信に応じてAが画像を見直す効果を測ります。別の場面でも再現した特徴を調べ、条件を満たせば概念カードを作り、入力トークンとして試します。 |

[実証計画の16節と28節](docs/plan.md)と[ロードマップ](protocol/roadmap.json)の `V5-06`〜`V5-10` に、Colabでの再検証を追加しました。開発群で画像の直接入力が75%以上、正しい数値表が90%以上、`none_text` が `0.25±0.10` 以内かつ95%信頼区間下限が0.25以下のモデルと課題の組だけを新しい評価群で検証します。日本語の上限を増やしたときは、実際の文章の長さと、文章から正解を復元できた割合を比べます。`v1` 刺激による `v5c_r1` では両モデルが不採用となりました。`v2` 刺激による `v5c_r2` では `gemma4_12b` の `controlled_768` が開発群の開始条件を満たし（`direct_image=0.818359`、`numeric_table=1.000000`、`none_text=0.250000`）、凍結済み[事前登録票](records/preregistration_V5_colab.md)のもとで `v5_eval` 評価（[実測報告](records/visual_v5_colab_pr4.md)、[集計結果](results/vision/v5_colab/v5c_r2/gemma4_12b/controlled_768/summary.json)）まで実施されましたが、V6 移行資格の条件を満たしませんでした（`eligible_for_v6=false`、`gate_verdict_allowed=false`）。`qwen38_27b` の `v5c_r2` は80GB級GPUを確保できなかったため未評価（`unassessed_gpu_unavailable`、[記録](results/vision/v5_colab/v5c_r2/qwen38_27b/provisioning_status.json)）です。

**前回の試験では通信の効果の判定を保留しました。** RTX 5060 TiでQwen3-VLの2Bと4Bを試したところ、開発群で画像を直接見たときの正答率はそれぞれ32.97%と33.20%でした。どちらも開始条件を満たさなかったため、4Bでの一方向比較は診断結果として残しました。人による印象評価とV6は未実施です。

前回の `V5-01`〜`V5-05` は[検査・実行手順](experiments/vision/README.md)、[事前登録票](records/preregistration_V5.md)、[実測報告](records/visual_v5_pr4.md)、[集計結果](results/vision/v5_study/v5_summary.json)、および[事後診断](results/vision/v5_study/v5_posthoc_diagnostics.json)（`gate_verdict_allowed=false`）を参照してください。Colab用の固定モデル一覧（[models_colab.json](experiments/vision/models_colab.json)）、データ作成器（[colab_dataset.py](experiments/vision/colab_dataset.py)）、マニフェスト・監査記録（[v1](experiments/vision/v5_colab_manifest.json)・[v1監査](results/vision/v5_colab/dataset_audit.json)、[v2](experiments/vision/v5_colab_v2_manifest.json)・[v2監査](results/vision/v5_colab/dataset_audit_v2.json)）、および実行器（[colab_v5.py](experiments/vision/colab_v5.py)）の実行手順は[検査・実行手順](experiments/vision/README.md)に記しています。

## 地図と部品で通信と採点を検査する

| 従来の試験 | 何を変えるか | 何を確かめるか |
|---|---|---|
| ⑤ H5 | 16ベクトルを取り出す層と位置 | 元の質問では区別できない2枚の地図について、追加質問の正答率を比較します。 |
| ⑤ L5 | 自然文の長さ、記載項目、受信モデル | 共通橋の本数を文から復元できるかと、受信モデルがその文を使って正答できるかを分けます。 |
| ⑥ H6 | 合計48ベクトルの一方向通信、双方向通信、事前に作った返信 | 最初の信号に応じて返信を変えたときの改善幅を測ります。 |
| ⑥ L6 | 通信方向、媒体、自然文の合計上限 | 返信で正しい橋を特定できるか、最終送信で正しい部品を特定できるかを調べます。 |

実験担当者はローカルLLMの内部状態を置き換え、⑤で16ベクトルの送信、⑥で3回に分けた計48ベクトルの送受信を試しました。両課題で内部通信の優位性は確認できていません。モデルの重みは同梱していません。参加者による試験は未実施です。

- [内部状態の置換と通信の結果を読む](records/REPORT.md)
- [⑤・⑥で受信モデルを比較した結果を読む](records/model_screening_pr2.md)
- [選択肢・説明文・部品番号の対照実験と独立開発群の再確認結果を読む](records/receiver_controls_pr3.md)

## 計画を確認する

- [実証計画書をMarkdownで読む](docs/plan.md)
- [作業の順序と開始条件を確認する](protocol/roadmap.json)
- [進捗表のHTMLを取得する](Signal_Tracker.html)
- [過去の図表をPDFで読む](docs/Signal_Research_Plan.pdf)（CUDA測定前の版です。Colabでの試験にはMarkdown版を使ってください。）

進捗表をダウンロードし、ブラウザーで開いてください。研究者は作業の完了と判定を別々に記録します。画像試験はV5の10作業とV6の5作業です。Colabでの再検証を追加する前の進捗表から記録を読み込むと、既存の10作業の記録は同じIDに引き継がれ、追加の5作業は未完了で表示されます。以前の判定はColabでの検証結果に含めません。

画像試験の記録はブラウザーの `local.signal-visual` に保存されます。地図と部品の記録に異なる画像試験のデータが含まれている場合は、競合として双方が保持されます。端末間の移行やバックアップには、両試験の記録を含むJSONを使ってください。CSVと従来の達成件数には地図と部品などの80作業と11判定だけが含まれます。

## 従来の検査を実行する

1. [開発用の地図と採点処理を検査します。](pilot/README_ja.md) Pythonの標準ライブラリで実行できます。
2. [地図を定型日本語から復元します。](pilot/language_control.md) 送信文の長さをバイト数で揃え、記載項目の違いを比較します。
3. [返信の有無と通信量を変えて検算します。](pilot/duplex_control.md) 実験担当者が決めた送信規則を使います。
4. [小型ネットワークの結果を再計算します。](baseline/README_ja.md) NumPyが必要です。実行すると配布時のCSVが更新されるため、比較用にコピーを残してください。
5. [LLMの内部状態を測ります。](local_llm/README_ja.md) 対応するモデルを用意し、入力1組の置換結果を調べてください。

## 実験の記録を残す

- 実験担当者は[事前登録票](protocol/preregistration.md)に比較条件と判定方法を記入します。
- [通信手順](protocol/communication.md)に沿って、[送信記録](protocol/message_template.jsonl)に各送信を1行ずつ記入します。
- [集計手順](protocol/analysis.md)に従い、同じ親事例で各条件を比較して正答率差の95%信頼区間を求めます。
- 採点結果と根拠は[判定票](protocol/gate_record.md)に、記号の機能と反例は[概念カード](protocol/concept_card.md)に記入します。
- [追加試験](protocol/discovery.md)では、既存の特徴に通信記号を加えると行動の予測精度が上がるか調べます。
- [回答記録](protocol/trial_template.jsonl)と[介入記録](protocol/research_agent.jsonl)の各行は未記入のひな型です。採点用の正解は予測を保存した後に結合します。

## 進捗表を更新する

[作業と判定条件](protocol/roadmap.json)を編集した場合は、リポジトリのルートで次のコマンドを実行します。PythonでHTMLが生成され、Node.jsで記録と復元の処理が検査されます。

```sh
python scripts/build_tracker.py
node tests/test_tracker.js
```
