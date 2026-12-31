# V5 ボトルネック段階比較（PR #5）事前登録票

本票は、未参照の評価群 `v5_eval` の画像および推論結果へアクセスする前に、`v5c_pr5`（PR #5、`controlled_768`、`v3` データ群）の実行条件、開発群で固定した変換器およびリッジ回帰予測器、10対の比較計画、段階別低下の診断指標、除外・判定保留条件を固定する記録である。`results/vision/v5_colab/v5c_pr5/` 配下の集計出力には本票の SHA-256 が保存され、全出力で `gate_verdict_allowed=false` が維持される。

## 検証する仮説と対象範囲を決める

- 試験ID・段階: `v5c_pr5`（`experiments/vision/colab_v5.py --stage bottleneck-compare`、スキーマ `colab_v5_bottleneck_v1`）
- 参照文書: [plan.md](../docs/plan.md)（16節・17節・18節・28節）、[preregistration_V5_colab.md](preregistration_V5_colab.md)（PR #4 `v5c_r2`）、[dataset_audit_v3.json](../results/vision/v5_colab/dataset_audit_v3.json)（SHA-256 `2f309735b868c51ee33d2d8dfd90f45a9f02a9fa1e7394ca3c50a6514f10c4d3`）
- 検証仮説: `gemma4_12b` の凍結した第12層出力（`decoder_layer12_4x4`、16ベクトル）から線形回帰（リッジ回帰、`ridge_alpha=1.0`）で4領域×4属性の値を予測できるにもかかわらず、連続ベクトルをそのまま受信側 B のスロットへ線形変換して渡す条件（`decoder_layer12_4x4_linear`）が機会水準（`0.25`）付近にとどまる場合、同じ第12層予測値を数値表テキストとして受信側 B へ渡す条件（`layer12_predicted_table_to_b`）と正しい数値表（`oracle_numeric_table_to_b`）を併記比較することで、低下要因が表現の欠損ではなく連続スロット注入と受信側読み出しの経路にあるかを切り分けられる。
- 競合する説明: 第12層リッジ回帰予測自体の誤り、6桁丸め（`ja_6dec_half_even_signed`）による首位反転や同点発生、受信側 B の数値表読み取り失敗（`oracle_numeric_table_to_b < 1.0`）、線形変換器（`train` 128親・5エポック）の学習不足や有効記号確率の崩壊（`full_vocab_top1_is_valid_rate`・`mean_full_vocab_valid_mass` の低下）、視覚エンコーダー出力（`vision_input_4x4_linear`）での同様の挙動、および `batch_size` 差に伴う BF16 還元差。
- 実測済み範囲: 事前分割重複除外済みデータ群 `v5_07_wikimedia_cc0_pd_colab_v3`（`416` 親）の構築と CPU 前処理照合、`v5c_pr5` `gemma4_12b` の `V5-06` 事前検査、`V5-08` 開始検査（`dev` 4課題）、`train`/`dev` の内部状態抽出・日本語生成（`gen_batch_size=4`）、および `bottleneck-compare --split dev` の実行。
- 未実施の範囲: `v5_eval` 画像の再構築・内部状態抽出・日本語生成・評価（Stage D）、`qwen38_27b` に対する同一比較、双方向通信 V6、人手5名以上の印象評価（`未評価`）。
- 判断できない範囲: `controlled_768`（`v2` 加工刺激）の結果から、無加工自然写真（`natural_768`、`dev` で不採用）や別モデル・別層・別変換器（MLP や LoRA 等）・別解像度・一般の自然言語全体へ直接拡張できない。線形変換器 `decoder_layer12_4x4_linear` が機会水準付近にとどまっても、第12層内部状態に情報が存在しないこと、または非線形変換器でも伝達できないことは判断できない。

## 再現に必要な条件とハッシュを固定する

- 実行環境（Stage A/B 実測）: Linux `6.6.159+`、Python `3.13.18`、PyTorch `2.14.1+cu130`（CUDA `13.0`）、Transformers `5.27.1`、NumPy `2.4.6`、Pillow `13.0.0`、`zlib 1.3`（Windows ローカル作成環境は `zlib 1.3.1`）、NVIDIA A100-SXM4-40GB（総 VRAM `42,405,855,232` B、85%上限 `36,044,976,947` B、`bf16_native_supported=true`、空きディスクは Stage A 開始時 `228,245,196,800` B）
- 使用モデル（本体凍結・BF16 非量子化）: `google/gemma-4-12B-it`（`gemma4_12b`、revision `43c9d014b231474fa7212dbb48a762566c2b255d`、`Gemma4UnifiedForConditionalGeneration`、`bf16_weight_bytes=23,919,549,408`、48層、幅 `3,840`、抽出層 `[12, 24, 36, 48]`、指示文末尾4トークン `[237051, 87173, 49391, 236924]`、回答記号 `A/B/C/D`=`[236776, 236799, 236780, 236796]`）
- `gemma4_12b` 配布全7ファイルの SHA-256（[models_colab.json](../experiments/vision/models_colab.json) と全件一致を確認済み）:
  - `chat_template.jinja`: `ae53464bf3be25802b3a5b37def7fd89667067d7577049b3b2d74c4d8de4c6d4`
  - `config.json`: `478c46e8d2c52d5c2d85bf67e3b3e8c90e7c9d91086cee27e3c267907e936bd9`
  - `generation_config.json`: `a8349d9bd64cc5841297fcb5002f0fdc4749c473c8f1b10ea337f9ce4ee7014e`
  - `model.safetensors`: `5a84cb313260ac447237b890387116dfa8682e49a6b44bc585ae8353abbff18d`
  - `processor_config.json`: `6b938e76555b3e9946890770e1abcd442a4718f34041a58e8139dc8ad34545c9`
  - `tokenizer.json`: `9788bdb6a021b3170357cd3587b5d622b1177561ad3c5bf43d73728fd71aeacb`
  - `tokenizer_config.json`: `a62f4e85a47c0c136edaaa3a4f591fd6783717299a9def47e5ad03a49f6a5eb9`
- 固定データ群・Stage A/B 成果物・凍結キャッシュの SHA-256:
  - `manifest_sha256`（[v5_colab_v3_manifest.json](../experiments/vision/v5_colab_v3_manifest.json)）: `2abc5bc25142729623e4f2247abfc969a00eea3af69a05624912e37551caed0e`
  - `preflight_768.json`（[preflight_768.json](../results/vision/v5_colab/v5c_pr5/gemma4_12b/preflight_768.json)）: `5ad3e3698e1d42d62a64ebe414fd1a75d3acfc4d7583d97a5e9416d037e6f1d5`（`peak_reserved_bytes=32,440,844,288` B）
  - `dev_start_check.json`（[dev_start_check.json](../results/vision/v5_colab/v5c_pr5/gemma4_12b/dev_start_check.json)）: `6620fceac104daed50398ee8bade718079f977340c3766588375baea3ada716f`
  - `extract_summary_train_dev.json`（[extract_summary_train_dev.json](../results/vision/v5_colab/v5c_pr5/gemma4_12b/controlled_768/extract_summary_train_dev.json)）: `4a44ecbb2df12070113a03b482864920546fe033c303e50b0f827fc278ea961a`
  - `dev_bottleneck_selection.json`（[dev_bottleneck_selection.json](../results/vision/v5_colab/v5c_pr5/gemma4_12b/controlled_768/dev_bottleneck_selection.json)）: `6a57b7d1d425130fe914d1739d969702bebec65ef7d7fdc2bbbec1f10d47ab19`
  - 凍結線形変換器 `adapters_bottleneck_gemma4_12b_controlled_768.pt`（git 管理外、`118,061,281` B）: `16711a128ff6a297732861bcf8910f5a4434d1c12a057652d94242182b458a88`
  - 凍結リッジ回帰予測器 `ridge_probe_gemma4_12b_controlled_768.pt`（git 管理外、`63,922,211` B）: `e4838b03f700bddfe147b69def8bc8dc741bd2388ac5eb1c197df59cb36fa21e`
- `v3` 復号 RGB `uint8` マークル SHA-256（`dev` 全4課題は Colab 再構築時に完全一致を確認済み。`v5_eval` 分はハッシュ値のみを固定し、画像は未取得・未閲覧）:
  - `dev` `natural_768`（`128` 枚）: `3a9dbdece048b212138d1a41bc4778fa1313d13ed25517003292b6ffe7bea7c8`
  - `dev` `controlled_768`（`128` 枚）: `f6f736c34f9032b837e0c07037a316d832ef56058abb780a2994471393837588`
  - `dev` `natural_448`（`128` 枚）: `a9585bc16f8f83c96e4bd37e69651b0e2356cec15b1eabaf1cb2b9c2e97112c6`
  - `dev` `controlled_448`（`128` 枚）: `4a9adbe3b403725f59a5c8f9835a441a43b5816697def4d2b14a32cd63b7422d`
  - `v5_eval` `controlled_768`（`128` 枚）: `928173bbcb4f46dd1a8fc8157d87a5f0139a55a8b5992c42fe017471e3b2d7bc`
- 実行上の差異開示:
  - Windows と Colab Linux の `zlib` 差（`1.3.1` 対 `1.3`）により可逆 PNG の圧縮バイト列 SHA-256（`png_sha256`）は異なったが、全画像の復号 RGB `uint8` 画素（`rgb_sha256`）および `dev` マークル SHA-256 は完全一致した。Stage A/B は `experiments/vision/colab_v5.py`（SHA-256 `6e0d1800a0428bea696c981d1a7627295e80e364a7c586bea644c084e1a8fcbd`）を無変更のままメモリ上で `_load_png_verified` を復号 RGB 照合へ差し替えて実行した。Stage D では、同等のネイティブ `rgb_sha256` 検証を組み込んだ `experiments/vision/colab_v5.py`（SHA-256 `6b9e414fbd27c7da6347facbff7a14903b6139c106c9e428f660603c636cfac5`）を Colab へ再同期し、ラッパーなしで直接 `python -m experiments.vision.colab_v5` を実行する。
  - `bottleneck-compare --split dev` の初回実行は、`bn_slot_decoder_layer12_4x4.pt` 保存（`step_peak_reserved_bytes=32,335,986,688` B）後、同一プロセス内の連続学習で `bn_slot_vision_input_4x4` の予約 VRAM が断片化により `36,362,518,528` B（85%上限 `36,044,976,947` B を `317,541,581` B 超過）に達して自動停止した。`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` を指定した新規プロセスで保存済みチェックポイントを再利用して続行し、全条件完了時の `peak_reserved_bytes` は `32,335,986,688` B（総 VRAM の `76.25%`）に収まった。Stage D でも同一の `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`、`gen_batch_size=4`、`eval_batch_size=4` を用いる。
  - `extract_and_generate_train_dev` は `peak_extract_reserved_bytes=24,320,671,744` B、`peak_generate_reserved_bytes=26,797,408,256` B、`actual_gen_batch_sizes={"4": 256}` で完了した。
  - Stage A の `dev_start_check.json` における `gen8192` ストレステストは `776` トークン生成、`gen8192_peak_reserved_bytes=24,660,410,368` B であった。

## 開始検査と開発群の実測値を記録する

`v5c_pr5` の `gemma4_12b` `V5-08` 開始検査（`dev` 各128親・512問、`table_format_version=ja_6dec_v2`）で、`controlled_768` のみが採用基準（`direct_image >= 0.75`、`numeric_table >= 0.90`、`abs(none_text - 0.25) <= 0.10`、`none_text` 95%信頼区間下限 `<= 0.25`）を満たした。

| 課題（`v3` `dev`） | `direct_image` | `numeric_table` | `none_text`（95%CI） | 属性別 `direct_image` (`red`/`bri`/`con`/`det`) | 難易度別 `direct_image` (`t1`/`t2`/`t3`) | 採用 |
| --- | ---: | ---: | --- | --- | --- | --- |
| `natural_768` | `0.416992` | `0.992188` | `0.242188` (`[0.207031, 0.277344]`) | `0.390625`/`0.460938`/`0.355469`/`0.460938` | `0.389205`/`0.448864`/`0.412500` | `false` |
| `controlled_768` | `0.804688` | `1.000000` | `0.250000` (`[0.218750, 0.281250]`) | `0.976562`/`0.570312`/`0.921875`/`0.750000` | `0.715909`/`0.829545`/`0.875000` | `true` |
| `natural_448`（診断） | `0.417969` | `0.994141` | `0.251953` (`[0.216797, 0.287109]`) | `0.394531`/`0.437500`/`0.351562`/`0.488281` | `0.389205`/`0.440341`/`0.425000` | `false` |
| `controlled_448`（診断） | `0.744141` | `1.000000` | `0.250000` (`[0.218750, 0.281250]`) | `0.945312`/`0.500000`/`0.960938`/`0.570312` | `0.681818`/`0.767045`/`0.787500` | `false` |

解像度反転（`dev` 512問）は、`natural_768` 対 `natural_448` が `25/512`（`0.048828`、`contrast=8`, `detail=17`）、`controlled_768` 対 `controlled_448` が `0/512` であった。

`bottleneck-compare --split dev`（`controlled_768`、`dev` 128親・512問、`ridge_alpha=1.0`、`dev` 用順列ハッシュ `eaddde7eb85db3a55901878eb40f1301e187f04686f8d0d246684ce87a017cbd`）の実測値は下表のとおりである。

| 条件（`dev` `controlled_768`） | `accuracy` | `strict_valid_accuracy` | `cross_shift_flip_rate` | `full_vocab_top1_is_valid_rate` | `mean_full_vocab_valid_mass` | 属性別正答率 (`red`/`bri`/`con`/`det`) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `layer12_probe_direct_argmax` | `0.943359` | `0.943359` | `0.000000` | `1.000000` | `1.000000` | `0.929688`/`0.867188`/`0.976562`/`1.000000` |
| `layer12_probe_rounded_6dec_argmax` | `0.943359` | `0.943359` | `0.000000` | `1.000000` | `1.000000` | `0.929688`/`0.867188`/`0.976562`/`1.000000` |
| `layer12_predicted_table_to_b` | `0.941406` | `0.941406` | `0.004557` | `1.000000` | `1.000000` | `0.929688`/`0.867188`/`0.968750`/`1.000000` |
| `oracle_numeric_table_to_b` | `1.000000` | `1.000000` | `0.000000` | `1.000000` | `1.000000` | `1.000000`/`1.000000`/`1.000000`/`1.000000` |
| `structured_ja_2048` | `0.859375` | `0.859375` | `0.017578` | `1.000000` | `0.999996` | `0.960938`/`0.781250`/`0.882812`/`0.812500` |
| `decoder_layer12_4x4_linear` | `0.244141` | `0.098633` | `0.897135` | `0.330078` | `0.416616` | `0.238281`/`0.238281`/`0.250000`/`0.250000` |
| `decoder_layer12_4x4_swapped` | `0.244141` | `0.073242` | `0.897135` | `0.330078` | `0.416616` | `0.195312`/`0.285156`/`0.246094`/`0.250000` |
| `layer12_predicted_table_swapped` | `0.234375` | `0.234375` | `0.004557` | `1.000000` | `1.000000` | `0.226562`/`0.226562`/`0.250000`/`0.234375` |
| `none_text` | `0.250000` | `0.000000` | `0.833333` | `0.000000` | `0.001091` | `0.250000`/`0.250000`/`0.250000`/`0.250000` |
| `vision_input_4x4_linear`（補助） | `0.248047` | `0.000000` | `0.714844` | `0.000000` | `0.000708` | `0.242188`/`0.250000`/`0.250000`/`0.250000` |
| `vision_input_4x4_swapped`（補助） | `0.251953` | `0.000000` | `0.714844` | `0.000000` | `0.000708` | `0.257812`/`0.250000`/`0.250000`/`0.250000` |

第12層リッジ回帰予測器の `dev` 回帰指標は、`overall_mae=0.060125`（丸め後 `0.060125`）、`overall_r2=0.863302`（丸め後 `0.863301`）であった。線形変換器（5エポック）の最終最小 `dev_loss` は、`decoder_layer12_4x4_linear` が `2.017093`、`vision_input_4x4_linear` が `1.950890` であった。

## `v5_eval` の評価設計・比較10対・診断指標を固定する

Stage D（`v5_eval`、`controlled_768`、`128` 親・`512` 問）は、本事前登録票と更新済み `colab_v5.py` をコミット・再同期した後にのみ開始する。`v5_eval` の全128親は過去の全800親（初回 V5 `384` 親および `v2` `416` 親）から事前分割で除外され、Commons `other versions` 連結成分・博物館収蔵番号・作品名・シリーズ語幹・隣接 `pageid`（同作者 `<=100`）・SHA-256・知覚類似（`cos <= 0.985` かつ `MAD >= 12.0`）の重複は `0` 件である。

- 固定パラメータ: `derangement_seed=20261231`、`derangement_map_sha256`（`v5_eval`、`128` 親中 `128` 親が異場面）= `dab643d8c2bd3aa39859a7a9fabf4847b716d2fcd6e0fdc3c1488eabf98757b5`、`rounding_rule=ja_6dec_half_even_signed`（符号付き小数6桁・偶数丸め・クリップなし）、`ridge_alpha=1.0`、`gen_batch_size=4`、`eval_batch_size=4`、`bonferroni_m=10`、`draws=50000`、`bootstrap_seed=20261227`
- 主要8条件（`BOTTLENECK_PRIMARY_ARMS`）: `layer12_probe_direct_argmax`、`layer12_predicted_table_to_b`、`oracle_numeric_table_to_b`、`decoder_layer12_4x4_linear`、`structured_ja_2048`、`none_text`、`decoder_layer12_4x4_swapped`、`layer12_predicted_table_swapped`
- 補助3条件（参考記録）: `vision_input_4x4_linear`、`vision_input_4x4_swapped`、`layer12_probe_rounded_6dec_argmax`
- 固定10対の場面層別親事例対応ブートストラップ（`50,000` 回、`seed=20261227`、両側95%CI および両側 `0.05 / 10` Bonferroni CI）:
  1. `probe_direct_minus_slot_linear`: `layer12_probe_direct_argmax - decoder_layer12_4x4_linear`
  2. `pred_table_minus_slot_linear`: `layer12_predicted_table_to_b - decoder_layer12_4x4_linear`
  3. `probe_direct_minus_pred_table`: `layer12_probe_direct_argmax - layer12_predicted_table_to_b`
  4. `oracle_table_minus_pred_table`: `oracle_numeric_table_to_b - layer12_predicted_table_to_b`
  5. `pred_table_minus_none_text`: `layer12_predicted_table_to_b - none_text`
  6. `pred_table_minus_pred_table_swapped`: `layer12_predicted_table_to_b - layer12_predicted_table_swapped`
  7. `pred_table_minus_structured_ja_2048`: `layer12_predicted_table_to_b - structured_ja_2048`
  8. `slot_linear_minus_none_text`: `decoder_layer12_4x4_linear - none_text`
  9. `slot_linear_minus_slot_swapped`: `decoder_layer12_4x4_linear - decoder_layer12_4x4_swapped`
  10. `slot_linear_minus_structured_ja_2048`: `decoder_layer12_4x4_linear - structured_ja_2048`
- 付随診断指標: 6桁丸めによる首位変更問数（`rounding_argmax_changed_questions`）および同点発生数（`rounding_induced_ties`）、`oracle_numeric_table_to_b` の誤答問数・シフト数、受信側 B の回答がプローブ首位と一致する割合（全体・プローブ正解時・不正解時）、一様127他親留去の交換期待値 `(32 - s_i) / 127`、各条件の象限・選択肢記号分布、`ja_winner_recovery_v6` による首位復元分類、および本文・ワイヤー UTF-8 バイト数とトークン ID の全128画像保存（`transmitted_messages_eval.json`）。

## 除外条件と判定保留条件を決める

- Stage D は、`--stage extract-and-generate --splits v5_eval --prereq-mode bottleneck --prereg-path records/preregistration_V5_bottleneck_pr5.md` および `--stage bottleneck-compare --split v5_eval --prereg-path records/preregistration_V5_bottleneck_pr5.md` の順で実行し、`_check_bottleneck_eval_prereqs` による全 SHA-256・パラメータ照合と `v5_eval_rgb_merkle_sha256`（`928173bbcb4f46dd1a8fc8157d87a5f0139a55a8b5992c42fe017471e3b2d7bc`）の一致を確認する。いずれかが不一致となった場合、実行は停止される。
- `results/vision/v5_colab/v5c_pr5/gemma4_12b/controlled_768/summary.json`、`eval_parents.csv`、`message_stats.json`、`transmitted_messages_eval.json` の取得後、ローカル CPU で `colab_v5 --verify` を実行し、純粋 LF・全 SHA-256・置換写像の全単射性・丸め反転数・10対ブートストラップ CI の再計算一致を検証する。不一致が生じた場合、検証は不合格として停止される。
- 全出力で `gate_verdict_allowed=false` が保持され、正式なゲート判定は人間研究者が実施する。
- Bonferroni 補正後信頼区間が `0` をまたぐ比較対については差の方向を未判定とし、`qwen38_27b` が未実施の間はモデル間の一般化を行わない。
