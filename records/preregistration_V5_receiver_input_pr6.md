# V5 受信側Bへの入力方法検証（PR #6）事前登録票

本票は、PR #6（`v5c_pr6`、`controlled_768`、`v3` データ群）の `v5_eval` 実行前に、開発群で固定した予測器・連続スロット変換器・開始条件・8対の比較計画・診断指標・判定保留条件を凍結する記録である。`v5_colab_v3_manifest.json` の `v5_eval`（`128` 親・`512` 問）は PR #5（`v5c_pr5`）で既に観測済みであり、未見の確認用評価群ではない。本試験は同一の16個の予測値に対する受信側Bへの入力経路の差だけを切り分ける目的で `v5_eval` を再利用する。全成果物で `gate_verdict_allowed=false` が維持され、双方向通信 V6 の移行判定は保留を継続する。

## 検証する仮説と対象範囲を決める

- 試験ID・段階・スキーマ: `v5c_pr6`（`experiments/vision/colab_v5.py --stage receiver-input-eval`、スキーマ `colab_v5_receiver_input_v1`、開発選定プロトコル `v5_colab_receiver_input_dev_selection_v1`）
- 参照文書: [plan.md](../docs/plan.md)（16節・17節・18節・28節）、[preregistration_V5_bottleneck_pr5.md](preregistration_V5_bottleneck_pr5.md)（PR #5）、[visual_v5_bottleneck_pr5.md](visual_v5_bottleneck_pr5.md)（PR #5 実測）、[dataset_audit_v3.json](../results/vision/v5_colab/dataset_audit_v3.json)
- 用語定義: アーム名の `pred16_*` は `4属性×4領域` の丸め後6桁予測スカラー値16個を指し、Qwen 第16層信号を表す `layer16_*` とは区別
- 検証仮説: `gemma4_12b` の第12層出力から得た同一の16個の予測スカラー値について、固定数値表テキスト（`pred16_text_to_b`）、自己埋め込み注入（`pred16_self_embeds_to_b`）、線形変換器による連続スロット注入（`pred16_linear_slots_to_b`）、および残差なしの2層 GELU MLP＋スロット単位 RMS 正規化＋学習可能スケールによる連続スロット注入（`pred16_mlp_slots_to_b`）を比較することで、PR #5 で観測された連続スロット経路の低下が「埋め込み注入経路そのものの不具合」「線形変換器の容量・正規化不足」「予測値の欠損」のいずれに整合するかを切り分け
- Step 1 検査の範囲: `evaluate_self_embed_table_equivalence` は、分割テンプレートへ B 自身のトークン埋め込みを注入する経路が分割 `input_ids` の順伝播を再現すること、および未分割テキストとの BPE トークン一致を確認する検査であり、16ベクトル圧縮や連続スロットの表現容量は未検証
- 開発群の楽観バイアス: `dev` 群は変換器の早期停止（`patience=6`）と診断用の最良連続アーム選定にも使用されるため、`dev` 正答率は楽観的に偏る可能性あり（`best_continuous_arm_role=diagnostic_selection_summary_only_both_arms_in_8_comparisons`）
- 実測済み範囲: `v3` `train`/`dev` の `reconstruct-from-manifest` 再構築とマークル照合、`preflight_768`、`dev_start_check`（4課題）、`train`/`dev` の信号抽出（`--signals-only`）、および `receiver-input-eval --split dev`
- 未実施の範囲: PR #6 における `v5_eval` の画像復元・信号抽出・評価（Stage D）、`qwen38_27b`（全64層。`4 * capture_layers_1based[0] == num_hidden_layers` に基づく `layer16` / `decoder_layer16_4x4` 整合および BF16 重み `55,563,006,776` B に対し85%上限を満たす `65,368,243,266` B 以上の GPU VRAM が開始条件）、双方向通信 V6、人手5名以上の印象評価
- 判断できない範囲: `controlled_768`（4属性の単射的な加工刺激）と単一の凍結受信側 B を対象とするため、自然言語一般の表現容量上限、無加工自然写真（`natural_768`、`dev` で不採用）、別モデル・別層、および他タスクへの一般化は判断不可。また PR #5 で観測済みの `v5_eval` を再利用するため、独立な未見データに対する汎化性能も単独では確定不可

## 再現に必要な条件とハッシュを固定する

- 実行環境（Stage A/B 実測）: `Linux-6.6.159+-x86_64-with-glibc2.39`、Python `3.13.18`、PyTorch `2.14.1+cu130`（CUDA `13.0`）、Transformers `5.27.1`、NumPy `2.4.6`、Pillow `13.0.0`、`NVIDIA A100-SXM4-40GB`（総 VRAM `42,405,855,232` B、85%上限 `36,044,976,947` B、`bf16_native_supported=true`、`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`）
- 実行コードコミット: `b575fa368444d1120f515f35ce0c4725fe535c9c`（ブランチ `study/v5-receiver-input-pr6`、`colab_v5.py` SHA-256 `eb7119ab1d63fad36ec3a3414505cee3ac9a0c60749eaeb0da159f3ee88d9c31`、`colab_dataset.py` SHA-256 `d4a5a24c78785b34107033a9ac6a01238b33b08d1d6b63fbd92cccc7a9a1d2d8`）
- 使用モデル（本体凍結・BF16 非量子化）: `google/gemma-4-12B-it`（`gemma4_12b`、revision `43c9d014b231474fa7212dbb48a762566c2b255d`、`Gemma4UnifiedForConditionalGeneration`、`bf16_weight_bytes=23,919,549,408`、48層、幅 `3,840`、抽出層 `[12, 24, 36, 48]`、`scalar_embed_scale=61.96773353931867`、`scaled_emb_rms=1.0316778421401978`、`final_logit_softcapping=30.0`、指示文末尾4トークン `[237051, 87173, 49391, 236924]`、回答記号 `A/B/C/D`=`[236776, 236799, 236780, 236796]`）
- `gemma4_12b` 配布全7ファイルの SHA-256（[models_colab.json](../experiments/vision/models_colab.json) および `preflight_768.json` で全件一致）:
  - `chat_template.jinja`: `ae53464bf3be25802b3a5b37def7fd89667067d7577049b3b2d74c4d8de4c6d4`
  - `config.json`: `478c46e8d2c52d5c2d85bf67e3b3e8c90e7c9d91086cee27e3c267907e936bd9`
  - `generation_config.json`: `a8349d9bd64cc5841297fcb5002f0fdc4749c473c8f1b10ea337f9ce4ee7014e`
  - `model.safetensors`: `5a84cb313260ac447237b890387116dfa8682e49a6b44bc585ae8353abbff18d`
  - `processor_config.json`: `6b938e76555b3e9946890770e1abcd442a4718f34041a58e8139dc8ad34545c9`
  - `tokenizer.json`: `9788bdb6a021b3170357cd3587b5d622b1177561ad3c5bf43d73728fd71aeacb`
  - `tokenizer_config.json`: `a62f4e85a47c0c136edaaa3a4f591fd6783717299a9def47e5ad03a49f6a5eb9`
- 固定データ群・Stage A/B 成果物・凍結キャッシュの SHA-256:
  - `manifest_sha256`（[v5_colab_v3_manifest.json](../experiments/vision/v5_colab_v3_manifest.json)）: `2abc5bc25142729623e4f2247abfc969a00eea3af69a05624912e37551caed0e`
  - `preflight_768.json`（[preflight_768.json](../results/vision/v5_colab/v5c_pr6/gemma4_12b/preflight_768.json)、`5,192` B）: `630bf8b02ef8da20955d8f44e1bd11ef3d955803bb2d81107059edc40cf24720`（`peak_reserved_bytes=32,075,939,840` B）
  - `dev_start_check.json`（[dev_start_check.json](../results/vision/v5_colab/v5c_pr6/gemma4_12b/dev_start_check.json)、`41,905` B）: `d6e345f063d7371862ebfe441f851f66e51e79a633f243e1b7a39e18f6ce592e`（`gen8192_peak_reserved_bytes=24,358,420,480` B、`776` トークン）
  - `extract_summary_train_dev.json`（[extract_summary_train_dev.json](../results/vision/v5_colab/v5c_pr6/gemma4_12b/controlled_768/extract_summary_train_dev.json)、`1,542` B）: `f3bd66c09b9312d26394992afe09e3c56c0069172ce914a2df9eadb858a617f7`（`signals_only=true`、`peak_extract_reserved_bytes=23,997,710,336` B、`peak_generate_reserved_bytes=0`）
  - `dev_receiver_input_selection.json`（[dev_receiver_input_selection.json](../results/vision/v5_colab/v5c_pr6/gemma4_12b/controlled_768/dev_receiver_input_selection.json)、`65,009` B）: `d11502aaa3ef9e01c8caea9736bbe93acc9deca7a096f794ea8eae0f1380a95b`（`peak_reserved_bytes=33,973,862,400` B）
  - 凍結連続スロット変換器 `continuous_mappers_gemma4_12b_controlled_768.pt`（git 管理外、`35,895,799` B）: `9580bda61fb8b92e88426492eb0c831f83a5b6cb2397ff17781f12647af0cb00`
  - 凍結リッジ回帰予測器 `ridge_probe_gemma4_12b_controlled_768.pt`（git 管理外、`63,922,211` B、PR #5 `v5c_pr5` と同一 SHA-256 一致）: `e4838b03f700bddfe147b69def8bc8dc741bd2388ac5eb1c197df59cb36fa21e`
  - `start_check_prompt_sha256`: `d20ff0c63eb47e2d73b8e37c279767cecb4dbc3b07db28cd33304bb4d7efb8a2`
  - `receiver_schedule_sha256`: `008d9b80f05a53026f48443334c69b622e71794614f68afe24463b7c8bf25adc`
  - `train_oof_pred16_sha256`: `ce42d97306a24727aa69652b88cd756a8c5574c2dce71da07b21e72d0491f34a`
- `v3` 復号 RGB `uint8` マークル SHA-256（`dev` 全4課題は `reconstruct-from-manifest --splits train dev` で `768/768` 再構成・完全一致確認済み。`v5_eval` 分は PR #6 Stage D 開始前に未取得・未展開のままハッシュのみを凍結）:
  - `dev` `natural_768`（`128` 枚）: `3a9dbdece048b212138d1a41bc4778fa1313d13ed25517003292b6ffe7bea7c8`
  - `dev` `controlled_768`（`128` 枚）: `f6f736c34f9032b837e0c07037a316d832ef56058abb780a2994471393837588`
  - `dev` `natural_448`（`128` 枚）: `a9585bc16f8f83c96e4bd37e69651b0e2356cec15b1eabaf1cb2b9c2e97112c6`
  - `dev` `controlled_448`（`128` 枚）: `4a9adbe3b403725f59a5c8f9835a441a43b5816697def4d2b14a32cd63b7422d`
  - `v5_eval` `controlled_768`（`128` 枚）: `928173bbcb4f46dd1a8fc8157d87a5f0139a55a8b5992c42fe017471e3b2d7bc`
- 連続スロット変換器の学習ハイパーパラメータ（`linear16`・`mlp16_rms` 共通）: `lr=0.002`、`weight_decay=0.01`、`micro_batch=8`、`eff_batch=32`、`max_epochs=30`、`patience=6`、`mapper_seed=20261230`、`prefix_text="送信者からの説明:\n"`、`suffix_text="\n"`、`logits_via_model_softcapping=true`
- 変換器学習サマリ（`train` 8分割 OOF 予測16値を入力）:
  - `linear16`（`1,044,480` パラメータ）: `epochs_run=30`、`best_epoch=30`、`best_dev_loss=1.607145`、`train_loss_at_best_epoch=0.853562`、`final_train_loss=0.853562`、`slot_scale_stats=null`
  - `mlp16_rms`（`7,927,952` パラメータ）: `epochs_run=22`、`best_epoch=16`、`best_dev_loss=0.374358`、`train_loss_at_best_epoch=0.032104`、`final_train_loss=0.006753`、`slot_scale_stats`（`min=0.926438`、`max=1.111947`、`mean=1.024053`、`std=0.049417`、`init_emb_rms=1.031678`）

全段階の最大予約 VRAM（`33,973,862,400` B）は85%上限（`36,044,976,947` B）を下回った。

## 開始検査と開発群の実測値を記録する

`v5c_pr6` の `gemma4_12b` 開始検査（`dev` 各128親・512問、`table_format_version=ja_6dec_v2`）では、`controlled_768` のみが採用基準を満たした。解像度反転（`dev` 512問）は `natural_768` 対 `natural_448` が `25/512`（`contrast=8`、`detail=17`）、`controlled_768` 対 `controlled_448` が `0/512` であった。

| 課題（`v3` `dev`） | `direct_image` | `numeric_table` | `none_text`（95%CI） | 属性別 `direct_image` (`red`/`bri`/`con`/`det`) | 難易度別 `direct_image` (`t1`/`t2`/`t3`) | 採用 |
| --- | ---: | ---: | --- | --- | --- | --- |
| `natural_768` | `0.416992` | `0.992188` | `0.242188` (`[0.207031, 0.277344]`) | `0.390625`/`0.460938`/`0.355469`/`0.460938` | `0.389205`/`0.448864`/`0.412500` | `false` |
| `controlled_768` | `0.804688` | `1.000000` | `0.250000` (`[0.218750, 0.281250]`) | `0.976562`/`0.570312`/`0.921875`/`0.750000` | `0.715909`/`0.829545`/`0.875000` | `true` |
| `natural_448`（診断） | `0.417969` | `0.994141` | `0.251953` (`[0.216797, 0.287109]`) | `0.394531`/`0.437500`/`0.351562`/`0.488281` | `0.389205`/`0.440341`/`0.425000` | `false` |
| `controlled_448`（診断） | `0.744141` | `1.000000` | `0.250000` (`[0.218750, 0.281250]`) | `0.945312`/`0.500000`/`0.960938`/`0.570312` | `0.681818`/`0.767045`/`0.787500` | `false` |

第12層リッジ回帰予測器の `dev` 指標は生値で `MAE=0.060125`・`R^2=0.863302`・`accuracy=0.943359`（丸め後 `MAE=0.060125`・`R^2=0.863301`・`accuracy=0.943359`）であり、PR #5 と一致した。`train` 8分割親事例分離 OOF 指標は生値で `MAE=0.068078`・`R^2=0.824969`・`accuracy=0.917969`（丸め後 `MAE=0.068078`・`R^2=0.824969`・`accuracy=0.917969`）であった。

Step 1 の `dev` 自己埋め込み等価検査（`128` 枚・`512` 問・`2,048` シフト）は開始条件（`>= 0.99`）を満たした。BPE トークン完全一致は `2,048/2,048`（`1.0`）、分割 `input_ids` 対自己埋め込みのロジット最大差・平均差はいずれも `0.0`、シフト一致は `2,048/2,048`（`1.0`）、質問一致は `512/512`（`1.0`）、未分割テキスト対自己埋め込みの質問一致は `512/512`（`1.0`）、正答率はいずれの経路も `0.941406` であった。

`receiver-input-eval --split dev`（`controlled_768`、`dev` 用順列ハッシュ `eaddde7eb85db3a55901878eb40f1301e187f04686f8d0d246684ce87a017cbd`）における全10条件の実測値を下表に示す。

| 条件（`dev` `controlled_768`） | `accuracy` | `strict_valid_accuracy` | `cross_shift_flip_rate` | `full_vocab_top1_is_valid_rate` | `mean_full_vocab_valid_mass` | 属性別正答率 (`red`/`bri`/`con`/`det`) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `layer12_probe_direct_argmax` | `0.943359` | `0.943359` | `0.000000` | `1.000000` | `1.000000` | `0.929688`/`0.867188`/`0.976562`/`1.000000` |
| `layer12_probe_rounded_6dec_argmax` | `0.943359` | `0.943359` | `0.000000` | `1.000000` | `1.000000` | `0.929688`/`0.867188`/`0.976562`/`1.000000` |
| `pred16_text_to_b` | `0.941406` | `0.941406` | `0.004557` | `1.000000` | `1.000000` | `0.929688`/`0.867188`/`0.968750`/`1.000000` |
| `pred16_self_embeds_to_b` | `0.941406` | `0.941406` | `0.004557` | `1.000000` | `1.000000` | `0.929688`/`0.867188`/`0.968750`/`1.000000` |
| `pred16_mlp_slots_to_b` | `0.907227` | `0.907227` | `0.082682` | `1.000000` | `0.999932` | `0.949219`/`0.843750`/`0.859375`/`0.976562` |
| `pred16_linear_slots_to_b` | `0.404297` | `0.402344` | `0.671224` | `0.990234` | `0.991711` | `0.460938`/`0.320312`/`0.457031`/`0.378906` |
| `pred16_linear_slots_swapped` | `0.261719` | `0.257812` | `0.671224` | `0.990234` | `0.991711` | `0.234375`/`0.281250`/`0.277344`/`0.253906` |
| `none_text` | `0.250000` | `0.000000` | `0.833333` | `0.000000` | `0.001091` | `0.250000`/`0.250000`/`0.250000`/`0.250000` |
| `pred16_text_swapped` | `0.234375` | `0.234375` | `0.004557` | `1.000000` | `1.000000` | `0.226562`/`0.226562`/`0.250000`/`0.234375` |
| `pred16_mlp_slots_swapped` | `0.234375` | `0.234375` | `0.082682` | `1.000000` | `0.999932` | `0.226562`/`0.218750`/`0.273438`/`0.218750` |

## `v5_eval` の評価設計・比較8対・診断指標を固定する

Stage D（`v5_eval`、`controlled_768`、`128` 親・`512` 問・`2,048` シフト）は、本事前登録票をコミット・プッシュした後にのみ開始する。`v5_eval` の完全攪乱順列は全 `128` 親で不動点 `0`・異場面 `128/128` である。

- 固定パラメータ: `ridge_alpha=1.0`、`eval_batch_size=4`、`derangement_seed=20261231`、`derangement_map_sha256=dab643d8c2bd3aa39859a7a9fabf4847b716d2fcd6e0fdc3c1488eabf98757b5`、`rounding_rule=ja_6dec_half_even_signed`、`bonferroni_m=8`、`draws=50000`、`bootstrap_seed=20261227`
- 診断用の選定要約（8件の対応比較は両連続アームを保持）: `best_continuous_arm=pred16_mlp_slots_to_b`、`best_continuous_swapped_arm=pred16_mlp_slots_swapped`、`best_continuous_arm_role=diagnostic_selection_summary_only_both_arms_in_8_comparisons`
- 主要9条件: `layer12_probe_direct_argmax`、`pred16_text_to_b`、`pred16_self_embeds_to_b`、`pred16_linear_slots_to_b`、`pred16_mlp_slots_to_b`、`none_text`、`pred16_text_swapped`、`pred16_linear_slots_swapped`、`pred16_mlp_slots_swapped`
- 補助1条件および Step 1 照合記録: `layer12_probe_rounded_6dec_argmax`、`pred16_split_ids_to_b`（`receiver_input_eval_details.json` 内の Step 1 CPU 再検証用記録）
- 固定8対の場面層別親事例対応ブートストラップ（両側95%CI および両側 `0.05 / 8` = `99.375%` Bonferroni CI）:
  1. `pred16_text_minus_self_embeds`: `pred16_text_to_b - pred16_self_embeds_to_b`
  2. `pred16_text_minus_linear_slots`: `pred16_text_to_b - pred16_linear_slots_to_b`
  3. `pred16_text_minus_mlp_slots`: `pred16_text_to_b - pred16_mlp_slots_to_b`
  4. `pred16_linear_slots_minus_none_text`: `pred16_linear_slots_to_b - none_text`
  5. `pred16_linear_slots_minus_swapped`: `pred16_linear_slots_to_b - pred16_linear_slots_swapped`
  6. `pred16_mlp_slots_minus_none_text`: `pred16_mlp_slots_to_b - none_text`
  7. `pred16_mlp_slots_minus_swapped`: `pred16_mlp_slots_to_b - pred16_mlp_slots_swapped`
  8. `pred16_text_minus_text_swapped`: `pred16_text_to_b - pred16_text_swapped`
- 付随診断指標: `step1_self_embed_equivalence_eval`（`receiver_input_eval_details.json` から `pred16_split_ids_to_b`・`pred16_self_embeds_to_b`・`pred16_text_to_b` の一致数を CPU 再計算）、各条件の全体・属性別の象限・選択肢記号分布（`quadrant_and_letter_distributions`）、厳密均衡下の全127他親留去交換期待値（`loo_donor_expectation`）、受信側B回答条件ごとの `shift_logits`・`shift_letter_winners`・`avg_logit_winners`、および参考診断としての事後24順列最適割当（`posthoc_not_receiver_b_score=true`）

## 除外条件と判定保留条件を決める

- Stage D は、`reconstruct-from-manifest --splits v5_eval`、`extract-and-generate --signals-only --splits v5_eval --prereq-mode receiver-input --prereg-path records/preregistration_V5_receiver_input_pr6.md`、および `receiver-input-eval --split v5_eval --prereg-path records/preregistration_V5_receiver_input_pr6.md` の順で実行される。`_check_receiver_input_eval_prereqs` により、本票の SHA-256、全凍結キャッシュの SHA-256、`eval_batch_size`・`ridge_alpha`・`derangement_seed`・`bonferroni_m` の一意宣言、`extract_summary_v5_eval.json["prereg_sha256"]`、および `dev` Step 1 開始条件が不一致の場合、実行は停止される。
- 評価出力（`summary.json`、`eval_parents.csv`、`receiver_input_eval_details.json`、`extract_summary_v5_eval.json`）の取得後、ローカル CPU で `colab_v5 --verify`（`verify_receiver_input_summary`）が実行され、純粋 LF、全 SHA-256、`shift_logits` からの全シフト勝者・`avg_logit_winners`・`shift_letter_winners`・得点再計算、Step 1 一致数再計算、置換写像の全単射性、および8対ブートストラップ CI の一致が検証される。不一致が生じた場合、検証は不合格として停止される。
- 全出力で `gate_verdict_allowed=false` が保持され、正式なゲート判定は人間研究者が実施する。
- Bonferroni 補正後信頼区間が `0` をまたぐ比較対については差の方向を未判定とし、`qwen38_27b` が未実施の間はモデル間の一般化を行わない。
