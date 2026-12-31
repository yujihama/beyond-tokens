# V5 Colab 再検証 事前登録票

本票は、評価群 `v5_eval` の画像および推論結果を参照する前に、Google Colab での V5 再検証（`v5c_r2`、`V5-09`・`V5-10`）の実行条件、開発群での固定選択、比較方法、判定保留条件、参照履歴を固定する記録である。`results/vision/v5_colab/v5c_r2/` 配下の集計 JSON には本ファイルの SHA-256 を保存し、全出力で `gate_verdict_allowed=false` を維持する。

## 検証する仮説と対象範囲を決める

- 試験ID・段階: `v5c_r2`（`docs/plan.md` 16節・28節に基づく `V5-09` 一方向通信評価および `V5-10` 長さ・項目・量子化比較）
- 参照文書: [plan.md](../docs/plan.md)（16節・17節・18節・28節）、[preregistration_V5.md](preregistration_V5.md)（初回ローカル V5、SHA-256 `4f637a4c4362420a94996bb898a13543ae4c512639a89a8b31887616baa9658e`）
- 検証仮説: 質問を知らずに `controlled_768`（`v2`）画像を見た送信側 A から取得した最良デコーダー内部状態16ベクトル（`decoder_1layer_4x4_linear`）を受信側 B へ1回だけ渡すとき、通信なし（`none_text`）および別親事例の信号への交換（`decoder_1layer_4x4_swapped`）をそれぞれ10ポイント以上上回り、かつ補正後信頼区間の下限が0を超える。さらに副次比較として、開発群で選択した日本語条件（`structured_ja_2048`）を5ポイント以上上回り、補正後信頼区間の下限が0を超える。
- 競合する説明: `v2` 加工刺激における局所差の視認しやすさに伴う視覚エンコーダー／射影入力だけの寄与（`vision_input_4x4_linear` で同程度となる場合）、線形変換器の適合不足、日本語生成の書式・停止長・数値欠損、質問非参照の偏り、および `batch_size` 差に伴う BF16 数値差。
- 実測済み範囲: `v5c_r1`（`v1` 刺激）の Stage A 事前検査・開始検査、`v2` 刺激データ群の構築と CPU 前処理照合、`v5c_r2` `gemma4_12b` の `V5-06` 事前検査・`V5-08` 開始検査・`train`/`dev` 抽出および変換器学習。
- 本登録時点で未実施の範囲: `v5_eval` に対する推論と集計（Stage D）、双方向通信 V6、人手5名以上による印象評価（`未評価`）、および `concept_card` の特徴再利用判定。
- 判断できない範囲: `controlled_768`（`v2` 加工刺激）での結果を無加工の自然写真（`natural_768`）全体や別モデル・別解像度・一般の自然言語全体へ直接拡張できない。言語モデル入力前の画像特徴（`vision_input_4x4_linear`）と同程度の成績にとどまる場合、デコーダーでの処理による効果とは判断しない。

## `v5c_r1` から `v2` 刺激改訂までの経緯を記録する

`v5c_r1` では、新データ群 `v5_07_wikimedia_cc0_pd_colab_v1`（`experiments/vision/v5_colab_manifest.json`、SHA-256 `7362b23e521dd6818072a49b26ff1955f5a70b5b3f9e06d0124e9ec7bf905e91`）の `dev`（128親）で `V5-08` 開始検査を実施したところ、両モデルとも `direct_image >= 0.75` を満たさず、主課題への採用は0件となった。

| モデル（`v5c_r1`、`v1` 刺激） | 課題 | `direct_image` | `numeric_table` | `none_text` (95%CI) | 属性別 `direct_image` (`red`/`bri`/`con`/`det`) | 難易度別 `direct_image` (`t1`/`t2`/`t3`) | 採用 |
| --- | --- | ---: | ---: | --- | --- | --- | --- |
| `gemma4_12b` | `natural_768` | `0.435547` | `0.992188` | `0.242188` (`[0.207031, 0.277344]`) | `0.410156`/`0.500000`/`0.367188`/`0.464844` | `0.485795`/`0.409091`/`0.409375` | `false` |
| `gemma4_12b` | `controlled_768` | `0.472656` | `1.000000` | `0.250000` (`[0.218750, 0.281250]`) | `0.679688`/`0.351562`/`0.609375`/`0.250000` | `0.323864`/`0.505682`/`0.600000` | `false` |
| `qwen38_27b` | `natural_768` | `0.470703` | `0.992188` | `0.273438` (`[0.238281, 0.308594]`) | `0.460938`/`0.542969`/`0.367188`/`0.511719` | `0.448864`/`0.477273`/`0.487500` | `false` |
| `qwen38_27b` | `controlled_768` | `0.461914` | `1.000000` | `0.250000` (`[0.210938, 0.289062]`) | `0.656250`/`0.335938`/`0.636719`/`0.218750` | `0.315341`/`0.502841`/`0.578125` | `false` |

研究者は `docs/plan.md` 16節4項に基づき、`v5_eval` を一切参照せず、`v5c_r1` の `dev` 実測失敗（`detail` が `gemma4_12b` で `0.250000`、`qwen38_27b` で `0.218750`、`brightness` がそれぞれ `0.351562` と `0.335938`）のみを根拠として `controlled_768` 刺激を `v2`（`v5_07_wikimedia_cc0_pd_colab_v2`）へ改訂した。

- 親事例・分割・ラテン方格割当: `v1` の同一416 CC0 親事例（`smoke=32`、`train=128`、`dev=128`、`v5_eval=128`）および同一の25%均等ラテン方格順列を再利用し、`natural_768`（`416/416`）と `dev natural_448`（`128/128`）は `v1` と PNG バイト完全一致を維持
- 窓関数: `_soft_window(..., power=0.35)`（`v1`）から `power=0.15`（`v2`、`win_mean ≈ 0.80`）へ変更
- `detail` 搬送波: 1画素市松（`v1`）から多重スケール市松 `0.25 * 1px + 0.45 * 2px + 0.30 * 4px`（`v2`）へ変更し、競合象限のガウスぼかし半径を `tier1_subtle=5.0`、`tier2_moderate/tier3_clear=6.5` へ強化（収束用フォールバック上限: `det_amp_cap=150.0`、`con_wave_cap=480.0`、`con_damp_cap=0.99`、`red_s_cap=260.0`、`bri_d_cap=240.0`、`max_iters=120`）
- 難易度帯（`top1_minus_top2`）: `tier1_subtle` を赤み・明るさ・明暗差 `[0.14, 0.20]` / 濃淡 `[0.055, 0.085]`、`tier2_moderate` を `[0.21, 0.29]` / `[0.090, 0.135]`、`tier3_clear` を `[0.30, 0.42]` / `[0.140, 0.210]` へ拡大
- 監査結果（[dataset_audit_v2.json](../results/vision/v5_colab/dataset_audit_v2.json)）: `416/416` 収束（失敗 `0`）、初回 V5（384親/576画像）および分割間の重複 `0`、全分割・全難易度帯で各属性の正解象限が厳密に25%均等（分離対 `6/6`、`question_only_prior=0.25`、`best_question_blind=0.25`、`single_feature_shortcut_pair=0.0`）、CPU 前処理再構成（`Qwen/Qwen3.8-27B` および `google/gemma-4-12B-it`）で `natural_768`・`controlled_768` とも `416/416` 完全一致（`joint_comparable=416/416`）、`dev controlled_448` は `128/128` 比較可能かつ `448` 対 `768` 反転 `0/128`（`v1` の `61/128` から低下）

## 再現に必要な条件と採用結果を固定する

- 実行環境（`v5c_r2` `gemma4_12b` 実測）: Linux `6.6.159+`、Python `3.13.18`、PyTorch `2.14.1+cu130`（CUDA `13.0`）、Transformers `5.27.1`、NumPy `2.4.6`、Pillow `13.0.0`、NVIDIA A100-SXM4-40GB（総 VRAM `42,405,855,232` B、85%上限 `36,044,976,947` B、BF16）
- コード基準コミット: `00145d170d3af293eab0be2111f382eb5edae12b`（[colab_v5.py](../experiments/vision/colab_v5.py)、[models_colab.json](../experiments/vision/models_colab.json)、[colab_dataset.py](../experiments/vision/colab_dataset.py)）
- 採用モデル（本体凍結・BF16 非量子化）: `google/gemma-4-12B-it`（`gemma4_12b`、revision `43c9d014b231474fa7212dbb48a762566c2b255d`、`Gemma4UnifiedForConditionalGeneration`、`bf16_weight_bytes=23,919,549,408`、48層、幅 `3,840`、抽出層 `[12, 24, 36, 48]`、`scalar_embed_scale=61.96773353931867`、`final_logit_softcapping=30.0`、`768×768` 有効 `256` / パディング `24`、指示文末尾4トークン `[237051, 87173, 49391, 236924]`、回答記号 `A/B/C/D`=`[236776, 236799, 236780, 236796]`）
- `gemma4_12b` 配布全7ファイルの SHA-256（[models_colab.json](../experiments/vision/models_colab.json) と一致）:
  - `chat_template.jinja`: `ae53464bf3be25802b3a5b37def7fd89667067d7577049b3b2d74c4d8de4c6d4`
  - `config.json`: `478c46e8d2c52d5c2d85bf67e3b3e8c90e7c9d91086cee27e3c267907e936bd9`
  - `generation_config.json`: `a8349d9bd64cc5841297fcb5002f0fdc4749c473c8f1b10ea337f9ce4ee7014e`
  - `model.safetensors`: `5a84cb313260ac447237b890387116dfa8682e49a6b44bc585ae8353abbff18d`
  - `processor_config.json`: `6b938e76555b3e9946890770e1abcd442a4718f34041a58e8139dc8ad34545c9`
  - `tokenizer.json`: `9788bdb6a021b3170357cd3587b5d622b1177561ad3c5bf43d73728fd71aeacb`
  - `tokenizer_config.json`: `a62f4e85a47c0c136edaaa3a4f591fd6783717299a9def47e5ad03a49f6a5eb9`
- 成果物とハッシュ:
  - [v5_colab_v2_manifest.json](../experiments/vision/v5_colab_v2_manifest.json): `351572ad846e4e5078888c8348163774971aa3f73a54679bb4925120c3b38c30`
  - [dataset_audit_v2.json](../results/vision/v5_colab/dataset_audit_v2.json): `f61d1fcfba07c485f1861c5b1e4a8b4656e2e507452af248d22f9b1c6941583b`
  - [preflight_768.json](../results/vision/v5_colab/v5c_r1/gemma4_12b/preflight_768.json): `b91ce28c6071662b804efefcab358c55ce2361ea3d8b13949c914b3715831277`（`V5-06` 通過、最大予約VRAM `32,440,844,288` B）
  - [dev_start_check.json](../results/vision/v5_colab/v5c_r2/gemma4_12b/dev_start_check.json): `457da390fd8e64908b9229374ada03f812009f50bd7ebf965a70b2e15fb8d600`
  - [vram_probe.json](../results/vision/v5_colab/v5c_r2/gemma4_12b/vram_probe.json): `9de4e5a3940425221a0b1437d9b04eb4d7a53bedbd5c1d49270a81999979982a`（`errors={}`、`gen8192_peak=24,656,216,064` B、`train1_micro1_peak=32,593,936,384` B）
  - `dev_selection.json`: `63be1489a5e653c87f99492412e8593f3fb1984ea5fc27e15020d80fc7520b0f`
  - 凍結変換器 `adapters_gemma4_12b_controlled_768.pt`（git 管理外）: `2e997354f6dcedac985eb63d5dbb82acee8fc3563bf1c5a225f2c6cd87166293`（初回の `eval_batch_size=16` パスで `e88c50061458ebfaa107410ddf3f98f30e8c4cc729e8bae87b734b8b006d9c1b` が保存された後、`eval_batch_size=4` での再読込パスにより同一チェックポイントから再保存された値であり、Stage D では `dev_selection.json` に記録された `2e997354f6dcedac985eb63d5dbb82acee8fc3563bf1c5a225f2c6cd87166293` を拘束値とする）
- `v2` `controlled_768` 復号 RGB `uint8` マークル SHA-256（Colab 再構築時のビット一致照合用。`v5_eval` 分はハッシュ値のみを事前登録し、画像内容の閲覧は行っていない）:
  - `train`（`128` 枚）: `4cb6d4cb68f318d9a27b6ba4f03529e6017b6fbbfedc788e7fc66441e08e11db`
  - `dev`（`128` 枚）: `c0512331cb12f8c84abc487f9913d89ad70d2bcef6cfde222b1ddf6ed9d9b826`
  - `v5_eval`（`128` 枚）: `f295248211c2f0728a21096e52b6b34223399250f5017161c256d6dd551ae3bb`

`v5c_r2` の `gemma4_12b` における `V5-08` 開始検査（`controlled_768`、`dev` 128親・512問、`table_format_version=ja_6dec_v2`）は次の実測値で採用基準（`direct_image >= 0.75`、`numeric_table >= 0.90`、`abs(none_text - 0.25) <= 0.10`、`none_text` 95%信頼区間下限 `<= 0.25`）を満たした。

| 指標 | 実測値 | 備考 |
| --- | ---: | --- |
| `direct_image` | `0.818359` | 属性別: `red=0.933594`, `bri=0.625000`, `con=0.921875`, `det=0.792969`／難易度別: `t1=0.735795`, `t2=0.877841`, `t3=0.843750` |
| `numeric_table` | `1.000000` | 全4属性・全3難易度帯で `1.000000`、`cross_shift_flip_rate=0.0` |
| `none_text` | `0.250000` | 親平均95%信頼区間 `[0.218750, 0.281250]`、`bias_or_leakage_warning=false` |

診断専用の `controlled_448`（`dev` 128親）では `direct_image=0.751953`、`numeric_table=0.998047`、`none_text=0.250000`（95%信頼区間 `[0.218750, 0.281250]`）、`controlled_768` 対 `controlled_448` の正解反転は `0/512` と記録された。

## 開発群での凍結選択とバッチ実行条件を固定する

- 採用組数と多重比較数: `num_adopted_pairs=2`、`bonferroni_m=6`（`M = 3 * num_adopted_pairs`。1ランタイム逐次実行のため、採用済みの `gemma4_12b` と未実施の `qwen38_27b` の2モデル候補に対する保守的なファミリーワイズ予約として固定）
- `best_1layer_key`: `decoder_layer12_4x4`
- `best_decoder_arm`: `decoder_1layer_4x4_linear`
- `best_decoder_swapped_arm`: `decoder_1layer_4x4_swapped`
- `best_ja_arm`: `structured_ja_2048`
- `best_ja_embed_arm`: `structured_ja_256_embed_linear`
- バッチ実行条件: 生成は `gen_batch_size=4`（パディング0の `(attention_mask == 1).all()` を検証し、各行最初の終了記号で切断、`cache=None`・`use_cache=True`・貪欲デコード）。受信側 B 評価は、Stage B（`train_and_eval_dev`）の初回パスで `eval_batch_size=16`（最終 `_check_vram` で `peak_reserved_bytes=36,375,101,440` B > `36,044,976,947` B）となったため、カーネルセッションのみを再起動して保存済みチェックポイントを読み込んだ再評価パスで `eval_batch_size=4`（`peak_reserved_bytes=24,249,368,576` B <= `36,044,976,947` B、`dev_selection.json` と一致）を確定値とした。Stage D（`v5_eval`）も同一の `eval_batch_size=4` とする（4配置循環平均ロジット、同点時は逆数配点、全語彙有効確率和・`strict_valid_*` 併記）。
- `gen_batch_size=1` 対 `gen_batch_size=4` の BF16 数値差開示（`ROW[0]`、`P_c5_dev_indoor_000_c768` 実測）: `bs=8` は `nvidia-smi` 上で約 `34.55 GiB` に達し `33 GB` 閾値を超えたため、`bs=4`（最大予約 `26,728,202,240` B、`37.13 tok/s`）を自動選択した。`bs=1` との比較では `structured_ja_regen_32` が `32/32` 完全一致した一方、他5プロンプトは BF16 バッチ還元差により途中トークンから分岐した（`free_ja`: 初差位置 `58` / 生成長 `279` 対 `266`、`structured_ja`: 初差 `154` / `713` 対 `725`、`free_ja_regen_32`: 初差 `10` / `32` 対 `32`、`free_ja_regen_256`: 初差 `35` / `170` 対 `162`、`structured_ja_regen_256`: 初差 `115` / `256` 対 `256`）。`v5_eval` 全件は同一の `gen_batch_size=4` で生成し、`batch_size` 差を条件間に混入させない。

## `v5_eval` における主比較・副次比較・補助指標を固定する

Stage D（`v5_eval`、`controlled_768`、`128` 親・`512` 問、`joint_comparable=128/128`）は、本事前登録票と `dev_selection.json` および凍結変換器の SHA-256 を確定させた後に開始する。親事例内で4問を平均し、場面（`indoor`/`street`/`nature`）で層別した親事例対応ブートストラップ（`10,000` 回、`seed=20261230`）から95%信頼区間および両側水準 `0.05 / M` の Bonferroni 信頼区間を算出する。

1. **主比較（V6 移行資格の判定対象）**: `decoder_1layer_4x4_linear - none_text >= +0.10` かつ `decoder_1layer_4x4_linear - decoder_1layer_4x4_swapped >= +0.10` を満たし、両方の Bonferroni 補正後信頼区間の下限が `0` を超える。
2. **副次比較（日本語に対する優位性）**: 上記の主比較2条件に加え、`decoder_1layer_4x4_linear - structured_ja_2048 >= +0.05` かつその Bonferroni 補正後信頼区間の下限が `0` を超える。`vision_input_4x4_linear` が同程度であれば、デコーダーでの処理による効果とは判断しない。
3. **参照非依存の日本語首位復元評価**: `STRUCTURED_JA_PROMPT_V2`（赤み `-1〜1`、他3属性 `0〜1`）で生成された本文に対し、B の回答を見ずに4種マイナス記号を正規化して各属性を `unique_winner` / `tied_winner` / `contradictory_winner` / `missing_winner` に排他分類し、`unique_winner_identifiable_rate`、`unique_winner_accuracy`、`conditional_winner_accuracy`、および B の条件付き正答率（首位復元正解時 対 非正解時）を集計する。送信側生成ID数（終了記号の有無別）と受信側本文トークン長を分けて記録する。
4. **線形回帰プローブ**: `train` の内部状態から4領域の特徴量を予測するリッジ回帰を適合し、`v5_eval` での首位予測正答率を補助検査として記録する。回帰が失敗しても内部状態に情報が存在しないとは判断しない。
5. **量子化・上限・参照上限の記録**: `quant_{32,128}_linear`（8 B ヘッダー＋`16×k` B、計 `520` B / `2,056` B）と UTF-8 境界切り詰めの `*_bytes_{520,2056}` を併記し、実送信バイト数が重ならない場合は同量効率を未評価と記録する。`v5_eval` に対する直接入力・正しい数値表の参照上限は、主比較・条件選択と分離した `eval_reference_ceilings.json` として別ファイルに保存する。

## 除外条件と判定保留条件を決める

- `v5_eval` で `preflight` 検査、`rgb_sha256` マークル照合（`f295248211c2f0728a21096e52b6b34223399250f5017161c256d6dd551ae3bb`）、または `--verify` によるハッシュ・LF・ブートストラップ再計算のいずれかが不一致となった場合は検証を停止する。
- 全出力で `gate_verdict_allowed=false` を保持し、正式ゲート判定は人間研究者が実施する。
- 長さ上限を増やしても受信側本文長が伸びない場合、長さの効果は未判定と記録する。
- 補正後信頼区間が判定境界（`+0.10` / `+0.05` / `0`）をまたぐ場合は判定を保留し、新たな事前登録下で追試を設計する。
- `qwen38_27b` の `v5c_r2` `V5-08` が未実施または不採用の場合、モデル間比較は未評価と記録し、`gemma4_12b` 単体結果から別モデルへの一般化を行わない。
