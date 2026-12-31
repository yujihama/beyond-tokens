# V5 事前登録票

本票は、評価群 `v5_eval` の画像および推論結果を参照する前に、V5（`V5-03`〜`V5-05`）の実行条件、開発群での固定選択、比較方法、判定保留条件、参照履歴を固定する記録です。`results/vision/v5_study/v5_summary.json` には本ファイルの SHA-256 を保存し、全出力で `gate_verdict_allowed=false` を維持します。

## 検証する仮説を決める

- 試験ID・段階: `V5_vision_v1`（`V5-03` 開始検査、`V5-04` 内部信号と日本語の比較、`V5-05` 容量を揃えた量子化比較）
- 登録票の版・参照文書: `1.0`、[plan.md](../docs/plan.md)（16節・17節・18節・28節）、[preregistration.md](../protocol/preregistration.md)、前例様式 [preregistration_H5_L5.md](preregistration_H5_L5.md)
- 担当・作成日: `doc-writer`、`2026-12-30`
- 検証仮説: 質問を知らずに画像を見た送信側 A から取り出したデコーダー内部状態16ベクトル（`post_image_tail_4x4_linear`）を受信側 B へ1回だけ渡す場合、通信なし（`none_text`）、別親事例との信号交換（`post_image_tail_4x4_swapped`）、および開発群で正答率が最も高かった日本語条件（`structured_ja_2048`）のそれぞれを、画素で検算できる4属性4択の正答率で上回る。
- 競合する説明: 自然写真における象限間の特徴差の小ささに伴う直接画像読解の低迷、線形変換器および量子化表現の適合不足、日本語生成の書式や停止長の差、質問を無視した単一特徴または定数象限への偏り、および `batch_size` 差・`StaticCache` 経路差に伴う BF16 数値差。
- 適用範囲: `Qwen/Qwen3-VL-4B-Instruct`（BF16）、日本語指示文、Wikimedia Commons の CC0 自然写真（`448×448` PNG）、4属性（赤み・明るさ・明暗差・細かい濃淡）の最大象限を問う課題。別モデル、一般の自然言語全体、および人手による印象評価には適用しない。
- 本登録時点で未実施・対象外の項目: `v5_eval` の推論と集計（Stage D）、双方向通信 V6、人手5名以上による印象評価（`未評価`）、および `concept_card` の特徴再利用判定。

## 再現に必要な条件を固定する

- 実行環境（vision 仮想環境実測）: Windows 11（`Windows-11-10.0.26300-SP0`）、Python `3.13.12`、PyTorch `2.11.0+cu128`（CUDA `12.8`）、torchvision `0.26.0+cu128`、Transformers `5.27.1`、Safetensors `0.8.0`、NumPy `2.5.5`、Pillow `13.0.0`、NVIDIA GeForce RTX 5060 Ti（VRAM `17,102,864,384` B、85%上限 `14,537,434,726` B、BF16）。
- 実装コード: [dataset.py](../experiments/vision/dataset.py)、[v5_study.py](../experiments/vision/v5_study.py)、モデル定義 [models.json](../experiments/vision/models.json)、先行事前検証 [vision_preflight_4b_cuda.json](vision_preflight_4b_cuda.json)。
- 採用モデル（`4b`、本体凍結・オフライン読込）: `Qwen/Qwen3-VL-4B-Instruct`（revision `ebb281ec70b05090aa6165b016eac8ec08e71b17`、`bf16_weight_bytes=8,875,631,616`、`decoder_layers=36`、`hidden_size=2560`、`image_tokens=196`、`image_grid_thw=[1, 28, 28]`、`deepstack_visual_indexes=[5, 11, 17]`）。
- 不採用モデル（`V5-03` 比較対象のみ）: `Qwen/Qwen3-VL-2B-Instruct`（`2b`、revision `89644892e4d85e24eaac8bacfd4f463576704203`）。
- 採用モデルの全12ファイルの SHA-256（[models.json](../experiments/vision/models.json) と一致確認済み）:
  - `chat_template.json`: `6f8a6a55027e3da5160105556cda5dd69f6423f1c32645f6730d32de7773d0c4`
  - `config.json`: `edac7703329133edfc53e46ac0081835144c99d7eebf28b71c732694d435224d`
  - `generation_config.json`: `8469742d1fce0de951c8909b26a2c0c0d8490837ce476efb114da9e0cefc4d44`
  - `merges.txt`: `599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3`
  - `model-00001-of-00002.safetensors`: `30a01a0556622645a3cce87b655bbbbbc1f170c196099f1b666c93202c3339a9`
  - `model-00002-of-00002.safetensors`: `046296a2a387efb43b0c997d5833c789604d168834f6e0d3064bf7bb13d002a6`
  - `model.safetensors.index.json`: `58a7841d7bff2548dd91577d216274a83cf1b500bc6a534b809d6c1b1707cf2b`
  - `preprocessor_config.json`: `27225450ac9c6529872ee1924fcb0962ff5634834f817040f444118116f4e516`
  - `tokenizer.json`: `a5d85b6dcc535e6b93115a9ef287e6132fdbf30270da6218194ba742261173c7`
  - `tokenizer_config.json`: `c2da771801886ad9ae98181793ffd3dfb7f1af30f6f7c6a4e15d7dbba52e2399`
  - `video_preprocessor_config.json`: `7768af27c1fafa9cc9011c1dc20067e03f8915e03b63504550e11d5066986d13`
  - `vocab.json`: `ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910`
- 回答記号とトークンID: `A`=`32`、`B`=`33`、`C`=`34`、`D`=`35`。各質問は4象限の記号割当を循環させた4配置で推論し、先頭トークンのロジットを意味ごとの象限へ戻して平均した最大値で採点する。同点時は同点候補数の逆数を正解候補へ配点する。
- `rope_deltas` 初期化: Transformers `5.27.1` での持ち越しを避けるため、送信側マルチモーダル推論ごとに `model.model.rope_deltas = None` を実行する。
- 事前生成成果物と SHA-256:
  - [v5_manifest.json](../experiments/vision/v5_manifest.json): `7fd2a6062065fbaa153da6f3f6ec40d6442f80ad89775520940d172ce64679d1`
  - [dataset_audit.json](../results/vision/v5_study/dataset_audit.json): `f549a5df37b50989ea2f7d2ea24964bddc105c21a3abff72c1b2c00790ed607a`
  - [dev_start_check.json](../results/vision/v5_study/dev_start_check.json): `ee08b122c85a2cd2182d86a683bf9b57243d2a2843fc777919775dc0b227b011`
  - [extract_summary_4b.json](../results/vision/v5_study/extract_summary_4b.json): `1787a9fbcdb78b2165728a851c84389b0375d135dbbded654dbe64c76471b6eb`
  - [dev_selection.json](../results/vision/v5_study/dev_selection.json): `8a41f687c4005f1125fecd72e4a2d6b7e77c350eb1bfbe48cd5c7b9eca0f447c`
  - 凍結変換器 `run_cache/4b/adapters_4b.pt`（git 管理外、`160,822,561` B）: `c4f6f5db55869dd084c2619f7db0327b43cccee41b5a7a649819a724236e406b`

## データセット監査結果を記録する

データ群 `v5_02_wikimedia_cc0_pd_v1`（`schema_version=1`、`seed=2026122904`、解像度 `448×448` 可逆 PNG）には、`585` 件のダウンロード候補から選定された `384` 件の独立親事例（全 `384` 件が `CC0`）と派生画像を含む計 `576` 枚（一意な `srgb_448_sha256` が `576` 件）が格納された。近傍重複しきい値は `vector_size=[16, 16, 3]`、`cosine_sim_max=0.985`、`mean_abs_rgb_diff_min=12.0` と設定され、除外件数は `near_duplicate=408`、`too_small=347`、`non_photo_title=217`、`grayscale_or_tie=28`、`corrupt_or_icc=3`、`license_mismatch=2`、`download_error=0` と記録された。

| 分割 | 親事例数 | 場面内訳 (`indoor`/`street`/`nature`) | `child_1` 枚数 | 総画像数 | 反転親数 | 特徴分離対数（全画像 / 親のみ） | 質問非参照最高正答率（全画像 / 親のみ） |
| --- | ---: | --- | ---: | ---: | ---: | --- | --- |
| `smoke` | 32 | `11` / `11` / `10` | 0 | 32 | 4 | `151` / `151` | `0.500000` / `0.500000` |
| `train` | 128 | `43` / `43` / `42` | 128 | 256 | 8 | `1,141` / `570` | `0.533203` / `0.529297` |
| `dev` | 128 | `43` / `43` / `42` | 32 | 160 | 12 | `709` / `561` | `0.540625` / `0.544922` |
| `v5_eval` | 96 | `32` / `32` / `32` | 32 | 128 | 16 | `561` / `417` | `0.541016` / `0.552083` |

分割間の `parent_id`、`raw_file_sha256`、`srgb_448_sha256`、`wikimedia_pageid` の重複件数はいずれも `0` であり、派生画像 `child_1` はすべて親 `child_0` と同じ分割へ配置された。派生画像を持つ全親（`train` `128/128`、`dev` `32/32`、`v5_eval` `32/32`）で最大象限の変化が確認された。分割間の最小 L2 距離は `782.4832`（RMS RGB 差 `28.2354`、`P_dev_street_123_c0` と `P_v5_eval_nature_051_c0`）、最大コサイン類似度は `0.9848`（`P_train_nature_050_c0` と `P_v5_eval_indoor_023_c0`）であり、全分割で `single_feature_shortcut_pair_accuracy` は `0.0` と算出された。

## 開始検査の実測結果と判定保留条件を記録する

Stage A（`V5-03`、`table_format_version=ja_6dec_v2`）において、`dev`（`128` 親・`160` 画像・`640` 問）で `2b` と `4b` の開始条件を検査した。バッチ等価性検査（`batch_size_tested=4`、`same_feature_4shift_zero_padding`）の `max_abs_logit_diff` は `2b` が `0.0`、`4b` が `0.5` であり、両方とも `argmax_match=true` と確認された。

| モデル | `direct_image` | `numeric_table` | `none_text` | `vision_merger_4x4_raw` | `vision_merger_4x4_swapped` | 最大予約VRAM (B / 比率) | 開始条件達成 |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `2b` | `0.329688` | `0.482813` | `0.264063` | `0.272656` | `0.286719` | `8,350,859,264` (`48.8%`) | `false` |
| `4b` | `0.332031` | `0.853125` | `0.303125` | `0.260938` | `0.255469` | `13,392,412,672` (`78.3%`) | `false` |

両モデルとも [plan.md](../docs/plan.md) 16節の開始条件（`direct_image >= 0.75` および全体の `numeric_table >= 0.90`）を満たさなかった。`4b` の属性別 `numeric_table` は `brightness=0.925000`（`numeric_ge_090=true`）、`redness=0.868750`、`detail=0.837500`、`contrast=0.781250` であり、差の最大四分位 `q4_widest` では `0.937500`、難易度別では `clear_margin=0.900000`・`near_tie=0.806250`、特徴分離対の両問正答率は `0.705219` と計測された。親事例対応ブートストラップ差（`10,000` 回、`seed=20261227`、`m_bonferroni=1`）は、`4b_minus_2b_direct` が `-0.003418`（95%信頼区間 `[-0.049805, +0.043457]`）、`4b_minus_2b_numeric` が `+0.372070`（95%信頼区間 `[+0.329102, +0.414063]`）と算出され、`selection_reason="neither_met_direct_75_selected_4b_for_receiver_numeric_comprehension"` により `4b` が選定された。

`dev` における特徴差の中央値は `redness=0.022741`、`brightness=0.045383`、`contrast=0.020931`、`detail=0.006896` と小さく、象限間差の小ささが `direct_image` の低正答率に寄与している可能性は仮説として記録するが、この結果だけではモデル視覚器の能力不足と自然写真の信号差の小ささを分離できない。`4b` の `direct_image` 対 `none_text` 実測差 `+0.031250` に基づく検出力計算（`sim_reps=400`、`ci_draws=1,000`、`m_bonferroni=3`、`target_power=0.8`）では、Bonferroni 補正後の検出力が `n=96` で `0.015`、`n=128` で `0.005`、`n=256` と `n=512` で `0.0`、`recommended_n_bonferroni=null` と算出された。

- 事前登録する判定方針: `V5-03` の `direct_image >= 0.75` が未達のため、`v5_eval` における主比較の因果解釈およびゲート達成判定は事前に**保留**と登録する。全 `V5-04`・`V5-05` 条件の計測・集計・監査は予定どおり実行し、探索・診断結果として記録する（`gate_verdict_allowed=false`）。

## 開発群で凍結した条件を記録する

Stage B では `v5_eval` を一切参照せず、`train`（`256` 枚）と `dev`（`160` 枚）のみで信号抽出、日本語生成、変換器学習、量子化器作成、候補選択を完了した。抽出層は `[9, 18, 27, 36]`（デコーダー深さ 25%、50%、75%、100%）、空間区切りは4×4が `(0, 3, 7, 10, 14)`、2×2が `(0, 7, 14)` と固定し、`post_image_tail_4x4` は固定文の末尾4トークン位置から4層各1ベクトルを取り出した計16ベクトル（BF16 非圧縮 `16 × 2,560 × 2 = 81,920` B、`80` KiB）とした。

線形変換器はすべて `train` 統計量のみで次元・スロット単位に標準化した後、凍結モデル本体上で `nn.Linear(in_dim, 2560, bias=True)`（`lr=1e-3`、`weight_decay=1e-2`、`micro_batch=4`、`eff_batch=32`、`max_epochs=5`、`patience=2`、`seed=20261229`、`target_emb_rms=0.021589`、通常線形 `6,556,160` パラメーター）を `train` 質問のみで学習し、`dev` 損失最小エポックを `adapters_4b.pt` へ凍結保存した。`dev` で固定した選択は次の3点である。

- `best_1layer_key`: `decoder_layer36_4x4`（候補 `dev` 正答率: `layer9=0.273047`、`layer18=0.262500`、`layer27=0.294531`、`layer36=0.309635`、同率時は浅層優先）
- `best_decoder_arm`: `post_image_tail_4x4_linear`（`dev` 正答率 `0.314974`、候補3方式 `decoder_1layer_4x4_linear` / `decoder_4layer_2x2_linear` / `post_image_tail_4x4_linear` から最大値選択）
- `best_ja_arm`: `structured_ja_2048`（`dev` 正答率 `0.312500`、`structured_ja_8192` と同率のため先頭キーを選択）

| `dev` 条件 | 正答率 | 親平均正答率 | 配置間回答変化率 | 全語彙有効確率和 | 学習エポック / 備考 |
| --- | ---: | ---: | ---: | ---: | --- |
| `none_text` | `0.303125` | `0.303711` | `1.000000` | `0.9999999` | 通信なし |
| `zero_slots` | `0.264063` | `0.260742` | `1.000000` | `1.0000000` | 全ゼロ16スロット |
| `vision_merger_4x4_raw` | `0.260938` | `0.259766` | `0.791146` | `1.0000000` | 学習なし |
| `vision_merger_4x4_linear` | `0.261458` | `0.256348` | `0.848438` | `0.589215` | `ep=5`、top-1有効 `0.595313` |
| `vision_merger_4x4_swapped` | `0.269010` | `0.280436` | `0.853646` | `0.605163` | 別親交換、top-1有効 `0.612500` |
| `decoder_1layer_4x4_raw` | `0.258594` | `0.265137` | `0.923438` | `0.880998` | `layer36`、学習なし |
| `decoder_1layer_4x4_linear` | `0.309635` | `0.313395` | `0.898958` | `0.572447` | `layer36`、`ep=5`、top-1有効 `0.598438` |
| `decoder_1layer_4x4_swapped` | `0.266536` | `0.269450` | `0.895313` | `0.539332` | 別親交換、top-1有効 `0.578125` |
| `decoder_4layer_2x2_raw` | `0.244531` | `0.240234` | `0.840625` | `0.964002` | 学習なし |
| `decoder_4layer_2x2_linear` | `0.295052` | `0.298177` | `0.472917` | `0.995157` | `ep=5` |
| `decoder_4layer_2x2_swapped` | `0.287500` | `0.293945` | `0.471875` | `0.995148` | 別親交換 |
| `post_image_tail_4x4_raw` | `0.299219` | `0.295410` | `0.995833` | `1.0000000` | 学習なし |
| `post_image_tail_4x4_linear` | `0.314974` | `0.318685` | `0.818229` | `0.997180` | `ep=4`、凍結 `best_decoder_arm` |
| `post_image_tail_4x4_swapped` | `0.319531` | `0.324137` | `0.817708` | `0.997175` | 別親交換（`linear` より `+0.004557`） |
| `free_ja_32` | `0.240625` | `0.236328` | `0.885417` | `1.0000000` | 先頭切り詰め |
| `free_ja_256` | `0.282813` | `0.285645` | `0.723958` | `1.0000000` | 先頭切り詰め |
| `free_ja_2048` / `8192` | `0.281771` | `0.282389` | `0.736458` / `0.734896` | `1.0000000` | 先頭切り詰め |
| `free_ja_bytes_520` / `2056` | `0.255208` / `0.281771` | `0.261393` / `0.282389` | `0.733854` / `0.735938` | `1.0000000` | UTF-8 境界切り詰め |
| `free_ja_regen_32` / `256` | `0.259375` / `0.249219` | `0.260742` / `0.255859` | `0.805729` / `0.765104` | `1.0000000` | 上限明示の再生成 |
| `free_ja_256_embed_linear` | `0.270182` | `0.275391` | `0.985417` | `0.050152` | `ep=4`、top-1有効 `0.048438` |
| `structured_ja_32` | `0.240625` | `0.239746` | `0.839063` | `1.0000000` | 先頭切り詰め |
| `structured_ja_256` | `0.275781` | `0.271484` | `0.332292` | `0.999996` | 先頭切り詰め |
| `structured_ja_2048` / `8192` | `0.312500` | `0.310547` | `0.105729` | `0.999996` | 凍結 `best_ja_arm`（`2048`） |
| `structured_ja_bytes_520` / `2056` | `0.236719` / `0.284375` | `0.233887` / `0.281250` | `0.429688` / `0.224479` | `0.999994` / `0.999997` | UTF-8 境界切り詰め |
| `structured_ja_256_embed_linear` | `0.310547` | `0.312012` | `0.642188` | `0.976397` | `ep=5`、top-1有効 `0.982813` |
| `quant_32_linear` | `0.320052` | `0.328451` | `0.791667` | `0.999991` | `520` B (`4,160` b)、`ep=5`、`84,480` パラメーター |
| `quant_128_linear` | `0.307031` | `0.310059` | `0.741146` | `0.999999` | `2,056` B (`16,448` b)、`ep=3`、`330,240` パラメーター |

`post_image_tail_4x4_swapped` が `dev` で `post_image_tail_4x4_linear` をわずかに上回った点、ならびに `decoder_1layer_4x4_linear`（`layer36`）では `linear` が `swapped` を上回った点は、事後の条件変更を行わずにそのまま記録する。また `free_ja_256_embed_linear` や `decoder_layer9_4x4_linear`（top-1有効 `0.159375`、有効確率和 `0.151379`）では全語彙確率の多くが `A`〜`D` 以外へ流出した事実を併記する。

量子化方式は、凍結選択した `post_image_tail_4x4` に対して `train` のみで PCA と `uint8` 量子化係数を適合し、`8` B ヘッダー（`<eeHH`: float16 オフセット、float16 スケール、スロット数 `16`、次元数 `k`）＋ `16 × k` B の固定長パケットへ直列化した。`quant_32_linear` の再構成誤差は `train` で MSE `0.128657` / cos `0.989845`、`dev` で MSE `0.144761` / cos `0.988710`、`quant_128_linear` は `train` で MSE `0.043108` / cos `0.994715`、`dev` で MSE `0.089461` / cos `0.991926` と記録された。これらは UTF-8 文字境界切り詰めの `free_ja_bytes_{520,2056}` および `structured_ja_bytes_{520,2056}` と比較する。

## 生成動作、既知の逸脱、および `v5_eval` 実行手順を固定する

Stage B における生成（`gen_format_version=tiered_batched_v2`、`gen_batch_size=8`、段階スケジュール `[[8, 512, 1], [8, 2048, 2], [1, 8192, 3]]`）の実測停止状況は次のとおり記録された。

- `train`（`256` 枚、上限 `256` 固定）: `free_ja` が `183 eos` / `73 max_new_tokens`（全件 `pass 1`）、`structured_ja` が `256 max_new_tokens`（全件 `pass 1`）
- `dev`（`160` 枚）: `free_ja` が `159 eos` / `1 max_new_tokens`（`pass 1=155`、`2=4`、`3=1`）、`structured_ja` が `160 eos`（`pass 2=159`、`3=1`）、`free_ja_regen_32` が `52 eos` / `108 max_new_tokens`（全件 `pass 1`）、`free_ja_regen_256` が `160 eos`（全件 `pass 1`）
- `dev` の外れ値事例: `P_dev_indoor_030_c0` の `free_ja` のみ `pass=3` で `max_new_tokens=8192` に到達（`structured_ja` は `1,511` トークンで `eos`）
- 指示なし先頭一致検査（`unprompted_prefix_identity_16`、`dev` 先頭 `16` 件に対して指示なし `free_ja` の `max_new_tokens=32/256` 再生成と `free_ja[:lim]` を比較）: `32` が `16/16`、`256` が `15/16`。`dev` 先頭 `16` 件のうち `pass=2`（`StaticCache` 経路、`generated_tokens=406`）へ進んだ唯一の事例は `P_dev_indoor_001_c1` であり、残る `15` 件はすべて `pass=1` だった。
- 実行時の最大予約 VRAM: `extract` が `8,971,616,256` B（`52.5%`）、`generate` が `12,817,793,024` B（`74.9%`）、`train-and-eval --split dev` が `12,421,431,296` B（`72.6%`）であり、全工程で上限 `14,537,434,726` B（`85%`）以内に収まった。
- `v5_eval` で採用する生成・推論スケジュール: `free_ja` は `[[8, 512, 1], [8, 2048, 2], [1, 8192, 3]]` を維持し、`structured_ja` は `dev` で `512` トークン以下での終了が `0/160` 件だったため不要な `pass=1`（`lim=512`）を省いた2段階 `[[8, 2048, 2], [1, 8192, 3]]` を用いる。`pass>=2` の生成には `StaticCache` を使用し、長文テキスト評価（入力長 `> 512`）には `StaticCache` による `512` トークン分割 prefill、`batch_size=16`、`max_batch_tokens=1536`、`_cuda_clearCublasWorkspaces()`、CPU 側へのバンドル退避、およびステップ別チェックポイント（`arm_ckpts_v5_eval/`）を使用する。なお `free_ja_regen_32` / `free_ja_regen_256` は「上限32トークン以内で、…」「上限256トークン以内で、…」を先頭に付けた別プロンプトで `sender_forward_calls=2` を記録する。
- 日本語事実読取の逸脱: `audit_japanese_text_facts` は正規表現による自動規則読取器（`reader="automated_rule_reader_not_human"`）であり、人手採点者ではない。数値照合の許容差 `0.15` と最上級表現の抽出結果は人手の読解精度へ一般化しない。人手5名以上の印象評価課題は `未評価` である。

## 比較方法と集計規則を固定する

`v5_eval`（`96` 親・`128` 画像、`indoor`/`street`/`nature` 各 `32` 親）では、親事例ごとに質問と派生画像を等重み平均し、場面3層で層別した対応ブートストラップ（`10,000` 回、`seed=20261227`）で差の区間を算出する。通常の95%信頼区間と、主比較 `M=3` の Bonferroni 補正済み `98.33%` 信頼区間（`alpha=0.05/3`）を併記する。

| 区分 | 比較キー（凍結仕様） | 比較内容（差の向き） | 補正 | 計画書上の扱い |
| --- | --- | --- | --- | --- |
| 主比較 | `best_decoder_minus_none` | `post_image_tail_4x4_linear` − `none_text` | `M=3` (`98.33%`) | 開始条件未達のため判定保留 |
| 主比較 | `best_decoder_minus_swapped` | `post_image_tail_4x4_linear` − `post_image_tail_4x4_swapped` | `M=3` (`98.33%`) | 開始条件未達のため判定保留 |
| 主比較 | `best_decoder_minus_best_ja` | `post_image_tail_4x4_linear` − `structured_ja_2048` | `M=3` (`98.33%`) | 開始条件未達のため判定保留 |
| 補助比較 | `best_decoder_minus_vision_merger_linear` | `post_image_tail_4x4_linear` − `vision_merger_4x4_linear` | 95%のみ | 探索・診断 |
| 補助比較 | `best_decoder_minus_best_ja_embed_linear` | `post_image_tail_4x4_linear` − `structured_ja_256_embed_linear` | 95%のみ | 探索・診断 |
| 補助比較 | `free_ja_8192_minus_32` | `free_ja_8192` − `free_ja_32` | 95%のみ | 探索・診断 |
| 補助比較 | `quant_32_minus_free_ja_bytes_520` | `quant_32_linear` − `free_ja_bytes_520` | 95%のみ | 探索・診断 |
| 補助比較 | `quant_128_minus_free_ja_bytes_2056` | `quant_128_linear` − `free_ja_bytes_2056` | 95%のみ | 探索・診断 |
| 補助比較 | `quant_32_minus_structured_ja_bytes_520` | `quant_32_linear` − `structured_ja_bytes_520` | 95%のみ | 探索・診断 |
| 補助比較 | `quant_128_minus_structured_ja_bytes_2056` | `quant_128_linear` − `structured_ja_bytes_2056` | 95%のみ | 探索・診断 |

- 欠測・除外・失敗規則: 実行障害時は停止して原因を記録し、方式ごとの除外は行わない。無効出力（`A`〜`D` 以外への流出を含む）は誤答と扱い、全語彙 top-1 有効確率および有効確率和を併記する。
- 保存予定先（未作成）: `results/vision/v5_study/v5_summary.json`、`v5_eval_parents.csv`、`v5_message_stats.json`、`v5_examples.json`。
- 段階の順序と開始条件: Stage C（本票の凍結および SHA-256 確定）と Stage B パッチ監査の完了後に、Stage D（`v5_eval` の抽出・生成・凍結変換器での評価）を開始する。`v5_eval` 結果を確認した後に設定を変更する場合は探索結果として分離し、検証には新規評価群と再登録を要する。

## 評価用データを参照した履歴を残す

| 参照順 | 担当者 | データ群と版 | 目的 | 出力の保存先 | 変更内容と理由 |
| --- | --- | --- | --- | --- | --- |
| 0 | `vision-env` / `lab-engineer` / `doc-writer` | `smoke` / `train` / `dev`（`v5_02_wikimedia_cc0_pd_v1`）および `v5_eval` メタデータ監査のみ | データ分割監査、`V5-03` 開始検査、Stage B 抽出・学習・選択、本事前登録票の作成 | `dataset_audit.json`, `dev_start_check.json`, `extract_summary_4b.json`, `dev_selection.json`, `preregistration_V5.md` | `v5_eval` の画像・信号・生成文・正答率は未参照。 |
