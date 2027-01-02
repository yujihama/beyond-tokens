# V5 直接第12層通信検証（PR #7）事前登録票

本票は、PR #7（`v5c_pr7`、`google/gemma-4-12B-it`、`controlled_768`、`v4` データ群）の本評価 `v5_eval` を実行する前に、開発群 `dev` で確定した変換器重み、主比較日本語条件、開始条件、統計検定計画、および事前固定解釈規則を凍結する記録である。全成果物で `gate_verdict_allowed=false` が維持され、双方向通信 V6 への移行判定は人間研究者に委ねられる。

## 検証する仮説と対象範囲を決める

- 試験ID・段階・スキーマ: `v5c_pr7`（`experiments/vision/colab_v5.py --stage direct-layer12-eval`、スキーマ `colab_v5_direct_layer12_v1`、開発選定プロトコル `v5_colab_direct_layer12_dev_selection_v1`）
- 参照文書: [plan.md](../docs/plan.md)（16節・17節・18節・28節）、[preregistration_V5_receiver_input_pr6.md](preregistration_V5_receiver_input_pr6.md)（PR #6）、[visual_v5_receiver_input_pr6.md](visual_v5_receiver_input_pr6.md)（PR #6 実測）、[dataset_audit_v4.json](../results/vision/v5_colab/dataset_audit_v4.json)
- 用語定義:
  - `記号のID`: 受信側 B の回答候補 `A/B/C/D` に対応する語彙トークン ID（`[236776, 236799, 236780, 236796]`）
  - `入力トークン`: モデルへ入力される離散トークン列
  - `意味の仮説`: 連続ベクトルや回答結果が特定の視覚属性を表しているという研究上の解釈
  - `pred16_*`: PR #6 で使用した `4属性×4領域` の丸め後6桁予測スカラー値16個（本試験では使用しない）
  - `layer16_*`: `Qwen/Qwen3.8-27B`（全64層）の第16層信号（本試験では未実施）
  - `decoder_layer12_4x4`: `google/gemma-4-12B-it`（全48層）の第12層有効画像位置 `256` 個を `4×4` 区画ごとに平均した `16×3,840` BF16 ベクトル（各成分へ属性名の意味を割り当てない）
- 検証する仮説: 送信側 A と受信側 B の双方を同一の凍結 `google/gemma-4-12B-it` 重みとし、質問提示前の指示文 `"この画像の内容を把握してください。"` のみで画像ごとに1回だけ抽出した `decoder_layer12_4x4`（`122,880` B）を、中間の教師あり16値予測・リッジ回帰器・数値表を介さずに B の `inputs_embeds` へ渡したとき、無変換（①）・RMS 調整（②）・線形変換（③）・非線形変換（④）のどれで課題情報を受信側が読み取れるか、および日本語14条件のうち `dev` 最良条件とどの方向の差が生じるかを検証する。
- 主判定の固定: 主比較は ④ `decoder_layer12_4x4_nonlinear` に固定し、`v5_eval` 実行後に変更しない。
- `dev` 群の楽観バイアス: `dev` 群（`128` 親）は変換器の早期停止（`patience=6`）と `primary_ja` 選定にも使用されるため、`dev` の正答率には楽観的な偏りが含まれ得る。
- 隔離規約: 変換器学習時および推論時の双方で、リッジ回帰器、`pred16`、数値表、旧学習済み変換器、属性別の補助損失を使用しない。変換器へ質問や回答候補を入力せず、受信側 B の履歴と KV キャッシュは質問ごとに初期化する。
- 実測済み範囲: `v4` `smoke`/`train`/`dev` の画像再構成とマークル照合、`preflight_768`、`dev_start_check`（4課題）、`extract-and-generate --prereq-mode direct-layer12 --splits smoke train dev`、`direct-layer12-eval --split dev`
- 未実施の範囲: `v4` `v5_eval`（独立親事例 `512` 件および非独立の明るさ2位入替対 `64` 組）の画像復元・信号抽出・日本語生成・評価、`qwen38_27b` の GPU 評価、双方向通信 V6、人手評価

## 再現に必要な条件とハッシュを固定する

- 実行環境（Stage 3 実測）: `Linux-6.6.159+-x86_64-with-glibc2.39`、Python `3.13.18`、PyTorch `2.14.1+cu130`（CUDA `13.0`）、Transformers `5.27.1`、NumPy `2.4.6`、Pillow `13.0.0`、`NVIDIA A100-SXM4-40GB`（総 VRAM `42,405,855,232` B、85%上限 `36,044,976,947` B、`bf16_native_supported=true`、`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`）
- Stage 3 実行コード: ブランチ `study/v5-direct-layer12-pr7`、コミット `b52c854574434d570b7cf0adbf75cf8317be0afd`
  - [colab_v5.py](../experiments/vision/colab_v5.py)（`717,357` B）: `7f3e89127874bb0486ae1780e0bcd975e989a3a1250034c9f345fee61f54c7da`
  - [colab_dataset.py](../experiments/vision/colab_dataset.py)（`416,197` B）: `20cf66d6b37c264752946b5985a1d9842fcf87f1b2745ee6e694956e27872556`
- 使用モデル（本体凍結・BF16 非量子化）: `google/gemma-4-12B-it`（`gemma4_12b`、revision `43c9d014b231474fa7212dbb48a762566c2b255d`、`Gemma4UnifiedForConditionalGeneration`、`bf16_weight_bytes=23,919,549,408`、48層、幅 `3,840`、抽出層 `[12, 24, 36, 48]`、`reference_layer_1based=12`、`pooled16_signal_key=decoder_layer12_4x4`、`full256_signal_key=decoder_layer12_full256`、`scaled_emb_rms=1.0316778421401978`、`final_logit_softcapping=30.0`）
- `gemma4_12b` 配布全7ファイルの SHA-256（[models_colab.json](../experiments/vision/models_colab.json) および `preflight_768.json` で全件一致）:
  - `chat_template.jinja`: `ae53464bf3be25802b3a5b37def7fd89667067d7577049b3b2d74c4d8de4c6d4`
  - `config.json`: `478c46e8d2c52d5c2d85bf67e3b3e8c90e7c9d91086cee27e3c267907e936bd9`
  - `generation_config.json`: `a8349d9bd64cc5841297fcb5002f0fdc4749c473c8f1b10ea337f9ce4ee7014e`
  - `model.safetensors`: `5a84cb313260ac447237b890387116dfa8682e49a6b44bc585ae8353abbff18d`
  - `processor_config.json`: `6b938e76555b3e9946890770e1abcd442a4718f34041a58e8139dc8ad34545c9`
  - `tokenizer.json`: `9788bdb6a021b3170357cd3587b5d622b1177561ad3c5bf43d73728fd71aeacb`
  - `tokenizer_config.json`: `a62f4e85a47c0c136edaaa3a4f591fd6783717299a9def47e5ad03a49f6a5eb9`
- 固定データ群・Stage 3 成果物・凍結変換器のハッシュ:
  - `manifest_sha256`（[v5_colab_v4_manifest.json](../experiments/vision/v5_colab_v4_manifest.json)、`18,671,040` B）: `b8a742d05f6054217d153c81b6f960893d82f40be51ff7b32df3d35b695adfd5`
  - [dataset_audit_v4.json](../results/vision/v5_colab/dataset_audit_v4.json)（`72,133` B）: `5c8621ee7656a685313c8de55d84c739e263f7bff31c8be492ba1a214fc7324a`
  - [preflight_768.json](../results/vision/v5_colab/v5c_pr7/gemma4_12b/preflight_768.json)（`5,192` B）: `400e405d7a528a1606ce17f8d0e771260734ac36f6524e699ea297dc3dfd8882`
  - [dev_start_check.json](../results/vision/v5_colab/v5c_pr7/gemma4_12b/dev_start_check.json)（`41,928` B）: `9bdb938ed1abc34bc47cd623c6b9869389da237a9d914d43b6d3634fafedea8e`
  - [extract_summary_smoke_train_dev.json](../results/vision/v5_colab/v5c_pr7/gemma4_12b/controlled_768/extract_summary_smoke_train_dev.json)（`2,126` B）: `4916cc8ce72934227b25ea42f571d2d64322e90fb984cf86ec9bb68406a30091`
  - [dev_direct_layer12_selection.json](../results/vision/v5_colab/v5c_pr7/gemma4_12b/controlled_768/dev_direct_layer12_selection.json)（`105,185` B）: `8f87c195dbf75406ba67320c60752870f0a1754d8b61b372bd7965207b35b23f`
  - 凍結変換器 `direct_l12_mappers_gemma4_12b_controlled_768.pt`（git 管理外、`68,182,227` B、`mappers_sha256`）: `eef8b085ae9669bb34efb10760b338b1ac30cfa8e6fc6b01ca5181f59c1cddbc`
  - `direct_prompt_sha256`: `a16589f1eccfb31e9f74b528d19aeb595102053e104610b6086e8e4de61f4455`
  - `start_check_prompt_sha256`: `d20ff0c63eb47e2d73b8e37c279767cecb4dbc3b07db28cd33304bb4d7efb8a2`
  - `receiver_schedule_sha256`: `02f4b98fe02fd6d9bb47e454d20dc683bc9b9f258fee249009ad54bbd8d70851`
  - `receiver_schedule_256_sha256`: `16436e64f249ed5b3d94eac85d78ac3e7e6f2e00cdb0d14b890e69359eaf0a05`
  - `derangement_map_sha256`（`v5_eval` `512` 親・異場面率 `1.0`）: `7458828a5c554f4ee9be4f5fe42ef286db1917d09a37613da43e2a3ccc7f826f`
- `v4` 復号 RGB `uint8` マークル SHA-256（`smoke`/`train`/`dev` の `controlled_768` は Colab で再構成・照合済み。`v5_eval` 分は本票凍結時点で未取得・未展開のままハッシュのみ固定）:
  - `smoke` `natural_768`: `4fefb115020ce888bac6e2c6ba21c730660bd2565d64d383a08752203f3089af`
  - `smoke` `controlled_768`: `bf134951f4c7422964afe291a333e96fefbd10877e353c2d53fabb1657606624`
  - `train` `natural_768`: `fb6d783169d37454da12bbc192a23393d0fd473ac08a0d4f83e79d95078158b0`
  - `train` `controlled_768`: `dbee7689f12dba7d03e07d94e83a227b6651530fe5d68ee02dd494af1a7317c4`
  - `dev` `natural_768`: `91becaf341be0f9c4b33ea742070e6efc6105edb4916cc598cbd951b897aae23`
  - `dev` `controlled_768`: `a77dbf224a174ccdce8fddf02ff1b7d40018b2f6ea933dc691fb2056caba81f6`
  - `dev` `natural_448`: `4ded33adc210357f895072a5dad2ab035663e62b8e7886dd2e5902f2cbf90266`
  - `dev` `controlled_448`: `accdfc096a87c6d4c694fc25ade2e4b53b3cdab889c97865c7dcdbfad7460fa4`
  - `v5_eval` `natural_768`: `5f8052ad9551c0671c87e962edd15746755187a3acbe337aca4af62ceaaf5b89`
  - `v5_eval` `controlled_768`（`512` 親）: `1b6937c95b1e04a782e32891cea929c98ad134e55c6a112c00d9f5c770820afc`
  - `v5_eval` `controlled_768_bri2_alt`（非独立 `64` 組）: `7be632e59f7d250c10e1226587983db859767b764b427eea196ec9125547048f`
- `v5_eval` 実行パラメータの一意宣言（自動照合パーサ用、各キー本節1回のみ）:
  - `gen_batch_size=4`
  - `eval_batch_size=4`
  - `mapper_micro_batch=4`
  - `full256_batch_size=2`
  - `derangement_seed=20261231`
  - `bonferroni_m=3`
  - `eval_parent_count=512`
- 変換器学習条件（`linear`・`nonlinear` 共通、訓練用循環4配置の最終4択交差エントロピーのみ）: `lr=0.001`、`weight_decay=0.01`、`eff_batch=32`、`max_epochs=30`、`patience=6`、`seed=20261230`、`loss_fn=cross_entropy_4choice_only`、`train_perms=cyclic4_only`

全段階の最大予約 VRAM は85%上限（`36,044,976,947` B）を下回った。`start-check` の `gen8192`（`870` トークン生成）は `24,356,323,328` B、`extract-and-generate` は抽出 `23,997,710,336` B・生成 `25,614,614,528` B、`direct-layer12-eval --split dev` は `33,128,710,144` B であった。

## 実測した結果（開始検査・変換器学習・開発群・検出力）を記録する

### 開始検査（`v4` `dev` 各128親・512問）の結果を示す

開始検査では `controlled_768` のみが採用基準（`direct_image >= 0.75`、`numeric_table >= 0.90`、`none_text` 95% CI 下限 `<= 0.25`）を満たした。解像度比較の反転（`dev` 512問）は `natural_768` 対 `natural_448` が `16/512`（`contrast=1`、`detail=15`）、`controlled_768` 対 `controlled_448` が `0/512` であった。

| 課題（`v4` `dev`） | `direct_image` | `numeric_table` | `none_text`（95% CI） | 属性別 `direct_image` (`red`/`bri`/`con`/`det`) | 難易度別 `direct_image` (`t1`/`t2`/`t3`) | 採用 |
| --- | ---: | ---: | --- | --- | --- | --- |
| `natural_768` | `0.430664` | `0.998047` | `0.248047` (`[0.212891, 0.285156]`) | `0.414062`/`0.570312`/`0.257812`/`0.480469` | `0.463542`/`0.387500`/`0.434375` | `false` |
| `controlled_768` | `0.808594` | `1.000000` | `0.250000` (`[0.216797, 0.283203]`) | `0.929688`/`0.679688`/`0.929688`/`0.695312` | `0.776042`/`0.825000`/`0.831250` | `true` |
| `natural_448`（診断） | `0.418945` | `0.996094` | `0.251953` (`[0.214844, 0.289062]`) | `0.421875`/`0.570312`/`0.250000`/`0.433594` | `0.442708`/`0.381250`/`0.428125` | `false` |
| `controlled_448`（診断） | `0.748047` | `1.000000` | `0.250000` (`[0.216797, 0.283203]`) | `0.937500`/`0.593750`/`0.937500`/`0.523438` | `0.739583`/`0.737500`/`0.768750` | `false` |

### 変換器学習と量子化統計（`train=512` 親、`dev=128` 親）を示す

| 変換器 | パラメータ数 | 実行エポック | 最良エポック | `best_dev_loss` | `train_loss_at_best` | `final_train_loss` | 付随統計 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `linear`（③） | `14,749,440` | `30` | `26` | `1.473898` | `1.409331` | `1.386812` | なし |
| `nonlinear`（④） | `987,280` | `25` | `19` | `0.175746` | `0.011852` | `0.002284` | `slot_scale` 平均 `1.228501`（範囲 `[0.981876, 1.591159]`、初期 `1.031678`）、`pos_mix` 単位行列からのフロベニウス距離 `1.611073`・対角平均 `0.810158`・非対角最大絶対値 `0.304623` |

| 量子化条件（`train` のみで PCA+uint8 基底適合） | `k_dim` | パケット長（B） | `wire_bits` | `dev` 再構成 MSE | `dev` 平均コサイン類似度 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `quant_32_linear` | `32` | `520` | `4,160` | `23.154545` | `0.988931` |
| `quant_32_nonlinear` | `32` | `520` | `4,160` | `0.007747` | `0.997472` |
| `quant_128_linear` | `128` | `2,056` | `16,448` | `1.562197` | `0.999276` |
| `quant_128_nonlinear` | `128` | `2,056` | `16,448` | `0.000221` | `0.999924` |

### 開発群 `dev` の全35条件（主27条件＋バイト上限8条件）を示す

日本語14条件の中で `cyclic4_accuracy` 最大の `structured_ja_regen_2048`（`0.845703`）が `primary_ja` として自動選定された。

| 条件（`dev` `controlled_768`、`128` 親・`512` 問） | `cyclic4_accuracy` | `strict_all4` | `strict_valid` | `valid_top1` |
| --- | ---: | ---: | ---: | ---: |
| `decoder_layer12_4x4_raw`（①） | `0.249023` | `0.000000` | `0.117188` | `0.462891` |
| `decoder_layer12_4x4_rms`（②） | `0.247070` | `0.000000` | `0.138672` | `0.539062` |
| `decoder_layer12_4x4_linear`（③） | `0.270508` | `0.021484` | `0.007812` | `0.011719` |
| `decoder_layer12_4x4_nonlinear`（④、主判定固定） | `0.955078` | `0.900391` | `0.955078` | `1.000000` |
| `decoder_layer12_full256_raw` | `0.250000` | `0.000000` | `0.244141` | `0.960938` |
| `decoder_layer12_4x4_raw_swapped` | `0.260742` | `0.000000` | `0.125000` | `0.462891` |
| `decoder_layer12_4x4_rms_swapped` | `0.238281` | `0.000000` | `0.111328` | `0.539062` |
| `decoder_layer12_4x4_linear_swapped` | `0.239258` | `0.017578` | `0.003906` | `0.011719` |
| `decoder_layer12_4x4_nonlinear_swapped` | `0.240234` | `0.218750` | `0.240234` | `1.000000` |
| `none_text` | `0.250000` | `0.000000` | `0.000000` | `0.000000` |
| `zero_slots` | `0.250000` | `0.000000` | `0.000000` | `0.000000` |
| `const_slots` | `0.250000` | `0.062500` | `0.250000` | `1.000000` |
| `direct_image` | `0.808594` | `0.685547` | `0.808594` | `1.000000` |
| `free_ja_32` | `0.285156` | `0.099609` | `0.240234` | `0.835938` |
| `free_ja_256` | `0.604492` | `0.537109` | `0.604492` | `1.000000` |
| `free_ja_2048` | `0.594727` | `0.535156` | `0.594727` | `1.000000` |
| `free_ja_8192` | `0.594727` | `0.535156` | `0.594727` | `1.000000` |
| `free_ja_regen_32` | `0.347656` | `0.171875` | `0.312500` | `0.886719` |
| `free_ja_regen_256` | `0.605469` | `0.525391` | `0.605469` | `1.000000` |
| `free_ja_regen_2048` | `0.611328` | `0.552734` | `0.611328` | `1.000000` |
| `structured_ja_32` | `0.257812` | `0.048828` | `0.136719` | `0.546875` |
| `structured_ja_256` | `0.461914` | `0.349609` | `0.454102` | `0.976562` |
| `structured_ja_2048` | `0.841797` | `0.826172` | `0.841797` | `1.000000` |
| `structured_ja_8192` | `0.841797` | `0.826172` | `0.841797` | `1.000000` |
| `structured_ja_regen_32` | `0.291016` | `0.238281` | `0.291016` | `1.000000` |
| `structured_ja_regen_256` | `0.500977` | `0.449219` | `0.499023` | `0.988281` |
| `structured_ja_regen_2048`（`primary_ja`） | `0.845703` | `0.832031` | `0.845703` | `1.000000` |
| `free_ja_bytes_520`（別集計） | `0.425781` | `0.298828` | 未記載 | `0.998047` |
| `free_ja_bytes_2056`（別集計） | `0.596680` | `0.535156` | 未記載 | `1.000000` |
| `structured_ja_bytes_520`（別集計） | `0.357422` | `0.224609` | 未記載 | `0.978516` |
| `structured_ja_bytes_2056`（別集計） | `0.691406` | `0.679688` | 未記載 | `1.000000` |
| `quant_32_linear`（別集計、`520` B） | `0.261719` | `0.017578` | 未記載 | `0.005859` |
| `quant_32_nonlinear`（別集計、`520` B） | `0.960938` | `0.904297` | 未記載 | `1.000000` |
| `quant_128_linear`（別集計、`2,056` B） | `0.269531` | `0.021484` | 未記載 | `0.013672` |
| `quant_128_nonlinear`（別集計、`2,056` B） | `0.957031` | `0.902344` | 未記載 | `1.000000` |

### 検出力確認（`dev` 場面層別残差再抽出 `10,000` 回、`seed=20261231`、`z_9833=2.3939798`）を示す

目標差は `nonlinear_minus_none` が `0.10`（`dev` 差 `+0.70507812`、標準偏差 `0.21607084`）、`nonlinear_minus_swapped` が `0.10`（`dev` 差 `+0.71484375`、標準偏差 `0.25628781`）、`nonlinear_minus_primary_ja` が `0.05`（`dev` 差 `+0.10937500`、標準偏差 `0.18758200`）である。3比較同時検出力が `0.80` 以上となる最小親事例数は `recommended_min_n_80pct_all3=256` と算出されたため、`v5_eval` の親事例数は `512` 件のまま固定される。

| 親事例数 `n` | 通信効果2比較同時検出力（目標差） | 3比較同時検出力（目標差） | `nonlinear_minus_none` | `nonlinear_minus_swapped` | `nonlinear_minus_primary_ja` |
| ---: | ---: | ---: | ---: | ---: | ---: |
| `128` | `0.9599` | `0.7436` | `0.9950` | `0.9644` | `0.7745` |
| `256` | `0.9999` | `0.9841` | `1.0000` | `0.9999` | `0.9842` |
| `384` | `1.0000` | `0.9994` | `1.0000` | `1.0000` | `0.9994` |
| `512`（採用） | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` |

## `v5_eval` の評価設計・主比較3対・事前固定解釈規則を決める

`v5_eval`（独立親事例 `512` 件・`2,048` 問・全 `24` 順列配置＋非独立 `controlled_768_bri2_alt` `64` 組）は、本票のコミットおよびプッシュ完了後に新しい Colab GPU ランタイム上で開始する。

- 新ランタイムでの開始条件: `env_signature()` の4項目（Python `3.13.18`、PyTorch `2.14.1+cu130`、Transformers `5.27.1`、GPU 名 `NVIDIA A100-SXM4-40GB`）が Stage 3 実測値と一致することを確認した後に、凍結済み `direct_l12_mappers_gemma4_12b_controlled_768.pt` を HTTP 転送で復元して SHA-256 一致を確認する。いずれかの項目が不一致の場合は照合条件を緩めず、コードを変更せずに停止して報告する。
- 主比較固定条件: `primary_fixed_arm=decoder_layer12_4x4_nonlinear`、`primary_ja=structured_ja_regen_2048`
- 統計検定: 場面層別（`indoor=171`、`street=171`、`nature=170`）の親事例対応ブートストラップ（`10,000` 回、`seed=20261231`、両側 `95%` CI および Bonferroni 補正後の両側 `98.33%` CI）
- 主比較3対:
  1. `nonlinear_minus_none`: `decoder_layer12_4x4_nonlinear - none_text`
  2. `nonlinear_minus_swapped`: `decoder_layer12_4x4_nonlinear - decoder_layer12_4x4_nonlinear_swapped`
  3. `nonlinear_minus_primary_ja`: `decoder_layer12_4x4_nonlinear - structured_ja_regen_2048`
- 支持判定基準（`support_flags`）:
  - `communication_effect_supported`: `nonlinear_minus_none` の平均差 `>= +0.10`（`+10` pt）かつ `lower98_33 > 0.0`、ならびに `nonlinear_minus_swapped` の平均差 `>= +0.10`（`+10` pt）かつ `lower98_33 > 0.0` の双方を満たす場合
  - `beats_primary_ja_supported`: 上記 `communication_effect_supported` が `true` であり、かつ `nonlinear_minus_primary_ja` の平均差 `>= +0.05`（`+5` pt）かつ `lower98_33 > 0.0` を満たす場合
  - 非採用実行（`start_conditions_met=false` または `--force-diagnostic` 履歴あり）では両フラグを `false` に固定する。
- 副次集計: 訓練に使用した循環4配置（`cyclic4`）と未使用 `20` 配置（`unused20`）の別集計、全4配置同点なし正答率（`cyclic4_strict_all4_accuracy`）、探索的比較10対（`m=1`）、バイト上限比較8対（`m=1`、`520` B 帯および `2,056` B 帯）
- 未学習質問 `"2番目に明るい領域はどこですか"` の評価:
  - 主指標（`primary_endpoint`）: `pair_64_both_correct_and_within_pair_swap`（`64` 組の両問正答率と組内信号入替条件との差、`counts_as_independent_parent=false`）
  - 補助指標（`512` 親）: 事前分布の偏りと他属性首位一致を併記して読む（最頻象限 `top_right` 予測 `0.34375`＝`176/512`、`contrast` 首位一致 `0.4375`＝`224/512`）
- 事前固定の解釈規則:
  - 無変換（① `decoder_layer12_4x4_raw`）が機会水準（`0.25`）付近にとどまり、非線形変換（④ `decoder_layer12_4x4_nonlinear`）のみが支持基準を満たした場合は、「回答を教師にして読み取り方を学習した場合に限って有効だった」と報告する。
  - 試した日本語条件に対する差が支持された場合でも、比較対象は固定プロンプトとトークン上限の14条件に限られるため、自然言語一般に対する優越性や限界とは判断しない。
  - 基準未満の結果もすべて報告対象とし、`gate_verdict_allowed=false` を維持する。
- 検証停止条件: `_check_direct_layer12_eval_prereqs` および評価後の CPU `--verify`（`verify_direct_layer12_summary`）により、本票・マニフェスト・開始検査・`dev` 選定・凍結変換器・抽出要約・明細2件・`eval_parents.csv` のハッシュ、全24配置および64組ロジットからの得点再計算、近道基準率、全ブートストラップ CI、`adoption_status` が照合され、1件でも不一致が生じた場合は不合格として停止される。

## 実験結果から判断できない範囲と未実施の計画を分ける

- 判断できない範囲: 本試験は加工4属性刺激（`controlled_768`）と単一の凍結モデル（`google/gemma-4-12B-it`）および第12層を対象とするため、無加工自然写真（`natural_768`、`dev` で不採用）、自然言語一般の表現容量上限、別モデル・別層、および人手による印象評価への一般化は判断できない。また `64` 組の未学習質問対は非独立な派生画像を含むため、未知質問一般への汎化性能は単独では確定できない。
- 未実施の計画:
  1. 段階4A（`v5_eval` 実行と検証）: 本票のコミット・プッシュ完了、新ランタイムの `env_signature()` 一致確認、および凍結変換器の HTTP 復元照合を開始条件とし、`reconstruct-from-manifest --splits v5_eval`、`extract-and-generate --prereq-mode direct-layer12 --splits v5_eval`、`direct-layer12-eval --split v5_eval`、および `--verify` を1回ずつ実施する。
  2. 段階4B（実測報告・事後監査・積み上げ PR #7 作成）: 上記の CPU `--verify` 通過を開始条件とし、実測報告書の作成、`GPT-6.3-Astra` および `Claude Fable 5.2` による1パス事後監査、ならびに基底 `study/v5-receiver-input-pr6` に対する PR #7 作成を行う。
  3. 後続段階（`qwen38_27b` 評価・V6 移行判定）: `qwen38_27b` の BF16 重み `55,563,006,776` B に対して85%上限を満たす `65,368,243,266` B 以上の GPU VRAM 確保、および人間研究者による V6 移行判断を開始条件とする。
