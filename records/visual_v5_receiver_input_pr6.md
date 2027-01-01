# V5 受信側Bへの入力方法検証（PR #6）実測報告

本報告は、PR #5 オーナーレビュー（`pullrequestreview-6573050766`）の指摘6件への対応と、同一の第12層予測値16個に対する受信側Bへの入力経路の切り分け試験 `v5c_pr6`（`google/gemma-4-12B-it`、`controlled_768`、`v3` データ群）の実測記録である。本試験は PR #5 で既に観測された `v5_eval`（`128` 親・`512` 問）を機構切り分け目的で再利用した診断実験であり、全成果物で `gate_verdict_allowed=false` が維持され、双方向通信 V6 の移行判定は保留を継続する。

## PR #5 オーナーレビュー指摘6件の修正を要約する

[pr6_triage.md](reviews/pr6_triage.md) に記録した外部コードレビュー2ラウンド（コミット `8059ad67`、`3183d6c9`、`b575fa36`）を経て、`152/152` の Python 単体テスト、`tests/test_tracker.js`、および凍結済み3件の `--verify`（`v5_study`、`v5c_r2`、`v5c_pr5`）がすべて通過した。

| 指摘ID | 対象 | 適用された修正 |
| --- | --- | --- |
| `RC 5108257984` | [colab_v5.py](../experiments/vision/colab_v5.py) | `4 * capture_layers_1based[0] == num_hidden_layers` と厳密昇順検査の強制（`gemma4_12b` 48層 → `layer12`、`qwen38_27b` 64層 → `layer16`）と未対応構成での事前停止 |
| `RC 5108257990` | [colab_v5.py](../experiments/vision/colab_v5.py) | 抽出前の正整数・一意 `eval_batch_size` 宣言検査、バッククォート・不正値拒否、`v5_eval` 信号/生成キャッシュおよび `extract_summary_v5_eval.json["prereg_sha256"]` の先頭照合 |
| `RC 5108257993` | [colab_v5.py](../experiments/vision/colab_v5.py) | 画像×属性単位での全アーム完備・4シフト記録・`shift_logits` からの全シフト勝者/`avg_logit_winners`/`shift_letter_winners`/得点再計算と Step 1 再検証 |
| `RC 5108258000` | [colab_v5.py](../experiments/vision/colab_v5.py) | 受信側Bトークン列ハッシュ（`receiver_schedule_sha256`）、`start_check_prompt_sha256`、および Step 2 入力ハッシュ（`target_pred16_sha256`・`train_oof_pred16_sha256`・`ridge_probe_sha256`）によるキャッシュ失効強制 |
| `RC 5108258006` | [colab_dataset.py](../experiments/vision/colab_dataset.py) | Commons キャッシュ `schema_version=2` での `has_revisions_content`・`has_imageinfo_extmetadata` 存在記録と片側空の旧キャッシュ再取得強制 |
| `RC 5108258011` | [colab_dataset.py](../experiments/vision/colab_dataset.py)・[README.md](../experiments/vision/README.md) | `reconstruct-from-manifest` CLI の追加（`raw_file_sha256`・`rgb_sha256`・`oracles`・全対象マークルルート照合、パストラバーサル拒否） |

## 実行環境・画像再構成・凍結条件を記録する

- 実行環境: 利用者予約のブラウザ Colab `NVIDIA A100-SXM4-40GB`（総 VRAM `42,405,855,232` B、85%上限 `36,044,976,947` B、`bf16_native_supported=true`）、`Linux-6.6.159+-x86_64-with-glibc2.39`、Python `3.13.18`、PyTorch `2.14.1+cu130`（CUDA `13.0`）、Transformers `5.27.1`、NumPy `2.4.6`、Pillow `13.0.0`、`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
- セッション管理: ブラウザ側ランタイムを保持したまま別 MCP セッションで実行され、Stage D の全4成果物取得・SHA-256 照合後に作業用 MCP セッションのみが削除された（ブラウザ側ランタイム `runtime_count=1` を維持）
- 対象モデル・凍結事前登録: `google/gemma-4-12B-it`（revision `43c9d014b231474fa7212dbb48a762566c2b255d`、全7ファイル SHA-256 一致）、Stage C 凍結コミット `3739077f442ecf573e1c6fc8c7a7e8eb2fa0ee0c`（[preregistration_V5_receiver_input_pr6.md](preregistration_V5_receiver_input_pr6.md)、`prereg_sha256=03670f732ff23ad82e52363f92ca67c3d3e0710db478603d0072c5e3176c185d`）
- `reconstruct-from-manifest` 検証結果: `train`/`dev` は `768/768` 再構築（新規原画像 `256` 件、再利用 `0` 件、`dev_rgb_merkle_sha256` 全4課題一致）、`v5_eval` は `256/256` 再構築（新規原画像 `128` 件、再利用 `0` 件、`v5_eval_rgb_merkle_sha256` の `controlled_768=928173bbcb4f46dd1a8fc8157d87a5f0139a55a8b5992c42fe017471e3b2d7bc` および `natural_768=5655658b1dc7b76a900aed4aea8cbe05ef5df82a7dcbaf99b78f89921a42d816` 一致）
- 各段階の最大予約 VRAM（すべて85%上限 `36,044,976,947` B 以下）:
  - Stage A `preflight_768`: `32,075,939,840` B
  - Stage A `dev_start_check`（`gen8192`、`776` トークン生成）: `24,358,420,480` B
  - Stage B `extract-and-generate --signals-only`（`train`/`dev`、`256` 件）: `23,997,710,336` B（生成 `0` B）
  - Stage B `receiver-input-eval --split dev`（`eval_batch_size=4`、`recv_batch_size=4`）: `33,973,862,400` B（総 VRAM 比 `80.12%`）
  - Stage D `extract-and-generate --signals-only`（`v5_eval`、`128` 件）: `23,997,710,336` B（生成 `0` B）
  - Stage D `receiver-input-eval --split v5_eval`（`eval_batch_size=4`、`recv_batch_size=4`）: `24,356,323,328` B（総 VRAM 比 `57.44%`）

開始検査（`dev_start_check.json`）および `dev` 群の変換器学習前の詳細は [preregistration_V5_receiver_input_pr6.md](preregistration_V5_receiver_input_pr6.md) に記録されているため、以下では `v5_eval` との対照に必要な実測値のみを示す。

## 実測した結果を示す

### Step 1 自己埋め込み等価検査の結果を示す

Step 1 は、分割テンプレートへ B 自身のトークン埋め込みを注入した順伝播が分割 `input_ids` の順伝播を再現すること、および未分割テキストと BPE トークン列が一致することのみを検査する（16ベクトル圧縮や連続スロットの表現容量は対象外）。`dev`（`128` 枚・`512` 問・`2,048` シフト）および `v5_eval`（`128` 枚・`512` 問・`2,048` シフト）の双方で、以下の完全一致が確認された。

| 分割 | `bpe_token_identical_shifts` | 最大/平均ロジット差 | シフト回答一致 | 質問回答一致 | 未分割対自己埋め込み一致 | 各経路正答率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `dev` | `2,048/2,048` (`1.000000`) | `0.0` / `0.0` | `2,048/2,048` (`1.000000`) | `512/512` (`1.000000`) | `512/512` (`1.000000`) | `0.941406` |
| `v5_eval` | `2,048/2,048` (`1.000000`) | `0.0` / `0.0` | `2,048/2,048` (`1.000000`) | `512/512` (`1.000000`) | `512/512` (`1.000000`) | `0.943359` |

### Step 2 全10条件の実測値（`dev`・`v5_eval`）を示す

リッジ回帰予測器 `ridge_probe_gemma4_12b_controlled_768.pt` の SHA-256（`e4838b03f700bddfe147b69def8bc8dc741bd2388ac5eb1c197df59cb36fa21e`）は PR #5（`v5c_pr5`）とビット一致した。`v5_eval` の回帰指標も PR #5 と一致し、生値で `MAE=0.062387`・`R^2=0.845951`・`accuracy=0.949219`（丸め後 `MAE=0.062387`・`R^2=0.845951`・`accuracy=0.949219`、丸めによる首位変更 `0/512` 問・同点発生 `0/512` 問）であった。なお `dev` 群は早期停止（`patience=6`）と診断用の最良連続アーム選定にも用いられたため、`dev` 正答率は楽観的に偏る可能性がある。

下表に `v5_eval`（`128` 親・`512` 問・`2,048` シフト）の全10条件と `dev` 正答率の対照を示す。`pred16_*` は `4属性×4領域` の丸め後6桁予測スカラー値16個を指し、Qwen 第16層（`layer16_*`）とは区別する。

| 条件（`controlled_768`） | `dev` 正答率 | `v5_eval` 正答率 | `strict_valid` | `flip_rate` | `valid_top1` | `valid_mass` | `v5_eval` 属性別 (`red`/`bri`/`con`/`det`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `layer12_probe_direct_argmax` | `0.943359` | `0.949219` | `0.949219` | `0.000000` | `1.000000` | `1.000000` | `0.945312`/`0.906250`/`0.945312`/`1.000000` |
| `layer12_probe_rounded_6dec_argmax` | `0.943359` | `0.949219` | `0.949219` | `0.000000` | `1.000000` | `1.000000` | `0.945312`/`0.906250`/`0.945312`/`1.000000` |
| `pred16_text_to_b` | `0.941406` | `0.943359` | `0.943359` | `0.003255` | `1.000000` | `1.000000` | `0.929688`/`0.906250`/`0.937500`/`1.000000` |
| `pred16_self_embeds_to_b` | `0.941406` | `0.943359` | `0.943359` | `0.003255` | `1.000000` | `1.000000` | `0.929688`/`0.906250`/`0.937500`/`1.000000` |
| `pred16_mlp_slots_to_b` | `0.907227` | `0.912760` | `0.912760` | `0.089844` | `1.000000` | `0.999580` | `0.924479`/`0.843750`/`0.906250`/`0.976562` |
| `pred16_linear_slots_to_b` | `0.404297` | `0.416016` | `0.410156` | `0.690755` | `0.984375` | `0.985371` | `0.531250`/`0.328125`/`0.457031`/`0.347656` |
| `none_text` | `0.250000` | `0.250000` | `0.000000` | `0.833333` | `0.000000` | `0.001091` | `0.250000`/`0.250000`/`0.250000`/`0.250000` |
| `pred16_text_swapped` | `0.234375` | `0.244141` | `0.244141` | `0.003255` | `1.000000` | `1.000000` | `0.242188`/`0.226562`/`0.250000`/`0.257812` |
| `pred16_linear_slots_swapped` | `0.261719` | `0.244141` | `0.242188` | `0.690755` | `0.984375` | `0.985371` | `0.230469`/`0.238281`/`0.250000`/`0.257812` |
| `pred16_mlp_slots_swapped` | `0.234375` | `0.242188` | `0.242188` | `0.089844` | `1.000000` | `0.999580` | `0.242188`/`0.210938`/`0.242188`/`0.273438` |

`pred16_mlp_slots_to_b` は `pred16_linear_slots_to_b` を `v5_eval` で `+0.496745`（`+49.67` pt、`dev` では `+0.502930`）上回った（本差に対する事前登録済み対応付き CI は設定していない）。また `pred16_mlp_slots_to_b` は `mean_shift_accuracy=0.902100`、`p0_accuracy=0.913086` であった一方、`pred16_linear_slots_to_b` は `0.353190`、`0.367839` であった。

### 場面層別親事例対応ブートストラップ（`m=8`）の結果を示す

場面層別（`indoor=43`、`nature=42`、`street=43`）の親事例対応ブートストラップ（`50,000` 回、`seed=20261227`、`bonferroni_m=8`、両側 `95%` および `99.375%` Bonferroni CI）の結果を示す。

| 比較キー | 平均差 | 95% CI | 99.375% Bonferroni CI | `m=8` 判定 |
| --- | ---: | --- | --- | --- |
| `pred16_text_minus_self_embeds` | `+0.000000` | `[+0.000000, +0.000000]` | `[+0.000000, +0.000000]` | 差 `0`（完全一致） |
| `pred16_text_minus_linear_slots` | `+0.527344` | `[+0.480469, +0.574219]` | `[+0.461914, +0.590820]` | 正方向（`text > linear`） |
| `pred16_text_minus_mlp_slots` | `+0.030599` | `[+0.007812, +0.054688]` | `[-0.000651, +0.063802]` | 未判定（`0` をまたぐ） |
| `pred16_linear_slots_minus_none_text` | `+0.166016` | `[+0.121094, +0.211914]` | `[+0.104492, +0.231445]` | 正方向（`linear > none`） |
| `pred16_linear_slots_minus_swapped` | `+0.171875` | `[+0.125977, +0.218750]` | `[+0.108398, +0.236328]` | 正方向（`linear > swapped`） |
| `pred16_mlp_slots_minus_none_text` | `+0.662760` | `[+0.617188, +0.707031]` | `[+0.600260, +0.723307]` | 正方向（`mlp > none`） |
| `pred16_mlp_slots_minus_swapped` | `+0.670573` | `[+0.623047, +0.716797]` | `[+0.603516, +0.734375]` | 正方向（`mlp > swapped`） |
| `pred16_text_minus_text_swapped` | `+0.699219` | `[+0.654297, +0.742188]` | `[+0.636719, +0.757812]` | 正方向（`text > swapped`） |

### 変換器学習・プローブ一致・交換期待値の診断を示す

- 連続スロット変換器学習（`train` の8分割親非重複 OOF 丸め後予測値16個で学習し `dev` 損失で早期停止・選定、`scalar_embed_scale=61.967734`、`scaled_emb_rms=1.031678`）:
  - `linear16`: `1,044,480` パラメータ、`epochs_run=30`、`best_epoch=30`、`best_dev_loss=1.607145`、`train_loss_at_best_epoch=0.853562`、`final_train_loss=0.853562`
  - `mlp16_rms`: `7,927,952` パラメータ、`epochs_run=22`、`best_epoch=16`、`best_dev_loss=0.374358`、`train_loss_at_best_epoch=0.032104`、`final_train_loss=0.006753`、`slot_scale`（平均 `1.024053`、範囲 `[0.926438, 1.111947]`、初期 `1.031678`）
- 厳密均衡下（`latin_square_exact_32=true`）の全127他親留去交換期待値 `(32 - s_i) / 127`:
  - `pred16_text_to_b`: `0.244540`（実測 `0.943359`、交換実測 `0.244141`）
  - `pred16_mlp_slots_to_b`: `0.244781`（実測 `0.912760`、交換実測 `0.242188`）
  - `pred16_linear_slots_to_b`: `0.248693`（実測 `0.416016`、交換実測 `0.244141`）
- `layer12_probe_direct_argmax` 首位との一致率（質問単位 / シフト単位）:
  - `pred16_text_to_b`・`pred16_self_embeds_to_b`: 全体 `509/512`（`0.994141`）、プローブ正解時 `483/486`（`0.993827`）、不正解時 `26/26`（`1.000000`）、シフト `2,037/2,048`（`0.994629`）
  - `pred16_mlp_slots_to_b`: 全体 `466/512`（`0.910156`）、正解時 `455/486`（`0.936214`）、不正解時 `11/26`（`0.423077`）、シフト `1,836/2,048`（`0.896484`）
  - `pred16_linear_slots_to_b`: 全体 `211/512`（`0.412109`）、正解時 `204/486`（`0.419753`）、不正解時 `7/26`（`0.269231`）、シフト `709/2,048`（`0.346191`）

### 全体・属性別の予測象限および回答記号分布を示す

`pred16_*_swapped` の分布は全単射置換のため非交換の対応条件と同一である。以下では `v5_eval` の主要5条件と、凍結済み [transmitted_messages_eval.json](../results/vision/v5_colab/v5c_pr5/gemma4_12b/controlled_768/transmitted_messages_eval.json) から再集計した PR #5 の `④ decoder_layer12_4x4_linear` の全体・属性別分布を示す。

| 条件 | 属性 | `TL` | `TR` | `BL` | `BR` | `Q_tied` | `A` | `B` | `C` | `D` | `L_tied` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pred16_text_to_b`（`self_embeds` と同一） | 全体 | `126` | `123` | `131` | `132` | `0` | `511` | `511` | `514` | `512` | `0` |
| `pred16_text_to_b` | `redness` | `27` | `30` | `35` | `36` | `0` | `128` | `126` | `130` | `128` | `0` |
| `pred16_text_to_b` | `brightness` | `40` | `32` | `30` | `26` | `0` | `128` | `128` | `128` | `128` | `0` |
| `pred16_text_to_b` | `contrast` | `27` | `29` | `34` | `38` | `0` | `127` | `129` | `128` | `128` | `0` |
| `pred16_text_to_b` | `detail` | `32` | `32` | `32` | `32` | `0` | `128` | `128` | `128` | `128` | `0` |
| `pred16_mlp_slots_to_b` | 全体 | `134` | `131` | `125` | `121` | `1` | `480` | `539` | `524` | `493` | `12` |
| `pred16_mlp_slots_to_b` | `redness` | `32` | `34` | `28` | `33` | `1` | `124` | `137` | `128` | `118` | `5` |
| `pred16_mlp_slots_to_b` | `brightness` | `41` | `31` | `33` | `23` | `0` | `109` | `145` | `132` | `125` | `1` |
| `pred16_mlp_slots_to_b` | `contrast` | `28` | `32` | `32` | `36` | `0` | `120` | `129` | `135` | `124` | `4` |
| `pred16_mlp_slots_to_b` | `detail` | `33` | `34` | `32` | `29` | `0` | `127` | `128` | `129` | `126` | `2` |
| `pred16_linear_slots_to_b` | 全体 | `219` | `191` | `10` | `79` | `13` | `61` | `430` | `613` | `841` | `103` |
| `pred16_linear_slots_to_b` | `redness` | `29` | `54` | `7` | `35` | `3` | `26` | `97` | `247` | `111` | `31` |
| `pred16_linear_slots_to_b` | `brightness` | `20` | `102` | `0` | `4` | `2` | `8` | `108` | `129` | `252` | `15` |
| `pred16_linear_slots_to_b` | `contrast` | `66` | `21` | `1` | `36` | `4` | `7` | `109` | `142` | `227` | `27` |
| `pred16_linear_slots_to_b` | `detail` | `104` | `14` | `2` | `4` | `4` | `20` | `116` | `95` | `251` | `30` |
| `none_text` | 全体 | `128` | `384` | `0` | `0` | `0` | `0` | `640` | `0` | `1,280` | `128` |
| `none_text` | `redness` | `0` | `128` | `0` | `0` | `0` | `0` | `0` | `0` | `384` | `128` |
| `none_text` | `brightness` | `0` | `128` | `0` | `0` | `0` | `0` | `256` | `0` | `256` | `0` |
| `none_text` | `contrast` | `0` | `128` | `0` | `0` | `0` | `0` | `128` | `0` | `384` | `0` |
| `none_text` | `detail` | `128` | `0` | `0` | `0` | `0` | `0` | `256` | `0` | `256` | `0` |
| PR #5 `④ decoder_layer12_4x4_linear` | 全体 | `353` | `146` | `0` | `1` | `12` | `1` | `497` | `189` | `1,294` | `67` |
| PR #5 `④` | `redness` | `87` | `33` | `0` | `1` | `7` | `0` | `74` | `105` | `309` | `24` |
| PR #5 `④` | `brightness` | `12` | `112` | `0` | `0` | `4` | `0` | `92` | `78` | `327` | `15` |
| PR #5 `④` | `contrast` | `126` | `1` | `0` | `0` | `1` | `0` | `174` | `1` | `331` | `6` |
| PR #5 `④` | `detail` | `128` | `0` | `0` | `0` | `0` | `1` | `157` | `5` | `327` | `22` |

`pred16_linear_slots_to_b` では `BL=10/512`・`A=61/2,048`・`D=841/2,048` と偏りが強く、`none_text` および PR #5 の `④`（`detail` が `128/128`、`contrast` が `126/128` で `top_left` に崩壊）と同様の記号・象限偏りが部分的に残った。一方、`pred16_mlp_slots_to_b` では4象限（`121〜134`）と4選択肢記号（`480〜539`）の双方で均衡が回復された。

### 事後分析（受信側Bの得点には不算入）を示す

刺激構成の4属性単射制約（各属性の首位が互いに異なる4象限を占める）を事後に利用し、第12層リッジ回帰予測値の `4×4` 行列上で総和最大の24順列割当（`exact_max_sum_24_perm_bijection`）を算出した結果、`tied_images=0` のまま直接 argmax の `486/512`（`0.949219`）から `492/512`（`0.960938`、`+6` 問、`+0.011719`）へ変化した。属性別は `redness=124/128`（`0.968750`）、`brightness=120/128`（`0.937500`）、`contrast=121/128`（`0.945312`）、`detail=127/128`（`0.992188`）であった。この値は刺激制約を事後利用した診断であり、受信側Bの正答率には含まれない。

## 仮説を示す

- PR #5 で観測された `layer12_predicted_table_to_b`（`0.943359`、`966` wire B）と `decoder_layer12_4x4_linear`（`0.255859`、`122,880` BF16 B）の `68.75` pt 差は、`inputs_embeds` 注入機構自体の不具合（Step 1 で差 `0.0`）ではなく、凍結受信側Bの埋め込み多様体と位置別スロット表現への写像方法に起因する仮説と整合的である。
- アフィン線形変換器 `linear16`（`0.416016`、`best_dev_loss=1.607145`）が機会水準（`0.25`）を上回ったものの `BL`/`A` 偏りを残し、非線形 GELU MLP＋スロット単位 RMS 正規化＋学習可能スケールの `mlp16_rms`（`0.912760`、`best_dev_loss=0.374358`）がほぼ均衡した4象限・4記号分布へ達した点は、連続スロットの表現容量・非線形性・埋め込みノルム整合（`init_emb_rms=1.031678`）が凍結受信側Bの読解可能性を大きく左右する仮説と整合的である。

## 実験結果から判断できない範囲を示す

- `v5_eval`（`128` 親）は PR #5 で観測済みのデータ群であり、未見の確認用評価群ではないため、汎化性能の最終確定や正式なゲート判定はできない。
- PR #6 では中間の16次元リッジ回帰予測値（`pred16`）を連続スロット変換器の入力に用いたため、中間の教師あり16値予測を介さずに生の `decoder_layer12_4x4`（`[16, 3,840]`）から直接 `[16, 3,840]` へ写像する end-to-end 変換器でも同等の正答率が得られるかは判断できない。
- `linear16` は事前登録上限の `epochs_run=30`（`best_epoch=30`、26〜30エポックの `dev` 損失 `1.609682`→`1.607145`）で訓練損失が減少途中のまま終了したため、30エポックを超える学習や別最適化条件でのアフィン線形写像の上限は判断できない。
- `pred16_text_minus_mlp_slots` は Bonferroni `m=8` の 99.375% CI が `0` をまたぐため、テキスト表と `mlp16_rms` 連続スロットの優劣は未判定である。
- `controlled_768` の4属性単射刺激および単一の凍結モデル（`gemma4_12b`）を対象としたため、自然言語一般の表現容量上限、無加工自然写真、他モデル・別層、および人手による印象評価への一般化は判断できない。

## 未実施の計画を示す

- 段階1（新規未見データ上での直接変換器検証）: 過去の全 `v1〜v3` から重複排除した新規未見評価群と事前登録票を凍結したうえで、中間16値予測を介さない `decoder_layer12_4x4`（`[16, 3,840]`）→ 連続スロット `[16, 3,840]` の空間・RMS 整合・ボトルネック付き変換器を検証する。
- 段階2（`Qwen/Qwen3.8-27B` の同条件実行）: BF16 重み `55,563,006,776` B に対して85%上限を満たす `65,368,243,266` B 以上の VRAM を備える GPU を確保した段階で、相対1/4深さ（`layer16` / `decoder_layer16_4x4`、`4 * 16 == 64` は CPU テストで検証済み）の `receiver-input-eval` を実行する。
- 段階3（単射制約を外した自然言語容量検証）: 複数属性が同一の首位象限を共有し得る刺激と、送信メッセージ固定後に質問・対象領域を指定する課題で比較する。
- 段階4（双方向通信 V6 および人手印象評価）: 人間研究者が正式なゲート判定を行うまで保留を維持する。

## CPU 検証コマンドと成果物ハッシュを記録する

研究者は以下のコマンドで凍結済み `v5c_pr6` の CPU 照合（純粋 LF、マニフェスト・事前登録票・`dev_start_check.json`・`dev_receiver_input_selection.json`・`eval_parents.csv`・`receiver_input_eval_details.json` のバイト列 SHA-256 再計算、`extract_summary_v5_eval.json` の `prereg_sha256` 等メタ項目照合、管理外 `.pt` 2件の記録ハッシュ一致検査、`shift_logits` からの全シフト勝者・`avg_logit_winners`・`shift_letter_winners`・得点再計算、Step 1 一致数再計算、置換写像の全単射性、および8対ブートストラップ CI 再計算）を実行できる。

```sh
python -m experiments.vision.colab_v5 --verify results/vision/v5_colab/v5c_pr6/gemma4_12b/controlled_768/summary.json --manifest experiments/vision/v5_colab_v3_manifest.json
```

| ファイル | サイズ（B） | SHA-256 |
| --- | ---: | --- |
| [colab_v5.py](../experiments/vision/colab_v5.py) | `504,420` | `eb7119ab1d63fad36ec3a3414505cee3ac9a0c60749eaeb0da159f3ee88d9c31` |
| [colab_dataset.py](../experiments/vision/colab_dataset.py) | `267,005` | `b13b371105659891add247bfd79e34d7bfd7258467a3a9ccf5768d931995e47a` |
| [test_vision_colab.py](../tests/test_vision_colab.py) | `226,990` | `6bbce34e6ea8d1789de93307128b286b5ceb25472cb8affb2488b8e70fbd95d4` |
| [test_vision_colab_dataset_v3.py](../tests/test_vision_colab_dataset_v3.py) | `65,600` | `bef1a80eb575fa013a928f8935fe7b04e9e330b3539a50bcfa66b94e8d43c621` |
| [v5_colab_v3_manifest.json](../experiments/vision/v5_colab_v3_manifest.json) | `6,766,105` | `2abc5bc25142729623e4f2247abfc969a00eea3af69a05624912e37551caed0e` |
| [preregistration_V5_receiver_input_pr6.md](preregistration_V5_receiver_input_pr6.md) | `18,740` | `03670f732ff23ad82e52363f92ca67c3d3e0710db478603d0072c5e3176c185d` |
| [preflight_768.json](../results/vision/v5_colab/v5c_pr6/gemma4_12b/preflight_768.json) | `5,192` | `630bf8b02ef8da20955d8f44e1bd11ef3d955803bb2d81107059edc40cf24720` |
| [dev_start_check.json](../results/vision/v5_colab/v5c_pr6/gemma4_12b/dev_start_check.json) | `41,905` | `d6e345f063d7371862ebfe441f851f66e51e79a633f243e1b7a39e18f6ce592e` |
| [extract_summary_train_dev.json](../results/vision/v5_colab/v5c_pr6/gemma4_12b/controlled_768/extract_summary_train_dev.json) | `1,542` | `f3bd66c09b9312d26394992afe09e3c56c0069172ce914a2df9eadb858a617f7` |
| [dev_receiver_input_selection.json](../results/vision/v5_colab/v5c_pr6/gemma4_12b/controlled_768/dev_receiver_input_selection.json) | `65,009` | `d11502aaa3ef9e01c8caea9736bbe93acc9deca7a096f794ea8eae0f1380a95b` |
| [extract_summary_v5_eval.json](../results/vision/v5_colab/v5c_pr6/gemma4_12b/controlled_768/extract_summary_v5_eval.json) | `1,595` | `56e9d20f0da91f6a16d58c2a2e9302d7399514ecf1642f269e68120070b59f2d` |
| [summary.json](../results/vision/v5_colab/v5c_pr6/gemma4_12b/controlled_768/summary.json) | `147,256` | `adc4c6c04f3ecc789e32271b7c01b33e23ec82fa55b30b1f1c3f787a28936216` |
| [eval_parents.csv](../results/vision/v5_colab/v5c_pr6/gemma4_12b/controlled_768/eval_parents.csv) | `28,736` | `a9ff92c303b0ebb58fefa141df8a83011b1bd81f737f49721b81f2ec953e7cd2` |
| [receiver_input_eval_details.json](../results/vision/v5_colab/v5c_pr6/gemma4_12b/controlled_768/receiver_input_eval_details.json) | `10,124,166` | `d320330f28eef3b2709490545eb08b00d6a89631534f28d349c0d43db433c099` |

上表の [colab_dataset.py](../experiments/vision/colab_dataset.py) と [test_vision_colab_dataset_v3.py](../tests/test_vision_colab_dataset_v3.py) の2行は、オーナーレビュー `pullrequestreview-6577234190` の `RC 5111542220` 修正後の値を示す。Stage A/B/D 実行時コミット `b575fa36` 時点のハッシュは [preregistration_V5_receiver_input_pr6.md](preregistration_V5_receiver_input_pr6.md) に凍結されている。

- git 管理外の凍結キャッシュ（`dev_receiver_input_selection.json` および `summary.json` 照合済み）: `continuous_mappers_gemma4_12b_controlled_768.pt`（`35,895,799` B、`9580bda61fb8b92e88426492eb0c831f83a5b6cb2397ff17781f12647af0cb00`）、`ridge_probe_gemma4_12b_controlled_768.pt`（`63,922,211` B、`e4838b03f700bddfe147b69def8bc8dc741bd2388ac5eb1c197df59cb36fa21e`、PR #5 と同一）
