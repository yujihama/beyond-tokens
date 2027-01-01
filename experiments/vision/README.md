# ローカルVLMの画像処理と内部状態の読み出し・注入を検査する

この手順は、RTX 5060 TiでQwen3-VLの2Bと4Bを使った `V5-01`〜`V5-05` と、Google ColabでQwen3.8-27BとGemma 4-12Bを検証する `V5-06`〜`V5-10` を対象にしています。計画の詳細は[実証計画の16節と28節](../../docs/plan.md)を参照してください。`preflight.py` と `v5_study.py` のコマンドは新しい2モデルには対応していません。新しい2モデルには末尾の `colab_dataset.py` と `colab_v5.py` の手順を使います。

研究者は `preflight.py` で重みの照合、内部状態の抽出、画像内の位置と集計先の対応、Bへの16本の信号の入力を検査しました。実写真を使った試験では `dataset.py` と `v5_study.py` を使いました。開始条件を満たさなかったため、[事前登録票](../../records/preregistration_V5.md)に従って[実測結果](../../records/visual_v5_pr4.md)の判定を保留しました（`gate_verdict_allowed=false`）。

## 確認できた範囲を示す

| 検査 | Qwen3-VL-2B-Instruct | Qwen3-VL-4B-Instruct |
| --- | --- | --- |
| 配布版・ファイルのSHA-256 | [一覧](models.json)に固定し、重みを含む全10ファイルを照合しました（BF16重み `4,255,064,064` B）。 | 一覧に固定し、重み分割2個を含む全12ファイルを照合しました（BF16重み `8,875,631,616` B）。 |
| 448×448の画像の前処理 | `image_grid_thw=[1, 28, 28]`、画像196位置を含む214トークンでした。 | 同じ入力で画像196位置を含む214トークンでした。 |
| 内部状態の形状・DeepStack位置 | `vision_merger`・DeepStack 3出力・デコーダー28層とも `196×2,048`（`deepstack_visual_indexes=[5, 11, 17]`）。 | `vision_merger`・DeepStack 3出力・デコーダー36層とも `196×2,560`（`deepstack_visual_indexes=[5, 11, 17]`）。 |
| 学習済み重みでのCPU推論 | [CPUで1入力を検査しました。](../../records/vision_preflight_2b_cpu.json) | 未測定です。 |
| RTX 5060 Ti（CUDA）での推論・`V5-01` | [CUDAで検査しました。](../../records/vision_preflight_2b_cuda.json) | [CUDAで検査しました。](../../records/vision_preflight_4b_cuda.json) |
| CUDA最大予約VRAM（単一画像 / `V5-01` 全体） | `4,429,185,024` B / `4,429,185,024` B（総容量比 `25.90%`、85%上限比 `30.47%`）。 | `9,133,096,960` B / `9,133,096,960` B（総容量比 `53.40%`、85%上限比 `62.82%`）。 |
| 実写真での識別正答率・通信正答率・人間の印象評価 | `V5-03` `dev` `direct_image=0.329688`（開始条件を満たさず、不採用としました）。印象評価は未評価です。 | `V5-03` `dev` `direct_image=0.332031`（開始条件を満たさず判定を保留しました）。`V5-04`/`V5-05` は[実測報告](../../records/visual_v5_pr4.md)を参照してください。印象評価は未評価です。 |

RTX 5060 Ti の総容量は `17,102,864,384` B、85%上限（`limit_bytes`）は `14,537,434,726` B です。両モデルとも結合直後の視覚出力、DeepStack 3出力、デコーダー各層の画像位置で有限値（`torch.bfloat16`）が取得されました。入力画像はPR #3の計画書の先頭ページ（`image_sha256`: `cf89da112c01a94faeb4a03f64cd32609225d797c0938f9d3153f3ddf941cab2`）です。写真を見分ける能力はこの検査から判断できません。

## `V5-01` 空間プーリング・注入・画素特徴の検証結果を示す

`14×14` の統合グリッドは `cuts=(0, 3, 7, 10, 14)` で `4×4`（16スロット）へ平均プーリングされ、信号サイズは2Bで `65,536` B（`64 KiB`、`[16, 2048]`）、4Bで `81,920` B（`80 KiB`、`[16, 2560]`）となります。

Transformers `5.27.1` の `Qwen3VLModel` では、`inputs_embeds` 単独呼び出しで直前の画像推論の `model.model.rope_deltas`（`tensor([[-2]])`）が再利用される仕様上の持ち越しが確認されました（`--tiny` CPUで `identity_max_abs_logit_diff=5.96e-8`）。受信側Bの各呼び出し前に `model.model.rope_deltas = None` を設定し、テキスト専用の3次元 `position_ids` を明示的に渡すことで、`--tiny`、2B CUDA、4B CUDA のすべてで `identity_max_abs_logit_diff=0.0` が確認されました。

### 空間配置の対応を確認する

`--image` に依存しない合成テクスチャ（`8×8` チェッカーボードに輝度勾配を加え、四隅へ `96×96` の赤ブロックを配置）で `raw_pixel_values`、`deepstack_features[0]`、`vision_merger` の `pooler_output` のL2差分最大ビンが `[0, 3, 12, 15]` と厳密一致することが確認されました。一様黒背景に白ブロックを置いた診断では、2Bの `vision_merger` は `[7, 9, 4, 15]`（首位と次点の差 `0.0064〜0.3403`）であり、期待値 `[0, 3, 12, 15]` と3か所で一致しませんでした（参考記録として保存）。模様の少ない一様背景における 2B 結合後出力の位置対応の仕組みは、この検査から判断できません。

| モデル | 合成テクスチャ `raw` / `ds0` / `merger` 最大ビン（`merger` 差） | 一様黒背景 `raw` / `ds0` / `merger` 最大ビン（`merger` 差） |
| --- | --- | --- |
| 2B | `[0, 3, 12, 15]` / `[0, 3, 12, 15]` / `[0, 3, 12, 15]`（`[6.0539, 9.8626, 8.9280, 13.4153]`） | `[0, 3, 12, 15]` / `[0, 3, 12, 15]` / `[7, 9, 4, 15]`（`[0.1742, 0.0064, 0.2804, 0.3403]`） |
| 4B | `[0, 3, 12, 15]` / `[0, 3, 12, 15]` / `[0, 3, 12, 15]`（`[18.2325, 17.9599, 10.1117, 13.8869]`） | `[0, 3, 12, 15]` / `[0, 3, 12, 15]` / `[0, 3, 12, 15]`（`[0.0665, 5.5155, 0.8318, 3.8974]`） |

### テキスト専用受信側Bへの16スロット注入と16節の画素特徴オラクルを確認する

`slot_token_id=32`、`n_slots=16`、`receiver_tokens=34`、`swapped_candidate_index=1` の条件で、全値有限（`all_finite=true`）と零入力・入替入力に対するロジット変化が確認されました。注入処理はモジュール関数 `inject_slots(base_emb, slot_start, slot_end, signal)` に切り出され、元のスロット値を再注入した恒等性検査（`reinjected_base == base_emb`）に加え、BF16 で厳密表現できる相異なる値を使った検査でスロット前後の接頭・接尾トークンが保持され、スロット位置に値が正しく書き込まれることが確認されます。

| モデル | 抽出デコーダー層 | `identity` 差 | `vm` 対零差 | `vm` 対入替差 | `decoder_4layer` 対零差 | `decoder_4layer` 対入替差 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2B | `[7, 14, 21, 28]` | `0.0` | `3.1640625` | `1.703125` | `7.9375` | `6.703125` |
| 4B | `[9, 18, 27, 36]` | `0.0` | `1.875` | `4.8125` | `8.375` | `5.25` |

検査用PNGに対する16節4象限画素特徴オラクル（`quadrant_pixel_features`、NumPy・整数キーによる厳密な順位と同点判定）では、`redness=bottom_right`、`brightness=bottom_right`、`contrast=top_right`、`detail=top_left` が同点なし（`tie=false`）で算出されました。保存済み `vision_preflight_{2b,4b}_cuda.json` の `input_image_quadrant_features_preflight_only` における浮動小数点値は `R1-A1` の整数和除算順序へ変更される前に記録された値であり、現行実装との差は `1.2e-16` 以内（実測最大差 `1.110e-16`）で、4特徴すべての `argmax` と `tie=false` が一致しています。これは前処理検査用PNGに対するオラクル動作確認であり、実写真データセットでの識別正答率ではありません。同一画像・同一信号で尋ねる特徴だけを切り替えたときに正解象限が変わる質問対を検査する補助関数として、`build_four_way_decoupled_stimulus()`（4特徴を分離した6組の逆正解対を持ち、単一特徴・定数象限の基準率は `0.25`／`0.0`、正解オラクルは `1.0`／`1.0`）および `evaluate_same_image_feature_contrasts(oracles, predictions=None)` が追加されました。`evaluate_same_image_feature_contrasts` は `constant_quadrant_accuracy` と、質問を無視する全規則の上界（画像ごとの最頻正解象限を選ぶ割合）としての `best_question_blind_accuracy` を返します。

## 実行環境を用意する

実行時に外部のモデルは取得されません。研究者は[2B](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct/tree/89644892e4d85e24eaac8bacfd4f463576704203)または[4B](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct/tree/ebb281ec70b05090aa6165b016eac8ec08e71b17)の固定版を、モデルごとに別のディレクトリに用意します。モデル選定の基準に合わせ、量子化していないBF16のsafetensorsを使います。モデル本体はこのリポジトリに含めません。

CPUでの2B実測にはPython 3.12.16、PyTorch 2.9.1+cpu、torchvision 0.24.1+cpu、Transformers 5.27.1、Pillow 13.0.0を使いました。CUDAでの2B・4B実測にはPython 3.13.12、PyTorch 2.11.0+cu128、torchvision 0.26.0+cu128、CUDA 12.8、Transformers 5.27.1、Pillow 13.0.0、NVIDIA GeForce RTX 5060 Ti を使いました。画像入力の検査にはsafetensorsも必要です。内部状態の戻り値をそろえるため、検査コードはTransformers 5.27.1を指定しています。

リポジトリのルートで、実行したいコマンドを選んでください。モデルのパスと入力画像のパスは手元の保存先に置き換えます。

### 重みを取得する前に処理を検査する

```sh
python -m experiments.vision.preflight --tiny
```

小規模なランダム重みで、視覚特徴の位置と形状、`V5-01` 空間配置・注入が検査されます。正答率の評価には使いません。

### ファイルとメモリの上限を照合する

```sh
python -m experiments.vision.preflight --model-dir /models/qwen3-vl-2b --vram-bytes 17102864384
```

この検査にはモデル一式とPythonが必要です。重みの容量だけで指定容量の85%を超える場合、検査は中止されます。設定、重み、画像処理、トークナイザーの欠損やハッシュの不一致、シンボリックリンク、許可外のトップレベルファイル、`.cache/` 内の不要な重み・設定・テンプレートファイルがあれば読み込みは拒否されます。

### 画像1枚から内部状態を取り出し、`V5-01` を検査する

```sh
mkdir -p runs
python -m experiments.vision.preflight --model-dir /models/qwen3-vl-2b --image input.png --out runs/vision_preflight_2b_cuda.json
python -m experiments.vision.preflight --model-dir /models/qwen3-vl-2b --cpu-image input.png
```

`--out` は親ディレクトリが存在していることを要求するため、Windows 環境を含め事前に `runs` ディレクトリを作成してください（PowerShell では `New-Item -ItemType Directory -Force runs`）。保存済みの実測記録は[2B CUDA記録](../../records/vision_preflight_2b_cuda.json)と[4B CUDA記録](../../records/vision_preflight_4b_cuda.json)にあります。最初のコマンドではCUDAで実行します。`_load_resized_rgb` は高ビット深度・浮動小数・アルファ付き・透過付きモードを拒否し、`ImageOps.exif_transpose` 前に `src.tile` の生モード（16-bit RGB／グレースケールの `RGB;16B`・`I;16` など、`"16"`・`"32"`・`"F"` を含むもの）と TIFF `BitsPerSample`（`tag_v2.get(258)`）、EXIF `ColorSpace`、および `icc_profile` を取得します。埋め込みICCプロファイルはキー存在と値の真偽を分けて検査され（`None`・非bytes・空 bytes の切り詰め／空 ICC は `exif_transpose` 前後で `ValueError` として拒否）、有効な埋め込み ICC はリサイズ前に `ImageCms.profileToProfile` でsRGBへ変換されます（壊れたICCも `ValueError`）。ICCなしの `CMYK` 画像（`exif_transpose` 後判定）およびICCなしでsRGB以外を示すEXIF `ColorSpace` を持つ画像は拒否され、非sRGB EXIF `ColorSpace` を持たないタグなし8-bit `RGB`/`L`/`P` 画像はsRGBとして扱われます。リサイズ後に `icc_profile` は除去され、同じ変換済みRGB `448×448` 画像が正解オラクルとモデル前処理の双方に渡されます。モデル読み込みでは `trust_remote_code=False` が明示されます。GPUの実容量を使って重みを事前検査し、画像1枚の処理後に `single_image_peak_reserved_bytes` が85%上限を超えた場合は `V5-01` 検証前に停止します。`V5-01` 検証後にも最大予約VRAMが85%上限を超えていないか検査されます。2番目はCPU用で、VRAM測定値はありません。結果は常に標準出力へJSON（`ensure_ascii=False, allow_nan=False`）として出力されます。`--out` を指定した場合は、`image_smoke` および `gpu_lock` 取得前に空パス、既存ファイル・シンボリックリンク（`FileExistsError`）、存在しない親ディレクトリ（`FileNotFoundError`）、およびハードリンク非対応保存先（`OSError`）が拒否されます。ハードリンク非対応の保存先では部分ファイルを残さず事前停止し、保存時には標準出力の後に一時ファイルから `os.link` だけでLF改行のJSONが原子的に公開されます。

### `V5-02`〜`V5-05` を再現・照合する

初回の[マニフェスト](v5_manifest.json)と `v5_study.py` の主要サブコマンド、および[集計結果](../../results/vision/v5_study/v5_summary.json)をCPUで検証するコマンドを示します。処理済み画像とキャッシュはGitに含めていません。凍結済みの記録を上書きしないよう、新規に再実行する場合は作業用の `--out-dir` と `--prereg-path` のコピーを指定します。評価群の抽出時には、事前登録票と開発群の出力先にある `dev_selection.json` が参照されます。

#### 新規に再実行する

```sh
python -m experiments.vision.v5_study --stage start-check --manifest experiments/vision/v5_manifest.json --image-dir <processed_448_dir> --cache-dir <run_cache_dir> --out-dir runs/v5_study_repro
python -m experiments.vision.v5_study --stage extract-and-generate --model-key 4b --splits train dev --manifest experiments/vision/v5_manifest.json --image-dir <processed_448_dir> --cache-dir <run_cache_dir> --out-dir runs/v5_study_repro
python -m experiments.vision.v5_study --stage train-and-eval --model-key 4b --split dev --manifest experiments/vision/v5_manifest.json --image-dir <processed_448_dir> --cache-dir <run_cache_dir> --out-dir runs/v5_study_repro
python -m experiments.vision.v5_study --stage extract-and-generate --model-key 4b --splits v5_eval --prereg-path runs/preregistration_V5_repro.md --manifest experiments/vision/v5_manifest.json --image-dir <processed_448_dir> --cache-dir <run_cache_dir> --out-dir runs/v5_study_repro
python -m experiments.vision.v5_study --stage train-and-eval --model-key 4b --split v5_eval --prereg-path runs/preregistration_V5_repro.md --manifest experiments/vision/v5_manifest.json --image-dir <processed_448_dir> --cache-dir <run_cache_dir> --out-dir runs/v5_study_repro
```

#### 凍結済みの記録をCPUで照合する

```sh
python -m experiments.vision.v5_study --verify results/vision/v5_study/v5_summary.json --manifest experiments/vision/v5_manifest.json
```

`v5_eval` に対する `structured_ja` 生成は `dev` で `512` トークン以下の終了が `0/160` 件だったため2段階スケジュール `[[8, 2048, 2], [1, 8192, 3]]` を使用し、長文推論には `StaticCache` と512トークン分割 prefill、および `_cuda_clearCublasWorkspaces()` を適用します。`v5_eval` 側の抽出要約は事前登録ハッシュ保護のため [extract_summary_4b_v5_eval.json](../../results/vision/v5_study/extract_summary_4b_v5_eval.json) として別名保存しています。

Owner Review #3 への対応として、凍結済みの初回 V5 成果物（11ファイル不変）とローカルの `run_cache/4b/` に対する事後診断を [v5_posthoc_diagnostics.json](../../results/vision/v5_study/v5_posthoc_diagnostics.json)（`gate_verdict_allowed=false`、`allow_legacy_missing=True` で旧キャッシュを読込）に保存しました。`v5_study.py` には、プロンプト末尾一致による抽出位置特定（`resolve_post_image_tail_indices`）、符号付き赤み（`-1〜1`）を含む参照なし一意勝者回復（`audit_japanese_text_winner_recovery`）、送信生成長と受信本文トークン長の分離、質問のみ事前分布規則（`evaluate_question_prior_baseline`）、4×4均等マクロ平均（`compute_feature_quadrant_balanced_accuracy`）、および事前登録票・`dev_selection.json`・変換器ハッシュを照合する `verify_v5_summary` を実装しました。オーナーレビュー #4 への対応として、`audit_japanese_text_winner_recovery` を正規特徴注釈の優先・節単位最上級・負極性除外へ更新しました。`verify_v5_summary` では、`--manifest` 指定時に `v5_eval` の重複なしと `(parent_id, stratum)` 一致が検査されます。数値の詳細は[実測報告](../../records/visual_v5_pr4.md)を参照してください。

### 検査用画像を再現する

実験担当者はPR #3のPDFを次のように変換しました。2B CPU記録ではPyMuPDF 1.26.6、今回のCUDA記録ではPyMuPDF 1.28.7系から同じSHA-256（`cf89da112c01a94faeb4a03f64cd32609225d797c0938f9d3153f3ddf941cab2`）が得られました。生成先には未使用のファイル名を指定します。実行後、上のコマンドでこの画像を指定し、記録の `image_sha256` と照合できます。

```python
import subprocess
from pathlib import Path
import fitz

src = "a9a1368ff2ae3033fbb35837629efc206f3c0cca:docs/Signal_Research_Plan.pdf"
data = subprocess.check_output(["git", "show", src])
with fitz.open(stream=data, filetype="pdf") as doc:
    pixels = doc[0].get_pixmap(matrix=fitz.Matrix(0.83, 0.83))
    with Path("input.png").open("xb") as out:
        out.write(pixels.tobytes("png"))
```

## Google Colab（`V5-06`〜`V5-10`）の構成とコマンドを示す

研究者は[models_colab.json](models_colab.json)で `google/gemma-4-12B-it`（`43c9d014b231474fa7212dbb48a762566c2b255d`）と `Qwen/Qwen3.8-27B`（`37561816e66b5b9153b1b64c10968c18c1e6f4a0`）の配布版、重みファイルサイズ、抽出層、画像グリッド、およびプロンプト末尾トークンIDを固定しました。データセットは[colab_dataset.py](colab_dataset.py)の `fetch` と `build --stimulus-version v1|v2`（既定は `v1`）で作成されます。`v1` の[v5_colab_manifest.json](v5_colab_manifest.json)と[dataset_audit.json](../../results/vision/v5_colab/dataset_audit.json)は凍結保存され、`v2` の[v5_colab_v2_manifest.json](v5_colab_v2_manifest.json)と[dataset_audit_v2.json](../../results/vision/v5_colab/dataset_audit_v2.json)（`gate_verdict_allowed=false`）は `v5c_r1` 開発群の失敗だけを踏まえた刺激改訂版です。両版とも新規416親事例を収録しており、初回 V5（384親事例・576画像）に対して構築時の自動検査（`wikimedia_pageid`、正規化ファイル名、ファイル SHA-256、16次元知覚特徴の閾値）で重複が検出されませんでした。Wikimedia Commons の `Other versions` クロップ関係と博物館収蔵番号の事後監査、および除外条件別の再集計結果は[実測報告](../../records/visual_v5_colab_pr4.md)と[posthoc_diagnostics.json](../../results/vision/v5_colab/v5c_r2/gemma4_12b/controlled_768/posthoc_diagnostics.json)を参照してください。

[colab_v5.py](colab_v5.py)は `--stage` として `preflight`、`start-check`、`extract-and-generate`、`train-and-eval`、`emit-payload` を提供し、CPU検証用に `--verify` を提供します。`extract-and-generate` ではパディングなしバッチ生成の `--gen-batch-size`、`train-and-eval` では参照する生成バッチ構成をそろえる `--gen-batch-size` と受信側バッチ評価の `--eval-batch-size`（既定はいずれも `1`）を指定できます。`v5_eval` を扱う実行では、LF 改行の事前登録票を `--prereg-path` で指定する必要があります（凍結記録をリポジトリに保存する場合は、`--verify` が別環境でも解決できるようリポジトリ相対パスを使います）。なお `vram_probe.json`、`batch_smoke.json`、`eval_reference_ceilings.json`、および `provisioning_status.json` は `colab_v5.py` の `--stage` サブコマンドではなく、Colab 実行時の補助スクリプトで各実験ディレクトリへ生成されます。

オーナーレビュー #4 の修正後、`colab_v5.py` の `--verify` では `--manifest` の指定が必須となり（未指定時は引数エラーで停止）、`eval_parents.csv` と `v5_eval` マニフェストの `(parent_id, stratum, tier)` 完全一致および重複なし、`dev_start_check.json` の SHA-256 とメタデータ（`protocol`、`exp_id`、`model_key`、`manifest_sha256`、`task`、`gate_verdict_allowed=false`）の照合、ならびに `start_conditions_met` の厳密な bool 型検査が行われます。`extract-and-generate` と `train-and-eval` では、固定バッチ分割（各行に `actual_gen_batch_size` と `gen_batch_child_ids`、`extract_summary_*.json` に `actual_gen_batch_sizes` を記録）と中断バッチの原子再実行、日本語採点チェックポイント `s3_*.json` への `ja_arm_input_sha256`・`ja_scorer_version` 結合と `s4_*_embed_linear.pt` への `ja_embed_input_sha256` 結合、および各チェックポイント・`adapters.pt`・最終要約の保存前 VRAM 上限検査と `step_peak_reserved_bytes` の再開をまたぐ最大値集約が実施されます。`step_peak_reserved_bytes` を持たない修正前チェックポイントは再開時に再計算対象として扱われ、上限超過または不正値を持つチェックポイントは拒否されます。

凍結済みの記録を上書きしないよう、新規の再現実行では作業用の `--out-dir`・`--prereg-path`（および再構築する場合は `--manifest-out`・`--audit-out`）を指定します。生画像キャッシュを用意するため、`colab_dataset.py` の `fetch --cache-root /content/colab_v5_images` を実行するか、取得済みの `raw_candidates.json` と `raw/` を `/content/colab_v5_images` 配下に配置します。`build --stimulus-version v2` は、既定では生画像を `~/.cache/beyond-tokens-vision-data/colab_v5/raw` から参照するため、後続コマンドの `--image-dir /content/colab_v5_images` と出力先をそろえつつ取得済み生画像を使う場合は `--cache-root /content/colab_v5_images` と `--raw-cache-root /content/colab_v5_images/raw` の双方を指定します。`dev` の `--eval-batch-size <N>` は利用環境のメモリ上限に合わせ、`v5_eval` では `4` を指定します。

#### 新規に再実行する

```sh
python -m experiments.vision.colab_dataset fetch --cache-root /content/colab_v5_images
python -m experiments.vision.colab_dataset build --stimulus-version v2 --cache-root /content/colab_v5_images --raw-cache-root /content/colab_v5_images/raw --source-manifest experiments/vision/v5_colab_manifest.json --manifest-out /content/runs/v5_colab_v2_manifest.json --audit-out /content/runs/dataset_audit_v2.json --skip-tarballs
python -m experiments.vision.colab_v5 --stage preflight --exp-id v5c_r2 --model-key gemma4_12b --model-dir /content/models/gemma4_12b --manifest /content/runs/v5_colab_v2_manifest.json --out-dir /content/runs/v5_colab
python -m experiments.vision.colab_v5 --stage start-check --exp-id v5c_r2 --model-key gemma4_12b --model-dir /content/models/gemma4_12b --manifest /content/runs/v5_colab_v2_manifest.json --image-dir /content/colab_v5_images --out-dir /content/runs/v5_colab
python -m experiments.vision.colab_v5 --stage extract-and-generate --exp-id v5c_r2 --model-key gemma4_12b --model-dir /content/models/gemma4_12b --task controlled_768 --splits train dev --gen-batch-size 4 --manifest /content/runs/v5_colab_v2_manifest.json --image-dir /content/colab_v5_images --cache-dir /content/bt_cache --out-dir /content/runs/v5_colab
python -m experiments.vision.colab_v5 --stage train-and-eval --exp-id v5c_r2 --model-key gemma4_12b --model-dir /content/models/gemma4_12b --task controlled_768 --split dev --gen-batch-size 4 --eval-batch-size <N> --manifest /content/runs/v5_colab_v2_manifest.json --image-dir /content/colab_v5_images --cache-dir /content/bt_cache --out-dir /content/runs/v5_colab
```

`dev` 段階の完了後、`v5_eval` を開く前に研究者は作業用の事前登録票（`/content/runs/preregistration_V5_colab_repro.md`、LF 改行）へ次の項目を記入します。いずれかが欠けている場合や一致しない場合、`--verify` による照合が拒否されます。

- `dev_start_check.json` の SHA-256
- `dev_selection.json` の SHA-256
- 凍結した `adapters_<model_key>_<task>.pt` の SHA-256
- `dev` で選択された5つのアーム名（`best_1layer_key`、`best_decoder_arm`、`best_decoder_swapped_arm`、`best_ja_arm`、`best_ja_embed_arm`）
- 比較数の宣言（`num_adopted_pairs=<K>`、`bonferroni_m=<3*K>`。`v5c_r2` では `num_adopted_pairs=2`、`bonferroni_m=6`）

事前登録票への記入を終えた後、`v5_eval` の抽出と評価を実行します（`<K>` には宣言値と同じ `--num-adopted-pairs` を指定します）。

```sh
python -m experiments.vision.colab_v5 --stage extract-and-generate --exp-id v5c_r2 --model-key gemma4_12b --model-dir /content/models/gemma4_12b --task controlled_768 --splits v5_eval --prereg-path /content/runs/preregistration_V5_colab_repro.md --gen-batch-size 4 --manifest /content/runs/v5_colab_v2_manifest.json --image-dir /content/colab_v5_images --cache-dir /content/bt_cache --out-dir /content/runs/v5_colab
python -m experiments.vision.colab_v5 --stage train-and-eval --exp-id v5c_r2 --model-key gemma4_12b --model-dir /content/models/gemma4_12b --task controlled_768 --split v5_eval --prereg-path /content/runs/preregistration_V5_colab_repro.md --num-adopted-pairs 2 --gen-batch-size 4 --eval-batch-size 4 --manifest /content/runs/v5_colab_v2_manifest.json --image-dir /content/colab_v5_images --cache-dir /content/bt_cache --out-dir /content/runs/v5_colab
```

#### 凍結済みの記録をCPUで照合する

```sh
python -m experiments.vision.colab_v5 --verify results/vision/v5_colab/v5c_r2/gemma4_12b/controlled_768/summary.json --manifest experiments/vision/v5_colab_v2_manifest.json
```

`v5c_r1`（`v1`）の開発群記録では `gemma4_12b` と `qwen38_27b` の双方とも不採用となりました（[gemma4_12b](../../results/vision/v5_colab/v5c_r1/gemma4_12b/dev_start_check.json)、[qwen38_27b](../../results/vision/v5_colab/v5c_r1/qwen38_27b/dev_start_check.json)）。`v5c_r2`（`v2`）では `gemma4_12b` の `controlled_768` が開始条件を満たし（[dev_start_check.json](../../results/vision/v5_colab/v5c_r2/gemma4_12b/dev_start_check.json)）、凍結済み[事前登録票](../../records/preregistration_V5_colab.md)に沿って `v5_eval` の評価（[実測報告](../../records/visual_v5_colab_pr4.md)、[summary.json](../../results/vision/v5_colab/v5c_r2/gemma4_12b/controlled_768/summary.json)、[posthoc_diagnostics.json](../../results/vision/v5_colab/v5c_r2/gemma4_12b/controlled_768/posthoc_diagnostics.json)）まで完了しましたが、V6 移行資格の条件を満たしませんでした（`eligible_for_v6=false`）。`qwen38_27b` の `v5c_r2` は80GB級GPUを確保できなかったため未評価です（`unassessed_gpu_unavailable`、[provisioning_status.json](../../results/vision/v5_colab/v5c_r2/qwen38_27b/provisioning_status.json)）。本節の各記録には `gate_verdict_allowed=false` が付与されており、単独でゲート判定を確定しません。

### PR #5 ボトルネック段階比較（`v3` / `bottleneck-compare`）を再現する

分割前に Wikimedia Commons API の `other versions`・博物館収蔵番号・シリーズ語幹・近接 `pageid` の重複を排除した凍結済み `v3` マニフェスト[v5_colab_v3_manifest.json](v5_colab_v3_manifest.json)と監査結果[dataset_audit_v3.json](../../results/vision/v5_colab/dataset_audit_v3.json)（`gate_verdict_allowed=false`）は、PR #5（[事前登録票](../../records/preregistration_V5_bottleneck_pr5.md)、[実測報告](../../records/visual_v5_bottleneck_pr5.md)、[外部レビュー対応記録](../../records/reviews/pr5_triage.md)）の基準入力です。`bottleneck-compare` サブコマンドでは、チェックポイントメタデータへの `post_image_tail_sha256` 結合（H1）、読み込み済み `messages.jsonl` および `signals/*.pt` の `step_peak_reserved_bytes` 検査（H2。欠落時は `ValueError`、不正値または上限超過時は `RuntimeError`）、`--force-diagnostic` 指定時を含む `v5_eval` での `dev_start_check.json` 必須検査（H3b）、説明否定・並列象限表現・副次 `も` 節境界へ対応した `JA_SCORER_VERSION = "ja_winner_recovery_v6"`（F1・Round 1 補助修正）、ならびに事前登録票の `ridge_alpha`・`gen_batch_size`・`eval_batch_size` 照合（Round 1 強化）が適用されます。

#### 凍結済み `v5_colab_v3_manifest.json` を使って GPU 評価を再現する

PR #5 オーナーレビューで指摘された6件（`RC 5108257984`、`5108257990`、`5108257993`、`5108258000`、`5108258006`、`5108258011`）への対応として、PR #6 で次の検証処理と復元コマンドが適用されます。

- 抽出層の相対1/4深さ整合（`RC 5108257984`）: `gemma4_12b`（全48層の `layer12` / `decoder_layer12_4x4`）と `qwen38_27b`（全64層の `layer16` / `decoder_layer16_4x4`）の参照層統一および未対応構成での事前停止
- 抽出前の事前登録票結合（`RC 5108257990`）: 抽出前の `eval_batch_size` 正値・一意宣言検査、および比較開始時・`--verify` 時の `extract_summary_v5_eval.json["prereg_sha256"]` 照合
- `--verify` の完全性と得点照合（`RC 5108257993`）: 各（画像・属性）での全条件揃い確認、受信側B回答条件での4シフト記録必須化、および単独首位予測と得点の再計算照合
- 受信側Bトークン列ハッシュ（`RC 5108258000`）: 4属性×4配置の入力ID列とスロット挿入範囲のキャッシュキー化による、受信側指示文変更時の学習済み変換器と採点結果の再計算強制
- Commons メタデータキャッシュ検証（`RC 5108258006`）: `schema_version=2` 形式での `revisions`・`imageinfo.extmetadata` 必須項目の存在記録および取得失敗・空欄の判別
- 凍結画像の復元 CLI（`RC 5108258011`）: 下の復元手順を参照

研究者は凍結済み `experiments/vision/v5_colab_v3_manifest.json` を使い、`colab_dataset.py` の `reconstruct-from-manifest` で `/content/colab_v5_images` 配下へ画像を再構成します。既存の出力 PNG を再利用する高速経路では `rgb_sha256` と `oracles` が照合され、原画像から再生成する場合には `raw_file_sha256` も照合されたうえで、完了した分割・課題ごとに `dev_rgb_merkle_sha256` または `v5_eval_rgb_merkle_sha256` が検証されます。収録 `1,088` エントリー中 `974` 件が `download_kind=thumb_1024` の外部 URL を参照し、配信元のバイト列が変化する可能性があるため、再現時はローカルの原画像キャッシュを `--raw-cache-dirs` で指定する手順を推奨します。対象分割や課題を絞る場合は `--splits`・`--tasks`、不足原画像の自動取得を禁止する場合は `--no-fetch-missing-raw` を指定します。再構成後、次の順で実行します。

```sh
python -m experiments.vision.colab_dataset reconstruct-from-manifest --manifest experiments/vision/v5_colab_v3_manifest.json --cache-root /content/colab_v5_images --splits train dev
python -m experiments.vision.colab_v5 --stage preflight --exp-id v5c_pr5 --model-key gemma4_12b --model-dir /content/models/gemma4_12b --manifest experiments/vision/v5_colab_v3_manifest.json --out-dir /content/runs/v5_colab
python -m experiments.vision.colab_v5 --stage start-check --exp-id v5c_pr5 --model-key gemma4_12b --model-dir /content/models/gemma4_12b --manifest experiments/vision/v5_colab_v3_manifest.json --image-dir /content/colab_v5_images --out-dir /content/runs/v5_colab
python -m experiments.vision.colab_v5 --stage extract-and-generate --exp-id v5c_pr5 --model-key gemma4_12b --model-dir /content/models/gemma4_12b --task controlled_768 --splits train dev --gen-batch-size 4 --manifest experiments/vision/v5_colab_v3_manifest.json --image-dir /content/colab_v5_images --cache-dir /content/bt_cache --out-dir /content/runs/v5_colab
python -m experiments.vision.colab_v5 --stage print-derangement-sha --manifest experiments/vision/v5_colab_v3_manifest.json --task controlled_768 --split v5_eval --derangement-seed 20261231
python -m experiments.vision.colab_v5 --stage bottleneck-compare --exp-id v5c_pr5 --model-key gemma4_12b --model-dir /content/models/gemma4_12b --manifest experiments/vision/v5_colab_v3_manifest.json --out-dir /content/runs/v5_colab --cache-dir /content/bt_cache --task controlled_768 --split dev --eval-batch-size 4 --gen-batch-size 4 --derangement-seed 20261231 --ridge-alpha 1.0
```

`dev` 段階の完了後、`v5_eval` を開く前に研究者は作業用の事前登録票（LF 改行）へ次の項目を記入します。

- `manifest_sha256`、`dev_start_check.json` の SHA-256、`dev_bottleneck_selection.json` の SHA-256
- 凍結した `adapters_bottleneck_<model_key>_<task>.pt` および `ridge_probe_<model_key>_<task>.pt` の SHA-256
- `ridge_alpha=1.0`、`gen_batch_size=4`、`eval_batch_size=4`
- `derangement_seed=20261231` と `derangement_map_sha256`
- 丸め規則（`ja_6dec_half_even_signed`）および比較数（`bonferroni_m=10`）
- 対象8アーム名（`layer12_probe_direct_argmax`、`layer12_predicted_table_to_b`、`oracle_numeric_table_to_b`、`decoder_layer12_4x4_linear`、`structured_ja_2048`、`none_text`、`decoder_layer12_4x4_swapped`、`layer12_predicted_table_swapped`）

記入後、`v5_eval` の抽出・生成（`--prereq-mode bottleneck`）、比較評価、および CPU 照合を実行します。`summary.json` の `schema_version` が `"colab_v5_bottleneck_v1"` である場合、`--verify` により `verify_bottleneck_summary` へ自動で振り分けられます。

```sh
python -m experiments.vision.colab_dataset reconstruct-from-manifest --manifest experiments/vision/v5_colab_v3_manifest.json --cache-root /content/colab_v5_images --splits v5_eval
python -m experiments.vision.colab_v5 --stage extract-and-generate --exp-id v5c_pr5 --model-key gemma4_12b --model-dir /content/models/gemma4_12b --task controlled_768 --splits v5_eval --prereq-mode bottleneck --prereg-path /content/runs/preregistration_V5_bottleneck_repro.md --gen-batch-size 4 --derangement-seed 20261231 --manifest experiments/vision/v5_colab_v3_manifest.json --image-dir /content/colab_v5_images --cache-dir /content/bt_cache --out-dir /content/runs/v5_colab
python -m experiments.vision.colab_v5 --stage bottleneck-compare --exp-id v5c_pr5 --model-key gemma4_12b --model-dir /content/models/gemma4_12b --manifest experiments/vision/v5_colab_v3_manifest.json --out-dir /content/runs/v5_colab --cache-dir /content/bt_cache --task controlled_768 --split v5_eval --prereg-path /content/runs/preregistration_V5_bottleneck_repro.md --eval-batch-size 4 --gen-batch-size 4 --derangement-seed 20261231 --ridge-alpha 1.0
python -m experiments.vision.colab_v5 --verify /content/runs/v5_colab/v5c_pr5/gemma4_12b/controlled_768/summary.json --manifest experiments/vision/v5_colab_v3_manifest.json
```

#### `v3` 候補マニフェストを新規に再構築する

新規に `v3` 候補を収集・再構築する場合、研究者は過去の履歴入力（`--base-ledger`、`--initial-manifest`、`--initial-processed-dir`、`--v2-manifest`、`--v2-cache-root`）を明示し、`fetch-v3` と `build-v3 --dedup-commons-api` で同一の `--cache-root /content/colab_v5_v3` を使用します。後続の `colab_v5.py` コマンドには `--manifest /content/runs/v5_colab_v3_manifest.json` と `--image-dir /content/colab_v5_v3` を指定します。ライブの Wikimedia Commons API 応答は取得時点により変化するため、新規再構築の結果は凍結済み `experiments/vision/v5_colab_v3_manifest.json` と一致しない場合があります。Round 1 修正後、`fetch_commons_metadata`（`strict=True`）および `build_v3_dataset`（`require_complete_commons_meta=True`）は API 取得失敗や欠損ページを検出した際に `RuntimeError` で停止します。

```sh
python -m experiments.vision.colab_dataset fetch-v3 --cache-root /content/colab_v5_v3 --base-ledger <v1_raw_candidates.json> --initial-manifest experiments/vision/v5_manifest.json --initial-processed-dir <initial_v5_processed_448_dir> --v2-manifest experiments/vision/v5_colab_v2_manifest.json
python -m experiments.vision.colab_dataset build-v3 --dedup-commons-api --cache-root /content/colab_v5_v3 --base-ledger <v1_raw_candidates.json> --initial-manifest experiments/vision/v5_manifest.json --initial-processed-dir <initial_v5_processed_448_dir> --v2-manifest experiments/vision/v5_colab_v2_manifest.json --v2-cache-root <v2_cache_root> --manifest-out /content/runs/v5_colab_v3_manifest.json --audit-out /content/runs/dataset_audit_v3.json --skip-tarballs
```

### PR #6 受信側Bへの入力方法検証（v3 / receiver-input-eval）を再現する

凍結済み [v5_colab_v3_manifest.json](v5_colab_v3_manifest.json) を使い、`receiver-input-eval` で同一の相対1/4深さ信号に対する受信側Bへの入力方法を比較します。`gemma4_12b`（`v5c_pr6`、`controlled_768`）は[事前登録票](../../records/preregistration_V5_receiver_input_pr6.md)（SHA-256 `03670f732ff23ad82e52363f92ca67c3d3e0710db478603d0072c5e3176c185d`）に沿って実施・検証済みであり、実測結果は[実測報告](../../records/visual_v5_receiver_input_pr6.md)、[summary.json](../../results/vision/v5_colab/v5c_pr6/gemma4_12b/controlled_768/summary.json)、および[外部レビュー対応記録](../../records/reviews/pr6_triage.md)に記録されています（`gate_verdict_allowed=false`）。一方、`qwen38_27b`（全64層）は未実施の計画であり、相対1/4深さ制約（`4 * capture_layers_1based[0] == num_hidden_layers`。`gemma4_12b` の48層では `layer12`、`qwen38_27b` の64層では `layer16` / `decoder_layer16_4x4`）を満たす設定と、`Qwen/Qwen3.8-27B` の BF16 重み `55,563,006,776` B に対して85%規則下限を満たす `65,368,243,266` B 以上の VRAM を備える GPU 確保が開始条件となります。

アーム名の `pred16_*` は、`4属性×4領域` の丸め後6桁予測スカラー値16個を指し、Qwen 第16層信号を表す `layer16_*` とは区別します。`receiver-input-eval --split dev` では、Step 1 の自己埋め込み等価検査が開始条件（`shift_level_answer_agreement_rate >= 0.99` かつ `question_level_debiased_answer_agreement_rate >= 0.99`）として強制され、未達の場合は Step 2 の変換器学習前に `RuntimeError` で停止されます。`v5_eval` の実行では、`dev_receiver_input_selection.json` がこの開始条件を満たしていることが必須です。なお `dev` 群は早期停止と条件選定にも使われるため、`dev` の正答率は楽観的に偏る可能性があります。

#### 凍結済みの `v5c_pr6` 記録を CPU で照合する

```sh
python -m experiments.vision.colab_v5 --verify results/vision/v5_colab/v5c_pr6/gemma4_12b/controlled_768/summary.json --manifest experiments/vision/v5_colab_v3_manifest.json
```

#### GPU 評価を新規に再実行する

凍結済みの記録を上書きしないよう、作業用の `--out-dir` と `--prereg-path` を指定してください。研究者は前節の `reconstruct-from-manifest`（`--splits train dev`）を実行した後、次のコマンドで `preflight`・`start-check`、信号のみの抽出（`--signals-only`）、および `dev` 評価を実行します。

```sh
python -m experiments.vision.colab_v5 --stage preflight --exp-id v5c_pr6 --model-key gemma4_12b --model-dir /content/models/gemma4_12b --manifest experiments/vision/v5_colab_v3_manifest.json --out-dir /content/runs/v5_colab
python -m experiments.vision.colab_v5 --stage start-check --exp-id v5c_pr6 --model-key gemma4_12b --model-dir /content/models/gemma4_12b --manifest experiments/vision/v5_colab_v3_manifest.json --image-dir /content/colab_v5_images --out-dir /content/runs/v5_colab
python -m experiments.vision.colab_v5 --stage extract-and-generate --signals-only --exp-id v5c_pr6 --model-key gemma4_12b --model-dir /content/models/gemma4_12b --task controlled_768 --splits train dev --prereq-mode receiver-input --manifest experiments/vision/v5_colab_v3_manifest.json --image-dir /content/colab_v5_images --cache-dir /content/bt_cache --out-dir /content/runs/v5_colab
python -m experiments.vision.colab_v5 --stage print-derangement-sha --manifest experiments/vision/v5_colab_v3_manifest.json --task controlled_768 --split v5_eval --derangement-seed 20261231
python -m experiments.vision.colab_v5 --stage receiver-input-eval --exp-id v5c_pr6 --model-key gemma4_12b --model-dir /content/models/gemma4_12b --manifest experiments/vision/v5_colab_v3_manifest.json --image-dir /content/colab_v5_images --out-dir /content/runs/v5_colab --cache-dir /content/bt_cache --task controlled_768 --split dev --eval-batch-size 4 --derangement-seed 20261231 --ridge-alpha 1.0
```

`dev` 段階の完了後、`v5_eval` を開く前に研究者は作業用の事前登録票（LF 改行）へ次の項目を記入してコミットし、凍結したうえで `v5_eval` へ進みます。

- `manifest_sha256`、`dev_start_check.json` の SHA-256、`dev_receiver_input_selection.json` の SHA-256
- 凍結した `continuous_mappers_<model_key>_<task>.pt` および `ridge_probe_<model_key>_<task>.pt` の SHA-256
- `ridge_alpha=1.0` および `eval_batch_size=4`
- `derangement_seed=20261231` と `derangement_map_sha256`
- 丸め規則（`ja_6dec_half_even_signed`）および比較数（`bonferroni_m=8`）
- 評価対象アーム名、および診断用の選定要約としての `best_continuous_arm`・`best_continuous_swapped_arm`（8件の対応比較には `pred16_linear_slots_to_b` と `pred16_mlp_slots_to_b` の双方を保持）

事前登録票のコミット後、研究者は前節の `reconstruct-from-manifest`（`--splits v5_eval`）を実行し、続いて `v5_eval` の信号抽出（`--signals-only --prereq-mode receiver-input`）、`receiver-input-eval` 評価、および CPU 照合を実行します。

```sh
python -m experiments.vision.colab_v5 --stage extract-and-generate --signals-only --exp-id v5c_pr6 --model-key gemma4_12b --model-dir /content/models/gemma4_12b --task controlled_768 --splits v5_eval --prereq-mode receiver-input --prereg-path /content/runs/preregistration_V5_receiver_input_repro.md --derangement-seed 20261231 --manifest experiments/vision/v5_colab_v3_manifest.json --image-dir /content/colab_v5_images --cache-dir /content/bt_cache --out-dir /content/runs/v5_colab
python -m experiments.vision.colab_v5 --stage receiver-input-eval --exp-id v5c_pr6 --model-key gemma4_12b --model-dir /content/models/gemma4_12b --manifest experiments/vision/v5_colab_v3_manifest.json --image-dir /content/colab_v5_images --out-dir /content/runs/v5_colab --cache-dir /content/bt_cache --task controlled_768 --split v5_eval --prereg-path /content/runs/preregistration_V5_receiver_input_repro.md --eval-batch-size 4 --derangement-seed 20261231 --ridge-alpha 1.0
python -m experiments.vision.colab_v5 --verify /content/runs/v5_colab/v5c_pr6/gemma4_12b/controlled_768/summary.json --manifest experiments/vision/v5_colab_v3_manifest.json
```

この検証は4属性の単射的な加工刺激と単一の凍結受信側 B を対象とするため、自然言語一般の表現容量上限や他モデル・無加工写真への一般化は判断できません。

### PR #7 直接第12層通信（v4 / direct-layer12-eval）を実行・照合する

`v5c_pr7` は、`google/gemma-4-12B-it`（全48層）の第12層有効画像位置256個（`decoder_layer12_full256`）および4×4区画平均16本（`decoder_layer12_4x4`、BF16で `122,880` B）を、質問提示前に1画像1回だけ取り出して凍結受信側 B へ渡す検証です。属性名や領域名を含まない送信指示文 `"この画像の内容を把握してください。"` の SHA-256 に紐づく別キャッシュ名前空間（`signals_direct_<sha12>` および `generations_direct_<sha12>`）へ保存されます。`_direct_l12_isolation()` は変換器学習、スロット条件、`none_text`、`direct_image`、日本語条件、未学習質問評価を含む推論ループ全体を覆い、この範囲では旧 `pred16_*`（丸め後6桁の予測スカラー値16個）・リッジ回帰器・数値表関数・自己埋め込み等価検査の呼び出しが `RuntimeError` で拒否されます。送信指示文には「明るい」「暗い」「赤い」「細かい」「粗い」「領域」「区画」「象限」`quadrant` を含む禁止語検査が適用されます。

Qwen3.8-27B（全64層）については、研究者は小規模モデルを使う CPU 単体テストを実行し、相対1/4深さの `layer16`（`decoder_layer16_4x4`、`decoder_layer16_4x4_nonlinear` など）へアーム名と信号キーが導出されることを確認しました。Qwen の GPU 評価は未実施の計画です。信号キー `decoder_layer16_full256` は旧来のキー名を保持しており、Qwen の768画像では有効画像位置 `576` 個を指します。

本節の `v5c_pr7` GPU 評価は未実施の計画です。Colab 上の GPU ランタイム確保、`v5_colab_v4_manifest.json` の配置、`dev_start_check.json` の開始条件通過（`direct_image >= 0.75`、`oracle_numeric_table >= 0.90`、`none_text` 95% CI 下限 `<= 0.25`）、および `dev` 評価後の事前登録票コミット・凍結が各段階の開始条件となります。

- 対象マニフェスト: `experiments/vision/v5_colab_v4_manifest.json`（`schema_version=2`、`dataset_version="v4"`、`stimulus_version="v3"`、`winner_regime` は `bijection` と `shared_pair` の半数ずつ、64組の `controlled_768_bri2_alt` 派生画像対は独立親事例 `512` 件へ非算入、`cache_root` は `~/` 始まりの表記）
- 主比較の固定アーム: ④ `decoder_layer12_4x4_nonlinear`（`dev` での選定・事後変更なし、`cyclic4` の最終4択交差エントロピーのみで学習）
- 主比較の指標: 循環4配置の正答率 `cyclic4_accuracy`（親事例平均）
- 比較対照: ① `decoder_layer12_4x4_raw`、② `decoder_layer12_4x4_rms`、③ `decoder_layer12_4x4_linear`、`decoder_layer12_full256_raw`、`none_text`、`*_swapped`、`zero_slots`、`const_slots`、`direct_image`、日本語14条件（`free_ja`/`structured_ja` の `32`/`256`/`2048`/`8192` と `regen_32`/`256`/`2048`）、別集計のバイト上限比較（`520`/`2,056` B）
- 評価配置: `v5_eval` の全24配置（訓練使用の循環4配置 `cyclic4` と未使用20配置 `unused20` を別集計）
- 未学習質問 `"2番目に明るい領域はどこですか"` の主指標: 64組の両問正答率と組内信号入替条件との差（`primary_endpoint="pair_64_both_correct_and_within_pair_swap"`）。組内では4属性の第1位象限が同一で、正解だけが異なります。
- 512親事例の未学習質問正答率: 補助指標。正解象限は左上/右上/左下/右下で `159/176/88/89` 件であり、最頻象限を常に答えると `0.34375`、`contrast` の第1位象限と一致する割合は `0.4375` です（`summary.json` の `primary_512_shortcut_baselines` と `dataset_audit_v4.json` の `unseen_512_brightness_second_shortcut_audit` に記録）。
- 統計検定: 親事例層別対応ブートストラップ `10,000` 回、`bonferroni_m=3`（`nonlinear_minus_none`、`nonlinear_minus_swapped`、`nonlinear_minus_primary_ja`）、両側 `98.33%` CI（`gate_verdict_allowed=false` を維持）
- 支持判定（`support_flags`）: `communication_effect_supported` は ④ − `none_text` と ④ − `decoder_layer12_4x4_nonlinear_swapped` の `cyclic4_accuracy` 平均差がともに `+10` pt 以上かつ両側 `98.33%` CI 下限 `> 0`、`beats_primary_ja_supported` はこれに加えて ④ − `primary_ja` が `+5` pt 以上かつ同 CI 下限 `> 0` を条件とします。`adoption_status="adopted"` 以外の要約では両フラグが `false` に固定されます。

研究者は次の順に `smoke`/`train`/`dev` の抽出・生成（`smoke` と `train` では日本語生成はスキップされます）と `dev` 評価を実行します。標準の Colab 実行では下のコマンドで原画像が自動取得・検証されます。`v4` の1,184親のうち1,050親は `download_kind=thumb_1024` の外部 URL を参照し、配信元のバイト列が変わると `raw_file_sha256` が一致せず `RuntimeError` で停止されます。`v4` では既定で tar アーカイブが作成されないため、事前取得済みの原画像ディレクトリを手元に用意できるオフライン環境では、研究者は `--raw-cache-dirs <raw_dir> --no-fetch-missing-raw` を追加して外部取得なしに再構成できます。作者欄が空の親（`train` 10件、`dev` 3件、`v5_eval` 9件）は分割間の共有作者検査の対象外であり、件数は `dataset_audit_v4.json` の `unknown_artist_parents_by_split` に記録されています。

```sh
python -m experiments.vision.colab_dataset reconstruct-from-manifest --manifest experiments/vision/v5_colab_v4_manifest.json --cache-root /content/colab_v5_v4 --splits smoke train dev
python -m experiments.vision.colab_v5 --stage preflight --exp-id v5c_pr7 --model-key gemma4_12b --model-dir /content/models/gemma4_12b --manifest experiments/vision/v5_colab_v4_manifest.json --out-dir /content/runs/v5_colab
python -m experiments.vision.colab_v5 --stage start-check --exp-id v5c_pr7 --model-key gemma4_12b --model-dir /content/models/gemma4_12b --manifest experiments/vision/v5_colab_v4_manifest.json --image-dir /content/colab_v5_v4 --out-dir /content/runs/v5_colab
python -m experiments.vision.colab_v5 --stage extract-and-generate --prereq-mode direct-layer12 --exp-id v5c_pr7 --model-key gemma4_12b --model-dir /content/models/gemma4_12b --task controlled_768 --splits smoke train dev --gen-batch-size 4 --manifest experiments/vision/v5_colab_v4_manifest.json --image-dir /content/colab_v5_v4 --cache-dir /content/bt_cache --out-dir /content/runs/v5_colab
python -m experiments.vision.colab_v5 --stage print-derangement-sha --manifest experiments/vision/v5_colab_v4_manifest.json --task controlled_768 --split v5_eval --derangement-seed 20261231
python -m experiments.vision.colab_v5 --stage direct-layer12-eval --exp-id v5c_pr7 --model-key gemma4_12b --model-dir /content/models/gemma4_12b --manifest experiments/vision/v5_colab_v4_manifest.json --image-dir /content/colab_v5_v4 --out-dir /content/runs/v5_colab --cache-dir /content/bt_cache --task controlled_768 --split dev --gen-batch-size 4 --eval-batch-size 4 --mapper-micro-batch 4 --full256-batch-size 2 --derangement-seed 20261231
```

`dev` 段階の完了後、`v5_eval` を開く前に研究者は作業用の事前登録票（LF 改行）へ次の項目を記入して凍結します。

- `manifest_sha256`、`dev_start_check.json` の SHA-256、`dev_direct_layer12_selection.json` の SHA-256、`direct_l12_mappers_<model_key>_<task>.pt` の SHA-256、`direct_prompt_sha256`
- `eval_batch_size`、`gen_batch_size`、`mapper_micro_batch`、`full256_batch_size`、`derangement_seed=20261231`、`derangement_map_sha256`、`bonferroni_m=3`
- 主判定アーム `decoder_layer12_4x4_nonlinear` と `dev` 選定済みの `primary_ja`

事前登録票の凍結後、研究者は `v5_eval` の画像復元・抽出（`task="controlled_768"` の場合のみ64組の `controlled_768_bri2_alt` も別サブディレクトリへ抽出されます）・評価・CPU 照合を実行します。事前取得済みの原画像キャッシュを使うオフライン復元では、`reconstruct-from-manifest` に `--raw-cache-dirs <raw_dir> --no-fetch-missing-raw` を追加します。非診断の `v5_eval` 抽出・評価および `adoption_status="adopted"` の `--verify` では、`--force-diagnostic` による上書き履歴（`force_diagnostic_used=true` または非空の `force_diagnostic_history`）を持つキャッシュは拒否されます。`--force-diagnostic` を指定した `v5_eval` の抽出・評価では、開始条件の成否によらず `force_diagnostic_used=true` と `adoption_status="diagnostic_non_adopted"` が記録されます。診断実行の評価チェックポイントは別ディレクトリ（`*_diag`）へ分離され、`ckpt_meta` の `force_diagnostic` にも結合されるため、後続の非診断評価で再利用されません。

`v5_eval` の24配置評価はアームごとに基準64画像（問数が受信側バッチ幅で割り切れない場合は最小公倍数に対応する画像数）ずつ `arm_<アーム名>__partNNN.pt` として保存され、ランタイムが切断された場合は完了済みの区切りから再開されます。各区切りの境界が受信側バッチの境界と一致するため、再開の有無で評価記録は変わりません。各チェックポイントは、確定済み変換器の SHA-256、アームごとの実入力（BF16 スロットベクトル、テキスト接頭辞、画像 SHA-256）の SHA-256、派生画像を含む日本語メッセージの SHA-256、および `force_diagnostic` 状態に結合されます。

```sh
python -m experiments.vision.colab_dataset reconstruct-from-manifest --manifest experiments/vision/v5_colab_v4_manifest.json --cache-root /content/colab_v5_v4 --splits v5_eval
python -m experiments.vision.colab_v5 --stage extract-and-generate --prereq-mode direct-layer12 --exp-id v5c_pr7 --model-key gemma4_12b --model-dir /content/models/gemma4_12b --task controlled_768 --splits v5_eval --prereg-path /content/runs/preregistration_V5_direct_layer12_repro.md --gen-batch-size 4 --derangement-seed 20261231 --manifest experiments/vision/v5_colab_v4_manifest.json --image-dir /content/colab_v5_v4 --cache-dir /content/bt_cache --out-dir /content/runs/v5_colab
python -m experiments.vision.colab_v5 --stage direct-layer12-eval --exp-id v5c_pr7 --model-key gemma4_12b --model-dir /content/models/gemma4_12b --manifest experiments/vision/v5_colab_v4_manifest.json --image-dir /content/colab_v5_v4 --out-dir /content/runs/v5_colab --cache-dir /content/bt_cache --task controlled_768 --split v5_eval --prereg-path /content/runs/preregistration_V5_direct_layer12_repro.md --gen-batch-size 4 --eval-batch-size 4 --mapper-micro-batch 4 --full256-batch-size 2 --derangement-seed 20261231
python -m experiments.vision.colab_v5 --verify /content/runs/v5_colab/v5c_pr7/gemma4_12b/controlled_768/summary.json --manifest experiments/vision/v5_colab_v4_manifest.json
```

`--verify` は VLM 推論を再実行しません。`direct_layer12_eval_details.json` と `direct_layer12_ja_eval_details.json` に保存された全24配置ロジットおよび64組の未学習質問ロジットから、得点、親事例平均、近道基準率（`primary_512_shortcut_baselines`）、ブートストラップ CI（`bootstrap`、`exploratory_bootstrap`、`byte_budget_bootstrap`、`nonlinear_vs_within_pair_swapped_bootstrap`）が CPU 上で再計算され、`summary.json` と照合されます。あわせて、明細ヘッダ（`protocol`、`exp_id`、`model_key`、`reference_layer_1based`、`direct_prompt_sha256`、`derangement_seed`）、`slot_vec_sha256` の64桁16進形式、組明細の `p_n` と `unseen_bri2_primary` の一致、アームと要約のキー集合、`receiver_schedule_sha256`、`mapper_train_metas`、および `--force-diagnostic` 履歴に基づく `adoption_status` が照合されます。この検証は加工4属性刺激と単一の凍結モデルを対象とするため、自然言語一般の表現容量上限や無加工写真・他モデルへの一般化は判断できません。

[TransformersのQwen3-VL仕様](https://huggingface.co/docs/transformers/model_doc/qwen3_vl)、[配布元の2Bの設定](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct/blob/89644892e4d85e24eaac8bacfd4f463576704203/config.json)、[4Bの設定](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct/blob/ebb281ec70b05090aa6165b016eac8ec08e71b17/config.json)、[PR #4 外部レビュー対応記録](../../records/reviews/pr4_triage.md)、[PR #5 外部レビュー対応記録](../../records/reviews/pr5_triage.md)、および[PR #7 外部レビュー対応記録](../../records/reviews/pr7_triage.md)を参照してください。
