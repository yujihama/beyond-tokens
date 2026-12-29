# ローカルVLMの画像処理と内部状態の読み出しを検査する

[実証計画](../../docs/plan.md)の16節で画像試験の条件、28節でモデルの選定方法を定めています。このコマンドではモデルのファイル、重みの容量、画像1枚に対する内部状態の取得を検査します。Bへの注入、文章生成、通信課題の採点は含みません。

## 確認できた範囲を示す

| 検査 | Qwen3-VL-2B-Instruct | Qwen3-VL-4B-Instruct |
| --- | --- | --- |
| 配布版・ファイルのSHA-256 | [一覧](models.json)に固定しました。重みを含む全10ファイルを照合しました。 | 一覧に固定しました。重み以外の10ファイルを照合しました。重み2個は配布元のハッシュを記録しました。 |
| 448×448の画像の前処理 | 画像196位置を含む214トークンでした。 | 同じ入力で画像196位置を含む214トークンでした。 |
| 学習済み重みでの推論 | [CPUで1入力を検査しました。](../../records/vision_preflight_2b_cpu.json) | 未測定です。 |
| CUDAの最大予約VRAM、通信の正答率 | 未測定です。 | 未測定です。 |

2Bでは視覚エンコーダーの結合後、DeepStackの3出力、デコーダー28層の各画像位置で、196×2,048の有限値を取得できました。結合直後の出力と、デコーダー入力の画像位置の値も一致しました。入力はPR #3の計画書の先頭ページです。写真を見分ける能力はこの検査から判断できません。

## 実行環境を用意する

実行時に外部のモデルは取得されません。研究者は[2B](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct/tree/89644892e4d85e24eaac8bacfd4f463576704203)または[4B](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct/tree/ebb281ec70b05090aa6165b016eac8ec08e71b17)の固定版を、モデルごとに別のディレクトリに用意します。モデル選定の基準に合わせ、量子化していないBF16のsafetensorsを使います。モデル本体はこのリポジトリに含めません。

CPUでの実測にはPython 3.12.16、PyTorch 2.9.1+cpu、torchvision 0.24.1+cpu、Transformers 5.27.1、Pillow 13.0.0を使いました。画像入力の検査にはsafetensorsも必要です。CUDAでは対象GPUに対応するPyTorchとtorchvisionの組を使ってください。内部状態の戻り値をそろえるため、検査コードはTransformers 5.27.1を指定しています。

リポジトリのルートで、実行したいコマンドを選んでください。モデルのパスと入力画像のパスは手元の保存先に置き換えます。

### 重みを取得する前に処理を検査する

```sh
python -m experiments.vision.preflight --tiny
```

小規模なランダム重みで、視覚特徴の位置と形状が検査されます。正答率の評価には使いません。

### ファイルとメモリの上限を照合する

```sh
python -m experiments.vision.preflight --model-dir /models/qwen3-vl-2b --vram-bytes 17102864384
```

この検査にはモデル一式とPythonが必要です。重みの容量だけで指定容量の85%を超える場合、検査は中止されます。通過しても推論時の最大使用量は確定しません。設定、重み、画像処理、トークナイザーの欠損やハッシュの不一致、別のアダプターなどの追加ファイルがあれば読み込みは拒否されます。

### 画像1枚から内部状態を取り出す

```sh
python -m experiments.vision.preflight --model-dir /models/qwen3-vl-2b --image input.png
python -m experiments.vision.preflight --model-dir /models/qwen3-vl-2b --cpu-image input.png
```

最初のコマンドではCUDAで実行します。GPUの実容量を使って重みを事前検査し、画像1枚の処理後にも最大予約VRAMが85%を超えていないか検査されます。2番目はCPU用です。CPUでの出力にはVRAMの測定値がありません。どちらも画像のハッシュ、テンソルの形状、ライブラリの版がJSONで標準出力に記録されます。

### 2Bの検査用画像を再現する

実験担当者はPyMuPDF 1.26.6でPR #3のPDFを次のように変換しました。生成先には未使用のファイル名を指定します。実行後、上のCPUコマンドでこの画像を指定し、記録の `image_sha256` と照合できます。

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

[TransformersのQwen3-VL仕様](https://huggingface.co/docs/transformers/model_doc/qwen3_vl)と[配布元の2Bの設定](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct/blob/89644892e4d85e24eaac8bacfd4f463576704203/config.json)、[4Bの設定](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct/blob/ebb281ec70b05090aa6165b016eac8ec08e71b17/config.json)を参照してください。
