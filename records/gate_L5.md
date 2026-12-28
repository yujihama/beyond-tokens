# L5 判定記録（自然文の長さと記載内容の切り分け）

本記録は [roadmap.json](../protocol/roadmap.json) の L5 判定規則および評価前に固定した [preregistration_H5_L5.md](preregistration_H5_L5.md) と `results/L5/l5_summary.json` を照合した判定です。

- 段階・試験ID・判定者: `L5`（T21〜T28）、`H5_L5_v1`、`study5`
- 事前登録票の版・ハッシュ: 版 `1.0`、原本 SHA-256 `cdee50068ca797a78dd135bca0fa31b9646758484b7da024286173ea428e5f87`（現行ファイルと完全一致、`results/H5/prereg_config.json`: `474af5b3f46117d880d3bfcf52d091a5368bf9b77ed78e1936a8626ec2635d27`、H5 との一致確認済み）
- 実行ID・結果場所: `l5_eval`、主集計（事前登録抽出器・監査証跡保持）`results/L5/L5.csv`・`results/L5/paired_analysis_L5.json`・`results/L5/l5_summary.json`、再採点（修正後抽出器・CPU探索再集計）`results/L5/L5_rescored.csv`・`results/L5/paired_analysis_L5_rescored.json`・`results/L5/l5_rescored_summary.json`、生ログ `results/L5/messages.jsonl`（3,120行）・`results/L5/trials.jsonl`（10,320行）
- 事実抽出モード（逸脱明記）: **`reviewer_mode = "automated_extractors_not_human"`**（再採点時は `"automated_extractors_not_human_revised"`。[communication.md](../protocol/communication.md) が規定する人手独立採点者2名＋第三裁定者ではなく、2系統の独立ブラインド自動抽出器＋第三自動抽出器を使用した）
- 集計手順: `scripts/paired_analysis.py L5 results/L5/L5.csv` および `scripts/paired_analysis.py L5 results/L5/L5_rescored.csv`（層別対応パーセンタイルブートストラップ `10,000` 回、乱数シード `20261227`、`120` 親対＝H5 と同一集合）
- 再現コマンド: 事前登録主集計（版 `l5_auto_blind_v1`・新規再実行禁止）は記録として保持。`l5_auto_blind_v2` 再採点再現は `C:\Users\nyham\evidence_gpu\venv\Scripts\python.exe experiments/study5/rescore_l5_cpu.py --extractor-version l5_auto_blind_v2 --out-dir <別ディレクトリ>`、`l5_auto_blind_v3`（矛盾優先修正版・既定）再採点は `C:\Users\nyham\evidence_gpu\venv\Scripts\python.exe experiments/study5/rescore_l5_cpu.py`、新規GPU評価は `C:\Users\nyham\evidence_gpu\venv\Scripts\python.exe experiments/study5/run_l5.py --mode eval --prereg results/H5/prereg_config.json --extractor-version l5_auto_blind_v3 --out-dir results/L5_v3`

## 主比較と5条件の判定を確認する

| 指標 | 比較方向・閾値 | 推定値 | 95%信頼区間 | 有効数／予定数 | 判定 |
| --- | --- | --- | --- | --- | --- |
| `latent`（H5 `main`） | 記述統計 | `0.506667` | 対象外 | `120 / 120` 対 | 記述 |
| `short`（`free_32`） | 記述統計（実長 `32.0`, 到達率 `1.0`） | `0.500000` | 対象外 | `120 / 120` 対 | 記述 |
| `long`（`free_2048`） | 記述統計（実長 `173.25`, 到達率 `0.0`） | `0.504167` | 対象外 | `120 / 120` 対 | 記述 |
| `short - latent` | 上限 `< -0.05` | `-0.006667` | `[-0.020000, +0.005833]` | `120 / 120` 対 | 未充足 |
| `long - short` | 下限 `> 0` | `+0.004167` | `[0.000000, +0.012500]` | `120 / 120` 対 | 未充足 |
| `long - latent` | 下限 `> -0.05` | `-0.002500` | `[-0.017500, +0.012500]` | `120 / 120` 対 | 充足 |
| 実送信トークン数（長文 vs 短文） | `long_tokens > short_tokens` | `173.25 > 32.0` | 対象外（平均比較） | `240 / 240` 地図 | 充足 |
| 自動抽出事実再現率（事前登録抽出器） | `long_facts > short_facts` | `0.002778 > 0.0` | 対象外（平均比較） | `240 / 240` 地図 | 充足 |
| 自動抽出事実再現率（修正後再採点・探索） | `long_facts > short_facts` | `0.015278 > 0.0` | 対象外（平均比較） | `240 / 240` 地図 | 充足（`保留` 不変） |
| 受信時切り捨て件数 | 全13条件で記録 | `0` 件 | 対象外（全数検査） | `10,320 / 10,320` 問 | 欠落なし |

## 全条件と補助検査（T24〜T27）の実測値を示す

下表では、事前登録時点の抽出器値（`l5_summary.json`）と、Wave 2 レビュ後に保存済み `messages.jsonl` を CPU 再採点した探索・監査再集計値（`l5_rescored_summary.json`）を区別して併記します。

| 条件 | 平均実トークン数 | 上限到達率 | 追加質問正答率 | 基本6問正答率 | 事前登録抽出器の事実再現率 | 再採点の事実再現率（区画・経路組） |
| --- | --- | --- | --- | --- | --- | --- |
| `free_32` | `32.0` | `1.000000` | `0.500000` | `0.372222` | `0.000000`（不一致 `0`） | `0.000000`（`0/720`・`0/5,880`） |
| `free_128` | `118.89` | `0.666667` | `0.495833` | 未測定 | `0.000000`（不一致 `0`） | `0.000000`（`0/720`・`20/5,880`） |
| `free_512` | `173.07` | `0.008333` | `0.504167` | 未測定 | `0.002778`（不一致 `2`） | `0.015278`（`11/720`・`95/5,880`） |
| `free_2048` | `173.25` | `0.000000` | `0.504167` | `0.368750` | `0.002778`（不一致 `2`） | `0.015278`（`11/720`・`95/5,880`） |
| `specified_32` | `32.0` | `1.000000` | `0.500000` | 未測定 | `0.000000`（不一致 `0`） | `0.000000`（`0/720`・`0/5,880`） |
| `specified_512` | `467.25` | `0.800000` | `0.504167` | 未測定 | `0.000000`（不一致 `0`） | `0.531944`（`383/720`・`3,331/5,880`、誤追加 `8`） |
| `rule_full` | `334.47` | `0.000000` | `0.516667` | `0.395833` | `1.000000`（不一致 `720`） | `1.000000`（`720/720`・`5,880/5,880`） |
| `rule_presence` | `48.0` | `0.000000` | `0.500000` | `0.508333` | `0.000000`（不一致 `0`） | `0.333333`（`240/720`・`0/5,880`） |
| `rule_count` | `49.92` | `0.000000` | `0.650000` | `0.424306` | `1.000000`（不一致 `0`） | `1.000000`（`720/720`・`0/5,880`） |
| `append_pres_fact` | `64.5` | `0.000000` | `0.770833` | 未測定 | 未実行（追記対照） | 未実行（追記対照） |
| `append_pres_irr` | `65.0` | `0.000000` | `0.500000` | 未測定 | 未実行（追記対照） | 未実行（追記対照） |
| `append_free32_fact` | `48.5` | `0.000000` | `0.733333` | 未測定 | 未実行（追記対照） | 未実行（追記対照） |
| `append_free32_irr` | `49.0` | `0.000000` | `0.487500` | 未測定 | 未実行（追記対照） | 未実行（追記対照） |

`rule_presence` の再採点 `0.333333`（`240 / 720` 区画）は、[communication.md](../protocol/communication.md) の「共通橋がないと明記された区画は0本と読み取れます」に従い `有無は「なし」` を `0` 本として抽出した値です（`「あり」` は `不明` 維持）。`specified_512` では上限到達率 `0.80` の制約下でも再採点で `383 / 720` 区画（全3区画正解 `48 / 240` 地図、`3,331 / 5,880` 経路組、誤追加 `8` 組）が復元されました。`free_2048` では再採点で `5` 地図・`11 / 720` 区画（`W07FB17D6`: `3/3`・`24/24` 組、`WEFD1A064`: `3/3`・`30/30` 組、`WF7D82092`: `3/3`・`22/22` 組、`W3F8D4845`: `1/3`・`8/22` 組、`W3FDB2D14`: `1/3`・`8/22` 組、誤追加 `0` 組）が復元されました。`free_512` も同値の `11 / 720` 区画・`95 / 5,880` 組です。

- T24（先頭切り詰め vs 短上限再生成一致検査、16地図）: 一致率は上限 `32` で `7 / 16`（`0.4375`、最初の不一致位置 `8`）、上限 `128` で `1 / 16`（`0.0625`、位置 `35`）、上限 `512` で `1 / 16`（`0.0625`、位置 `35`、`220` vs `230` トークン）に留まった。原因は、長文生成（`batch_size=24`）と短上限再生成（`batch_size=16`）で左パディング形状が異なり、BF16 計算の丸め差から決定論的生成が分岐した可能性である（仮説）。同一バッチ形状での一致検証は未実施である。
- T25（実トークン数一致での有無 vs 本数比較）: `rule_presence` と `rule_count` は共に `165` UTF-8 バイトだが、トークン数は `rule_presence` が全件 `48`、`rule_count` が `48〜51`（平均 `49.92`）となった。実トークン数が両地図で完全一致した対は **`0 / 120`**（未対応 `120` 対）であり、等トークン数での比較は未成立である。参考値（トークン数未一致）では `rule_count`（`0.650000`）が `rule_presence`（`0.500000`）を `+15.0` ポイント上回った。
- T26（規則文復元 vs 受信モデルB読解）: 独立規則復元器は `rule_full` から追加質問 `1.000000`（`240 / 240`）および経路組 `5,880 / 5,880`（誤追加 `0` 件）を完全復元した。一方、受信モデルBは `rule_full` を読んでも追加質問 `0.516667`、基本6問 `0.395833` に留まった。
- T27（欠落事実追記 vs 等UTF-8バイト無関連追記）: `rule_presence` への欠落事実追記は `0.770833`（無関連追記 `0.500000`、差 `+27.08` ポイント、平均実トークン `64.5` vs `65.0`）、`free_32` への欠落事実追記は `0.733333`（無関連追記 `0.487500`、差 `+24.58` ポイント、平均実トークン `48.5` vs `49.0`）となった。
- `free_2048` での `W3F8D4845`・`W3FDB2D14` に関する訂正（Wave 2 外部レビュ反映）: 初版記録では両地図の `中央区画` 経路出力を「偶然の一致」と記したが、原入力（`results/H5/data/eval_pairs/sender_A.jsonl` の609行および959行）と照合した結果、両例とも拒否文中の例示形式で原入力の中央区画8橋IDと順序がそのまま再現された実測事実であった。したがって「偶然の一致」との記述を撤回する。なお、再採点では上記2地図に加えて `W07FB17D6`・`WEFD1A064`・`WF7D82092` でも3区画すべてが原入力どおり再現されていることが確認された。

## 判定と理由を記録する

- 判定: **保留**
- 判定の根拠: 主比較5条件のうち `short_deficit`（`short - latent` 上限 `< -0.05`）および `long_improves`（`long - short` 下限 `> 0`）を満たさなかった。さらに事前登録済みの `FULL dev_pairs` 開始検査が未通過であり、`free_2048` は平均 `173.25` トークン（上限到達率 `0.0`）で主に解析拒否文を出力して終了したため、上限不足を支持も棄却もできない。
- 事前登録と異なる処理: なし（`specified` の上限 `512` 固定、自動抽出器採用、`120` 対集合はすべて評価前に `preregistration_H5_L5.md` へ固定済み）。ただし T24 の `batch_size` 不一致（`24` vs `16`）は結果解釈上の制約として記録する。
- 実行失敗数・無効出力数・除外数: `L5.csv` 欠測・除外 `0` 件、受信側切り捨て `0` 件。`rule_full` での初期不一致 `720` 件は第一抽出器が経路記述を未解析であるため発生し、第三自動抽出器が全 `720` 件を `100%` 正しく確定した。
- 実測から支持される事項と未検証の範囲: 本課題は完全規則文（`rule_full`）から `100%` 復元可能であり、さらに欠落事実である本数を明記して追記すると受信モデルBの正答率が `0.50→0.77`（`rule_presence`）および `0.49→0.73`（`free_32`）へ上昇した。したがって、受信モデルBは明記された本数文を読解できる一方、全経路リストから共通橋を数える推論（T26）および送信側Aの自由記述生成に課題があることが実測された。人手独立採点による `specified_512` 記述の精査、同一バッチ形状での T24 再検証、実トークン数を厳密一致させた T25 追試、`specified_2048` は未実施である。
- 次に進む段階: L5 での差の原因は「上限不足」とは判定できない。追試を行う場合は、送信側の解析拒否を抑える指示文設計と受信モデルBが `FULL` で正答できる条件を新規に事前登録し、新しい評価対で検証する必要がある（未実施）。

## 自動抽出器の版分離と矛盾優先修正版（`l5_auto_blind_v3`）を記録する

PR #1 レビュー指摘に対応し、主集計記録版と再採点版の識別子・出力先を分離しました。`run_l5.py` は `l5_auto_blind_v1` 指定時および `results/L5`（または `L5.csv` / `l5_summary.json` が存在するディレクトリ）への出力時に、GPU ロック取得および評価データ読込の前段で `RuntimeError` を出して停止します。`run_l5.py` の `mode_eval` 冒頭では `verify_prereg_matches_h5` を呼び出し、`results/H5/prereg_config.json` の生バイト SHA-256（`474af5b3f46117d880d3bfcf52d091a5368bf9b77ed78e1936a8626ec2635d27`）と改行正規化 LF SHA-256（`94da0bfaa4bd1bc2356b0c463e06cada73467607f727f3a553bcab2637786cb5`）および評価対数・層別評価対数・`model_revision`・`prereg_md_sha256`・トークン上限を H5 集計と事前照合します。

| 抽出器版 | 役割・状態 | 保存先 | 再現・実行コマンド | 備考 |
| --- | --- | --- | --- | --- |
| `l5_auto_blind_v1` | 主集計記録版（旧正規表現非保持・新規実行不可） | `results/L5/L5.csv`, `results/L5/paired_analysis_L5.json`, `results/L5/l5_summary.json` | 新規再実行禁止（監査証跡として保存済みファイルを保持） | `specified_512=0.000000`、`free_2048=0.002778`、判定 `保留` |
| `l5_auto_blind_v2` | Wave 2 再採点版（明示指定時のみ旧分岐を再現） | `results/L5/L5_rescored.csv`, `results/L5/paired_analysis_L5_rescored.json`, `results/L5/l5_rescored_summary.json` | `rescore_l5_cpu.py --extractor-version l5_auto_blind_v2 --out-dir <別ディレクトリ>` | `specified_512=0.531944`、`free_2048=0.015278`、判定 `保留` |
| `l5_auto_blind_v3` | 矛盾優先修正版（現在の既定値） | `results/L5/v3_contradiction_first/L5_rescored_v3.csv`, `results/L5/v3_contradiction_first/paired_analysis_L5_rescored_v3.json`, `results/L5/v3_contradiction_first/l5_rescored_v3_summary.json` | `rescore_l5_cpu.py`（新規GPU評価時は `run_l5.py --mode eval --prereg results/H5/prereg_config.json --extractor-version l5_auto_blind_v3 --out-dir results/L5_v3`） | `v1`/`v2` の矛盾判定および明示本数・共有橋ID列挙値と完全2経路交差の不一致を交差値より先に `矛盾` 判定 |

`results/L5/messages.jsonl`（評価済み120対のみ、未使用392対未参照）を `l5_auto_blind_v3` で CPU 再採点した結果、全9対象条件（`free_32`, `free_128`, `free_512`, `free_2048`, `specified_32`, `specified_512`, `rule_full`, `rule_presence`, `rule_count`）の `contradiction_districts` は `0` 件でした。全条件の平均事実再現率・正解区画数・経路組復元数・対応ブートストラップ集計値（`latent=0.506667`, `short=0.500000`, `long=0.504167`, `long_facts=0.015278`, `specified_512=0.531944`）は `l5_auto_blind_v2` の再採点値と一致し、判定は `保留` のまま変わりません。また `l5_auto_blind_v2` を明示指定して別一時ディレクトリへ再実行した結果、Wave 2 保存済み `results/L5/l5_rescored_summary.json` との差分は `0` 件でした。再レビュー対応として、`rescore_l5_cpu.py` の `--out-dir` 既定値を `None`（未使用の一意ディレクトリ `results/L5/rescore_v3_<UTC>_<hex6>` を自動生成）へ変更し、既存ディレクトリおよび保護パス（`results/L5`, `results/L5/v3_contradiction_first`）を入力読込前に拒否したうえで、一時ステージング上で全3ファイルを検証完了後に一括配置する仕様としました。また `l5_auto_blind_v3` では同一節内の明記本数と共有橋ID列挙を併用抽出し、抽出器1と抽出器2が一致した場合も `adjudicate_facts_v3` を呼び出すよう修正しました。保存済み `results/L5/messages.jsonl` の全9対象条件（2,160件）を読み取り専用で再確認した結果、`l5_auto_blind_v2` と修正後 `l5_auto_blind_v3` の差分および矛盾検出件数はいずれも `0` 件でした。新規GPU評価先 `results/L5_v3` の実行は未実施です。

## 評価用データ参照履歴（事前登録票から移設）

| 参照順 | 担当者 | データ群と版 | 目的 | 出力の保存先 | 変更内容と理由 |
| --- | --- | --- | --- | --- | --- |
| 0 | study5 | `train`/`dev_basic`/`probe_train`/`dev_pairs` (`h5_l5_v1`) | 事前登録前の開始検査・`dev_samples.json` 目視確認 | `results/H5/dev_summary.json`, `results/L5/dev_samples.json` | `eval_pairs` 未参照。この時点で `records/preregistration_H5_L5.md` の SHA-256 `cdee50068ca797a78dd135bca0fa31b9646758484b7da024286173ea428e5f87` を固定。 |
| 1 | study5 | `eval_pairs` 同一120対（`h5_l5_v1`、残392対未参照） | L5 事前登録評価（T21〜T27） | `results/L5/L5.csv`, `results/L5/messages.jsonl`, `results/L5/trials.jsonl`, `results/L5/l5_summary.json` | 条件・設定変更なし（主集計証跡として保持）。 |
| 2 | study5 | 保存済み `results/L5/messages.jsonl`（同一120対のみ、残392対未参照） | Wave 2 レビュ後の抽出器修正・CPU再採点（`l5_auto_blind_v2`、探索・監査再集計） | `results/L5/L5_rescored.csv`, `results/L5/paired_analysis_L5_rescored.json`, `results/L5/l5_rescored_summary.json` | GPU再実行なし。主集計ファイルは未変更で `保留` 判定不変。 |
| 3 | study5 | 保存済み `results/L5/messages.jsonl`（同一120対のみ、残392対未参照） | PR #1 レビュー後の矛盾優先修正・CPU再採点（`l5_auto_blind_v3`、版分離再集計） | `results/L5/v3_contradiction_first/L5_rescored_v3.csv`, `results/L5/v3_contradiction_first/paired_analysis_L5_rescored_v3.json`, `results/L5/v3_contradiction_first/l5_rescored_v3_summary.json` | GPU再実行なし。`v1`/`v2` の既存出力は無改変。全9条件で `contradiction_districts=0`、`保留` 判定不変。 |
