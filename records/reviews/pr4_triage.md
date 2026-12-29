# PR #4 外部レビュー対応記録

2026-12-29 に受領した Round 1 外部レビュー2件（差分: `51acd73..1027c2a`）の指摘9件への対応方針と検証結果を記録します。GPU再測定、`records/vision_preflight_{2b_cpu,2b_cuda,4b_cuda}.json`、`docs/Signal_Research_Plan.pdf`、および凍結された PR #1〜#3 のファイルは変更されていません。コード・進捗表・テストの修正はコミット `ef22d53`（`ef22d53aa6789b0b8687f0989b66d9712237fb7a`）に反映されました。

## 対象レビュー（原文リンク）

- [Review PR4 R1 (GPT-6.3-Astra): Visual Communication Plan, Tracker \& VLM CUDA Preflight](t3-thread://v2/02339952-7e5d-419f-93de-fe40a3f60db8/mcp:launch:d397a34d46cfceac256073195b6111905950e04cd1a9ade2643daba6ae9de833)
- [Review PR4 R1 (Claude Fable 5.2): Visual Communication Plan, Tracker \& VLM CUDA Preflight](t3-thread://v2/02339952-7e5d-419f-93de-fe40a3f60db8/mcp:launch:0312c544bbcd519e4fdb994a8cfe93e48e3d3d192f498c44b4631606b26d4b4d)

## Round 1 指摘と対応一覧

重要度の原文表記は各スレッドを参照してください。

| ID | 対象・概要 | 判定 | 根拠と修正・検証内容 |
|---|---|---|---|
| `R1-A1` | `quadrant_pixel_features` の浮動小数丸めによる同点判定の誤り防止 | 採択・完了 | `experiments/vision/preflight.py` で `int64` と Python `int` の厳密整数キー（`y_i = 2126*r + 7152*g + 722*b`、`rb_sum`、`y_sum`、`var_num = n_pix * y2_sum - y_sum * y_sum`、`det_sum`）により順位付けと同点判定を行うよう変更。`tests/test_vision_preflight.py` に単色4象限（`(100,100,100)`、`(0,0,0)`、`(50,80,20)`、`(200,200,200)`）の回帰テストを追加し通過。 |
| `R1-A2` | `single_image_peak_reserved_bytes` 超過時の `V5-01` 実行前停止 | 採択・完了 | `image_smoke` で `single_image_peak_reserved_bytes > limit_bytes` の場合に `verify_spatial_alignment` と `verify_receiver_injection` を呼ばず `RuntimeError` を送出するよう変更。`tests/test_vision_preflight.py` に単一画像超過時・`V5-01` 後超過時の検証テストを追加し通過。 |
| `R1-A3` | ハードリンク非対応保存先の事前拒否と非原子 `xb` フォールバック廃止 | 採択・完了 | `preflight.py` に `_check_hardlink_support` を追加し、`image_smoke` および `gpu_lock` 取得前に検査（非対応時は部分ファイルを作らず `OSError(ENOTSUP)`）。`_write_json_atomic` から `out_path.open("xb")` フォールバックを除去し、`os.link` を唯一の公開経路とした。単体テスト通過。 |
| `R1-A4` | `state.archive` 存在時の `v3` JSON 取込確認メッセージの警告欠落 | 採択・完了 | `scripts/build_tracker.py` `importFile` に `state.archive ? "現在の旧版の記録は置き換えられます。" : ""` を復元し、`Signal_Tracker.html` を再生成。`tests/test_tracker.js` に同文言のアサーションを追加し通過。 |
| `R1-A5` | CUDA 実行例の `--out` に保存済みパスが指定されていた点 | 採択・完了 | [README.md](../../experiments/vision/README.md) の実行例を未使用の `runs/vision_preflight_2b_cuda.json` へ変更し、保存済み記録（`records/vision_preflight_{2b,4b}_cuda.json`）への参照を別記。 |
| `R1-F1` | 互換性のない `visual.version` を含む JSON 取込時の `validate()` 例外維持 | 不採用（既存設計維持） | `restore()` で `blocked=true` にして保存済み `V5`/`V6` 記録の無断上書きを防ぐ設計契約と `tests/test_tracker.js` の既存アサーションを維持し、`scripts/build_tracker.py:357` のコメントのみ明確化して `Signal_Tracker.html` を再生成。 |
| `R1-F2` | `rope_deltas` および 2B 一様黒背景 `vision_merger` の解釈的表現の修正 | 採択・完了 | [README.md](../../experiments/vision/README.md) と [plan.md](../../docs/plan.md) で「不具合」「再配分」を排し、`inputs_embeds` 単独呼び出しでの仕様上の持ち越し、2B一様黒背景の実測 `[7, 9, 4, 15]`（期待値と3か所不一致、首位差 `0.0064〜0.3403`）、および仕組みが未判断である範囲を明記。 |
| `R1-F3` | 合成テクスチャ・同点拒否・実モード模擬・保存記録ヘッダーのテスト補強 | 採択・完了 | `tests/test_vision_preflight.py` で `_synthetic_textured_canvas` の SHA-256（`f4d44d27372533c23a34ef4094df35d58eb6d0a5b789e2cc75c974110598ef45`）・形状・最小/最大値 `(56, 230)`、厳密 argmax の同点 `ValueError`、模擬モデルによる `verify_spatial_alignment(tiny=False)` の合格・不一致 `ValueError`、および保存済み記録の `repo`/`revision`/`transformers`/`limit_bytes` 検査を追加。`vision-venv` で `7/7`（スキップ0）、`tests` 69/69、`pilot` 16/16、`experiments` 68/68、`main-venv` 69/69（1スキップ）・16/16・68/68 通過。 |
| `R1-F4` | `--out` 書き込み失敗時の標準出力欠落防止 | 採択・完了 | `preflight.py` `main` で `_write_json_atomic` より先に標準出力へ JSON（`ensure_ascii=False, allow_nan=False`）を出力する順序へ変更。書き込み失敗時にも有効JSONが標準出力へ出る単体テストを追加し通過。[README.md](../../experiments/vision/README.md) へ出力順序と事前拒否動作を追記。 |

## Round 2 差分レビュの採否記録

2026-12-29 に受領した Round 2 差分レビュー2件（差分: `1027c2a..422eb20`）への対応を記録します。コードコメントの修正と `Signal_Tracker.html` 再生成はコミット `0365b0a`（`0365b0a52802a8f84cec916b1620396f5c1bfe66`）に反映されました。GPU再測定および `records/vision_preflight_*.json` の変更は行っていません。外部レビューは2ラウンドで収束し、Round 3 は実施しません。

- [Review PR4 R2 (GPT-6.3-Astra): Delta Verification](t3-thread://v2/02339952-7e5d-419f-93de-fe40a3f60db8/mcp:launch:35966353826a7b5ba9dbb63093d7302811162811a9d74451166de13ae461b3ab)
- [Review PR4 R2 (Claude Fable 5.2): Delta Verification](t3-thread://v2/02339952-7e5d-419f-93de-fe40a3f60db8/mcp:launch:21dc6f30118caed559123727afe8e4456847a680e95888fad209aaa0947c4279)

| ID | 対象・概要 | 判定 | 根拠と修正・検証内容 |
|---|---|---|---|
| `R2-A1`・`R2-F3` | CUDA 実行例における `runs` ディレクトリ事前作成の欠落 | 採択・完了 | [README.md](../../experiments/vision/README.md) の実行例直前に `mkdir -p runs` を追記し、`--out` が既存の親ディレクトリを要求する旨と Windows での作成方法を明記。 |
| `R2-A2`・`R2-F2` | `scripts/build_tracker.py:357` のコメント表現不整合 | 採択・完了 | コミット `0365b0a` で `until exported.` を `until a compatible JSON is imported.`（`importFile` 630行の `blocked = false` に整合）へ修正し、`Signal_Tracker.html` を再生成。`node tests/test_tracker.js` 通過。 |
| `R2-A3` | `docs/plan.md` 620行への首位・次点差の併記 | 採択・完了 | [plan.md](../../docs/plan.md) の `[7, 9, 4, 15]` 直後に `（首位と次点の差 0.0064〜0.3403）` を追記。 |
| `R2-F1` | `R1-A1` 前の保存済みJSON浮動小数点値との差の記録 | 採択・完了 | `quadrant_pixel_features` で保存済み `vision_preflight_{2b,4b}_cuda.json` と照合し、差が `1.2e-16` 以内（実測最大差 `1.110e-16`）、全4特徴の `argmax` と `tie=false` が一致する旨を [README.md](../../experiments/vision/README.md) に追記。 |

## オーナーレビュー（f18127a）への対応記録

2026-12-29 に受領したオーナーレビュー（[`pullrequestreview-6539831497`](https://github.com/yujihama/beyond-tokens/pull/4#pullrequestreview-6539831497)、`PRR_kwDOWjsp3M8AAAABhc3oyQ`、対象 HEAD: `f18127a`）の全4件のインライン項目およびレビュー本文（`V5-02〜V5-05` 残作業・PDF測定前版の注記）への対応を記録します。PR #3（`f503b7c`）をマージコミット `a853706` で統合した後、コード・進捗表・テストの修正をコミット `71685c6`（`71685c6838368c3bfae4c7869a9813fa89f02269`）に反映しました。GPU再測定、`records/vision_preflight_*.json`、`docs/Signal_Research_Plan.pdf`、および `results/model_screening/*` の変更は行っていません。

| ID | 対象・概要 | 判定 | 根拠と修正・検証内容 |
|---|---|---|---|
| `5081708823` | `[P2]` 進捗表 `localStorage` の `visual` キー分離と移行・保護 | 採択・完了 | `scripts/build_tracker.py` に `visualKey = "local.signal-visual"`、`blocked`/`visualBlocked` 分離、`validatePlan`/`validateVisual` 分割（`validate(x)` 契約維持）、旧 `key` からの移行、独立 `persist()`、`importFile` での `visualBlocked` 制御を実装し、`Signal_Tracker.html` を再生成。`tests/test_tracker.js` に旧移行・PR #3 往復・復元不能 `visual.version` 保護（`visualKey`/旧 `key` 双方）の3回帰テストを追加し通過。 |
| `5081708829` | `[P2]` 同一画像・異特徴で正解象限が分かれる質問対の検査 | 採択・完了 | `experiments/vision/preflight.py` に `FEATURES`、`build_four_way_decoupled_stimulus()`、`evaluate_same_image_feature_contrasts()` を追加。`tests/test_vision_preflight.py` で分離4象限刺激（6組・短絡基準 `0.25`/`0.0`・オラクル `1.0`/`1.0`）と交絡4画像群（0組・`brightness` 短絡 `1.0`・`has_decoupled_pairs=False`）等を検証。[plan.md](../../docs/plan.md) 16節と [README.md](../../experiments/vision/README.md) に追記。 |
| `5081708836` | `[P2]` リサイズ前 ICC→sRGB 変換と非 sRGB EXIF 拒否 | 採択・完了 | `preflight.py` `_load_resized_rgb` で高ビット深度・浮動小数・アルファ付きモードを拒否し、`ImageCms.profileToProfile` によるリサイズ前 sRGB 変換、ICCなし非 sRGB EXIF `ColorSpace` 拒否、タグなし sRGB 扱い、リサイズ後 `icc_profile` 除去を実装。`tests/test_vision_preflight.py` で Adobe RGB ICC PNG、破損 ICC、EXIF `ColorSpace=65535`、RGBA、16-bit PNG、およびオラクル・エンコーダー同一入力を検証。両文書に追記。 |
| `5081708842` | `[P3]` `inject_slots` による恒等性・スロット境界の直接検証 | 採択・完了 | `preflight.py` にモジュール関数 `inject_slots` を切り出し、恒等性検査（`reinjected_base == base_emb`）と相異なる BF16 厳密値での接頭・接尾保持・書込値検査を追加（JSONキー不変）。`tests/test_vision_preflight.py` に右1シフト・スロット入替のモンキーパッチ失敗テストを追加し通過（`vision-venv`: `test_vision_preflight.py` 9/9 スキップ0、`tests` 73/73、`pilot` 16/16、`experiments` 68/68、`main-venv`: 73/73［2スキップ］・16/16・68/68）。 |
| 本文 | `V5-02〜V5-05` 残作業リストと PDF 測定前版の明記 | 採択・完了 | [README.md](../../README.md) と [plan.md](../../docs/plan.md)（02節・28節）に `docs/Signal_Research_Plan.pdf` がCUDA測定前版である旨を追記し、PR #4 本文に `V5-01` `[x]`・`V5-02`〜`V5-05` `[ ]` の未実施リストと開始条件を追加。 |

## オーナーレビュー対応差分の確認記録

2026-12-29 に受領した差分確認レビュー2件への対応を記録します。PR #3（`c8b8885`）をマージコミット `67050ab` で統合した後、コード・進捗表・テストの修正をコミット `9b7fe56`（`9b7fe56622b05cff1a4c728130d2073a8450244d`）に反映しました。追加の外部レビューラウンドは実施しません。

- [Review PR3 \& PR4 Owner-Feedback Delta (GPT-6.3-Astra)](t3-thread://v2/02339952-7e5d-419f-93de-fe40a3f60db8/mcp:launch:3bb2658088a5b1a1a60464a212dad8a0b5540d008906908033becc220ad9fc62)
- [Review PR3 \& PR4 Owner-Feedback Delta (Claude Fable 5.2)](t3-thread://v2/02339952-7e5d-419f-93de-fe40a3f60db8/mcp:launch:3826353f36de91baefbf66a5e7533e14b5844b20f27b1a56e707578cb1fb0d17)

| ID | 対象・概要 | 判定 | 根拠と修正・検証内容 |
|---|---|---|---|
| `D-A1` | 進捗表 `local.signal-visual` 移行時の容量超過失敗で未移行データが失われる問題 | 採択・完了 | コミット `9b7fe56`（`scripts/build_tracker.py`、`Signal_Tracker.html`、`tests/test_tracker.js`）で `hasUnmigratedVisual` / `unmigratedVisual` を導入。`visualKey` への書込失敗時は `key` を書き換えずに保持し、`persist()` 時に `visualKey` 再試行と `key` への温存、`hasVisual === true` 取込時のクリアを実装。容量超過回帰テストを追加し `node tests/test_tracker.js` 通過。 |
| `D-A2`・`D-F3` | Pillow デコード前生モードの 16-bit 判定と ICC なし `CMYK` 拒否 | 採択・完了 | コミット `9b7fe56`（`experiments/vision/preflight.py`、`tests/test_vision_preflight.py`）で `exif_transpose` 前の `src.tile` 生モード（`str`/`tuple` 双方）の `"16"`/`"32"`/`"F"` 検査、TIFF `BitsPerSample`（`tag_v2.get(258)`）検査、および `exif_transpose` 後の ICC なし `CMYK` 拒否を実装。16-bit RGB PNG（`RGB;16B`）と ICC なし `CMYK` TIFF テストを追加し通過（`vision-venv`: `9/9` スキップ0）。[README.md](../../experiments/vision/README.md) に追記。 |
| `D-A3`・`D-F1` | 差分確認スレッド上の確認・整理事項 | 確認済み | 詳細と重要度の原文は上記2スレッドを参照。追加のコード変更なしで最終確認完了。 |
| `D-F2` | 本表の `5081708836` 重要度表記の修正 | 採択・完了 | 本ファイルの `5081708836` 行の表記を `[P3]` から `[P2]` へ修正。 |
| `D-F4` | `best_question_blind_accuracy` の全規則上界化と `constant_quadrant_accuracy` 公開 | 採択・完了 | コミット `9b7fe56`（`preflight.py`、`tests/test_vision_preflight.py`）で `constant_quadrant_accuracy` を返却し、`best_question_blind_accuracy` を画像ごとの最頻正解象限の上界（`sum(max(Counter(...).values())) / n_questions`）へ変更。混合4画像テスト（`0.75 > 0.625`）・交絡 `1.0`・分離 `0.25` を検証し [README.md](../../experiments/vision/README.md) に追記。 |
| `D-F5` | `README.md` の PDF 注記表現の統一 | 採択・完了 | [README.md](../../README.md) 32行の注記をPDF 3ページ表記（4Bは前処理まで検査済み、実モデル正答率と最大予約VRAMは未測定）に合わせて修正。 |

## 2回目オーナーレビューおよび `V5-02`〜`V5-05` 実施対応記録

2026-12-29〜2026-12-30 に受領した2回目オーナーレビュー（[`pullrequestreview-6540386831`](https://github.com/yujihama/beyond-tokens/pull/4#pullrequestreview-6540386831)、対象 HEAD: `79a9d01`）の全3インライン指摘、内部静的監査（`#115`）の `[P2]` 2件、および範囲拡張コメント（[`issuecomment-8176254212`](https://github.com/yujihama/beyond-tokens/pull/4#issuecomment-8176254212)）への対応を記録します。`records/vision_preflight_{2b_cpu,2b_cuda,4b_cuda}.json`、`docs/Signal_Research_Plan.pdf`、および凍結された PR #1〜#3 のファイルは変更されていません。コミットハッシュおよび外部レビュー（Astra / Fable）スレッドリンクは、コミット・差分レビュー完了後に確定値へ更新します。

| ID | 対象・概要 | 判定 | 根拠と修正・検証内容 |
|---|---|---|---|
| `5082174562` | `[P2]` 進捗表 `persist` の編集側キー限定更新 | 採択・実装済み（コミット前） | `scripts/build_tracker.py` の `persist(target = "both")` を変更し、`edit()` が `"visual"` / `"plan"` を、旧形式・`visual` なし `v3` 取込が `"plan"` のみを書き込むよう分離し、`Signal_Tracker.html` を再生成。`tests/test_tracker.js` に2タブ逆順・並行編集の回帰テストを追加し通過。 |
| `5082174571` | `[P3]` `key.visual` と `visualKey` の競合時双方保持 | 採択・実装済み（コミット前） | `scripts/build_tracker.py` に `conflictVisual` と `sameVisual()` を追加し、不一致時は `key.visual` を削除せず双方保持して警告を表示し、`visual` 付き `v3` JSON 取込時のみ解除する挙動を実装。回帰テスト追加・`node tests/test_tracker.js` 通過。 |
| `5082174579` | 切り詰め／空の埋め込み `icc_profile` の拒否 | 採択・実装済み（コミット前） | `experiments/vision/preflight.py` `_load_resized_rgb` で `exif_transpose` 前後に `"icc_profile" in info` の存在確認と値検証を分離し、`None`・非bytes・空 bytes を `ValueError` で拒否。回転＋切り詰め JPEG・空 `b""` ICC テストを追加し、`beyond-tokens-vision-venv` で `test_vision_preflight.py` `9/9 OK`（スキップ0）。 |
| `#115` `[P2]` 2件 | `hasUnmigratedVisual` 下での `persist("plan")` 上書きおよび `visualBlocked` 時破損データ書込 | 採択・実装済み（コミット前） | `hasUnmigratedVisual && !visualBlocked` ガードと `existingVis = localStorage.getItem(visualKey)` 事前確認（非 null かつ不一致なら `conflictVisual` へ昇格）を追加し、回帰テスト6・7を追加。`node tests/test_tracker.js` 通過。 |
| `issuecomment-8176254212` | `V5-02`〜`V5-05` の本PR内実施と事前登録・実測報告・V6候補設定の記録 | 採択・計測完了（コミット前） | [dataset.py](../../experiments/vision/dataset.py)・[v5_manifest.json](../../experiments/vision/v5_manifest.json)（CC0 `384` 親・`576` 枚）・[v5_study.py](../../experiments/vision/v5_study.py) を実装し、Stage A（`V5-03`）・Stage B（`dev` 凍結）・Stage C（[preregistration_V5.md](../preregistration_V5.md)）・Stage D（`v5_eval` 再学習なし評価、全 `gate_verdict_allowed=false`、判定**保留**）を完了。[visual_v5_pr4.md](../visual_v5_pr4.md) と `results/vision/v5_study/*` に記録。`test_vision_v5.py` `13/13 OK`（両仮想環境）、`v5_study --verify` `verified=true`。 |

### 外部差分レビュー（予定欄）

- コミット確定後に実施する外部レビュー（Astra / Fable）のリンクと採否をここに追記します（未実施）。
