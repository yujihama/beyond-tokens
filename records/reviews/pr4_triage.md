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

2026-12-29〜2026-12-30 に受領した2回目オーナーレビュー（[`pullrequestreview-6540386831`](https://github.com/yujihama/beyond-tokens/pull/4#pullrequestreview-6540386831)、対象 HEAD: `79a9d01`）の全3インライン指摘、内部静的監査（`#115`）の `[P2]` 2件、および範囲拡張コメント（[`issuecomment-8176254212`](https://github.com/yujihama/beyond-tokens/pull/4#issuecomment-8176254212)）への対応を記録します。`records/vision_preflight_{2b_cpu,2b_cuda,4b_cuda}.json`、`docs/Signal_Research_Plan.pdf`、および凍結された PR #1〜#3 のファイルは変更されていません。これらの変更はローカルコミット `301091b`（`301091b6debf56116ddf6c48c7ea52c3c28445f3`）に反映されました。

| ID | 対象・概要 | 判定 | 根拠と修正・検証内容 |
|---|---|---|---|
| `5082174562` | `[P2]` 進捗表 `persist` の編集側キー限定更新 | 採択・完了 | コミット `301091b`（`scripts/build_tracker.py`、`Signal_Tracker.html`、`tests/test_tracker.js`）で `persist(target = "both")` を変更し、`edit()` が `"visual"` / `"plan"` を、旧形式・`visual` なし `v3` 取込が `"plan"` のみを書き込むよう分離。2タブ逆順・並行編集の回帰テスト通過。 |
| `5082174571` | `[P3]` `key.visual` と `visualKey` の競合時双方保持 | 採択・完了 | コミット `301091b` で `conflictVisual` と `sameVisual()` を追加し、不一致時は `key.visual` を削除せず双方保持して警告を表示し、`visual` 付き `v3` JSON 取込時のみ解除する挙動を実装。 |
| `5082174579` | 切り詰め／空の埋め込み `icc_profile` の拒否 | 採択・完了 | コミット `301091b`（`experiments/vision/preflight.py`、`tests/test_vision_preflight.py`）で `exif_transpose` 前後に `"icc_profile" in info` の存在確認と値検証を分離し、`None`・非bytes・空 bytes を `ValueError` で拒否。`vision-venv` で `test_vision_preflight.py` `9/9 OK`（スキップ0）。 |
| `#115` `[P2]` 2件 | `hasUnmigratedVisual` 下での `persist("plan")` 上書きおよび `visualBlocked` 時破損データ書込 | 採択・完了 | コミット `301091b` で `hasUnmigratedVisual && !visualBlocked` ガードと `existingVis = localStorage.getItem(visualKey)` 事前確認を追加し、回帰テスト6・7通過。 |
| `issuecomment-8176254212` | `V5-02`〜`V5-05` の本PR内実施と事前登録・実測報告・V6候補設定の記録 | 採択・計測完了 | コミット `301091b` で [dataset.py](../../experiments/vision/dataset.py)・[v5_manifest.json](../../experiments/vision/v5_manifest.json)（CC0 `384` 親・`576` 枚）・[v5_study.py](../../experiments/vision/v5_study.py)・[preregistration_V5.md](../preregistration_V5.md)・[visual_v5_pr4.md](../visual_v5_pr4.md)・`results/vision/v5_study/*` を追加（全 `gate_verdict_allowed=false`、判定**保留**）。 |

## Round 1 外部レビュー（`301091b`、`V5-02`〜`V5-05`）への対応記録

2026-12-30 に受領した Round 1 外部レビュー2件（対象 HEAD: `301091b`、GPU再測定なし、凍結10ファイル不変）への対応を記録します。コード・テスト修正および CPU 再集計結果はコミット `5ed8075`（`5ed8075d439cb2aaacdc0bb7c6ca6565039b3d08`）へ反映されました。

- [Review PR4 V5 Study (GPT-6.3-Astra): 6540386831 \& V5-02..V5-05](t3-thread://v2/02339952-7e5d-419f-93de-fe40a3f60db8/mcp:launch:9759f87dbe4fae49f1c100fc62d251ef97b5b2261d7a1d59c2f3bee823857f8d)（`CHANGES_REQUESTED`、`0 [P1]`、`5 [P2]`、`3 [P3]`）
- [Review PR4 V5 Study (Claude Fable 5.2): 6540386831 \& V5-02..V5-05](t3-thread://v2/02339952-7e5d-419f-93de-fe40a3f60db8/mcp:launch:9bbeced06210138205a18daa06f9359b185e68ab16e3ed15d186f7095cefbd5f)（`CHANGES_REQUESTED`、`0 [P1]`、`4 [P2]`、`4 [P3]`）

| ID | 対象・概要 | 判定 | 根拠と修正・検証内容 |
|---|---|---|---|
| `V5-R1-A1`・`V5-R1-F6b` | `hasUnmigratedVisual` 下で別タブが `visualKey` を作成した後に `V6` 等を編集した場合の両方保持 | 採択・実装済み | `scripts/build_tracker.py` に `visualInPlanKey`・`writePlanVisualOnly()` を追加し、`existingVis !== null && !sameVisual(...)` 時は `visualKey` を上書きせず `conflictVisual` を `key.visual` に保持。`tests/test_tracker.js` 回帰8を追加・通過。 |
| `V5-R1-A2`・`V5-R1-F2` | 強制選択採点と `A`〜`D` 外誤答扱いの記述差および `strict_valid_*` 感度集計 | 採択・再集計済み | `v5_study.py` で `strict_valid_score` / `strict_valid_accuracy` / `strict_valid_parent_mean_accuracy` / `strict_valid_bootstrap` を追加し、CPU 再集計で `v5_summary.json` を更新（主比較3件の差 `0.000000`）。[visual_v5_pr4.md](../visual_v5_pr4.md) に8条件の表と変化した補助2比較の区間を記録。 |
| `V5-R1-A3`・`V5-R1-F1` | `results/vision/v5_study/*.csv` の LF 改行属性 | 採択・実装済み | `.gitattributes` 4行目に `results/vision/v5_study/*.csv text eol=lf` を追記（`*.csv text eol=crlf` 維持）。`git check-attr eol` で `eol: lf` を確認。 |
| `V5-R1-A4`・`V5-R1-F4` | `extract-and-generate` の既定分割と `v5_eval` 事前登録・`dev_selection.json` 検査 | 採択・実装済み | 既定 `target_splits` を `("train", "dev")` に変更し、`"v5_eval"` 含む実行では `gpu_lock` 取得前に `--prereg-path` と `dev_selection.json`（`manifest_sha256`・`model_key` 一致）を必須化、出力に `prereg_sha256` を保存。既存 [extract_summary_4b_v5_eval.json](../../results/vision/v5_study/extract_summary_4b_v5_eval.json) が検査追加前の実行であることを [visual_v5_pr4.md](../visual_v5_pr4.md) に明記。 |
| `V5-R1-A5` | 信号 `.pt`・`messages.jsonl`・チェックポイントのメタデータ照合 | 採択・実装済み | `_expected_signal_meta` / `_load_and_validate_signal_pt` を追加し、`srgb_448_sha256`・`model_key`・`revision`・`layer_indices` 不一致を拒否。`messages.jsonl` / `partial_*.jsonl` / `ckpt_meta` にも照合項目を保存し、単体テスト通過。 |
| `V5-R1-A6` | `_message_variant` の上限長ちょうどでの EOS 終了と切断の分離 | 採択・再集計済み | `token_limit` / `byte_limit` の `receiver_truncated`・`stop_reason` 判定を修正し、`eos_stop_rate` / `limit_stop_rate` を追加。CPU 再集計で `free_ja_regen_32` 切断率が `0.8047` → `0.7734`（長さ32で `eos` の `4` 件を分離）に更新された点を [visual_v5_pr4.md](../visual_v5_pr4.md) に反映。 |
| `V5-R1-A7`・`V5-R1-F7` | `m_bonferroni=1` 時の `lower98_33`/`upper98_33` キー抑制 | 採択・実装済み | `stratified_paired_bootstrap_bonferroni` で `m_bonferroni <= 1` 時は省略、`m_bonferroni != 3` 時は動的キー名へ変更。凍結 `dev_start_check.json` が修正前保存である旨を [visual_v5_pr4.md](../visual_v5_pr4.md) に明記。 |
| `V5-R1-A8` | `audit_japanese_text_facts` の複数行単一象限見出し追跡 | 採択・再集計済み | `active_quad` 行単位追跡を実装し、`v5_message_stats.json` を再集計（`structured_ja_2048` 読取請求数 `0.375` → `16.3984`、再現率 `0.0273` → `0.5313` 等、依然 `automated_rule_reader_not_human`）。[visual_v5_pr4.md](../visual_v5_pr4.md) に反映。 |
| `V5-R1-F3` | `docs/plan.md` 28.3節3項の停止規定からの逸脱明記 | 採択・実装済み | `select_start_check_model` の docstring、[plan.md](../../docs/plan.md) 621行、および [visual_v5_pr4.md](../visual_v5_pr4.md) で、両方未達時の課題見直し規定から逸脱した PR #4 診断計測（判定保留）である旨を明記。 |
| `V5-R1-F5` | 競合時の別側画像記録を書き出すUIボタン | 採択・実装済み | `scripts/build_tracker.py` に `#conflict-save`（`未統合の画像記録を保存する`）と `syncConflictUI()` を追加し、`Signal_Tracker_conflict.json` ダウンロード・再取込解除の回帰10を追加・通過。 |
| `V5-R1-F6a` | 容量超過中の `V5` 編集内容の保持と回復後移行 | 採択・実装済み | `hasUnmigratedVisual && !visualBlocked && writeVisual` 時に `unmigratedVisual` を更新して `key.visual` へ保持し、回復後の `persist("plan")` で移行する回帰9を追加・通過。 |
| `V5-R1-F8a` | `visual_v5_pr4.md` の保留条件重複の整理 | 採択・完了 | 冒頭と最終節の重複を削除し、`## 要約` と `## V5-03` の各1回に整理。 |
| `V5-R1-F8b` | `experiments/vision/README.md` 15行の述語終了 | 採択・完了 | [README.md](../../experiments/vision/README.md) 15行の括弧内を述語止めへ修正。 |

## Round 2 差分レビュー（`5ed8075`）と最終補修正記録

2026-12-30 に受領した Round 2 差分レビュー2件（対象 HEAD: `5ed8075d439cb2aaacdc0bb7c6ca6565039b3d08`、GPU再測定なし、凍結10ファイルおよび `v5_summary.json` / `v5_message_stats.json` 不変）の結果と対応を記録します。レビュー収束を妨げる往復を避けるため、以下の限定補修正コミット（`Require generation cache metadata in GPU stages and record Round 2 review`）の後に Round 3 外部レビューは実施しません。

- [Review PR4 V5 R2 Delta (GPT-6.3-Astra): R1 Fixes Verification](t3-thread://v2/02339952-7e5d-419f-93de-fe40a3f60db8/mcp:launch:5b1dd60a29f16e536003307b45113f271529434912538d376314800bf054b882)（`CHANGES_REQUESTED`、`17/18 PASS`、`0 [P1]`、`1 [P2]`、`0 [P3]`）
- [Review PR4 V5 R2 Delta (Claude Fable 5.2): R1 Fixes Verification](t3-thread://v2/02339952-7e5d-419f-93de-fe40a3f60db8/mcp:launch:475baa8bba1e15d65a68e7a7398c154cfe1b752b531ee09865214c0eae1f2240)（`APPROVE`、`16/16 PASS`、`0 [P1]`、`0 [P2]`、`4 [P3]`）

| ID | 対象・概要 | 判定 | 根拠と修正・検証内容 |
|---|---|---|---|
| Astra `[P2]`・Fable `[P3]-1` | `_validate_gen_row_meta` 既定で旧キャッシュのメタデータ欠落が通る問題 | 採択・実装済み | `experiments/vision/v5_study.py` の `_validate_gen_row_meta` に `allow_legacy_missing: bool = False` を追加し、GPU 経路（`extract-and-generate`、`train-and-eval`）では欠落メタデータを拒否／再生成対象とし、`recompute_cached_eval_summaries` のみ `allow_legacy_missing=True` を明示。単体テストを追加。 |
| Fable `[P3]-2` | `recompute_cached_eval_summaries` の検証前上書き防止 | 採択・実装済み | 一時ディレクトリへ CSV と仮 `v5_summary.json` を書き出して `verify_v5_summary` を先に通し、成功時のみ `out_dir` の2 JSON を更新する順序へ変更。失敗時未上書きテストを追加。 |
| Fable `[P3]-3` | `strict_valid_*` に対する `--verify` と `--stage recompute-eval-summary` の検証範囲明記 | 採択・完了 | [visual_v5_pr4.md](../visual_v5_pr4.md) の `strict_valid_*` 節に、強制選択 CSV に基づく `--verify` の検証範囲と全再計算経路を明記。 |
| Fable `[P3]-4` | 本ファイルの Round 1 コミット確定および Round 2 完了記録 | 採択・完了 | 上記 Round 1 記述を `5ed8075` 反映済みに更新し、本節を追記。 |

## Round 1 外部レビュー（`a462571`、Colab V5 再検証）への対応記録

2026-12-31 に受領した Round 1 外部レビュー2件（差分: `e30e898..a462571aa40b156b8db6f5ff170a26baa47ad78d`）の全10件の統合指摘への対応を記録します。コード・文書・テストの修正はコミット `a3f6fb9`（`a3f6fb92093fbeb131c9b9b51e55f6748c816886`）に反映され、全単体テスト `121/121` 件が通過しました。凍結ファイル（初回 V5 の11ファイル、`records/preregistration_V5_colab.md`［SHA-256 `756060b920659010b9989f53572f9f2a3d2757fabf20a5e41fab6e8125181a38`］、`experiments/vision/v5_colab_manifest.json`、`results/vision/v5_colab/dataset_audit.json`、`experiments/vision/v5_colab_v2_manifest.json`、`results/vision/v5_colab/dataset_audit_v2.json`、`results/vision/v5_colab/v5c_r1/**`、`results/vision/v5_colab/v5c_r2/**` の既存結果、PR #1〜#3 のファイル）および `eligible_for_v6=false` は変更されていません。

- [PR #4 Review R1 (GPT-6.3-Astra)](t3-thread://v2/02339952-7e5d-419f-93de-fe40a3f60db8/mcp:launch:1af83dce77e7f8d3b4044320c2fad407916125944e7788e290b4c9fdd0ae34da)
- [PR #4 Review R1 (Claude Fable 5.2)](t3-thread://v2/02339952-7e5d-419f-93de-fe40a3f60db8/mcp:launch:3ac32bec9e5590e305647570ad6f0c55387269ac8b0a7cd5488db374b513f723)

| ID | 対象・概要 | 判定 | 対象ファイル・対応内容 |
|---|---|---|---|
| `Astra #1`・`Fable #1` | キャッシュキーへの `eval_batch_size` / `recv_bs` / `gen_batch_size` 追加と `dev`/`v5_eval` バッチ差開示 | 採用 | `experiments/vision/colab_v5.py`、`tests/test_vision_colab.py`、`records/visual_v5_colab_pr4.md`（バッチ変更時のキャッシュ無効化テストおよび `eval_batch_size=16` 対 `4` 履歴の明記） |
| `Astra #2`・`Fable #7` | `_check_v5_eval_prereqs` 統合と `adapters_sha256` 厳密照合 | 採用 | `experiments/vision/colab_v5.py`、`tests/test_vision_colab.py`（抽出・評価双方で `dev_start_check.json`・`adopted==True`・LF事前登録票・`dev_selection["adapters_sha256"]` 完全一致を必須化） |
| `Astra #3`・`Astra #4` | `verify_colab_summary` の多重比較数・`message_stats.json`・`accuracy`/`strict_valid_bootstrap` 検査強化 | 採用 | `experiments/vision/colab_v5.py`、`tests/test_vision_colab.py`（`fe101599` `summary.json` 通過維持、改ざん4経路の拒否テスト追加） |
| `Fable #3` | 監査JSON相対POSIXパス化、補助スクリプト生成物の由来明記、`eval_reference_ceilings.json` 照合 | 採用 | `experiments/vision/colab_dataset.py`、`experiments/vision/colab_v5.py`、`experiments/vision/README.md`、`records/visual_v5_colab_pr4.md`（凍結済み監査JSON2件は不変） |
| `Astra #5`・`Fable #5` | 場面3層と `場面×難易度帯` 9層感度分析の比較および `docs/plan.md` 16節との差異明記 | 採用 | `records/visual_v5_colab_pr4.md`（`eval_parents.csv` から再計算した9層非事前登録行を追記、`eligible_for_v6=false` 不変） |
| `Astra #6` | 生成上限停止率と本文切詰／送信剥離率の分離および既存 `body_truncated_rate` 定義明記 | 採用 | `experiments/vision/colab_v5.py`、`experiments/vision/v5_study.py`、`tests/test_vision_colab.py`、`tests/test_vision_v5.py`、`records/visual_v5_colab_pr4.md`、`records/visual_v5_pr4.md` |
| `Astra #7` | 日本語複数特徴一意勝者パーサーの属性局所化と整数境界（`-1`/`0`/`1`）受理 | 採用 | `experiments/vision/colab_v5.py`、`experiments/vision/v5_study.py`、`tests/test_vision_colab.py`、`tests/test_vision_v5.py`、`records/visual_v5_colab_pr4.md`、`records/visual_v5_pr4.md` |
| `Astra #8`・`Fable #2` | `README.md`・`experiments/vision/README.md` の古い未実施表記修正、`v5_eval` コマンド追記、関連文書リンク追加 | 採用 | [README.md](../../README.md)、[experiments/vision/README.md](../../experiments/vision/README.md)（`qwen38_27b` `v5c_r2` のみ `unassessed_gpu_unavailable` と明記） |
| `Fable #4` | `train_metas`（12変換器）の追記と線形注入不整合対学習不足の分離不能性明記 | 採用 | `records/visual_v5_colab_pr4.md`（`ln 4 = 1.386294` との対比を追記） |
| `Fable #6`・`Fable #8` | `strict_valid` 注記・`const_slots` 対照追記、見出し述語統一・数値重複削減 | 採用 | `records/visual_v5_colab_pr4.md`（V6 資格判定は強制選択のみである旨を明記） |

## Round 2 差分レビュー（`a3f6fb9`、Colab V5 再検証）と最終補修正記録

2026-12-31 に受領した Round 2 差分レビュー2件（差分: `a462571..a3f6fb92093fbeb131c9b9b51e55f6748c816886`）では、両レビューとも `NO_BLOCKING_FINDINGS`（`0 [P1]`）と判定されました。残る `[P2]`・`[P3]` の補修正を実施したうえで、外部レビュー上限の2ラウンドに達したため Round 3 は実施しません。凍結ファイルおよび `eligible_for_v6=false` は不変です。

- [PR #4 Review R2 Delta (GPT-6.3-Astra)](t3-thread://v2/02339952-7e5d-419f-93de-fe40a3f60db8/mcp:launch:9c5ff9fcae1cd5ba7d78512071f33786583db831f2905d8b6dccb107f35f28d4)（`NO_BLOCKING_FINDINGS`、`0 [P1]`）
- [PR #4 Review R2 Delta (Claude Fable 5.2)](t3-thread://v2/02339952-7e5d-419f-93de-fe40a3f60db8/mcp:launch:bcb3c7545483f342eb72a8d711e533ce247caf036f92bb4a2a6f8239500321a4)（`NO_BLOCKING_FINDINGS`、`0 [P1]`）

| ID | 対象・概要 | 判定 | 対象ファイル・対応内容 |
|---|---|---|---|
| `Astra R2 #1` | `[P2]` `train-and-eval` 生成行読込・JA チェックポイントメタデータへの `gen_batch_size` 適用 | 採用 | `experiments/vision/colab_v5.py`、`tests/test_vision_colab.py`（`4→1→4` 切替時の古い行・チェックポイント再利用防止、`--verify` 後方互換維持） |
| `Astra R2 #2` | `[P2]` `_check_v5_eval_prereqs` の `adopted is True` 厳密型判定 | 採用 | `experiments/vision/colab_v5.py`、`tests/test_vision_colab.py`（`"false"` や `1` を拒否する単体テスト追加） |
| `Astra R2 #3`・`Fable R2 #1`・`Fable R2 #2` | `[P2]`/`[P3]` `verify_colab_summary` の空 `arms` 拒否、CI 順序・範囲検査、`eval_reference_ceilings.json` 整合検査 | 採用 | `experiments/vision/colab_v5.py`、`tests/test_vision_colab.py`、`records/visual_v5_colab_pr4.md`（`-1.0 <= lower <= mean <= upper <= 1.0`、`eval_parents.csv` 単独では `strict_valid_bootstrap` 区間端点まで再計算できない旨を明記） |
| `Astra R2 #4` | `[P2]` 日本語複数特徴パーサーの「属性名〜直後の象限記号」間の値抽出修正 | 採用 | `experiments/vision/colab_v5.py`、`experiments/vision/v5_study.py`、`tests/test_vision_colab.py`、`tests/test_vision_v5.py`（`左上は赤み0.9、右上0.1、左下0.2、右下0.3。` 等の回帰テスト追加） |
| `Astra R2 #5` | `[P3]` `v5_study.py` の `sender_body_stripped` 判定前に末尾 EOS を除去 | 採用 | `experiments/vision/v5_study.py`、`tests/test_vision_v5.py`（本文32ID＋EOS・上限32で `False` となる回帰テスト追加） |
| `Fable R2 #3` | `[P3]` `emit-payload` での `--force-diagnostic` 引数伝搬 | 採用 | `experiments/vision/colab_v5.py`、`tests/test_vision_colab.py`（`extract-and-generate` 経路への伝搬と単体テスト追加） |
| `Fable R2 #4` | `[P3]` `_is_range_endpoint` の `-`/`から`・助数詞前空白・`レベル1` 除外対応 | 採用 | `experiments/vision/colab_v5.py`、`experiments/vision/v5_study.py`、`tests/test_vision_colab.py`、`tests/test_vision_v5.py` |
| `Fable R2 #5` | `[P3]` `visual_v5_colab_pr4.md` の重複整理・数値化・旧監査絶対パス注記、および `README.md` 10行の能動態統一 | 採用 | `records/visual_v5_colab_pr4.md`、[README.md](../../README.md) |

## オーナーレビュー #4（`11e202f`）への対応記録

2026-12-31 に受領したオーナーレビュー #4（[`pullrequestreview-6567530547`](https://github.com/yujihama/beyond-tokens/pull/4#pullrequestreview-6567530547)、対象 HEAD: `11e202f5fec2f7957dddf4b3994e804eec684650`）の本文指摘2件と全10件のインライン指摘（`RC 5103904997`〜`RC 5103905040`、計12項目）への対応と検証結果を記録します。初回修正と事後監査はコミット `21fb8b6`（`21fb8b6f6e42a6129cda5c3771b21786cce5a4b1`）に反映され、Python 単体テスト `124/124` 件、`node tests/test_tracker.js`、`v5_study --verify`、`colab_v5 --verify`、凍結済み追跡ファイル `174` 件のバイト一致、および `results/vision/**/*.json` `39/39` 件の LF 改行・`gate_verdict_allowed=false` が通過しました。凍結済みファイルおよび `eligible_for_v6=false` は変更されていません。

| ID | 問題の概要 | 判定 | 対象ファイル・対応内容 | 検証結果 |
|---|---|---|---|---|
| 本文(a) | `free_ja_bytes_2056` の実送信バイト数平均 `1,320.42` B が `quant_128_linear` 固定 `2,056` B と一致せず、上限一致は実送信バイト数一致を意味しない点 | 採用 | [visual_v5_colab_pr4.md](../visual_v5_colab_pr4.md)、[posthoc_diagnostics.json](../../results/vision/v5_colab/v5c_r2/gemma4_12b/controlled_768/posthoc_diagnostics.json)（実送信バイト数差と同バイト数比較が未評価である旨を明記） | `message_stats.json` と一致（`1320.421875` B 対 `2055.125` B）、`gate_verdict_allowed=false` 確認済み |
| 本文(b) | `decoder_layer12_4x4` 回帰の勝者正答率 `94.73%`（`0.947266`）が受信側Bの表読取経由でも保たれるか検証する次段階案の記録 | 採用 | [visual_v5_colab_pr4.md](../visual_v5_colab_pr4.md)（`train` の `decoder_layer12_4x4` のみで4象限特徴値回帰を学習し、質問提示前に凍結予測表をテキストでBへ渡す案を未実施の計画へ段階・開始条件付きで追記） | `AGENTS.md` 記述規則・リンク・LF 確認済み |
| `RC 5103904997` | 初回384親＋Colab416親の計800親事例に派生・クロップ・同一物体組が含まれ、`dataset_audit*.json` の「重複0件」検査範囲が未開示である点 | 採用 | [posthoc_diagnostics.json](../../results/vision/v5_colab/v5c_r2/gemma4_12b/controlled_768/posthoc_diagnostics.json)、[visual_v5_colab_pr4.md](../visual_v5_colab_pr4.md)（800親の系統監査、除外条件別の層化対応ブートストラップ再集計、「重複0件」の検査対象・非対象を明記） | `eval_parents.csv` からの7部分集合再集計一致、全部分集合で `eligible_for_v6=false` 確認済み |
| `RC 5103905006` | `build_numeric_table_text` の「細かい濃淡（隣接画素の輝度差平均）」内の「輝度」誤一致による `detail` 欠落（正答率 `0.75`）、および最上級句の節境界・負極性誤抽出 | 採用 | `experiments/vision/colab_v5.py`、`experiments/vision/v5_study.py`、`tests/test_vision_colab.py`、`tests/test_vision_v5.py`、[visual_v5_colab_pr4.md](../visual_v5_colab_pr4.md)（正規特徴注釈優先、括弧注釈内の他特徴抑制、節単位最上級、負極性除外、保存済み日本語監査への影響不明範囲の明記） | Python 単体テスト `124/124` 通過、`v5_eval` `controlled_768` 往復 `128/128 == 1.000000` 確認済み（追加境界条件は下記 Round 1 節で対応） |
| `RC 5103905008` | `dev_start_check.json` の SHA-256・メタデータ未束縛、および `start_conditions_met` の非 bool 許容 | 採用 | `experiments/vision/colab_v5.py`、`tests/test_vision_colab.py`（`_validate_start_check_doc` 共有化、事前登録票への `dev_start_check.json` SHA-256 記載検査、`type(...) is bool` 厳密検査） | `colab_v5 --verify` 通過、`v1` 差替・`"false"` 拒否確認済み（`task` 欠落厳密化は下記 Round 1 節で対応） |
| `RC 5103905016` | `--verify` で `--manifest` が任意扱いとなり、`v5_eval` の `(parent_id, stratum, tier)` 一致と重複なしが未検証だった点 | 採用 | `experiments/vision/colab_v5.py`、`experiments/vision/v5_study.py`、`tests/test_vision_colab.py`、`tests/test_vision_v5.py`（`colab_v5.py` で `--manifest` 必須化と3組一致、`v5_study.py` で指定時の重複なし・`(parent_id, stratum)` 一致） | 両 `--verify` 通過、存在しない `--manifest`・`dev` ID 差替・層改ざん拒否確認済み（省略時 `parser.error` 化は下記 Round 1 節で対応） |
| `RC 5103905019` | `experiments/vision/README.md` の `train-and-eval` 例で `--gen-batch-size 4` が欠落し、新規再実行例と凍結記録 `--verify` が混在していた点 | 採用 | [experiments/vision/README.md](../../experiments/vision/README.md)（`--gen-batch-size 4` 追加、作業用出力先への分離、`--verify` ブロック分離、修正仕様と `posthoc_diagnostics.json` リンク追記、`v5_study.py` 節も同様に分離） | `argparse` 引数一致・相対リンク・LF 確認済み（重複表現・小見出し・必須注記は下記 Round 1 節で対応） |
| `RC 5103905022` | 中断後の再開で途中バッチが別サイズで生成され得る点と、保存済みJSONから混在有無が判別不能な点 | 採用 | `experiments/vision/colab_v5.py`、`tests/test_vision_colab.py`、[visual_v5_colab_pr4.md](../visual_v5_colab_pr4.md)（固定バッチ分割、途中バッチ除去と原子再実行、`actual_gen_batch_size`・`gen_batch_child_ids`・`actual_gen_batch_sizes` 記録、保存済み記録の判別不能範囲明記） | Python 単体テスト `124/124` 通過（末尾破損行回復・別文脈行保持・バッチ原子的書込は下記 Round 1 節で対応） |
| `RC 5103905027` | `s3_*.json`・`s4_*_embed_linear.pt` が日本語本文・プロンプト・採点器版の変更で無効化されない点 | 採用 | `experiments/vision/colab_v5.py`、`tests/test_vision_colab.py`（`JA_SCORER_VERSION`、`ja_arm_input_sha256`、`ja_embed_input_sha256` の検査・保存） | Python 単体テスト `124/124` 通過（ヘッダ定数・質問文ハッシュ結合は下記 Round 1 節で対応） |
| `RC 5103905030` | チェックポイント・`adapters.pt` 保存前の VRAM 上限検査欠落、および再開時の最大予約 VRAM 引継ぎ欠落 | 採用 | `experiments/vision/colab_v5.py`、`tests/test_vision_colab.py`、[visual_v5_colab_pr4.md](../visual_v5_colab_pr4.md)（保存前 `_check_vram` 呼出、`step_peak_reserved_bytes` 保存・検証・最大値集約、既存 `36,375,101,440` B 対 `24,249,368,576` B 記録の維持） | Python 単体テスト `124/124` 通過（欠落時再計算扱いは下記 Round 1 節で対応） |
| `RC 5103905035` | `swapped` 条件が単一ランダム抽出（未使用43親・最大4回再利用）であり、ドナー偏りの定量評価が未記録だった点 | 採用 | [posthoc_diagnostics.json](../../results/vision/v5_colab/v5c_r2/gemma4_12b/controlled_768/posthoc_diagnostics.json)、[visual_v5_colab_pr4.md](../visual_v5_colab_pr4.md)（使用頻度ヒストグラム、全127他親期待値 `(32 - s_i) / 127` と層化ブートストラップ区間、`eligible_for_v6=false` 不変を記録） | `TRAIN_SEED=20261230` 再現、`E[swapped]=0.249884657972`、`E[diff]=+0.014763779528` 一致確認済み（同点前提説明は下記 Round 1 節で対応） |
| `RC 5103905040` | `natural_768`／`natural_448` 表の難易度帯列が編集前目標帯である旨が未明記で、実測 `top1_minus_top2` 帯内件数が未集計だった点 | 採用 | [posthoc_diagnostics.json](../../results/vision/v5_colab/v5c_r2/gemma4_12b/controlled_768/posthoc_diagnostics.json)、[visual_v5_colab_pr4.md](../visual_v5_colab_pr4.md)（`v1`/`v2` の `dev`・`v5_eval` 帯内件数を集計し、列定義が編集前目標帯である旨を明記） | `colab_dataset.py:1561-1573, 1669` とマニフェスト集計一致確認済み |

## Round 1 外部レビュー（`21fb8b6`、オーナーレビュー #4 対応差分）への対応記録

2026-12-31 に受領した Round 1 外部レビュー2件（対象 HEAD: `21fb8b6f6e42a6129cda5c3771b21786cce5a4b1`）の全指摘（`GPT-6.3-Astra`: `4 [P2]`・`4 [P3]`、`Claude Fable 5.2`: `NO_BLOCKING_FINDINGS`・`1 [P2]`・`8 [P3]`）への対応と検証結果を記録します。両レビューとも凍結ファイルの不変、LF 改行、`gate_verdict_allowed=false`、`eligible_for_v6=false`、および `128/128` 数値表往復 `1.000000` を確認しました。修正はコミット `5ae5087`（`5ae50872b381f9c739a6c774da9ea3bc15d9972c`）に反映され、Python 単体テスト `124/124` 件、`node tests/test_tracker.js`、`v5_study --verify`、および `colab_v5 --verify` が通過しました。

- [PR 4 Review 4 R1 GPT-6.3-Astra](t3-thread://v2/02339952-7e5d-419f-93de-fe40a3f60db8/mcp:launch:4f2308e66db7ce139066798a68da801ee05dc7a91673aa3a9a97453ac14ada86)（`4 [P2]`、`4 [P3]`）
- [PR 4 Review 4 R1 Claude Fable 5.2](t3-thread://v2/02339952-7e5d-419f-93de-fe40a3f60db8/mcp:launch:13bbad7162171a4afb365c8aa69fe641e5bd2040399df69203f5cbf65ed3a7b1)（`NO_BLOCKING_FINDINGS`、`1 [P2]`、`8 [P3]`）

| ID | 問題の概要 | 判定 | 対象ファイル・対応内容 |
|---|---|---|---|
| `Astra [P2-1]` | 否定象限表現・逆接接続・節境界における最上級誤抽出（`RC 5103905006`） | 採用 | `experiments/vision/colab_v5.py`、`experiments/vision/v5_study.py`、`tests/test_vision_colab.py`、`tests/test_vision_v5.py`（`_NEGATED_QUAD_SUFFIX_RE` 追加、前方 `が` 主語除外、`_gap_is_clean` の逆接・述語 `が` 遮断、`JA_SCORER_VERSION = "ja_winner_recovery_v4"` 更新、回帰テスト追加） |
| `Astra [P2-2]`・`Fable [P3-5]` | 日本語送信ヘッダ・質問文定義の変更が `s3`/`s4`/変換器キャッシュ鍵に含まれていない点（`RC 5103905027`） | 採用 | `experiments/vision/colab_v5.py`、`tests/test_vision_colab.py`（`JA_SENDER_HEADER` 共通化、`_receiver_question_bank_signature()` の `ja_arm_input_sha256`・`ja_embed_input_sha256`・`_build_arm_ckpt_meta` 結合、無効化テスト追加） |
| `Astra [P2-3]`・`Fable [P2-1]`・`Fable [P3-3]` | `messages.jsonl` 末尾破損行での停止、別文脈行の消失、行単位追記の非原子性（`RC 5103905022`） | 採用 | `experiments/vision/colab_v5.py`、`tests/test_vision_colab.py`（末尾不完全 JSON 行の破棄再実行、内部破損の継続拒否、`unrelated_rows` 保持、バッチ単位 `_write_jsonl_lf_atomic` 化、回復・保持テスト追加） |
| `Astra [P2-4]`・`Fable [P3-4]` | `step_peak_reserved_bytes` 欠落の修正前チェックポイントが再計算されず停止する点（`RC 5103905030`） | 採用 | `experiments/vision/colab_v5.py`、`tests/test_vision_colab.py`、[experiments/vision/README.md](../../experiments/vision/README.md)（欠落・`None` 時は再計算扱い、存在時は厳密検証・超過拒否、README へ挙動追記） |
| `Astra [P3-1]` | `_validate_start_check_doc` で `task` キー欠落時に既定値で通る点（`RC 5103905008`） | 採用 | `experiments/vision/colab_v5.py`、`tests/test_vision_colab.py`（`task_sc.get("task") == task` の厳密一致化） |
| `Astra [P3-2]` | `experiments/vision/README.md` 124行の「重複しない新規416親」表現が事後監査結果と不整合な点 | 採用 | [experiments/vision/README.md](../../experiments/vision/README.md)（構築時自動検査4項目での重複未検出へ限定し、`visual_v5_colab_pr4.md`・`posthoc_diagnostics.json` への参照を追記） |
| `Astra [P3-3]` | 7部分集合除外再集計で保持親の `swapped` が凍結128親ドナー抽出値を維持する注記不足 | 採用 | [visual_v5_colab_pr4.md](../visual_v5_colab_pr4.md)、[posthoc_diagnostics.json](../../results/vision/v5_colab/v5c_r2/gemma4_12b/controlled_768/posthoc_diagnostics.json)（104親部分集合で21親が除外親シグナルをドナー利用している旨と再評価には GPU 推論が必要な旨を明記） |
| `Astra [P3-4]` | `(32 - s_i) / 127` の説明に不要な「同点なし」前提が含まれていた点 | 採用 | [visual_v5_colab_pr4.md](../visual_v5_colab_pr4.md)、[posthoc_diagnostics.json](../../results/vision/v5_colab/v5c_r2/gemma4_12b/controlled_768/posthoc_diagnostics.json)（逆数按分 `1/k` 下で各質問合計が `1.0` となるため同点ありでも厳密成立する旨へ修正） |
| `Fable [P3-1]` | `colab_v5.py:3803` 行番号時点、比較方向、ドナー設計勧告配置、累積除外表記、パーサ呼称の整理 | 採用 | [visual_v5_colab_pr4.md](../visual_v5_colab_pr4.md)、[posthoc_diagnostics.json](../../results/vision/v5_colab/v5c_r2/gemma4_12b/controlled_768/posthoc_diagnostics.json)（`11e202f` 時点注記、比較方向明示、勧告の `未実施の計画を示す` 移動、累積除外内訳表記、`ja_winner_recovery_v4`／`post_fix_parser_v4` 統一） |
| `Fable [P3-2]` | CLI `--verify` で `--manifest` 省略を `default=None` + `parser.error` で明示拒否していない点（`RC 5103905016`） | 採用 | `experiments/vision/colab_v5.py`、`tests/test_vision_colab.py`、[experiments/vision/README.md](../../experiments/vision/README.md)（省略時の `SystemExit` テスト追加、README へ未指定時停止の注記追記） |
| `Fable [P3-6]` | `posthoc_diagnostics.json` のグループ `v5_eval_ids` 和集合から `P_c5_v5_eval_indoor_034` が漏れていた点 | 採用 | [posthoc_diagnostics.json](../../results/vision/v5_colab/v5c_r2/gemma4_12b/controlled_768/posthoc_diagnostics.json)（該当グループの `v5_eval_ids` へ追加し和集合25 ID（除外24親＋同一評価群内ペア代表保持1親 `P_c5_v5_eval_nature_078`）一致化） |
| `Fable [P3-7]` | `experiments/vision/README.md` 132・144行の小見出しが体言止めだった点 | 採用 | [experiments/vision/README.md](../../experiments/vision/README.md)（`新規に再実行する`、`凍結済みの記録をCPUで照合する` へ修正） |
| `Fable [P3-8]` | 本ファイルのオーナーレビュー #4 検証結果未更新および Round 1 外部レビュー記録の未追記 | 採用 | 本ファイル（コミット `21fb8b6` と実測検証結果を反映し、本節を追記） |

## Round 2 差分外部レビュー（`5ae5087`）への対応記録

2026-12-31 に受領した Round 2 差分外部レビュー2件（対象 HEAD: `5ae50872b381f9c739a6c774da9ea3bc15d9972c`）では、`Claude Fable 5.2` が `NO_BLOCKING_FINDINGS`（`0 [P1]`、`0 [P2]`、`3 [P3]`）、`GPT-6.3-Astra` が `0 [P1]`・`4 [P2]`・文書注記1件と報告しました。外部レビュー上限の2ラウンドに達したため追加ラウンドは実施せず、以下の修正を本差分コミットへ反映します。凍結済みファイルおよび `eligible_for_v6=false` は不変です。

- [PR 4 Review 4 R2 Delta GPT-6.3-Astra](t3-thread://v2/02339952-7e5d-419f-93de-fe40a3f60db8/mcp:launch:da7d514304356a915a1950ecca0474a901d42edb61e958b4f545bb18a81bc925)（`0 [P1]`、`4 [P2]`、文書注記1件）
- [PR 4 Review 4 R2 Delta Claude Fable 5.2](t3-thread://v2/02339952-7e5d-419f-93de-fe40a3f60db8/mcp:launch:1ff079c1074eeee0645dcde38feea9e5a547442ea9735842fe11ab7e8b45b2ac)（`NO_BLOCKING_FINDINGS`、`0 [P1]`、`0 [P2]`、`3 [P3]`）

| ID | 問題の概要 | 判定 | 対象ファイル・対応内容 |
|---|---|---|---|
| `Astra R2 #1`・`Fable R2 [P3-2]` | 終止否定を跨ぐ誤一致、複合名詞の「〜い／く＋が」誤遮断、対比否定直後の読点、`が該当` 誤除外（`RC 5103905006`） | 採用 | `experiments/vision/colab_v5.py`、`experiments/vision/v5_study.py`、`tests/test_vision_colab.py`、`tests/test_vision_v5.py`、[visual_v5_colab_pr4.md](../visual_v5_colab_pr4.md)、[posthoc_diagnostics.json](../../results/vision/v5_colab/v5c_r2/gemma4_12b/controlled_768/posthoc_diagnostics.json)（`_CONTRASTIVE_NEG_QUAD_SUFFIX_RE`／`_TERMINAL_NEG_QUAD_SUFFIX_RE` 分離、`_ADVERSATIVE_CONNECTOR_RE` 拡張、対比否定直後読点の許容、前方 `が` 例外、`JA_SCORER_VERSION = "ja_winner_recovery_v5"`・`post_fix_parser_v5` 更新、回帰テスト5件追加） |
| `Astra R2 #2`・`Fable R2 [P3-1]` | `messages.jsonl` 末尾の切り詰め UTF-8 バイト列で `UnicodeDecodeError` により再開不能となる点（`RC 5103905022`） | 採用 | `experiments/vision/colab_v5.py`、`tests/test_vision_colab.py`（バイト行読込で末尾行の `UnicodeDecodeError`／`JSONDecodeError` を破棄再実行、内部破損の継続拒否、切り詰め UTF-8 回復テスト追加） |
| `Astra R2 #3` | `messages.jsonl` で上限超過の `step_peak_reserved_bytes` が別欠落行によるバッチ再生成前に拒否されない点（`RC 5103905030`） | 採用 | `experiments/vision/colab_v5.py`、`tests/test_vision_colab.py`（文脈一致行ごとに即座に `_check_step_peak_value(..., required=True)` を実行し、`[None, None, None, limit + 1]` 拒否テストを追加） |
| `Astra R2 #4` | `_prompt_hashes()` に再生成プロンプト4件のハッシュが含まれず、改変時の行無効化が機能しない点（`RC 5103905027`） | 採用 | `experiments/vision/colab_v5.py`、`tests/test_vision_colab.py`（`free_ja_regen_32`、`free_ja_regen_256`、`structured_ja_regen_32`、`structured_ja_regen_256` を追加し、改変時の再生成テストを追加） |
| `Astra R2 doc note` | 本ファイル `Fable [P3-6]` 行の「和集合24ID」表記が実測25 IDと不一致だった点 | 採用 | 本ファイル（`和集合25 ID（除外24親＋同一評価群内ペア代表保持1親 P_c5_v5_eval_nature_078）` へ訂正） |
| `Fable R2 [P3-3]` | 本ファイル Round 1 節の確定コミット SHA・検証結果の未記入および本 Round 2 節の未追記 | 採用 | 本ファイル（`5ae50872b381f9c739a6c774da9ea3bc15d9972c` と実測通過結果を反映し、本節を追記） |
