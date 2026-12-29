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
