# PR #2 外部レビュー対応記録

2026-12-29 に受領した Round 1 外部レビュー2件の指摘17件への対応方針と検証結果を記録します。公式判定および保護された評価用分割は変更されていません。

## 対象レビュー（原文リンク）

- [Review PR2 R1 (GPT-6.3-Astra): Receiver Screening \& Diagnostics](t3-thread://v2/02339952-7e5d-419f-93de-fe40a3f60db8/thread:mcp:a1f0a98b-0a22-4d4b-a0e3-ad5783a0ebb7:23d37004-8df0-4c52-b736-0732da8eb613:0)
- [Review PR2 R1 (Claude Fable 5.2): Receiver Screening \& Diagnostics](t3-thread://v2/02339952-7e5d-419f-93de-fe40a3f60db8/thread:mcp:a1f0a98b-0a22-4d4b-a0e3-ad5783a0ebb7:23d37004-8df0-4c52-b736-0732da8eb613:1)

## Round 1 指摘と対応一覧

重要度の原文表記は各スレッドを参照してください。

| ID | 対象・概要 | 判定 | 根拠と修正・検証内容 |
|---|---|---|---|
| `R1-A1` | `fix_wave3_g4_g5.py` の `KeyError` 変換および `test_experiments.py` の `results/` 依存除去 | 採択・完了 | `layout` 構築時の `KeyError` を `ValueError("G2 question layout...")` へ変換し、`test_g4_archived_replay_requires_original_g2_question_layout` を100%合成データ（`EXP_DATA_DIR`・`G2_OUT`・`G4_OUT`・`_ARCHIVED_G2_LAYOUT_SHA256` をパッチ）へ置換。`test_experiments.py` 19/19 通過。 |
| `R1-A2` | H5 `explicit` の `yes_button` 2×2 交互作用と「位置偏りなし」記述の見直し | 採択・完了 | `diagnostics.py` に `by_yes_button`（4セル）と `unique_prompts` を追加。[model_screening_pr2.md](../model_screening_pr2.md) に `receiver_dev_v1` の 2×2 表（`4b` H5 `explicit`: `yes@0,true=yes` `2/64` vs `yes@1,true=yes` `64/64`）を追加し、位置影響なしの断定を削除。 |
| `R1-A3` | `h5_single_route_presence` の負例範囲の明記と同一区画内負例アーム追加 | 採択・完了 | 既存アームの負例範囲（他区画橋）を明記し、同一区画の経路2専用橋を負例とする `h5_route1_vs_route2_exclusive` を追加。`diagnostics_v2.json` で `4b=0.8945`、`baseline=0.5859` を実測。 |
| `R1-A4` | `batch_diff_check_v1` の主張範囲を `baseline` の `float32` 検証に限定 | 採択・完了 | `4b` は BF16 のみ測定（`Q525614B0` が右パディング32で `sdpa` 反転、`eager` では `pad32 vs bs1=0.0`、`float32` は未測定）である旨を [model_screening_pr2.md](../model_screening_pr2.md) と [README.md](../../experiments/model_screening/README.md) に明記。 |
| `R1-A5` | greedy 実行時の `GenerationConfig` 明示化 | 採択・完了 | `_run_greedy_sample` で `repetition_penalty=1.0`・`suppress_tokens=None` 等を明示した `GenerationConfig` を渡し、JSON へ設定値を記録。上書き検証の単体テスト通過。 |
| `R1-A6` | H6 指示文の節順入替アーム追加と表現の限定 | 採択・完了 | `h6_explicit_clause_order_swapped` を追加。`diagnostics_v2.json` で両モデルとも `0.5000`（`はい`選択 `1.0000`）を実測し、記述を「`'はい'` 側のボタン選択」に限定。 |
| `R1-A7` | 全診断アームでの全語彙較正・不一致件数記録および漢数字比較の範囲限定 | 採択・完了 | 全19条件で `full_vocab=True` を実行し、`two_button_vs_full_vocab_disagree_count`（`baseline=17/4,864`、`4b=8/4,864`）を保存。漢数字 vs 算用数字は `unique_prompts=12` の対象区画のみかつ `4b` が床（`はい選択=0/256（はい正答=0/128）`）で判定不能と明記。 |
| `R1-A8` | `diagnostics.py` の上書き防止・`--rows-out` 出力・README CLI 例修正 | 採択・完了 | `--out` と `--rows-out`（既定 `<out_stem>_rows.jsonl`）の既存・シンボリックリンクを `gpu_lock` 取得前に `FileExistsError` で拒否し、原子的置換で `9,728` 行を保存。README 例を `--out runs/diagnostics-dev-4b.json` へ修正。 |
| `R1-A9` | 単一モデル診断のスコープ分離によるメモリ解放 | 採択・完了 | `_diagnose_single_model(...)` へ抽出し、`gc.collect()`・`torch.cuda.empty_cache()` 前に `model`・`head` がスコープ外へ出る構造へ変更。`weakref.ref` 単体テスト通過。 |
| `R1-F1` | `R1-A2` と同じ 2×2 `by_yes_button` 交互作用の記録・解釈修正 | 採択・完了 | `R1-A2` と同一修正で `receiver_dev_v1`・`diagnostics_v2` 双方に 2×2 表を掲載し、位置影響なしの断定を削除。 |
| `R1-F2` | `R1-A4` と同じ `4b` BF16 限定記述 | 採択・完了 | `R1-A4` と同一修正で `4b` の `float32` 未測定と `Q525614B0` 反転を明記。 |
| `R1-F3` | `R1-A6` と同じ H6 節順入替対照と表現修正 | 採択・完了 | `h6_explicit_clause_order_swapped` を実測し、記述を更新。 |
| `R1-F4` | ⑥ 逆転プロファイルの記述限定と全語彙較正の全アーム拡大 | 採択・完了 | 本形式での正答率順序として記述し、`baseline` 1段参照の `A` 偏り（`0.8203`〜`0.8320`）と `4b` 1段参照・`h6_mid_bridge_plus_f_membership` の非ボタン語彙流出（上位1有効率 `0.7891` / `0.7539` / `0.5000`）を併記。 |
| `R1-F5` | 漢数字 vs 算用数字比較の `unique_prompts=12` / 床効果の明記 | 採択・完了 | `R1-A7` と同一修正で対象区画のみ・`4b` 判定不能・3区画版未実施を明記。 |
| `R1-F6` | `R1-A5` と同じ greedy `GenerationConfig` 明示化 | 採択・完了 | `R1-A5` と同一修正で `GenerationConfig` を明示・記録し、単体テストで確認。 |
| `R1-F7` | H5 3アームでの `(shared=1 vs 2) × (yes_button=0 vs 1)` 交絡解消 | 採択・完了 | `(idx // 2) % 2` へ変更し `32/32/32/32` 均衡を単体テストで確認。併せて H6 1段参照でも層内偏り（1層で `8/0`）を検出し、全16層 `4/4` 均衡へ修正・テスト追加。 |
| `R1-F8` | 単発スクリプト未同梱の記録と `diagnostics_v2` 行単位ログ保存 | 一部採択・記録明記 | 第1点（`batch_invariance_v1.json`・`batch_diff_check_v1.json` 生成用の常設スクリプト未同梱）は既存JSON不変のまま記録へ明記し、第2点（`diagnostics_v2_rows.jsonl` の原子保存・上書き拒否）を完了。 |

## Round 2 差分レビュー

Round 2 差分レビューが実施された場合は、ここに結果を追記します。
