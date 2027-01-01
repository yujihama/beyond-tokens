# PR #7 外部レビュー対応記録

研究者は PR #7（`study/v5-direct-layer12-pr7`）の Stage 1 統合コミット `7e77bb965b703d0a8624bc804958185e5d279099` を対象に GPT-6.3-Astra と Claude Fable 5.2 へ Round 1 外部コードレビューを依頼し、コミット `37a50673ed188d819c8b15a7ce6a2c3ad16526dc` で修正した後、同コミットに対して Round 2 差分コードレビューを依頼した。Round 2 の残件（Astra `P1` 1件および Fable `P3` 2件）はコミット `fix(vision): isolate force-diagnostic eval checkpoints and record PR7 Round 2 review` で修正された。凍結済みの PR #1〜#6 の成果物（`records/preregistration_V5_receiver_input_pr6.md`、`results/vision/v5_study/**`、`results/vision/v5_colab/{v5c_r2,v5c_pr5,v5c_pr6}/**`、`experiments/vision/models_colab.json`）は変更されていない。

## 対象レビュー（原文リンク）

- [PR7 R1 Code Review Astra](t3-thread://v2/02339952-7e5d-419f-93de-fe40a3f60db8/mcp:d09eb646-ac45-4b8e-82ef-d8bc6c5c0a8e)
- [PR7 R1 Code Review Fable](t3-thread://v2/02339952-7e5d-419f-93de-fe40a3f60db8/mcp:2074bb77-4477-4927-95f3-70f5032e1d04)
- [PR7 R2 Delta Review Astra](t3-thread://v2/02339952-7e5d-419f-93de-fe40a3f60db8/mcp:f4346f5b-81bc-409e-b855-44d901c7f830)
- [PR7 R2 Delta Review Fable](t3-thread://v2/02339952-7e5d-419f-93de-fe40a3f60db8/mcp:8453844d-2744-49a6-84c2-af29309dcca2)

## Astra Round 1 の指摘と対応

| ID | 指摘概要 | 判定・修正内容 |
| --- | --- | --- |
| `P0` | 実マニフェストの `controlled_768` 評価用512件は加工画像のため `is_derived=true` であり、評価と `--verify` で全件が拒否される | 採択・修正済み。研究者は[colab_v5.py](../../experiments/vision/colab_v5.py)に `_validate_primary_v5_eval_entries` を追加し、`counts_as_independent_parent=false`、対象外の `task`、非空の `paired_primary_child_id`、重複した `parent_id` だけを拒否する判定へ変更した。`_run_direct_layer12_eval` と `verify_direct_layer12_summary` の双方でこの関数が呼ばれる。[test_vision_colab_pr7.py](../../tests/test_vision_colab_pr7.py)の `_mk_v4_split_entries` は `is_derived=(task != "natural_768")` へ修正され、実マニフェストの主画像512件と派生画像64組の受理、および派生画像混入・重複親の拒否が回帰テストで確認された。 |
| `P1`（再開時の再利用） | チェックポイントの照合情報が各アームの実入力、派生画像の日本語メッセージ、確定後の変換器 SHA-256 を含まない | 採択・修正済み。`messages_sha256` には主画像と `bri2_alt` の双方の日本語メッセージが含まれる。`dev` では変換器の学習または読込の直後に `ckpt_meta["mappers_sha256"]` が確定され、64桁16進でない場合は `arm_*`・`unseen_*` の読込と保存が `RuntimeError` で停止される。`_load_ckpt`・`_save_ckpt` では `arm_input_sha` 引数が必須となり、BF16 スロットベクトル（入替アームは提供元写像後のベクトル）、テキスト接頭辞、`image_sha256` の SHA-256 が主画像と派生画像の双方について照合される。 |
| `P1`（診断履歴と採用状態） | `--force-diagnostic` で過去の上書き履歴を許可すると、`start_ok` だけから `adopted` が書かれ、同じ出力が `--verify` で拒否される | 採択・修正済み。`_run_direct_layer12_eval` では、`force_diag`、`extract_summary_v5_eval.json` の `force_diagnostic_used` と `force_diagnostic_history` のいずれかがある場合に `adoption_status="diagnostic_non_adopted"` と `force_diagnostic_used=true` が記録される。`verify_direct_layer12_summary` では同じ判定式で期待値が再計算される。同じ規則は `_summary_taint_fields` と `_verify_taint_aware_adoption` を介して `bottleneck-compare`、`receiver-input-eval`、`train-and-eval` にも適用され、汚染のない凍結要約（`v5c_r2`、`v5c_pr5`、`v5c_pr6`）はキー追加なしで照合を通過した。 |
| `P2` | `--verify` が `exploratory_bootstrap`、`byte_budget_bootstrap`、`unseen_bri2.nonlinear_vs_within_pair_swapped_bootstrap` を照合しない | 採択・修正済み。3件とも保存済みロジットから再計算され、完全一致が検査される。64組がない場合は `null` と照合される。 |
| `P3` | README の「ロジットが再計算される」は実装より広い | 採択・修正済み。研究者は[README.md](../../experiments/vision/README.md)を更新し、`--verify` では VLM 推論が再実行されず、保存済みロジットから得点・親事例平均・近道基準率・ブートストラップ CI が CPU で再計算されることを記した。 |

## Fable Round 1 の指摘と対応

| ID | 指摘概要 | 判定・修正内容 |
| --- | --- | --- |
| `P1-1` | 未学習質問の512親正答率は、正解象限の偏り（`159/176/88/89`、最頻象限 `0.34375`）とコントラスト勝者との一致（`224/512`、`0.4375`）により偶然水準を超えうる | 採択・修正済み。研究者は `compute_unseen_bri2_shortcut_baselines` を追加した。`summary.json["unseen_bri2"]` には `primary_endpoint="pair_64_both_correct_and_within_pair_swap"`、`primary_512_role`、`primary_512_shortcut_baselines` が記録され、`--verify` では3項目がマニフェストから再計算されて完全一致が検査される。[dataset_audit_v4.json](../../results/vision/v5_colab/dataset_audit_v4.json)には `unseen_512_brightness_second_shortcut_audit`（512件の正解分布、最頻象限の正答率、属性別第1位一致率、64組の `16/16/16/16`）が追加された。 |
| `P2-1` | `--verify` が3件のブートストラップ、余分なキー、`mapper_train_metas`、`quant_stats`、`direct_sender_prompt`、明細ヘッダ、組明細の `p_n`、`slot_vec_sha256` の改ざんを受理する | 採択・修正済み。`verify_direct_layer12_summary` では、`direct_sender_prompt` と `bonferroni_m`、`receiver_schedule_sha256`・`receiver_schedule_256_sha256` の64桁16進形式と `dev` 選定ファイルとの一致、`mapper_train_metas` の一致、`arms`・`byte_budget_arms`・`quant_stats`・`primary_summaries`・`pair_summaries` のキー集合、`quant_stats` の `k_dim` と品質値の範囲、明細と `message_stats.json` のヘッダ、画像ごとの `(parent_id, stratum, tier, winner_regime)`、`slot_vec_sha256` のキー集合と形式、組明細のセルキー集合と `p_n` の一致が検査される。各改ざんの拒否は回帰テストで確認された。 |
| `P2-2` | `dev` のチェックポイントが変換器の SHA-256 に紐づかず、変換器の再学習後も旧変換器の評価記録が再利用される | 採択・修正済み。`mappers_and_codecs.pt` には専用の `mappers_ckpt_meta`（`env_sig`、マニフェスト、モデル、課題、版、送信指示文、`mapper_micro_batch`、受信側スケジュール、`train` と `dev` の BF16 プール SHA-256）と `mappers_sha256` が保存され、読込時に変換器ファイルの SHA-256 と照合される。異なる乱数種で変換器を再生成すると全 `arm_*` が再評価されることが回帰テストで確認された。 |
| `P2-3` | `v5_eval` の中断再開の単位がアーム全体である | 採択・修正済み。主比較の24配置評価（スロット条件、`none_text`、`direct_image`、日本語条件）は `DIRECT_L12_EVAL_CKPT_CHUNK_IMAGES = 64` 画像（問数が受信側バッチ幅で割り切れない場合は最小公倍数へ切り上げた画像数）ごとに `arm_<アーム名>__partNNN.pt` として保存され、完了済みの区切りから再開される。各区切りの境界が受信側バッチ境界と一致するため、バッチ構成は変わらない。区切りの一部を削除した再実行で、欠けた区切りだけが再計算され `dev_direct_layer12_selection.json` がバイト単位で一致することが回帰テストで確認された。 |
| `P2-4` | 再構築が Wikimedia のサムネイルのバイト列に依存し、固定アーカイブがない | 採択・README で対処。研究者は、`v4` の1,184親のうち1,050親が `thumb_1024` であることと、`--raw-cache-dirs` と `--no-fetch-missing-raw` による原画像キャッシュからの再構成手順を README に記した。 |
| `P3-1` | `_direct_l12_isolation()` が `none_text`、`direct_image`、日本語条件を覆わない | 採択・修正済み。研究者は隔離範囲を変換器学習から未学習質問評価までの推論ループ全体へ広げ、`evaluate_self_embed_table_equivalence` にも `_guard_legacy_pred16_path` を追加し、README の記述を実装に合わせた。 |
| `P3-2` | 送信指示文の禁止語に「明るい」「細かい」「領域」がない | 採択・修正済み。研究者は `_DIRECT_L12_FORBIDDEN_PROMPT_TERMS` に「明るい」「暗い」「赤い」「細かい」「粗い」「領域」「区画」「象限」`quadrant` を追加した。現行の送信指示文は検査を通過し、SHA-256 の先頭12桁 `a16589f1eccf` は保持される。 |
| `P3-3` | 汚染済み抽出を `--force-diagnostic` で評価すると `adopted` と `force_diagnostic_used=true` が同時に書かれる | 採択・修正済み。Astra `P1`（診断履歴と採用状態）と同じ修正で解消された。`_run_extract_and_generate` では、`v5_eval` を対象とする `--force-diagnostic` 抽出で常に `force_diagnostic_used=true` が記録される。 |
| `P3-4` | `compute_direct_l12_support_flags` が開始条件を参照しない | 採択・修正済み。`allow_support` 引数が追加され、`adoption_status="adopted"` 以外では `communication_effect_supported` と `beats_primary_ja_supported` が `false` に固定される。`--verify` でも同じ引数で再計算される。 |
| `P3-5` | 変換器に保存した `receiver_schedule_sha256` が `v5_eval` の前提検査と `--verify` で照合されない | 採択・修正済み。`_check_direct_layer12_eval_prereqs` では変換器キャッシュと `linear`・`nonlinear` 束の `receiver_schedule_sha256` が `dev` 選定ファイルと照合され、`_run_direct_layer12_eval` の `v5_eval` では実行時の16スロットと全位置のスケジュール SHA-256 が照合される。 |
| `P3-6` | README が主比較の指標、支持判定の閾値、Qwen の実測と計画の区別を記していない | 採択・修正済み。研究者は、主比較の指標 `cyclic4_accuracy`、支持判定の閾値（④ − `none_text` と ④ − 入替条件で `+10` pt、④ − `primary_ja` で `+5` pt、両側 `98.33%` CI 下限 `> 0`）、Qwen は CPU 単体テストでの導出確認だけで GPU 評価は未実施の計画であることを README に記した。 |
| `P3-7` | Qwen の768画像の有効画像位置は576個だが、信号キーが `decoder_layer16_full256` になる | 採択・キー名は維持。研究者は、`decoder_layer16_full256` が旧来のキー名であり Qwen では有効画像位置576個を指すことを README に記した。キー名を変更するとキャッシュ名前空間と検証経路が変わるため、名称は保持される。 |
| `P3-8` | 作者欄が空の親22件（`train` 10、`dev` 3、`v5_eval` 9）の件数が監査ファイルに記録されない | 採択・修正済み。[colab_dataset.py](../../experiments/vision/colab_dataset.py)の `build_v4_dataset` に `unknown_artist_parents_by_split` が追加され、`dataset_audit_v4.json` に `{"smoke": 0, "train": 10, "dev": 3, "v5_eval": 9}` が記録された。マニフェストの `artist` 欄と Commons メタデータキャッシュの `Artist` 欄から算出された件数は一致した。 |
| `P3-9` | 利用者名を含むローカル絶対パスが `v5_colab_v4_manifest.json` と `dataset_audit_v4.json` に残る | 採択・`v4` のみ修正済み。`_portable_path_label` が追加され、`cache_root` と `commons_metadata_cache` は `~/.cache/beyond-tokens-vision-data/colab_v5_v4` 形式で保存される。既存の[v5_colab_v4_manifest.json](../../experiments/vision/v5_colab_v4_manifest.json)は `cache_root` だけが書き換えられ、`entries` と11個の Merkle 根は保持された。マニフェストの SHA-256 は `b8a742d05f6054217d153c81b6f960893d82f40be51ff7b32df3d35b695adfd5`（`18,671,040` B）となり、監査ファイルの `manifest_sha256` と `manifest_bytes` も更新された。凍結済みの `v3` マニフェストは同じ形式のパスを含むが、PR #5・#6 の照合対象であるため変更されていない。 |

## Round 2 差分レビューの指摘と対応

| ID | レビュー元 | 指摘概要 | 判定・修正内容 |
| --- | --- | --- | --- |
| `P1` | Astra | `--force-diagnostic` で生成した評価チェックポイント（`direct_layer12_ckpts_*`）が `force_diagnostic` 状態を結合しておらず、後続の非診断評価で再推論なしに再利用されて `adoption_status="adopted"` が出力される | 採択・修正済み。[colab_v5.py](../../experiments/vision/colab_v5.py)に `_inspect_eval_ckpt_taint` と `_ckpt_meta_rejects_untainted` を追加した。`_run_direct_layer12_eval` ではチェックポイント作成前に `extract_summary_v5_eval.json` の診断履歴が検査され、診断実行または汚染履歴がある場合は保存先が `direct_layer12_ckpts_<split>_diag` へ分離される。さらに `ckpt_meta`（および `dev` の `mappers_ckpt_meta`）へ `force_diagnostic` と `force_diagnostic_history` が記録され、非診断実行では `force_diagnostic` が `false` でない、または履歴が空でないチェックポイント（区切りファイル `__partNNN.pt` を含む）は読込時に拒否される。同じ分離・結合規則は `_build_arm_ckpt_meta` を介して `_run_train_and_eval`（`arm_ckpts_*_diag`）、`_run_bottleneck_compare`（`bottleneck_ckpts_*_diag`）、`_run_receiver_input_eval`（`receiver_input_ckpts_*_diag`）にも適用された。回帰テスト `test_r2_astra_p1_diagnostic_eval_checkpoints_never_reused_by_adopted_eval` で、診断評価後の非診断評価が `forward_last_logits` を全件再実行すること、および非診断ディレクトリへ複製した `force_diagnostic=true` チェックポイントが拒否されることが確認された。 |
| `P3-1` | Fable | README の `reconstruct-from-manifest` 実行例に `--raw-cache-dirs /content/colab_v5_v4_raw --no-fetch-missing-raw` が直書きされており、事前キャッシュを持たない標準 Colab 実行とオフライン実行の使い分けが分かりにくい | 採択・修正済み。研究者は[README.md](../../experiments/vision/README.md)の実行ブロックを標準の Colab コマンド（`--cache-root /content/colab_v5_v4 --splits ...`）へ戻し、事前取得済みの原画像ディレクトリを使うオフライン復元オプションとして `--raw-cache-dirs <raw_dir> --no-fetch-missing-raw` を本文に明記した。 |
| `P3-2` | Fable | `controlled_768_bri2_alt` 派生画像の読込が `task == "controlled_768"` で限定されておらず、`natural_768` など他課題を指定した場合にも `controlled_768` 用の主画像 ID 照合が走る | 採択・修正済み。`_run_extract_and_generate`、`_run_direct_layer12_eval`、`verify_direct_layer12_summary` の3か所で、`task == "controlled_768"` の場合だけ `_load_direct_l12_bri2_alt_entries` が呼ばれ、他課題では空リスト `[]` が返される。派生対が存在しない課題の `--verify` では `unseen_bri2_pairs` が空配列であることも検査される。 |

## 検証結果

- `tests.test_vision_colab_pr7` の全13件（Round 1 回帰テスト4件・Round 2 回帰テスト1件を含む）と `tests.test_vision_colab_dataset_v4` の全12件を含む全単体テスト181件および `node tests/test_tracker.js` の検査が通過した。
- 凍結済みの `v5_study`、`v5c_r2`、`v5c_pr5`、`v5c_pr6` の `--verify` では4件とも `verified=true` が返された。
- `reconstruct-from-manifest --no-fetch-missing-raw` では更新後のマニフェストで `2,688` 件が再利用され、再生成 `0` 件、取得 `0` 件、Merkle 根 `11/11` 一致が確認された。
- GPU 上の `dev`・`v5_eval` 評価は未実施の計画であり、本対応の範囲では CPU 上の小規模モデルによる検査だけが実施された。実モデルと実画像を用いた通信正答率は、この検査結果から判断できない。
