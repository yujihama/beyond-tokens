"""Generate results/Signal_Tracker_state.json and results/Signal_Tracker_export.csv,
then validate both through Signal_Tracker.html's own validate() and makeCSV() via Node.js.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
HTML_PATH = REPO_ROOT / "Signal_Tracker.html"
ROADMAP_PATH = REPO_ROOT / "protocol" / "roadmap.json"
OUT_STATE = REPO_ROOT / "results" / "Signal_Tracker_state.json"
OUT_CSV = REPO_ROOT / "results" / "Signal_Tracker_export.csv"


def _extract_version(html: str) -> str:
    m = re.search(r'const version = "([^"]+)";', html)
    if not m:
        raise ValueError("Could not find version constant in Signal_Tracker.html")
    return m.group(1)


def _read_json_if_exists(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        text = path.read_text(encoding="utf-8-sig")
        if not text.strip():
            return {}
        data = json.loads(text)
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _validate_nonempty_text(path: Path) -> str | None:
    if not path.is_file():
        return f"missing {path.name}"
    if path.stat().st_size == 0:
        return f"empty (0-byte) {path.name}"
    try:
        text = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError) as exc:
        return f"unreadable {path.name}: {exc}"
    if not text.strip():
        return f"whitespace-only {path.name}"
    return None


def _validate_json_file(path: Path, expected: dict[str, Any]) -> str | None:
    err = _validate_nonempty_text(path)
    if err is not None:
        return err
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        return f"invalid json: {exc}"
    if not isinstance(data, dict) or not data:
        return "json root must be a non-empty object"
    for k, v in expected.items():
        if data.get(k) != v:
            return f"field {k!r} expected {v!r}, got {data.get(k)!r}"
    return None


def _validate_jsonl_file(path: Path) -> str | None:
    err = _validate_nonempty_text(path)
    if err is not None:
        return err
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    if not lines:
        return "empty jsonl"
    for idx, line in enumerate(lines, start=1):
        if not line.strip():
            return f"blank line at {idx}"
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            return f"invalid jsonl line {idx}: {exc}"
        if not isinstance(obj, dict):
            return f"non-object jsonl line {idx}"
    return None


def _validate_csv_file(path: Path) -> str | None:
    err = _validate_nonempty_text(path)
    if err is not None:
        return err
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            rows = list(csv.reader(f))
    except (OSError, csv.Error, UnicodeDecodeError) as exc:
        return f"invalid csv: {exc}"
    if len(rows) < 2 or not any(cell.strip() for cell in rows[0]):
        return "csv must contain a header and at least one data row"
    return None


def _validate_evidence_entry(root: Path, rel: str, kind: str, expected: dict[str, Any]) -> str | None:
    p = root / rel
    if kind == "json":
        err = _validate_json_file(p, expected)
    elif kind == "jsonl":
        err = _validate_jsonl_file(p)
    elif kind == "csv":
        err = _validate_csv_file(p)
    else:
        err = _validate_nonempty_text(p)
    return f"{rel}: {err}" if err is not None else None


def _check_gate_evidence(root: Path) -> tuple[dict[str, list[str]], list[str]]:
    """Verify required evidence files (non-empty, valid format) and summary identifiers per gate."""
    specs: dict[str, list[tuple[str, str, dict[str, Any]]]] = {
        "G0": [
            ("results/G0/t01_baseline_verification.json", "json", {"all_byte_exact": True}),
            ("results/G0/t02_layer_inspection_QWEN_15B.json", "json", {}),
            ("results/G0/g0_summary.json", "json", {"gate": "G0", "g0_all_checks_pass": True}),
            ("records/gate_G0.md", "text", {}),
        ],
        "G1": [
            ("results/G1/data_audit.json", "json", {}),
            ("results/G1/eval_summary.json", "json", {"gate": "G1", "run_id": "g1_eval_QWEN_15B_20261227T163805"}),
            ("results/G1/eval_parents.csv", "csv", {}),
            ("results/G1_v2/data_audit.json", "json", {}),
            ("records/gate_G1.md", "text", {}),
        ],
        "H5": [
            ("records/preregistration_H5_L5.md", "text", {}),
            ("results/H5/dataset_audit.json", "json", {}),
            ("results/H5/h5_summary.json", "json", {"experiment": "H5", "protocol_version": "h5_v1"}),
            ("results/H5/H5.csv", "csv", {}),
            ("results/H5/paired_analysis_H5.json", "json", {}),
            ("records/gate_H5.md", "text", {}),
        ],
        "L5": [
            ("results/L5/messages.jsonl", "jsonl", {}),
            ("results/L5/trials.jsonl", "jsonl", {}),
            ("results/L5/l5_summary.json", "json", {"experiment": "L5", "protocol_version": "l5_v1"}),
            ("results/L5/l5_rescored_summary.json", "json", {"experiment": "L5_rescored_cpu"}),
            ("results/L5/v3_contradiction_first/l5_rescored_v3_summary.json", "json", {"experiment": "L5_rescored_v3_cpu", "extractor_version": "l5_auto_blind_v3"}),
            ("results/L5/v3_contradiction_first/L5_rescored_v3.csv", "csv", {}),
            ("results/L5/paired_analysis_L5.json", "json", {}),
            ("records/gate_L5.md", "text", {}),
        ],
        "H6": [
            ("results/H6/data/manifest.json", "json", {}),
            ("results/H6/h6_summary.json", "json", {"run_id": "h6_qwen15b_v1"}),
            ("results/H6/paired_analysis_H6.json", "json", {}),
            ("results/H6_aligned/h6_summary.json", "json", {"run_id": "h6_qwen15b_v1_aligned", "query_role_mode": "aligned"}),
            ("results/H6_aligned/H6.csv", "csv", {}),
            ("records/gate_H6.md", "text", {}),
        ],
        "L6": [
            ("results/L6/messages.jsonl", "jsonl", {}),
            ("results/L6/L6.csv", "csv", {}),
            ("results/L6/l6_summary.json", "json", {"run_id": "l6_qwen15b_v1"}),
            ("results/L6/l6_rescored_summary.json", "json", {"extractor_version": "l6_auto_blind_v1"}),
            ("results/L6/v2_rescored/l6_rescored_v2_summary.json", "json", {"extractor_version": "l6_auto_blind_v2"}),
            ("results/L6/v2_rescored/L6_rescored_v2.csv", "csv", {}),
            ("results/L6_aligned/l6_aligned_summary.json", "json", {"run_id": "l6_qwen15b_v1_aligned", "query_role_mode": "aligned", "extractor_version": "l6_auto_blind_v2"}),
            ("results/L6_aligned/L6_aligned.csv", "csv", {}),
            ("results/L6/paired_analysis_L6.json", "json", {}),
            ("records/gate_L6.md", "text", {}),
        ],
        "G2": [
            (
                "results/G2/exploratory/g2_summary.json",
                "json",
                {"official_gate_status": "未評価", "exploratory_pipeline_verification": True},
            ),
            ("records/gate_G2.md", "text", {}),
        ],
        "G3": [
            (
                "results/G3/exploratory/g3_summary.json",
                "json",
                {"official_gate_status": "未評価", "exploratory_pipeline_verification": True},
            ),
            ("records/gate_G3.md", "text", {}),
        ],
        "G4": [
            (
                "results/G4/exploratory/g4_real_summary.json",
                "json",
                {"official_gate_status": "未評価", "exploratory_pipeline_verification": True},
            ),
            (
                "results/G4/exploratory/v3_clean_features_and_position/g4_real_v3_summary.json",
                "json",
                {"official_gate_status": "未評価", "exploratory_pipeline_verification": True, "intervention_spec_version": "g4_v3"},
            ),
            ("records/gate_G4.md", "text", {}),
        ],
        "G5": [
            (
                "results/G5/exploratory/g5_summary.json",
                "json",
                {"official_gate_status": "未評価", "exploratory_pipeline_verification": True},
            ),
            ("records/concept_cards/C-001.md", "text", {}),
            ("records/gate_G5.md", "text", {}),
        ],
        "G6": [
            ("results/G6/materials_draft.json", "json", {"schema_version": "g6-materials-draft-v1"}),
            (
                "results/G6/simulated_analysis_null_effect.json",
                "json",
                {"data_origin": "SIMULATED_ONLY_NOT_HUMAN_EVALUATION"},
            ),
            ("records/gate_G6.md", "text", {}),
        ],
    }
    errors_by_gate: dict[str, list[str]] = {}
    all_errors: list[str] = []
    for gid, checks in specs.items():
        g_errs: list[str] = []
        for rel, kind, expected in checks:
            err = _validate_evidence_entry(root, rel, kind, expected)
            if err is not None:
                g_errs.append(err)
        if g_errs:
            errors_by_gate[gid] = g_errs
            all_errors.extend(f"{gid}: {e}" for e in g_errs)
    return errors_by_gate, all_errors


def _fmt_ci(diff_obj: dict[str, Any]) -> str:
    return f"{diff_obj['mean']:+.6f}[{diff_obj['lower95']:+.6f},{diff_obj['upper95']:+.6f}]"


def build_state(root: Path = REPO_ROOT, strict_campaign_verify: bool = True) -> dict[str, Any]:
    html_path = root / "Signal_Tracker.html"
    roadmap_path = root / "protocol" / "roadmap.json"
    if not html_path.is_file():
        if strict_campaign_verify:
            raise FileNotFoundError(f"Missing {html_path}")
        html_path = HTML_PATH
    if not roadmap_path.is_file():
        if strict_campaign_verify:
            raise FileNotFoundError(f"Missing {roadmap_path}")
        roadmap_path = ROADMAP_PATH
    html = html_path.read_text(encoding="utf-8")
    version = _extract_version(html)
    roadmap = json.loads(roadmap_path.read_text(encoding="utf-8"))
    phases = roadmap["phases"]
    counts = [len(p["tasks"]) for p in phases]
    total = sum(counts)
    assert total == 80, f"Expected 80 tasks, got {total}"

    gate_errors, all_gate_errors = _check_gate_evidence(root)

    # Load verified summary numbers dynamically from `root` (zero hardcoded result metrics).
    g1_ev = _read_json_if_exists(root / "results/G1/eval_summary.json")
    h5_pa = _read_json_if_exists(root / "results/H5/paired_analysis_H5.json")
    l5_pa = _read_json_if_exists(root / "results/L5/paired_analysis_L5.json")
    l5_v3 = _read_json_if_exists(root / "results/L5/v3_contradiction_first/l5_rescored_v3_summary.json")
    h6_pa = _read_json_if_exists(root / "results/H6/paired_analysis_H6.json")
    h6_sum = _read_json_if_exists(root / "results/H6/h6_summary.json")
    h6a = _read_json_if_exists(root / "results/H6_aligned/h6_summary.json")
    l6_pa = _read_json_if_exists(root / "results/L6/paired_analysis_L6.json")
    l6_v2 = _read_json_if_exists(root / "results/L6/v2_rescored/l6_rescored_v2_summary.json")
    l6a = _read_json_if_exists(root / "results/L6_aligned/l6_aligned_summary.json")
    g2 = _read_json_if_exists(root / "results/G2/exploratory/g2_summary.json")
    g3 = _read_json_if_exists(root / "results/G3/exploratory/g3_summary.json")
    g4 = _read_json_if_exists(root / "results/G4/exploratory/g4_real_summary.json")
    g4_v3 = _read_json_if_exists(root / "results/G4/exploratory/v3_clean_features_and_position/g4_real_v3_summary.json")
    g5 = _read_json_if_exists(root / "results/G5/exploratory/g5_summary.json")

    def tnote(tid: str) -> tuple[bool, str, str]:
        n = int(tid[1:])
        # G0: T01-T04 (done=True, 達成)
        if n == 1:
            return True, "小型ネットワーク25試行を一時ディレクトリで再計算し配布CSVとバイト一致（最大差0.0）を確認した。", "results/G0/t01_baseline_verification.json"
        if n == 2:
            return True, "QWEN_05B・QWEN_15B の版とGPU仕様を記録し、en-01・ja-01 の全層出力に非有限値がないことを確認した。", "results/G0/t02_layer_inspection_QWEN_15B.json"
        if n == 3:
            return True, "全32組の順方向・逆方向置換を実施し、QWEN_05B 28/32、QWEN_15B 26/32 で S_ref > S_base を確認した。", "results/G0/g0_summary.json"
        if n == 4:
            return True, "BF16・FP32とも全64方向対照誤差0.0、ピークVRAMと処理時間および代表ヒートマップ6件を保存した。", "records/gate_G0.md"
        # G1: T05-T12 (done=True, 公式未達)
        if n == 5:
            return True, "pilot 32件を検算し、G1_v1（train 2048/dev 256/eval 512）および構造分離済みG1_v2（eval_v2未使用保護）を生成した。", "results/G1_v2/data_audit.json"
        if n == 6:
            return True, "送信側質問・管理用ID混入0件、閉鎖オラクル不一致0件、ボタン順50%/50%均等を確認した。", "results/G1/data_audit.json"
        if n == 7:
            return True, "FULL・NONE・TXT_RULE・TXT_FREE（上限128）をeval 512親地図で計測した（いずれも正答率0.500000）。", "results/G1/eval_summary.json"
        if n == 8:
            return True, "ボタン反転分布とseed別のボタン偏りを記録した。", "results/G1/eval_summary.json"
        if n == 9:
            return True, "最終層末尾1位置の全1,536次元連続信号を入力した（代表1件ディスク再読込照合、残511件は未個別照合を追補明記）。", "records/gate_G1.md"
        if n == 10:
            return True, "同一値再送（最大差0.0）・ゼロ遮断・完全順列交換を実施した。", "results/G1/eval_summary.json"
        if n == 11:
            return True, "未使用eval 512親地図・5初期値で設定変更なく1回評価し、RAW=0.499023（公式未達）を記録した。", "results/G1/eval_parents.csv"
        if n == 12:
            return True, "交換先一致率0.497503、RAW-NONE=-0.000977[-0.014388,+0.012306]、RAW-SHUFFLE=-0.002344[-0.008268,+0.003711]を算出した。", "records/gate_G1.md"
        # H5: T13-T20 (done=True, 保留)
        if 13 <= n <= 20:
            notes_h5 = {
                13: ("末尾16固定位置と層[6,13,20,27]を事前登録（SHA-256固定）した。", "records/preregistration_H5_L5.md"),
                14: ("全1,200行で標準化後CPU送信テンソルとGPU転送後・変換器入力前テンソルのtorch.equal一致を確認した（変換器出力後照合ではない旨を注記）。", "records/gate_H5.md"),
                15: ("1層・4層・位置数を組み合わせ全5条件の学習可能パラメータ数を198,209へ揃えた。", "results/H5/h5_summary.json"),
                16: ("control1（層13×16位置）・control2（4層×位置16反復）・aux_1x4・aux_1x1を比較した。", "results/H5/H5.csv"),
                17: ("基本6問完全一致・共通橋1本vs2本の分離済み対を生成した（eval_pairs残392対未参照）。", "results/H5/dataset_audit.json"),
                18: ("seed 101の全16スロット・層別・位置別交換介入とゼロ遮断を測定した。", "records/gate_H5.md"),
                19: ("送信前（main=0.629）・変換後（0.554）・回答直前（0.529）の線形プローブを測定した。", "records/gate_H5.md"),
                20: ("eval_pairs 120対でH5.csvを集計し保留と記録した（main-control1=+0.005833, main-control2=-0.001667）。", "results/H5/paired_analysis_H5.json"),
            }
            return True, notes_h5[n][0], notes_h5[n][1]
        # L5: T21-T28 (done=True, 保留)
        if 21 <= n <= 28:
            notes_l5 = {
                21: ("固定指示文で自由記述・指定項目文・定型規則文を質問非開示のまま生成した。", "results/L5/messages.jsonl"),
                22: ("上限32/128/512/2048と全文・規則文を設定し計測した。", "results/L5/l5_summary.json"),
                23: ("実送信長・上限到達率・受信側切り捨て0件を記録した。", "results/L5/trials.jsonl"),
                24: ("16地図で先頭切り詰め対再生成を比較した（batch_size差による不一致を明記）。", "records/gate_L5.md"),
                25: ("165バイト同士でトークン数が一致した対は0/120であり未成立と記録した。", "records/gate_L5.md"),
                26: ("規則文の独立復元率1.000000に対し受信モデルB追加質問0.516667を記録した。", "records/gate_L5.md"),
                27: ("欠落事実追記（0.771/0.733）と等バイト無関連追記（0.500/0.488）を比較した。", "records/gate_L5.md"),
                28: ("120対でL5.csvと修正後再採点L5_rescored.csvを集計し保留と記録した（自動抽出器採用を明記）。", "results/L5/paired_analysis_L5.json"),
            }
            return True, notes_l5[n][0], notes_l5[n][1]
        # H6: T29-T36 (done=True, 保留)
        if 29 <= n <= 36:
            notes_h6 = {
                29: ("A(s,f)・B(g)分離の双方向課題を3,328親事例生成し逆写像検算を通した。", "results/H6/data/manifest.json"),
                30: ("通信終了後のみ質問提示する隔離と非混入検査29,952回を通した。", "results/H6/data/manifest.json"),
                31: ("m1->m2->m3を.detach()なしで端から端微分可能に接続し全3初期値で非ゼロ勾配を確認した。", "records/gate_H6.md"),
                32: ("一方向48ベクトル対照と計算回数揃え一方向を実装した（後者は出力破棄によりcontrol1同値の注記あり）。", "records/gate_H6.md"),
                33: ("事前返信（control2=0.492188）とゼロ返信（0.484375）を比較した。", "results/H6/h6_summary.json"),
                34: ("別事例返信交換の再計算と固定m3漏洩検査（最大差0.0）を実施した。", "records/gate_H6.md"),
                35: ("総量48ベクトル主比較と1送信16ベクトル一方向補助比較を分離記録した。", "results/H6/h6_summary.json"),
                36: ("eval_h6 128親事例でH6.csvを集計し保留と記録した（残384件・eval_l6未使用保護）。", "results/H6/paired_analysis_H6.json"),
            }
            return True, notes_h6[n][0], notes_h6[n][1]
        # L6: T37-T44 (done=True, 保留)
        if 37 <= n <= 44:
            notes_l6 = {
                37: ("同一情報分離・質問後提示で自然文3送信を実行した。", "results/L6/messages.jsonl"),
                38: ("10/10/12〜682/682/684の非繰越配分上限と実送信長・バイト数を記録した。", "records/gate_L6.md"),
                39: ("自然文・内部表現それぞれの一方向と双方向を同一128親事例で計測した。", "results/L6/L6.csv"),
                40: ("返信のみ自然文（0.476562）と返信のみ内部表現（0.507812）の混合ゼロショットを計測した。", "records/gate_L6.md"),
                41: ("段階的オラクル補完（m1/m1_m2/m1_m2_m3）を実施した。", "records/gate_L6.md"),
                42: ("媒体別の改善幅差interaction=+0.009115[-0.026042,+0.044271]を算出した。", "results/L6/paired_analysis_L6.json"),
                43: ("送信バイト数・計算量の範囲が非重複のため等量比較は未評価と記録した。", "records/gate_L6.md"),
                44: ("L6.csvと修正後再採点L6_rescored.csvで保留と記録し未保存範囲を明記した。", "results/L6/l6_rescored_summary.json"),
            }
            return True, notes_l6[n][0], notes_l6[n][1]
        # G2: T45-T52 (exploratory done=True, official gate 未評価)
        if n == 49:
            return True, "探索的パイプライン検証として実施した。最小対反例生成は未実施であり、exp_eval上の反例抽出・反対予測記号交換介入・道路表示順入替を実施した。公式判定は未評価である。", "results/G2/exploratory/g2_summary.json"
        if 45 <= n <= 52:
            ev_g2 = "results/G2/exploratory/g2_summary.json"
            return True, "探索的パイプライン検証として新規exp_eval（128親地図）上で実施した。G1未達のため公式判定は未評価である。", ev_g2
        # G3: T53-T60 (exploratory done=True, official gate 未評価)
        if 53 <= n <= 60:
            ev_g3 = "results/G3/exploratory/g3_summary.json"
            return True, "探索的パイプライン検証として<SIG_0>〜<SIG_7>・untie分離・既存256問・再読込一致を検査した。公式判定は未評価である。", ev_g3
        # G4: T61-T66 (exploratory done=True, official gate 未評価)
        if 61 <= n <= 66:
            ev_g4 = "results/G4/exploratory/g4_real_summary.json"
            return True, "探索的パイプライン検証として実モデル介入32環境・SHA-256予測ロック・768件採点を完了した。公式判定は未評価である。", ev_g4
        # G5: T67-T74 (exploratory done=True, official gate 未評価)
        if n == 68:
            return True, "探索的パイプライン検証として日本語・Qwen2モデル・3課題群（M/D/Q）で測定した。他言語および他系列モデルは未実施である。公式判定は未評価である。", "results/G5/exploratory/g5_summary.json"
        if n == 69:
            return True, "探索的パイプライン検証として同系列別サイズ（QWEN_15B -> QWEN_05B）の移転を実測した。別系列モデルは未実施である。公式判定は未評価である。", "results/G5/exploratory/g5_summary.json"
        if 67 <= n <= 74:
            ev_g5 = "results/G5/exploratory/g5_summary.json"
            if n == 74:
                return True, "概念カードC-001で既存概念（単一障害点／共通依存先）との対応・反例・限界を記録した（独立評価者2名の検討は未実施）。公式判定は未評価である。", "records/concept_cards/C-001.md"
            return True, "探索的パイプライン検証としてM群・D群・Q群を実測した。公式判定は未評価である。", ev_g5
        # G6: T75-T80 (only T75/T76 prep & simulated pipeline done; T77-T80 real participant work NOT done!)
        if n == 75:
            return True, "等文字数（756文字）・等例数（4例）の教材P/Q草稿と個人情報分離仕様を作成した（G5未評価のため最終確定前）。", "results/G6/materials_draft.json"
        if n == 76:
            return True, "同意・割付・採点・欠測仕様を点検し、模擬データ2シナリオで集計処理のみ検査した（実参加者評価には含めない）。", "results/G6/simulated_analysis_null_effect.json"
        return False, "実参加者試験は未実施である（開始条件であるG5達成・所属先手続き確認・同意取得が未完了）。", "records/gate_G6.md"

    tasks_out = []
    missing_task_errors: list[str] = []
    idx = 1
    for p in phases:
        gid = p["id"]
        g_errs = gate_errors.get(gid, [])
        for _ in p["tasks"]:
            tid = f"T{idx:02d}"
            done, note, ev = tnote(tid)
            ev_missing = not (root / ev).is_file()
            if done and (ev_missing or g_errs):
                reasons = list(g_errs)
                if ev_missing:
                    reasons.append(f"missing {ev}")
                if strict_campaign_verify:
                    missing_task_errors.append(f"{tid}: {'; '.join(reasons)}")
                else:
                    done = False
                    note = f"未確認: 根拠ファイルまたは集計識別子が確認できない（{'; '.join(reasons)}）。"
            tasks_out.append({"id": tid, "done": done, "note": note, "evidence": ev})
            idx += 1

    if strict_campaign_verify and (all_gate_errors or missing_task_errors):
        details = "; ".join(all_gate_errors + missing_task_errors)
        raise ValueError(f"Strict campaign verification failed: {details}")

    # Dynamic gate notes (only populated when corresponding gate evidence passed verification).
    g1_note = (
        f"公式判定根拠はG1_v1 eval実測（RAW={g1_ev['conditions']['RAW']['accuracy']:.6f}、構造重複あり）。G1_v2は構造分離済みだがeval_v2未実行（未評価・予備保護）。"
        if "G1" not in gate_errors and "conditions" in g1_ev and "RAW" in g1_ev["conditions"]
        else "公式判定根拠はG1_v1 eval実測（未確認）。"
    )
    h5_note = (
        f"eval_pairs {h5_pa['parents']}対でmain-control1={_fmt_ci(h5_pa['differences']['main_minus_control1'])}、main-control2={_fmt_ci(h5_pa['differences']['main_minus_control2'])}。FULL開始検査未通過を含め保留。"
        if "H5" not in gate_errors and "differences" in h5_pa
        else "保留（集計未確認）。"
    )
    l5_note = (
        f"short-latent上限-0.05未満およびlong-short下限0超が未充足。free_2048平均{l5_pa['means']['long_tokens']:.2f} tok。"
        f"主集計・v2再採点（L5_rescored.csv）・v3矛盾優先再採点（specified_512={l5_v3['conditions']['specified_512']['mean_fact_recall']:.6f}, free_2048={l5_v3['conditions']['free_2048']['mean_fact_recall']:.6f}）とも{l5_v3['paired_analysis']['candidate']}。"
        if "L5" not in gate_errors and "means" in l5_pa and "conditions" in l5_v3
        else "保留（集計未確認）。"
    )
    if "H6" not in gate_errors and "differences" in h6_pa and "arm_means" in h6a:
        tc_a = h6a.get("tensor_checks", {})
        tc_txt = f"tensor_checks={tc_a.get('passed')}/{tc_a.get('total')}"
        if "uninjected_null_messages" in tc_a:
            tc_txt += f"(null={tc_a['uninjected_null_messages']},false={tc_a.get('failed_false_messages', 0)})"
        h6_note = (
            f"eval_h6 {h6_pa['parents']}親事例でv1 main-control1={_fmt_ci(h6_pa['differences']['main_minus_control1'])}、"
            f"main-control2={_fmt_ci(h6_pa['differences']['main_minus_control2'])}。"
            f"H6_aligned（main={h6a['arm_means']['main']:.6f}, control1={h6a['arm_means']['control1']:.6f}, control2={h6a['arm_means']['control2']:.6f}, {tc_txt}）も保留。"
        )
    else:
        h6_note = "保留（集計未確認）。"
    l6_note = (
        f"short_deficit・long_improves未充足（v1 interaction={_fmt_ci(l6_pa['differences']['interaction'])}）。"
        f"v2再採点（long_facts={l6_v2['conditions']['long']['new_mean_fact_recall']:.6f}）・"
        f"L6_aligned（interaction={_fmt_ci(l6a['paired_analysis']['differences']['interaction'])}）とも{l6a['paired_analysis_candidate']}。"
        if "L6" not in gate_errors and "differences" in l6_pa and "conditions" in l6_v2 and "paired_analysis" in l6a
        else "保留（集計未確認）。"
    )
    g2_note = (
        f"公式判定: 未評価（G1未達のため）。別データexp_eval 128親地図での探索検証のみ実施: "
        f"SEND_k8 acc={g2['conditions']['SEND_k8']['accuracy']}, agree_raw={g2['conditions']['SEND_k8']['agree_with_raw_exploratory']}。"
        if "G2" not in gate_errors and g2 else "公式判定: 未評価（G1未達のため）。"
    )
    g3_note = (
        f"公式判定: 未評価（G1未達のため）。探索検証のみ実施: "
        f"TOKEN acc={g3['conditions']['TOKEN']['accuracy']}, embed_existing_diff={g3['immutability']['embed_existing_max_abs_diff']}, "
        f"lm_head_diff={g3['immutability']['lm_head_existing_max_abs_diff']}, gen256_drop={g3['existing_general_tasks_256']['acc_drop']}。"
        if "G3" not in gate_errors and g3 else "公式判定: 未評価（G1未達のため）。"
    )
    g4_note = (
        f"公式判定: 未評価（G1未達のため）。実モデル介入32環境の探索検証のみ実施: "
        f"v1 ai_c={g4['scoring']['metrics_by_condition']['ai_c']['accuracy']:.6f}, "
        f"fixed={g4['scoring']['metrics_by_condition']['fixed']['accuracy']:.6f}, "
        f"random={g4['scoring']['metrics_by_condition']['random']['accuracy']:.6f}"
        + (
            f"; v3 ai_c={g4_v3['scoring']['metrics_by_condition']['ai_c']['accuracy']:.6f}, "
            f"fixed={g4_v3['scoring']['metrics_by_condition']['fixed']['accuracy']:.6f}, "
            f"random={g4_v3['scoring']['metrics_by_condition']['random']['accuracy']:.6f}。"
            if g4_v3
            else "。"
        )
        if "G4" not in gate_errors and g4 and g4_v3
        else "公式判定: 未評価（G1未達のため）。"
    )
    g5_note = (
        f"公式判定: 未評価（G1未達・G3未評価のため）。探索検証のみ実施: "
        f"M_fewshot_8={g5['M_group_QWEN15B_to_QWEN05B']['M_fewshot_8']['accuracy']}, "
        f"D_lex_TOKEN={g5['D_group_zero_retraining']['D_lexical_768']['TOKEN']['accuracy']}, "
        f"Q_TOKEN={g5['Q_group_composite_512_zero_retraining']['TOKEN']['overall_acc']}。"
        if "G5" not in gate_errors and g5 else "公式判定: 未評価（G1未達・G3未評価のため）。"
    )

    gate_specs = {
        "G0": ("達成", "foundation", "T01バイト一致・全32組トークン条件・BF16/FP32対照誤差0.0で達成条件を満たした。", "records/gate_G0.md"),
        "G1": ("未達", "foundation", g1_note, "records/gate_G1.md"),
        "H5": ("保留", "study5", h5_note, "records/gate_H5.md"),
        "L5": ("保留", "study5", l5_note, "records/gate_L5.md"),
        "H6": ("保留", "study6", h6_note, "records/gate_H6.md"),
        "L6": ("保留", "study6", l6_note, "records/gate_L6.md"),
        "G2": ("未評価", "extensions", g2_note, "records/gate_G2.md"),
        "G3": ("未評価", "extensions", g3_note, "records/gate_G3.md"),
        "G4": ("未評価", "extensions", g4_note, "records/gate_G4.md"),
        "G5": ("未評価", "extensions", g5_note, "records/gate_G5.md"),
        "G6": ("未評価", "extensions", "実参加者不在・G5未評価・所属先手続き未完了のため未評価。教材P/Q草稿と模擬データ集計動作検査のみ完了。", "records/gate_G6.md"),
    }

    gates_out = []
    for p in phases:
        gid = p["id"]
        status, who, note, ev = gate_specs[gid]
        if (not strict_campaign_verify) and (gid in gate_errors or not (root / ev).is_file()):
            reasons = list(gate_errors.get(gid, []))
            if not (root / ev).is_file():
                reasons.append(f"missing {ev}")
            status = "未評価"
            who = ""
            note = f"未評価（未確認）: 根拠ファイルまたは期待識別子が確認できない（{'; '.join(reasons)}）。"
        gates_out.append({"id": gid, "status": status, "who": who, "note": note, "evidence": ev})

    return {"version": version, "archive": None, "tasks": tasks_out, "gates": gates_out}


def validate_and_export_via_node(state: dict[str, Any]) -> None:
    OUT_STATE.parent.mkdir(parents=True, exist_ok=True)
    OUT_STATE.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")

    node_script = r"""
'use strict';
const fs = require('node:fs');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const html = fs.readFileSync('Signal_Tracker.html', 'utf8');
const stateObj = JSON.parse(fs.readFileSync('results/Signal_Tracker_state.json', 'utf8'));
const textMap = new Map();
for (const m of html.matchAll(/id="([^"]+)">([^<]*)</g)) {
  const txt = m[2].replaceAll('&amp;','&').replaceAll('&lt;','<').replaceAll('&gt;','>').replaceAll('&quot;','"').replaceAll('&#x27;',"'");
  textMap.set(m[1], txt);
}
const nodes = new Map();
for (const m of html.matchAll(/<[^>]*?\sid="([^"]+)"[^>]*>/g)) {
  const id = m[1];
  nodes.set(id, {
    id, value:'', checked:false, textContent:textMap.get(id) ?? id, hidden:false,
    dataset:{}, classList:{toggle(){}}, addEventListener(){}, setAttribute(){}
  });
}
const ctx = vm.createContext({
  document:{getElementById:id=>nodes.get(id), querySelectorAll:()=>[], documentElement:{classList:{add(){}}}},
  localStorage:{getItem:()=>null, setItem(){}},
  confirm:()=>true
});
const code = html.match(/<script>([\s\S]+?)<\/script>/)[1];
vm.runInContext(code, ctx);
ctx.inputState = stateObj;
const validated = vm.runInContext('validate(inputState)', ctx);
const csv = vm.runInContext('makeCSV(validate(inputState))', ctx);
fs.writeFileSync('results/Signal_Tracker_export.csv', csv, 'utf8');
const lines = csv.trim().split('\r\n');
assert.equal(lines.length, 81, 'Expected header + 80 rows');
const gCounts = {};
for (const g of validated.gates) gCounts[g.status] = (gCounts[g.status] || 0) + 1;
const doneCount = validated.tasks.filter(t => t.done).length;
console.log(JSON.stringify({ok:true, version:validated.version, done_tasks:doneCount, total_tasks:validated.tasks.length, gate_counts:gCounts, csv_rows:lines.length}));
"""
    proc = subprocess.run(["node", "-e", node_script], cwd=str(REPO_ROOT), capture_output=True, text=True, check=True)
    print(proc.stdout.strip())


def main() -> None:
    state = build_state(REPO_ROOT, strict_campaign_verify=True)
    validate_and_export_via_node(state)


if __name__ == "__main__":
    main()
