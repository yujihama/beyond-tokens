"""Generate an offline progress tracker with Python 3.10+ and no extra packages."""

import hashlib
from html import escape
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
PRIORITY = ("H5", "L5", "H6", "L6")
STATUSES = ["未判定", "達成", "未達", "保留", "未評価"]


def read_plan():
    plan = json.loads((ROOT / "protocol/roadmap.json").read_text(encoding="utf-8"))
    phases, visual = plan["phases"], plan["visual"]
    if not phases:
        raise ValueError("実験の段階を指定してください。")
    if not visual or any(not re.fullmatch(r"V[0-9]+", p["id"]) or type(p["pr"]) is not int
                         or p["pr"] <= 0 for p in visual):
        raise ValueError("画像試験のIDとPR番号を確認してください。")
    ids = set()
    for phase in phases + visual:
        gid = phase["id"]
        if not re.fullmatch(r"[A-SU-Z][0-9]+", gid) or gid in ids:
            raise ValueError("段階のIDを確認してください。Tから始まるIDは作業に使います。")
        ids.add(gid)
        if not isinstance(phase["tasks"], list) or not phase["tasks"]:
            raise ValueError(f"{gid}の作業を指定してください。")
        values = [phase[k] for k in ["name", "dep", "rule", "fail", "output"]] + phase["tasks"]
        if any(not isinstance(v, str) or not v.strip() for v in values):
            raise ValueError(f"{gid}の説明または作業名に空欄があります。")
    return phases, visual


def entry(identifier, key, label, rows=2):
    field = f"{identifier}-{key}"
    return (f'<label for="{field}">{label}</label>'
            f'<textarea id="{field}" data-record="{identifier}" data-field="{key}" '
            f'rows="{rows}" maxlength="5000"></textarea>')


def task_row(number, content):
    tid = f"T{number:02}"
    return f"""
    <li id="{tid}">
      <label class="work">
        <input class="interactive" id="{tid}-done" type="checkbox" data-record="{tid}" data-field="done">
        <b class="id">{tid}</b><span id="{tid}-text">{escape(content)}</span>
      </label>
      <details class="interactive">
        <summary>{tid}の記録を編集する<span id="{tid}-mark"></span></summary>
        <div class="fields">
          <div>{entry(tid, "note", "実験の結果と残った作業")}</div>
          <div>{entry(tid, "evidence", "実験IDまたは証拠ファイルの保存先")}</div>
        </div>
      </details>
      <div class="paper" id="{tid}-print"></div>
    </li>"""


def section(phase, first):
    gid = phase["id"]
    kind = "main" if gid in PRIORITY else ("setup" if gid in ("G0", "G1") else "extra")
    label = {"main":"主試験", "setup":"事前検査", "extra":"追加試験"}[kind]
    labels = [("dep", "開始条件"), ("output", "成果物"), ("rule", "達成条件"), ("fail", "未達の場合")]
    items = "".join(
        f'<dt>{label}</dt><dd id="{gid}-{key}">{escape(phase[key])}</dd>'
        for key, label in labels
    )
    rows = "".join(task_row(i, text) for i, text in enumerate(phase["tasks"], first))
    options = "".join(f'<option>{s}</option>' for s in STATUSES)
    return f"""
    <section id="{gid}" class="stage {kind}" aria-labelledby="{gid}-name">
      <div class="row heading">
        <h2><b class="id">{gid}</b><span id="{gid}-name">{escape(phase["name"])}</span></h2>
        <span class="stage-label">{label}</span>
        <span id="{gid}-count" class="interactive tally"></span>
      </div>
      <dl>{items}</dl>
      <ol>{rows}</ol>
      <div class="verdict interactive">
        <h3>{gid}の結果を判定する</h3>
        <div class="fields">
          <div><label for="{gid}-status">判定</label>
            <select id="{gid}-status" data-record="{gid}" data-field="status">{options}</select></div>
          <div>{entry(gid, "who", "判定者の識別記号", 1)}</div>
          <div>{entry(gid, "note", "判定の理由と次の対応", 3)}</div>
          <div>{entry(gid, "evidence", "集計表または判定票の保存先", 3)}</div>
        </div>
        <p class="alert" role="status" id="{gid}-alert"></p>
      </div>
      <div class="paper" id="{gid}-print"></div>
    </section>"""


def nav_item(phase):
    gid = phase["id"]
    return f"""
    <button data-filter="{gid}" id="{gid}-nav" aria-pressed="false" aria-controls="{gid}"
            aria-label="{gid} {escape(phase['name'])}">
      <span class="row"><b class="id">{gid}</b><span id="{gid}-badge"></span></span>
      <span class="label">{escape(phase['name'])}</span>
      <span class="row"><span id="{gid}-progress"></span><span id="{gid}-pct"></span></span>
      <progress id="{gid}-bar" max="{len(phase['tasks'])}" value="0" aria-label="{gid}の進捗"></progress>
    </button>"""


def visual_card(phase):
    gid = phase["id"]
    labels = [("dep", "開始条件"), ("rule", "比較する項目"), ("fail", "未達の場合"), ("output", "成果物")]
    items = "".join(f'<dt>{label}</dt><dd>{escape(phase[k])}</dd>' for k, label in labels)
    checks = []
    for i, task in enumerate(phase["tasks"], 1):
        tid = f"{gid}-{i:02}"
        checks.append(f"""
        <li id="{tid}"><label class="work">
          <input type="checkbox" id="{tid}-done" data-record="{tid}" data-field="done" disabled>
          <span><b class="id">{tid}</b>　{escape(task)}</span></label></li>""")
    return f"""
      <details id="{gid}" class="visual-card">
        <summary><b class="id">PR #{phase["pr"]} · {gid}</b><span id="{gid}-count" class="interactive"></span>
          <strong>{escape(phase["name"])}</strong></summary>
        <dl>{items}</dl>
        <ol>{"".join(checks)}</ol>
        <div class="verdict interactive">
          {entry(gid, "note", "結果、判断の理由と未実施の条件", 3)}
          {entry(gid, "evidence", "実験IDまたは結果の保存先", 1)}
        </div>
        <div id="{gid}-print" class="paper"></div>
      </details>"""


PAGE = r"""<!doctype html>
<html lang="ja">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>モデル間通信の実験と判定を記録する</title>
<style>
:root{--ink:#123448;--text:#26485b;--muted:#466377;--subtle:#f0f5f7;--line:#d4e1e6;--sea:#006d64;--mint:#e4f6ef;--alert:#973e0a}
*{box-sizing:border-box}
body{margin:0;color:var(--ink);background:var(--subtle);font:15px/1.65 "Hiragino Sans","Yu Gothic","Noto Sans CJK JP",system-ui,sans-serif;overflow-wrap:anywhere;font-variant-numeric:tabular-nums}
h1,h2,h3,p,ol,li,dl,dd{margin:0}
h1{font-size:clamp(22px,3vw,31px);line-height:1.45;margin-top:6px}
h2{font-size:clamp(18px,2vw,21px);line-height:1.45;display:flex;align-items:baseline;gap:12px}
h3{font-size:17px;line-height:1.6}
small,summary,.tally,.tip,#feedback{font-size:13px;color:var(--muted)}
header{color:white;background:var(--ink);padding:22px 0 28px}
header small{letter-spacing:.12em;font:600 12px/1.5 ui-monospace,monospace;color:#91e2d1}
main,header>div{width:min(1120px,94%);margin:auto}
main{padding-bottom:38px}
.row,.actions{display:flex;flex-wrap:wrap;align-items:center;gap:10px}
.row{justify-content:space-between}
.actions{gap:7px;min-width:0;max-width:100%}
header .row{align-items:flex-end}
button,select,input,textarea{font:inherit;color:inherit;min-width:0;max-width:100%;accent-color:var(--sea)}
button,select,textarea{border:1px solid #b5c9d1;background:white;padding:8px 10px;border-radius:7px}
button{font-size:13px;font-weight:600}
button,select,summary,input[type=checkbox],label.work,label.filter{cursor:pointer}
button:hover,select:hover{border-color:var(--sea)}
button:disabled{cursor:default;opacity:.6}
button:focus-visible,input:focus-visible,summary:focus-visible,textarea:focus-visible,select:focus-visible,a:focus-visible{outline:3px solid #de9138;outline-offset:2px}
header button{color:white;border-color:#789dac;background:transparent}
header button.primary{background:#98e7d2;border-color:#98e7d2;color:#09343a}
header button:hover{border-color:white}
#feedback{margin-top:11px}
#visual,#summary,.stage,noscript p{margin-top:14px;border:1px solid var(--line);border-radius:12px;background:white;padding:20px 23px}
.visual-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px;align-items:start;margin-top:10px}
.visual-card{border:1px solid #a6d6c9;border-radius:8px;overflow:hidden}
.visual-card summary{background:#f1faf7;max-width:none;padding:12px 15px}
.visual-card strong{display:block;font-size:15px;margin-top:3px}
.visual-card dl{margin:10px;font-size:13px}
.visual-card li{font-size:14px;padding:10px 15px}
#summary>h2{margin-bottom:12px}
.numbers{display:grid;grid-template-columns:2fr 1fr 1fr;gap:18px}
.numbers b{font-size:24px;display:block;line-height:1.3;letter-spacing:-.015em;margin:2px 0}
progress{background:#dfe9ed;border:none;height:6px;width:100%;vertical-align:middle;border-radius:20px;overflow:hidden}
progress::-webkit-progress-bar{background:#dfe9ed}
progress::-webkit-progress-value{background:var(--sea);border-radius:20px}
progress::-moz-progress-bar{background:var(--sea);border-radius:20px}
nav{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(132px,100%),1fr));gap:7px;margin:10px 0}
nav:empty{display:none}
nav.major{grid-template-columns:repeat(auto-fit,minmax(min(210px,100%),1fr))}
nav.major button{background:#f1faf7;border-color:#a6d6c9}
nav.major .id{font-size:17px}
.major-title{margin:14px 0 0;border-top:1px solid var(--line);padding-top:11px}
.extra-nav{padding:2px 0 11px}
nav .label{display:block;margin:4px 0 8px;font-size:13px;line-height:1.5}
nav.major .label{font-size:14px}
nav .row:first-child{align-items:baseline}
nav .row:not(:first-child){margin-top:auto}
nav .row+progress{margin-top:4px}
nav button{text-align:left;font-size:12px;border:1px solid var(--line);background:#f8fbfc;color:var(--text);padding:10px 11px}
nav button{display:flex;flex-direction:column;align-items:stretch}
nav .row{gap:2px}
nav .row:not(:first-child){font-weight:400}
nav button[aria-pressed=true],nav.major button[aria-pressed=true]{background:var(--mint);box-shadow:inset 0 0 0 1px var(--sea);border-color:var(--sea)}
nav .pass{color:var(--sea)}
.id{color:var(--sea);font:700 14px/1.5 ui-monospace,monospace}
select{width:100%;padding:7px 9px}
.actions select{width:auto;max-width:min(360px,100%);font-size:14px}
input[type=checkbox]{width:19px;height:19px;flex-shrink:0;margin:0;cursor:pointer}
label.filter{display:inline-flex;align-items:center;gap:7px;margin-left:5px;font-size:14px}
#selection{margin:10px 0 6px;display:block}
.tip{border-top:1px solid var(--line);margin-top:9px;padding-top:10px}
summary{font-weight:600;color:#215571;max-width:fit-content}
summary span{margin-left:8px;color:var(--sea)}
details p{margin-top:7px}
.stage{padding:0}
.heading{padding:17px 20px;border-left:5px solid var(--sea);border-radius:11px 0 0 0}
.heading .id{font-size:17px}
.heading h2{flex:1 1 340px}
.stage-label{font-size:12px;font-weight:700;border-radius:5px;padding:2px 8px;background:var(--subtle);color:#345364}
.main .stage-label{background:var(--mint);color:var(--sea)}
.stage:not(.main) .heading{border-color:#7996a7}
.archive{padding-top:8px}
.archive pre{white-space:pre-wrap;overflow-wrap:anywhere;max-height:24rem;font:inherit;font-size:14px;overflow:auto;color:var(--text);background:var(--subtle);border:1px solid var(--line);padding:10px}
.archive button{margin-top:8px}
dl{display:grid;grid-template-columns:7.5rem 1fr;font-size:14px;margin:0 22px 15px}
dt,dd{padding:6px 12px;background:#f2f7f9}
dt{font-weight:600;color:#234f63}
dd{color:var(--text)}
dt:nth-of-type(3),dd:nth-of-type(3){background:var(--mint);color:#0d4d49}
ol{padding:0;list-style:none}
li{border-top:1px solid var(--line);padding:13px 23px}
.work{display:flex;align-items:flex-start;gap:11px}
.work input{margin-top:3px}
.work b{padding-top:2px}
li.done{background:#f8fcfb}
li.done .work span{color:#456864}
li details{margin:4px 0 0 30px}
.fields{display:grid;grid-template-columns:1fr 1fr;gap:10px 15px;margin-top:9px;align-items:start}
.fields label{font-weight:600;font-size:13px;display:block;color:#224a5e;margin-bottom:4px}
textarea{width:100%;resize:vertical;min-height:44px;display:block;line-height:1.55}
.verdict{padding:16px 23px 20px;background:#edf8f5;border-top:1px solid #c9e3df;border-radius:0 0 11px 11px}
.verdict h3{color:#0c5c55}
.verdict select{min-height:44px}
.alert,#feedback.alert{color:var(--alert);font-size:13px;font-weight:600}
.alert:not(:empty){margin-top:8px}
footer{margin-top:17px}
a{color:var(--sea)}
[hidden],.paper,html:not(.ready) .interactive{display:none!important}
@media(max-width:970px){nav.major{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media(max-width:650px){
  #visual,#summary,li,.verdict{padding:14px}
  .visual-grid{grid-template-columns:1fr}
  .heading{padding:14px 12px}
  .fields{grid-template-columns:1fr}
  .numbers{grid-template-columns:1fr 1fr;gap:9px 14px}
  .numbers div:first-child{grid-column:1/-1}
  .numbers b{font-size:21px}
  nav{grid-template-columns:repeat(2,minmax(0,1fr));gap:6px}
  nav button{padding:6px 9px}
  nav.major .label{font-size:13px}
  dl{grid-template-columns:1fr;margin:0 12px 12px}
  dt{padding-bottom:0}
  dd{padding-top:1px}
  .actions select{width:100%;max-width:none}
  label.filter{margin:3px 0}
  textarea,select,.actions select{font-size:16px}
  .work{gap:8px}
  li details{margin-left:27px}
}
@media print{
  html.ready .interactive,header small,footer{display:none!important}
  html.ready .paper{display:block!important;white-space:pre-wrap;font-size:10pt;color:var(--text)}
  header,body,li,li.done{background:white;color:#102f44;font-size:10pt}
  header{padding:0} h1{font-size:17pt} h2{font-size:13pt}
  main,header>div{width:100%}
  .heading{padding:8px 12px;break-after:avoid}
  .stage{border:0}
  dl{font-size:10pt;margin:0 0 4px;break-inside:avoid}
  li,.paper{break-inside:avoid;padding:5px 0}
}
</style>
</head>
<body>
<header id="top"><div class="row">
  <div><small>LOCAL LLM　/　SIGNAL LAB</small><h1>モデル間通信の実験結果を記録する</h1></div>
  <div class="actions interactive">
    <button class="primary" id="save">JSONを保存する</button>
    <button id="conflict-save" hidden>未統合の画像記録を保存する</button>
    <button id="load">JSONを読み込む</button>
    <input id="file" type="file" accept=".json,application/json" hidden>
    <button id="csv">CSVを保存する</button>
  </div>
</div></header>
<main>
<noscript><p>チェックと記録の保存には、JavaScriptを有効にしてこのファイルをブラウザーで開いてください。</p></noscript>
<p id="feedback" class="interactive" role="status"></p>
<section id="visual" aria-labelledby="visual-title">
  <h2 id="visual-title">画像を使う⑤と⑥の検証計画を確認する</h2>
  <p class="tally">V5-01～05には初回の検査、V5-06～10にはGoogle Colabでの再検証を記録してください。作業の完了とV6の開始条件を満たしたかどうかは別に判断してください。</p>
  <p class="tally">画像試験の記録はJSONに保存されます。従来の作業数と判定には含まれません。</p>
  <div class="visual-grid">__VISUAL_CARDS__</div>
</section>
<section id="summary" class="interactive" aria-label="従来の実験の進捗">
  <h2>地図と部品を使う試験と関連する検査を記録する</h2>
  <div class="numbers">
    <div><small>全体で完了した作業</small><b id="total"></b><progress id="bar" max="__TOTAL__" value="0" aria-label="完了した作業数"></progress></div>
    <div><small>判定を記入した段階</small><b id="recorded"></b></div>
    <div><small>条件を達成した段階</small><b id="passed"></b></div>
  </div>
  <div__MAIN_VISIBILITY__>
    <div class="row major-title">
      <h3>⑤の複数層・複数位置の伝達と⑥の双方向交換を検証する</h3>
      <button id="major" aria-pressed="false">主試験だけを表示する</button>
    </div>
    <p class="tip">H5とH6で内部状態の渡し方を比較します。L5とL6では自然文のトークン数を増やすと正答率の差が縮まるかを調べます。</p>
    <nav class="major" aria-label="主試験を選ぶ">__MAJOR_NAV__</nav>
  </div>
  <details class="extra-nav"__OTHER_VISIBILITY__>
    <summary>事前検査と追加試験の進捗を確認する</summary>
    <nav aria-label="事前検査または追加試験を選ぶ">__OTHER_NAV__</nav>
  </details>
  <div class="row">
    <div class="actions">
      <select id="filter" aria-label="表示する段階"><option value="all">すべての段階を表示する</option>__GROUP_OPTIONS____OPTIONS__</select>
      <label class="filter"><input id="todo" type="checkbox">未完了の作業だけを表示する</label>
    </div>
    <div class="actions">
      <button id="expand">記録欄を開く</button><button id="next">未完了の作業に移動する</button><button id="print">表示範囲を印刷する</button>
    </div>
  </div>
  <small id="selection"></small>
  <p class="tip">作業を終えたらチェックしてください。各段階の判定は、実験の結果を確認してから選択してください。チェックだけで判定が変更されることはありません。</p>
  <details><summary>記録の保存方法を確認する</summary>
    <p>入力内容はこのブラウザーに保存されます。ファイルの移動やブラウザーの変更で記録を引き継げない場合があります。終了前にJSONを保存してください。現行版のJSONを読み込むと、確認後に保存済みの記録が置き換えられます。</p>
    <p>CSVには従来の作業__TOTAL__件と段階ごとの判定が含まれます。証拠の欄には実験IDやファイル名を記入してください。添付ファイルは保存されません。個人情報や機密情報は入力しないでください。</p>
    <p>Colabでの再検証を追加する前の画像試験のJSONを読み込むと、同じIDのチェックと記録が引き継がれ、V5-06～10は未完了になります。計画の第1版と第2版の記録は参考資料として保存され、作業欄や判定欄には転記されません。</p>
  </details>
  <details class="archive" id="archive" hidden>
    <summary>旧版の記録を確認する</summary>
    <p>旧版の作業番号と判定を表示しています。これらは現行版の集計には含まれません。</p>
    <button id="archive-save">旧版のJSONを保存する</button>
    <pre id="archive-text" tabindex="0"></pre>
  </details>
</section>
<div id="stages">__SECTIONS__</div>
<footer><a href="#top">先頭に戻る</a></footer>
</main>
<script>
"use strict";
const version = "signal-plan-v3-__IDENT__";
const legacy1 = "signal-plan-v1-b8cf59dcf2092e";
const legacy2 = "signal-plan-v2-384beb8468217b";
const key = "local." + version;
const visualKey = "local.signal-visual";
const counts = __COUNTS__;
const statuses = __STATUSES__;
const $ = id => document.getElementById(id);
const stages = __STAGES__;
const primary = __PRIORITY__;
const number = i => String(i+1).padStart(2, "0");
const work = counts.flatMap((n,i) => Array(n).fill(stages[i]))
                   .map((gid,i) => ({id: "T" + number(i), gid}));
const idsByStage = stages.map(g => work.filter(t => t.gid===g).map(t => t.id));
// Keep the 80-task plan version, counters and CSV independent of visual studies; incompatible visual.version blocks overwrite until a compatible JSON is imported.
const visualVersion = "signal-visual-__VISUAL_IDENT__";
const preColabVersion = "signal-visual-71dba469c8636f";
const preColabIds = ["V5-01","V5-02","V5-03","V5-04","V5-05",
                     "V6-01","V6-02","V6-03","V6-04","V6-05"];
const visualCounts = __VISUAL_COUNTS__;
const visualWork = Object.entries(visualCounts).flatMap(([id,n]) =>
  Array.from({length:n},(_,i)=>id+"-"+number(i)));

function blank() {
  return {
    version,
    archive:null,
    visual: {
      version: visualVersion,
      tasks: visualWork.map(id => ({id,done:false})),
      studies: Object.keys(visualCounts).map(id => ({id,note:"",evidence:""}))
    },
    tasks: work.map(t => ({id:t.id, done:false, note:"", evidence:""})),
    gates: stages.map(id => ({id, status:"未判定", who:"", note:"", evidence:""}))
  };
}

function readRows(source, expected) {
  if (!Array.isArray(source) || source.length!==expected.length)
    throw Error("作業数または判定数が一致しません。");
  expected.forEach((row,i) => {
    const src = source[i];
    if (!src || row.id!==src.id) throw Error("記録のIDまたは順序が一致しません。");
    for (const k of Object.keys(row)) {
      const v = src[k];
      if (typeof row[k]!==typeof v || (typeof v==="string" && v.length>5000))
        throw Error("項目の形式または文字数を確認してください。");
      if (k==="status" && !statuses.includes(v)) throw Error("判定値を確認してください。");
      row[k] = v;
    }
  });
}

function validatePlan(x) {
  if (!x || x.version!==version) throw Error("この計画のJSONを選択してください。");
  const base = blank();
  const plan = {version, archive:null, tasks:base.tasks, gates:base.gates};
  for (const section of ["tasks","gates"]) readRows(x[section], plan[section]);
  plan.archive = x.archive == null ? null : checkArchive(x.archive);
  return plan;
}

function validateVisual(v) {
  if (!v || ![visualVersion,preColabVersion].includes(v.version)) throw Error("画像試験の版が一致しません。");
  const visual = blank().visual;
  // Validate the exact old order, but copy by ID so V6 checks never move to V5-06 through V5-10.
  const tasks = v.version===preColabVersion
    ? preColabIds.map(id=>visual.tasks.find(t=>t.id===id))
    : visual.tasks;
  readRows(v.tasks, tasks);
  readRows(v.studies, visual.studies);
  return visual;
}

function validate(x) {
  const result = blank();
  Object.assign(result, validatePlan(x));
  if ("visual" in x) result.visual = validateVisual(x.visual);
  return result;
}

function checkArchive(x) {
  const invalid = () => {throw Error("旧版の形式が一致しません。")};
  if (!x || ![legacy1,legacy2].includes(x.version)) invalid();
  const old = x.version===legacy1;
  const rows = old ? x.weeks : x.tasks;
  const notes = a => a && ["note","evidence"].every(k => typeof a[k]==="string" && a[k].length<=5000);
  if (!Array.isArray(rows) || rows.length!==(old?24:48) ||
      !rows.every((a,i) => notes(a) && a.id===(old?"W":"T")+number(i) &&
        (old?["a","b"]:["done"]).every(k => typeof a[k]==="boolean"))) invalid();
  if (!Array.isArray(x.gates) || x.gates.length!==7 ||
      !x.gates.every((g,i) => notes(g) && g.id==="G"+i && statuses.includes(g.status) &&
        typeof g.who==="string" && g.who.length<=5000)) invalid();
  return x;
}

function showArchive() {
  const x = state.archive;
  $("archive").hidden = !x;
  const rows = [];
  if (x) {
    for (const g of x.gates) {
      rows.push("旧版 "+g.id+"　"+g.status+(g.who?"　判定者　"+g.who:""));
      if (g.note) rows.push("理由　"+g.note);
      if (g.evidence) rows.push("証拠　"+g.evidence);
    }
    const old = x.version===legacy1;
    const status = done => done?"完了":"未完了";
    for (const [i,t] of (old ? x.weeks : x.tasks).entries()) {
      const line = old ? "T"+number(2*i)+"　"+status(t.a)+"　T"+number(2*i+1)+"　"+status(t.b)
                       : t.id+"　"+status(t.done);
      rows.push("旧版 "+line);
      if (t.note) rows.push("記録　"+t.note);
      if (t.evidence) rows.push("証拠　"+t.evidence);
    }
  }
  $("archive-text").textContent = rows.join("\n");
}

function csvField(v) {
  let s = String(v);
  if (/^[\s\uFEFF]*[=+@\-＝＋＠－]/u.test(s) || /^[\t\r\n]/.test(s)) s = "'" + s;
  return '"' + s.replaceAll('"','""') + '"';
}

function makeCSV(data, getText=id => $(id).textContent) {
  const rows = [["段階ID","段階","作業ID","作業","完了（1は完了、0は未完了）","作業の記録",
                "作業の証拠","開始条件","成果物","達成条件","未達の場合","判定","判定者","判定の理由","判定の証拠"]];
  data.tasks.forEach((task,i) => {
    const gid = work[i].gid;
    const g = data.gates[stages.indexOf(gid)];
    const phaseInfo = i===0 || work[i-1].gid!==gid
       ? ["dep","output","rule","fail"].map(k => getText(gid+"-"+k)).concat([g.status,g.who,g.note,g.evidence])
       : Array(8).fill("");
    rows.push([gid,getText(gid+"-name"),task.id,getText(task.id+"-text"),Number(task.done),
               task.note,task.evidence,...phaseInfo]);
  });
  return "\ufeff" + rows.map(r => r.map(csvField).join(",")).join("\r\n") + "\r\n";
}

let state = blank();
let blocked = false;
let visualBlocked = false;
let hasUnmigratedVisual = false;
let unmigratedVisual;
let conflictVisual;
let visualInPlanKey = false;
const visualRows = () => [...state.visual.tasks,...state.visual.studies];
const byId = id => id.startsWith("V") ? visualRows().find(r => r.id===id)
                : id.startsWith("T") ? state.tasks[Number(id.slice(1))-1]
                : state.gates[stages.indexOf(id)];

function message(text, warn=false) {
  $("feedback").textContent = text;
  $("feedback").classList.toggle("alert",warn);
}

function sameVisual(rawVis, savedText) {
  try { return JSON.stringify(rawVis) === JSON.stringify(JSON.parse(savedText)); }
  catch { return false; }
}

function syncConflictUI() {
  $("conflict-save").hidden = conflictVisual===undefined;
}

function writePlanVisualOnly(visPayload) {
  if (blocked) return false;
  try {
    const raw = localStorage.getItem(key);
    const base = raw!==null
      ? validatePlan(JSON.parse(raw))
      : {version:state.version, archive:state.archive, tasks:state.tasks, gates:state.gates};
    base.visual = visPayload;
    localStorage.setItem(key, JSON.stringify(base));
    return true;
  } catch { return false; }
}

function restore() {
  let savedPlan, savedVisual;
  try {
    savedPlan = localStorage.getItem(key);
    savedVisual = localStorage.getItem(visualKey);
  } catch {
    message("このブラウザーでは記録を保存できません。JSONを保存してください。",true);
    return;
  }
  if (savedPlan===null && savedVisual===null) {
    blocked = false;
    visualBlocked = false;
    hasUnmigratedVisual = false;
    unmigratedVisual = undefined;
    conflictVisual = undefined;
    visualInPlanKey = false;
    message("記録を読み込むには「JSONを読み込む」を選択してください。");
    return;
  }
  blocked = false;
  visualBlocked = false;
  hasUnmigratedVisual = false;
  unmigratedVisual = undefined;
  conflictVisual = undefined;
  visualInPlanKey = false;
  const next = blank();
  if (savedPlan!==null) {
    try {
      const rawPlan = JSON.parse(savedPlan);
      const hasRawVisual = rawPlan && typeof rawPlan==="object" && "visual" in rawPlan;
      if (savedVisual===null && hasRawVisual) {
        let visualSaved = true;
        const rawVisText = JSON.stringify(rawPlan.visual);
        savedVisual = rawVisText;
        try { localStorage.setItem(visualKey, rawVisText); }
        catch {
          visualSaved = false;
          hasUnmigratedVisual = true;
          unmigratedVisual = rawPlan.visual;
        }
        const plan = validatePlan(rawPlan);
        Object.assign(next, plan);
        if (visualSaved) {
          try { localStorage.setItem(key, JSON.stringify(plan)); } catch {}
        }
      } else if (savedVisual!==null && hasRawVisual) {
        const plan = validatePlan(rawPlan);
        Object.assign(next, plan);
        if (sameVisual(rawPlan.visual, savedVisual)) {
          try { localStorage.setItem(key, JSON.stringify(plan)); } catch {}
        } else {
          conflictVisual = rawPlan.visual;
        }
      } else {
        const plan = validatePlan(rawPlan);
        Object.assign(next, plan);
      }
    } catch {
      blocked = true;
    }
  }
  if (savedVisual!==null) {
    try { next.visual = validateVisual(JSON.parse(savedVisual)); }
    catch { visualBlocked = true; }
  }
  state = next;
  if (blocked || visualBlocked)
    message("保存された記録を読み込めないため、自動保存は停止されました。JSONを保存してください。",true);
  else if (conflictVisual!==undefined || hasUnmigratedVisual)
    message("保存先に未統合の画像試験の記録があるため、両方を保持しています。JSONを保存して確認してください。",true);
  else
    message("このブラウザーに保存された記録が読み込まれました。");
}

function persist(target = "both") {
  const writePlan = target==="plan" || target==="both";
  const writeVisual = target==="visual" || target==="both";
  let failed = false;
  let planVisualWritten = false;
  if (hasUnmigratedVisual && !visualBlocked && writeVisual) {
    unmigratedVisual = JSON.parse(JSON.stringify(state.visual));
  }
  if (hasUnmigratedVisual && !visualBlocked) {
    let existingVis = null;
    let readOk = true;
    try { existingVis = localStorage.getItem(visualKey); }
    catch {
      readOk = false;
      if (writeVisual) {
        failed = true;
        if (!writePlan && !writePlanVisualOnly(unmigratedVisual)) failed = true;
      }
    }
    if (readOk && existingVis!==null) {
      if (!sameVisual(unmigratedVisual, existingVis)) {
        conflictVisual = unmigratedVisual;
        visualInPlanKey = true;
      }
      hasUnmigratedVisual = false;
      unmigratedVisual = undefined;
      if (conflictVisual!==undefined && !writePlan) {
        if (!writePlanVisualOnly(conflictVisual)) failed = true;
        else planVisualWritten = true;
      }
    } else if (readOk) {
      try {
        localStorage.setItem(visualKey, JSON.stringify(unmigratedVisual));
        hasUnmigratedVisual = false;
        unmigratedVisual = undefined;
      } catch {
        if (writeVisual) {
          failed = true;
          if (!writePlan && !writePlanVisualOnly(unmigratedVisual)) failed = true;
        }
      }
    }
    if (!hasUnmigratedVisual && !writePlan && !blocked && conflictVisual===undefined) {
      try {
        const raw = localStorage.getItem(key);
        if (raw!==null) {
          const parsed = JSON.parse(raw);
          if (parsed && typeof parsed==="object" && "visual" in parsed) {
            delete parsed.visual;
            localStorage.setItem(key, JSON.stringify(parsed));
          }
        }
      } catch {}
    }
  }
  if (writePlan && !blocked) {
    try {
      const planObj = {
        version:state.version, archive:state.archive, tasks:state.tasks, gates:state.gates
      };
      if (hasUnmigratedVisual) planObj.visual = unmigratedVisual;
      else if (conflictVisual!==undefined) planObj.visual = conflictVisual;
      localStorage.setItem(key, JSON.stringify(planObj));
    } catch { failed = true; }
  }
  if (writeVisual && !visualBlocked && !hasUnmigratedVisual) {
    if (visualInPlanKey) {
      conflictVisual = JSON.parse(JSON.stringify(state.visual));
      if (!writePlan && !planVisualWritten && !writePlanVisualOnly(conflictVisual)) failed = true;
    } else {
      try { localStorage.setItem(visualKey, JSON.stringify(state.visual)); }
      catch { failed = true; }
    }
  }
  syncConflictUI();
  if (failed)
    message("このブラウザーでは記録を保存できません。JSONを保存してください。",true);
  else if (blocked || visualBlocked || hasUnmigratedVisual || conflictVisual!==undefined)
    message("以前の記録が残っています。入力内容をJSONに保存してください。",true);
  else
    message("このブラウザーに記録が保存されました。");
}

const selected = gid => $("filter").value==="all" || $("filter").value===gid ||
  ($("filter").value==="major" && primary.includes(gid)) ||
  ($("filter").value==="extra" && !primary.includes(gid));
const visible = (task,i) => selected(task.gid) && (!$("todo").checked || !state.tasks[i].done);
const completed = data => data.tasks.filter(t => t.done).length;
const percent = (n,m) => Math.round(n/m*100)+"%";

function notesLabel() {
  const notes = Array.from(document.querySelectorAll("section.stage:not([hidden]) li:not([hidden]) details"));
  $("expand").disabled = !notes.length;
  $("expand").textContent = notes.length && notes.every(t => t.open) ? "記録欄を閉じる" : "記録欄を開く";
  return notes;
}

function update() {
  for (const row of state.visual.studies) {
    const tasks = state.visual.tasks.filter(t => t.id.startsWith(row.id+"-"));
    $(row.id+"-count").textContent = "完了 "+completed({tasks})+" / "+tasks.length;
    $(row.id+"-print").textContent = [row.note,row.evidence].filter(Boolean).join("\n");
    for (const t of tasks) $(t.id).classList.toggle("done",t.done);
  }
  const n = completed(state);
  const isPrimary = $("filter").value==="major";
  $("major").setAttribute("aria-pressed", String(isPrimary));
  $("major").textContent = isPrimary ? "すべての段階を表示する" : "主試験だけを表示する";
  $("total").textContent = n+" / "+work.length+"　"+percent(n,work.length);
  $("bar").value = n;
  $("recorded").textContent = state.gates.filter(g => g.status!=="未判定").length+" / "+stages.length;
  $("passed").textContent = state.gates.filter(g => g.status==="達成").length+" / "+stages.length;
  for (const [i,g] of state.gates.entries()) {
    const id = g.id;
    const count = idsByStage[i].filter(tid => byId(tid).done).length;
    const amount = count+" / "+counts[i];
    $(id).hidden = !selected(id);
    $(id+"-count").textContent = "完了した作業　"+amount;
    $(id+"-badge").textContent = g.status;
    $(id+"-badge").className = g.status==="達成" ? "pass" : g.status==="未達" ? "alert" : "";
    $(id+"-progress").textContent = amount;
    $(id+"-pct").textContent = percent(count,counts[i]);
    $(id+"-bar").value = count;
    $(id+"-nav").setAttribute("aria-pressed",String($("filter").value===id));
    const alerts = [];
    if (g.status!=="未判定") {
      if (!g.note.trim()) alerts.push("判定の理由を記入してください。");
      if (!g.evidence.trim() && g.status!=="未評価") alerts.push("判定の証拠を記入してください。");
      if (g.status==="達成" && count!==counts[i]) alerts.push("未完了の作業が残っています。");
    }
    $(id+"-alert").textContent = alerts.join(" ");
    $(id+"-print").textContent = ["判定　"+g.status, g.who&&"判定者　"+g.who,
      g.note&&"理由　"+g.note, g.evidence&&"証拠　"+g.evidence].filter(Boolean).join("\n");
  }
  state.tasks.forEach((t,i) => {
    $(t.id).hidden = !visible(work[i],i);
    $(t.id).classList.toggle("done",t.done);
    $(t.id+"-mark").textContent = t.note.trim() || t.evidence.trim() ? "記入済み" : "";
    $(t.id+"-print").textContent = [t.done ? "完了" : "未完了",t.note&&"記録　"+t.note,
                                   t.evidence&&"証拠　"+t.evidence].filter(Boolean).join("\n");
  });
  const shown = work.filter(visible);
  $("selection").textContent = shown.length+"件の作業が表示されています。判定欄は作業の完了状況にかかわらず表示されます。";
  $("next").disabled = !shown.some(t => !byId(t.id).done);
  syncConflictUI();
  notesLabel();
}

function fill() {
  showArchive();
  for (const row of [...state.tasks,...state.gates,...visualRows()]) {
    for (const name of Object.keys(row)) {
      if (name==="id") continue;
      const el = $(row.id+"-"+name);
      if (name==="done") { el.disabled = false; el.checked = row.done; }
      else el.value = row[name];
    }
  }
  $("filter").value = "all";
  $("todo").checked = false;
  update();
}

function edit(event) {
  const node = event.target;
  const {record,field} = node.dataset;
  if (!record || !field) return;
  const row = byId(record);
  const value = field==="done" ? node.checked : node.value;
  if (row[field]===value) return;
  row[field] = value;
  update();
  const side = record.startsWith("V") ? "visual" : "plan";
  persist(side);
}

function download(body,ext,name="Signal_Tracker") {
  const type = ext==="csv" ? "text/csv" : "application/json";
  const url = URL.createObjectURL(new Blob([body],{type:type+";charset=utf-8"}));
  const a = document.createElement("a");
  a.href = url;
  a.download = name+"."+ext;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url),30000);
  message(ext==="csv" ? "CSVの保存先を確認してください。判定は各段階の先頭行に記載されています。"
                      : "JSONの保存先を確認してください。");
}

async function importFile(e) {
  const file = e.target.files[0];
  if (!file) return;
  try {
    if (file.size > 20000000) { message("20 MB以下のJSONを選択してください。",true); return; }
    const source = JSON.parse((await file.text()).replace(/^\uFEFF/,""));
    if ([legacy1,legacy2].includes(source.version)) {
      const previous = checkArchive(source);
      const warn = state.archive ? "現在の旧版の記録は置き換えられます。" : "";
      if (!confirm("現行版の作業と判定は変更されません。"+warn+"旧版の記録を参考資料として読み込みますか？")) return;
      state.archive = previous;
      showArchive();
      $("archive").open = true;
      persist("plan");
      return;
    }
    const candidate = validate(source);
    const hasVisual = "visual" in source;
    const archiveInfo = state.archive ? "現在の旧版の記録は置き換えられます。" : "";
    let visualInfo = hasVisual ? "画像試験の記録も置き換えられます。" : "画像試験の記録は保持されます。";
    if (hasVisual && source.visual.version===preColabVersion) visualInfo += "V5-06～10は未完了になります。";
    if (!confirm("従来の作業のうち完了した作業は"+completed(candidate)+"件です。"+archiveInfo+visualInfo+"このJSONを読み込みますか？")) return;
    if (!hasVisual) {
      let preserved = state.visual;
      try {
        const latestVisual = localStorage.getItem(visualKey);
        if (latestVisual!==null) preserved = validateVisual(JSON.parse(latestVisual));
      } catch {}
      candidate.visual = preserved;
      blocked = false;
      state = candidate;
      fill();
      persist("plan");
    } else {
      blocked = false;
      visualBlocked = false;
      hasUnmigratedVisual = false;
      unmigratedVisual = undefined;
      conflictVisual = undefined;
      visualInPlanKey = false;
      state = candidate;
      fill();
      persist("both");
    }
  } catch {
    message("JSONを読み込めません。ファイルの形式と計画の版を確認してください。現在の記録は変更されていません。",true);
  } finally {
    e.target.value = "";
  }
}

function start() {
  restore();
  fill();
  $("visual").addEventListener("input",edit);
  $("visual").addEventListener("change",edit);
  $("stages").addEventListener("input",edit);
  $("stages").addEventListener("change",edit);
  $("stages").addEventListener("toggle",notesLabel,true);
  $("filter").onchange = $("todo").onchange = update;
  $("major").onclick = () => {
    $("filter").value = $("filter").value==="major" ? "all" : "major";
    update();
  };
  for (const g of stages) {
    $(g+"-nav").onclick = () => {
      $("filter").value = $("filter").value===g ? "all" : g;
      update();
    };
  }
  $("next").onclick = () => {
    const t = work.find((task,i) => visible(task,i) && !state.tasks[i].done);
    if (!t) return;
    $(t.id).scrollIntoView({block:"center"});
    $(t.id+"-done").focus({preventScroll:true});
  };
  $("expand").onclick = () => {
    const notes = notesLabel();
    const open = notes.some(t => !t.open);
    notes.forEach(t => t.open = open);
    notesLabel();
  };
  $("print").onclick = () => window.print();
  $("save").onclick = () => download(JSON.stringify(state,null,2),"json");
  $("conflict-save").onclick = () => {
    if (conflictVisual===undefined) return;
    let alt = conflictVisual;
    if (visualInPlanKey) {
      try {
        const raw = localStorage.getItem(visualKey);
        if (raw!==null) alt = JSON.parse(raw);
      } catch {}
    }
    try {
      download(JSON.stringify({...state, visual:validateVisual(alt)},null,2),"json","Signal_Tracker_conflict");
    } catch {
      message("未統合の画像試験の記録をJSONに保存できません。",true);
    }
  };
  $("archive-save").onclick = () => {
    if (state.archive) download(JSON.stringify(state.archive,null,2),"json","Signal_Tracker_previous");
  };
  $("csv").onclick = () => download(makeCSV(state),"csv");
  $("load").onclick = () => $("file").click();
  $("file").onchange = importFile;
  document.documentElement.classList.add("ready");
}
start();
</script>
</body>
</html>
"""


def build():
    phases, visual = read_plan()
    counts = [len(p["tasks"]) for p in phases]
    ids = [p["id"] for p in phases]
    major = [p for p in phases if p["id"] in PRIORITY]
    other = [p for p in phases if p["id"] not in PRIORITY]
    raw = json.dumps(phases, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    visual_raw = json.dumps(visual, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    values = {
        "__IDENT__": hashlib.sha256(raw.encode()).hexdigest()[:14],
        "__VISUAL_IDENT__": hashlib.sha256(visual_raw.encode()).hexdigest()[:14],
        "__VISUAL_COUNTS__": json.dumps({p["id"]:len(p["tasks"]) for p in visual}),
        "__VISUAL_CARDS__": "".join(visual_card(p) for p in visual),
        "__TOTAL__": str(sum(counts)),
        "__COUNTS__": json.dumps(counts),
        "__STAGES__": json.dumps(ids),
        "__PRIORITY__": json.dumps([p["id"] for p in major]),
        "__STATUSES__": json.dumps(STATUSES, ensure_ascii=False),
        "__MAIN_VISIBILITY__": "" if major else " hidden",
        "__OTHER_VISIBILITY__": "" if other else " hidden",
        "__MAJOR_NAV__": "".join(nav_item(p) for p in major),
        "__OTHER_NAV__": "".join(nav_item(p) for p in other),
        "__GROUP_OPTIONS__": (('<option value="major">主試験だけを表示する</option>' if major else '') +
                              ('<option value="extra">事前検査と追加試験を表示する</option>' if major and other else '')),
        "__OPTIONS__": "".join(
            f'<option value="{p["id"]}">{p["id"]}　{escape(p["name"])}</option>' for p in phases
        ),
        "__SECTIONS__": "".join(section(p, 1 + sum(counts[:i])) for i, p in enumerate(phases)),
    }
    html = PAGE
    for name, content in values.items():
        html = html.replace(name, content)
    (ROOT / "Signal_Tracker.html").write_text(html, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    build()
