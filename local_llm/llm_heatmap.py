"""Local, teacher-forced activation patching for HF Llama / Qwen2 / Qwen3."""
import argparse
import html
import inspect
import math
import os
from pathlib import Path

# Do this before importing transformers or huggingface_hub.
os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                  TRANSFORMERS_OFFLINE="1", DO_NOT_TRACK="1")


def align(tokenizer, prompts, choices):
    def ids(s):
        return tokenizer.encode(s, add_special_tokens=False)

    a, b = [ids(s) for s in prompts]
    diff = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
    if len(a) != len(b) or len(diff) != 1:
        raise ValueError(f"2文のトークン数を揃え、異なるIDを1か所にしてください。"
                         f" 2文の長さは {len(a)} と {len(b)} で、共通範囲内の差は {len(diff)} か所です。")
    candidates = []
    for choice in choices:
        pair = []
        for text, seq in zip(prompts, (a, b)):
            cont = ids(text + choice)
            if len(cont) != len(seq)+1 or cont[:-1] != seq:
                raise ValueError(f"{choice!r} は文末に1トークンとして追記できません。空白や語境界を調整してください。")
            pair.append(cont[-1])
        if pair[0] != pair[1] or pair[0] in tokenizer.all_special_ids:
            raise ValueError("どちらの文でも同じ1トークンになる通常の候補を指定してください。")
        candidates.append(pair[0])
    if candidates[0] == candidates[1]:
        raise ValueError("候補AとBのトークンIDが同じです。")
    return a, b, diff[0], candidates


def sample(n, k, must=()):
    # Add points farthest from those selected, preserving the specified positions.
    sel = set(must) | {0, n-1}
    while len(sel) < min(n, k):
        lo, hi = max(zip(sorted(sel), sorted(sel)[1:]), key=lambda p: p[1]-p[0])
        sel.add((lo+hi)//2)
    return sorted(sel)


def observed(args, tok, a, b, changed, candidates):
    import torch
    import transformers
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = args.dtype
    if dtype == "auto":
        dtype = ("bfloat16" if torch.cuda.is_bf16_supported() else "float16") if device == "cuda" else "float32"
    config = transformers.AutoConfig.from_pretrained(str(args.model), local_files_only=True,
                                                       trust_remote_code=False)
    if config.model_type not in {"qwen2", "qwen3", "llama"}:
        raise ValueError(f"モデル形式 {config.model_type!r} は対象外です。llama / qwen2 / qwen3 が対象です。")
    if getattr(config, "quantization_config", None):
        raise ValueError("量子化済みモデルには対応していません。")
    n = len(a)
    if n > getattr(config, "max_position_embeddings", n):
        raise ValueError("モデルの最大トークン数を超えています。")
    depth = config.num_hidden_layers
    layers = sample(depth, args.layers)
    positions = sample(n, args.positions, [changed])
    total = len(layers) * len(positions)
    if total > 768:
        raise ValueError(f"介入数 {total} は上限の768件を超えます。--layers または --positions を小さくしてください。")
    print(f"{device} / {dtype} で {depth} 層と {n} トークンを対象に、全体が2回測定され、介入が {total} 回実行されます。", flush=True)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        str(args.model), config=config, trust_remote_code=False,
        use_safetensors=True, local_files_only=True, dtype=getattr(torch, dtype)
    ).to(device).eval()
    blocks = model.model.layers
    if len(blocks) != depth:
        raise ValueError("モデルの層数が設定と一致しません。")
    base, ref = [torch.tensor([seq], dtype=torch.long, device=device) for seq in (a, b)]
    kwargs = {"use_cache": False, "return_dict": True}
    if "logits_to_keep" in inspect.signature(model.forward).parameters:
        kwargs["logits_to_keep"] = 1

    def score(inp):
        logits = model(input_ids=inp, **kwargs).logits[0, -1].float()
        v = (logits[candidates[1]]-logits[candidates[0]]).item()
        if not math.isfinite(v):
            raise ValueError("logitに非有限値があります。dtype とモデルを確認してください。")
        return v

    def residual(out):
        h = out[0] if isinstance(out, tuple) else out
        if not torch.is_tensor(h) or h.ndim != 3 or h.shape[:2] != (1, n):
            raise ValueError("期待した [1, sequence, hidden] の層出力ではありません。")
        return h

    def trace(inp):
        saved = []
        def tap(module, inputs, out):
            saved.append(residual(out)[0].detach().to("cpu", copy=True))
        hooks = []
        try:
            for block in blocks:
                hooks.append(block.register_forward_hook(tap))
            s = score(inp)
        finally:
            for hook in hooks:
                hook.remove()
        if len(saved) != depth:
            raise RuntimeError("層と観測ベクトルの対応が取れません。")
        return s, saved

    def rms(x):
        values = x.float().square().mean(dim=-1).sqrt().tolist()
        if not all(map(math.isfinite, values)):
            raise ValueError("測定値に非有限値が含まれています。")
        return values

    with torch.inference_mode():
        s0, h0 = trace(base)
        s1, h1 = trace(ref)
        baseline = [rms(h) for h in h0]
        distance = [rms(r.float() - h.float()) for h, r in zip(h0, h1)]
        del h0
        effects = [[None]*n for _ in blocks]
        for i, layer in enumerate(layers):
            donor = h1[layer].to(device)
            for pos in positions:
                def patch(module, inputs, out):
                    h = residual(out).clone()
                    h[0, pos, :] = donor[pos]
                    return (h, *out[1:]) if isinstance(out, tuple) else h
                hook = blocks[layer].register_forward_hook(patch)
                try:
                    effects[layer][pos] = score(base) - s0
                finally:
                    hook.remove()
            print(f"介入完了 {(i+1)*len(positions)} / {total}", flush=True)
    labels = []
    for x, y in zip(a, b):
        def label(tid):
            raw = tok.decode([tid], clean_up_tokenization_spaces=False)
            if not raw or "�" in raw:
                raw = tok.convert_ids_to_tokens(tid)
            return str(raw).replace("\n", "↵").replace(" ", "␣").replace("\t", "⇥")
        labels.append(label(x) if x == y else f"{label(x)} → {label(y)}")
    fmt = f"{config.model_type} · {device} · {dtype} · torch {torch.__version__} · transformers {transformers.__version__}"
    return dict(labels=labels, changed=changed, a=a, b=b, model=args.model.name, fmt=fmt,
                prompts=[args.base, args.ref], choices=[args.a, args.b], candidates=candidates,
                score0=s0, score1=s1, matrices=[baseline, distance, effects])


PAGE = """<!doctype html><html lang="ja"><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'">
<title>ローカルLLMの内部状態</title><style>
*{box-sizing:border-box} body{background:#f4f6f3;color:#142f35;margin:0 auto;max-width:1230px;padding:24px 4%;font:15px/1.7 system-ui,sans-serif;overflow-wrap:anywhere}
h1{font-size:clamp(24px,4vw,34px);margin:0} h2{font-size:19px;margin:12px 0 5px} header{color:#125e5d;font-weight:bold;font-size:13px}
p{margin:7px 0}.box{background:white;border:1px solid #d8e2de;border-radius:12px;padding:14px;margin:16px 0}.pair{display:grid;grid-template-columns:1fr 1fr;gap:12px}pre{white-space:pre-wrap;margin:4px 0;line-height:1.5;font:15px/1.65 monospace}small{color:#405e61;display:block}
nav{display:flex;gap:7px;flex-wrap:wrap}nav button{cursor:pointer;font:inherit;padding:7px 16px;border:1px solid #a3b6b8;border-radius:20px;background:white;color:#143e42}
button[aria-pressed=true]{background:#104f50;color:white}.scroll{overflow:auto;max-height:61vh;margin:10px 0;overscroll-behavior:contain}table{border-spacing:2px;font-size:12px;text-align:center}th{white-space:nowrap;background:#e4ede9;padding:4px;position:sticky;top:0;z-index:2}th:first-child{left:0;z-index:3}tbody th{left:0;z-index:1}th.changed{background:#f8dcca}td{height:23px;min-width:32px;padding:0;background:repeating-linear-gradient(45deg,#f6f7f7 0 3px,#dfe5e7 3px 4px)}td button{cursor:pointer;display:block;width:100%;min-width:34px;height:27px;border:0;background:transparent}td button:hover,td button:focus{outline:2px solid #151f21;outline-offset:-2px}
output{display:block;background:#e2efea;font-family:monospace;padding:8px;min-height:44px}section{margin:16px 0}
@media(max-width:650px){.pair{grid-template-columns:1fr}body{font-size:14px}.box{padding:10px}nav button{padding:6px 10px}}
</style><body><header>LOCAL LLM　/　内部状態と介入</header><h1>層と位置ごとに次のトークンへの影響を調べる</h1>
"""
SCRIPT = """<script>
const buttons=Array.from(document.querySelectorAll('nav button'));
const panels=Array.from(document.querySelectorAll('section'));
buttons.forEach((btn,i)=>btn.onclick=()=>{buttons.forEach((b,j)=>{b.setAttribute('aria-pressed',i===j);panels[j].hidden=i!==j;});});
for (const e of ['pointerover','click','focusin']) document.addEventListener(e, ev=>{
 const b=ev.target.closest('td button'); if(!b) return; b.closest('section').querySelector('output').textContent=b.title;
});
buttons[2].click();
</script></body></html>"""


def report(labels, changed, a, b, model, fmt, prompts, choices, candidates, score0, score1, matrices):
    esc = html.escape
    lines = [PAGE, f"<p>{esc(model)}　{len(matrices[0])}層 × {len(labels)}トークン</p><small>{esc(fmt)}</small>",
             '<div class="pair">']
    for title, prompt, score in zip(("基準文", "参照文"), prompts, (score0, score1)):
        lines.append(f'<div class="box"><b>{title}　S = {score:+.5f}</b><pre>{esc(prompt)}</pre></div>')
    lines.append(f'</div><p>A = {esc(repr(choices[0]))}（ID {candidates[0]}）　B = {esc(repr(choices[1]))}（ID {candidates[1]}）</p>')
    lines.append(f"<p>S は次の候補のロジット差 logit(B) − logit(A) です。正ならB、負ならAのスコアが高くなります。参照文のSから基準文のSを引くと {score1-score0:+.5f} になります。</p>")
    lines.append("<p>各セルを選ぶと数値が表示されます。横軸は入力位置を示し、縦軸には上から順にデコーダー層が並びます。色付きの列見出しが入力の変更点です。</p>")
    names = ("活性の大きさ", "状態の差", "置換の影響")
    explanations = (
        "基準文の各層の出力について、隠れ状態の二乗平均平方根（RMS）が表示されます。大きさだけで出力への寄与は判断できません。",
        "参照文と基準文の隠れ状態の差ベクトルの二乗平均平方根（RMS）が表示されます。方向は表しません。",
        "基準文のこの位置・層だけを参照文のベクトルに置き換えたときの S の変化量です。セルごとに独立して再計算されます。")
    lines.append("<nav>" + "".join(f"<button>{s}</button>" for s in names) + "</nav>")
    for k, (name, why, matrix) in enumerate(zip(names, explanations, matrices)):
        vals = [(abs(v), i, j) for i, row in enumerate(matrix) for j, v in enumerate(row) if v is not None]
        peak, li, pi = max(vals)
        legend = f"白 0 ～ 青緑 {peak:.5g}" if k < 2 else f"橙 −{peak:.5g}（A方向） ～ 白 0 ～ 青緑 +{peak:.5g}（B方向）"
        if not peak:
            legend = "全測定値 0"
        lines.append(f'<section class="box"><h2>{name}</h2><p>{why}</p><small>{legend}　色の濃さは絶対値の平方根に比例します。斜線のセルは未測定です。測定したセルは {len(vals)} 個です。</small>')
        lines.append(f'<output>最大絶対値　L{li+1} / #{pi+1}　{esc(labels[pi])}　{matrix[li][pi]:+.6g}</output>')
        lines.append('<div class="scroll"><table><thead><tr><th>層 / 位置</th>')
        for i, text in enumerate(labels):
            attr = ' class="changed"' if i == changed else ""
            lines.append(f"<th{attr}>#{i+1}<br>{esc(text)}</th>")
        lines.append("</tr></thead><tbody>")
        for l, row in enumerate(matrix, 1):
            lines.append(f"<tr><th>L{l}</th>")
            for j, value in enumerate(row):
                if value is None:
                    lines.append('<td title="未測定"></td>')
                    continue
                color = (188, 76, 29) if value < 0 else (0, 99, 98)
                ratio = math.sqrt(abs(value)/peak) if peak else 0
                rgb = ",".join(str(round(253*(1-ratio)+c*ratio)) for c in color)
                pair = str(a[j]) if a[j] == b[j] else f"{a[j]} → {b[j]}"
                desc = f"L{l} / #{j+1}　{labels[j]}（ID {pair}）　{name} {value:+.6g}"
                if k == 2:
                    desc += f"　置換後の S {score0+value:+.6g}"
                lines.append(f'<td style="background:rgb({rgb})"><button title="{esc(desc)}" aria-label="{esc(desc)}"></button></td>')
            lines.append("</tr>")
        lines.append("</tbody></table></div></section>")
    lines.append("<p>測定点は各デコーダーブロックの出力です。最終正規化と出力層は通常どおり適用されます。最終層の末尾を置換したとき、Sが参照文の値と一致するか確認してください。先頭の共通部分や最終層の他位置では、通常、影響はほぼゼロです。</p>")
    lines.append("<small>一つの文対と二つの候補に限った結果です。色の強い位置に意味や根拠が単独で格納されているとは限りません。逆方向の置換や別の文対で再検証してください。</small>")
    return "".join(lines) + SCRIPT


def main():
    p = argparse.ArgumentParser(description="HF形式のローカルモデルで次の1トークンへの介入効果を測ります。")
    p.add_argument("model", type=Path, help="safetensors とトークナイザーを含むディレクトリ")
    p.add_argument("--base", default="The number is (3). The number is (")
    p.add_argument("--ref", default="The number is (7). The number is (")
    p.add_argument("--a", default="3")
    p.add_argument("--b", default="7")
    p.add_argument("--layers", type=int, default=8, help="介入する層数（2以上）")
    p.add_argument("--positions", type=int, default=12, help="介入する位置数（3以上）")
    p.add_argument("--out", type=Path, default=Path("llm_heatmap.html"))
    p.add_argument("--device", choices=["auto","cuda","cpu"], default="auto")
    p.add_argument("--dtype", choices=["auto","float32","float16","bfloat16"], default="auto")
    args = p.parse_args()
    if not args.model.is_dir() or not (args.model/"config.json").is_file():
        p.error("ローカルのHFモデルフォルダーを指定してください。")
    if args.layers < 2 or args.positions < 3:
        p.error("--layers は2以上、--positions は3以上です。")
    if args.out.suffix.lower() != ".html" or args.out.exists() or not args.out.parent.is_dir():
        p.error("出力先は既存フォルダー内の新しい .html ファイルにしてください。")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(args.model), local_files_only=True, trust_remote_code=False)
    try:
        a, b, changed, cand = align(tok, [args.base, args.ref], [args.a, args.b])
        if len(a) > 128:
            p.error("128トークン以内に短縮してください。")
        result = observed(args, tok, a, b, changed, cand)
    except ValueError as err:
        p.error(str(err))
    with args.out.open("x", encoding="utf-8") as out:
        out.write(report(**result))
    print(f"{args.out.resolve()} に保存されました。")


if __name__ == "__main__":
    main()
