/* Run with Node.js 18+; no browser or third-party libraries are required. */
'use strict';
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const assert = require('node:assert/strict');
const root = path.resolve(__dirname, '..');
const html = fs.readFileSync(path.join(root, 'Signal_Tracker.html'), 'utf8');
const {phases,visual} = JSON.parse(fs.readFileSync(path.join(root, 'protocol/roadmap.json'), 'utf8'));
const counts = phases.map(p=>p.tasks.length);
const total = counts.reduce((a,b)=>a+b,0);
const ids = phases.map(p=>p.id);
const primary = ids.filter(id=>['H5','L5','H6','L6'].includes(id));
const tid = n=>'T'+String(n).padStart(2,'0');
const nodes = new Map();
for (const match of html.matchAll(/<[^>]*?\sid="([^"]+)"[^>]*>/g)) {
  const [, id] = match;
  assert(!nodes.has(id), 'Duplicate element ID: ' + id);
  const attrs = {};
  const handlers = {};
  const classes = new Set();
  nodes.set(id, {
    id, value:'', checked:false, textContent:id, hidden:false, attrs, handlers,
    dataset: {record: match[0].match(/data-record="([^"]+)"/)?.[1],
              field: match[0].match(/data-field="([^"]+)"/)?.[1]},
    classList: {toggle:(name,enabled)=>enabled?classes.add(name):classes.delete(name)},
    addEventListener:(type,fn)=>handlers[type]=fn,
    setAttribute:(name,value)=>attrs[name]=value
  });
}
const element = id => {
  assert(nodes.has(id), 'Missing element: '+id);
  return nodes.get(id);
};
assert.ok(counts.every(n=>Number.isInteger(n) && n>0));
assert(html.includes('id="bar" max="'+total+'"'));
assert(!html.includes('__OPTIONS__'));
const taskTexts = phases.flatMap(p=>p.tasks);
const escapeText = s => s.replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;')
                         .replaceAll('"','&quot;').replaceAll("'",'&#x27;');
for (const [i,txt] of taskTexts.entries()) {
  const id = 'T'+String(i+1).padStart(2,'0');
  assert(html.includes('id="'+id+'-text">'+escapeText(txt)+'</span>'), id);
}
for (const p of phases) for (const k of ['name','dep','output','rule','fail']) {
  assert(html.includes('id="'+p.id+'-'+k+'">'+escapeText(p[k])));
}
assert.deepEqual(visual.map(p=>[p.pr,p.id,p.tasks.length]), [[4,'V5',10],[5,'V6',5]]);
for (const name of ['Google Colab','Qwen3.8-27B','Gemma 4-12B']) assert(visual[0].tasks[5].includes(name));
for (const p of visual) {
  for (const field of ['name','dep','output','rule','fail']) assert(html.includes(escapeText(p[field])));
  for (const task of p.tasks) assert(html.includes(escapeText(task)));
}
const storage = new Map();
let consent = false;
let question = '';
const context = vm.createContext({
  document: {getElementById:element, querySelectorAll:()=>[], documentElement:{classList:{add(){}}}},
  localStorage: {getItem:key=>storage.get(key)??null, setItem:(key,v)=>storage.set(key,v)},
  confirm:q=>{question=q;return consent;}
});
const run = js=>vm.runInContext(js,context);
const code = html.match(/<script>([\s\S]+?)<\/script>/)[1];
run(code);
const state = ()=>JSON.parse(run('JSON.stringify(state)'));
const set = (id,value)=>{
  const node = element(id);
  if (node.dataset.field==='done') node.checked = value;
  else node.value = value;
  element(id.startsWith('V')?'visual':'stages').handlers.input({target:node});
};
assert.equal(state().version,'signal-plan-v3-fcb1b46b0e4fc7');
assert.equal(state().visual.tasks.length,visual.reduce((n,p)=>n+p.tasks.length,0));
assert.deepEqual(state().visual.studies.map(p=>p.id),['V5','V6']);
assert.equal(element('V5-01-done').disabled,false);
set('V5-01-done',true);
set('V6-note','画像試験の結果');
set('V5-evidence','visual.json');
assert.equal(element('V5-count').textContent,'完了 1 / '+visual[0].tasks.length);
assert.equal(element('V6-count').textContent,'完了 0 / '+visual[1].tasks.length);
assert.equal(element('bar').value,0);
run('state=blank(); restore(); fill()');
assert.equal(element('V5-01-done').checked,true);
assert.equal(element('V6-note').value,'画像試験の結果');
assert.equal(element('V5-evidence').value,'visual.json');
assert.equal(state().tasks.length, total);
assert.deepEqual(state().gates.map(g=>g.id), ids);
assert.equal(element('archive').hidden,true);
assert.equal(state().archive,null);
const first = ids[0];
const last = ids.at(-1);
const checkTask = tid(total);
set('T01-done',true);
assert.equal(element('bar').value,1);
assert.equal(element(first+'-bar').value,1);
assert.equal(element(first+'-status').value,'未判定');
set(first+'-status','達成');
assert.match(element(first+'-alert').textContent,/判定の理由/);
assert.equal(element('passed').textContent,'1 / '+ids.length);
set(first+'-evidence','file.csv');
set(checkTask+'-note','<b>実験結果</b>');
set(checkTask+'-evidence','=1+1');
const copy = state();
run('state=blank(); restore(); fill()');
assert.deepEqual(state(),copy);
assert.equal(element(checkTask+'-note').value,'<b>実験結果</b>');
assert.match(element(checkTask+'-print').textContent,/<b>実験結果<\/b>/);
element('todo').checked=true;
element('todo').onchange();
assert.equal(element('T01').hidden,true);
assert.equal(element('T02').hidden,false);
element('todo').checked=false;
element('todo').onchange();
if (primary.length) {
  element('major').onclick();
  for (const id of ids) assert.equal(element(id).hidden,!primary.includes(id),id);
  element('major').onclick();
  for (const id of ids) assert.equal(element(id).hidden,false);
  element('filter').value='extra';
  element('filter').onchange();
  for (const id of ids) assert.equal(element(id).hidden,primary.includes(id),id);
}
for (const [i,id] of ids.entries()) {
  element(id+'-nav').onclick();
  assert.equal(element('filter').value,id);
  assert.equal(element(id).hidden,false);
  assert.equal(element(tid(1+counts.slice(0,i).reduce((a,b)=>a+b,0))).hidden,false);
  if (id!==first) assert.equal(element(first).hidden,true);
  set(id+'-note','note-'+id);
  assert.equal(state().gates[i].note,'note-'+id);
  if (id!==first) set(id+'-status','保留');
  assert.equal(state().gates[i].status,(id===first?'達成':'保留'));
  element(id+'-nav').onclick();
}
run('state=blank(); fill()');
context.snapshot=copy;
run('state=validate(snapshot); fill()');
const csv = run('makeCSV(state)');
assert(!csv.includes('画像試験の結果') && !csv.includes('visual.json'));
assert.equal(csv.trim().split('\r\n').length,total+1);
assert(csv.includes('"T01"') && csv.includes('"'+checkTask+'"') && csv.includes('"\'=1+1"'));
assert.equal((csv.match(/"未判定"/g)||[]).length,ids.length-1);
for (const expr of [
  'x.version="different"', 'x.tasks[0].done=1', 'x.tasks.pop()', 'x.gates[0].id="other"',
  'x.gates[0].status="other"', 'x.tasks[0].evidence="X".repeat(5001)', 'x.archive={version:"invalid"}',
  'x.visual.version="different"', 'x.visual=null', 'x.visual.tasks[0].done=1',
  'x.visual.tasks.pop()', 'x.visual.studies[0].id="other"', 'x.visual.studies[0].note="X".repeat(5001)'
]) assert.throws(()=>run('(()=>{const x=blank();'+expr+';validate(x)})()'));
const gates = Array.from({length:7},(_,i)=>({
  id:'G'+i,status:'達成',who:'AB',note:'reason-'+i,evidence:'link-'+i
}));
const legacy = {
  version:'signal-plan-v1-b8cf59dcf2092e',start:'legacy',
  weeks:Array.from({length:24}, (_,i)=>({
    id:'W'+String(i+1).padStart(2,'0'),a:i===0,b:i===23,note:'note-'+i,evidence:'ref-'+i,
    actual:'14',machine:'2'
  })),
  gates:gates.map(g=>({...g,date:'legacy'}))
};
const previous = {
  version:'signal-plan-v2-384beb8468217b',gates,
  tasks:Array.from({length:48}, (_,i)=>({
    id:tid(i+1),done:true,note:'old-note-'+i,evidence:'old-ref-'+i
  }))
};
const importJSON = async obj=>{
  const text = JSON.stringify(obj);
  const file = {size:Buffer.byteLength(text),text:async()=>text};
  await element('file').onchange({target:{files:[file],value:'data.json'}});
};
(async()=>{
  await importJSON(legacy);
  assert.deepEqual(state(), copy);
  assert(question.includes('旧版') && question.includes('変更されません'));
  consent=true;
  await importJSON(legacy);
  assert.deepEqual(state(),{...copy,archive:legacy});
  assert.equal(element('archive').hidden,false);
  assert.match(element('archive-text').textContent,/note-23/);
  await importJSON({...legacy,weeks:[]});
  assert.deepEqual(state(),{...copy,archive:legacy});
  await importJSON(previous);
  const migrated = state();
  assert.deepEqual(migrated,{...copy,archive:previous});
  assert.match(element('archive-text').textContent,/old-note-47/);
  assert.match(element('archive-text').textContent,/旧版 G6　達成/);
  assert(!run('makeCSV(state)').includes('old-note-'));
  await importJSON({...previous, tasks: previous.tasks.slice(1)});
  assert.deepEqual(state(),migrated);
  run('state=blank(); restore(); fill()');
  assert.deepEqual(state(),migrated);
  run('state=blank(); fill()');
  await importJSON(previous);
  assert(state().tasks.every(t=>!t.done && !t.note));
  assert(state().gates.every(g=>g.status==='未判定'));
  await importJSON(migrated);
  assert.deepEqual(state(),migrated);
  await importJSON(copy);
  assert(question.includes('現在の旧版の記録は置き換えられます'));
  assert.deepEqual(state(),copy);
  assert.equal(element('archive').hidden,true);
  const prior = JSON.parse(JSON.stringify(copy));
  delete prior.visual;
  prior.tasks[0].done = false;
  await importJSON(prior);
  assert(question.includes('画像試験の記録は保持されます'));
  assert.deepEqual(state(),{...prior,visual:copy.visual});
  await importJSON({...copy,visual:null});
  assert.deepEqual(state(),{...prior,visual:copy.visual});
  run('state=blank(); fill()');
  await importJSON(copy);
  assert(question.includes('画像試験の記録も置き換えられます'));
  assert.deepEqual(state(),copy);
  // Regression 1: legacy single-key payload migrates visual to local.signal-visual and removes visual from key.
  const planKey = run('key');
  const visKey = run('visualKey');
  assert.equal(visKey,'local.signal-visual');
  storage.clear();
  storage.set(planKey, JSON.stringify(copy));
  run('state=blank(); restore(); fill()');
  assert(storage.has(visKey));
  assert.deepEqual(JSON.parse(storage.get(visKey)), copy.visual);
  assert(!('visual' in JSON.parse(storage.get(planKey))));
  assert.deepEqual(state(), copy);
  // Regression 2: PR #3 payload without visual updates plan while preserving V5/V6 records.
  const pr3Payload = {
    version: copy.version,
    archive: copy.archive,
    tasks: copy.tasks.map((t,i)=>i===1?{...t,done:true}:t),
    gates: copy.gates
  };
  storage.set(planKey, JSON.stringify(pr3Payload));
  run('state=blank(); restore(); fill()');
  assert.equal(state().tasks[1].done, true);
  assert.deepEqual(state().visual, copy.visual);
  // Regression 3: unrestorable visual.version stays protected via both visualKey and legacy key.
  const badVisual = {
    ...copy.visual,
    version: 'signal-visual-incompatible',
    studies: [{id:'V5',note:'保持すべきメモ',evidence:''},{id:'V6',note:'',evidence:''}]
  };
  for (const mode of ['visualKey','legacyKey']) {
    storage.clear();
    if (mode==='visualKey') {
      storage.set(planKey, JSON.stringify(prior));
      storage.set(visKey, JSON.stringify(badVisual));
    } else {
      storage.set(planKey, JSON.stringify({...prior, visual: badVisual}));
    }
    run('state=blank(); restore(); fill()');
    assert.equal(run('blocked'), false, mode);
    assert.equal(run('visualBlocked'), true, mode);
    assert.equal(JSON.parse(storage.get(visKey)).studies[0].note, '保持すべきメモ', mode);
    await importJSON(prior);
    assert.equal(run('visualBlocked'), true, mode);
    assert.equal(JSON.parse(storage.get(visKey)).studies[0].note, '保持すべきメモ', mode);
    set('T01-done', !state().tasks[0].done);
    set('V5-note', '上書きしてはいけないメモ');
    assert.equal(JSON.parse(storage.get(visKey)).studies[0].note, '保持すべきメモ', mode);
    await importJSON(copy);
    assert.equal(run('visualBlocked'), false, mode);
    assert.deepEqual(JSON.parse(storage.get(visKey)), copy.visual, mode);
  }
  // Regression 4 (D-A1): quota failure on local.signal-visual keeps unmigrated visual inside key until writable.
  const origSetItem = context.localStorage.setItem;
  const unmigrated = {
    ...copy.visual,
    studies: [{id:'V5',note:'未移行メモ',evidence:''},{id:'V6',note:'',evidence:''}]
  };
  storage.clear();
  storage.set(planKey, JSON.stringify({...prior, visual: unmigrated}));
  context.localStorage.setItem = (k, v) => {
    if (k===visKey) throw new Error('QuotaExceededError');
    return origSetItem(k, v);
  };
  try {
    run('state=blank(); restore(); fill()');
    assert.equal(run('hasUnmigratedVisual'), true);
    assert.equal(storage.has(visKey), false);
    assert.equal(JSON.parse(storage.get(planKey)).visual.studies[0].note, '未移行メモ');
    set('T01-done', !state().tasks[0].done);
    assert.equal(storage.has(visKey), false);
    assert.equal(JSON.parse(storage.get(planKey)).visual.studies[0].note, '未移行メモ');
    assert.equal(JSON.parse(storage.get(planKey)).tasks[0].done, state().tasks[0].done);
  } finally {
    context.localStorage.setItem = origSetItem;
  }
  run('state=blank(); restore(); fill()');
  assert.equal(run('hasUnmigratedVisual'), false);
  assert.equal(JSON.parse(storage.get(visKey)).studies[0].note, '未移行メモ');
  assert(!('visual' in JSON.parse(storage.get(planKey))));
  // Regression 5 (5082174562 & 5082174571): multi-tab target-selective persist and conflict preservation.
  let setItemHook = (k,v)=>storage.set(k,v);
  function createTab() {
    const tabNodes = new Map();
    const downloads = [];
    const blobs = new Map();
    let blobSeq = 0;
    for (const match of html.matchAll(/<[^>]*?\sid="([^"]+)"[^>]*>/g)) {
      const [, id] = match;
      const attrs = {};
      const handlers = {};
      const classes = new Set();
      tabNodes.set(id, {
        id, value:'', checked:false, textContent:id, hidden:false, attrs, handlers,
        dataset: {record: match[0].match(/data-record="([^"]+)"/)?.[1],
                  field: match[0].match(/data-field="([^"]+)"/)?.[1]},
        classList: {toggle:(name,enabled)=>enabled?classes.add(name):classes.delete(name)},
        addEventListener:(type,fn)=>handlers[type]=fn,
        setAttribute:(name,value)=>attrs[name]=value
      });
    }
    const el = id => {
      assert(tabNodes.has(id), 'Missing element: '+id);
      return tabNodes.get(id);
    };
    class MockBlob {
      constructor(parts, opts) { this.text = parts.join(''); this.type = opts?.type || ''; }
    }
    const ctx = vm.createContext({
      document: {
        getElementById:el, querySelectorAll:()=>[], documentElement:{classList:{add(){}}},
        createElement:()=>({href:'', download:'', click(){ downloads.push({name:this.download, text:blobs.get(this.href).text}); }, remove(){}}),
        body:{append(){}}
      },
      Blob: MockBlob,
      URL: {
        createObjectURL: b=>{ const u='blob:'+(++blobSeq); blobs.set(u,b); return u; },
        revokeObjectURL: u=>blobs.delete(u)
      },
      setTimeout: ()=>0,
      localStorage: {getItem:k=>storage.get(k)??null, setItem:(k,v)=>setItemHook(k,v)},
      confirm:()=>true
    });
    const exec = js=>vm.runInContext(js, ctx);
    exec(code);
    return {
      run: exec,
      element: el,
      downloads,
      state: ()=>JSON.parse(exec('JSON.stringify(state)')),
      set: (id, value)=>{
        const node = el(id);
        if (node.dataset.field==='done') node.checked = value;
        else node.value = value;
        el(id.startsWith('V')?'visual':'stages').handlers.input({target:node});
      },
      importJSON: async obj=>{
        const text = JSON.stringify(obj);
        const file = {size:Buffer.byteLength(text),text:async()=>text};
        await el('file').onchange({target:{files:[file],value:'data.json'}});
      }
    };
  }
  // (A) 2-tab forward, reverse, PR #3 key-only writer, and stale import without visual / legacy archive.
  storage.clear();
  let tabA = createTab();
  let tabB = createTab();
  tabA.set('T01-note', '結果A');
  tabB.set('V5-note', '結果B');
  let tabC = createTab();
  assert.equal(tabC.state().tasks[0].note, '結果A');
  assert.equal(tabC.state().visual.studies[0].note, '結果B');
  tabB.set('V5-note', '結果B2');
  tabA.set('T01-note', '結果A2');
  tabC = createTab();
  assert.equal(tabC.state().tasks[0].note, '結果A2');
  assert.equal(tabC.state().visual.studies[0].note, '結果B2');
  // PR #3 key-only writer + PR #4 V5 editor
  const pr3Only = {
    version: copy.version,
    archive: null,
    tasks: copy.tasks.map((t,i)=>i===1?{...t,done:true}:t),
    gates: copy.gates
  };
  storage.set(planKey, JSON.stringify(pr3Only));
  tabB.set('V5-note', '結果B3');
  tabC = createTab();
  assert.equal(tabC.state().tasks[1].done, true);
  assert.equal(tabC.state().visual.studies[0].note, '結果B3');
  // Stale Tab B imports PR #3 v3 JSON without visual + legacy archive while Tab A edited V5
  const staleTabB = createTab();
  tabA.set('V5-note', '結果A-tab');
  await staleTabB.importJSON(prior);
  assert.equal(staleTabB.state().visual.studies[0].note, '結果A-tab');
  await staleTabB.importJSON(legacy);
  tabC = createTab();
  assert.equal(tabC.state().visual.studies[0].note, '結果A-tab');
  assert.equal(tabC.state().archive.version, legacy.version);
  // (B) Conflicting visualKey vs key.visual preserved across plan and visual edits until full JSON import.
  const oldVis = {
    ...copy.visual,
    studies: [{id:'V5',note:'旧メモ',evidence:''},{id:'V6',note:'',evidence:''}]
  };
  const newVis = {
    ...copy.visual,
    studies: [{id:'V5',note:'新メモ',evidence:''},{id:'V6',note:'',evidence:''}]
  };
  storage.clear();
  storage.set(visKey, JSON.stringify(oldVis));
  storage.set(planKey, JSON.stringify({...prior, visual: newVis}));
  const conflictTab = createTab();
  assert.notEqual(conflictTab.run('conflictVisual'), undefined);
  assert.equal(JSON.parse(storage.get(visKey)).studies[0].note, '旧メモ');
  assert.equal(JSON.parse(storage.get(planKey)).visual.studies[0].note, '新メモ');
  conflictTab.set('T01-note', '編集後も保持');
  assert.equal(JSON.parse(storage.get(planKey)).visual.studies[0].note, '新メモ');
  assert.equal(JSON.parse(storage.get(visKey)).studies[0].note, '旧メモ');
  conflictTab.set('V6-note', 'V6メモ');
  assert.equal(JSON.parse(storage.get(planKey)).visual.studies[0].note, '新メモ');
  assert.equal(JSON.parse(storage.get(visKey)).studies[1].note, 'V6メモ');
  await conflictTab.importJSON(copy);
  assert.equal(conflictTab.run('conflictVisual'), undefined);
  assert(!('visual' in JSON.parse(storage.get(planKey))));
  assert.deepEqual(JSON.parse(storage.get(visKey)), copy.visual);
  // Regression 6 (#115 / #116): hasUnmigratedVisual + concurrent visualKey write + persist("plan")
  storage.clear();
  const pendingVis = {
    ...copy.visual,
    studies: [{id:'V5',note:'未移行側メモ',evidence:''},{id:'V6',note:'',evidence:''}]
  };
  const concurrentVis = {
    ...copy.visual,
    studies: [{id:'V5',note:'別タブメモ',evidence:''},{id:'V6',note:'',evidence:''}]
  };
  storage.set(planKey, JSON.stringify({...prior, visual: pendingVis}));
  setItemHook = (k, v) => {
    if (k===visKey) throw new Error('QuotaExceededError');
    return storage.set(k, v);
  };
  let migTab;
  try {
    migTab = createTab();
    assert.equal(migTab.run('hasUnmigratedVisual'), true);
    assert.equal(storage.has(visKey), false);
  } finally {
    setItemHook = (k, v) => storage.set(k, v);
  }
  storage.set(visKey, JSON.stringify(concurrentVis));
  migTab.set('T01-note', '同時書込後の編集');
  assert.equal(migTab.run('hasUnmigratedVisual'), false);
  assert.notEqual(migTab.run('conflictVisual'), undefined);
  assert.equal(JSON.parse(storage.get(visKey)).studies[0].note, '別タブメモ');
  assert.equal(JSON.parse(storage.get(planKey)).visual.studies[0].note, '未移行側メモ');
  // Regression 7 (#115 / #116): hasUnmigratedVisual && visualBlocked never writes visualKey or strips key.visual.
  storage.clear();
  const badPending = {
    ...copy.visual,
    version: 'signal-visual-incompatible',
    studies: [{id:'V5',note:'破損未移行メモ',evidence:''},{id:'V6',note:'',evidence:''}]
  };
  storage.set(planKey, JSON.stringify({...prior, visual: badPending}));
  setItemHook = (k, v) => {
    if (k===visKey) throw new Error('QuotaExceededError');
    return storage.set(k, v);
  };
  let blockedMigTab;
  try {
    blockedMigTab = createTab();
    assert.equal(blockedMigTab.run('hasUnmigratedVisual'), true);
    assert.equal(blockedMigTab.run('visualBlocked'), true);
    assert.equal(storage.has(visKey), false);
  } finally {
    setItemHook = (k, v) => storage.set(k, v);
  }
  blockedMigTab.set('T01-note', '計画編集');
  blockedMigTab.set('V5-note', '画面編集');
  assert.equal(storage.has(visKey), false);
  assert.equal(JSON.parse(storage.get(planKey)).visual.studies[0].note, '破損未移行メモ');
  assert.equal(blockedMigTab.run('hasUnmigratedVisual'), true);
  assert.equal(blockedMigTab.run('visualBlocked'), true);
  // Regression 8 (V5-R1-A1/F6b): hasUnmigratedVisual + concurrent visualKey + V6 edit preserves both sides and downloads both valid JSONs.
  storage.clear();
  const r8Pending = {
    ...copy.visual,
    studies: [{id:'V5',note:'未移行側メモ',evidence:''},{id:'V6',note:'',evidence:''}]
  };
  const r8Other = {
    ...copy.visual,
    studies: [{id:'V5',note:'別タブメモ',evidence:''},{id:'V6',note:'',evidence:''}]
  };
  storage.set(planKey, JSON.stringify({...prior, visual: r8Pending}));
  setItemHook = (k, v) => {
    if (k===visKey) throw new Error('QuotaExceededError');
    return storage.set(k, v);
  };
  let r8Tab;
  try {
    r8Tab = createTab();
    assert.equal(r8Tab.run('hasUnmigratedVisual'), true);
  } finally {
    setItemHook = (k, v) => storage.set(k, v);
  }
  storage.set(visKey, JSON.stringify(r8Other));
  r8Tab.set('V6-note', 'タブAのV6編集');
  assert.equal(JSON.parse(storage.get(visKey)).studies[0].note, '別タブメモ');
  assert.equal(JSON.parse(storage.get(planKey)).visual.studies[0].note, '未移行側メモ');
  assert.equal(JSON.parse(storage.get(planKey)).visual.studies[1].note, 'タブAのV6編集');
  assert.equal(r8Tab.element('conflict-save').hidden, false);
  r8Tab.element('save').onclick();
  r8Tab.element('conflict-save').onclick();
  assert.equal(r8Tab.downloads.length, 2);
  const r8Main = JSON.parse(r8Tab.downloads[0].text);
  const r8Alt = JSON.parse(r8Tab.downloads[1].text);
  assert.equal(r8Tab.downloads[1].name, 'Signal_Tracker_conflict.json');
  assert.equal(r8Main.visual.studies[0].note, '未移行側メモ');
  assert.equal(r8Main.visual.studies[1].note, 'タブAのV6編集');
  assert.equal(r8Alt.visual.studies[0].note, '別タブメモ');
  r8Tab.run('validate('+JSON.stringify(r8Main)+')');
  r8Tab.run('validate('+JSON.stringify(r8Alt)+')');
  // Regression 9 (V5-R1-F6a): quota-blocked V5 edit persists in planKey.visual and migrates when quota recovers.
  storage.clear();
  storage.set(planKey, JSON.stringify({...prior, visual: r8Pending}));
  setItemHook = (k, v) => {
    if (k===visKey) throw new Error('QuotaExceededError');
    return storage.set(k, v);
  };
  let r9Tab;
  try {
    r9Tab = createTab();
    assert.equal(r9Tab.run('hasUnmigratedVisual'), true);
    r9Tab.set('V5-note', '制限中V5更新');
    assert.equal(storage.has(visKey), false);
    assert.equal(JSON.parse(storage.get(planKey)).visual.studies[0].note, '制限中V5更新');
  } finally {
    setItemHook = (k, v) => storage.set(k, v);
  }
  r9Tab.set('T01-note', '制限解除後T01');
  assert.equal(r9Tab.run('hasUnmigratedVisual'), false);
  assert.equal(JSON.parse(storage.get(visKey)).studies[0].note, '制限中V5更新');
  assert(!('visual' in JSON.parse(storage.get(planKey))));
  assert.equal(JSON.parse(storage.get(planKey)).tasks[0].note, '制限解除後T01');
  // Regression 10 (V5-R1-F5): conflictTab #conflict-save downloads key.visual side and re-import resolves conflict.
  storage.clear();
  storage.set(visKey, JSON.stringify(oldVis));
  storage.set(planKey, JSON.stringify({...prior, visual: newVis}));
  const r10Tab = createTab();
  assert.equal(r10Tab.element('conflict-save').hidden, false);
  r10Tab.element('conflict-save').onclick();
  assert.equal(r10Tab.downloads.length, 1);
  assert.equal(r10Tab.downloads[0].name, 'Signal_Tracker_conflict.json');
  const r10Alt = JSON.parse(r10Tab.downloads[0].text);
  assert.equal(r10Alt.visual.studies[0].note, '新メモ');
  await r10Tab.importJSON(r10Alt);
  assert.equal(r10Tab.run('conflictVisual'), undefined);
  assert.equal(r10Tab.element('conflict-save').hidden, true);
  assert.equal(JSON.parse(storage.get(visKey)).studies[0].note, '新メモ');
  assert(!('visual' in JSON.parse(storage.get(planKey))));
  // The first visual release had five tasks per study, with V6-01 immediately after V5-05.
  const oldVisual = {
    version:'signal-visual-71dba469c8636f',
    tasks:['V5-01','V5-02','V5-03','V5-04','V5-05','V6-01','V6-02','V6-03','V6-04','V6-05']
      .map(id=>({id,done:!['V6-02','V6-04'].includes(id)})),
    studies:['V5','V6'].map(id=>({id,note:id+'の結果',evidence:id+'.json'}))
  };
  const expectedVisual = {
    version:copy.visual.version,
    tasks:[...oldVisual.tasks.slice(0,5),
           ...['V5-06','V5-07','V5-08','V5-09','V5-10'].map(id=>({id,done:false})),
           ...oldVisual.tasks.slice(5)],
    studies:oldVisual.studies
  };
  assert.notEqual(expectedVisual.version,oldVisual.version);
  for (const mode of ['visualKey','legacyKey','json']) {
    storage.clear();
    if (mode==='visualKey') {
      storage.set(planKey, JSON.stringify(prior));
      storage.set(visKey, JSON.stringify(oldVisual));
    } else if (mode==='legacyKey') {
      storage.set(planKey, JSON.stringify({...prior,visual:oldVisual}));
    }
    run('state=blank(); restore(); fill()');
    if (mode==='json') {
      set('V5-10-done',true);
      await importJSON({...prior,visual:oldVisual});
      assert(question.includes('V5-06～10は未完了になります'));
    }
    assert.equal(run('visualBlocked'),false,mode);
    assert.deepEqual(state(),{...prior,visual:expectedVisual},mode);
    assert.equal(element('V5-count').textContent,'完了 5 / 10');
    assert.equal(element('V6-count').textContent,'完了 3 / 5');
    for (const t of expectedVisual.tasks) assert.equal(element(t.id+'-done').checked,t.done,t.id);
    set('V5-06-done',true);
    assert.equal(JSON.parse(storage.get(visKey)).version,expectedVisual.version);
    run('state=blank(); restore(); fill()');
    assert.equal(element('V5-count').textContent,'完了 6 / 10');
    assert.equal(element('V6-count').textContent,'完了 3 / 5');
    assert.equal(element('V5-06-done').checked,true);
    assert.deepEqual(state().visual.studies,oldVisual.studies);
  }
  // Do not infer the version from the number of tasks or silently drop malformed records.
  for (const corrupt of [
    v=>{v.version='signal-visual-unknown'},
    v=>{v.tasks.pop()},
    v=>{v.tasks[5].id='V5-06'},
    v=>{v.tasks.reverse()},
    v=>{v.tasks[2].done=1},
    v=>{v.studies[1].note=null},
    v=>{v.studies[0].evidence='X'.repeat(5001)}
  ]) {
    const bad = structuredClone(oldVisual);
    corrupt(bad);
    storage.clear();
    storage.set(planKey,JSON.stringify(prior));
    storage.set(visKey,JSON.stringify(bad));
    run('state=blank(); restore(); fill()');
    assert.equal(run('visualBlocked'),true);
    set('V5-06-done',true);
    assert.deepEqual(JSON.parse(storage.get(visKey)),bad);
    await importJSON(copy);
    await importJSON({...prior,visual:bad});
    assert.match(element('feedback').textContent,/JSONを読み込めません/);
    assert.deepEqual(state(),copy);
    assert.deepEqual(JSON.parse(storage.get(visKey)),copy.visual);
  }
  console.log('OK: '+ids.length+' stages, '+total+' tasks, '+primary.length+' primary studies, manual verdicts, filters, persistence, CSV, JSON validation, legacy v1/v2 archives, v3 import and V5/V6 migration (10 + 5 tasks).');
})().catch(error=>{console.error(error);process.exitCode=1;});
