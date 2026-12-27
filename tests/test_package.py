"""Check the release using only Python's standard library."""
from pathlib import Path
import csv
import json
import re
import unittest
from statistics import mean
from importlib.util import spec_from_file_location, module_from_spec

ROOT = Path(__file__).resolve().parents[1]


class FileTests(unittest.TestCase):
    def test_plan(self):
        plan = (ROOT / 'docs/plan.md').read_text(encoding='utf-8')
        roadmap = json.loads((ROOT / 'protocol/roadmap.json').read_text(encoding='utf-8'))
        tasks = [x for g in roadmap['phases'] for x in g['tasks']]
        tracker = (ROOT / 'Signal_Tracker.html').read_text(encoding='utf-8')
        self.assertEqual(len(set(tasks)), len(tasks))
        self.assertEqual([g["id"] for g in roadmap["phases"]],
                         "G0 G1 H5 L5 H6 L6 G2 G3 G4 G5 G6".split())
        for g in roadmap['phases']:
            self.assertIn(g['rule'], plan)
            self.assertIn(g['rule'], tracker)
        for doc in list(ROOT.rglob('*.md')) + [ROOT/'protocol/roadmap.json', ROOT/'Signal_Tracker.html']:
            txt = doc.read_text(encoding='utf-8')
            self.assertNotRegex(txt, r'第?\d+\s*週|\bW\d{1,2}\b|\b\d{1,2}[wW]\b|20\d\d年\d+月')
            if doc.suffix == '.md':
                for url in re.findall(r'\]\(([^)]+)\)',txt):
                    if '://' not in url:
                        self.assertTrue((doc.parent / url).is_file(), url)

    def test_data(self):
        with (ROOT/'baseline/runs.csv').open(encoding='utf-8-sig') as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 25)
        for key, expected in [('raw',82.29), ('s8',81.29), ('match_s8',89.08), ('match_f8',97.08)]:
            self.assertEqual(round(100*mean(float(r[key]) for r in rows),2),expected)
        for f in ROOT.rglob('*.jsonl'):
            for row in f.read_text(encoding='utf-8').splitlines():
                self.assertIsInstance(json.loads(row),dict)

    def test_heatmap_template(self):
        spec = spec_from_file_location('llm_heatmap',ROOT/'local_llm/llm_heatmap.py')
        h = module_from_spec(spec)
        spec.loader.exec_module(h)
        output = h.report(['A', 'B'], 0, [1,2],[3,2],'test','fp32',['<x>','<y>'],
                          ['A','B'],[1,3],0.,1.,[[[1,1]],[[2,2]],[[None,1.]]])
        self.assertIn('&lt;x&gt;',output)
        self.assertIn('未測定',output)
        self.assertIn('置換後の S +1', output)


if __name__ == '__main__':
    unittest.main()
