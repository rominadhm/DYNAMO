"""Source-only release checks; no scientific inputs, fitting, or third-party imports."""
import ast
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]

class ReleaseStaticTests(unittest.TestCase):
    def test_python_and_notebook_sources_compile(self):
        for path in ROOT.rglob('*.py'):
            if '.venv' not in path.parts:
                compile(path.read_bytes(), str(path), 'exec')
        for path in ROOT.rglob('*.ipynb'):
            for cell in json.loads(path.read_bytes())['cells']:
                if cell['cell_type'] == 'code':
                    self.assertFalse(cell.get('outputs'))
                    self.assertIsNone(cell.get('execution_count'))
                    compile(''.join(cell['source']), str(path), 'exec')

    def test_no_retired_imports(self):
        for path in ROOT.rglob('*.py'):
            for node in ast.walk(ast.parse(path.read_bytes())):
                if isinstance(node, ast.ImportFrom):
                    self.assertFalse((node.module or '').startswith(('experiments.frozen_routing', 'experiments.paired_mode_inference', 'experiments.direction_control')))
        self.assertTrue((ROOT/'ablations/component_a_series/frozen_core.py').is_file())

    def test_protocol_checksums(self):
        import hashlib
        folder=ROOT/'src/dynamo/protocol'
        checks=json.loads((folder/'sha256.json').read_bytes())
        for name, expected in checks.items():
            self.assertEqual(hashlib.sha256((folder/name).read_bytes()).hexdigest(), expected)

if __name__ == '__main__':
    unittest.main()
