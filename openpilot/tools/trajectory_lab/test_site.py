"""The local viewer's server and the rules its scripts repeat or derive."""

import http.client
import http.server
import importlib.util
import json
from pathlib import Path
import re
import shutil
import subprocess
import threading
import numpy as np
import pytest
from .challenge import signal_tests
from .events import Actors

SITE = Path(__file__).with_name('site')


@pytest.fixture
def fetch(tmp_path):
  spec = importlib.util.spec_from_file_location('site_launch', SITE / 'launch.py')
  launch = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(launch)
  launch.ROOT = tmp_path.resolve() / 'www'
  (launch.ROOT / 'results').mkdir(parents=True)
  (launch.ROOT / 'results/data.json').write_bytes(b'0123456789')
  (launch.ROOT / 'secret.json').write_text('unlisted')
  (tmp_path / 'outside.json').write_text('outside')
  with http.server.ThreadingHTTPServer(('127.0.0.1', 0), launch.Handler) as httpd:
    threading.Thread(target=httpd.serve_forever, daemon=True).start()

    def get(path, **headers):
      connection = http.client.HTTPConnection('127.0.0.1', httpd.server_port, timeout=5)
      connection.request('GET', path, headers=headers)
      reply = connection.getresponse()
      result = reply.status, reply.read(), reply.getheader('Content-Range')
      connection.close()
      return result

    yield get
    httpd.shutdown()


def test_server_ranges(fetch):
  assert fetch('/results/data.json') == (200, b'0123456789', None)
  assert fetch('/results/data.json', Range='bytes=2-4') == (206, b'234', 'bytes 2-4/10')
  assert fetch('/results/data.json', Range='bytes=7-') == (206, b'789', 'bytes 7-9/10')
  assert fetch('/results/data.json', Range='bytes=-3') == (206, b'789', 'bytes 7-9/10')
  assert fetch('/results/data.json', Range='bytes=10-12') == (416, b'', 'bytes */10')


def test_server_refuses_other_paths_and_hosts(fetch):
  for path in ('/secret.json', '/results/../secret.json', '/results/%2e%2e/%2e%2e/outside.json', '/results/none.json', '/results/%00', '/%00'):
    assert fetch(path)[0] == 404, path
  assert fetch('/results/data.json', Host='example.com')[0] == 403


def run_js(script, names, expression, data):
  """Evaluate `expression` over `data` with only the named top-level declarations of a site script."""
  if shutil.which('node') is None:
    pytest.skip('node is not installed')
  source = (SITE / script).read_text()
  parts = []
  for name in names:
    found = re.search(rf'^(?:function {name}\(.*?^\}}|const {name}\b.*?;)$', source, re.M | re.S)
    assert found, name
    parts.append(found[0])
  code = '\n'.join([*parts, 'const data=JSON.parse(require("fs").readFileSync(0,"utf8"));', f'console.log(JSON.stringify({expression}));'])
  return json.loads(subprocess.run(['node', '-e', code], input=json.dumps(data), capture_output=True, text=True, check=True).stdout)


def test_browser_overlap_rule_matches_python():
  rng = np.random.default_rng(5)
  cases, expected = [], []
  for _ in range(400):
    n = int(rng.integers(1, 6))
    path = np.cumsum(rng.normal([rng.uniform(0, 7), 0], [1.5, 0.8], (5, 2)), axis=0)
    t = np.sort(rng.uniform(0.01, 5, n))
    # Close to the path, so that both outcomes and all four axes are exercised.
    near = np.column_stack([np.interp(t, np.arange(6), np.r_[0, c]) for c in path.T]) + rng.normal(0, 5, (n, 2))
    yaw, sizes = rng.uniform(-np.pi, np.pi, n), rng.uniform([0.5, 0.5], [12, 3], (n, 2))
    truth = np.cumsum(rng.normal([3, 0], 1, (5, 2)), axis=0)
    score = signal_tests(path, truth, Actors(t, near, yaw, sizes, np.repeat('BUS', n), np.repeat('a', n)))
    expected.append([score['clear'], score['progress']])
    cases.append({'path': path.tolist(), 'truth': truth.tolist(), 'actors': np.column_stack([t, near, yaw, sizes]).tolist()})
  assert 100 < sum(clear for clear, _ in expected) < 300 and 50 < sum(progress for _, progress in expected) < 350
  expression = 'data.map(c=>[noOverlap(c.path,c.actors),progress(c.path,c.truth)])'
  assert run_js('lab.js', ['clamp', 'dist', 'progress', 'noOverlap'], expression, cases) == expected


def test_ground_view_reports_only_what_it_draws():
  bev = {
    'tracks': [{'id': 1, 'x': 4.0, 'y': 0.0}, {'id': 2, 'x': 12.5, 'y': 1.0}, {'id': 3, 'x': -3.0, 'y': -12.0}],
    'alerts': [{'kind': 'front_conflict', 'id': 9}, {'kind': 'front_conflict', 'id': 1}, {'kind': 'rear_approach', 'id': 8},
               {'kind': 'blind_spot_left', 'id': 2}],
  }
  view = run_js('surround.js', ['inGroundView'], 'inGroundView(data)', bev)
  assert [t['id'] for t in view['shown']] == [1, 3]
  assert view['alerts'] == ['Front corridor', 'Rear approach (beyond view)', 'Blind spot L (beyond view)']


def test_study_text_follows_the_data():
  def group(counts):
    return {name: {'clear_and_progress': k, 'n': 12} for name, k in counts.items()}

  def variants(base, alone, center, three, seven):
    return {base: alone, **{f'{base} + BEV Yield ({k})': v for k, v in [('center', center), ('forward_three', three), ('all_seven', seven)]}}

  names = ['fmt', 'GOVERNOR_BASES', 'yielding', 'governorText', 'conflictText']
  control = group(variants('Scarab', 8, 8, 8, 8) | variants('Springbok', 8, 8, 8, 8))
  groups = {'conflict': group(variants('Scarab', 9, 9, 9, 9) | variants('Springbok', 10, 10, 11, 11)), 'control': control}
  text = run_js('lab.js', names, 'governorText(data)', groups)
  assert 'Scarab passes 9/12 alone, 9 with the front camera, 9 with three forward cameras and 9 with all seven.' in text
  assert 'Springbok passes 10/12 alone, 10 with the front camera, 11 with' in text
  assert 'same pass counts' not in text
  groups['conflict'] = control
  assert 'same pass counts' in run_js('lab.js', names, 'governorText(data)', groups)

  pooled = {'forward_three': {'matched_observations': 702}, 'all_seven': {'matched_observations': 1464, 'gt_observations': 3185}}
  cases = [{'case': 'E59', 'first_fwd3': None, 'first_all7': -2}, {'case': 'E01', 'first_fwd3': -1, 'first_all7': -2}]
  text = run_js('lab.js', names, 'conflictText(data)', {'pooled': pooled, 'cases': cases})
  assert '+23.9 percentage points' in text and 'E59 (2.0 s before the decision).' in text and 'E01' not in text
  assert 'no conflicting actor' in run_js('lab.js', names, 'conflictText(data)', {'pooled': pooled, 'cases': cases[1:]})
  assert run_js('lab.js', ['boundStatus'], 'data.map(x=>boundStatus(x,3400))', [3779, 3400]) == ['EXCEEDS STATIC', 'WITHIN BOUND']
