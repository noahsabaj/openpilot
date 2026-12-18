"""Perception checks use generated data only."""

import numpy as np
import pytest
from .av2_score import match, project_box, summary, CORNERS
from .detector import decode, grid, input_image
from .test_surround import fixture
from .rig import View


def test_matching_one_to_one():
  candidates = {2: [0.0, 0.0, 10.0, 10.0], 3: [1.0, 1.0, 11.0, 11.0]}
  observations = [[1.0, 1.0, 11.0, 11.0]]
  assert match(candidates, observations, 0.30) == {3: (0, 1.0)}
  assert match(candidates, [[30.0, 60.0, 40.0, 70.0]], 0.30) == {}
  assert match(candidates, [], 0.30) == {}
  assert match({}, observations, 0.30) == {}
  with pytest.raises(ValueError):
    match(candidates, observations, 1.5)


def test_projection_excludes_objects_behind_camera():
  rear = fixture(View.REAR, 180)
  dims = np.array([1.0, 2.0, 3.0])
  obj = np.vstack((CORNERS * dims, [0.0, 0.0, 0.0]))
  expected = project_box(rear, obj + [-3.0, 0.0, 1.3])
  assert expected is not None and expected[1] < 24 < expected[3]
  assert project_box(rear, obj + [3.0, 0.0, 1.3]) is None
  assert project_box(rear, obj + [-150.0, 0.0, 1.3]) is None


def test_deduplication_between_cameras():
  items = [
    {'id': 1, 'tag': 'vehicle', 'matched': ['FRONT', 'FRONT_RIGHT'], 'strict': ['FRONT'], 'projected': ['FRONT', 'FRONT_RIGHT']},
    {'id': 1, 'tag': 'vehicle', 'matched': ['REAR_RIGHT'], 'strict': [], 'projected': ['REAR_RIGHT']},
  ]
  score = summary(items)
  assert score['n'] == 2 and score['layouts']['all_seven']['matched'] == 2
  assert score['layouts']['center']['matched'] == score['layouts']['forward_three']['matched'] == 1
  assert score['layouts']['all_seven']['distinct_matched_tracks'] == 1
  assert score['extra_by_camera']['REAR_RIGHT'] == 1


def test_detector_math():
  blank = np.zeros((320, 640, 3), np.uint8)
  data, ratio = input_image(blank)
  assert ratio == 1 and data.shape == (1, 3, 640, 640)
  assert data[0, 0, 0, 0] == 0 and data[0, 0, -1, -1] == 114
  assert grid().shape == (8400, 3)
  y = np.zeros((1, 8400, 85), np.float32)
  assert not decode(y, ratio, 640, 320)
  y[0, 0, :5] = [20.0, 20.0, 0.0, 0.0, 0.8]
  y[0, 0, 7] = 0.75
  assert decode(y, ratio, 640, 320) == [{'label': 'car', 'confidence': 0.6, 'box': [156.0, 156.0, 164.0, 164.0]}]
  with pytest.raises(ValueError):
    decode(y[:, 0], ratio, 640, 320)


def test_recording_level_dedup():
  from .ring_study import combine

  boxes = [{'id': 1, 'tag': 'vehicle', 'matched': ['REAR_LEFT'], 'strict': [], 'projected': ['REAR_LEFT']}]
  x = {'sweeps': 1, 'max_sweep_offset_ms': 0.25, 'tracks': 1, 'items': boxes, 'summary': {'all': summary(boxes)}}
  result = combine({'A': x, 'B': x})
  assert result['tracks'] == 2
  assert result['summary']['all']['n'] == 2
  assert result['increments']['rear_pair']['gain_pp'] == 100
  assert result['increments']['side_pair']['gain_pp'] == 0
