import json

import numpy as np
import pytest

from kairo.gestures import GestureMemory, by_rules, features
from kairo.hands import HAND_SIZE, anchors, box_from
from kairo.pipeline import Pipeline
from kairo.server import command
from kairo.shape import ShapeReader

OUT = {"fist": "0000", "open": "1111", "point": "1000", "peace": "1100", "horns": "1001", "shaka": "0001"}


def hand(pose, turn=0.0, noise=0.0, size=100, at=(300, 300), seed=0):
    """A simple model hand with the given fingers out."""
    thumb = pose in ("open", "shaka")
    p = [(0, 0.55), (-0.28, 0.32), (-0.46, 0.06)] + ([(-0.68, -0.16), (-0.92, -0.36)] if thumb else [(-0.36, -0.14), (-0.06, -0.16)])
    for i, (x, long) in enumerate(zip((-0.33, -0.11, 0.11, 0.32), (0.95, 1.06, 0.98, 0.78))):
        y = -0.42 + abs(i - 1) * 0.05
        lean = (i - 1.4) * 0.16
        p.append((x, y))
        p += [(x + lean * u, y - long * u) for u in (0.45, 0.75, 1)] if OUT[pose][i] == "1" else [(x, y - 0.22), (x, y - 0.05), (x, y + 0.16)]
    p = np.array(p, np.float32) + np.random.default_rng(seed).normal(0, noise, (21, 2)).astype(np.float32)
    c, s = np.cos(turn), np.sin(turn)
    return p @ np.array([[c, s], [-s, c]], np.float32) * size + at


@pytest.mark.parametrize("pose", OUT)
@pytest.mark.parametrize("turn", [-1.0, 0.0, 1.0])
def test_rules_read_every_pose_at_any_turn(pose, turn):
    assert by_rules(hand(pose, turn, 0.02)).name == pose


def test_features_ignore_place_size_and_turn():
    a, b = features(hand("peace"), True), features(hand("peace", 0.8, size=220, at=(900, 80)), True)
    assert np.allclose(a, b, atol=1e-3)


def test_left_and_right_hands_match():
    right = hand("horns")
    left = right * (-1, 1) + (600, 0)
    assert np.allclose(features(right, True), features(left.astype(np.float32), False), atol=1e-3)


def test_learns_saves_rejects_and_forgets(tmp_path):
    memory = GestureMemory(tmp_path / "g.npz")
    for pose in ("peace", "horns"):
        for take in range(2):
            memory.add(pose, np.stack([features(hand(pose, 0.1 * take, 0.02, seed=i + 50 * take), True) for i in range(20)]))
    again = GestureMemory(tmp_path / "g.npz")
    assert again.decide(features(hand("horns", 0.5, 0.02, seed=999), True)).name == "horns"
    assert again.decide(features(hand("open"), True)).name == ""
    result = again.test()
    assert result["total"] == 80 and result["right"] == 80
    again.forget("peace")
    assert list(GestureMemory(tmp_path / "g.npz").takes) == ["horns"]


def test_one_take_is_not_enough_to_test(tmp_path):
    memory = GestureMemory(tmp_path / "g.npz")
    memory.add("peace", np.stack([features(hand("peace"), True)] * 5))
    assert memory.test() is None


def test_outline_counts_fingers():
    import cv2

    for pose, want in (("open", 5), ("peace", 2), ("fist", 0)):
        p = hand(pose, size=130, at=(320, 300))
        frame = np.full((560, 640, 3), (90, 80, 60), np.uint8)
        skin = (120, 150, 205)
        cv2.fillPoly(frame, [p[[0, 1, 5, 9, 13, 17]].astype(np.int32)], skin)
        for chain in ([0, 1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16], [17, 18, 19, 20], [5, 9, 13, 17, 0, 5]):
            cv2.polylines(frame, [p[chain].astype(np.int32)], False, skin, 30, cv2.LINE_AA)
        reader = ShapeReader()
        reader.learn_colour(frame, p)
        found = reader.read(frame, p)
        assert found and found.fingers == want, (pose, found and found.fingers)


def test_anchor_count_matches_the_network():
    assert anchors().shape == (2016, 2)


def test_box_turns_with_the_hand():
    p = hand("open", 0.7)
    _, _, angle = box_from(p, p[0], p[9], 2, 0.1)
    assert abs(angle - 0.7) < 0.2 or abs(angle + 0.7) < 0.2


def test_empty_frame_is_quiet(tmp_path):
    eyes = Pipeline(tmp_path / "g.npz")
    reply = eyes(np.zeros((270, 480, 3), np.uint8))
    assert reply["hands"] == []
    json.dumps(reply)


def test_commands_survive_bad_input(tmp_path):
    eyes = Pipeline(tmp_path / "g.npz")
    assert command(eyes, {"do": "teach", "name": "../../<b>Wave!"})["teaching"]["name"] == "bwave"
    command(eyes, {"do": "layers", "on": ["motion", "nonsense"]})
    assert eyes.layers == {"motion"}
    assert isinstance(command(eyes, {"do": "test"})["test"], str)
