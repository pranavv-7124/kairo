import json

import cv2
import numpy as np
import pytest

from kairo.gestures import GestureMemory, by_rules, features
from kairo.distance import distance
from kairo.fingers import FingerReader
from kairo.hands import anchors, box_from, brighten
from kairo.moves import NAMES, MoveNet, MoveReader, table
from kairo.pipeline import Pipeline
from kairo.server import command
from kairo.shape import ShapeReader
from kairo.steady import Steady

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


def smooth(u):
    return u * u * (3 - 2 * u)


def circle(sign):
    return lambda u: (300 + 70 * np.cos(2 * np.pi * 1.6 * u), 300 + sign * 70 * np.sin(2 * np.pi * 1.6 * u))


WAYS = {
    "swipe-left": (0.35, lambda u: (500 - 330 * smooth(u), 300)),
    "swipe-right": (0.35, lambda u: (170 + 330 * smooth(u), 300)),
    "swipe-up": (0.35, lambda u: (300, 460 - 300 * smooth(u))),
    "swipe-down": (0.35, lambda u: (300, 160 + 300 * smooth(u))),
    "clockwise": (1.4, circle(1)),
    "anticlockwise": (1.4, circle(-1)),
    "wave": (1.5, lambda u: (300 + 50 * np.sin(2 * np.pi * 3.5 * u), 300)),
}


def perform(way, seconds, fps, zoom=lambda u: 1.0, pose="open"):
    """Hold still, move, hold still, as a shaky camera would see it."""
    reader, net_fingers, said = MoveReader(MoveNet()), FingerReader(), []
    for i in range(int((seconds + 2) * fps)):
        u = float(np.clip((i / fps - 1.2) / seconds, 0, 1))
        p = hand(pose, 0.1, 0.02, 80 * zoom(u), way(u), seed=i)
        move = reader.add(i / fps, p, net_fingers(p[None])[0])
        if move:
            said.append(move.name)
    return said


@pytest.mark.parametrize("fps", [12, 20, 30])
@pytest.mark.parametrize("name", WAYS)
def test_moves_are_read_once_at_any_camera_speed(name, fps):
    seconds, way = WAYS[name]
    assert perform(way, seconds, fps) == [name]


@pytest.mark.parametrize("name,zoom", [("push", lambda u: 1 + 0.9 * smooth(u)), ("pull", lambda u: 1.9 - 0.9 * smooth(u))])
def test_push_and_pull(name, zoom):
    assert perform(lambda u: (300, 300), 0.45, 24, zoom) == [name]


@pytest.mark.parametrize("pose", OUT)
def test_resting_and_slow_hands_say_nothing(pose):
    assert perform(lambda u: (300, 300), 2, 24, pose=pose) == []
    assert perform(lambda u: (200 + 200 * smooth(u), 300), 2.2, 24, pose=pose) == []


def test_move_table_ignores_place_size_and_camera_speed():
    def look(fps, size, shift):
        t = np.arange(0, 2, 1 / fps)
        raw = np.zeros((len(t), 10))
        raw[:, 0], raw[:, 4] = shift + size * t * 2, np.log(size)
        return table(t, raw, 1.9)

    assert np.allclose(look(30, 50, 0), look(20, 120, 400), atol=0.02)


def test_a_new_hand_has_no_past():
    assert table(np.array([5.0, 5.05]), np.zeros((2, 10)), 5.05).sum() == 0


def test_steady_calms_a_resting_hand_but_keeps_up_with_a_fast_one():
    rng, calm, quick = np.random.default_rng(1), Steady(), Steady()
    still = [calm(i / 25, hand("open") + rng.normal(0, 1.5, (21, 2)).astype(np.float32), 100) for i in range(60)]
    assert np.std([p[8] for p in still[20:]], axis=0).max() < 0.8
    late = 0
    for i in range(40):
        true = hand("open", at=(100 + i * 24, 300))
        late = np.abs(quick(i / 25, true, 100) - true).max()
    assert late < 24  # less than one frame behind


def test_distance_doubles_when_the_hand_looks_half_as_big():
    near, far = distance(hand("open", size=120), 640), distance(hand("open", size=60), 640)
    assert abs(far / near - 2) < 0.01 and 15 < near < 80


def test_dark_pictures_are_lifted_and_bright_ones_left_alone():
    dark, bright = np.full((40, 40, 3), 25, np.uint8), np.full((40, 40, 3), 140, np.uint8)
    assert brighten(dark).mean() > 60 and brighten(bright) is bright


def test_page_carries_the_same_weights_as_python():
    import base64
    import re
    from pathlib import Path

    from kairo.moves import WEIGHTS

    page = (Path(__file__).parent.parent / "index.html").read_text("utf-8")
    brain = json.loads(re.search(r"KAIRO_BRAIN=(\{.*?\})</script>", page, re.S).group(1))
    with np.load(WEIGHTS) as w:
        for k in ("w1", "w5"):
            assert base64.b64decode(brain[k]["d"]) == w[k].tobytes()
    assert all(n in page for n in NAMES)


def test_a_trembling_hand_draws_no_circles():
    assert perform(lambda u: (300 + 6 * np.sin(60 * u), 300 + 5 * np.cos(54 * u)), 2, 25) == []


def test_a_hand_cut_off_by_the_edge_makes_no_move():
    reader = MoveReader(MoveNet())
    push = np.eye(len(NAMES), dtype=np.float32)[NAMES.index("push")]
    reader.cut = 1.0
    assert reader.decide(1.2, push) is None
    assert reader.decide(2.0, push).name == "push"


def test_closing_three_fingers_to_point_is_not_a_grab():
    grab = np.eye(len(NAMES), dtype=np.float32)[NAMES.index("grab")]
    reader = MoveReader(MoveNet())
    reader.out = np.array([0.95, 0.02, 0.02, 0.02])
    assert reader.decide(1.0, grab) is None
    reader.out = np.array([0.05, 0.02, 0.02, 0.02])
    assert reader.decide(1.1, grab).name == "grab"


def test_raw_and_compressed_pictures_are_both_read_and_bad_ones_refused():
    from kairo.server import picture

    bgr = np.random.default_rng(1).integers(0, 255, (6, 8, 3), np.uint8)
    rgba = np.dstack([bgr[..., ::-1], np.full((6, 8), 255, np.uint8)]).tobytes()
    head = b"KRAW" + (8).to_bytes(2, "big") + (6).to_bytes(2, "big")
    assert (picture(head + rgba) == bgr).all()
    assert picture(cv2.imencode(".png", bgr)[1].tobytes()).shape == (6, 8, 3)
    assert picture(head + rgba[:-1]) is None and picture(head) is None and picture(b"KRAW") is None and picture(b"") is None


def test_cores_keep_the_quickest_choice():
    from kairo.cores import Cores

    cores, cost = Cores(8), {1: 30, 2: 18, 3: 12, 4: 9, 6: 20, 8: 45}
    for _ in range(20 + len(cores.choices) * cores.TRY):
        cores.took(cost.get(cv2.getNumThreads(), 50))
    assert cores.best == 4 and cv2.getNumThreads() == 4


def test_outline_stays_off_a_face_of_the_same_colour():
    points = hand("open", size=90, at=(260, 260))
    frame = np.full((400, 500, 3), (90, 60, 40), np.uint8)
    skin = (120, 150, 205)
    cv2.circle(frame, (190, 150), 70, skin, -1)  # the face, touching the fingers
    for chain in ([0, 1, 2, 3, 4], [0, 5, 6, 7, 8], [0, 9, 10, 11, 12], [0, 13, 14, 15, 16], [0, 17, 18, 19, 20]):
        cv2.polylines(frame, [points[chain].astype(np.int32)], False, skin, 20)
    cv2.fillConvexPoly(frame, cv2.convexHull(points[[0, 1, 5, 9, 13, 17]].astype(np.int32)), skin)
    reader = ShapeReader()
    reader.learn_colour(frame, points)
    outline = reader.read(frame, points).outline
    nearest = np.linalg.norm(outline[:, None] - points[None], axis=2).min(1)
    assert nearest.max() < 0.75 * 90
