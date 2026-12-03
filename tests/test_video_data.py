import importlib.util
import json
from pathlib import Path

import pytest
from PIL import Image

spec = importlib.util.spec_from_file_location("video_data", Path(__file__).parents[1]/"legacy/video/video_data.py")
video = importlib.util.module_from_spec(spec)
spec.loader.exec_module(video)


@pytest.fixture
def session(tmp_path):
    (tmp_path/"frames").mkdir()
    (tmp_path/"manifest.json").write_text(json.dumps({"schema_version":1,
        "source":"real_brawlhalla_macos_video", "input_source":"unobserved", "recorded_keys":[]}))
    (tmp_path/"summary.json").write_text(json.dumps({"ok":True,"reason":"duration_reached","frames":2}))
    rows=[]
    for i in range(2):
        Image.new("RGB", (8,8), (i*80,0,0)).save(tmp_path/f"frames/{i}.jpg")
        rows.append({"kind":"frame","index":i,"path":f"frames/{i}.jpg","width":8,"height":8,
                     "capture_request_s":10+i*.1,"capture_complete_s":10.02+i*.1})
    (tmp_path/"events.jsonl").write_text("\n".join(map(json.dumps,rows)))
    return tmp_path, rows


def test_unknown_actions_stay_unknown(session):
    root, _ = session
    _, rows = video.load_video(root)
    t = next(video.transitions(rows,"match"))
    assert t["actions"] == [None,None]
    assert t["reward"] is None and t["terminated"] is None
    assert not t["eligible_for_action_conditioned_training"]
    assert t["estimated_dt_s"] == pytest.approx(.1)


def test_rejects_frame_path_outside_session(session):
    root, rows = session
    rows[0]["path"] = "../outside.jpg"
    (root/"events.jsonl").write_text("\n".join(map(json.dumps,rows)))
    with pytest.raises(ValueError,match="escapes"):
        video.load_video(root)


def test_rejects_clock_reversal(session):
    root, rows = session
    rows[1]["capture_request_s"], rows[1]["capture_complete_s"] = 9,9.02
    (root/"events.jsonl").write_text("\n".join(map(json.dumps,rows)))
    with pytest.raises(ValueError,match="increase"):
        video.load_video(root)


def test_rejects_interrupted_recording(session):
    root, _ = session
    (root/"summary.json").write_text(json.dumps({"ok":True,"reason":"interrupted","frames":2}))
    with pytest.raises(ValueError,match="Incomplete"):
        video.load_video(root)
