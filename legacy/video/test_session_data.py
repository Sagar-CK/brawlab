import json
import tempfile
import unittest
from pathlib import Path
from session_data import load_session, transitions


class SessionTests(unittest.TestCase):
    def fixture(self, root):
        (root / "frames").mkdir()
        # Minimal JPEG marker fixtures validate the container checks, not visual decoding.
        for index in range(3):
            (root / f"frames/{index:06d}.jpg").write_bytes(b"\xff\xd8test\xff\xd9")
        (root / "manifest.json").write_text(json.dumps({"schema_version": 1,
            "source": "real_brawlhalla_macos", "recorded_keys": ["d", "space"]}))
        events = [{"kind": "key_state", "source": "polled_keyboard", "monotonic_s": 0.9, "keys": []}]
        for index, time in enumerate([1.0, 1.2, 1.55]):
            events.append({"kind": "frame", "index": index, "path": f"frames/{index:06d}.jpg",
                           "capture_request_s": time - 0.01, "capture_complete_s": time + 0.01})
        events.extend([{"kind": "key_state", "source": "polled_keyboard", "monotonic_s": 1.05, "keys": ["d"]},
                       {"kind": "key_state", "source": "polled_keyboard", "monotonic_s": 1.25, "keys": []}])
        (root / "events.jsonl").write_text("\n".join(json.dumps(e) for e in events))
        return events

    def test_transition_uses_actions_between_frames_with_variable_dt(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.fixture(root)
            _, frames, keys = load_session(root)
            rows = list(transitions(frames, keys))
            self.assertAlmostEqual(rows[0]["estimated_dt_s"], 0.2)
            self.assertAlmostEqual(rows[1]["estimated_dt_s"], 0.35)
            self.assertEqual([s["keys"] for s in rows[0]["keyboard_segments"]], [[], ["d"]])
            self.assertEqual([s["keys"] for s in rows[1]["keyboard_segments"]], [["d"], []])
            self.assertAlmostEqual(sum(s["duration_s"] for s in rows[1]["keyboard_segments"]), 0.35)
            self.assertIsNone(rows[0]["reward"])
            self.assertIsNone(rows[0]["opponent_action"])

    def test_frame_path_escape_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            events = self.fixture(root)
            events[1]["path"] = "../outside.jpg"
            (root / "events.jsonl").write_text("\n".join(json.dumps(e) for e in events))
            with self.assertRaisesRegex(ValueError, "escapes"):
                load_session(root)

    def test_unknown_initial_input_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            events = self.fixture(root)
            events = [e for e in events if e.get("monotonic_s") != 0.9]
            (root / "events.jsonl").write_text("\n".join(json.dumps(e) for e in events))
            with self.assertRaisesRegex(ValueError, "Initial keyboard"):
                load_session(root)


if __name__ == "__main__":
    unittest.main()
