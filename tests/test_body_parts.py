from pathlib import Path
import unittest

from streamlit.testing.v1 import AppTest
from ultralytics.utils import ASSETS

from body_parts import MODELS, detect_parts
from app import read_photo
from search import requested_labels

ROOT = Path(__file__).resolve().parents[1]


class BodyPartTest(unittest.TestCase):
    def test_mixed_request(self):
        labels = ["person", "handbag", *MODELS]
        self.assertEqual(requested_labels("Find faces, hands and people", labels),
                         ["face", "hand", "person"])
        self.assertEqual(requested_labels("handbags", labels), ["handbag"])

    def test_part_results_stay_with_their_photo(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
        if app.radio:
            app.radio[0].set_value("Text").run()
        app.session_state["detections"] = (["person"], [])
        app.session_state["body_parts"] = {
            "hand": [("hand", None, (10, 10, 100, 100))],
            "face": [("face", 0.9, (110, 110, 180, 180))],
        }
        app.text_input[0].set_value("Show me the faces and hands").run()
        self.assertFalse(app.exception)
        self.assertIn("face × 1 · hand × 1", app.success[0].value)
        app.button[0].click().run()
        self.assertNotIn("body_parts", app.session_state)

    @unittest.skipUnless(all((Path("models") / Path(path).name).exists()
                             for path, _ in MODELS.values()), "Requires cached MediaPipe models")
    def test_soccer_photo(self):
        image = read_photo(ASSETS / "zidane.jpg")
        self.assertEqual(len(detect_parts("face", image)), 2)
        hands = detect_parts("hand", image)
        self.assertEqual(len(hands), 1)
        _, score, (x1, y1, x2, y2) = hands[0]
        self.assertIsNone(score)
        self.assertTrue(x1 < 1030 < x2 and y1 < 450 < y2)
