import unittest
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app.py"


class PhotoTest(unittest.TestCase):
    def test_fresh_clone(self):
        with TemporaryDirectory() as directory, chdir(directory):
            app = AppTest.from_file(str(APP), default_timeout=60).run()
            self.assertFalse(app.exception)
            self.assertTrue(app.info)
            first = app.session_state["photo"]
            app.run()
            self.assertEqual(first, app.session_state["photo"])
            app.button[0].click().run()
            self.assertFalse(app.exception)
            self.assertNotEqual(first, app.session_state["photo"])

    def test_upload_and_search_without_speech_model(self):
        from ultralytics.utils import ASSETS

        with TemporaryDirectory() as directory, chdir(directory):
            app = AppTest.from_file(str(APP), default_timeout=60).run()
            app.file_uploader[0].set_value(("bad.jpg", b"broken", "image/jpeg")).run()
            self.assertTrue(app.error)
            data = (ASSETS / "bus.jpg").read_bytes()
            app.file_uploader[0].set_value(("test.jpg", data, "image/jpeg")).run()
            self.assertFalse(app.error)
            # Supply a fixed prediction to keep the test independent of model downloads.
            app.session_state["detections"] = (["bus"], [("bus", 0.9, (5, 5, 80, 80))])
            app.text_input[0].set_value("Find the buses").run()
            self.assertFalse(app.exception)
            self.assertIn("bus × 1", app.success[0].value)
            app.text_input[0].set_value("spaceship").run()
            self.assertTrue(app.warning)
            app.button[0].click().run()
            self.assertFalse(app.exception)
            self.assertFalse(app.text_input[0].value)
            self.assertNotIn("detections", app.session_state)
