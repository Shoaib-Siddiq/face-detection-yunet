import unittest
from pathlib import Path

from src.benchmark import benchmark_video
from src.detectors import DetectedFace


class OneFacePerFrame:
    """Keep the frame count independent of model and codec differences."""

    name = "single face"

    def detect(self, frame):
        return [DetectedFace(0, 0, 10, 10, 0.9)]


class BenchmarkTests(unittest.TestCase):
    def test_one_frame_limit_includes_the_detection_on_that_frame(self):
        video = Path(__file__).resolve().parents[1] / "assets" / "face-walking.mp4"
        result = benchmark_video(OneFacePerFrame(), video, max_frames=1)
        self.assertEqual(result["frames_with_detection"], "1/1")

    def test_negative_limit_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "max_frames"):
            benchmark_video(OneFacePerFrame(), Path("assets/face-walking.mp4"), max_frames=-1)
