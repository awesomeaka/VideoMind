"""CPU-only checks for frame sampling, timestamp encoding and subtitle export."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from PIL import Image

from videomind.pipelines.caption import clips, timestamp, video_inputs, write_results


class FakeFrame:
    def to_image(self):
        return Image.new("RGB", (80, 64))


class TestCaptions(TestCase):
    def test_segment_boundary_and_short_tail(self):
        raw = [(t, FakeFrame(), 0.04) for t in (0, .04, .52, 9.96, 10, 10.04)]
        with patch("videomind.pipelines.caption.frames", return_value=iter(raw)):
            first, last = list(clips("video", 10, 2))
        self.assertEqual([t for t, _ in first[2]], [0, .52, 9.96])
        self.assertEqual(first[1], last[0])
        self.assertAlmostEqual(last[1], 10.08)
        self.assertEqual(len(last[2]), 1)
        inputs = video_inputs(last[2], last[0], last[1])
        self.assertEqual(inputs["videos"][0].shape, (2, 64, 80, 3))
        self.assertEqual(inputs["video_metadata"][0]["frames_indices"], [0, 0])
        self.assertFalse(inputs["do_sample_frames"])

    def test_empty_video(self):
        with patch("videomind.pipelines.caption.frames", return_value=iter([])), self.assertRaises(ValueError):
            list(clips("empty", 10, 2))

    def test_timestamp(self):
        self.assertEqual(timestamp(3599.9999), "01:00:00,000")
        self.assertEqual(timestamp(61.125), "00:01:01,125")

    def test_write(self):
        data = dict(segments=[dict(start=0, end=1.5, caption="有人进门。")])
        with TemporaryDirectory() as root:
            out = Path(root)/"result"
            write_results(out, data)
            self.assertEqual(json.loads((out/"captions.json").read_text()), data)
            self.assertEqual((out/"captions.srt").read_text(),
                             "1\n00:00:00,000 --> 00:00:01,500\n有人进门。\n\n")
            with self.assertRaises(FileExistsError):
                write_results(out, data)
