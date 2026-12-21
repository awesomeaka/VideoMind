"""CPU checks for video question answering."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from PIL import Image

from videomind.pipelines import qa


class QATests(TestCase):
    def setUp(self):
        self.rows = [dict(start=i, end=i+10, caption=str(i)) for i in (0, 10, 20)]

    def test_query_plan_independent_events(self):
        engine = Mock()
        engine.generate.return_value = '["看电脑","打球","打球"]'
        self.assertEqual(qa.plan(engine,"先后？"), ["看电脑","打球","先后？"])
        engine.generate.return_value = "not JSON"
        self.assertEqual(qa.plan(engine,"原始问题"), ["原始问题"])

    def test_fusion_keeps_distinct_events_in_order(self):
        scores = [[.1,.3,.8],[.8,.3,.1]]
        hits = qa.fuse(self.rows,[2,12,22],scores,scores,2)
        self.assertEqual([(h["id"],h["keyframe"]) for h in hits],[(1,2),(2,22)])

    def test_caption_changes_ranking(self):
        hits = qa.fuse(self.rows,[0,11,22],[[.9,.8,.4]],[[.1,.9,.2]],1)
        self.assertEqual(hits[0]["start"],10)

    def test_citations(self):
        hits = [{"id":1},{"id":2}]
        good = '{"answer":"打篮球。","evidence":[2,2,1]}'
        self.assertEqual(qa.parse_answer(good,hits), ("打篮球。",hits))
        for value in ("broken", '{"answer":"x","evidence":[3]}',
                      '{"answer":"x","evidence":[]}', '{"answer":"x","evidence":[false]}'):
            self.assertEqual(qa.parse_answer(value,hits), (qa.UNKNOWN,[]))

    def test_tail_and_frame_sheet(self):
        frame = Mock()
        frame.to_image.return_value = Image.new("RGB",(80,64))
        row = dict(start=20,end=20.04,keyframe=20)
        with patch("videomind.pipelines.qa.frames",return_value=iter([(20,frame,.04)])):
            sampled = qa.sample_evidence("x",row)
        self.assertEqual([t for t,_ in sampled],[20]*4)
        with TemporaryDirectory() as folder:
            dest=Path(folder)/"frames.jpg"
            qa.save_sheet(sampled,dest)
            with Image.open(dest) as image:
                self.assertEqual(image.width,4*240)

    def test_changed_source(self):
        with TemporaryDirectory() as folder:
            root=Path(folder)
            video=root/"test.mp4"
            video.write_bytes(b"first")
            (root/"one").mkdir()
            d=dict(source=qa.caption.source_info(video), model=str(qa.caption.MODEL),
                   prompt=qa.caption.PROMPT, fps=2, segment_seconds=10, segments=self.rows)
            file=root/"one/captions.json"
            file.write_text(json.dumps(d))
            self.assertEqual(qa.cached_timeline(video,root),(self.rows,file))
            video.write_bytes(b"replaced")
            self.assertEqual(qa.cached_timeline(video,root),(None,None))
