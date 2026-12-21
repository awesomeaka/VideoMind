"""CPU-only regression checks for metric semantics and GPU isolation."""
import math
import unittest
from unittest.mock import patch

from videomind.evaluation.protocol import Query, evaluate, read_split, tiou
from videomind.evaluation.report import grid_bound
from videomind.core.device import gpu_uuid
from videomind.evaluation.worker import sample
from videomind.evaluation.runner import group_inputs
from videomind.core.moment import rank


def pred(q, windows):
    return {"qid": q.qid, "vid": q.vid, "pred_relevant_windows": windows}


class ProtocolTest(unittest.TestCase):
    def setUp(self):
        self.q = Query(3, "v", "a", ((2, 6), (10, 16)))

    def test_tiou(self):
        self.assertAlmostEqual(tiou((1,4), (2,5)), 0.5)
        self.assertAlmostEqual(tiou((2,5), (1,4)), 0.5)
        self.assertEqual(tiou((1,2), (2,3)), 0)
        self.assertEqual(tiou((2,4), (2,4)), 1)

    def test_multipositive_best_overlap_threshold_and_sort(self):
        p = pred(self.q, [[2,6,.3],[10,13,.9]])
        metrics, detail = evaluate([self.q],[p])
        self.assertEqual(detail[0]["top1"], [10,13,.9])
        self.assertEqual(metrics["mIoU"],50)
        self.assertEqual(metrics["R@1/IoU=0.5"],100)
        self.assertEqual(metrics["R@1/IoU=0.7"],0)
        self.assertEqual(metrics["R@5/IoU=0.7"],100)

    def test_five_limit_and_no_proposals(self):
        p = pred(self.q, [[0,1,1.0]]*5+[[2,6,.1]])
        for row in (p, pred(self.q, [])):
            self.assertEqual(set(evaluate([self.q],[row])[0].values()), {0})

    def test_query_weighted_mean(self):
        other = Query(7,"v","q",((1,2),))
        m, _ = evaluate([self.q,other], [pred(other,[]),pred(self.q,[[2,6,.9]])])
        self.assertEqual(m["mIoU"],50)
        self.assertEqual(m["R@1/IoU=0.5"],50)

    def test_bad_predictions(self):
        p = pred(self.q, [])
        for rows in ([], [p,p], [dict(p,vid="bad")], [dict(p,qid=45)],
                     [pred(self.q, [[9,5,1]])], [pred(self.q,[[0,2,math.nan]])]):
            with self.assertRaises(ValueError):
                evaluate([self.q],rows)

    def test_grouping_no_label_leak(self):
        group = group_inputs([self.q,Query(8,"v","b",((55,58),))])
        self.assertEqual(group, [dict(vid="v",duration=None,
                                      queries=[dict(qid=3,query="a"),dict(qid=8,query="b")])])

    def test_grid_bound(self):
        q = Query(1,"x","q",((0,20),))
        b = grid_bound([q],[dict(qid=1,duration=20)],5)
        self.assertEqual(b["bound_pct"]["mIoU"],25)
        self.assertEqual(b["bound_pct"]["R@1/IoU=0.3"],0)
        self.assertEqual(b["all_gt_over_twice_window"],1)

    def test_decimal_boundary(self):
        self.assertEqual(tiou((10,15), (6.1,16.1)), 0.5)
        self.assertEqual(tiou((25,30), (25.1,32)), 0.7)
        self.assertLess(tiou((10,15), (6.1,16.100001)), 0.5)

    def test_windowing(self):
        results = rank([0,4.9,5,7.5,10],[.1,.4,.5,.5,.3],11.3,3)
        self.assertEqual([x["keyframe"] for x in results],[5,4.9,10])
        self.assertEqual(results[2]["end"],11.3)

    def test_sampling(self):
        class Frame:
            def to_image(self):
                return self
            def thumbnail(self, size):
                self.size = size
        with patch("videomind.core.moment.frames", return_value=[(i/4,Frame(),.25) for i in range(12)]):
            times,duration,images=sample("clip",2,640)
        self.assertEqual(times,[0,1])
        self.assertEqual(duration,2)
        self.assertEqual(len(images),2)

    def test_restricted_cards(self):
        with patch("videomind.core.device.subprocess.check_output") as call:
            for card in (-1,0,1,2,3,8):
                with self.assertRaises(ValueError):
                    gpu_uuid(card)
            call.assert_not_called()

    def test_unlabeled_split(self):
        with self.assertRaises(ValueError):
            read_split("qv","test")

    def test_dataset_counts(self):
        from videomind import ROOT
        if not all((ROOT/"data"/ds/"annotations").is_dir()
                   for ds in ("Charades-STA","QVHighlights")):
            self.skipTest("Local benchmark annotations not installed")
        for ds,split,n,vids,invalid in [("charades","train",12404,5338,4),
                                       ("charades","test",3720,1334,0),("qv","val",1550,1519,0)]:
            rows,bad,_=read_split(ds,split)
            self.assertEqual((len(rows),len(bad)),(n,invalid))
            if not invalid:
                self.assertEqual(len(group_inputs(rows)),vids)


if __name__ == "__main__":
    unittest.main()
