import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from textgrid_cues import read_phone_intervals, intervals_to_events
from visemes import pose_for_phone

class AlignmentTests(unittest.TestCase):
    def test_extract_and_silence(self):
        fixture='''File type = "ooTextFile"
item []:
    item [1]:
        class = "IntervalTier"
        name = "words"
    item [2]:
        class = "IntervalTier"
        name = "phones"
        intervals [1]:
            xmin = 0.1
            xmax = 0.2
            text = "m"
        intervals [2]:
            xmin = 0.25
            xmax = 0.4
            text = "y˥"
'''
        data=read_phone_intervals(fixture)
        self.assertEqual(data,[(.1,.2,"m"),(.25,.4,"y˥")])
        ev=intervals_to_events(data,.5)
        self.assertEqual([(x["ms"],x["phone"]) for x in ev],[(0,""),(100,"m"),(200,""),(250,"y˥"),(400,"")])
    def test_overlap_rejected(self):
        with self.assertRaises(ValueError):intervals_to_events([(.1,.3,"a"),(.2,.4,"b")],.5)
    def test_duration_rejected(self):
        with self.assertRaises(ValueError):intervals_to_events([(.1,.8,"a")],.5)
    def test_mfa_round_and_closed(self):
        self.assertGreater(pose_for_phone("y˥")["lip_pucker_l"],.5)
        self.assertEqual(pose_for_phone("pʰ")["jaw_drop"],.02)

if __name__=="__main__":unittest.main()
