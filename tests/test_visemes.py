import unittest
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from visemes import pose_for_phone, frame_pose
class VisemeTests(unittest.TestCase):
    def test_closure(self):
        a=pose_for_phone("m")
        self.assertEqual(a["jaw_drop"],.02)
        self.assertGreater(a["lip_pressor_l"],.5)
    def test_round_open(self):
        a=pose_for_phone("uː")
        self.assertGreater(a["lip_pucker_l"],.4)
        self.assertGreater(pose_for_phone("æ")["jaw_drop"],.5)
    def test_mandarin_zuyin(self):
        self.assertGreater(pose_for_phone("ㄅ")["lip_pressor_l"],.5)
        self.assertGreater(pose_for_phone("我")["lip_pucker_l"],.4)
        self.assertGreater(pose_for_phone("ㄠ")["jaw_drop"],.5)
    def test_silence_and_event_centres(self):
        events=[{"ms":0,"phone":"m"},{"ms":150,"phone":"æ"},{"ms":350,"phone":""}]
        self.assertEqual(frame_pose(events,.075)["jaw_drop"],.02)
        self.assertGreater(frame_pose(events,.24)["jaw_drop"],.5)
        self.assertEqual(frame_pose(events,.5),{})

class ClosureReleaseTest(unittest.TestCase):
    def test_bilabial_holds_until_release(self):
        events=[{"ms":1960,"phone":"m"},{"ms":2030,"phone":"ə"}]
        self.assertEqual(frame_pose(events,2.00)["jaw_drop"],.02)
        self.assertGreater(frame_pose(events,2.025)["jaw_drop"],.02)

if __name__=="__main__":unittest.main()
