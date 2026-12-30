import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from retarget_bvh import read_bvh, align, solve_leg

class RetargetTests(unittest.TestCase):
    def setUp(self):
        self.fixture="""HIERARCHY
ROOT Root {
OFFSET 0 0 0
CHANNELS 6 Xposition Yposition Zposition Zrotation Yrotation Xrotation
JOINT Knee {
OFFSET 0 -2 0
CHANNELS 3 Zrotation Yrotation Xrotation
JOINT Foot {
OFFSET 0 -1 0
CHANNELS 3 Zrotation Yrotation Xrotation
End Site { OFFSET 0 -1 0 }
}
}
}
MOTION
Frames: 2
Frame Time: 0.1
0 0 0 0 0 0 0 0 0 0 0 0
1 0 0 90 0 0 0 0 0 0 0 0
"""
    def parse(self,text):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"a.bvh";p.write_text(text);return read_bvh(p)
    def test_parent_rotation_and_translation(self):
        names,_,_,pos,dt=self.parse(self.fixture)
        self.assertEqual(names,["Root","Knee","Foot"])
        np.testing.assert_allclose(pos[0,2],[0,-3,0],atol=1e-8)
        np.testing.assert_allclose(pos[1,2],[4,0,0],atol=1e-8)
        self.assertEqual(dt,.1)
    def test_channel_count_rejected(self):
        with self.assertRaises(ValueError):
            self.parse(self.fixture.replace("Frames: 2","Frames: 3"))
    def test_rotation_map_and_antipodal(self):
        for b in ([0,1,0],[-1,0,0],[1,0,0]):
            R=align([1,0,0],b)
            np.testing.assert_allclose(R@[1,0,0],b,atol=1e-8)
            self.assertAlmostEqual(np.linalg.det(R),1)
    def test_zero_bone_rejected(self):
        with self.assertRaises(ValueError): align([0,0,0],[1,0,0])
    def test_reachable_and_clamped_ik(self):
        hip=np.array([0.,0.,0.]);knee=np.array([.6,-.8,0.]);ankle=np.array([0.,-1.6,0.])
        for target in ([0,-1.3,.2],[0,-3,0]):
            k,f=solve_leg(hip,knee,ankle,np.array(target))
            self.assertAlmostEqual(np.linalg.norm(k-hip),1)
            self.assertAlmostEqual(np.linalg.norm(f-k),1)
            if target[1]>-2:np.testing.assert_allclose(f,target,atol=1e-8)
            else:self.assertLess(np.linalg.norm(f-hip),2)

if __name__=="__main__":unittest.main()
