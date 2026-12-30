import unittest
import numpy as np
from scripts.lip_contact import resting_lip_offset,resting_gate
class RestLipTests(unittest.TestCase):
    def test_gate_leaves_bilabial_and_voiced_open_unchanged(self):
        g=resting_gate(np.array([0,.02,.035,.4]),np.array([0,.6,0,0]));np.testing.assert_array_equal(g,[1,0,0,0])
    def test_local_direction_and_corner_protection(self):
        r=np.array([[-.02,.002,0],[0,.002,0],[.02,.002,0],[-.02,-.002,0],[0,-.002,0],[.02,-.002,0],[0,0,.01]],dtype=np.float32)
        a=resting_lip_offset(r,np.array([0,1,2]),np.array([3,4,5]),np.arange(6),1.)
        np.testing.assert_array_equal(a[[0,2,3,5,6]],0);self.assertAlmostEqual(a[1,1],-.0003,places=6);self.assertAlmostEqual(a[4,1],.0007,places=6)
