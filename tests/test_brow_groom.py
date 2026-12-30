import unittest
import numpy as np
from scripts.brow_groom import sample_guide,project_roots
class BrowTests(unittest.TestCase):
    def test_barycentric_projection_and_rejection(self):
        tri=np.array([[[0,0],[1,0],[0,1]],[[0,0],[1,0],[0,1]]],dtype=float)
        j,w,k=project_roots(np.array([[.25,.25],[2,2]]),tri,np.array([1.,0.]))
        np.testing.assert_array_equal(j,[1]);np.testing.assert_array_equal(k,[0]);np.testing.assert_allclose(w,[[.5,.25,.25]])
    def test_sample_guide_determinism(self):
        p=[(0,0),(3,1),(5,2)]
        a=sample_guide(p,70,np.random.default_rng(123),.2);b=sample_guide(p,70,np.random.default_rng(123),.2)
        for x,y in zip(a,b):np.testing.assert_array_equal(x,y)
        self.assertEqual(a[0].shape,(70,2))
