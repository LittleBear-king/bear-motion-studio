import unittest
import numpy as np
from scripts.refine_photo_anatomy import rigid_fit,smoothstep

class AnatomyTests(unittest.TestCase):
    def test_rigid_fit_recovers_proper_transform(self):
        a=np.array([[0,0,0],[1,0,0],[0,2,0],[.2,.3,3.]])
        r=np.array([[0,1,0],[-1,0,0],[0,0,1]])
        t=np.array([.2,.4,-.5]);rr,tt=rigid_fit(a,a@r+t)
        np.testing.assert_allclose(rr,r,atol=1e-12)
        np.testing.assert_allclose(tt,t,atol=1e-12)
        self.assertAlmostEqual(np.linalg.det(rr),1.)
    def test_reflection_is_not_accepted_as_rotation(self):
        a=np.array([[0,0,0],[1,0,0],[0,2,0],[.2,.3,3.]])
        r,t=rigid_fit(a,a*np.array([-1,1,1]))
        self.assertGreater(np.linalg.det(r),.9999)
    def test_feather_endpoints(self):
        np.testing.assert_array_equal(smoothstep(np.array([-1.,0,.5,1,2])),[0,0,.5,1,1])
if __name__=='__main__':unittest.main()
