import unittest
import numpy as np
from scripts.oral_clearance import cavity_offset

class OralTest(unittest.TestCase):
    def test_boundary_fixed_and_inner_retreat(self):
        v=np.array([[0,0,0],[.01,0,0],[.01,0,.01],[.02,0,0]])
        f=np.array([[0,1,2],[0,1,3]])
        result=cavity_offset(v,f,np.array([9,0]))
        np.testing.assert_array_equal(result[[0,1,3]],0)
        np.testing.assert_allclose(result[2],[0,.012,0])
    def test_bad_mesh_rejected(self):
        with self.assertRaises(ValueError):
            cavity_offset(np.zeros((3,3)),np.array([[0,1,2]]),np.array([9]))
if __name__=='__main__': unittest.main()
