import unittest
import numpy as np
from scripts.crewneck import neckline_shell,shell_pose,neck_trim_pose

class CrewneckTests(unittest.TestCase):
    def test_triangle_cross_cut_and_animated_interpolation(self):
        p=np.array([[0,0,1.4],[.1,0,1.4],[0,0,1.5]],dtype=np.float32)
        f=np.array([[0,1,2]]);edge,t,faces=neckline_shell(p,f,np.array([10]))
        self.assertEqual(len(edge),4);self.assertEqual(len(faces),2)
        a=shell_pose(p,edge,t,faces);delta=np.array([.2,.3,.4],dtype=np.float32)
        b=shell_pose(p+delta,edge,t,faces)
        np.testing.assert_allclose(b-a,np.broadcast_to(delta,b.shape),atol=2e-7)
        self.assertTrue(np.all(t>=0) and np.all(t<=1))
    def test_trim_moves_with_shell(self):
        angle=np.linspace(0,2*np.pi,24,endpoint=False)
        a=np.c_[.075*np.cos(angle),.06*np.sin(angle),np.full(24,1.45)]
        ids=np.arange(24);b=neck_trim_pose(a,ids);delta=np.array([.1,.2,.3]);c=neck_trim_pose(a+delta,ids)
        self.assertEqual(b.shape,(48,3));np.testing.assert_allclose(c-b,np.broadcast_to(delta,b.shape),atol=2e-7)
