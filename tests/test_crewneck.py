import unittest
import numpy as np
from scripts.crewneck import neckline_shell,shell_pose,neck_trim_pose,fitted_band_fields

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

    def test_fitted_band_continuity_and_depth(self):
        p=np.array([[-.075,-.016+1e-8,1.455+.18*(-.016+1e-8)],[-.075,-.016-1e-8,1.455+.18*(-.016-1e-8)],[0,-.05,1.455-.009-.01]])
        depth,ribs=fitted_band_fields(p)
        np.testing.assert_allclose(depth,[0,0,.01],atol=1e-6)
        self.assertAlmostEqual(float(ribs[0]),float(ribs[1]),places=6)
        self.assertTrue(np.all((ribs>=0)&(ribs<=1)))

    def test_submillimetre_triangle_keeps_offset(self):
        p=np.array([[0,0,0],[1e-5,0,0],[0,1e-5,0]],dtype=np.float64)
        edge=np.repeat(np.arange(3)[:,None],2,axis=1)
        out=shell_pose(p,edge,np.zeros(3),np.array([[0,1,2]]),.0022)
        np.testing.assert_allclose(out[:,2],.0022,atol=1e-8)
