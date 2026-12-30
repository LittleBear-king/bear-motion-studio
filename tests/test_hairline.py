import unittest
import numpy as np
from scripts.hairline import polygon_matte,scalp_density
class HairlineTests(unittest.TestCase):
    def test_polygon_exclusion_and_feather(self):
        a=polygon_matte(20,20,[(3,3),(17,3),(17,17),(3,17)],3)
        self.assertEqual(a[1,1],0);self.assertEqual(a[10,10],1)
        self.assertTrue(0<a[3,10]<1)
    def test_hairline_monotonic_height(self):
        p=np.array([[0,-.10,z] for z in np.linspace(1.55,1.70,40)])
        d=scalp_density(p);self.assertEqual(d[0],0);self.assertEqual(d[-1],1);self.assertTrue(np.all(np.diff(d)>=0))
