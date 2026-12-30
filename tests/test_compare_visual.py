import unittest
from PIL import Image
from scripts.compare_visual import brightness_count
class VisualAuditTests(unittest.TestCase):
    def test_display_count_and_invalid_bounds(self):
        im=Image.new('RGB',(4,4),(0,0,0));im.putpixel((1,1),(255,255,255))
        self.assertEqual(brightness_count(im,(0,0,4,4),.36),1)
        self.assertEqual(brightness_count(im,(2,2,4,4),.36),0)
        with self.assertRaises(ValueError):brightness_count(im,(0,0,5,4),.36)
