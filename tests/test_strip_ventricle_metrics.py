"""Regression cases for report wording that can move numeric controls into text."""

import unittest

from jepger.strip_ventricle_metrics import strip_ventricle_metrics


class VentricularTextTests(unittest.TestCase):
    def test_side_measurements_follow_description(self):
        text = "双侧脑室平行分离，其后角及下角相对增宽，呈泪滴状，右侧宽约0.8cm，左侧宽约1.02cm，第三脑室宽约0.45cm。"
        self.assertEqual(strip_ventricle_metrics(text),
                         "双侧脑室平行分离，其后角及下角相对增宽，呈泪滴状，第三脑室宽约0.45cm。")

    def test_implicit_subregions_share_clause(self):
        text = "双侧脑室轻度扩张，横轴位左侧三角区及后角宽约1.2cm，右侧后角宽约1.0cm、三角区宽约0.9cm。"
        self.assertEqual(strip_ventricle_metrics(text),
                         "双侧脑室扩张，横轴位左侧三角区及后角，右侧后角、三角区。")

    def test_keep_other_pathology_and_its_dimensions(self):
        text = "左侧脑室内可见大小约1.2cm的囊状信号影，左侧侧脑室明显增宽，透明隔腔宽约0.4cm，小脑轻度发育不良。"
        self.assertEqual(strip_ventricle_metrics(text),
                         "左侧脑室内可见大小约1.2cm的囊状信号影，左侧侧脑室增宽，透明隔腔宽约0.4cm，小脑轻度发育不良。")

    def test_keep_negation_and_other_ventricle(self):
        text = "侧脑室未见明显扩张（左侧11.5mm，右侧10mm），第三脑室轻度扩张7mm。"
        self.assertEqual(strip_ventricle_metrics(text),
                         "侧脑室未见扩张，第三脑室轻度扩张7mm。")


if __name__ == "__main__":
    unittest.main()
