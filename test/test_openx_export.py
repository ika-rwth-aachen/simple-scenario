import pytest

from lxml import etree
from pathlib import Path

from simple_scenario import Scenario
from simple_scenario.road import (
    SyntheticRoad,
    StraightSegment,
    ArcSegment,
    ClothoidSegment,
)


class TestOpenxExport:
    DATA_DIR = Path(__file__).parent / "assets"
    RESULT_DIR = Path(__file__).parent / "results" / "test_openx_export"
    RESULT_DIR.mkdir(exist_ok=True)

    def test_odr_straight_road(self):
        result_dir = self.RESULT_DIR / "test_odr_straight_road"
        result_dir.mkdir(exist_ok=True)

        straight_segment = StraightSegment(1000)

        segments = [straight_segment]

        road = SyntheticRoad(3, 3.75, segments)

        road.save_opendrive_map(result_dir, "straight")

    def test_odr_curved_road(self):
        result_dir = self.RESULT_DIR / "test_odr_curved_road"
        result_dir.mkdir(exist_ok=True)

        straight_segment = StraightSegment(100)
        clothoid_segment = ClothoidSegment(3)
        arc_segment = ArcSegment(1000)

        segments = [straight_segment, clothoid_segment, arc_segment]

        road = SyntheticRoad(3, 3.75, segments)

        road.save_opendrive_map(result_dir, "curved")

    @pytest.mark.parametrize(
        ("road_kwargs", "expected_max"), [({}, "120"), ({"speed_limit": 60}, "60")]
    )
    @pytest.mark.parametrize("curved", [False, True])
    def test_odr_road_type_and_speed_limit(
        self, tmp_path, curved, road_kwargs, expected_max
    ):
        segments = [StraightSegment(100)]
        if curved:
            segments += [ClothoidSegment(3), ArcSegment(1000)]

        road = SyntheticRoad(3, 3.75, segments, **road_kwargs)

        odr_path = road.save_opendrive_map(tmp_path, "road")
        odr_road = etree.parse(str(odr_path)).getroot().find("road")

        # The OpenDRIVE schema requires this order
        assert [child.tag for child in odr_road][:3] == ["link", "type", "planView"]
        (road_type,) = odr_road.findall("type")
        assert dict(road_type.attrib) == {"s": "0", "type": "motorway"}
        (speed,) = road_type
        assert speed.tag == "speed"
        assert dict(speed.attrib) == {"max": expected_max, "unit": "km/h"}

    def test_openx_export_a_example(self):
        """
        Download result dir, place it into $ESMINI_DIR/resources and run
        esmini --osc "$ESMINI_DIR\resources\test_openx_export_a_example\a_example.xosc" --window 60 60 1024 576
        """

        result_dir = self.RESULT_DIR / "test_openx_export_a_example"
        result_dir.mkdir(exist_ok=True)

        config_file = self.DATA_DIR / "a_example.json"

        scenario = Scenario.from_config_file(config_file)

        scenario.render(result_dir)

        scenario.save(result_dir, mode="openx")

    def test_openx_export_b_example(self):
        """
        Download result dir, place it into $ESMINI_DIR/resources and run
        esmini --osc "$ESMINI_DIR\resources\test_openx_export_b_example\b_example.xosc" --window 60 60 1024 576
        """

        result_dir = self.RESULT_DIR / "test_openx_export_b_example"
        result_dir.mkdir(exist_ok=True)

        config_file = self.DATA_DIR / "b_example.json"

        scenario = Scenario.from_config_file(config_file)

        scenario.render(result_dir)

        scenario.save(result_dir, mode="openx")

    def test_openx_export_cutout_example(self):
        """
        Download result dir, place it into $ESMINI_DIR/resources and run
        esmini --osc "$ESMINI_DIR\resources\test_openx_export_b_example\b_example.xosc" --window 60 60 1024 576
        """

        result_dir = self.RESULT_DIR / "test_openx_export_cutout_example"
        result_dir.mkdir(exist_ok=True)

        config_file = self.DATA_DIR / "cutout_example.json"

        scenario = Scenario.from_config_file(config_file)

        scenario.render(result_dir)

        scenario.save(result_dir, mode="openx")


if __name__ == "__main__":
    tester = TestOpenxExport()
    tester.test_openx_export_cutout_example()
