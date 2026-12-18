from pathlib import Path

import pytest

from simple_scenario import Scenario

EXAMPLES_DIR = Path(__file__).parents[1] / "demo" / "examples"


@pytest.mark.parametrize("name", [p.name for p in sorted(EXAMPLES_DIR.glob("*.json"))])
def test_example_loads(name):
    scenario = Scenario.from_x(EXAMPLES_DIR / name)

    assert scenario.ego_configuration.target.s == 350
