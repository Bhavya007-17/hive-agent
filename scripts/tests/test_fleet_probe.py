"""Tests for scripts/fleet_probe.py plan: the robots scripts/fleet_up.sh starts.

The whole fleet by default; with --robots only the named robots, in the fleet file's order. A name the fleet file
does not have, a name given twice, or an empty selection is refused: a robot is never dropped or added silently.
The other commands need a ROS graph and run in the self-checks."""
import pytest

import fleet
import fleet_probe

LAPTOP = {"HIVE_FLEET": "laptop"}


def robots_of(lines):
    (line,) = [k for k in lines if k.startswith("FLEET_ROBOTS=")]
    return line.split("=", 1)[1].strip('"').split()


def all_ids():
    return [r["id"] for r in fleet.load_fleet(fleet.DEFAULT_ROOT / "fleet.laptop.yaml")["robots"]]


def test_the_plan_is_the_whole_fleet_by_default():
    lines = fleet_probe.plan(fleet.DEFAULT_ROOT, LAPTOP)
    assert lines[0] == "FLEET_PROFILE=laptop" and lines[1].startswith("HIVE_DOMAIN_ID=")
    assert robots_of(lines) == all_ids()
    assert "sim_amr_01" in robots_of(lines)


def test_named_robots_are_planned_in_the_fleet_files_order():
    lines = fleet_probe.plan(fleet.DEFAULT_ROOT, LAPTOP, robots=["lidar_01", "gripper_01", "camera_01"])
    assert robots_of(lines) == [rid for rid in all_ids() if rid in ("camera_01", "lidar_01", "gripper_01")]
    assert "sim_amr_01" not in robots_of(lines)


@pytest.mark.parametrize("robots, expect", [
    (["lidar_01", "nope_01"], "nope_01"),
    (["lidar_01", "lidar_01"], "twice"),
    ([], "no robot"),
])
def test_a_bad_selection_is_refused(robots, expect):
    with pytest.raises(fleet.FleetError) as info:
        fleet_probe.plan(fleet.DEFAULT_ROOT, LAPTOP, robots=robots)
    print("REJECTED: " + str(info.value))
    assert expect in str(info.value)


def test_the_cli_takes_robots_and_refuses_an_unknown_one(capsys):
    assert fleet_probe.main(["plan", "--robots", "lidar_01", "camera_01"], LAPTOP) == 0
    out = capsys.readouterr().out
    assert robots_of(out.splitlines()) == [rid for rid in all_ids() if rid in ("camera_01", "lidar_01")]
    assert fleet_probe.main(["plan", "--robots", "nope_01"], LAPTOP) == 1
    assert "nope_01" in capsys.readouterr().err
