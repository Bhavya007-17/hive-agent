"""Tests for scripts/strict_yaml.py: the YAML loader shared by the validators (duplicate keys refused).

Falsification first: each refusal is shown on a deliberately bad file in tmp_path before a good file
is accepted. The fleet loader must keep its exact messages, so fleet.load_fleet is checked against it.
"""
import subprocess
import sys
from pathlib import Path

import pytest

import fleet
import strict_yaml

STRICT_YAML_PY = Path(__file__).resolve().parents[1] / "strict_yaml.py"


def write(tmp_path, text, name="data.yaml"):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def refusal(path):
    with pytest.raises(strict_yaml.StrictYamlError) as excinfo:
        strict_yaml.load_yaml_strict(path)
    message = str(excinfo.value)
    print(f"REJECTED {path.name}: {message}")
    return message


# ---------------------------------------------------------------- refusals


def test_rejects_duplicate_top_level_key_naming_file_key_and_line(tmp_path):
    message = refusal(write(tmp_path, "schema: a\nrobot_id: x\nschema: b\n", "lidar_01.yaml"))
    assert message == "invalid YAML in lidar_01.yaml: duplicate key 'schema' at line 3"


def test_rejects_duplicate_key_nested_in_a_mapping(tmp_path):
    text = "facts:\n  drive.pwm_start:\n    value: null\n    evidence: unknown\n    value: 60\n"
    message = refusal(write(tmp_path, text))
    assert "duplicate key 'value' at line 5" in message


def test_rejects_duplicate_key_inside_a_list_of_flow_mappings(tmp_path):
    text = "walls:\n  - {id: a, thickness_m: 0.04}\n  - {id: b, thickness_m: 0.04, id: c}\n"
    assert "duplicate key 'id' at line 3" in refusal(write(tmp_path, text))


def test_rejects_duplicate_fact_key(tmp_path):
    text = "facts:\n  drive.pwm_max: {value: 255}\n  drive.pwm_max: {value: 254}\n"
    assert "duplicate key 'drive.pwm_max' at line 3" in refusal(write(tmp_path, text))


def test_rejects_missing_file_naming_it(tmp_path):
    message = refusal(tmp_path / "absent.yaml")
    assert message.startswith("cannot read ")
    assert "absent.yaml" in message


def test_rejects_directory_instead_of_file(tmp_path):
    folder = tmp_path / "robots.yaml"
    folder.mkdir()
    assert "cannot read" in refusal(folder)


def test_rejects_non_utf8_file(tmp_path):
    path = tmp_path / "latin1.yaml"
    path.write_bytes(b"note: caf\xe9\n")
    message = refusal(path)
    assert "cannot read" in message and "latin1.yaml" in message


def test_rejects_syntax_error_naming_file(tmp_path):
    message = refusal(write(tmp_path, "boundary: {x_min: 0.0, x_max: 4.0\n", "arena.laptop.yaml"))
    assert message.startswith("invalid YAML in arena.laptop.yaml: ")
    assert "\n" not in message


def test_rejects_two_documents(tmp_path):
    assert "single document" in refusal(write(tmp_path, "a: 1\n---\nb: 2\n"))


def test_rejects_python_object_tag(tmp_path):
    """Only the safe loader runs: a constructor tag is an error, never code."""
    message = refusal(write(tmp_path, "x: !!python/object/apply:os.getcwd []\n"))
    assert message.startswith("invalid YAML in data.yaml: ")


def test_cli_rejects_duplicate_key_file_and_reports_every_file(tmp_path, capsys):
    bad = write(tmp_path, "a: 1\na: 2\n", "bad.yaml")
    good = write(tmp_path, "a: 1\n", "good.yaml")
    assert strict_yaml.main([str(good), str(bad)]) == 1
    out = capsys.readouterr().out.splitlines()
    print("\n".join(out))
    assert out == [f"OK    {good}", f"FAIL  {bad}: invalid YAML in bad.yaml: duplicate key 'a' at line 2"]


def test_cli_without_files_is_usage_error():
    result = subprocess.run([sys.executable, str(STRICT_YAML_PY)], capture_output=True, text=True, timeout=60)
    assert result.returncode == 2
    assert "usage" in result.stderr


# ---------------------------------------------------------------- acceptance (after the refusals)


def test_merge_key_override_is_not_a_duplicate(tmp_path):
    text = "base: &b {x: 1, y: 2}\nderived:\n  <<: *b\n  x: 3\n"
    data = strict_yaml.load_yaml_strict(write(tmp_path, text))
    assert data["derived"] == {"x": 3, "y": 2}


def test_same_key_in_sibling_mappings_is_not_a_duplicate(tmp_path):
    data = strict_yaml.load_yaml_strict(write(tmp_path, "a: {id: 1}\nb: {id: 2}\nc: [{id: 3}, {id: 4}]\n"))
    assert data == {"a": {"id": 1}, "b": {"id": 2}, "c": [{"id": 3}, {"id": 4}]}


def test_loads_valid_file(tmp_path):
    data = strict_yaml.load_yaml_strict(write(tmp_path, "schema: hive.body.v1\nfacts:\n  k: {value: null}\n"))
    assert data == {"schema": "hive.body.v1", "facts": {"k": {"value": None}}}


def test_empty_file_loads_as_none(tmp_path):
    assert strict_yaml.load_yaml_strict(write(tmp_path, "")) is None


def test_accepts_str_path(tmp_path):
    assert strict_yaml.load_yaml_strict(str(write(tmp_path, "a: 1\n"))) == {"a": 1}


def test_cli_accepts_valid_files(tmp_path):
    good = write(tmp_path, "a: 1\n", "good.yaml")
    result = subprocess.run(
        [sys.executable, str(STRICT_YAML_PY), str(good)], capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout == f"OK    {good}\n"


# ---------------------------------------------------------------- fleet keeps its messages


@pytest.mark.parametrize(
    "text",
    ["robots: []\nrobots: []\n", "robots: [1, 2\n", None],
    ids=["duplicate", "syntax", "missing"],
)
def test_fleet_load_raises_fleet_error_with_the_strict_message(tmp_path, text):
    path = tmp_path / "fleet.laptop.yaml"
    if text is not None:
        path.write_text(text, encoding="utf-8")
    with pytest.raises(strict_yaml.StrictYamlError) as strict_exc:
        strict_yaml.load_yaml_strict(path)
    with pytest.raises(fleet.FleetError) as fleet_exc:
        fleet.load_fleet(path)
    assert str(fleet_exc.value) == str(strict_exc.value)
