"""Shared builders for the knowledge tests (no tests here): temp git repos, temp repo roots with fleet files.

Fixture repos are small hand-written ROS / Arduino sources committed with git in tmp_path. Robot ids are generic
(rover_a, cam_b): nothing here is a real car.
"""
import json
import subprocess
import textwrap
from pathlib import Path

import yaml

_REAL_FLEET = yaml.safe_load((Path(__file__).resolve().parents[2] / "fleet.laptop.yaml").read_text(encoding="utf-8"))
GIT = ["git", "-c", "user.name=test", "-c", "user.email=test@example.invalid", "-c", "commit.gpgsign=false",
       "-c", "init.defaultBranch=main", "-c", "core.hooksPath=/dev/null"]


def git(*args, cwd=None):
    result = subprocess.run([*GIT, *args], cwd=cwd, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, f"git {args}: {result.stderr}"
    return result.stdout.strip()


def write_files(base, files):
    for rel, text in files.items():
        path = Path(base) / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


def make_git_repo(path, files):
    """A new git repo at `path` with `files` committed; returns the commit hash."""
    path = Path(path)
    path.mkdir(parents=True)
    git("init", "-q", str(path))
    return commit_files(path, files)


def commit_files(path, files, message="change"):
    write_files(path, files)
    git("add", "-A", cwd=path)
    git("commit", "-q", "-m", message, cwd=path)
    return git("rev-parse", "HEAD", cwd=path)


def clone_detached(source, dest, commit):
    """What knowledge/fetch.py leaves behind, made with plain git: a detached checkout at `commit`."""
    Path(dest).parent.mkdir(parents=True, exist_ok=True)
    git("clone", "-q", "--no-checkout", str(source), str(dest))
    git("-C", str(dest), "checkout", "-q", "--detach", commit)


def fleet_doc(profile, robots):
    """A fleet document fleet.py accepts; `robots` is [(robot_id, repos)]."""
    out = []
    for n, (rid, repos) in enumerate(robots):
        entry = {"id": rid, "domain_id": 91 + n, "rosbridge_port": 9091 + n}
        if profile == "laptop":
            entry.update({"ip": "127.0.0.1", "emulated": True})
        else:
            entry.update({"ip": None, "emulated": False, "placeholder": True})
        out.append({**entry, "repos": repos})
    # The header keys (schema, reserved domains) are the repo's own fleet file's, so the fixture stays a document
    # scripts/fleet.py accepts without this package spelling out the emulator's keys (check_isolation.sh rule 3).
    header = {k: v for k, v in _REAL_FLEET.items() if k not in ("profile", "robots")}
    return {**header, "profile": profile, "robots": out}


def write_fleet(root, robots):
    for profile in ("laptop", "desktop"):
        (Path(root) / f"fleet.{profile}.yaml").write_text(yaml.safe_dump(fleet_doc(profile, robots), sort_keys=False),
                                                          encoding="utf-8")


def repo_entry(name, commit, role="car", url=None):
    return {"name": name, "url": url or f"https://example.invalid/fixture/{name}", "commit": commit, "role": role}


def dedent(text):
    return textwrap.dedent(text).lstrip("\n")


NODE_PY = dedent("""
    import rclpy
    from rclpy.node import Node
    from geometry_msgs.msg import Twist
    import serial


    class Bridge(Node):
        def __init__(self):
            super().__init__('bridge')
            self.sub = self.create_subscription(Twist, 'cmd_vel', self.on_cmd, 10)
            self.ser = serial.Serial('/dev/ttyACM0', 57600, timeout=0.5)

        def on_cmd(self, msg):
            track = 0.31
            left = min(int(abs(msg.linear.x) / 0.8 * 200), 200)
            line = f"{left}\\n"
            self.ser.write(line.encode())
""")

PACKAGE_XML = dedent("""
    <?xml version="1.0"?>
    <package format="3">
      <name>bridge_pkg</name>
      <depend>rclpy</depend>
      <export>
        <build_type>ament_python</build_type>
      </export>
    </package>
""")

SKETCH = dedent("""
    const int PWM_A = 9;
    void setup() {
      pinMode(PWM_A, OUTPUT);
      Serial.begin(57600);
    }
    void loop() {
      if (Serial.available()) {
        int v = Serial.parseInt();
        analogWrite(PWM_A, v);
        Serial.println("ACK");
      }
    }
""")

FIXTURE_FILES = {
    "src/bridge_pkg/package.xml": PACKAGE_XML,
    "src/bridge_pkg/bridge_pkg/bridge.py": NODE_PY,
    "src/fw/fw.ino": SKETCH,
    "README.md": "# fixture rover\n\nThe rover firmware listens on the serial line and drives one motor.\n",
}


def make_root(tmp_path, with_second_commit=False):
    """A repo root: fleet files (rover_a has one car repo, cam_b none), the source repo, and its cache clone.

    Returns (root, source repo path, [commits])."""
    root = tmp_path / "root"
    root.mkdir()
    source = tmp_path / "upstream" / "rover-code"
    commits = [make_git_repo(source, FIXTURE_FILES)]
    if with_second_commit:
        commits.append(commit_files(source, {"README.md": "# fixture rover\n\nsecond revision\n"}))
    write_fleet(root, [("rover_a", [repo_entry("rover-code", commits[0])]), ("cam_b", [])])
    clone_detached(source, root / "knowledge" / "cache" / "rover_a" / "rover-code", commits[0])
    return root, source, commits


def set_fleet_commit(root, robot_id, name, commit, profiles=("laptop", "desktop")):
    """Rewrite the pinned commit of one repo in the fleet files (what a pin bump looks like)."""
    for profile in profiles:
        path = Path(root) / f"fleet.{profile}.yaml"
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        for robot in data["robots"]:
            if robot["id"] == robot_id:
                robot["repos"] = [{**r, "commit": commit} if r["name"] == name else r for r in robot["repos"]]
        path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))
