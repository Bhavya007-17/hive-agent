"""Extractors (Phase A3): package.xml, setup.py, CMakeLists, launch files, Python nodes, C++ nodes, Arduino sketches.

Each extractor is shown REJECTING its bad cases first: a commented-out call is not a fact, an unresolvable value
stays `unresolved` with value null (never a guessed number), an absence becomes `inferred` with a note, and a time
call reached from loop() blocks the "no time-based stop" inference. Fixtures are small inline sources; nothing is
executed (the extractors only parse).
"""
import textwrap

import pytest

from hive_agent.knowledge import (
    extract, extract_cmake, extract_cppnode, extract_ino, extract_launch, extract_package, extract_pynode,
    extract_setup,
)
from hive_agent.knowledge.facts import fact_problems


def src(text):
    return textwrap.dedent(text).lstrip("\n")


def by_key(facts):
    keys = [f["key"] for f in facts]
    assert len(keys) == len(set(keys)), f"duplicate keys: {keys}"
    return {f["key"]: f for f in facts}


def lines(fact):
    return [fact["source"]["line_start"], fact["source"]["line_end"]]


def assert_unresolved(fact, note_part):
    assert fact["class"] == "unresolved" and fact["value"] is None, fact
    assert note_part in fact["note"], fact["note"]


def assert_contract(facts, repo="r", commit="a" * 40):
    bound = [{**f, "source": {**f["source"], "repo": repo, "commit": commit}} for f in facts]
    assert [(f["key"], p) for f in bound for p in fact_problems(f)] == []


# ================================================================ package.xml (xml, line-tracking)

PACKAGE_XML = src("""
    <?xml version="1.0"?>
    <package format="3">
      <name>demo_pkg</name>
      <version>0.0.0</version>
      <!-- <depend>commented_out</depend> -->
      <depend>rclpy</depend>
      <depend>std_msgs</depend>
      <exec_depend>python3-serial</exec_depend>
      <test_depend>ament_flake8</test_depend>
      <test_depend>python3-pytest</test_depend>
      <export>
        <build_type>ament_python</build_type>
      </export>
    </package>
""")


def test_package_xml_ignores_commented_depend_and_tracks_lines():
    facts = by_key(extract_package.extract_package_xml(PACKAGE_XML, "demo_pkg/package.xml"))
    assert facts["pkg.demo_pkg.depends"]["value"] == ["rclpy", "std_msgs"]
    assert "commented_out" not in str([f["value"] for f in facts.values()])
    assert lines(facts["pkg.demo_pkg.name"]) == [3, 3]
    assert lines(facts["pkg.demo_pkg.depends"]) == [6, 7]
    assert facts["pkg.demo_pkg.exec_depends"]["value"] == ["python3-serial"]
    assert facts["pkg.demo_pkg.test_depends"]["value"] == ["ament_flake8", "python3-pytest"]
    assert lines(facts["pkg.demo_pkg.test_depends"]) == [9, 10]
    assert facts["pkg.demo_pkg.build_type"]["value"] == "ament_python"
    assert lines(facts["pkg.demo_pkg.build_type"]) == [12, 12]
    assert {f["source"]["method"] for f in facts.values()} == {"xml"}
    assert_contract(list(facts.values()))


def test_package_xml_malformed_gives_no_fact_but_raises_for_a_gap():
    with pytest.raises(extract.ExtractError):
        extract_package.extract_package_xml("<package><name>x</name>", "x/package.xml")


# ================================================================ setup.py (ast)

SETUP_PY = src("""
    from setuptools import setup

    package_name = 'demo_pkg'

    setup(
        name=package_name,
        entry_points={
            'console_scripts': [
                'talker = demo_pkg.talker:main',
                # 'old = demo_pkg.old:main',
                f'{package_name}_x = demo_pkg.x:main',
            ],
        },
    )
""")


def test_setup_py_entry_points_resolve_package_name_and_leave_fstrings_unresolved():
    facts = by_key(extract_setup.extract_setup_py(SETUP_PY, "demo_pkg/setup.py"))
    assert facts["entry.demo_pkg.talker"]["value"] == "demo_pkg.talker:main"
    assert lines(facts["entry.demo_pkg.talker"]) == [9, 9]
    assert not [k for k in facts if "old" in k]  # a comment is not an entry point
    unresolved = [f for k, f in facts.items() if f["class"] == "unresolved"]
    assert len(unresolved) == 1
    assert_unresolved(unresolved[0], "not a string literal")
    assert_contract(list(facts.values()))


# ================================================================ CMakeLists.txt (regex)

CMAKE = src("""
    project(demo_cpp)
    set(SDK_SRC a.cpp)
    # add_executable(ghost src/ghost.cpp)
    add_executable(demo_node	src/demo_node.cpp ${SDK_SRC})
    add_executable(other src/other.cpp)
""")


def test_cmake_executables_skip_comments_and_name_variables_in_the_note():
    facts = by_key(extract_cmake.extract_cmakelists(CMAKE, "CMakeLists.txt"))
    assert set(facts) == {"cmake.demo_cpp.executable.demo_node", "cmake.demo_cpp.executable.other"}
    node = facts["cmake.demo_cpp.executable.demo_node"]
    assert node["value"] == ["src/demo_node.cpp"] and "${SDK_SRC}" in node["note"]
    assert lines(node) == [4, 4] and node["source"]["method"] == "regex"
    assert_contract(list(facts.values()))


# ================================================================ launch files (ast + regex for comments)

LAUNCH = src("""
    import os
    from ament_index_python.packages import get_package_share_directory
    from launch import LaunchDescription
    from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
    from launch.launch_description_sources import PythonLaunchDescriptionSource
    from launch.substitutions import LaunchConfiguration
    from launch_ros.actions import Node

    def generate_launch_description():
        port = LaunchConfiguration('port', default='/dev/ttyUSB1')
        teleop = Node(
            package="teleop_pkg",
            executable="teleop",
            prefix='xterm -e',
            remappings=[('cmd_vel', 'cmd_vel_raw')],
        )
        bridge = Node(
            package="bridge_pkg",
            executable="bridge",
            namespace="car",
            parameters=[{'port': port, 'rate': 20}],
        )
        spare = Node(package="spare_pkg", executable="spare")
        sensor = IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(get_package_share_directory('sensor_pkg'), 'launch', 'sensor_launch.py')
            ),
            launch_arguments={'mode': 'Fast', 'port': port}.items(),
        )
        # bridge,
        return LaunchDescription([
            DeclareLaunchArgument('port', default_value=port, description='serial port'),
            teleop,
            # bridge,
            sensor,
            Node(package='viz', executable='viz', name='viz_node'),
        ])
""")


@pytest.fixture(scope="module")
def launch_facts():
    return by_key(extract_launch.extract_launch_py(LAUNCH, "pkg/launch/demo.launch.py"))


def test_launch_comment_outside_the_list_is_not_a_disabled_entry(launch_facts):
    # line 30 holds the same "# bridge," comment outside LaunchDescription([...]): only line 34 counts
    disabled = {k: f for k, f in launch_facts.items() if k.endswith(".disabled")}
    assert list(disabled) == ["launch.demo.launch.py.node.bridge.disabled"]
    fact = disabled["launch.demo.launch.py.node.bridge.disabled"]
    assert fact["value"] is True and lines(fact) == [34, 34] and fact["source"]["method"] == "regex"


def test_launch_entries_absent_from_the_description_are_inferred_not_launched(launch_facts):
    for name, span in (("bridge", [17, 22]), ("spare", [23, 23])):
        fact = launch_facts[f"launch.demo.launch.py.node.{name}.launched"]
        assert fact["value"] is False and fact["class"] == "inferred" and lines(fact) == span
        assert "LaunchDescription" in fact["note"]
    assert "launch.demo.launch.py.node.teleop.launched" not in launch_facts


def test_launch_parameter_from_a_launch_configuration_is_unresolved(launch_facts):
    assert_unresolved(launch_facts["launch.demo.launch.py.node.bridge.param.port"], "LaunchConfiguration('port')")
    rate = launch_facts["launch.demo.launch.py.node.bridge.param.rate"]
    assert rate["value"] == 20 and rate["class"] == "declared"
    assert_unresolved(launch_facts["launch.demo.launch.py.include.sensor_launch.py.arg.port"], "LaunchConfiguration")


def test_launch_nodes_includes_and_defaults(launch_facts):
    f = launch_facts
    assert f["launch.demo.launch.py.node.teleop.package"]["value"] == "teleop_pkg"
    assert lines(f["launch.demo.launch.py.node.teleop.package"]) == [12, 12]
    assert f["launch.demo.launch.py.node.teleop.prefix"]["value"] == "xterm -e"
    assert f["launch.demo.launch.py.node.teleop.remap.cmd_vel"]["value"] == "cmd_vel_raw"
    assert f["launch.demo.launch.py.node.bridge.namespace"]["value"] == "car"
    assert f["launch.demo.launch.py.node.viz_node.name"]["value"] == "viz_node"
    assert f["launch.demo.launch.py.config.port.default"]["value"] == "/dev/ttyUSB1"
    assert lines(f["launch.demo.launch.py.config.port.default"]) == [10, 10]
    declared_default = f["launch.demo.launch.py.declare.port.default"]
    assert declared_default["value"] == "/dev/ttyUSB1" and declared_default["class"] == "inferred"
    assert "line 10" in declared_default["note"]
    assert f["launch.demo.launch.py.include.sensor_launch.py.package"]["value"] == "sensor_pkg"
    assert f["launch.demo.launch.py.include.sensor_launch.py.path"]["value"] == "launch/sensor_launch.py"
    assert f["launch.demo.launch.py.include.sensor_launch.py.arg.mode"]["value"] == "Fast"
    assert {x["source"]["method"] for k, x in f.items() if not k.endswith(".disabled")} == {"ast"}
    assert_contract(list(f.values()))


def test_launch_non_literal_package_is_unresolved():
    text = src("""
        from launch import LaunchDescription
        from launch_ros.actions import Node
        PKG = get_pkg()

        def generate_launch_description():
            return LaunchDescription([Node(package=PKG, executable='x')])
    """)
    facts = by_key(extract_launch.extract_launch_py(text, "launch/x.launch.py"))
    assert_unresolved(facts["launch.x.launch.py.node.x.package"], "not a string literal")


# ================================================================ Python ROS nodes (ast)

PY_NODE = src("""
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, qos_profile_sensor_data
    from geometry_msgs.msg import Twist as Tw
    import std_msgs.msg
    from std_srvs.srv import Trigger
    import serial

    PORT = make_port()

    class Driver(Node):
        def __init__(self):
            super().__init__('driver')
            self.sub = self.create_subscription(msg_type=Tw, topic='cmd', callback=self.on_cmd,
                                                qos_profile=QoSProfile(depth=5))
            self.raw = self.create_subscription(Unknown, 'raw', self.on_raw, qos_profile_sensor_data)
            self.pub = self.create_publisher(std_msgs.msg.String, self.topic_name, 7)
            self.srv = self.create_service(Trigger, 'reset', self.on_reset)
            # self.create_timer(0.1, self.on_tick)
            self.timer = self.create_timer(0.5, self.on_tick)
            self.ser = serial.Serial(PORT, baudrate=115200)

        def on_cmd(self, msg):
            gain = 2.5
            name = 'left'
            limit = -3
            speed = msg.linear.x
            turn = msg.angular.z * gain
            out = round(speed * 255 / 0.4)
            self.ser.write(f"{out:d};{turn * 2}\\n".encode())

        def on_raw(self, msg):
            pass

        def on_reset(self, request, response):
            return response

        def on_tick(self):
            self.ser.write(b'ping')
""")


@pytest.fixture(scope="module")
def py_facts():
    return by_key(extract_pynode.extract_python_nodes(PY_NODE, "pkg/pkg/driver.py"))


def test_python_node_unresolvable_values_stay_null(py_facts):
    f = py_facts
    assert_unresolved(f["ros.driver.sub.raw.msg_type"], "Unknown")
    assert_unresolved(f["ros.driver.sub.raw.qos_depth"], "qos_profile_sensor_data")
    pub_topic = [x for k, x in f.items() if k.startswith("ros.driver.pub.") and k.endswith(".topic")]
    assert len(pub_topic) == 1
    assert_unresolved(pub_topic[0], "self.topic_name")
    assert_unresolved(f["serial.driver.port"], "PORT")
    assert_unresolved(f["serial.driver.timeout_s"], "not given")


def test_python_node_commented_timer_is_not_counted(py_facts):
    timers = py_facts["ros.driver.timers"]
    assert timers["value"] == 1 and timers["class"] == "declared"
    assert py_facts["ros.driver.timer.on_tick.period_s"]["value"] == 0.5


def test_python_node_interfaces_resolve_imports(py_facts):
    f = py_facts
    assert f["ros.driver.name"]["value"] == "driver" and lines(f["ros.driver.name"]) == [13, 13]
    assert f["ros.driver.sub.cmd.topic"]["value"] == "cmd"
    assert f["ros.driver.sub.cmd.msg_type"]["value"] == "geometry_msgs/msg/Twist"
    assert f["ros.driver.sub.cmd.qos_depth"]["value"] == 5
    assert lines(f["ros.driver.sub.cmd.qos_depth"]) == [15, 15]
    assert f["ros.driver.sub.cmd.callback"]["value"] == "on_cmd"
    assert [x["value"] for k, x in f.items() if k.startswith("ros.driver.pub.") and k.endswith(".msg_type")] == [
        "std_msgs/msg/String"]
    assert f["ros.driver.srv.reset.srv_type"]["value"] == "std_srvs/srv/Trigger"
    assert f["ros.driver.srv.reset.name"]["value"] == "reset"
    assert f["serial.driver.baud"]["value"] == 115200


def test_python_node_callback_reads_constants_scale_and_write_format(py_facts):
    f = py_facts
    cb = "ros.driver.callback.on_cmd"
    assert f[f"{cb}.reads"]["value"] == ["msg.angular.z", "msg.linear.x"]
    assert lines(f[f"{cb}.reads"]) == [27, 28]
    assert f[f"{cb}.const.gain"]["value"] == 2.5
    assert f[f"{cb}.const.name"]["value"] == "left"
    assert f[f"{cb}.const.limit"]["value"] == -3
    assert f[f"{cb}.scale.out.divisor"]["value"] == 0.4
    assert f[f"{cb}.scale.out.multiplier"]["value"] == 255
    assert f"{cb}.scale.out.clamp" not in f  # no min(...): no clamp is invented
    fmt = f["serial.driver.write_format"]
    assert fmt["value"] == "{out:d};{turn * 2}\n" and lines(fmt) == [30, 30]
    assert f["serial.driver.write_format@39"]["value"] == "ping"
    assert_contract(list(f.values()))


def test_python_node_without_timers_is_an_inferred_absence():
    text = src("""
        from rclpy.node import Node

        class Quiet(Node):
            def __init__(self):
                super().__init__(name_from_somewhere())
    """)
    f = by_key(extract_pynode.extract_python_nodes(text, "q.py"))
    timers = f["ros.Quiet.timers"]
    assert timers["value"] == 0 and timers["class"] == "inferred" and timers["note"].startswith("absence")
    assert lines(timers) == [3, 5]
    assert_unresolved(f["ros.Quiet.name"], "not a string literal")


def test_python_file_without_a_node_class_gives_no_fact():
    assert extract_pynode.extract_python_nodes("def main():\n    print('hi')\n", "tool.py") == []


# ================================================================ C++ rclcpp nodes (regex, comments blanked)

CPP_NODE = src("""
    #include <rclcpp/rclcpp.hpp>
    #include <sensor_msgs/msg/laser_scan.hpp>
    // this->create_publisher<std_msgs::msg::String>("ghost", 10);
    class Demo : public rclcpp::Node {
      public:
        Demo() : Node("demo_node") {
          pub_ = this->create_publisher<sensor_msgs::msg::LaserScan>("scan", rclcpp::QoS(rclcpp::KeepLast(10)));
          raw_ = this->create_publisher<std_msgs::msg::String>("raw", 3);
          sub_ = this->create_subscription<std_msgs::msg::String>(
              "in", rclcpp::SensorDataQoS(), std::bind(&Demo::on_in, this, std::placeholders::_1));
          /* srv_ = this->create_service<std_srvs::srv::Empty>("hidden", cb); */
          srv_ = this->create_service<std_srvs::srv::Empty>("stop_motor",
                  std::bind(&Demo::stop, this, std::placeholders::_1, std::placeholders::_2));
          this->declare_parameter<std::string>("frame_id", "laser_frame");
          this->declare_parameter<int>("baud", 115200);
          this->declare_parameter<float>("freq", 10);
          this->declare_parameter<bool>("inverted", false);
          this->declare_parameter<std::string>("mode", std::string());
          this->declare_parameter<std::string>("port", port_name);
        }
        void fill(std::shared_ptr<sensor_msgs::msg::LaserScan> scan_msg) {
          scan_msg->range_min = 0.05;
          scan_msg->ranges[i] = std::numeric_limits<float>::infinity();
          scan_msg->range_max = max_distance;//8.0;
          if (scan_msg->range_min == 0.1) {}
        }
    };
""")


@pytest.fixture(scope="module")
def cpp_facts():
    return by_key(extract_cppnode.extract_cpp_nodes(CPP_NODE, "src/demo.cpp"))


def test_cpp_commented_calls_are_not_facts(cpp_facts):
    assert not [k for k in cpp_facts if "ghost" in k or "hidden" in k]
    assert not [k for k in cpp_facts if k.endswith("range_max")]  # not a literal: no fact, no guess


def test_cpp_named_qos_and_variable_default_are_unresolved(cpp_facts):
    assert_unresolved(cpp_facts["ros.demo_node.sub.in.qos_depth"], "SensorDataQoS")
    assert_unresolved(cpp_facts["ros.demo_node.param.port.default"], "port_name")


def test_cpp_interfaces_params_and_msg_literals(cpp_facts):
    f = cpp_facts
    assert f["ros.demo_node.name"]["value"] == "demo_node" and lines(f["ros.demo_node.name"]) == [6, 6]
    assert f["ros.demo_node.pub.scan.topic"]["value"] == "scan"
    assert f["ros.demo_node.pub.scan.msg_type"]["value"] == "sensor_msgs/msg/LaserScan"
    assert f["ros.demo_node.pub.scan.qos_depth"]["value"] == 10
    assert lines(f["ros.demo_node.pub.scan.qos_depth"]) == [7, 7]
    assert f["ros.demo_node.pub.raw.qos_depth"]["value"] == 3
    assert f["ros.demo_node.sub.in.topic"]["value"] == "in" and lines(f["ros.demo_node.sub.in.topic"]) == [10, 10]
    assert f["ros.demo_node.sub.in.callback"]["value"] == "on_in"
    assert f["ros.demo_node.srv.stop_motor.srv_type"]["value"] == "std_srvs/srv/Empty"
    assert f["ros.demo_node.srv.stop_motor.name"]["value"] == "stop_motor"
    assert lines(f["ros.demo_node.srv.stop_motor.name"]) == [12, 12]
    assert f["ros.demo_node.srv.stop_motor.callback"]["value"] == "stop"
    params = {k.split(".")[3]: f[k]["value"] for k in f if k.startswith("ros.demo_node.param.") and
              f[k]["class"] == "declared"}
    assert params == {"frame_id": "laser_frame", "baud": 115200, "freq": 10.0, "inverted": False, "mode": ""}
    assert isinstance(params["freq"], float)
    assert f["ros.demo_node.msg.scan_msg.range_min"]["value"] == 0.05
    inf = f["ros.demo_node.msg.scan_msg.ranges"]
    assert inf["value"] == "inf" and "infinity" in inf["note"] and lines(inf) == [23, 23]
    assert lines(f["ros.demo_node.msg.scan_msg.range_min"]) == [22, 22]  # the == on line 25 is not a second one
    assert {x["source"]["method"] for x in f.values()} == {"regex"}
    assert_contract(list(f.values()))


def test_cpp_file_without_rclcpp_gives_no_fact():
    assert extract_cppnode.extract_cpp_nodes('int main() { create_publisher<T>("x", 1); }', "sdk/a.cpp") == []


# ================================================================ Arduino sketches (regex)

HELPERS_H = src("""
    #ifndef HELPERS_H
    #define HELPERS_H
    const int IN1 = 5;   // left direction
    const int ENA = 26;
    const int MAX_PWM = 255;
    const long BAUD = 115200;
    void stopAll();
    #endif
""")
HELPERS_CPP = src("""
    #include "helpers.h"
    void initPins() {
      pinMode(IN1, OUTPUT);
      pinMode(ENA, OUTPUT);
      Serial.begin(BAUD);
    }
    void stopAll() {
      digitalWrite(IN1, LOW);
      // if (millis() - last > 500) stop();
      analogWrite(ENA, 0);
    }
""")


def sketch_ino(loop_body):
    return src("""
        #include "helpers.h"
        char buf[32];
        void apply(int pwm) {
          analogWrite(ENA, constrain(pwm, 0, MAX_PWM));
        }
        void setup() {
          initPins();
          Serial.println("Ready");
        }
        void loop() {
        """) + loop_body + "}\n"


LOOP_PLAIN = """\
  if (Serial.available()) {
    Serial.readBytesUntil('\\n', buf, sizeof(buf) - 1);
    int pwm;
    if (sscanf(buf, "%d;", &pwm) == 1) {
      apply(pwm);
      Serial.println("OK");
    } else {
      stopAll();
      Serial.println("ERR}");
    }
  }
"""
LOOP_CALLS_TIMED = LOOP_PLAIN.replace("apply(pwm);", "apply(pwm);\n      watchdog();")
TIMED_HELPER = "void watchdog() {\n  if (millis() > 1000) stopAll();\n}\n"


def sketch(loop_body, extra_ino=""):
    return {"fw/fw.ino": sketch_ino(loop_body) + extra_ino, "fw/helpers.h": HELPERS_H, "fw/helpers.cpp": HELPERS_CPP}


def test_ino_time_call_in_a_function_loop_calls_blocks_the_absence():
    facts = by_key(extract_ino.extract_sketch(sketch(LOOP_CALLS_TIMED, TIMED_HELPER)))
    fact = facts["ino.fw.loop.time_based_stop"]
    assert_unresolved(fact, "millis()")
    assert "watchdog" in fact["note"]


def test_ino_time_call_directly_in_loop_blocks_the_absence():
    body = LOOP_PLAIN.replace("int pwm;", "int pwm;\n    unsigned long now = micros();")
    assert_unresolved(by_key(extract_ino.extract_sketch(sketch(body)))["ino.fw.loop.time_based_stop"], "micros()")


def test_ino_timer_anywhere_in_the_sketch_blocks_the_absence():
    extra = "void setupTimer() {\n  hw_timer_t *t = timerBegin(0, 80, true);\n}\n"
    fact = by_key(extract_ino.extract_sketch(sketch(LOOP_PLAIN, extra)))["ino.fw.loop.time_based_stop"]
    assert_unresolved(fact, "timerBegin")


def test_ino_without_time_calls_is_an_inferred_absence_and_comments_do_not_count():
    facts = by_key(extract_ino.extract_sketch(sketch(LOOP_PLAIN)))
    fact = facts["ino.fw.loop.time_based_stop"]
    assert fact["value"] is False and fact["class"] == "inferred"
    assert fact["note"].startswith("absence") and "stopAll" in fact["note"] and "apply" in fact["note"]
    assert lines(fact) == [10, 22] and fact["source"]["path"] == "fw/fw.ino"


def test_ino_pins_serial_format_and_replies():
    facts = by_key(extract_ino.extract_sketch(sketch(LOOP_PLAIN)))
    assert facts["ino.fw.pin.IN1"]["value"] == 5 and lines(facts["ino.fw.pin.IN1"]) == [3, 3]
    assert facts["ino.fw.pin.ENA"]["value"] == 26
    assert facts["ino.fw.const.MAX_PWM"]["value"] == 255  # not used as a pin: not called a pin
    assert "ino.fw.pin.MAX_PWM" not in facts
    baud = facts["ino.fw.serial.baud"]
    assert baud["value"] == 115200 and baud["class"] == "inferred" and "fw/helpers.h:6" in baud["note"]
    assert lines(baud) == [5, 5] and baud["source"]["path"] == "fw/helpers.cpp"
    assert facts["ino.fw.serial.format"]["value"] == "%d;" and lines(facts["ino.fw.serial.format"]) == [14, 14]
    replies = facts["ino.fw.loop.replies"]
    assert replies["value"] == ["OK", "ERR}"] and lines(replies) == [16, 19]  # "Ready" is in setup(), not loop()
    assert {f["source"]["method"] for f in facts.values()} == {"regex"}
    assert_contract(list(facts.values()))


def test_ino_serial_begin_with_unknown_name_is_unresolved():
    files = sketch(LOOP_PLAIN)
    files["fw/helpers.cpp"] = files["fw/helpers.cpp"].replace("Serial.begin(BAUD)", "Serial.begin(rate())")
    assert_unresolved(by_key(extract_ino.extract_sketch(files))["ino.fw.serial.baud"], "rate()")


# ================================================================ extract_repo: dispatch, binding, unique keys


def test_extract_repo_binds_sources_dedupes_keys_and_reports_unparsed_files(tmp_path):
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "package.xml").write_text(PACKAGE_XML)
    (tmp_path / "pkg" / "broken.launch.py").write_text("def generate_launch_description(:\n")
    (tmp_path / "pkg" / "a.launch.py").write_text(LAUNCH)
    (tmp_path / "pkg" / "b").mkdir()
    (tmp_path / "pkg" / "b" / "a.launch.py").write_text(LAUNCH)  # same basename: same keys, later get @line
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "package.xml").write_text(PACKAGE_XML)
    facts, gaps = extract.extract_repo(tmp_path, "demo", "b" * 40)
    keys = [f["key"] for f in facts]
    assert len(keys) == len(set(keys))
    assert "launch.a.launch.py.node.teleop.package" in keys
    assert "launch.a.launch.py.node.teleop.package@12" in keys
    assert not [f for f in facts if f["source"]["path"].startswith(".git")]
    assert all(f["source"]["repo"] == "demo" and f["source"]["commit"] == "b" * 40 for f in facts)
    assert [g for g in gaps if "pkg/broken.launch.py" in g and "not parsed" in g]
    assert [(f["key"], p) for f in facts for p in fact_problems(f)] == []
