"""Phase B2 perception node of one camera robot, on the agent machine in the car's ROS domain.

    python -m hive_car_stack.perception_node --params runs/perception/<stamp>/<robot_id>/perception-params.json

(scripts/perception_up.sh builds the params with scripts/perception_params.py and starts it.) At start it sets the
camera driver's runtime parameters of the params' `driver` block in order (rcl_interfaces SetParameters on
<node>/set_parameters; rule 4), logging each answer, and exits 1 when one is refused. Then:

    subscribes   colour (camera.topic), the registered depth and its camera_info: best effort, depth 1 (newest)
    publishes    /hive/perception/state   std_msgs/String JSON (hive.perception-state.v1) at state_hz; at every
                 processed frame while a track is followed; B3: with the visual odometry's state (vo: ok, lost,
                 inliers) from /hive/vo/odom_info; relays the colour, depth and camera_info it receives to
                 params vo.relay (the odometry reads them there: one copy of the camera over the car's Wi-Fi)
    serves       /hive/perception/detect  hive_interfaces/srv/FleetControl: command "detect",
                                          args_json {"query": "red box"} -> ok, result_json (hive.perception-detect.v1)
                 /hive/perception/track   hive_interfaces/srv/FleetControl: command "start" args_json {"id": "d3-0"}
                                          | command "stop" -> ok, result_json (the track state)
                 /hive/perception/describe  hive_interfaces/srv/FleetControl: command "describe", args_json
                                          {"query": "red box", "id_prefix": "d3"} (both optional) -> ok, result_json
                                          (hive.perception-describe.v1: a vision model's words about that detect
                                          answer's colour frame, else the newest; text None and error when there
                                          is no model or it failed). On a node and executor of their own, in a
                                          thread of their own: the model's second never holds up the frames

The logic is hive_agent.perception.core (pure). A refused request answers ok false with {"error": ...}.
"""
import argparse
import json
import sys
import threading
import time

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

NODE_NAME = "hive_perception"
DESCRIBE_NODE_NAME = "hive_perception_describe"
DESCRIBE_ARGS = ("query", "id_prefix")
SENSOR_QOS = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=1, reliability=ReliabilityPolicy.BEST_EFFORT,
                        durability=DurabilityPolicy.VOLATILE)
# B3: the relay offers RELIABLE (keep last 5): it then matches a reliable reader as well as a best-effort one (rtabmap's
# rgbd_odometry subscribed reliable and never matched a best-effort relay on the laptop); keep-last never blocks.
RELAY_QOS = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=5, reliability=ReliabilityPolicy.RELIABLE,
                       durability=DurabilityPolicy.VOLATILE)
DRIVER_WAIT_S = 15.0
DRIVER_CALL_S = 90.0   # B4 desktop gate: the car's driver answered after 5-70 s over the lab Wi-Fi


def stamp_of(header) -> float:
    return header.stamp.sec + header.stamp.nanosec * 1e-9


def parameter_msg(name, value):
    from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
    pv = ParameterValue()
    if isinstance(value, bool):
        pv.type, pv.bool_value = ParameterType.PARAMETER_BOOL, value
    elif isinstance(value, int):
        pv.type, pv.integer_value = ParameterType.PARAMETER_INTEGER, value
    elif isinstance(value, float):
        pv.type, pv.double_value = ParameterType.PARAMETER_DOUBLE, value
    else:
        pv.type, pv.string_value = ParameterType.PARAMETER_STRING, str(value)
    return Parameter(name=name, value=pv)


def parameter_value(msg):
    """The Python value of an rcl_interfaces ParameterValue (bool, int, float, str), None when not set."""
    from rcl_interfaces.msg import ParameterType
    return {ParameterType.PARAMETER_BOOL: lambda: msg.bool_value,
            ParameterType.PARAMETER_INTEGER: lambda: msg.integer_value,
            ParameterType.PARAMETER_DOUBLE: lambda: msg.double_value,
            ParameterType.PARAMETER_STRING: lambda: msg.string_value}.get(msg.type, lambda: None)()


def drive_steps(steps, settle_s, set_param, get_param, sleep, log, node_name) -> bool:
    """The driver steps in order, paced: set one, read it back, wait settle_s, then the next. True when every step
    was accepted and read back. set_param(name, value) -> (answered, successful, reason); get_param(name) ->
    (answered, value). A step without an answer, refused or read back different stops the sequence: the driver
    dropped or did not take it (B2: steps sent back to back dropped the camera car's RealSense; paced, they applied)."""
    for i, (name, value) in enumerate(steps):
        answered, successful, reason = set_param(name, value)
        if not answered:
            log(f"driver: set {name} {value!r}: no answer within {DRIVER_CALL_S:g} s (the driver dropped?)")
            return False
        log(f"driver: set {node_name} {name} {value!r}: successful={successful} reason={reason!r}")
        if not successful:
            return False
        answered, got = get_param(name)
        if not answered:
            log(f"driver: read back {name}: no answer within {DRIVER_CALL_S:g} s (the driver dropped?)")
            return False
        if got != value:
            log(f"driver: read back {name} = {got!r}, not {value!r}: the driver did not take it")
            return False
        if i < len(steps) - 1:
            sleep(settle_s)
    return True


def apply_driver(node, driver, log) -> bool:
    """Set each driver step in order, paced by the driver file's settle_s, each read back; True when all applied.
    Logs every answer."""
    from rcl_interfaces.srv import GetParameters, SetParameters
    service = f"{driver['node']}/set_parameters"
    setter = node.create_client(SetParameters, service)
    getter = node.create_client(GetParameters, f"{driver['node']}/get_parameters")
    if not setter.wait_for_service(timeout_sec=DRIVER_WAIT_S):
        log(f"driver: {service} did not answer within {DRIVER_WAIT_S:g} s: the camera driver is not running")
        return False

    def call(client, request):
        future = client.call_async(request)
        end = time.monotonic() + DRIVER_CALL_S
        while not future.done() and time.monotonic() < end:
            rclpy.spin_until_future_complete(node, future, timeout_sec=0.2)
        return future.result() if future.done() else None

    def set_param(name, value):
        answer = call(setter, SetParameters.Request(parameters=[parameter_msg(name, value)]))
        if answer is None:
            return False, False, None
        return True, answer.results[0].successful, answer.results[0].reason

    def get_param(name):
        answer = call(getter, GetParameters.Request(names=[name]))
        if answer is None or not answer.values:
            return False, None
        return True, parameter_value(answer.values[0])

    log(f"driver: {len(driver['steps'])} steps on {driver['node']}, {driver['settle_s']:g} s apart")
    ok = drive_steps(driver["steps"], driver["settle_s"], set_param, get_param, time.sleep, log, driver["node"])
    node.destroy_client(setter)
    node.destroy_client(getter)
    return ok


class PerceptionNode:
    def __init__(self, params, core, node, describe_node=None):
        from hive_interfaces.srv import FleetControl
        from sensor_msgs.msg import CameraInfo, Image
        from std_msgs.msg import String
        from hive_agent.perception.core import decode_image
        self.params, self.core, self.node = params, core, node
        self._decode, self._String = decode_image, String
        topics, services = params["topics"], params["services"]
        node.create_subscription(Image, topics["color"], self._on_color, SENSOR_QOS)
        node.create_subscription(Image, topics["depth"], self._on_depth, SENSOR_QOS)
        node.create_subscription(CameraInfo, topics["info"], self._on_info, SENSOR_QOS)
        self.state_pub = node.create_publisher(String, topics["state"], 10)
        vo = params.get("vo") or {}
        relay = vo.get("relay") or {}
        # B3: the frames as received, for the odometry on this machine (one Wi-Fi copy; perception_params RELAY)
        self._relay = {kind: node.create_publisher(CameraInfo if kind == "info" else Image, topic, RELAY_QOS)
                       for kind, topic in relay.items()}
        if vo.get("odom_info"):  # B3: the visual odometry's info, for the state's vo block
            try:
                from rtabmap_msgs.msg import OdomInfo
            except ImportError:
                node.get_logger().warning("rtabmap_msgs is not installed: no vo block in the state")
            else:
                node.create_subscription(OdomInfo, vo["odom_info"], self._on_vo, SENSOR_QOS)
        node.create_service(FleetControl, services["detect"], self._on_detect)
        node.create_service(FleetControl, services["track"], self._on_track)
        if describe_node is not None and services.get("describe"):   # a vision model's second, off the frame executor
            describe_node.create_service(FleetControl, services["describe"], self._on_describe)
        self._new = threading.Event()
        self._stop = threading.Event()
        self._worker = threading.Thread(target=self._run, name="perception", daemon=True)

    def start(self):
        self._worker.start()

    def stop(self):
        self._stop.set()
        self._new.set()
        self._worker.join(timeout=5.0)

    # --- frames
    def _relay_out(self, kind, msg):
        pub = self._relay.get(kind)
        if pub is not None:
            pub.publish(msg)

    def _on_color(self, msg):
        self._relay_out("color", msg)
        rgb = self._decode(msg.data, msg.encoding, msg.width, msg.height, msg.step, bool(msg.is_bigendian))
        if self.core.on_color(stamp_of(msg.header), rgb):
            self._new.set()

    def _on_depth(self, msg):
        self._relay_out("depth", msg)
        raw = self._decode(msg.data, msg.encoding, msg.width, msg.height, msg.step, bool(msg.is_bigendian))
        if self.core.on_depth(stamp_of(msg.header), raw):
            self._new.set()

    def _on_vo(self, msg):
        self.core.on_vo(stamp_of(msg.header), msg.lost, msg.inliers, msg.matches, msg.features)

    def _on_info(self, msg):
        self._relay_out("info", msg)
        self.core.on_info(msg.width, msg.height, list(msg.k), msg.header.frame_id)

    # --- worker: tracking at frame rate, state at state_hz (every frame while tracking)
    def _run(self):
        period = 1.0 / float(self.params["state_hz"])
        due = time.monotonic()
        while not self._stop.is_set():
            fresh = self._new.wait(timeout=max(0.0, due - time.monotonic()))
            self._new.clear()
            if self._stop.is_set():
                break
            try:
                if fresh:
                    self.core.step_track()
                now = time.monotonic()
                tracking = fresh and self.core.tracking()
                if tracking or now >= due:
                    # on a fixed schedule (not "period after the last"), so frame jitter does not lower the rate
                    due = due + period if now - due < period else now + period
                    self.state_pub.publish(self._String(data=json.dumps(self.core.state())))
            except Exception as exc:  # a frame must never kill the node; the state says what broke
                self.node.get_logger().error(f"perception step failed: {type(exc).__name__}: {exc}")
                err = {"schema": "hive.perception-state.v1", "stamp": round(time.time(), 3),
                       "robot_id": self.params["robot_id"], "error": f"{type(exc).__name__}: {exc}"}
                self.state_pub.publish(self._String(data=json.dumps(err)))

    # --- services
    @staticmethod
    def _answer(response, ok, body):
        response.ok, response.result_json = ok, json.dumps(body)
        return response

    def _args(self, request):
        args = json.loads(request.args_json) if request.args_json.strip() else {}
        if not isinstance(args, dict):
            raise ValueError("args_json must be a JSON object")
        return args

    def _on_detect(self, request, response):
        try:
            if request.command != "detect":
                raise ValueError(f"command must be 'detect', got {request.command!r}")
            args = self._args(request)
            result = self.core.detect(args.get("query"))
        except Exception as exc:
            return self._answer(response, False, {"error": f"{type(exc).__name__}: {exc}"})
        self.node.get_logger().info(
            f"detect {result['query']!r}: {len(result['detections'])} passed, {len(result['rejected'])} rejected, "
            f"{result['latency_ms']} ms [{result['backend']}{' EMULATED' if result['emulated'] else ''}]")
        return self._answer(response, True, result)

    def _on_describe(self, request, response):
        try:
            if request.command != "describe":
                raise ValueError(f"command must be 'describe', got {request.command!r}")
            args = self._args(request)
            unknown = sorted(set(args) - set(DESCRIBE_ARGS))
            if unknown:
                raise ValueError(f"unknown args {unknown}: describe takes {', '.join(DESCRIBE_ARGS)}")
            result = self.core.describe(args.get("query"), args.get("id_prefix"))
        except Exception as exc:
            return self._answer(response, False, {"error": f"{type(exc).__name__}: {exc}"})
        said = (result["text"] or "")[:160].replace("\n", " | ")
        self.node.get_logger().info(
            f"describe {result['id_prefix'] or 'newest'} frame {result['frame_stamp']}: {result['latency_ms']} ms "
            f"[{result['model']}] {said or 'NO SCENE: ' + str(result['error'])}")
        return self._answer(response, True, result)

    def _on_track(self, request, response):
        try:
            if request.command == "start":
                body = self.core.track_start(self._args(request).get("id"))
            elif request.command == "stop":
                body = self.core.track_stop()
            else:
                raise ValueError(f"command must be 'start' or 'stop', got {request.command!r}")
        except Exception as exc:
            return self._answer(response, False, {"error": f"{type(exc).__name__}: {exc}"})
        self._new.set()
        return self._answer(response, True, body)


def make_detector(params):
    from hive_agent.perception.detector import make_detector as make
    b = params["backend"]
    return make(b["name"], params["profile"], weights=b.get("weights"), min_score=b.get("min_score"),
                text_score=b.get("text_score"), min_area_px=b.get("min_area_px"), s_min=b.get("s_min"),
                device="cuda")


def make_vlm(params):
    """The vision model of params' vlm block (describe.OllamaVlm), None without one."""
    v = params.get("vlm")
    if not v:
        return None
    from hive_agent.perception.describe import OllamaVlm
    return OllamaVlm(v["model"], v["url"], timeout_s=v["timeout_s"], max_tokens=v["max_tokens"], num_ctx=v["num_ctx"],
                     keep_alive_s=v["keep_alive_s"])


def warm_vlm(core, timeout_s, log):
    """Load the vision model before the first look needs it (a cold load takes seconds); a failure is logged only:
    every description reports its own error."""
    t0 = time.monotonic()
    ok, why = core.warm_scene_model(timeout_s)
    log(f"vision model {core.vlm.model}: {'ready' if ok else 'NOT ready: ' + str(why)} after "
        f"{time.monotonic() - t0:.2f} s")


def spin_quietly(executor, log):
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except Exception as exc:  # noqa: BLE001 - the frames' executor and the other services go on
        log(f"describe executor stopped: {type(exc).__name__}: {exc}")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="perception_node")
    parser.add_argument("--params", required=True)
    args = parser.parse_args(argv)
    with open(args.params, encoding="utf-8") as f:
        params = json.load(f)
    from hive_agent.perception.core import PerceptionCore
    rclpy.init(args=[])
    node = rclpy.create_node(NODE_NAME)
    log = node.get_logger().info
    b = params["backend"]
    log(f"{params['robot_id']} ({params['profile']}): detector {b['name']}"
        f"{' (EMULATED: laptop only, every result labelled emulated)' if b['emulated'] else ''} {b.get('weights') or ''}")
    if params.get("driver"):
        log(f"driver: {len(params['driver']['steps'])} runtime parameters from {params['driver']['file']} "
            f"({params['driver']['evidence']})")
        if not apply_driver(node, params["driver"], log):
            node.get_logger().error("driver parameters not applied: perception does not start")
            node.destroy_node()
            rclpy.shutdown()
            return 1
    else:
        log("driver: no runtime parameters on this profile")
    detector = make_detector(params)
    t0 = time.monotonic()
    image = params["image"]
    detector.detect(np.zeros((image["height"], image["width"], 3), np.uint8), "object")   # load / warm the model
    log(f"detector ready in {time.monotonic() - t0:.2f} s")
    vlm = make_vlm(params)
    log(f"vision model {vlm.model} at {vlm.url} (scene descriptions: a hint, not a measurement; policy "
        f"perception.describe.*)" if vlm is not None else "vision model: none on this profile (no scene descriptions)")
    core = PerceptionCore(params, detector, vlm=vlm)
    describe_node = rclpy.create_node(DESCRIBE_NODE_NAME) if params["services"].get("describe") else None
    perception = PerceptionNode(params, core, node, describe_node)
    # One thread (B2, measured on the desktop over Fast DDS): a bare subscriber received colour and aligned depth at
    # 15 Hz each (age 0.10-0.14 s) with a single-threaded executor and at about 4.3 Hz with MultiThreadedExecutor(6).
    # A detect (10-140 ms) runs inline; best-effort depth-1 subscriptions keep the newest frame meanwhile. The
    # tracker and the state run on the node's worker thread.
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    describe_executor = None
    if describe_node is not None:   # its own executor and thread: a description never holds up the frames
        describe_executor = SingleThreadedExecutor()
        describe_executor.add_node(describe_node)
        threading.Thread(target=spin_quietly, args=(describe_executor, node.get_logger().error), name="describe",
                         daemon=True).start()
    if vlm is not None:
        threading.Thread(target=warm_vlm, args=(core, params["vlm"]["warm_timeout_s"], log), name="vlm-warm",
                         daemon=True).start()
    perception.start()   # rclpy's own SIGINT / SIGTERM handlers end executor.spin()
    log(f"up: {params['topics']['state']}, {params['services']['detect']}, {params['services']['track']}"
        f"{', ' + params['services']['describe'] if describe_node is not None else ''}; colour "
        f"{params['topics']['color']}, depth {params['topics']['depth']}, info {params['topics']['info']}")
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        perception.stop()
        if describe_executor is not None:
            describe_executor.shutdown(timeout_sec=1.0)
            describe_node.destroy_node()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
