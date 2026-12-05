"""One instance agent: the ExecuteSkill server of one robot, in the Hive domain.

    ros2 run hive_agent instance --robot <id> [--root <repo>] [--conformance] [--log-dir DIR]

Threads: an rclpy MultiThreadedExecutor (its own thread) owns the action server and the services; one asyncio
loop thread owns the car's AgenticROS session (act/agenticros.py), the read-only peer sessions to the body's
verification sources (A11, act/agenticros.PeerSensing), the health poller and the skill coroutines.
They meet through run_coroutine_threadsafe; a cancel is the skill context's threading.Event plus task.cancel().
The goal callback never calls MCP: it judges the cached health snapshot (core/health.py).

Served, all absolute names under the robot id:
    /<id>/execute_skill   hive_interfaces/action/ExecuteSkill
    /<id>/agent/describe  std_srvs/srv/Trigger           JSON self-model in message
    /<id>/agent/control   hive_interfaces/srv/FleetControl   status | reset | rejection (for the fleet supervisor)
On cancel, timeout_s, an exception, a coordinated reset, a non-success outcome and process exit the instance
sends estop + a zero timed_move before it reports. Exit status: 0 ok, 1 refused (body, profile), 2 usage."""
import argparse
import asyncio
import concurrent.futures
import hashlib
import json
import os
import queue
import signal
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path

from hive_agent.act import agenticros as ar

from . import acceptance, health as hl, outcome as oc, report
from .envelope import parse_envelope
from .runstate import RunState
from .skills import CONFORMANCE_SKILL, REGISTRY, Catalog, SkillContext, conformance_hold

PROFILES = ("laptop", "desktop")
DESCRIBE_SCHEMA = "hive.agent-describe.v1"
RESET_SETTLE_S = 5.0  # as fake_fleet.py's coordinated reset
SAFETY_STOP_TIMEOUT_S = 8.0
CANCEL_GRACE_S = 2.0
FINALIZE_TIMEOUT_S = 45.0  # a skill's cancel finalizer (map_area: one save_map, SAVE_MAP_TIMEOUT_S 30, + margin)
EXIT_GOAL_WAIT_S = 10.0
SPIN_JOIN_TIMEOUT_S = 5.0
PEER_CHECK_S = 2.0  # A11: how often a peer session's server is checked alive (the health poll period)
PEER_RETRY_S = 2.0  # the wait before a peer session that ended or did not start is opened again


# ------------------------------------------------------------------------------- the car side


IMAGE_TYPES = frozenset({"sensor_msgs/msg/Image", "sensor_msgs/msg/CompressedImage"})
CAMERA_INFO_TYPE = "sensor_msgs/msg/CameraInfo"


def body_sensors(body):
    """(sensor id, topic, type) the health poller reads, for every body sensor whose topic and type are known.

    An image sensor is read through a small topic its driver publishes with every frame, never the image itself
    (B4 desktop gate, 2026-12-05): a read is a rosbridge subscription on the car's link, rosbridge keeps its reader
    alive after the unsubscribe, and a real RealSense publishes RELIABLE + TRANSIENT_LOCAL, so one read of the colour
    and the raw depth image made the car send both again over the lab Wi-Fi for the rest of the session and the
    aligned depth perception reads stopped arriving. The small topic: the sensor's own info_topic when the body knows
    it; for the camera, depth.registered_info_topic when the depth registered to it is a stream of its own
    (registered_topic is not depth.topic: an align filter that needs every colour frame); otherwise the image."""
    out = []
    for sensor in body.summary().get("sensors", []):
        sid = sensor["id"]
        topic, mtype = _fact(body, f"{sid}.topic"), _fact(body, f"{sid}.type")
        if topic is not None and mtype is not None:
            out.append((sid,) + _check_topic(body, sid, sensor.get("kind"), topic, mtype))
    return tuple(out)


def _fact(body, key):
    fact = body.facts.get(key)
    return None if fact is None else fact.value


def _check_topic(body, sid, kind, topic, mtype):
    if mtype not in IMAGE_TYPES:
        return topic, mtype
    info = _fact(body, f"{sid}.info_topic")
    if info is None and kind == "camera":
        registered, raw = _fact(body, "depth.registered_topic"), _fact(body, "depth.topic")
        if registered is not None and registered != raw:
            info = _fact(body, "depth.registered_info_topic")
    return (info, CAMERA_INFO_TYPE) if info is not None else (topic, mtype)


def _pose_topic(body, wanted):
    for _, kind, topic, mtype, _ in body.pose_sensors():
        if kind == wanted:
            return topic, mtype
    return None


def localization_topic(body):
    """(topic, type) of the localization state of the body's localization method, None without localization."""
    return _pose_topic(body, "localization")


def track_topic(body):
    """(topic, type) of a tracked body's /hive/track_state (A10), None for any other localization method."""
    return _pose_topic(body, "track")


def publish_allowlist(body):
    """The cmd guard's two inputs, plus the gripper topic when the body has a known one."""
    topic, mtype = body.facts.get("gripper.topic"), body.facts.get("gripper.type")
    if topic is None or mtype is None or topic.value is None or mtype.value is None:
        return ar.publish_allowlist_for(None, None)
    return ar.publish_allowlist_for(topic.value, mtype.value)


def _by_capability(body, skills):
    """B4: the served skills the body does not list but its capabilities give (skills/registry.py
    capability_skills): find_object and pursue_goal on camera + depth + drive with the behaviour primitive."""
    from hive_agent.skills import registry
    return tuple(name for name in registry.capability_skills(body) if name in skills)


def service_allowlist(body):
    """B3: the behaviour node's services (act/behavior.py SERVICES) for a body with the behavior primitive, else none.
    B4: with them the perception node's detect and track (agent/runtime.py SERVICES): the agent's look and approach."""
    from hive_agent.act import behavior
    from hive_agent.agent import runtime
    return {**behavior.SERVICES, **runtime.SERVICES} if "behavior" in body.primitives else {}


def agenticros_server(environ):
    home = environ.get("AGENTICROS_HOME") or str(Path(environ.get("HOME") or Path.home()) / ".hive-agenticros")
    return Path(home) / "synapse" / "packages" / "synapse-claude-code" / "dist" / "index.js"


def default_car_factory(root, robot_id, profile, body, log_dir, environ):
    """A function returning the car's AgenticRos client (an async context manager), from the generated config."""
    root = Path(root).resolve()
    config = root / "agenticros" / "configs" / profile / f"{robot_id}.json"
    spec = ar.server_spec(agenticros_server(environ), config, root, environ)
    allow = publish_allowlist(body)
    services = service_allowlist(body)

    def factory():
        return ar.AgenticRos(robot_id, spec, log_path=Path(log_dir) / f"{robot_id}.agenticros.log",
                             publish_allowlist=allow, service_allowlist=services)
    return factory


def default_peer_factories(root, robot_id, profile, body, log_dir, environ):
    """A11: {source robot id: function returning a read-only PeerSensing session to it}, one per robot the body names
    in verification_sources (file order), each on the source's generated peer config <source>.peer.json."""
    root = Path(root).resolve()
    out = {}
    for source in dict.fromkeys(robot for robot, _ in body.verification_sources):
        spec = ar.server_spec(agenticros_server(environ),
                              root / "agenticros" / "configs" / profile / f"{source}.peer.json", root, environ)
        log_path = Path(log_dir) / f"{robot_id}.peer-{source}.agenticros.log"

        def factory(source=source, spec=spec, log_path=log_path):
            return ar.PeerSensing(source, spec, peer_for=robot_id, log_path=log_path)
        out[source] = factory
    return out


# ------------------------------------------------------------------------------- the instance


class Instance:
    """The ExecuteSkill server of one robot body. start() / shutdown(); see the module docstring."""

    def __init__(self, *, robot_id, body, profile, car_factory, conformance=False, context=None, root=None,
                 logger=None, skills=None, lease=False, peer_factories=None):
        self.robot_id = robot_id
        self.body = body
        self.profile = profile
        self.conformance = bool(conformance)
        # name -> (params check, coroutine function[, precheck (params, health) -> (code, message) | None
        #          [, report (health) -> (param-free precheck, {fleet report list: ids})]])
        self._skills = dict(REGISTRY if skills is None else skills)
        self.catalog = Catalog(body, conformance=self.conformance,
                               implemented={name: entry[0] for name, entry in self._skills.items()},
                               by_capability=_by_capability(body, self._skills),
                               prechecks={name: entry[2] for name, entry in self._skills.items() if len(entry) > 2},
                               reports={name: entry[3] for name, entry in self._skills.items() if len(entry) > 3})
        self._plan_pub = None
        self.state = RunState(location_id=body.parked_at)
        self._car_factory = car_factory
        self._context = context
        self._root = Path(root) if root is not None else None
        self._sensors = body_sensors(body)
        self._guarded = "stop" in body.primitives or "timed_move" in body.primitives
        self._localization = localization_topic(body)
        self._track = track_topic(body)  # A10: a tracked body reads its peer localizer's track state
        self._lease = bool(lease)  # A10: the robot is an observer (some body names it): it reads the lease
        self._seq = ar.SeqSource()
        self._client = None
        # A11: source robot id -> function returning its read-only peer session (default_peer_factories)
        self._peer_factories = dict(peer_factories or {})
        self._peers = {}
        self._capabilities = ()
        self._snapshot = None
        self._exiting = threading.Event()
        self._stop_loop = None
        self._loop = None
        self._loop_thread = None
        self._executor = None
        self._spin_thread = None
        self._node = None
        self._accepted_at = {}
        self._log = logger

    # ------------------------------------------------------------------ lifecycle
    def start(self):
        import rclpy
        from rclpy.action import ActionServer, CancelResponse, GoalResponse
        from rclpy.callback_groups import ReentrantCallbackGroup
        from rclpy.executors import MultiThreadedExecutor
        from hive_interfaces.action import ExecuteSkill
        from hive_interfaces.srv import FleetControl
        from std_srvs.srv import Trigger

        self._ExecuteSkill, self._GoalResponse = ExecuteSkill, GoalResponse
        self._loop = asyncio.new_event_loop()
        self._loop_thread = threading.Thread(target=self._run_loop, name=f"{self.robot_id}-car", daemon=True)
        self._loop_thread.start()
        node = rclpy.create_node("hive_agent_instance", namespace=f"/{self.robot_id}", context=self._context)
        self._node = node
        self._log = self._log or node.get_logger()
        group = ReentrantCallbackGroup()
        self._action = ActionServer(node, ExecuteSkill, f"/{self.robot_id}/execute_skill",
                                    execute_callback=self._execute, goal_callback=self._on_goal,
                                    cancel_callback=lambda _h: CancelResponse.ACCEPT, callback_group=group)
        from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
        from std_msgs.msg import String
        self._String = String
        self._plan_pub = node.create_publisher(
            String, f"/{self.robot_id}/agent/plan",
            QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        node.create_service(Trigger, f"/{self.robot_id}/agent/describe", self._on_describe, callback_group=group)
        node.create_service(FleetControl, f"/{self.robot_id}/agent/control", self._on_control, callback_group=group)
        self._executor = MultiThreadedExecutor(num_threads=6, context=self._context)
        self._executor.add_node(node)
        self._spin_thread = threading.Thread(target=self._spin, name=f"{self.robot_id}-ros", daemon=True)
        self._spin_thread.start()
        self._info(f"instance {self.robot_id} ready: profile {self.profile}, body {self.body.digest[:12]}, "
                   f"conformance {'on' if self.conformance else 'off'}")

    def _spin(self):
        try:
            self._executor.spin()
        except Exception as exc:  # noqa: BLE001 - logged; the main thread sees the thread end
            self._info(f"executor stopped: {exc!r}")

    def spinning(self):
        return self._spin_thread is not None and self._spin_thread.is_alive()

    def shutdown(self):
        """Exit path: end the active goal (it reports exit), send a last stop, close the car, stop ROS."""
        self._exiting.set()
        deadline = time.monotonic() + EXIT_GOAL_WAIT_S
        while self.state.active is not None and time.monotonic() < deadline:
            time.sleep(0.05)
        time.sleep(0.3)  # let the last result reach the action client
        self._info(f"exit stop: {self._safety_stop_sync()}")
        if self._loop is not None and self._stop_loop is not None:
            self._loop.call_soon_threadsafe(self._stop_loop.set)
            self._loop_thread.join(timeout=10.0)
        if self._executor is not None:
            self._executor.shutdown(timeout_sec=2.0)
        if self._spin_thread is not None:
            # the spin thread ends just after the executor's shutdown; a process that exits before it has ended
            # aborts in rclpy ("terminate called without an active exception")
            self._spin_thread.join(timeout=SPIN_JOIN_TIMEOUT_S)
            if self._spin_thread.is_alive():
                self._info(f"the ROS thread did not end within {SPIN_JOIN_TIMEOUT_S:g} s of the executor's shutdown")
        if self._node is not None:
            self._node.destroy_node()

    def _info(self, text):
        if self._log is not None:
            self._log.info(text)

    # ------------------------------------------------------------------ the car loop
    def _run_loop(self):
        asyncio.set_event_loop(self._loop)
        self._stop_loop = asyncio.Event()
        try:
            self._loop.run_until_complete(self._loop_main())
        finally:
            self._loop.close()

    async def _loop_main(self):
        await asyncio.gather(self._car_main(),
                             *(self._peer_main(source, factory) for source, factory in self._peer_factories.items()))

    async def _peer_main(self, source, factory):
        """A11: keep one read-only peer session to a verification source open, restart it when it ends. Skills get
        it through SkillContext.peer, which only reads (act/agenticros.PeerSensing)."""
        while not self._stop_loop.is_set():
            try:
                async with factory() as peer:
                    self._peers[source] = peer
                    while not self._stop_loop.is_set() and peer.pid is not None:
                        await self._wait_stop(PEER_CHECK_S)
            except Exception as exc:  # noqa: BLE001 - the peer is down: report it, retry
                self._info(f"peer session to {source} ended: {exc!r}")
            finally:
                self._peers.pop(source, None)
            await self._wait_stop(PEER_RETRY_S)

    async def _wait_stop(self, seconds):
        try:
            await asyncio.wait_for(self._stop_loop.wait(), seconds)
        except asyncio.TimeoutError:
            pass

    def peer_session(self, source):
        """The running peer session to source, None when it is not up (never a session whose server died)."""
        peer = self._peers.get(source)
        return peer if peer is not None and peer.pid is not None else None

    async def _car_main(self):
        while not self._stop_loop.is_set():
            try:
                async with self._car_factory() as client:
                    self._client = client
                    self._capabilities = await self._capability_ids(client)
                    while not self._stop_loop.is_set() and client.pid is not None:
                        await self._poll(client)
            except Exception as exc:  # noqa: BLE001 - the car is down: report it, retry
                self._info(f"AgenticROS session ended: {exc!r}")
            finally:
                self._client = None
            await self._poll(None)

    async def _capability_ids(self, client):
        try:
            return tuple(sorted(cap.id for cap in await client.capabilities()))
        except Exception as exc:  # noqa: BLE001
            self._info(f"capabilities not read: {exc!r}")
            return ()

    async def _poll(self, client):
        self._snapshot = await hl.poll_once(client, self._sensors, guarded=self._guarded,
                                            localization=self._localization, lease=self._lease,
                                            track=self._track)
        try:
            await asyncio.wait_for(self._stop_loop.wait(), hl.POLL_PERIOD_S)
        except asyncio.TimeoutError:
            pass

    def health_view(self):
        """The cached health at this moment, with the beliefs (A11: pick/place prechecks judge them)."""
        view = hl.evaluate(self._snapshot, time.monotonic(), shutting_down=self._exiting.is_set())
        return replace(view, beliefs=self.state.beliefs())

    def _health_json(self):
        view, snap = self.health_view(), self._snapshot
        return {"problems": list(view.problems), "guard_mode": view.guard_mode,
                "snapshot": None if snap is None else snap.as_dict(time.monotonic())}

    def _publish_plan(self, plan):
        """A step plan (JSON mapping) on /<robot_id>/agent/plan (std_msgs/String, transient local)."""
        if self._plan_pub is None:
            return
        msg = self._String()
        msg.data = json.dumps(plan, sort_keys=True)
        self._plan_pub.publish(msg)

    async def _safety_stop(self):
        client = self._client
        if not self._guarded:
            return "not needed: no guarded base"
        if client is None or client.pid is None:
            return "not sent: no AgenticROS server"
        parts = []
        if "stop" in self.body.primitives:
            parts.append(await _attempt("estop", client.estop()))
        if "timed_move" in self.body.primitives:
            msg = ar.timed_move_message(0.0, 0.0, 0.1, self._seq.next())
            parts.append(await _attempt("zero timed_move",
                                        client.publish(ar.GUARD_TIMED_TOPIC, ar.GUARD_TIMED_TYPE, msg)))
        return "; ".join(parts)

    def _safety_stop_sync(self):
        if self._loop is None or not self._loop.is_running():
            return "not sent: car loop not running"
        try:
            return asyncio.run_coroutine_threadsafe(self._safety_stop(), self._loop).result(SAFETY_STOP_TIMEOUT_S)
        except Exception as exc:  # noqa: BLE001
            return f"failed: {type(exc).__name__}"

    # ------------------------------------------------------------------ goals
    def _on_goal(self, goal):
        fields = acceptance.GoalFields(goal.run_id, goal.attempt_id, goal.robot_id, goal.skill, goal.envelope_json)
        view = self.health_view()

        def decide(run):  # under the run lock: the beliefs a skill set before this goal are the ones judged
            return acceptance.decide(fields, robot_id=self.robot_id, run=run, catalog=self.catalog,
                                     health=replace(view, beliefs=self.state.beliefs()))
        rejection = self.state.admit(goal.attempt_id, decide)
        if rejection is not None:
            self._info(f"reject {goal.attempt_id}: {rejection.code} {rejection.message}")
            return self._GoalResponse.REJECT
        self._accepted_at[goal.attempt_id] = time.monotonic()
        return self._GoalResponse.ACCEPT

    def _feedback(self, handle, phase, progress):
        fb = self._ExecuteSkill.Feedback()
        fb.run_id, fb.attempt_id = handle.request.run_id, handle.request.attempt_id
        fb.phase, fb.progress = phase, float(progress)
        handle.publish_feedback(fb)

    def _execute(self, handle):
        req = handle.request
        try:
            try:
                env = parse_envelope(req.envelope_json)
                started = self._accepted_at.pop(req.attempt_id, time.monotonic())
                outcome = self._run(handle, env, started)
            except Exception as exc:  # noqa: BLE001 - never leave a goal without a terminal state
                self._info(f"{req.attempt_id}: agent error {exc!r}")
                outcome = oc.with_safety_stop(oc.from_exception(exc, effect_possible=True), self._safety_stop_sync())
            return self._finish(handle, outcome)
        finally:
            self.state.finish(req.attempt_id)

    def _skill_fn(self, skill):
        if skill == CONFORMANCE_SKILL and skill not in self.body.skills:
            return conformance_hold
        return self._skills[skill][1]

    def _run(self, handle, env, started):
        generation = self.state.generation
        deadline = started + env.timeout_s
        self._feedback(handle, "accepted", 0.0)
        progress = queue.SimpleQueue()
        ctx = SkillContext(progress=progress.put, client=self._client, attempt_id=env.attempt_id, run_id=env.run_id,
                           publish_plan=self._publish_plan, health=self._health_json, beliefs=self.state.beliefs,
                           set_location=self.state.set_location, next_seq=self._seq.next, peer=self.peer_session,
                           set_carried=self.state.set_carried)
        future = asyncio.run_coroutine_threadsafe(self._skill_fn(env.skill)(ctx, dict(env.params)), self._loop)
        reason, outcome = None, None
        while outcome is None and reason is None:
            self._drain(progress, handle)
            try:
                outcome = future.result(timeout=0.02)
            except concurrent.futures.TimeoutError:
                reason = self._interruption(handle, generation, deadline)
            except concurrent.futures.CancelledError:
                reason = self._interruption(handle, generation, deadline) or "cancel"
            except Exception as exc:  # noqa: BLE001 - a skill error is an outcome, never a crash
                outcome = oc.from_exception(exc, effect_possible=ctx.effect_possible)
        self._drain(progress, handle)
        if reason is not None:
            ctx.cancel_event.set()
            future.cancel()
            outcome = self._after_cancel(future, reason, ctx)
        if reason is not None or outcome.status != "succeeded":
            outcome = oc.with_safety_stop(outcome, self._safety_stop_sync())
        if reason == "cancel" and ctx.on_interrupt is not None:
            outcome = self._finalize(ctx, reason, outcome, generation)
        return outcome

    def _finalize(self, ctx, reason, outcome, generation):
        """The skill's cancel finalizer, after the safety stop: its keys join the result and never replace one the
        outcome has. It ends early on a reset or an exit (neither waits for it); an error is result.finalize_error."""
        end = time.monotonic() + FINALIZE_TIMEOUT_S
        try:
            fut = asyncio.run_coroutine_threadsafe(ctx.on_interrupt(reason), self._loop)
        except Exception as exc:  # noqa: BLE001 - no loop: nothing to finalize with
            return replace(outcome, result={**outcome.result, "finalize_error": f"{type(exc).__name__}: {exc}"[:240]})
        while not fut.done():
            if self._exiting.is_set() or self.state.generation != generation or time.monotonic() > end:
                fut.cancel()
                extra = {"finalize_error": "the finalizer did not end in time (or a reset / exit came first)"}
                return replace(outcome, result={**extra, **outcome.result})
            concurrent.futures.wait([fut], timeout=0.05)
        try:
            extra = fut.result()
            if not isinstance(extra, dict):
                raise TypeError(f"the finalizer returned {type(extra).__name__}, not a dict")
        except BaseException as exc:  # noqa: BLE001 - a finalizer error never changes the outcome's status
            extra = {"finalize_error": f"{type(exc).__name__}: {exc}"[:240]}
        return replace(outcome, result={**extra, **outcome.result})

    def _interruption(self, handle, generation, deadline):
        if handle.is_cancel_requested:
            return "cancel"
        if self.state.generation != generation:
            return "reset"
        if self._exiting.is_set():
            return "exit"
        if time.monotonic() >= deadline:
            return "timeout"
        return None

    def _after_cancel(self, future, reason, ctx):
        """A skill that finished anyway (its commit point passed) keeps its outcome; else the interruption's."""
        try:
            result = future.result(timeout=CANCEL_GRACE_S)
        except Exception:  # noqa: BLE001 - cancelled, timed out or raised while stopping
            return oc.interrupted(reason, effect_possible=ctx.effect_possible)
        return result if isinstance(result, oc.Outcome) else oc.interrupted(reason, effect_possible=True)

    def _drain(self, progress, handle):
        while True:
            try:
                value = progress.get_nowait()
            except queue.Empty:
                return
            self._feedback(handle, "running", value)

    def _finish(self, handle, outcome):
        call = oc.terminal_call(outcome.status, handle.is_cancel_requested)
        getattr(handle, call)()
        res = self._ExecuteSkill.Result()
        res.run_id, res.attempt_id = handle.request.run_id, handle.request.attempt_id
        for name, value in oc.result_fields(outcome, self.body.digest).items():
            setattr(res, name, value)
        self._info(f"{handle.request.attempt_id}: {outcome.status} ({call})")
        return res

    # ------------------------------------------------------------------ services
    def served_skills(self):
        """The body's skills this core implements (the fleet report's skills): never conformance_hold."""
        return sorted(name for name in self.catalog.skills() if self.catalog.implemented(name))

    def capabilities(self, view=None):
        """The A9 fleet report block of this robot (core/report.py), judged on the cached health (view)."""
        return report.capabilities(self.served_skills(), catalog=self.catalog,
                                   health=self.health_view() if view is None else view)

    def status(self):
        view = self.health_view()
        beliefs = self.state.beliefs()
        healthy = view.ok and view.guard_mode != "override"
        detail = "ok" if view.ok else "not_ready: " + "; ".join(view.problems)
        return {"robot_id": self.robot_id, "location_id": beliefs["location_id"], "health": detail,
                "available": healthy, "carried_object": beliefs["carried_object"],
                "current_attempt_id": self.state.active, "battery_measured": False,
                "capabilities": self.capabilities(view)}

    def reset(self, run_id):
        if not isinstance(run_id, str) or not run_id:
            raise ValueError("reset needs a non-empty run_id")
        self.state.begin_reset()
        deadline = time.monotonic() + RESET_SETTLE_S
        while self.state.active is not None and time.monotonic() < deadline:
            time.sleep(0.02)
        settled = self.state.active is None
        stop = self._safety_stop_sync()
        self.state.complete_reset(run_id)
        self._info(f"reset to {run_id} settled={settled} stop: {stop}")
        return {"run_id": run_id, "settled": settled}

    def _on_control(self, request, response):
        try:
            args = json.loads(request.args_json or "{}")
            if not isinstance(args, dict):
                raise ValueError("args_json must be a JSON object")
            if request.command == "status":
                result = self.status()
            elif request.command == "reset":
                result = self.reset(args.get("run_id"))
            elif request.command == "rejection":
                result = self.state.rejection(str(args.get("attempt_id", "")))
            else:
                raise ValueError(f"unknown command {request.command}")
            response.ok, response.result_json = True, json.dumps(result)
        except Exception as exc:  # noqa: BLE001
            response.ok, response.result_json = False, json.dumps({"error": f"{type(exc).__name__}: {exc}"})
        return response

    def describe(self):
        now = time.monotonic()
        snap = self._snapshot
        client = self._client
        return {
            "schema": DESCRIBE_SCHEMA, "robot_id": self.robot_id, "profile": self.profile,
            "body_digest": self.body.digest, "body": self.body.summary(),
            "conformance_enabled": self.conformance,
            "agenticros": {"server_running": client is not None and client.pid is not None,
                           "capabilities": list(self._capabilities),
                           "peers": {source: {"server_running": self.peer_session(source) is not None}
                                     for source in self._peer_factories}},
            "health": {"problems": list(self.health_view().problems),
                       "snapshot": None if snap is None else snap.as_dict(now)},
            "run": {"run_id": self.state.run_id, "current_attempt_id": self.state.active},
            "knowledge": self._knowledge(),
        }

    def _knowledge(self):
        """The interface manifest this instance's knowledge rests on (no knowledge index exists yet)."""
        kind = "emulated" if self.profile == "laptop" else "observed"
        path = None if self._root is None else self._root / "knowledge" / kind / f"{self.robot_id}.json"
        digest = hashlib.sha256(path.read_bytes()).hexdigest() if path is not None and path.is_file() else None
        return {"index_version": None, "manifest": f"knowledge/{kind}/{self.robot_id}.json",
                "manifest_sha256": digest}

    def _on_describe(self, _request, response):
        try:
            response.success, response.message = True, json.dumps(self.describe())
        except Exception as exc:  # noqa: BLE001
            response.success, response.message = False, f"{type(exc).__name__}: {exc}"
        return response


async def _attempt(what, call):
    try:
        await call
    except Exception as exc:  # noqa: BLE001
        return f"{what} failed: {getattr(exc, 'code', type(exc).__name__)}"
    return f"{what} sent"


# ------------------------------------------------------------------------------- main


def resolve_profile(environ, root):
    """HIVE_FLEET from the environment, else from <root>/.env; never guessed."""
    value = environ.get("HIVE_FLEET")
    env_file = Path(root) / ".env"
    if not value and env_file.is_file():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith("HIVE_FLEET="):
                value = line.split("=", 1)[1].strip().strip("'\"")
    if value not in PROFILES:
        raise ValueError(f"HIVE_FLEET must be laptop or desktop (environment or {env_file}), got {value!r}")
    return value


def _parser():
    parser = argparse.ArgumentParser(prog="instance", description="HIVE instance agent of one robot.")
    parser.add_argument("--robot", required=True, help="robot id (robots/<id>.yaml)")
    parser.add_argument("--root", help="the agent repo (robots/, agenticros/configs/); default $HIVE_AGENT_ROOT, "
                                       "else the working directory when it holds robots/<id>.yaml")
    parser.add_argument("--conformance", action="store_true", help="enable the conformance skill conformance_hold")
    parser.add_argument("--log-dir", help="directory for the AgenticROS call log (default <root>/runs/agent)")
    return parser


def resolve_root(arg, environ, cwd, robot_id):
    """The agent repo: --root, else $HIVE_AGENT_ROOT, else cwd when it holds robots/<robot_id>.yaml; else None."""
    for given in (arg, environ.get("HIVE_AGENT_ROOT")):
        if given:
            return Path(given)
    cwd = Path(cwd)
    return cwd if (cwd / "robots" / f"{robot_id}.yaml").is_file() else None


def main(argv=None, environ=None):
    environ = os.environ if environ is None else environ
    args = _parser().parse_args(argv)
    args.root = resolve_root(args.root, environ, Path.cwd(), args.robot)
    if args.root is None:
        print(f"instance: no agent repo: pass --root, set HIVE_AGENT_ROOT, or run from a directory holding "
              f"robots/{args.robot}.yaml", file=sys.stderr)
        return 2
    domain = environ.get("ROS_DOMAIN_ID", "")
    if not domain.isdigit():
        print(f"instance: ROS_DOMAIN_ID must be set to the Hive domain, got {domain!r}", file=sys.stderr)
        return 2
    from hive_agent.body import BodyLoadError, load_body

    root = Path(args.root).resolve()
    try:
        profile = resolve_profile(environ, root)
        body = load_body(root / "robots", args.robot, profile)
    except (ValueError, BodyLoadError) as exc:
        print(f"instance: {exc}", file=sys.stderr)
        return 1
    log_dir = Path(args.log_dir or root / "runs" / "agent")
    log_dir.mkdir(parents=True, exist_ok=True)
    print(f"instance {args.robot}: profile {profile}, body_digest {body.digest}", flush=True)
    from hive_agent.body.loader import tracked_by
    tracked = tracked_by(root / "robots", args.robot)
    if tracked:
        print(f"instance {args.robot}: observer of {', '.join(tracked)}: reads /hive/observer_lease", flush=True)
    return _serve(args, root, profile, body, log_dir, environ, lease=bool(tracked))


def skill_table(root, robot_id, profile, body, environ):
    """The skills this instance serves (hive_agent.skills.registry), with the LLM configuration from the environment
    or <root>/.env (a malformed one is reported and left out: every choice is then the deterministic fallback)."""
    from hive_agent.llm import client as llm
    from hive_agent.skills import base, registry

    try:
        config = llm_chain(environ, root)
    except llm.LlmError as exc:
        print(f"instance {robot_id}: LLM configuration refused ({exc}); recoveries use the deterministic fallback",
              file=sys.stderr)
        config = None
    print(f"instance {robot_id}: LLM {'configured: endpoints ' + config.describe() if config else 'not configured'}",
          flush=True)
    env = base.SkillEnv(robot_id=robot_id, body=body, profile=profile, root=Path(root), llm_config=config)
    return registry.table(env)


def llm_chain(environ, root):
    """B4.1: the model endpoint chain (hive_agent.llm.client.load_config) from the environment or <root>/.env, with
    the policy wait agent.llm_wait_max_s; None when no endpoint is set, LlmError for a malformed setting."""
    from hive_agent.llm import client as llm
    from hive_agent.policy import load_policy, policy_path

    return llm.load_config(environ, Path(root) / ".env",
                           wait_max_s=load_policy(policy_path(root)).value("agent.llm_wait_max_s"))


def _serve(args, root, profile, body, log_dir, environ, lease=False):
    import rclpy
    from rclpy.signals import SignalHandlerOptions

    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    rclpy.init(args=None, signal_handler_options=SignalHandlerOptions.NO)
    factory = default_car_factory(root, args.robot, profile, body, log_dir, environ)
    peers = default_peer_factories(root, args.robot, profile, body, log_dir, environ)
    inst = Instance(robot_id=args.robot, body=body, profile=profile, car_factory=factory,
                    conformance=args.conformance, root=root, skills=skill_table(root, args.robot, profile, body, environ),
                    lease=lease, peer_factories=peers)
    try:
        inst.start()
        while not stop.wait(0.2) and inst.spinning():
            pass
    finally:
        inst.shutdown()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
