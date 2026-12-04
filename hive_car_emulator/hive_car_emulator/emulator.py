"""The emulator process: one World, one rclpy Context per ROS domain, one executor thread per context.

    python -m hive_car_emulator.world --config <config.json> [--seed N]

"One world, three cars": every car of the config (COMMON contract 1) gets its own context in its own ROS
domain with the nodes of car_ros.py; one more context in the control domain carries the control node
(control.py, test scripts only). One thread steps the world on the wall clock with a fixed dt, catching up
after a stall but never more than MAX_CATCH_UP_S at once. Domain ids come from the config, never from
literals here.

rclpy's own signal handling only covers the default context, which this process never uses: run() handles
SIGINT / SIGTERM itself, shuts every context down and joins every thread. An exception in any thread is
logged and ends the process with status 1; the emulator never goes on half-dead. Everything this process
prints and publishes is emulated: it is not a car and never reads as one.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

import numpy as np
import rclpy
from rclpy.context import Context
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor

from hive_car_emulator import control
from hive_car_emulator.car_ros import CarInterface, sim_time
from hive_car_emulator.faults import FaultRegistry
from hive_car_emulator.world import ConfigError, World

STEP_DT = 0.01
# A real car keeps moving while its host stalls, so the world catches a stall up in full, to this bound: with
# 0.25 s, a 1.1 s stall of this process on the laptop (2026-11-22) froze a spinning car for ~0.85 s while the
# scan stamps went on, and ICP odometry's constant-velocity guess put it ~0.6 rad off (KNOWN_FLAKES.md).
MAX_CATCH_UP_S = 2.0
DOMAIN_ID_MAX = 232  # the highest ROS domain id DDS can map to UDP ports
JOIN_TIMEOUT_S = 5.0
GIT_TIMEOUT_S = 10.0
MANUAL_PUBLISHER = "manual_publisher"
_STOP = threading.Event()


def steps_due(now: float, next_due: float, dt: float, max_s: float) -> tuple:
    """(world steps to take now, the time the next step is due).

    One step per dt that has passed since next_due, the one due right now included. A backlog longer than
    max_s (a stall) is cut to max_s worth of steps and the schedule restarts from `now`: simulated time
    then lags the wall clock instead of racing to catch up.
    """
    if now < next_due:
        return 0, next_due
    steps = int((now - next_due) / dt + 1e-9) + 1
    limit = round(max_s / dt)
    if steps > limit:
        return limit, now + dt
    return steps, next_due + steps * dt


def _request_stop(_signum=None, _frame=None) -> None:
    """SIGINT / SIGTERM handler of run()."""
    _STOP.set()


def _domain_id(value, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= DOMAIN_ID_MAX:
        raise ValueError(f"{what} must be an integer 0..{DOMAIN_ID_MAX} (a ROS domain id), got {value!r}")
    return value


def _domains(config: dict) -> tuple:
    """({car id: domain id}, control domain id); ValueError when two contexts would share a domain."""
    cars = {car["id"]: _domain_id(car.get("domain_id"), f"car {car['id']!r}: domain_id") for car in config["cars"]}
    by_domain = {}
    for car, domain in cars.items():
        by_domain = {**by_domain, domain: by_domain.get(domain, ()) + (car,)}
    for domain, ids in by_domain.items():
        if len(ids) > 1:
            raise ValueError(f"domain_id {domain} is used by more than one car ({', '.join(ids)}); every emulated "
                             "car needs its own ROS domain")
    control_domain = _domain_id(config.get("control_domain_id"), "control_domain_id")
    if control_domain in by_domain:
        raise ValueError(f"control_domain_id {control_domain} is also a car domain ({by_domain[control_domain][0]}); "
                         "the control channel must stay out of reach of anything in a car domain")
    return cars, control_domain


class _Domain:
    """One rclpy context in one ROS domain and the executor that serves its nodes. B3: plus a second executor
    for a car's camera node, so a frame being rendered never holds up the drive bridge's /cmd_vel callback (seen:
    a 0.5 s guard move applied for 0.33-0.57 s while one executor served both)."""

    def __init__(self, name: str, domain_id: int):
        self.name, self.domain_id = name, domain_id
        self.context = Context()
        rclpy.init(context=self.context, domain_id=domain_id, args=[])
        self.executor = SingleThreadedExecutor(context=self.context)
        self.camera_executor = SingleThreadedExecutor(context=self.context)


class Emulator:
    """The world, its faults and the ROS side of every car. start() and stop() are called once each."""

    def __init__(self, config: dict, seed: int = 0, on_failure=None):
        """ConfigError / ValueError for a config that cannot run; no ROS work happens before start()."""
        self.world = World(config, seed)
        if seed < 0:
            raise ValueError(f"seed must be an integer >= 0, got {seed!r}")
        self.faults = FaultRegistry()
        self.failure = None
        self._car_domains, self._control_domain = _domains(config)
        self._on_failure = on_failure
        self._stop = threading.Event()
        self._failure_lock = threading.Lock()
        self._domains, self._threads, self._interfaces = (), (), {}
        self._started = False

    # ----------------------------------------------------------------- life cycle

    def start(self) -> None:
        """Create every context and node, then start the executor threads and the step thread."""
        if self._started:
            raise RuntimeError("this emulator was already started; build a new one")
        self._started = True
        try:
            for index, (car, domain_id) in enumerate(self._car_domains.items()):
                domain = self._open(car, domain_id)
                rng = np.random.default_rng([self.world.seed, index])
                interface = CarInterface(self.world, self.faults, car, domain.context, domain.executor, rng,
                                         camera_executor=domain.camera_executor)
                self._interfaces = {**self._interfaces, car: interface}
            control_domain = self._open("control", self._control_domain)
            control_domain.executor.add_node(control.create_node(control_domain.context, self))
        except Exception:
            self._shutdown_contexts()
            raise
        for domain in self._domains:
            self._spawn(domain.name, domain.executor.spin)
            if domain.name in self._car_domains:
                self._spawn(f"{domain.name}-camera", domain.camera_executor.spin)
        self._spawn("step", self._step_loop)

    def stop(self) -> None:
        """Stop stepping, shut every context down, join every thread, destroy the cars' nodes (idempotent)."""
        self._stop.set()
        step = [thread for thread in self._threads if thread.name == "step"]
        for thread in step:
            thread.join(JOIN_TIMEOUT_S)
        self._shutdown_contexts()
        for thread in self._threads:
            thread.join(JOIN_TIMEOUT_S)
        stuck = [thread.name for thread in self._threads if thread.is_alive()]
        if stuck:
            self._record(f"thread {', '.join(stuck)} did not stop within {JOIN_TIMEOUT_S:.0f} s")
            return
        for interface in self._interfaces.values():
            interface.destroy()
        self._interfaces, self._threads, self._domains = {}, (), ()

    def _open(self, name: str, domain_id: int) -> _Domain:
        domain = _Domain(name, domain_id)
        self._domains = self._domains + (domain,)
        return domain

    def _shutdown_contexts(self) -> None:
        for domain in self._domains:
            domain.context.try_shutdown()

    def _spawn(self, name: str, target) -> None:
        thread = threading.Thread(target=self._guarded, args=(name, target), name=name, daemon=True)
        self._threads = self._threads + (thread,)
        thread.start()

    def _guarded(self, name: str, target) -> None:
        """Run one thread's work; anything it raises while the emulator runs is a failure of the emulator."""
        try:
            target()
        except ExternalShutdownException:
            pass
        except Exception as exc:  # noqa: BLE001 - every failure of a thread must end the process
            if self._stop.is_set():
                return  # a callback cut short by the shutdown of its context
            self._record(f"thread {name} failed: {type(exc).__name__}: {exc}", traceback.format_exc())
            if self._on_failure is not None:
                self._on_failure()

    def _record(self, text: str, detail: str = "") -> None:
        with self._failure_lock:
            if self.failure is None:
                self.failure = text
        print(f"emulator: {text}\n{detail}".rstrip(), file=sys.stderr, flush=True)

    def _step_loop(self) -> None:
        next_due = time.monotonic()
        while not self._stop.is_set():
            steps, next_due = steps_due(time.monotonic(), next_due, STEP_DT, MAX_CATCH_UP_S)
            for _ in range(steps):
                self.world.step(STEP_DT)
            if steps:
                self.faults_ended(self.faults.expire(sim_time(self.world)))
            self._stop.wait(max(0.0, next_due - time.monotonic()))

    # ----------------------------------------------------------------- what control.py needs

    def reset_cars(self) -> None:
        for interface in self._interfaces.values():
            interface.reset()

    def fault_started(self, fault) -> None:
        if fault.name == MANUAL_PUBLISHER:
            self._interfaces[fault.car].start_manual_publisher(fault)

    def faults_ended(self, faults) -> None:
        """The node of an ended manual_publisher goes, unless the fault was started again in the meantime."""
        now = sim_time(self.world) if faults else 0.0
        for fault in faults:
            if fault.name == MANUAL_PUBLISHER and self.faults.active(MANUAL_PUBLISHER, fault.car, now) is None:
                self._interfaces[fault.car].stop_manual_publisher()

    def bridges(self) -> dict:
        return {car: interface.bridge_state() for car, interface in self._interfaces.items()}

    def lidar_motors(self) -> dict:
        motors = {car: interface.lidar_motor() for car, interface in self._interfaces.items()}
        return {car: on for car, on in motors.items() if on is not None}

    # ----------------------------------------------------------------- provenance

    def describe(self) -> list:
        """One entry per car, in config order: (id, domain id, what it serves as 'sub:/x', 'pub:/y', 'srv:/z')."""
        return [(car, self._car_domains[car], interface.served()) for car, interface in self._interfaces.items()]

    @property
    def control_domain_id(self) -> int:
        return self._control_domain


def _git(directory: Path, *arguments) -> str | None:
    try:
        result = subprocess.run(["git", "-C", str(directory), *arguments], capture_output=True, text=True,
                                timeout=GIT_TIMEOUT_S, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return result.stdout if result.returncode == 0 else None


def provenance(package: Path) -> tuple:
    """(short commit, 'yes' / 'no') of the checkout holding `package`; 'unknown' where git cannot say."""
    head, status = _git(package, "rev-parse", "--short", "HEAD"), _git(package, "status", "--porcelain")
    commit = head.strip() if head and head.strip() else "unknown"
    dirty = "unknown" if status is None else ("yes" if status.strip() else "no")
    return commit, dirty


def start_line(emulator: Emulator, seed: int) -> str:
    """The one line the process prints when it is up: who it is, which code runs, what each car serves."""
    package = Path(__file__).resolve().parent
    commit, dirty = provenance(package)
    cars = [f"car {car} domain={domain} serves {' '.join(served)}" for car, domain, served in emulator.describe()]
    head = (f"emulator: emulated cars up (not hardware) pid={os.getpid()} package={package} git={commit} "
            f"dirty={dirty} rmw={rclpy.get_rmw_implementation_identifier()} seed={seed} "
            f"control_domain={emulator.control_domain_id}")
    return " | ".join([head] + cars)


def _load(path: str) -> dict:
    try:
        text = Path(path).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ValueError(f"cannot read config {path}: {exc}") from exc
    try:
        return json.loads(text)
    except ValueError as exc:
        raise ValueError(f"config {path} is not valid JSON ({exc}); write it with scripts/emulator_config.py") from exc


def run(argv=None) -> int:
    """Run the emulator until SIGINT / SIGTERM (status 0) or until one of its threads fails (status 1)."""
    parser = argparse.ArgumentParser(prog="python -m hive_car_emulator.world",
                                     description="The emulated cars of the laptop profile (not hardware).")
    parser.add_argument("--config", required=True, help="emulator config JSON (scripts/emulator_config.py --out)")
    parser.add_argument("--seed", type=int, default=0, help="seed of the emulated sensors' noise (default 0)")
    args = parser.parse_args(argv)
    try:
        emulator = Emulator(_load(args.config), seed=args.seed, on_failure=_STOP.set)
    except (ConfigError, ValueError, TypeError) as exc:
        print(f"emulator: refused: {exc}", file=sys.stderr)
        return 1
    _STOP.clear()
    previous = {number: signal.signal(number, _request_stop) for number in (signal.SIGINT, signal.SIGTERM)}
    try:
        emulator.start()
        print(start_line(emulator, args.seed), flush=True)
        _STOP.wait()
    except ConfigError as exc:
        print(f"emulator: refused: {exc}", file=sys.stderr)
        return 1
    finally:
        emulator.stop()
        for number, handler in previous.items():
            signal.signal(number, handler)
    if emulator.failure is not None:
        print(f"emulator: emulated cars stopped after a failure: {emulator.failure}", file=sys.stderr, flush=True)
        return 1
    print(f"emulator: emulated cars down pid={os.getpid()}", flush=True)
    return 0
