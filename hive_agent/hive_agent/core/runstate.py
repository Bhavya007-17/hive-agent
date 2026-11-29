"""The run state of one instance: the current run, attempts seen in it, stored rejections, the active attempt,
and the physical beliefs a coordinated reset keeps (carried object, last location). Thread-safe."""
import threading

from .acceptance import RunView


class RunState:
    def __init__(self, location_id=None):
        self._lock = threading.RLock()
        self._run_id = ""
        self._generation = 0
        self._seen = set()
        self._rejections = {}
        self._active = None
        self._beliefs = {"carried_object": None, "location_id": location_id}

    @property
    def generation(self):
        with self._lock:
            return self._generation

    @property
    def run_id(self):
        with self._lock:
            return self._run_id

    @property
    def active(self):
        with self._lock:
            return self._active

    def beliefs(self):
        with self._lock:
            return dict(self._beliefs)

    def set_location(self, location_id):
        """The location belief: a Hive location id the robot verifiably reached, or None (unknown)."""
        if location_id is not None and not (isinstance(location_id, str) and location_id):
            raise ValueError(f"location_id {location_id!r} is not a location id or None")
        with self._lock:
            self._beliefs = {**self._beliefs, "location_id": location_id}

    def set_carried(self, object_id):
        """The carried belief (A11): the object id a verifier showed held, or None once one showed it released."""
        if object_id is not None and not (isinstance(object_id, str) and object_id):
            raise ValueError(f"object_id {object_id!r} is not an object id or None")
        with self._lock:
            self._beliefs = {**self._beliefs, "carried_object": object_id}

    def admit(self, attempt_id, decide):
        """Run decide(RunView) under the lock: store its Rejection, or mark attempt_id seen and active."""
        with self._lock:
            rejection = decide(RunView(self._run_id, frozenset(self._seen), self._active))
            if rejection is not None:
                self._rejections[attempt_id] = rejection.as_dict()
                return rejection
            self._seen.add(attempt_id)
            self._active = attempt_id
            return None

    def finish(self, attempt_id):
        with self._lock:
            if self._active == attempt_id:
                self._active = None

    def rejection(self, attempt_id):
        with self._lock:
            return dict(self._rejections.get(attempt_id, {}))

    def begin_reset(self):
        """Bump the generation: a running attempt sees it and ends as reset. Returns the new generation."""
        with self._lock:
            self._generation += 1
            return self._generation

    def complete_reset(self, run_id):
        """Adopt run_id; forget attempts and rejections; keep the physical beliefs."""
        with self._lock:
            self._run_id = run_id
            self._seen.clear()
            self._rejections.clear()
            self._active = None
