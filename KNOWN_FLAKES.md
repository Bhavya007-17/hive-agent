# Known flakes

A result that passed and failed on the same code and the same inputs goes here: date, profile, the
command, what was seen, how often, and what is suspected. A flake is never retried into a pass
without an entry.

| Date | Profile | Command | Seen | Rate | Suspected cause |
|---|---|---|---|---|---|
| 2026-11-14 | laptop | `ros2 action list`, `ros2 daemon status`, `ros2 daemon stop` in a domain with no ros2 daemon running | Hangs about 145 s, then `TimeoutError: [Errno 110] Connection timed out` from `is_daemon_running`. With a daemon running the same commands take 0.5 s. | Every time the daemon port is cold; not when the daemon stopped a moment ago. | Not a ROS fault. WSL2 `networkingMode=mirrored`: a connect from WSL to a closed localhost port outside the ephemeral range is dropped, not refused (seen on 11588, 9090, 9091, 8790; ephemeral ports are refused at once). ros2cli only handles "refused". Workaround in our scripts: `ros2 daemon start` first (it binds, it does not probe), every ros2 CLI call under `timeout`, daemon left running. |
