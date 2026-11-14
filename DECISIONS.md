# Decisions

One line per non-obvious choice. Newest at the bottom. Format: date, phase, the choice, why.

- 2026-11-14 A0: The phase is filed as "A0". The pasted text has no phase id; A0 is inferred from its references to A0E, A1 and D0.
- 2026-11-14 A0: `docs/FABLE_PROMPTS.md` holds only the text pasted so far (preamble + A0), verbatim. No full plan file was found on this machine, and no phase is written from memory.
- 2026-11-14 A0: hive is checked out detached at `ec1df83` (tip of `exec` on this date). `bootstrap_ws.sh` reports a pin mismatch and fails; it never moves an existing checkout.
- 2026-11-14 A0: colcon gets explicit base paths (`src/hive/ros`, `src/agent`) in `build_ws.sh`. Hive's own `ros/build.sh` copies packages into `<ws>/src`, which would duplicate them next to `src/hive/ros` in this layout.
- 2026-11-14 A0: `knowledge/COLCON_IGNORE` is tracked so the car repos under `knowledge/cache/` can never be built by colcon (rule 4). `.venv/` and `runs/` carry the same marker.
- 2026-11-14 A0: The Python venv is `.venv` in the repo root, created with `--system-site-packages`. colcon builds run with the system python and refuse to run inside an active venv.
- 2026-11-14 A0: Car domain ids are 91/92/93 (last two digits of the rosbridge ports 9091-9093). They are provisional: no domain id is declared in the car repos. They avoid 77 (Hive), 99 (emulator control) and 42 (this laptop's `~/.bashrc` default).
- 2026-11-14 A0: Unfilled desktop robots are `ip: null` + `placeholder: true`. `fleet.py env` refuses a placeholder, so a provisional domain id is never used against a real car (rule 8).
- 2026-11-14 A0: `HIVE_FLEET` comes from the environment, else from `.env`. It is never inferred from the machine; `machine_check.sh` only warns when profile and kernel type disagree, because emulator tests may run on the desktop (rule 12).
- 2026-11-14 A0: On the laptop profile `fleet_env.sh` unsets `ROS_STATIC_PEERS`, so a value left in the shell by other work cannot leak into an emulated car's domain.
- 2026-11-14 A0: The baseline verdict is read from `check.mjs --json`, because `check.mjs` exits 0 when checks fail. The gate also requires a patched core (`patch != none`, patch file present in hive) built from the pinned Synapse commit.
- 2026-11-14 A0: "No execute_skill servers" is only claimed after a positive control: the same `ros2 action list` showed the three servers while the fleet ran. A second, daemon-free view (`ros2 topic list --no-daemon --include-hidden-topics`, the `_action/status` topics) must agree. Graph query errors fail the gate instead of reading as an empty list.
- 2026-11-14 A0: `hive_baseline.sh` refuses to start the fake fleet when any execute_skill server already exists in domain 77 (rule 10).
- 2026-11-14 A0: `hive_baseline.sh` replaces the Hive-domain ros2 daemon at its start (start, stop, start) and leaves it running at its end; every ros2 CLI call is under `timeout`. On the laptop a ros2 CLI call with no daemon hangs for minutes (KNOWN_FLAKES.md); no ros2 CLI failure is discarded, because a swallowed error would read as an empty list.
- 2026-11-14 A0: The laptop's WSL networking mode (`mirrored`, set for other work) is left as it is. The dropped-connect behaviour is worked around in scripts, not by changing `.wslconfig`.
- 2026-11-14 A0: The unpatched `@corebrum/core` used to show the baseline gate failing is built into `runs/scratch/core-unpatched` from the local `ext/synapse` clone. The patched core is built exactly as "Run it" says, into `~/.hive-bridge/core`.
- 2026-11-14 A0: Laptop system setup done for "Run it": `ros-jazzy-rosbridge-suite` and `tree` installed with apt as root (`wsl -u root`, since sudo asks for a password); pnpm 9.15.4 activated through corepack (the version in Synapse's `packageManager`).
- 2026-11-14 A0: The LLM probe speaks the OpenAI-compatible API (`/models`, `/chat/completions` with `response_format: json_schema`, strict). It uses only the standard library and `jsonschema`, has no default model, and accepts an optional `HIVE_AGENT_LLM_EXTRA_BODY` for servers that need extra fields (hive sends `chat_template_kwargs` to its vLLM).
- 2026-11-14 A0: The probe's pass needs a correct answer (a fixed sum), not only schema-valid JSON, so a server that ignores the prompt does not pass.
- 2026-11-14 A0: `HIVE_AGENT_LLM_EXTRA_BODY` may add fields or tune sampling but is refused when it sets `model`, `messages`, `response_format` or `stream`; otherwise the probe could print one model and test another.
- 2026-11-14 A0: The probe does not follow HTTP redirects (urllib would forward the Authorization header) and redacts the key before truncating any text it prints.
- 2026-11-14 A0: Code reads the fleet files only through `scripts/fleet.py` (`robot_env`) or `fleet_env.sh`. Reading `fleet.desktop.yaml` directly would pick up a placeholder's provisional domain id as if it were real.
- 2026-11-14 A0: `fleet.py` refuses duplicate YAML keys (PyYAML keeps the last one silently) and unknown keys, so a typo in a fleet file cannot pass unseen.
- 2026-11-14 A0: `fleet_env.sh`, when sourced, evals only the exact line shapes `fleet.py` may print, and changes the caller's shell only after everything resolved.
