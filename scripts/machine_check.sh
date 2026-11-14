#!/usr/bin/env bash
# Machine check gate. Run at the start of a phase on either machine.
#
# Required (anything else = FAIL, stop and report):
#   Ubuntu 24.04, ROS 2 Jazzy, Python 3.12, Node >= 20, pnpm,
#   the repo in the Linux filesystem (never /mnt/*, never OneDrive),
#   a resolvable fleet profile (HIVE_FLEET=laptop|desktop, from the environment or .env).
# Reported, never a failure: kernel, cores, RAM, GPU, and on WSL the [wsl2] memory setting of the
# Windows-side .wslconfig (a warning when none is set).
#
# Test-only overrides, used to show this gate rejecting a bad machine. Any override marks the
# verdict "(TEST OVERRIDES, not evidence)":
#   MACHINE_CHECK_FAKE_OS_VERSION, MACHINE_CHECK_FAKE_ROS_DISTRO, MACHINE_CHECK_FAKE_REPO_PATH,
#   MACHINE_CHECK_FAKE_NODE_VERSION, MACHINE_CHECK_FAKE_PYTHON_VERSION
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/.." && pwd -P)"

fail=0; warn=0; overrides=0
ok()   { echo "ok    $*"; }
bad()  { echo "FAIL  $*"; fail=1; }
note() { echo "WARN  $*"; warn=1; }
info() { echo "info  $*"; }
override() { # override <VAR> <real value> -> echoes the fake value when VAR is set
  local var="$1" real="$2"
  if [ -n "${!var:-}" ]; then echo "${!var}"; else echo "$real"; fi
}
for v in MACHINE_CHECK_FAKE_OS_VERSION MACHINE_CHECK_FAKE_ROS_DISTRO MACHINE_CHECK_FAKE_REPO_PATH \
         MACHINE_CHECK_FAKE_NODE_VERSION MACHINE_CHECK_FAKE_PYTHON_VERSION; do
  if [ -n "${!v:-}" ]; then overrides=1; echo "TEST OVERRIDE  $v=${!v}"; fi
done

set +u
[ -f /opt/ros/jazzy/setup.bash ] && source /opt/ros/jazzy/setup.bash
if ! command -v node >/dev/null 2>&1 && [ -s "$HOME/.nvm/nvm.sh" ]; then source "$HOME/.nvm/nvm.sh"; fi
set -u

echo "== MACHINE CHECK  $(date -Is)  host $(hostname)"

# --- profile ---------------------------------------------------------------------------------------
if profile="$(python3 "$HERE/fleet.py" profile 2>&1)"; then
  ok "active profile: HIVE_FLEET=$profile"
else
  bad "fleet profile not resolvable: $profile"
  profile=""
fi

# --- OS --------------------------------------------------------------------------------------------
echo "\$ lsb_release -a"; lsb_release -a 2>/dev/null
os_id="$(. /etc/os-release && echo "$ID")"
os_version="$(override MACHINE_CHECK_FAKE_OS_VERSION "$(. /etc/os-release && echo "$VERSION_ID")")"
if [ "$os_id" = "ubuntu" ] && [ "$os_version" = "24.04" ]; then ok "Ubuntu 24.04"; else bad "need Ubuntu 24.04, found $os_id $os_version"; fi

echo "\$ uname -r"; kernel="$(uname -r)"; echo "$kernel"
is_wsl=0
case "$kernel" in *[Mm]icrosoft*) is_wsl=1; info "WSL2 kernel" ;; *) info "native kernel" ;; esac
if [ "$profile" = "laptop" ] && [ "$is_wsl" -eq 0 ]; then note "profile laptop on a native kernel (laptop is expected to be WSL2)"; fi
if [ "$profile" = "desktop" ] && [ "$is_wsl" -eq 1 ]; then note "profile desktop under WSL2 (desktop is expected to be native Ubuntu)"; fi

# --- ROS -------------------------------------------------------------------------------------------
ros_distro="$(override MACHINE_CHECK_FAKE_ROS_DISTRO "${ROS_DISTRO:-}")"
echo "ROS_DISTRO=${ros_distro:-unset}"
if [ "$ros_distro" = "jazzy" ]; then ok "ROS 2 Jazzy"; else bad "need ROS 2 Jazzy, found '${ros_distro:-none}'"; fi

# --- toolchain -------------------------------------------------------------------------------------
node_v="$(override MACHINE_CHECK_FAKE_NODE_VERSION "$(node -v 2>/dev/null || true)")"
pnpm_v="$(pnpm -v 2>/dev/null || true)"
py_v="$(override MACHINE_CHECK_FAKE_PYTHON_VERSION "$(python3 -c 'import platform; print(platform.python_version())' 2>/dev/null || true)")"
echo "node=${node_v:-missing}  pnpm=${pnpm_v:-missing}  python=${py_v:-missing}"
node_major="${node_v#v}"; node_major="${node_major%%.*}"
if [[ "$node_major" =~ ^[0-9]+$ ]] && [ "$node_major" -ge 20 ]; then ok "Node $node_v (>= 20)"; else bad "need Node >= 20, found '${node_v:-missing}'"; fi
if [ -n "$pnpm_v" ]; then ok "pnpm $pnpm_v"; else bad "pnpm not found (corepack enable pnpm)"; fi
case "$py_v" in 3.12.*) ok "Python $py_v" ;; *) bad "need Python 3.12, found '${py_v:-missing}'" ;; esac
if [ -x "$REPO/.venv/bin/python" ]; then
  if "$REPO/.venv/bin/python" -c 'import rclpy' 2>/dev/null; then ok ".venv sees rclpy (system site packages)"; else bad ".venv cannot import rclpy (create it with --system-site-packages)"; fi
else
  bad "no .venv in the repo (python3 -m venv --system-site-packages .venv)"
fi

# --- hardware (reported only) ------------------------------------------------------------------------
echo "nproc=$(nproc)"
free -h | sed -n '1,2p'
if command -v nvidia-smi >/dev/null 2>&1 && gpu="$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null)" && [ -n "$gpu" ]; then
  echo "GPU: $gpu"
else
  echo "GPU: none"
fi

# --- repo location -----------------------------------------------------------------------------------
repo_path="$(override MACHINE_CHECK_FAKE_REPO_PATH "$REPO")"
echo "\$ pwd -P   (repo)"; echo "$repo_path"
case "$repo_path" in
  /mnt/*) bad "repo is under /mnt (Windows filesystem)" ;;
  *[Oo]ne[Dd]rive*) bad "repo is under OneDrive" ;;
  *) ok "repo is in the Linux filesystem" ;;
esac

# --- WSL memory cap ----------------------------------------------------------------------------------
if [ "$is_wsl" -eq 1 ]; then
  win_home="$(cd /mnt/c 2>/dev/null && /mnt/c/Windows/System32/cmd.exe /c 'echo %USERPROFILE%' 2>/dev/null | tr -d '\r')"
  wslconfig=""
  [ -n "$win_home" ] && wslconfig="$(wslpath "$win_home" 2>/dev/null)/.wslconfig"
  if [ -n "$wslconfig" ] && [ -f "$wslconfig" ]; then
    mem="$(tr -d '\r' <"$wslconfig" | awk '
      /^[[:space:]]*\[/ { in_wsl2 = (tolower($0) ~ /^[[:space:]]*\[wsl2\]/) }
      in_wsl2 && /^[[:space:]]*memory[[:space:]]*=/ { sub(/^[^=]*=[[:space:]]*/, ""); print; exit }')"
    if [ -n "$mem" ]; then info ".wslconfig [wsl2] memory=$mem"; else note ".wslconfig has no [wsl2] memory setting (WSL defaults to half of host RAM)"; fi
  else
    note "no Windows-side .wslconfig found: no [wsl2] memory setting (WSL defaults to half of host RAM)"
  fi
fi

# --- verdict -----------------------------------------------------------------------------------------
suffix=""
[ "$overrides" -eq 1 ] && suffix=" (TEST OVERRIDES, not evidence)"
[ "$warn" -eq 1 ] && suffix="$suffix (with warnings)"
if [ "$fail" -ne 0 ]; then echo "MACHINE CHECK: FAIL$suffix"; exit 1; fi
echo "MACHINE CHECK: PASS$suffix"
