#!/usr/bin/env bash
# Patched AgenticROS (Corebrum Synapse) MCP server, built outside the pinned checkout, with a verify gate.
#
#   agenticros/build.sh                full build: fresh copy of the pin, HIVE core patch v1, then this repo's
#                                      agent patch v2 (agenticros/patches/), pnpm install, builds, stamp, verify
#   agenticros/build.sh --verify-only  verify an existing build (no network, no build)
#
# Output: $AGENTICROS_HOME (default ~/.hive-agenticros) = synapse/ (the built copy), build.json (the stamp),
# build.log. Nothing is ever written inside $SYNAPSE or $HIVE.
# Patch v2 (A6) makes mission_cancel reach an in-flight external action goal: the goal is sent and canceled under its
# own rosbridge id, and run_mission takes a caller-supplied mission_id. See the patch header.
# AGENTICROS_UNPATCHED=1 builds WITHOUT the patches, loudly, to show that the verify step rejects such a build. It
# is refused, before anything is removed, unless AGENTICROS_HOME is given explicitly and lies outside the default
# home (neither equal to it, inside it, nor around it): the unpatched fixture can never replace the real build.
# Ends with "AGENTICROS BUILD: OK" (exit 0) or "AGENTICROS BUILD: FAIL" (exit 1); a usage error exits 2.
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
HOME_GIVEN="${AGENTICROS_HOME:-}"  # pins.sh fills in the default; whether a home was given is decided here
DEFAULT_HOME="$HOME/.hive-agenticros"
# shellcheck source=scripts/pins.sh
source "$ROOT/scripts/pins.sh"

PATCH_NAME="corebrum-core-rosbridge-actions.v1.patch"
PATCH_FILE="$HIVE/bridge/patches/$PATCH_NAME"
AGENT_PATCH_NAME="hive-agent-external-actions.v2.patch"
AGENT_PATCH_FILE="$ROOT/agenticros/patches/$AGENT_PATCH_NAME"
# What patch v2 leaves in the built output (verify): the goal id of an external action, the caller's mission_id.
AGENT_PATCH_MARKS=("packages/core/dist/external-capability.js:hive_goal_"
                   "packages/synapse-claude-code/dist/tools.js:requestedId")
COPY="$AGENTICROS_HOME/synapse"
STAMP="$AGENTICROS_HOME/build.json"
LOG="$AGENTICROS_HOME/build.log"
# Build order = workspace dependency order of @corebrum/claude-code (package directory : package name).
PACKAGES=(core:@corebrum/core ros-camera:@corebrum/ros-camera object-detection:@corebrum/object-detection
          synapse-claude-code:@corebrum/claude-code)
REQUIRED_TOOLS=(ros2_publish ros2_subscribe_once ros2_camera_snapshot ros2_estop run_mission mission_cancel
                ros2_list_capabilities)
KNOWN_TSC_ERROR="error TS2307: Cannot find module 'node-datachannel'"
# Install environment. ROS_DISTRO=jazzy makes rclnodejs take its bundled prebuilt jazzy-noble binary instead of
# compiling against a ROS that is not sourced; onnxruntime-node skips its CUDA provider download (CPU use is
# unchanged). Both are recorded in the stamp.
INSTALL_ENV=(ROS_DISTRO=jazzy ONNXRUNTIME_NODE_INSTALL=skip ONNXRUNTIME_NODE_INSTALL_CUDA=skip)

PIN_FULL=""
PATCH_STAMP_FILE=""
PATCH_STAMP_SHA=""
AGENT_PATCH_STAMP_FILE=""
AGENT_PATCH_STAMP_SHA=""
VERIFY_FAILED=0

say() { echo "[agenticros] $*"; }
verdict() { echo "AGENTICROS BUILD: $1"; }
die() { say "$*"; verdict FAIL; exit 1; }
usage() { echo "usage: agenticros/build.sh [--verify-only]" >&2; exit 2; }

need_node() {
  if ! command -v node >/dev/null 2>&1 && [ -s "$HOME/.nvm/nvm.sh" ]; then
    set +u; source "$HOME/.nvm/nvm.sh"; set -u
  fi
  command -v node >/dev/null 2>&1 || die "node not found: install it with nvm (scripts source ~/.nvm/nvm.sh)"
}

# disjoint <a> <b>: neither path is the other one or lies inside it.
disjoint() {
  local a b
  a="$(realpath -m "$1")"; b="$(realpath -m "$2")"
  case "$a/" in "$b"/*) return 1 ;; esac
  case "$b/" in "$a"/*) return 1 ;; esac
  return 0
}

# logged <command...>: run it, show its output and append it to the build log; returns its exit status.
logged() { "$@" 2>&1 | tee -a "$LOG"; return "${PIPESTATUS[0]}"; }

# The full commit id of the pin; the literal pin when the checkout does not know it.
resolve_pin() {
  git --no-optional-locks -C "$SYNAPSE" rev-parse --verify --quiet "${SYNAPSE_COMMIT}^{commit}" 2>/dev/null \
    || echo "$SYNAPSE_COMMIT"
}

# dist_missing <package dir>: the dist/*.js that a src/*.ts should have produced and did not.
dist_missing() {
  local pkg="$1" f rel
  while IFS= read -r f; do
    rel="${f#src/}"
    [ -f "$pkg/dist/${rel%.ts}.js" ] || echo "dist/${rel%.ts}.js"
  done < <(cd "$pkg" && find src -type f -name '*.ts' ! -name '*.d.ts' | sort)
}

# ---------------------------------------------------------------------------------------------------------
# build steps 1-6
# ---------------------------------------------------------------------------------------------------------

# The unpatched fixture is built only into a scratch home that was named explicitly, never into the default one.
step_fixture_guard() {
  case "${AGENTICROS_UNPATCHED:-0}" in
    0) return 0 ;;
    1) ;;
    *) die "AGENTICROS_UNPATCHED must be 0 or 1, got '${AGENTICROS_UNPATCHED}'" ;;
  esac
  [ -n "$HOME_GIVEN" ] || die "AGENTICROS_UNPATCHED=1 refused: set AGENTICROS_HOME to a scratch directory;" \
    "the unpatched fixture is never built into the default $DEFAULT_HOME"
  disjoint "$HOME_GIVEN" "$DEFAULT_HOME" || die "AGENTICROS_UNPATCHED=1 refused: AGENTICROS_HOME=$HOME_GIVEN is" \
    "the default $DEFAULT_HOME, inside it or around it; use a scratch directory elsewhere"
}

step_pin() {
  local d head
  for d in "$SYNAPSE" "$HIVE"; do
    disjoint "$COPY" "$d" || die "AGENTICROS_HOME=$AGENTICROS_HOME overlaps $d: the pinned checkouts are never written"
  done
  say "1/7 pin: $SYNAPSE must be at $SYNAPSE_COMMIT"
  PIN_FULL="$(git --no-optional-locks -C "$SYNAPSE" rev-parse --verify --quiet "${SYNAPSE_COMMIT}^{commit}")" \
    || die "pin $SYNAPSE_COMMIT is not a commit of $SYNAPSE"
  head="$(git --no-optional-locks -C "$SYNAPSE" rev-parse HEAD)" || die "$SYNAPSE is not a git checkout"
  [ "$head" = "$PIN_FULL" ] || die "$SYNAPSE is at $head, the pin is $PIN_FULL: put the checkout back on the pin"
  [ -f "$PATCH_FILE" ] || die "patch not found: $PATCH_FILE (is $HIVE at $HIVE_COMMIT?)"
  [ -f "$AGENT_PATCH_FILE" ] || die "patch not found: $AGENT_PATCH_FILE"
  command -v pnpm >/dev/null 2>&1 || die "pnpm not found on PATH (it comes with the nvm node)"
}

step_copy() {
  say "2/7 fresh copy of $PIN_FULL at $COPY"
  rm -rf "$COPY" "$STAMP" || die "cannot remove the previous build in $AGENTICROS_HOME"
  mkdir -p "$AGENTICROS_HOME" && : > "$LOG" || die "cannot write to $AGENTICROS_HOME"
  git clone --quiet --no-hardlinks "$SYNAPSE" "$COPY" >>"$LOG" 2>&1 || die "git clone of $SYNAPSE failed; see $LOG"
  git -c advice.detachedHead=false -C "$COPY" checkout --quiet --detach "$PIN_FULL" >>"$LOG" 2>&1 \
    || die "checkout of $PIN_FULL failed in the copy; see $LOG"
  [ "$(git -C "$COPY" rev-parse HEAD)" = "$PIN_FULL" ] || die "the copy is not at $PIN_FULL"
}

step_patch() {
  if [ "${AGENTICROS_UNPATCHED:-0}" = "1" ]; then
    echo "################################################################################"
    echo "# AGENTICROS_UNPATCHED=1: building WITHOUT the HIVE core patch (falsification   #"
    echo "# fixture only). The verify step below must reject this build.                  #"
    echo "################################################################################"
    return
  fi
  say "3/7 patch $PATCH_NAME in packages/core of the copy"
  command -v patch >/dev/null 2>&1 || die "patch(1) not found"
  (cd "$COPY/packages/core" && logged patch -p1 --forward --batch -r - <"$PATCH_FILE") \
    || die "the patch does not apply cleanly to the pinned core; the build is never done without it"
  grep -q goalId "$COPY/packages/core/src/transport/rosbridge/actions.ts" \
    || die "the patch applied but the source does not carry it"
  PATCH_STAMP_FILE="$PATCH_NAME"
  PATCH_STAMP_SHA="$(sha256sum "$PATCH_FILE" | cut -d' ' -f1)"
  say "3/7 patch $AGENT_PATCH_NAME at the root of the copy (after v1, whose goalId it uses)"
  (cd "$COPY" && logged patch -p1 --forward --batch -r - <"$AGENT_PATCH_FILE") \
    || die "the agent patch v2 does not apply cleanly after v1; the build is never done without it"
  grep -q 'hive_goal_' "$COPY/packages/core/src/external-capability.ts" \
    && grep -q requestedId "$COPY/packages/synapse-claude-code/src/tools.ts" \
    || die "patch v2 applied but the sources do not carry it"
  AGENT_PATCH_STAMP_FILE="$AGENT_PATCH_NAME"
  AGENT_PATCH_STAMP_SHA="$(sha256sum "$AGENT_PATCH_FILE" | cut -d' ' -f1)"
}

step_install() {
  local registry code
  case "${AGENTICROS_OFFLINE:-0}" in
    0) ;;
    1)
      # Same frozen lockfile, packages only from the local pnpm store (no registry): pnpm fails on any package the
      # store lacks, so nothing is assembled by hand. Recorded in the stamp (install.offline).
      say "4/7 pnpm install --frozen-lockfile --offline (AGENTICROS_OFFLINE=1: from the local store $(pnpm store path))"
      (cd "$COPY" && logged env -u AMENT_PREFIX_PATH -u COLCON_PREFIX_PATH "${INSTALL_ENV[@]}" \
          pnpm install --frozen-lockfile --offline --reporter=append-only --filter "@corebrum/claude-code...") \
        || die "offline pnpm install failed (the local store lacks a package?); see $LOG"
      return ;;
    *) die "AGENTICROS_OFFLINE must be 0 or 1, got '${AGENTICROS_OFFLINE}'" ;;
  esac
  registry="$(pnpm config get registry 2>/dev/null)"
  case "$registry" in http*) ;; *) registry="https://registry.npmjs.org/" ;; esac
  code="$(curl -sSI -o /dev/null -m 25 --connect-timeout 10 -w '%{http_code}' "${registry%/}/zod" 2>/dev/null)"
  [ "$code" = "200" ] || die "npm registry $registry is not reachable (HTTP ${code:-none}):" \
    "stop here, do not assemble node_modules by hand"
  say "4/7 pnpm install --frozen-lockfile for @corebrum/claude-code and the workspace packages it needs"
  (cd "$COPY" && logged env -u AMENT_PREFIX_PATH -u COLCON_PREFIX_PATH "${INSTALL_ENV[@]}" \
      pnpm install --frozen-lockfile --reporter=append-only --filter "@corebrum/claude-code...") \
    || die "pnpm install failed; see $LOG"
}

step_build() {
  local entry dir name out errs bad miss rc
  for entry in "${PACKAGES[@]}"; do
    dir="${entry%%:*}"; name="${entry#*:}"
    say "5/7 pnpm --filter $name build"
    out="$(mktemp)"
    (cd "$COPY" && pnpm --filter "$name" build) >"$out" 2>&1; rc=$?
    cat "$out"; cat "$out" >>"$LOG"
    if [ "$rc" -ne 0 ]; then
      errs="$(grep -E 'error TS[0-9]+' "$out" || true)"
      bad="$(printf '%s\n' "$errs" | grep -vF "$KNOWN_TSC_ERROR" | grep . || true)"
      rm -f "$out"
      if [ -z "$errs" ] || [ -n "$bad" ]; then die "$name did not build (exit $rc); see $LOG"; fi
      say "5/7 $name: tsc reports only the known harmless TS2307 (node-datachannel, optional WebRTC dependency)"
    else
      rm -f "$out"
    fi
    miss="$(dist_missing "$COPY/packages/$dir")"
    [ -z "$miss" ] || die "$name: dist/ is incomplete, missing $(printf '%s\n' "$miss" | head -5 | tr '\n' ' ')"
    [ -f "$COPY/packages/$dir/dist/index.js" ] || die "$name: dist/index.js is missing"
  done
}

step_stamp() {
  local dirs=() entry
  for entry in "${PACKAGES[@]}"; do dirs+=("${entry%%:*}"); done
  say "6/7 stamp $STAMP"
  node -e '
    const fs = require("fs"), path = require("path");
    const [out, copy, commit, patchFile, patchSha, agentPatchFile, agentPatchSha, lockSha, nodeV, pnpmV, builtUtc,
           logPath, installEnv, ...dirs] = process.argv.slice(1);
    const log = fs.existsSync(logPath) ? fs.readFileSync(logPath, "utf8").split("\n") : [];
    const built = [], left = [];
    for (const dir of dirs) {
      const pkgDir = path.join(copy, "packages", dir);
      const pkg = JSON.parse(fs.readFileSync(path.join(pkgDir, "package.json"), "utf8"));
      built.push(pkg.name);
      for (const [dep, spec] of Object.entries(pkg.optionalDependencies || {})) {
        if (fs.existsSync(path.join(pkgDir, "node_modules", dep, "package.json"))) continue;
        const line = log.find((l) => l.includes(dep) && /optional|fail|skip|error|ERR/i.test(l));
        left.push({
          package: pkg.name, dependency: dep, spec,
          reason: line ? line.trim() : "not present in node_modules after the install, no message in build.log",
        });
      }
    }
    const stamp = {
      schema: "hive.agenticros-build.v1",
      synapse_commit: commit,
      patch_file: patchFile || null,
      patch_sha256: patchSha || null,
      agent_patch_file: agentPatchFile || null,
      agent_patch_sha256: agentPatchSha || null,
      lockfile_sha256: lockSha,
      node: nodeV,
      pnpm: pnpmV,
      install: {
        command: "pnpm install --frozen-lockfile --filter @corebrum/claude-code...",
        env: installEnv.split(" "),
        offline: process.env.AGENTICROS_OFFLINE === "1",
      },
      packages_built: built,
      optional_left_out: left,
      built_utc: builtUtc,
    };
    fs.writeFileSync(out, JSON.stringify(stamp, null, 2) + "\n");
  ' "$STAMP" "$COPY" "$PIN_FULL" "$PATCH_STAMP_FILE" "$PATCH_STAMP_SHA" \
    "$AGENT_PATCH_STAMP_FILE" "$AGENT_PATCH_STAMP_SHA" \
    "$(sha256sum "$COPY/pnpm-lock.yaml" | cut -d' ' -f1)" "$(node --version)" "$(pnpm --version)" \
    "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$LOG" "${INSTALL_ENV[*]}" "${dirs[@]}" || die "cannot write $STAMP"
  cat "$STAMP"
}

# ---------------------------------------------------------------------------------------------------------
# step 7: verify (also runnable alone as --verify-only)
# ---------------------------------------------------------------------------------------------------------

check() {  # check <description> <exit status: 0 = pass> [detail]
  if [ "$2" -eq 0 ]; then say "verify PASS  $1"; else say "verify FAIL  $1${3:+ ($3)}"; VERIFY_FAILED=1; fi
}

stamp_field() {
  node -e '
    const s = JSON.parse(require("fs").readFileSync(process.argv[1], "utf8"));
    const v = s[process.argv[2]];
    if (typeof v === "string") process.stdout.write(v);
  ' "$STAMP" "$1" 2>/dev/null
}

verify_tools() {
  local tmp rc names tool
  tmp="$(mktemp -d)"; mkdir -p "$tmp/home"
  echo '{"transport": {"mode": "rosbridge"}}' >"$tmp/config.json"
  timeout 60 node "$HERE/tools/mcp_call.mjs" --server "$AGENTICROS_SERVER" --config "$tmp/config.json" \
    --cwd "$tmp" --env "HOME=$tmp/home" --list-tools --timeout-ms 40000 >"$tmp/tools.json" 2>"$tmp/server.err"
  rc=$?
  check "the server starts and answers MCP tools/list" "$rc" \
    "mcp_call.mjs exit $rc: $(tail -3 "$tmp/server.err" | tr '\n' ' ')"
  names=""
  if [ "$rc" -eq 0 ]; then
    names="$(node -e '
      const listed = JSON.parse(require("fs").readFileSync(process.argv[1], "utf8"));
      for (const t of listed.tools) console.log(t.name);
    ' "$tmp/tools.json" 2>/dev/null)"
  fi
  for tool in "${REQUIRED_TOOLS[@]}"; do
    printf '%s\n' "$names" | grep -qx "$tool"; rc=$?
    check "tools/list advertises $tool" "$rc"
  done
  say "verify: tools/list returned $(printf '%s\n' "$names" | grep -c .) tools"
  rm -rf "$tmp"
}

verify() {
  local rc got head want_sha f entry dir
  PIN_FULL="$(resolve_pin)"
  say "7/7 verify $AGENTICROS_HOME against the pin $PIN_FULL"

  [ -f "$STAMP" ] && node -e 'JSON.parse(require("fs").readFileSync(process.argv[1], "utf8"))' "$STAMP" 2>/dev/null
  check "stamp $STAMP is present and valid JSON" "$?"

  got="$(stamp_field synapse_commit)"
  [ -n "$got" ] && [ "$got" = "$PIN_FULL" ]; rc=$?
  check "stamp synapse_commit equals the pin" "$rc" "stamp has '${got:-nothing}', the pin is $PIN_FULL"

  head="$(git --no-optional-locks -C "$COPY" rev-parse HEAD 2>/dev/null)"
  [ -n "$head" ] && [ "$head" = "$got" ]; rc=$?
  check "the built copy is a checkout at the stamped commit" "$rc" "copy HEAD is '${head:-none}'"

  want_sha="$(sha256sum "$PATCH_FILE" 2>/dev/null | cut -d' ' -f1)"
  got="$(stamp_field patch_sha256)"
  [ -n "$want_sha" ] && [ "$got" = "$want_sha" ]; rc=$?
  check "stamp patch_sha256 equals the sha256 of \$HIVE/bridge/patches/$PATCH_NAME" "$rc" \
    "stamp has '${got:-none}', the file has '${want_sha:-nothing}'"

  for f in actions adapter; do
    grep -q goalId "$COPY/packages/core/dist/transport/rosbridge/$f.js" 2>/dev/null; rc=$?
    check "built core carries the patch (goalId in dist/transport/rosbridge/$f.js)" "$rc"
  done

  want_sha="$(sha256sum "$AGENT_PATCH_FILE" 2>/dev/null | cut -d' ' -f1)"
  got="$(stamp_field agent_patch_sha256)"
  [ -n "$want_sha" ] && [ "$got" = "$want_sha" ]; rc=$?
  check "stamp agent_patch_sha256 equals the sha256 of agenticros/patches/$AGENT_PATCH_NAME" "$rc" \
    "stamp has '${got:-none}', the file has '${want_sha:-nothing}'"
  for entry in "${AGENT_PATCH_MARKS[@]}"; do
    grep -q "${entry#*:}" "$COPY/${entry%%:*}" 2>/dev/null; rc=$?
    check "build carries patch v2 (${entry#*:} in ${entry%%:*})" "$rc"
  done

  rc=0
  for entry in "${PACKAGES[@]}"; do
    dir="${entry%%:*}"
    [ -f "$COPY/packages/$dir/dist/index.js" ] || { rc=1; say "verify: packages/$dir/dist/index.js is missing"; }
  done
  check "dist/index.js exists in every built package" "$rc"

  [ -f "$AGENTICROS_SERVER" ]; rc=$?
  check "server file exists: $AGENTICROS_SERVER" "$rc"
  if [ "$rc" -eq 0 ]; then
    verify_tools
  else
    check "the server starts and answers MCP tools/list" 1 "no server file"
  fi
}

# ---------------------------------------------------------------------------------------------------------

MODE=build
case "${1:-}" in
  "") ;;
  --verify-only) MODE=verify ;;
  *) usage ;;
esac
[ "$#" -le 1 ] || usage

need_node
say "node $(node --version), pnpm $(command -v pnpm >/dev/null 2>&1 && pnpm --version || echo 'not found'), mode $MODE"
if [ "$MODE" = build ]; then
  step_fixture_guard
  step_pin
  step_copy
  step_patch
  step_install
  step_build
  step_stamp
fi
verify
if [ "$VERIFY_FAILED" -ne 0 ]; then verdict FAIL; exit 1; fi
say "done in ${SECONDS}s"
verdict OK
