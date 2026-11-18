#!/usr/bin/env node
// Transport conformance of the HIVE instance agents: a copy of $HIVE/bridge/check.mjs (Hive's Synapse /
// AgenticROS compatibility check) retargeted from the fake fleet's skills and faults to conformance_hold
// (nothing moves). The agents must run with --conformance (scripts/fleet_up.sh --conformance).
//
//   node scripts/check_real.mjs [--via core|bridge] [--json out.json]     the 8 checks of check.mjs
//   node scripts/check_real.mjs --rejections [--json out.json]            each rejection code + fleet_control rejection
//   node scripts/check_real.mjs --kill <robot_id> --pid <pid> [--json f]  SIGKILL an instance mid-goal, via the bridge
//
// --via core   (default) @corebrum/core's rosbridge transport to ws://127.0.0.1:9090, exactly as check.mjs does.
// --via bridge the Hive AgenticROS bridge ($HIVE/bridge/server.mjs) on ws://127.0.0.1:8790, as the Executive uses it.
// Robots: CHECK_ROBOTS="<camera car>,<lidar car>,<gripper car>" (required; scripts/a1_checks.py roles names them).
// Env: HIVE_CORE_DIR (default ~/.hive-bridge/core), ROSBRIDGE_URL, HIVE_BRIDGE_URL. Every connect has a timeout
// (on the WSL laptop a closed localhost port is dropped, not refused). Last line "<passed>/<total> checks passed";
// exit status 0 only when every check passed (unlike check.mjs, which always exits 0).
import { readFileSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { homedir } from "node:os";
import { join } from "node:path";
import { pathToFileURL } from "node:url";

const argv = process.argv.slice(2);
const arg = (name) => { const i = argv.indexOf(name); return i >= 0 ? argv[i + 1] : undefined; };
const mode = argv.includes("--rejections") ? "rejections" : arg("--kill") ? "kill" : "checks";
// --rejections reads the server's reply directly (core); --kill judges what the Hive bridge reports (bridge).
const via = mode === "rejections" ? "core" : mode === "kill" ? "bridge" : arg("--via") || "core";
if (!["core", "bridge"].includes(via)) { console.error("--via must be core or bridge"); process.exit(2); }

const coreDir = process.env.HIVE_CORE_DIR || join(homedir(), ".hive-bridge", "core");
const corePkg = JSON.parse(readFileSync(join(coreDir, "package.json"), "utf8"));
const core = await import(pathToFileURL(join(coreDir, "dist", "index.js")).href);
const WebSocket = createRequire(join(coreDir, "package.json"))("ws");
const rosbridgeUrl = process.env.ROSBRIDGE_URL || "ws://127.0.0.1:9090";
const bridgeUrl = process.env.HIVE_BRIDGE_URL || "ws://127.0.0.1:8790";
const [CAM, LIDAR, GRIP] = (process.env.CHECK_ROBOTS || "").split(",");
if (!CAM || !LIDAR || !GRIP) { console.error("CHECK_ROBOTS must name the camera, lidar and gripper cars"); process.exit(2); }
const ACTION_TYPE = "hive_interfaces/action/ExecuteSkill";
const SKILL = "conformance_hold";
const CONNECT_TIMEOUT_MS = 8000;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const withTimeout = (p, ms, what) => Promise.race([p, sleep(ms).then(() => { throw new Error(`${what}: no answer within ${ms} ms`); })]);

const results = [];
const record = (name, pass, observed) => {
  results.push({ name, pass, observed });
  console.log(`${pass ? "PASS" : "FAIL"}  ${name}\n      ${JSON.stringify(observed)}`);
};

// ------------------------------------------------------------------ the core transport (as check.mjs)
let transport = null;
async function coreTransport() {
  if (transport) return transport;
  transport = await core.createTransport({ mode: "rosbridge", rosbridge: { url: rosbridgeUrl, reconnect: false } });
  await withTimeout(transport.connect(), CONNECT_TIMEOUT_MS, `rosbridge ${rosbridgeUrl}`);
  return transport;
}

async function control(command, args = {}) {
  const t = await coreTransport();
  const r = await withTimeout(t.callService({
    service: "/hive/fleet_control", type: "hive_interfaces/srv/FleetControl",
    args: { command, args_json: JSON.stringify(args) },
  }), 20000, `fleet_control ${command}`);
  return { ok: r.values?.ok, ...JSON.parse(r.values?.result_json || "{}") };
}

// ------------------------------------------------------------------ the Hive bridge (server.mjs)
let bridge = null;
async function bridgeClient() {
  if (bridge) return bridge;
  const ws = new WebSocket(bridgeUrl);
  await withTimeout(new Promise((res, rej) => { ws.once("open", res); ws.once("error", rej); }), CONNECT_TIMEOUT_MS,
    `bridge ${bridgeUrl}`);
  const pending = new Map();
  const listeners = new Map(); // attempt_id -> fn(msg)
  let reqSeq = 0;
  ws.on("message", (raw) => {
    const msg = JSON.parse(raw.toString());
    if (msg.op === "reply" && pending.has(msg.req_id)) {
      const { res, rej } = pending.get(msg.req_id);
      pending.delete(msg.req_id);
      msg.ok ? res(msg.result) : rej(new Error(msg.error));
    } else if (msg.op === "event") {
      listeners.get(msg.event.attempt_id)?.(msg);
    }
  });
  const request = (op, payload = {}) => withTimeout(new Promise((res, rej) => {
    const req_id = `c${++reqSeq}`;
    pending.set(req_id, { res, rej });
    ws.send(JSON.stringify({ op, req_id, ...payload }));
  }), 30000, `bridge ${op}`);
  bridge = { ws, request, listeners, hello: await request("hello") };
  return bridge;
}

// ------------------------------------------------------------------ goals
let runId = "";
let seq = 0;
async function reset() {
  runId = `check-real-${Date.now()}`;
  if (via === "bridge" && mode !== "rejections") return (await bridgeClient()).request("reset", { run_id: runId, faults: [] });
  return control("reset", { run_id: runId, faults: [] });
}

function envelopeFor(robot, params, opts = {}) {
  const attempt = opts.attempt || `chk-real-${Date.now()}-${++seq}`;
  return {
    schema_version: "hive.task-envelope.v1", run_id: opts.runId || runId, mission_id: "check-real", revision: 1,
    task_id: `t${seq % 100}`, attempt_id: attempt, robot_id: opts.envRobot || robot, skill: opts.skill || SKILL,
    params, timeout_s: opts.timeout_s || 60,
  };
}

// One goal. Resolves to {ok, r:{result, status, values}} (core) or {ok, ev, rosStatus, events} (bridge); never rejects.
function goal(robot, params, opts = {}) {
  const envelope = envelopeFor(robot, params, opts);
  const feedback = [];
  const started = Date.now();
  const action = `/${robot}/execute_skill`;
  // The transport (core's pending map, rosbridge's goal handles) keys a goal by this id: a second live goal under
  // the same id takes over the first one's result and cancel. A deliberate duplicate attempt gets its own id.
  const goalId = `hive:${envelope.attempt_id}${opts.transportSuffix || ""}`;
  if (via === "core" || opts.forceCore) {
    const options = {
      action, actionType: ACTION_TYPE,
      args: { run_id: envelope.run_id, attempt_id: envelope.attempt_id, robot_id: opts.goalRobot || robot,
              skill: envelope.skill, envelope_json: JSON.stringify(envelope) },
      onFeedback: (fb) => feedback.push(fb),
    };
    if (corePkg.hive?.patch && corePkg.hive.patch !== "none") options.goalId = goalId;
    const promise = coreTransport().then((t) => t.sendActionGoal(options)).then(
      (r) => ({ ok: true, r, ms: Date.now() - started }),
      (e) => ({ ok: false, error: String(e?.message || e), ms: Date.now() - started }));
    return { attempt: envelope.attempt_id, feedback, promise, cancel: async () => (await coreTransport()).cancelActionGoal(action, options.goalId) };
  }
  const events = [];
  const promise = bridgeClient().then((b) => new Promise((resolve) => {
    b.listeners.set(envelope.attempt_id, (msg) => {
      events.push(msg.event.status);
      if (["accepted", "running"].includes(msg.event.status)) feedback.push({ phase: msg.event.status, progress: msg.event.progress });
      if (["rejected", "succeeded", "failed", "canceled", "uncertain"].includes(msg.event.status)) {
        resolve({ ok: true, ev: msg.event, rosStatus: msg.transport?.ros_status ?? null, events, ms: Date.now() - started });
      }
    });
    b.request("submit", { envelope }).then((rep) => {
      if (!rep.accepted_for_delivery) resolve({ ok: false, error: `not delivered: ${rep.detail}`, ms: Date.now() - started });
    }, (e) => resolve({ ok: false, error: String(e?.message || e), ms: Date.now() - started }));
  }));
  return { attempt: envelope.attempt_id, feedback, promise,
           cancel: async () => (await bridgeClient()).request("cancel", { run_id: envelope.run_id, attempt_id: envelope.attempt_id }) };
}

const hiveStatus = (o) => (!o.ok ? undefined : via === "core" ? o.r.values?.status : o.ev.status);
const rosStatus = (o) => (!o.ok ? undefined : via === "core" ? o.r.status : o.rosStatus);
const summary = (o) => (!o.ok ? { threw: o.error, ms: o.ms } : via === "core"
  ? { result: o.r.result, rosStatus: o.r.status, hiveStatus: o.r.values?.status,
      error: o.r.values?.error_code || (typeof o.r.values === "string" ? o.r.values : undefined), ms: o.ms }
  : { hiveStatus: o.ev.status, rosStatus: o.rosStatus, error: o.ev.error, events: o.events, ms: o.ms });

function isRejected(o) {
  if (via === "core") return o.ok ? o.r.result === false && /rejected/i.test(String(o.r.values)) : /rejected/i.test(o.error);
  return o.ok && o.ev.status === "rejected";
}

// ------------------------------------------------------------------ the 8 checks of check.mjs
async function checks() {
  console.log(`check_real via ${via}: @corebrum/core ${corePkg.version} synapse=${corePkg.hive?.synapse_commit} patch=${corePkg.hive?.patch}`);
  console.log(via === "core" ? `rosbridge ${rosbridgeUrl}\n` : `bridge ${bridgeUrl} ${JSON.stringify((await bridgeClient()).hello)}\n`);

  // 1. success + feedback
  await reset();
  let g = goal(LIDAR, { mode: "succeed", seconds: 1.0 });
  let o = await g.promise;
  record("success: conformance_hold completes", hiveStatus(o) === "succeeded", summary(o));
  record("feedback: progress messages reach the client, \"accepted\" first",
    g.feedback.length > 1 && g.feedback[0].phase === "accepted", { feedbackCount: g.feedback.length, first: g.feedback[0] });
  record("terminal status: rosbridge GoalStatus exposed to caller", rosStatus(o) === 4,
    { status: rosStatus(o) ?? null, note: "HIVE status is also in values.status" });

  // 2. rejection (stale run id)
  g = goal(CAM, { mode: "succeed", seconds: 1.0 }, { runId: "stale-run" });
  o = await g.promise;
  const reason = await control("rejection", { attempt_id: g.attempt });
  const code = via === "core" ? reason.code : o.ev?.error?.code;
  record("rejection: goal rejected by server is distinguishable", isRejected(o) && code === "stale_run",
    { ...summary(o), serverReason: reason });

  // 3. abort (conformance_hold fail)
  await reset();
  g = goal(GRIP, { mode: "fail", seconds: 0.5 });
  o = await g.promise;
  record("abort: failed skill returns aborted with HIVE error", hiveStatus(o) === "failed" && rosStatus(o) === 6, summary(o));

  // 4. targeted cancellation (lidar hangs; camera runs concurrently and must be unaffected)
  await reset();
  const lidar = goal(LIDAR, { mode: "hang", seconds: 1.0 });
  const camera = goal(CAM, { mode: "succeed", seconds: 2.0 });
  await sleep(600);
  await lidar.cancel();
  const lidarOut = await Promise.race([lidar.promise, sleep(4000).then(() => ({ ok: false, error: "no terminal result within 4s" }))]);
  const camOut = await camera.promise;
  const active = (await control("status")).active || {};
  record("targeted cancel: only the addressed goal is canceled", hiveStatus(lidarOut) === "canceled" && rosStatus(lidarOut) === 5,
    { lidar: summary(lidarOut), lidarStillActive: Object.values(active).includes(lidar.attempt) });
  record("cancel isolation: concurrent goal on another robot unaffected", hiveStatus(camOut) === "succeeded", summary(camOut));
  await reset();

  // 5. concurrent routing to two robots
  const t0 = Date.now();
  const a = goal(CAM, { mode: "succeed", seconds: 1.5 });
  const b = goal(LIDAR, { mode: "succeed", seconds: 1.5 });
  const [oa, ob] = await Promise.all([a.promise, b.promise]);
  const wall = Date.now() - t0;
  record("concurrency: two robots execute in parallel",
    hiveStatus(oa) === "succeeded" && hiveStatus(ob) === "succeeded" && wall < oa.ms + ob.ms - 200,
    { camera: summary(oa), lidar: summary(ob), wallMs: wall });
}

// ------------------------------------------------------------------ item d: rejection codes
async function rejections() {
  await reset();
  const expect = async (name, want, g) => {
    const o = await g.promise;
    const reason = await control("rejection", { attempt_id: g.attempt });
    record(`rejection ${name}: ${want}, retrievable through fleet_control rejection`, isRejected(o) && reason.code === want,
      { ...summary(o), serverReason: reason });
  };
  await expect("stale run", "stale_run", goal(CAM, { mode: "succeed", seconds: 0.2 }, { runId: "stale-run", forceCore: true }));
  await expect("wrong robot", "wrong_robot", goal(CAM, { mode: "succeed", seconds: 0.2 }, { envRobot: LIDAR, forceCore: true }));
  await expect("unsupported skill", "unsupported_skill", goal(CAM, {}, { skill: "teleport", forceCore: true }));
  const hang = goal(LIDAR, { mode: "hang", seconds: 1.0 }, { forceCore: true });
  await sleep(500);
  await expect("busy", "robot_busy", goal(LIDAR, { mode: "succeed", seconds: 0.2 }, { forceCore: true }));
  await expect("duplicate attempt", "duplicate_attempt", goal(LIDAR, { mode: "succeed", seconds: 0.2 }, { attempt: hang.attempt, transportSuffix: ":dup", forceCore: true }));
  await hang.cancel();
  const end = await Promise.race([hang.promise, sleep(5000).then(() => ({ ok: false, error: "no terminal result within 5s" }))]);
  record("the hanging goal ends canceled after the busy checks", end.ok && end.r.values?.status === "canceled", summary(end));
}

// ------------------------------------------------------------------ item e: an instance dies mid-goal
async function kill() {
  const robot = arg("--kill");
  const pid = Number(arg("--pid"));
  if (!Number.isInteger(pid) || pid <= 1) { console.error("--pid must be the instance's pid"); process.exit(2); }
  await reset();
  const g = goal(robot, { mode: "hang", seconds: 1.0 });
  const t0 = Date.now();
  while (!g.feedback.some((f) => f.phase === "accepted") && Date.now() - t0 < 10000) await sleep(50);
  record("the goal was accepted before the kill", g.feedback.some((f) => f.phase === "accepted"), { feedback: g.feedback });
  process.kill(pid, "SIGKILL");
  const killedAt = Date.now();
  console.log(`      SIGKILL sent to ${robot} instance pid ${pid}`);
  let st = null;
  while (Date.now() - killedAt < 30000) {
    st = (await control("status")).robots?.[robot];
    if (st && st.available === false) break;
    await sleep(500);
  }
  record("the supervisor marks the killed instance unavailable", st?.available === false,
    { status: st, afterMs: Date.now() - killedAt });
  // The instance still answers (the pid was not it): end the goal instead of waiting for a timeout.
  if (st?.available !== false) await g.cancel().catch(() => {});
  const waitMs = st?.available === false ? 180000 : 10000;
  const o = await Promise.race([g.promise, sleep(waitMs).then(() => ({ ok: false, error: `no terminal event within ${waitMs / 1000} s` }))]);
  record("the bridge reports uncertain, never success", o.ok && hiveStatus(o) === "uncertain",
    { ...summary(o), afterKillMs: Date.now() - killedAt });
}

let failed = false;
try {
  if (mode === "checks") await checks();
  else if (mode === "rejections") await rejections();
  else await kill();
} catch (e) {
  record("the run finished without an error", false, { error: String(e?.stack || e) });
  failed = true;
}
try { await transport?.disconnect(); } catch { /* closing */ }
bridge?.ws.close();
const passed = results.filter((r) => r.pass).length;
console.log(`\n${passed}/${results.length} checks passed (mode ${mode}, via ${via}, core patch=${corePkg.hive?.patch})`);
const out = arg("--json");
if (out) {
  writeFileSync(out, JSON.stringify({ checked_at: new Date().toISOString(), mode, via, core_version: corePkg.version,
    synapse_commit: corePkg.hive?.synapse_commit, patch: corePkg.hive?.patch, rosbridge: rosbridgeUrl, bridge: bridgeUrl,
    results }, null, 2));
}
process.exit(!failed && passed === results.length && results.length > 0 ? 0 : 1);
