#!/usr/bin/env node
/**
 * A6 cancel probe, the MCP half (test only): through a built AgenticROS server, run_mission one external action step
 * under a caller-chosen mission_id, wait until the action server reports the goal executing, mission_cancel that id
 * while the goal is in flight, and report what came back. Whether the goal itself was canceled is in the action
 * server's own log (scripts/nav_stub.py); scripts/a6_checks.py cancel-probe judges both.
 *
 *   node a6_cancel_probe.mjs <server index.js> <config.json> <cwd> <home dir> <robot_id> <capability> <stub log>
 *
 * One JSON line per event on stdout: capability, run_mission_sent, goal_seen, mission_cancel_sent,
 * mission_cancel_answer, run_mission_result | run_mission_error, probe_error. Server environment as the agent's
 * client gives it (hive_agent/act/agenticros.py SERVER_ENV): nothing inherited, a fresh HOME.
 */
import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";

const [server, config, cwd, home, robotId, capability, stubLog] = process.argv.slice(2);
if (!stubLog) {
  console.error("usage: a6_cancel_probe.mjs <server> <config> <cwd> <home> <robot_id> <capability> <stub log>");
  process.exit(2);
}
const t0 = Date.now();
const log = (event, fields = {}) =>
  console.log(JSON.stringify({ ts: Date.now() / 1000, t_s: (Date.now() - t0) / 1000, event, ...fields }));
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const text = (res) => res.content.filter((c) => c.type === "text").map((c) => c.text).join("\n");
const lastJson = (body) => JSON.parse(body.split("\n").filter(Boolean).pop());
const stubEvents = () => {
  try {
    return fs.readFileSync(stubLog, "utf8").split("\n").filter(Boolean).map((l) => JSON.parse(l));
  } catch {
    return [];
  }
};

const sdk = fs.realpathSync(path.join(path.dirname(server), "..", "node_modules", "@modelcontextprotocol", "sdk"));
const load = (f) => import(pathToFileURL(path.join(sdk, "dist", "esm", f)).href);
const [{ Client }, { StdioClientTransport }] = await Promise.all([load("client/index.js"), load("client/stdio.js")]);
fs.mkdirSync(home, { recursive: true });
const transport = new StdioClientTransport({
  command: process.execPath,
  args: [server],
  cwd,
  env: {
    PATH: `${path.dirname(process.execPath)}:/usr/bin:/bin`,
    HOME: home,
    SYNAPSE_CONFIG_PATH: config,
    SYNAPSE_FLEET_PATH: "/dev/null/no-fleet.json",
    SYNAPSE_SKILLS_API: "no-marketplace",
    SYNAPSE_SKILLS_CACHE: `${home}/skills-cache`,
    OPENCLAW_CONFIG: "/dev/null/no-openclaw.json",
  },
  stderr: "pipe",
});
transport.stderr?.on("data", (c) => fs.appendFileSync(path.join(home, "server.stderr"), c));
const client = new Client({ name: "a6-cancel-probe", version: "1.0.0" }, { capabilities: {} });
const missionId = `a6probe_${Date.now().toString(36)}`;
let exit = 0;
try {
  await client.connect(transport);
  const caps = await client.callTool({ name: "ros2_list_capabilities", arguments: {} }, undefined, { timeout: 20000 });
  const cap = (lastJson(text(caps)).capabilities || []).find((c) => c.id === capability);
  log("capability", { id: capability, found: Boolean(cap), interruptible: cap?.interruptible ?? null,
                      implementation: cap?.implementation ?? null });
  if (!cap) throw new Error(`${capability} is not advertised`);

  const before = stubEvents().length;
  const mission = { robot_id: robotId, name: "a6 cancel probe",
                    steps: [{ id: "nav", capability, inputs: { x: 1.0, y: 0.5, yaw: 0.0 } }] };
  log("run_mission_sent", { mission_id: missionId });
  const running = client
    .callTool({ name: "run_mission", arguments: { mission, mission_id: missionId } }, undefined, { timeout: 60000 })
    .then((res) => ({ res }), (err) => ({ err }));

  let seen = null;
  for (let i = 0; i < 100 && !seen; i++) {
    await sleep(100);
    seen = stubEvents().slice(before).find((e) => e.event === "goal_executing") ?? null;
  }
  log("goal_seen", { goal_id: seen?.goal_id ?? null });
  if (seen) await sleep(1000);

  log("mission_cancel_sent", { mission_id: missionId });
  const cancel = await client.callTool(
    { name: "mission_cancel", arguments: { mission_id: missionId, reason: "a6 cancel probe" } },
    undefined,
    { timeout: 10000 },
  );
  log("mission_cancel_answer", { answer: lastJson(text(cancel)) });

  const outcome = await Promise.race([running, sleep(30000).then(() => ({ err: "no run_mission result in 30 s" }))]);
  if (outcome.err) {
    log("run_mission_error", { error: String(outcome.err) });
  } else {
    const doc = lastJson(text(outcome.res));
    log("run_mission_result", {
      status: doc.status, mission_id: doc.mission_id, cancellation_reason: doc.cancellation_reason ?? null,
      steps: (doc.steps || []).map((s) => ({ id: s.id, status: s.status, error: s.error ?? null,
                                             duration_ms: s.duration_ms })),
    });
  }
} catch (err) {
  log("probe_error", { error: String(err) });
  exit = 1;
} finally {
  try {
    await transport.close();
  } catch {
    /* gone */
  }
}
process.exit(exit);
