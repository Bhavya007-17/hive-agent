#!/usr/bin/env node
/**
 * One MCP request against a built stdio MCP server, with a hard timeout.
 *
 *   node mcp_call.mjs --server <index.js> --config <config.json> --cwd <dir>
 *        (--list-tools | --call <tool> [--args '<json>']) [--timeout-ms N] [--env KEY=VALUE]...
 *
 * Prints the raw result JSON on stdout. Exit 0 = ok, 1 = tool error / protocol error / timeout, 2 = usage.
 * The server's stderr is passed on to this process's stderr. The server it started always ends with it.
 * The MCP client is the one in the server's own node_modules (@modelcontextprotocol/sdk): no new dependency.
 * Server environment: HOME, LOGNAME, PATH, SHELL, TERM and USER of this process (the SDK default), plus
 * SYNAPSE_CONFIG_PATH=<config>, plus every --env KEY=VALUE. Nothing else is inherited.
 */
import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";

const USAGE =
  "usage: mcp_call.mjs --server <index.js> --config <config.json> --cwd <dir> " +
  "(--list-tools | --call <tool> [--args '<json>']) [--timeout-ms N] [--env KEY=VALUE]...";

class UsageError extends Error {}

const VALUE_FLAGS = new Set(["--server", "--config", "--cwd", "--call", "--args", "--timeout-ms", "--env"]);

function parseEnvPair(text) {
  const eq = text.indexOf("=");
  if (eq < 1) throw new UsageError(`--env needs KEY=VALUE, got "${text}"`);
  return [text.slice(0, eq), text.slice(eq + 1)];
}

function parseJsonObject(text) {
  let value;
  try {
    value = JSON.parse(text);
  } catch (err) {
    throw new UsageError(`--args is not valid JSON: ${err.message}`);
  }
  if (value === null || typeof value !== "object" || Array.isArray(value)) {
    throw new UsageError("--args must be a JSON object");
  }
  return value;
}

function parseArgs(argv) {
  const raw = { env: {}, listTools: false };
  for (let i = 0; i < argv.length; i++) {
    const flag = argv[i];
    if (flag === "--list-tools") {
      raw.listTools = true;
    } else if (VALUE_FLAGS.has(flag)) {
      const value = argv[++i];
      if (value === undefined) throw new UsageError(`${flag} needs a value`);
      if (flag === "--env") {
        const [key, val] = parseEnvPair(value);
        raw.env = { ...raw.env, [key]: val };
      } else {
        raw[flag.slice(2)] = value;
      }
    } else {
      throw new UsageError(`unknown argument ${flag}`);
    }
  }
  return validate(raw);
}

function validate(raw) {
  for (const key of ["server", "config", "cwd"]) {
    if (!raw[key]) throw new UsageError(`--${key} is required`);
  }
  if (raw.listTools === Boolean(raw.call)) throw new UsageError("give exactly one of --list-tools and --call");
  if (raw.args !== undefined && !raw.call) throw new UsageError("--args goes with --call");
  const timeoutMs = raw["timeout-ms"] === undefined ? 30000 : Number(raw["timeout-ms"]);
  if (!Number.isInteger(timeoutMs) || timeoutMs <= 0) throw new UsageError("--timeout-ms must be a positive integer");
  const opts = {
    server: path.resolve(raw.server),
    config: path.resolve(raw.config),
    cwd: path.resolve(raw.cwd),
    listTools: raw.listTools,
    call: raw.call,
    args: raw.args === undefined ? {} : parseJsonObject(raw.args),
    timeoutMs,
    env: raw.env,
  };
  if (!fs.existsSync(opts.server)) throw new UsageError(`server file not found: ${opts.server}`);
  if (!fs.existsSync(opts.config)) throw new UsageError(`config file not found: ${opts.config}`);
  if (!fs.statSync(opts.cwd, { throwIfNoEntry: false })?.isDirectory()) {
    throw new UsageError(`working directory not found: ${opts.cwd}`);
  }
  return opts;
}

async function loadSdk(serverPath) {
  const packageDir = path.resolve(path.dirname(serverPath), "..");
  let sdkDir;
  try {
    sdkDir = fs.realpathSync(path.join(packageDir, "node_modules", "@modelcontextprotocol", "sdk"));
  } catch {
    throw new UsageError(`@modelcontextprotocol/sdk not found under ${packageDir}/node_modules: not a built server?`);
  }
  const load = (file) => import(pathToFileURL(path.join(sdkDir, "dist", "esm", file)).href);
  const [{ Client }, { StdioClientTransport }] = await Promise.all([load("client/index.js"), load("client/stdio.js")]);
  return { Client, StdioClientTransport };
}

function isAlive(pid) {
  try {
    process.kill(pid, 0);
    return true;
  } catch {
    return false;
  }
}

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

/** Ends the server this process started (its pid is read before the transport forgets it). */
async function terminate(transport, state) {
  const pid = transport.pid;
  try {
    await transport.close();
  } catch {
    // the server may already be gone; the liveness check below decides
  }
  if (pid === null || pid === undefined) {
    state.serverGone = true;
    return;
  }
  const deadline = Date.now() + 3000;
  while (isAlive(pid) && Date.now() < deadline) await sleep(50);
  if (isAlive(pid)) process.kill(pid, "SIGKILL");
  state.serverGone = true;
}

async function request(client, transport, opts) {
  await client.connect(transport);
  if (opts.listTools) {
    return { code: 0, body: await client.listTools(undefined, { timeout: opts.timeoutMs }) };
  }
  const result = await client.callTool({ name: opts.call, arguments: opts.args }, undefined, {
    timeout: opts.timeoutMs,
  });
  return { code: result.isError ? 1 : 0, body: result };
}

async function run(opts) {
  const { Client, StdioClientTransport } = await loadSdk(opts.server);
  const transport = new StdioClientTransport({
    command: process.execPath,
    args: [opts.server],
    cwd: opts.cwd,
    env: { ...opts.env, SYNAPSE_CONFIG_PATH: opts.config },
    stderr: "pipe",
  });
  transport.stderr?.on("data", (chunk) => process.stderr.write(chunk));
  const client = new Client({ name: "hive-mcp-call", version: "1.0.0" }, { capabilities: {} });

  const state = { serverGone: false };
  process.on("exit", () => {
    if (!state.serverGone && transport.pid) {
      try {
        process.kill(transport.pid, "SIGKILL");
      } catch {
        // already gone
      }
    }
  });
  for (const signal of ["SIGINT", "SIGTERM"]) {
    process.on(signal, () => terminate(transport, state).finally(() => process.exit(1)));
  }

  let timer;
  const deadline = new Promise((_, reject) => {
    timer = setTimeout(() => reject(new Error(`timeout after ${opts.timeoutMs} ms`)), opts.timeoutMs);
  });
  try {
    return await Promise.race([deadline, request(client, transport, opts)]);
  } catch (err) {
    return { code: 1, body: { error: err instanceof Error ? err.message : String(err) } };
  } finally {
    clearTimeout(timer);
    await terminate(transport, state);
  }
}

async function main() {
  let outcome;
  try {
    outcome = await run(parseArgs(process.argv.slice(2)));
  } catch (err) {
    if (err instanceof UsageError) {
      process.stderr.write(`${err.message}\n${USAGE}\n`);
      process.exit(2);
    }
    outcome = { code: 1, body: { error: err instanceof Error ? err.message : String(err) } };
  }
  process.stdout.write(`${JSON.stringify(outcome.body, null, 2)}\n`, () => process.exit(outcome.code));
}

main();
