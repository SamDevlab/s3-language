const vscode = require("vscode");
const fs = require("node:fs/promises");
const crypto = require("node:crypto");
const path = require("node:path");
const fsSync = require("node:fs");

const MAX_TRACE_BYTES = 16 * 1024 * 1024;
const MAX_TRACE_EVENTS = 100_000;

function findS3Root(startPath) {
  let current = path.resolve(startPath);
  for (let depth = 0; depth < 10; depth += 1) {
    if (fsSync.existsSync(path.join(current, "bootstrap", "s3", "ternary.py")) &&
        fsSync.existsSync(path.join(current, "labs", "_shared", "compiler.py"))) {
      return current;
    }
    const parent = path.dirname(current);
    if (parent === current) break;
    current = parent;
  }
  return undefined;
}

async function pickTrace() {
  const files = await vscode.window.showOpenDialog({
    canSelectMany: false,
    openLabel: "Open S3 trace",
    filters: { "S3 execution trace": ["json"] },
  });
  return files && files[0];
}

async function loadTrace(uri) {
  const stat = await fs.stat(uri.fsPath);
  if (!stat.isFile() || stat.size > MAX_TRACE_BYTES) {
    throw new Error("Trace must be a regular file no larger than 16 MiB.");
  }
  const bytes = await fs.readFile(uri.fsPath);
  if (bytes.byteLength > MAX_TRACE_BYTES) {
    throw new Error("Trace grew beyond the 16 MiB read limit.");
  }
  const trace = JSON.parse(bytes.toString("utf8"));
  if (trace.format !== "s3.execution-trace" || trace.schema_version !== 1 ||
      !Array.isArray(trace.events) || trace.events.length > MAX_TRACE_EVENTS) {
    throw new Error("File is not a supported bounded S3 execution trace.");
  }
  return trace;
}

function viewerHtml(webview) {
  const nonce = crypto.randomBytes(18).toString("base64");
  return `<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src ${webview.cspSource} 'unsafe-inline'; script-src 'nonce-${nonce}';">
<style>
body{font:13px var(--vscode-font-family);color:var(--vscode-foreground);padding:16px;max-width:1000px;margin:auto}
.row{display:flex;gap:8px;align-items:center;flex-wrap:wrap}button{color:var(--vscode-button-foreground);background:var(--vscode-button-background);border:0;padding:6px 12px}
button:disabled{opacity:.5}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:var(--vscode-textCodeBlock-background);padding:12px;border-radius:4px}
.muted{color:var(--vscode-descriptionForeground)}
</style></head><body>
<h2>S3 Trace Replay</h2><p class="muted">Historical event navigation only — this does not control a running S3 program. This viewer bounds and displays parsed JSON; use “S3: Debug Trace (Postmortem)” for strict schema and digest validation.</p>
<div class="row"><button id="prev">Previous</button><button id="next">Next</button><span id="position"></span></div>
<pre id="event">Choose an S3 execution trace to begin.</pre><pre id="identity"></pre>
<script nonce="${nonce}">
const vscode=acquireVsCodeApi();let events=[];let index=0;let identity={};
const eventBox=document.getElementById('event');const pos=document.getElementById('position');
function render(){const event=events[index];eventBox.textContent=event?JSON.stringify(event,null,2):'No events';pos.textContent=events.length?('Event '+(index+1)+' / '+events.length):'0 events';document.getElementById('prev').disabled=index<=0;document.getElementById('next').disabled=index>=events.length-1;}
document.getElementById('prev').addEventListener('click',()=>{if(index>0){index--;render();}});
document.getElementById('next').addEventListener('click',()=>{if(index+1<events.length){index++;render();}});
window.addEventListener('message',({data})=>{if(data?.type==='trace'){events=data.events;identity=data.identity;document.getElementById('identity').textContent=JSON.stringify(identity,null,2);index=0;render();}});
vscode.postMessage({type:'ready'});
</script></body></html>`;
}

async function showTrace(context) {
  const uri = await pickTrace();
  if (!uri) return;
  try {
    const trace = await loadTrace(uri);
    const panel = vscode.window.createWebviewPanel("s3TraceViewer", "S3 Trace Replay", vscode.ViewColumn.Active, {
      enableScripts: true,
      localResourceRoots: [],
    });
    panel.webview.html = viewerHtml(panel.webview);
    panel.webview.onDidReceiveMessage((message) => {
      if (message && message.type === "ready") {
        panel.webview.postMessage({
          type: "trace",
          events: trace.events,
          identity: {
            trace_id: trace.trace_id,
            compiler_sha: trace.compiler_sha,
            program_source_sha256: trace.program_source_sha256,
            termination: trace.termination,
            truncated: trace.truncated,
          },
        });
      }
    }, undefined, context.subscriptions);
  } catch (error) {
    void vscode.window.showErrorMessage(`Unable to open S3 trace: ${error.message}`);
  }
}

async function debugTrace() {
  const uri = await pickTrace();
  if (!uri) return;
  const config = {
    type: "s3-trace",
    request: "launch",
    name: "S3 Postmortem Trace",
    tracePath: uri.fsPath,
  };
  try {
    const started = await vscode.debug.startDebugging(undefined, config);
    if (!started) void vscode.window.showErrorMessage("VS Code did not start the S3 trace adapter.");
  } catch (error) {
    void vscode.window.showErrorMessage(`Unable to start S3 trace replay: ${error.message}`);
  }
}

function activate(context) {
  context.subscriptions.push(
    vscode.commands.registerCommand("s3.openTrace", () => showTrace(context)),
    vscode.commands.registerCommand("s3.debugTrace", debugTrace),
    vscode.debug.registerDebugAdapterDescriptorFactory("s3-trace", {
      createDebugAdapterDescriptor(session) {
        const s3Root = findS3Root(context.extensionPath);
        if (!s3Root) {
          vscode.window.showErrorMessage("Install this extension from the S3 checkout's labs/devplatform directory.");
          return undefined;
        }
        const packageRoot = path.resolve(context.extensionPath, "..", "..");
        const python = vscode.workspace.getConfiguration().get("s3devPlatform.pythonPath", "python");
        const env = { ...process.env };
        env.PYTHONPATH = [s3Root, packageRoot, env.PYTHONPATH].filter(Boolean).join(path.delimiter);
        const cwd = session.workspaceFolder?.uri.fsPath || s3Root;
        return new vscode.DebugAdapterExecutable(python, ["-m", "s3devplatform.cli", "dap"], { cwd, env });
      },
    }),
  );
}

function deactivate() {}

module.exports = { activate, deactivate };
