const path = require("path");
const fs = require("fs");
const vscode = require("vscode");

function findS3Root(startPath) {
  let current = path.resolve(startPath);
  for (let depth = 0; depth < 10; depth += 1) {
    if (fs.existsSync(path.join(current, "bootstrap", "s3", "ternary.py")) &&
        fs.existsSync(path.join(current, "labs", "_shared", "compiler.py"))) {
      return current;
    }
    const parent = path.dirname(current);
    if (parent === current) break;
    current = parent;
  }
  return undefined;
}

function activate(context) {
  const factory = {
    createDebugAdapterDescriptor(session) {
      const program = session.configuration.program;
      const programUri = typeof program === "string" ? vscode.Uri.file(program) : undefined;
      const folder = session.workspaceFolder || (programUri && vscode.workspace.getWorkspaceFolder(programUri));
      if (!folder) {
        vscode.window.showErrorMessage("S3 Live Debugger requires a workspace folder.");
        return undefined;
      }

      const settings = vscode.workspace.getConfiguration("s3LiveDebugger", folder.uri);
      const python = session.configuration.pythonPath || settings.get("pythonPath", "python");
      const packageRoot = path.resolve(context.extensionPath, "..", "..");
      const s3Root = findS3Root(context.extensionPath) || findS3Root(folder.uri.fsPath);
      if (!s3Root) {
        vscode.window.showErrorMessage("Open the S3 checkout or install this extension from its labs/devplatform directory.");
        return undefined;
      }
      const env = { ...process.env, ...(session.configuration.env || {}) };
      env.S3_LIVE_DEBUG_ROOT = folder.uri.fsPath;
      env.PYTHONPATH = [s3Root, packageRoot, env.PYTHONPATH].filter(Boolean).join(path.delimiter);

      return new vscode.DebugAdapterExecutable(
        python,
        ["-m", "s3devplatform.live.dap"],
        { cwd: folder.uri.fsPath, env }
      );
    }
  };

  context.subscriptions.push(vscode.debug.registerDebugAdapterDescriptorFactory("s3-live", factory));
}

function deactivate() {}

module.exports = { activate, deactivate };
