# S3 Trace Tools for Visual Studio Code

This local extension provides a bounded JSON trace viewer and starts the S3 DevPlatform's Debug Adapter Protocol (DAP) adapter for postmortem trace navigation. It does not compile or execute source code. DAP `next`/`stepIn`/`stepOut`/`stepBack` navigate recorded events; they do not pause, resume, or rewind a live process.

## Install from a local VSIX

1. Install the extension locally from this S3 checkout and select a Python interpreter with pytest and the optional `devplatform` extra.
2. Set `s3devPlatform.pythonPath` to that Python executable if `python` does not select it.
3. Install the locally built `.vsix` through VS Code's **Install from VSIX...** command.
4. In the Playground, generate a trace from a curated example and choose **Download trace for VS Code**; then run **S3: Open Trace Viewer** or **S3: Debug Trace (Postmortem)** and select the downloaded trace.

The extension is not published to the Marketplace. The DAP adapter performs strict schema and digest validation when it launches a trace. The standalone viewer limits file size and event count, escapes content through DOM `textContent`, and does not interpret trace strings as HTML.
