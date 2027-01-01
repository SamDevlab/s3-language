# Playground trust boundary

The Playground binds only to an IP loopback address and uses the single-threaded standard-library HTTP server, so it has no unbounded request-thread fanout. Requests require a per-process random header token rendered into the local page, a same-origin `Origin` when present, `application/json`, and a bounded decimal `Content-Length`. Responses disable caching and MIME sniffing. The UI uses `textContent`, a restrictive CSP, and no remote scripts/assets.

`/api/analyze` accepts browser text but only calls the current compiler checkout's compile pipeline. It does not execute the submitted program. `/api/run-curated` and `/api/trace-curated` accept exactly one allowlisted example ID and reject extra fields; they load the selected example from the current S3 checkout and enforce execution limits. There is no generic `/api/run` route.

This is a local development tool, not an OS sandbox. Arbitrary browser-provided code execution remains disabled. Curated example execution is limited to the allowlisted files in the current checkout; the API must not be rebound to a public interface, and the local checkout and selected examples must be trusted.
