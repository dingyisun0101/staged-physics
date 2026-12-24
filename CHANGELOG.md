# Release notes

## 0.2.0 · 2026-12-24

This breaking release rebuilds the physics interface on `staged-math 0.4.0`. Standalone laws and connection rules remain usable without an execution context.

- Select `chain` or `particles` for typed state and evolution. Use `parallel` to share CPU workers and `cuda` for the supported resident implementations. Review feature choices when upgrading.
- The new API distinguishes geometric neighbors from persistent connections. Declare observations and connection updates explicitly. Revalidate old models and checkpoints before use.
- CPU worker selection for particle workloads has outstanding performance limits. The recorded timing studies describe specific hardware and revisions. They do not establish a uniform overhead bound across all inputs.
