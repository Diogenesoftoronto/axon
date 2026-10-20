# Altum agent guide

Altum provides shared developer context through recursive language models. Rust source is in src/; build with `cargo build --release`.

The engine uses ouros for sandboxed Python and genai for multiple providers. **Each RLM level owns its own ouros sandbox.** At depth < max_depth, llm_query() spawns a full sub-RLM with a separate sandbox. Default model is `hf:minimax/minimax-m2.5` via Synthetic and --base-url.

Read the [RLM explanation](https://alexzhang13.github.io/blog/2025/rlm/) before changing the scaffold. Prefer simple, deliberate, minimally invasive solutions.

## Modal work

Consult current [documentation](https://modal.com/docs), [examples](https://modal.com/docs/examples) and [reference](https://modal.com/docs/reference) for exact syntax. Use `import modal` and qualified names; name Apps, Volumes and Secrets in kebab-case. Do not introduce deprecated features.

- Functions have separate containers/images and resource requirements. Put per-function dependencies in attached Image definitions; imports may belong inside functions. Global code must work locally and in every relevant image.
- Cloud calls remain cloud execution during development; use Environments to separate development/production.
- .remote() invokes remotely, .local() uses the caller context (not necessarily the local machine), .map() maps, and .spawn() returns without waiting. Terminating the App terminates spawned functions.
- Use Cls lifecycle hooks for stateful startup/shutdown, Secrets for credentials and Sandboxes for arbitrary execution.

Commands: `modal run path/to/your/app.py` or `modal run -m module.path.to.app`; `modal serve modal_server.py` for hot-reloaded endpoints; deploy with `modal deploy path/to/your/app.py` or `modal deploy -m module.path.to.app`. `modal app logs <app_name>` streams logs. Stop serve/log streams with Ctrl+C. Use `modal --help` / resource --help for management. Wrap app.deploy() in `with modal.enable_output():` for output.

Read [AGENT_REFERENCE.md](AGENT_REFERENCE.md), the exact original, on demand for Modal images, GPU settings, endpoints, schedules, lifecycle and resource examples.
