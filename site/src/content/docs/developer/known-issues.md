---
title: Known issues
---

These issues were found while writing the documentation (October 2026). They have not been fixed yet.
Delete each entry once it is resolved.

---

## Bugs

| Issue | Where | Effect |
|---|---|---|
| Some running jobs can't be interrupted | engine/model_adapters, operations/task_manager.py | **Stop** ends generation at its next step, but a Stable Audio RF inversion (`invert_audio` in stable-audio-tools has no per-step hook) and host jobs (scatter, recombine, import, export) run to the end. Their results are still discarded. |

---

## Inconsistencies

- **"Exemplar" has two meanings.** It is an individual's rendered output, and also Diffracture's
  "exemplar classifier" used for channel clustering.
- **The `wrap_individual` form** restricts its precursor to audio, but its `initiator_types` also
  include image, grating and latent. A node field's `filter` takes only one type, so fixing it
  needs list support in `forms.ts`, `NodeSelectorList.svelte` and the graph's pick mode.
- **No backend code creates `bundle` nodes,** although the frontend and recombine both handle them.
- **Auto-exemplars from several parents** only inherit the *first* parent's exemplar context.

---

## Dead or stale code

- `backend/tmp/cache/*` is tracked in git even though `tmp` is gitignored.
- `cytoscape-expand-collapse` is still a dependency in `package.json`, but nothing imports it.

---

## Packaging and environment

- **Packaged builds don't ship the backend.** `electron-builder.yml` has no `extraResources` for the
  backend.
- **macOS setup is untested.** `backend/setup.sh` and the `bin/python` launch path haven't been run
  on a Mac. The backend has no MPS device selection, so Macs fall back to the CPU.
- **`DATA_ROOT` is unused.** Electron sets it, but Python never reads it.
- **The dev backend window isn't closed on quit.** It is started with `cmd /c start`.
- **`.env.example` is misleading for compose.** It suggests `ENGINE_URL=http://127.0.0.1:5001`, but
  compose publishes no ports.
- **The semantic label bank is gitignored.** `backend/data/` is ignored, so a fresh clone gets no
  spring-edge labels, and nothing warns about it.
- **Fail-fast violation** (AGENTS.md §4): `RemoteEngine.get_supported_operations` silently falls
  back to the local operations list. Raising instead would make `/operations` fail as a whole and
  hide the host operations too, so the endpoint needs to report the engine error separately first.
