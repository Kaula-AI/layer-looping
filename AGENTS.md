# AGENTS.md — `layer-looping`

Public Kāula research repo (arXiv candidate). Start with `README.md`, `DESIGN.md`, `SPEC.md`, `docs/findings.md`, and `paper/`.

## Scope Boundary (Do Not Mix Sibling Repos)
- **In-scope:** Dynamic paths through transformer layers — **layer skipping, layer looping / recurrent depth, per-token or per-prompt depth routing, and training recurrence into models**.
- **Out-of-scope (belongs in sibling repos — stop and ask before crossing):**
  - Fine-grained neuron/connection/weight rewiring & counterfactual credit prediction → `structural-credit`
  - Sealed LLM-agent editing benchmark harness → `surgery-bench` (`Rewire`)
  - Self-editing / peer-editing LLM ring → `self-edit-ring`
  - LLM editor reshaping a model into a smaller rule-based model → `cognitive-core`
  - Activation-reading external memory without weight edits → `branching-memory`
- **Gate #0 on every new `SPEC*.md` & design review:** Confirm the mechanism belongs strictly to `layer-looping` and does not duplicate a sibling repo.

## Kāula Research & Repo Practice
- State the decision an experiment informs, the claim under test, and plausible alternative explanations. Log dated design decisions in `DESIGN.md`.
- Match compute and intervention budgets; charge router/adapter FLOPs and real wall-clock latency honestly; tune baselines symmetrically on separate seeds; run an independent design review and freeze `SPEC*.md` before main runs.
- Make runs resumable with atomic outputs and clean provenance. Recompute all paper tables/figures from raw artifacts.
- Ask Tyler where to put large downloads/packages and get explicit cost approval before any paid GPU or API use. Terminate and verify cloud pods absent immediately after syncing artifacts.
- Preserve local results, untracked artifacts, stashes, and worktrees. Stage by named path when committing. Keep credentials out of commits; get authorization before publishing or pushing public changes.
