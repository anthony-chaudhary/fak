<!-- fak-generated: projectassets guidance gemini; canonical=AGENTS.md sha256=f3d088301351734ac6a291617ced520622468ea5918cc1d8c2ce19b399cff1a6; generator=.claude/project-assets.json; do not edit -->
# Gemini CLI context: fak

> Thin generated adapter. The canonical build, test, repo-map, and rules live in [`AGENTS.md`](AGENTS.md); read it first. Humans: [`README.md`](README.md) and [`CONTRIBUTING.md`](CONTRIBUTING.md).

## Gemini-only guidance

- **Delegate substantive work and keep the coordinator context clean**: use isolated workers; ground claims in `go test`/`fak validate`; prefer `Read`/`Edit`/`Glob`/`Grep`.
- **Response & circuit-break**: follow the operator response guidance in [`AGENTS.md`](AGENTS.md); on guard denial run `fak recover <TOKEN>`; emit `ABSTAIN` on lock invariants, `internal/abi`, or SIMD/CUDA.
- **Wire hygiene**: enforce turn alternation, strip `$schema`/`additionalProperties`, backfill array `items`, preserve `thoughtSignature`.

Integration: [`docs/integrations/gemini-cli.md`](docs/integrations/gemini-cli.md) · Ref: [`docs/agent-reference.md`](docs/agent-reference.md).
