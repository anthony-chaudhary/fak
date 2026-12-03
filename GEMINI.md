<!-- fak-generated: projectassets guidance gemini; canonical=AGENTS.md sha256=2ab5333df5e13bac848c0c03b1e08203064a2b7f94a26f889384374f7017fec2; generator=.claude/project-assets.json; do not edit -->
# Gemini CLI context: fak

> Thin generated adapter. The canonical build, test, repo-map, and rules live in [`AGENTS.md`](AGENTS.md); read it first. Humans: [`README.md`](README.md) and [`CONTRIBUTING.md`](CONTRIBUTING.md).

## Gemini-only guidance

- **Delegate substantive work and keep the coordinator context clean**: use guarded headless agents or isolated workers for investigation, implementation, tests, and review; retain only decisions and compact witnessed evidence in the primary context.
- **Trunk and commits**: stay on `main` (detached worker worktrees only, via `fak worktree worker prepare|land|reap`); commit with `fak commit --path <p> -m "<subject> (fak <leaf>)"`; run `go` from the repo root.
- **Token and diff economy**: follow the operator response guidance in [`AGENTS.md`](AGENTS.md), skip filler, and confine diffs to the requested lines.
- **Circuit-break tool loops**: on guard denial or failure, read the receipt and run `fak recover <TOKEN>` or pivot instead of repeating the call.
- **External verification and discrete tools**: ground claims in observed `go test` / `fak validate` receipts; prefer structured file tools (`Read`, `Edit`, `Glob`, `Grep`) over shell pipelines.
- **Scoped abstention**: emit `ABSTAIN` with diagnostic context on concurrency lock invariants, `internal/abi`, or low-level SIMD/CUDA mechanics.
- **Wire and schema hygiene**: enforce turn alternation (auto-continue trailing model turns to avoid HTTP 400), strip `$schema` and `additionalProperties`, backfill `items` on array params, and preserve `thoughtSignature` tokens ([analysis](docs/notes/2026-09-03-gemini-3.8-flash-initial-feedback-and-guidance.md)).

Gemini CLI integration: [`docs/integrations/gemini-cli.md`](docs/integrations/gemini-cli.md). Doc map: [`llms.txt`](llms.txt).
