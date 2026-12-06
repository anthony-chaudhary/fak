# Git-Free Preparation into One Native Landing Boundary

- **Status:** `[DESIGN-ONLY]` — architecture specification for `#14164`. No importer, executed benchmark, or speedup is implemented or claimed by this document.
- **Audience:** Contributors and bounded preparatory workers operating in resource-limited or clone-free environments.
- **Scope:** Regular text file modifications transferred via one relative-path envelope into Fak's existing native landing boundary.

## 1. Problem & Boundary

Preparatory workers in constrained environments can produce verified text edits and focused test evidence without holding a full Git clone, publication lease, or full CLI bootstrap. Today, handing that work to the native publisher requires bespoke path rebinding and manual receipt reconciliation.

This architecture defines **one versioned, relative-path preparation envelope** (`fak.gitfree-prep.v1`) that carries selected inputs, postimage hashes, and scoped evidence into the existing native publisher while preserving:

- Native ownership and lease admission on the landing side.
- Mandatory non-build guards (DCO, comment hygiene, file admission, boundary checks).
- Fail-closed conflict detection against pinned base blob hashes.

## 2. Worked Two-Text-File Envelope (`fak.gitfree-prep.v1`)

All paths are repo-relative POSIX paths (no leading `/`, no `..`, no symlinks). Regular text files only in v1.

```json
{
  "schema": "fak.gitfree-prep.v1",
  "repo": "anthony-chaudhary/fak",
  "base_commit": "606d201c72000000000000000000000000000000",
  "subject": "fix(example): bound retry backoff (fak example)",
  "files": [
    {
      "path": "internal/example/retry.go",
      "op": "modify",
      "base_sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
      "post_sha256": "2c26b46b68ffc68ff99b453c1d30413413422d706483bfa0f98a5e886266e7ae",
      "encoding": "utf-8",
      "content": "package example\n\nfunc BackoffSeconds(n int) int {\n\tif n > 5 {\n\t\treturn 32\n\t}\n\treturn 1 << n\n}\n"
    },
    {
      "path": "internal/example/retry_test.go",
      "op": "create",
      "base_sha256": "",
      "post_sha256": "4e07408562bedb8b60ce05c1decfe3ad16b72230967de01f640b7e4729b49fce",
      "encoding": "utf-8",
      "content": "package example\n\nimport \"testing\"\n\nfunc TestBackoffCap(t *testing.T) {\n\tif got := BackoffSeconds(10); got != 32 {\n\t\tt.Fatalf(\"got %d, want 32\", got)\n\t}\n}\n"
    }
  ],
  "evidence": [
    {
      "kind": "go_test",
      "package": "./internal/example",
      "command": "go test ./internal/example -run '^TestBackoffCap$' -count=1",
      "exit_code": 0,
      "advisory": true
    }
  ]
}
```

Preparatory `evidence` entries are **advisory**; the native publisher re-runs mandatory guards and scoped witnesses on the materialized landing worktree before committing.

## 3. Exact Existing API Mapping

| Envelope Stage | Existing Fak Boundary | Role |
| --- | --- | --- |
| Worktree allocation & isolation | `internal/workerworktree` (`fak worktree worker prepare`) | Materializes a detached trunk worktree owned by the landing publisher. |
| Path admission & policy floor | `internal/safecommit` / `FILE_ADMISSION` | Rejects banned scripts (`.ps1/.sh/.bat/.cmd`), out-of-tree writes, and comment-hygiene violations. |
| Red-then-green symptom check | `internal/witness` (`ResolveSymptomWithDetail`) | Re-verifies `fix(*)` commits against parent vs. candidate on the publisher's worktree. |
| Signed trunk integration | `fak worktree worker land` / `fak commit --path` | Stages only declared envelope `files[].path`, signs with DCO (`-s`), and lands on `main`. |

## 4. Relocation & Conflict Examples

1. **Base SHA mismatch (`BASE_SHA_MISMATCH`):** Target `internal/example/retry.go` on landing `HEAD` has SHA-256 `aaaa...`, but the envelope pins `base_sha256: "e3b0..."`. The importer refuses to overwrite and exits non-zero without touching the worktree; the caller rebases against current `HEAD`.
2. **File relocated upstream (`TARGET_MISSING`):** `internal/example/retry.go` was moved to `internal/retry/backoff.go` on `main`. Because `op: "modify"` requires the exact path and `base_sha256` to exist, the importer fails closed with `TARGET_MISSING` rather than fuzzy-guessing a destination.
3. **Create collision (`TARGET_EXISTS`):** `op: "create"` targets `internal/example/retry_test.go`, which already exists on `HEAD`. Fails closed with `TARGET_EXISTS`.
4. **Path traversal or non-regular file (`INVALID_PATH`):** Any path containing `..`, an absolute prefix, or a symlink target is refused before any filesystem write.

## 5. Bounded Implementation Acceptance Recipe

A future implementation issue building the importer must satisfy all five checks before claiming `[SHIPPED]`:

1. **Schema & digest validation:** Round-trip tests verify `fak.gitfree-prep.v1` rejects missing fields, `post_sha256` mismatch, and `INVALID_PATH`.
2. **Conflict fail-closed matrix:** Unit tests prove `BASE_SHA_MISMATCH`, `TARGET_MISSING`, and `TARGET_EXISTS` leave the target worktree byte-identical.
3. **Publisher integration:** A two-text-file envelope materializes cleanly into a detached `fak worktree worker` tree and passes `gofmt`, `go vet`, and `internal/witness` without touching shared root.
4. **Measurement (deferred):** Any performance claim must measure source bytes transferred, Git process count, CLI builds, duplicate checks, and end-to-end wall time against the tuned current route on the same host.
5. **Scope ceiling:** v1 supports regular UTF-8 text files (`create` / `modify` / `delete`) only; binary blobs, mode bits, and renames remain out of scope until v2.
