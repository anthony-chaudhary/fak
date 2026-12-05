# Contributing to fak

> **Primary audience:** people preparing and shipping a code or documentation change to this repository. Autonomous coding agents follow the same contributor contract because the repository gates enforce it below the agent layer.

This is the maintained contributor route. Establish a working checkout, choose the route for your change, and run the matching checks. Land only a fully gated, explicitly scoped change on `main`.

The sections are sequential: complete the single next action below first, then continue to route selection and setup. Product evaluation starts at [`README.md`](README.md), and production operation starts at [`docs/operator/`](docs/operator/). Day-one orientation for a fresh clone lives in [`docs/engineering/first-day.md`](docs/engineering/first-day.md).

**Next action:** from the repository root, run `go version` and confirm Go 1.26 or newer. The `go.mod` toolchain directive can fetch the required toolchain automatically.

## First: which contributor are you?

This page serves two audiences with different mechanics. Pick your row before reading on, because several rules below apply to only one of them.

| You are… | How your change lands | Read |
|---|---|---|
| An outside contributor (no write access to this repository) | Fork → branch on your fork → pull request | [Fork and open a pull request](#fork-and-open-a-pull-request), then the route table and the licensing section |
| A maintainer or an in-repo agent (working in the shared `main` checkout) | Commit directly to `main` by explicit path | Everything, including [Set up and verify the checkout](#set-up-and-verify-the-checkout) and the trunk rules in [Development workflow](#development-workflow) |

If you are not sure, you are an outside contributor. The direct-to-`main` workflow described later requires push access to `anthony-chaudhary/fak`; it is unsuitable for a first PR.

## Fork and open a pull request

The standard GitHub flow requires no write access to this repository, and the trunk guard never sees your fork.

```bash
# 1. Fork on GitHub, then clone YOUR fork
git clone https://github.com/<your-username>/fak.git
cd fak
git remote add upstream https://github.com/anthony-chaudhary/fak.git

# 2. Branch on your fork — branches are fine here; the no-branches rule
#    below governs the maintainers' shared checkout, not your fork.
git checkout -b my-change

# 3. Make the change, then check it (see "What your PR needs to pass")
go build ./... && go vet ./...
go test ./internal/<package-you-touched>/...

# 4. Commit with a DCO sign-off — this one IS required (see Licensing)
git commit -s -m "docs(readme): fix the install path"

# 5. Push to your fork and open a PR against anthony-chaudhary/fak main
git push origin my-change
```

Then open the pull request on GitHub and fill in the contributor section of the template.

### What your PR needs to pass

Run the check that matches your change. CI runs the full gate on the PR, so you do not need to reproduce it locally.

| Your change | Run before pushing |
|---|---|
| Go code | `go build ./...`, `go vet ./...`, and the tests for the package you touched (`fak test ./internal/<pkg>/` or `.\test.ps1 ./internal/<pkg>/` on Windows) |
| Documentation | Confirm every link you added or moved resolves |
| Anything | `git commit -s` (DCO sign-off, enforced) |

You do not need `python tools/install_trunk_guard.py`, `make ci`, or `fak-dev ci-preflight` for a forked PR. Those are shared-checkout gates described further down; a maintainer runs the equivalent before your change lands on `main`.

Keeping your fork current:

```bash
git fetch upstream && git merge upstream/main
```

**Windows:** `go build` and `go vet` work natively. Running the *test suite* can hit Microsoft Defender Antivirus real-time ML detections that quarantine freshly compiled test binaries. That is an OS quirk rather than a code failure. Run the tests under WSL if you need them; see the Windows note in [`GETTING-STARTED.md`](GETTING-STARTED.md).

## Connect the change to an operator problem

Before choosing an implementation route, use the canonical [problems fak exists to solve](docs/problems-we-solve.md) in its two distinct roles.

For S2+ epics, new subsystems, and architectural changes, classify the work's problem centrality (`Core`/`Enabling`/`Stewardship`/`Peripheral`) to show how directly it advances fak's connected user problems. Next, run all four P1–P4 checks: managed context and net-true efficiency, plus bounded adaptation and integrated operations. Then fill For / Problem / Today / Better because / Witness.

Do not pick a single P-number as a priority label. Atomic S0/S1 leaves (1–3 files, single-package, or doc-sized fixes) are exempt from the 4x P1–P4 ceremony. This keeps larger changes anchored to removed operator burden while infusing product values through design, implementation, proof, and review. Product direction differs from shipped evidence: use [`CLAIMS.md`](CLAIMS.md) and the relevant captured witness for completion claims.

### Move forward over conclusions

When evaluating architectures, diagnosing performance regressions, or documenting experiments, focus on forward momentum rather than terminal conclusions. Skip defeatist summaries (*"X didn't work ... therefore we suck..."*), and state the concrete forward action (*"the next step to get better performance is X"*). Every negative measurement eliminates a variable; identify the next checkable step, lever, or hypothesis.

## Choose the route for your change

| Change | Start here | Proof before landing |
|---|---|---|
| Existing Go package or CLI behavior | The owning package under `internal/` or `cmd/fak/` | A behavior test that fails before the fix and passes after it |
| New subsystem capability | [`EXTENDING.md`](EXTENDING.md) and [`ARCHITECTURE.md`](ARCHITECTURE.md) | A leaf implementation, architecture gate, correctness witness, and measured gain where performance is claimed |
| New tool or automation | Go sub-module under `tools/<name>/` or `cmd/` application | Implemented in Go (nested module or `cmd/` verb); random shell/PowerShell scripts refused by `FILE_ADMISSION` |
| Documentation | The audience route in [`INDEX.md`](INDEX.md) | Every changed local link resolves, and an independent reader restates the audience, job, choices, and next action; visual defects also require a captured render |
| CI/CD contract | [`docs/ci/ci-spec-change-migration.md`](docs/ci/ci-spec-change-migration.md) | All consumers migrated together and `fak-dev ci-preflight` on the committed tip |

New here and want a bounded first change? Choose an open [`good first issue`](https://github.com/anthony-chaudhary/fak/labels/good%20first%20issue) or a doc-sized item from the [good-first popularization board](docs/adoption/good-first-tasks.md). Avoid inventing work from an old planning note when a current issue or authority disagrees.

## Set up and verify the checkout

If authentication or transport blocks an authorized publication, use [contributor Git recovery](docs/contributor-git-recovery.md) to distinguish account, integration, and network failures and verify the actual remote result.

> **Maintainers and in-repo agents only.** This section describes the shared `main` checkout. If you are contributing from a fork, you already have what you need in [What your PR needs to pass](#what-your-pr-needs-to-pass) and can skip to [Licensing](#licensing--read-this-before-your-first-pr).

1. **Maintainers and in-repo agents only (once per clone).** Work from the repository root on `main`; this repository avoids contributor feature branches.

   Check `git config --get core.hooksPath` and ensure it reports `.githooks`. If not, run `git config core.hooksPath .githooks` (legacy clones may point to `tools/githooks` via `python tools/install_trunk_guard.py`). The guard polices direct commits to this shared `main`. It has no role in a fork, so skip it entirely for pull requests.

2. **Everyone: the compile check.** If `fak-dev` is missing from your `PATH`, install it once from the checkout with `go install ./cmd/fak-dev`. It lands in your Go bin directory (`%USERPROFILE%\go\bin` on Windows, `$HOME/go/bin` elsewhere); add that directory to your `PATH` if needed.

   Compile without writing an in-tree binary via `fak-dev buildcheck --vet`. This avoids interference from a peer's untracked Go files; from a fork, plain `go build ./... && go vet ./...` is equivalent. If no usable `fak` binary exists yet, build to a unique temporary path (`go build -o <temp-path> ./cmd/fak`) and use that binary for subsequent checks.

3. **Everyone runs *a* proof; direct-to-`main` work uses `fak validate --mine <paths> --smoke`.** Run the proof matched to the change. `make test-fast` is the optional ~2-second smoke tier (build, vet, and `go test -short ./...`, skipping weight-backed model witnesses). `make test-affected` provides a 30-second inner loop over changed packages and their importers.

   Standardize pre-commit verification on `fak validate --mine <paths> --smoke`. It runs build, vet, and trunk tests plus your changed paths. The `make ci` target is reserved for CI, releases, and pre-push verification. It chains 20 targets, including full `go test ./...` over the weight-backed model oracle (`-timeout=25m` in CI). Avoid blocking everyday commits on it.

   From a fork, run only the tests for the package you touched; CI runs the full gate on the PR (see [What your PR needs to pass](#what-your-pr-needs-to-pass)). On native Windows, run tests through `./test.ps1` under WSL because Microsoft Defender Antivirus real-time ML quarantines newly compiled test executables. Build and vet remain native-safe.

4. **Maintainers and in-repo agents only (direct-to-`main`).** After the explicit-path commit and before push, run `fak-dev ci-preflight` as the required committed-tip gate in a clean temporary checkout, independent of the peer-dirty working tree.

   "Green" means `fak validate --mine <paths> --smoke` before the commit and `fak-dev ci-preflight` after it (with `make ci` reserved for CI, releases, and pre-push). A forked PR has no push-to-`main` step, so this gate does not apply to it.

Build-profile details and platform commands live in [`docs/dev-tooling.md`](docs/dev-tooling.md). Its [proof-depth matrix](docs/dev-tooling.md#match-proof-to-activation-depth) distinguishes five depths: working overlay, prospective native link, and committed tip, plus installed copy and running activation. A pass at one depth never proves a later depth. `AGENTS.md` is the machine-oriented authority for shared-tree recovery, proof capture, and guarded commit mechanics.

## Route context

| Dimension | Current contract |
|---|---|
| Mode | Two source-contribution routes: a forked PR (no write access) and direct commits in the shared `main` checkout. Installed-binary operation belongs to the operator route. |
| Generation | This page is the current `gen/now` contributor front door. Historical release notes and planning records do not override it. |
| Lifecycle | Fork: choose an issue → branch → implement one change → run checks → `git commit -s` → open PR. Shared checkout: choose an issue → implement → capture proof → run gate → commit explicit paths → push `main`. |
| Support | Contributor setup, architecture choice, tests, commit rules, and issue reporting are covered here; product use and production recovery are routed elsewhere. |

## Licensing — read this before your first PR

The fak kernel is Apache-2.0 (`LICENSE`); the project keeps layered-licensing optionality open while Netra is the steward (see `CLA.md`). Every contribution is gated by two things (one binding today, one staged):

1. **DCO sign-off on every commit** *(binding today, enforced by a git hook)*: the Developer Certificate of Origin (<https://developercertificate.org/>). It certifies you wrote the change (or have the right to submit it). Add it with:

   ```
   git commit -s -m "your message"
   ```

   This appends a `Signed-off-by: Your Name <you@example.com>` trailer. The name and email must match your commits.

2. **CLA acceptance** *(staged; the text is a draft pending Netra's legal review and not yet binding)*: see `CLA.md`. The CLA grants Netra the copyright/patent license (including the sublicense right) that keeps the project's layered-licensing optionality open while Netra is the steward.

   The sign-off ritual is staged now so the infrastructure is ready before the first external PR, though the exact instrument may change on counsel's review before it is declared final. Until an automated CLA-assistant is wired up, state in your first PR: *"I have read the CLA Document and I hereby sign the CLA"*. That acknowledges the text is a draft subject to revision. Corporate contributors (employer owns the IP) need a Corporate CLA; contact Netra.

> **Why both, and why now:** the DCO is cheap provenance, while the CLA is the relicense-enabling grant. Landing them *before the first external PR* is the one irreversible, time-sensitive licensing move. The `CLA.md` text is a draft pending Netra's legal review; the infrastructure is in place, and the exact instrument is counsel's call.

Contributions are accepted inbound = outbound. Your change is licensed to the public under the same license that governs that part of the tree (today, Apache-2.0 for the kernel). That applies in addition to the CLA grant to Netra.

## Third-party attribution granularity

Public license notices carry only the license-required minimum. Include donor project identity, repository URL, and pinned revisions. Also include verbatim copyright notices, full license texts, and a "Changes were made" statement. This applies to `NOTICE.md`, `THIRD_PARTY_NOTICES.md`, and `third_party/*/NOTICE`.

Never add fak-side detail to a notice. Prohibited details include:

- `internal/` paths, symbol or type names, and `FAK_*` environment variables.
- Build tags or test names.
- Adaptation narratives ("Changed for Fak"), donor-side file/line anchors, or "Source units" lists.
- Feature-mapping section titles, wiring or architecture descriptions, or links to internal port dossiers.

Keep one `## <Donor project>` section per donor project and list all pinned revisions inside that single section. In source-file headers, keep only the donor name, pinned revision, and license id. Add the verbatim copyright and a pointer to `THIRD_PARTY_NOTICES.md`, and omit donor-file mapping or adaptation narration in comments.

Rationale: over-specific attribution reveals the internal build recipe (which internal files implement which donor, and how ports are fused), which is competitive alpha that must stay out of the public repo. Enforced by `go test ./internal/noticeguard`, a regression guard that refuses over-specific notices.

## Go sub-modules, applications, and tooling preference (no new scripts)

New repository tooling and automation must be written in Go rather than Python, PowerShell, or shell scripts. Prefer Go sub-modules (quarantined nested modules) and Go applications (`cmd/` binaries or Go leaves) over `.ps1`, `.sh`, `.bat`, or `.cmd` scripts.

If a useful tool needs dependencies outside the root module's reviewed budget, keep them out of the root and avoid falling back to scripts. Use a quarantined nested module instead:

- Keep a small, stdlib-only façade in `tools/<name>/` so callers retain `go run ./tools/<name> ...`.
- Place the dependency-heavy implementation below it, conventionally `tools/<name>/<dep-heavy>/go.mod`.
- Have the façade enter or invoke that module explicitly, hiding the module boundary.
- Run `go test ./internal/dependencyquarantine` before submitting.

Random ad-hoc scripts (`.ps1`, `.sh`, `.bat`, `.cmd`) are prohibited. The git file-admission pre-commit filter (`FILE_ADMISSION`) blocks any new, un-grandfathered scripts from being committed.

The gate pins the root `go.mod` require set and `go.sum`, and walks for nested `go.mod` files instead of maintaining a list. It checks every `tools/` façade for non-stdlib imports, then builds and tests every discovered nested module in CI. Any intentional root dependency-budget change must update the allowlist in the same reviewed change.

## Development workflow

> **Mixed audience: check the marker on each rule.** Four rules below are shared-checkout mechanics that a forked PR never performs: setup route, work directly on `main`, and explicit-path commits, plus verification trailers.

> The other rules apply to anyone touching this code, fork included. If you are contributing from a fork, your required checks end at [What your PR needs to pass](#what-your-pr-needs-to-pass); read the rest for context only.

### Spine-first and documentation checks

- **Start from the setup route above, and build the working spine before broad proof or optimization.** For new work, follow [`docs/spine-first-defaults.md`](docs/spine-first-defaults.md): connect the smallest applied end-to-end path, capture its witness, and then expand coverage or optimize against that baseline. For a subsystem optimization, continue through [`EXTENDING.md`](EXTENDING.md); for an existing package, run its focused tests before the repository-wide gate.

- **Touching docs? Keep the scorecard honest.** Run `python tools/docs_scorecard.py --scope reachable` to grade every reader-reachable doc on five KPIs: freshness, link integrity, and structure, plus readability and evidence. It counts *doc-debt*, the concrete defects a cold reader can hit. Examples include dead links, stale install pins, and unresolved placeholders. It also catches missing titles, strawman headlines, and orphans.

  It is read-only; a non-zero exit is a work-list rather than a block. Regenerate the scorecard snapshot with `--markdown` after a docs pass. This is the whole-corpus analogue of `tools/readme_freshness_audit.py`, which checks the front page.

- **Touching the docs site or the FAQ? Keep discoverability honest.** Run `fak score seo --scope core` to grade published Pages surfaces on six SEO/AEO KPIs. Three cover metadata (title/description/headings), and three cover reachability (links/`links_crawlable`/answerability). It also runs site-level checks (`sitemap`/`canonical`/JSON-LD/`llms-full.txt`/`citation_links`) to count *seo-debt*.

  Beyond presence checks, it runs success checks for the consumer. `links_crawlable` flags links that resolve on disk yet 404 on the live site. Meta-distinctness flags duplicate titles or descriptions. `citation_links` flags dead `llms.txt` or self-repo GitHub links, and `llms_full_navigable` flags inlined local links that lost their base path.

  If you changed the FAQ or `_config.yml`, re-run `python tools/gen_structured_data.py` to regenerate the JSON-LD (CI hard-gates sync). Discoverability scores are strategic and live in the private repo; the verb and read-only work-list are public. (This check replaced the deleted `tools/seo_aeo_scorecard.py` script.)

### Platform, tests, and extension rules

- **Tests run through WSL rather than native Windows.** From the repository root, run `.\test.ps1` (whole suite) or `.\test.ps1 ./internal/<pkg>/`. The selected WSL distro needs Go 1.26+; the Windows-host Go install is invisible inside WSL, and `GOTOOLCHAIN=auto` cannot bootstrap without a base `go` command.

  Follow the [One-time Windows developer setup](#one-time-windows-developer-setup). `go build` and `go vet` work natively; only test *execution* is blocked on the Windows host (see the Windows note in [`GETTING-STARTED.md`](GETTING-STARTED.md)). Never commit a red tree.

- **Declare the wall-clock of any new cost-shaped test.** Any new test that adds meaningful runtime to its package suite must carry `// fak-test:runtime <fast|medium|slow|integration> est=<duration> [lane=<lane>]` above the test function. The companion `fak-testruntime` gate refuses a cost-shaped test without one. Full contract: [`AGENTS.md`](AGENTS.md) ("Calibrate test breadth").

- **Add a feature as a leaf instead of a core edit.** Run `fak new-leaf <name> --tier <tier> [--register]` to stamp a conforming skeleton and wire registration. The frozen ABI (`internal/abi`) is additive-only and human-owned; everything else attaches through a `Register*` seam. The `internal/architest` package fails the build on an upward or cross-tier import. Every claim in `CLAIMS.md` must carry `[SHIPPED]`, `[SIMULATED]`, or `[STUB]`.

### Trunk, commits, and verification trailers

- **Work directly on `main` (do not open a feature branch).** *(Shared-checkout rule. It does not apply to a fork: branch freely there, per [Fork and open a pull request](#fork-and-open-a-pull-request).)* Under `main-is-single-source`, everyone with write access commits to `main` in the main worktree.

  Creating a side branch or new worktree to route around a dirty tree is the `OFF_TRUNK` anti-pattern. Both `tools/githooks/reference-transaction` and `dos.toml` actively refuse it. `git commit -- <paths>` and `git merge` / `git pull --no-rebase` never need a clean tree. Pull or merge in place, wait for it to settle, or STOP and surface the blocker.

  Install the guards once per clone with `python tools/install_trunk_guard.py` (arms the trunk guard and public-leak scan). The one sanctioned worktree is the detached per-worker build-isolation tree (#1334 / epic #3165). Pinned at trunk HEAD, it lands on `main` via `land_worktree_diff` under the worker's lane lease through `fak worktree worker prepare|land|reap|list`, so it never trips `OFF_TRUNK`. Feature branches and off-trunk commits remain refused.

- **Commit small and by explicit path.** Prefer the repo verbs: `fak sweep [--json]` indexes a dirty shared tree by lane, `fak sweep --apply --lane <lane> -m "<subject>"` lands a lane group, and `fak commit --path <p> -m "<subject>"` lands a narrower slice. Raw `git commit -- <paths>` is the fallback when the binary is unavailable; `git add -A` is never allowed in this shared multi-session tree.

  Default: once the tree is green, commit and push without waiting to be asked. Green means `make ci` (build, vet, and test plus claims-lint; tests run under WSL via `./test.ps1` on Windows), followed by the git hooks. Pull before you start and before each push. Push promptly after each green commit on trunk with `git commit -s` (DCO) using `fak sync push`, and never force-push. If a guard refuses (`OFF_TRUNK`), a peer merge is in flight, or a blocker stands, reconcile in place or STOP first.

- **Stamp every commit so it can be verified.** Fleet writes Conventional-Commits subjects (`feat(scope): …`, `fix(scope): …`, `docs(scope): …`) with a `(fak <leaf>)` trailer naming the lane, such as `fix(gateway): treat same-tick ready as positive timeToReady (fak gateway)`.

  The DOS verify-referee binds "done" to that trailer (`dos verify fak <leaf>`); an unstamped subject is ignored as a ship. Use a `docs(scope): …` subject for doc-only changes, because `fix(` or `feat(` on a docs-only diff reads as an unwitnessed code claim. Lane names are the `[lanes]` in `dos.toml`. This is in addition to the DCO sign-off above, which is the separate legal-provenance trailer.

## Good first issues — where to start

New here? Browse the [`good first issue`](https://github.com/anthony-chaudhary/fak/labels/good%20first%20issue) label for scoped, well-defined starter work. If the GitHub label queue is empty or undergoing triage, head directly to the [good-first popularization board](docs/adoption/good-first-tasks.md). That curated roster lists self-contained starter tasks with exact file paths and difficulty ratings. Categories include glossary terms, objection answers, and comparison rows, plus translation stubs and integration recipes.

Additionally, four standing on-ramps across the codebase are additive, ship green through `make ci`, and touch no enforced guard:

- Pick a starter task from the [good-first popularization board](docs/adoption/good-first-tasks.md). Edit a single doc or content file in an afternoon, sign off with `git commit -s`, and open a PR.
- Add a per-agent integration recipe under [`docs/integrations/`](docs/integrations/) for a harness that lacks one yet (follow the existing `claude.md` / `cursor.md` recipes).
- Stamp a new leaf with `fak new-leaf <name> --tier <tier> [--register]` and fill it in. This additive extension path never edits core; start from [`EXTENDING.md`](EXTENDING.md).
- Retire one doc-debt item named by `python tools/docs_scorecard.py --scope reachable` (dead links, stale install pins, or missing titles). Fix one and regenerate with `--markdown`.
- Add a real test for an untested package named by `python tools/code_quality_scorecard.py`. A genuine test (never a stub) pays back immediately.

Pick one, read the entry doc it points to, and ship it small and by explicit path.

> **Maintainers: keep the queue stocked.** The `good first issue` label is advertised twice on this page (here and in [Choose the route for your change](#choose-the-route-for-your-change)), and `.github/PULL_REQUEST_TEMPLATE.md` uses it too. An empty queue is a silent dead link. Check it with `gh issue list --label "good first issue" --state open` during triage and top it up from the *product* backlog alongside documentation epics.

When the label queue is drained or under triage, newcomers are directed to the [good-first popularization board](docs/adoption/good-first-tasks.md). An issue is ready for the label when its body names the file to touch, the expected result, and how to verify. A contributor must also be able to finish it with a fork and a PR without fleet tooling.

## Reporting issues

Use the GitHub tracker. Security-sensitive reports (a way past the capability floor or the containment gate) should be raised privately via [`SECURITY.md`](SECURITY.md) rather than filed as a public issue.

## Code of Conduct

Participation in this project (issues, pull requests, and reviews) is governed by the [Code of Conduct](.github/CODE_OF_CONDUCT.md). It also names the route for reporting a problem with someone's conduct.

## One-time Windows developer setup

For WSL-routed tests, install Go 1.26+ inside the selected distro and confirm `go version` there before running `./test.ps1`. Installing Go on the Windows host does not install it in WSL, and `GOTOOLCHAIN=auto` still needs a base `go` command; follow the [official Linux installation steps](https://go.dev/doc/install).

Windows contributors can enable native `go test`, fak's generated test binaries, and the Fleet-spine discovery path with one elevated setup:

```powershell
go run ./cmd/fak-dev windows-setup              # inspect; makes no changes
go run ./cmd/fak-dev windows-setup --apply      # one UAC prompt; default-deny inbound, allow outbound, suppress listen prompts, install + verify
```

The command idempotently adds Microsoft Defender exclusions for the repository, Go build cache/temp roots, and fak/Fleet state. It also excludes OpenCode/cache roots and the Go/fak/agent/compiler tool processes.

It configures the active Windows power plan for High/Ultimate Performance on AC power (disabling Modern Standby display lock suspension and enabling Away Mode for background tasks) and enables Win32 long paths.

It also installs inbound and outbound Windows Firewall rules for fak's Fleet-spine multicast endpoint. The endpoint defaults to `239.255.70.65:4765` and follows `FLEET_SPINE_GROUP` and `FLEET_SPINE_PORT` when those environment variables configure the guard. It reports `READY` only after reading every setting back. Use `--json` for machine-readable planning or verification; review the dry-run first and use these local-machine exceptions only on a trusted development checkout.
