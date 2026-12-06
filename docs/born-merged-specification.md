# Born-Merged Specification

Status: proposed (exit-boundary convergence contract for autonomous agent fleets)
Parent context: #12028 (multi-agent autonomous coordination), #12334 (strict-born-merged contract)

## 1. Born-Routed vs Born-Merged

Born-Routed is the **entry boundary**: admission control before execution.
`dos arbitrate` and the in-binary twin `internal/laneadmit` (`Decide`) answer
"may this request act on this lane/tree right now?" using the dos.toml `[lanes]`
taxonomy (exclusive lanes, named-lane serialization, ancestry) plus tree
geometry (`dispatchorder.TreesOverlap`) and the live lease set
(`refs/fak/locks/*` via `internal/leaseref`). Refusals carry the closed-vocabulary
`COLLISION_RISK` reason with the conflicting leases as evidence.

Born-Merged is the **exit boundary**: convergence invariants before a candidate
commit mutates git refs. It is the post-execution counterpart — the fleet has
been admitted (Born-Routed), executed, and now must prove it can land without
clobbering a peer or stalling the trunk. The exit boundary is enforced by
`fak commit --path <p> -m "<subject> (fak <leaf>)"`, the `(fak <leaf>)` trailer
(DCO sign-off automatic), and the pre-landing invariant auditor
(`internal/landingvoucher`).

| Axis | Born-Routed (entry) | Born-Merged (exit) |
| --- | --- | --- |
| Question | May I act now? | May I land now? |
| Mechanism | `dos arbitrate` / `laneadmit.Decide` | `landingvoucher.AuditLandingInvariants` |
| Evidence | Lease set + taxonomy + geometry | Landing Voucher + witness receipt |
| Refusal | `COLLISION_RISK` | `LANDING_INVARIANT_REFUSED` |
| Scope | Local visibility (leaseref) | Local visibility + tamper-evident digest |
| Failure mode | Admitted-but-conflicting act | Unverified self-narrated completion |

## 2. The 8 Landing Gap axes

The taxonomy of integration failures across the exit boundary. Each axis is a
pass/fail judgment recorded in the voucher's `InvariantChecklist`
(`fak-landing-voucher/v1`). All 8 must pass for `AllPassed()` to be true.

1. **SpatialDisjointness** — every changed file is contained within the leased
   globs. A file outside the leased tree is a spatial landing gap.
2. **BaseFreshness** — base SHA is non-empty and candidate SHA differs from
   base SHA (forward progression). A stale or empty base is a temporal gap.
3. **ABIStability** — no ABI breakage detected in the candidate. A silent ABI
   break is a semantic gap.
4. **CleanPathspec** — changed files are non-empty and contain no absolute,
   parent-traversing, or empty pathspecs. A dirty pathspec is a structural gap.
5. **WitnessProof** — a witness command and a witness receipt are both present.
   An unwitnessed completion is an epistemic gap.
6. **ZeroLockContention** — no lock contention detected at landing time. A
   contended lock is a synchronous gap.
7. **WriterLeaseValidity** — an active writer lease exists and the lane is
   non-empty. A missing lease is a physical gap.
8. **BoundaryAdmission** — no forbidden files (`.ps1`/`.sh`/`.bat`/`.cmd`) and
   no leak tokens found. A boundary violation is a physical/structural gap.

## 3. Landing Voucher and compact execution receipts

A `LandingVoucher` (`fak-landing-voucher/v1`) is the tamper-evident proof token
attesting that all 8 invariants passed prior to mutating git refs. It carries:
schema, timestamp, candidate SHA, base SHA, lane, leased globs, changed files,
witness receipt, the 8-axis checklist, and a SHA-256 digest over the canonical
payload (digest field excluded for idempotency).

The compact execution receipt is the voucher's minimal projection: schema,
candidate SHA, base SHA, lane, witness receipt, and the 8-axis checklist —
enough to audit a landing without re-reading the full diff. It replaces
context-heavy merge-resolution dialogues with a single verifiable token.

## 4. Disjoint Merge Invariance

Two candidates whose leased trees are geometrically disjoint (per
`dispatchorder.TreesOverlap`) and whose lanes do not serialize (no same-lane,
ancestry, or exclusive-lane conflict) commute: landing either first yields the
same final tree. Formally, for candidates A and B with disjoint leased trees
T_A ∩ T_B = ∅ and non-serializing lanes, `land(A) ∘ land(B) ≡ land(B) ∘ land(A)`
up to commit-order metadata. This is the invariant that eliminates trunk merge
queue stalls and failed push retries: disjoint candidates never need to be
serialized at the exit boundary.

## 5. 4-gate lifecycle state machine

Issue admission → commit landing, with observable failure categorization at
each gate:

1. **Admit** (Born-Routed): `laneadmit.Decide` / `dos arbitrate`. Failure:
   `COLLISION_RISK` (spatial/temporal/lane conflict).
2. **Execute**: the candidate works inside its leased tree. Failure: lease
   expiry or tree violation (caught at gate 3).
3. **Audit** (Born-Merged): `AuditLandingInvariants`. Failure:
   `LANDING_INVARIANT_REFUSED` naming the failing axis.
4. **Land**: `fak commit --path <p> -m "<subject> (fak <leaf>)"` with the
   voucher as evidence. Failure: git ref mutation conflict (fast-forward
   violation) — re-admit, do not force-push.

## 6. Invariants preserved

- Existing `dos.toml` lane taxonomy and git fast-forward invariants are
  preserved; Born-Merged formalizes the exit boundary without changing the
  entry boundary.
- The `(fak <leaf>)` trailer binds the ship stamp so `dos verify` can audit
  landing provenance.
- No cross-host atomicity is claimed; the contract is local visibility,
  matching leaseref's honest scope.
