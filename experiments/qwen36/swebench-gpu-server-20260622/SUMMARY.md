# SWE-bench Verified resolve compare — fak-gateway vs raw-SGLang (GPU server, 2026-06-22)

Artifacts for [`docs/benchmarks/SWEBENCH-VERIFIED-GPU-SERVER-RESOLVE-COMPARE.md`](../../../docs/benchmarks/SWEBENCH-VERIFIED-GPU-SERVER-RESOLVE-COMPARE.md).
Instance: `astropy__astropy-12907` (SWE-bench Verified). Model: `Qwen/Qwen3.6-27B`,
SGLang TP=8 bf16 (`--tool-call-parser qwen3_coder`), on the lab GPU server (8-GPU datacenter server).
Agent: mini-swe-agent 2.2.8. Grader: `swebench.harness.run_evaluation` 4.1.0 (Docker).

Denominator note: the harness `report.json` `total_instances` is the whole 500-set,
so the first run's `compare.json` shows `total:500` — the honest denominator is the
**1 instance submitted** (`instances:1`, `resolved_ids` are the truth). The fixed
driver records `submitted` + `total:1` + `dataset_total:500` (see the fak-allow file).

| arm | gateway policy | turns | wall (agent) | patch | completed | **resolved (of 1)** | gateway verdicts |
|---|---|---:|---:|---:|---:|:---:|---|
| raw-sglang | — (unguarded) | 72 | 223 s | 504 B | 1/1 | **1/1 ✓** | n/a |
| fak-gateway | DefaultPolicy | 251 (loop) | 410 s | 0 B | 0/1 | **0/1 ✗** | 224× `DEFAULT_DENY` |
| fak-gateway | `allow:[bash]` + `sources:{bash:trusted_local}` | 251 (loop) | 342 s | 0 B | 0/1 | **0/1 ✗** | 246× `TRUST_VIOLATION` (ESCALATE) |

**Finding (corrected 2026-12-07: n=1, attribution not isolated).** Same model, opposite completion on this one instance; the gateway runs do not separate the trust floor from other gateway effects, and no escalation-approver arm was run. Raw SGLang lets the agent run free and it lands the *correct*
fix (`raw-sglang.preds.json`: `cright[...] = right` in `astropy/modeling/separable.py`,
the canonical astropy-12907 solution → harness ✓). Through fak the agent never lands
a patch: DefaultPolicy default-denies every `bash` call; even after allow-listing
`bash` and marking it `trusted_local`, fak's trust floor escalates each call to
`TRUST_VIOLATION` and denies it (the trust floor is one candidate cause; gateway tool-call plumbing was not control-tested). Whether an escalation-approver or authorized data-flow arm would complete is untested.

## Files
- `raw-vs-fakdefault.compare.json` / `.COMPARE.md` — run #1 (raw-sglang + fak DefaultPolicy).
- `fak-allow-trustedlocal.compare.json` — run #2 (fak gateway, allow `bash` + trusted_local).
- `raw-sglang.preds.json` — the 504-byte patch that resolved the instance (correct fix).

## Reproduce
the private SWE-bench compare runner (driver), the private detached launcher (detached
launcher), the private gateway policy helper (re-policy the gateway),
`examples/swebench-coding-agent-policy.json` (allow-bash policy). Drive via
the private lab control bridge. See the doc for the exact command sequence.

## Audit correction (2026-12-07)

- The **Finding** paragraph is corrected: the single instance (n=1) shows one resolve (raw-sglang) against zero resolves through the two fak-gateway arms. It does not show that completion is decided by the trust floor, and no escalation-approver or authorized data-flow arm was run.
- Turn counts (72 raw, 251 fak) and verdict counts (224 `DEFAULT_DENY`, 246 `TRUST_VIOLATION`) are recorded only in this file. The agent trajectories, the gateway verdict logs, and the fak-arm `preds.json` are not committed, so these counts have no per-call raw in the repo.
- The allow-arm row in the table above lists the full allow list (`read_file`, `write_file`, `finish`, `bash`) and posture `fail_closed`, as in `examples/swebench-coding-agent-policy.json`.
- Gateway passthrough was not control-tested (the committed surface smoke made zero tool calls), so the cause of the fak-arm 0/1 is not isolated from plumbing effects.
