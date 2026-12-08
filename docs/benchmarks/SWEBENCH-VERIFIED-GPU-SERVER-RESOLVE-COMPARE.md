---
title: "SWE-bench Verified resolve: fak-gateway vs raw-SGLang on the GPU server"
description: "A real coding-agent SWE-bench Verified run on the lab GPU server, driving Qwen3.6-27B through both the fak adjudication gateway and raw SGLang, graded with the official harness. Headline: on one selected instance (n=1), the same model resolved through raw SGLang and did not resolve through fak-gateway under either tested policy (corrected 2026-12-07: n=1, no passthrough control; attribution to the trust floor is not isolated)."
---

# SWE-bench Verified — fak-gateway vs raw-SGLang, overall completion (GPU server)

> **What this is.** The **resolve-rate / overall-completion** arm that
> [`SWEBENCH-RESULTS.md`](SWEBENCH-RESULTS.md) marks *comparable but GPU server-gated*.
> A real `mini-swe-agent` coding agent solves the SWE-bench Verified instance
> `astropy__astropy-12907` on the lab GPU server, driving **`Qwen/Qwen3.6-27B`**
> (SGLang TP=8, bf16) through several request paths, graded with the **official**
> `swebench.harness.run_evaluation`. Every arm hits the *same* model weights; the
> only variable is what sits in the request path.
>
> **Date:** 2026-06-22 · **Hardware:** lab 8-GPU datacenter server ·
> **Serving:** SGLang 0.5.10.post1 (TP=8, `--tool-call-parser qwen3_coder`; sibling results doc records the same version) ·
> **Agent:** mini-swe-agent 2.2.8 · **Harness:** swebench 4.1.0 (Docker on the GPU server) ·
> **fak:** commit not recorded (corrected 2026-12-07: fak commit, KV dtype, speculative-decode state, and prompt size are not recorded for this run).

## Headline

| arm | request path | gateway policy | agent turns | patch | **resolved** |
|---|---|---|---:|---:|:---:|
| **raw-sglang** | agent → SGLang `:30000` | — (unguarded) | 72 (SUMMARY.md only; trajectory not committed) | 504 B | **✓ 1/1** |
| **fak-gateway** | agent → `fak serve :8080` → SGLang | DefaultPolicy | 251, step-limit exit (SUMMARY.md only; trajectory not committed) | 0 B | **✗ 0/1** |
| **fak-gateway** | agent → `fak serve :8080` → SGLang | allow `[read_file, write_file, finish, bash]`, posture `fail_closed`, sources `bash=trusted_local` | 251 (SUMMARY.md only; trajectory not committed) | 0 B | **✗ 0/1** |

**On this one instance (n=1), the same model resolved through raw SGLang and did
not resolve through fak-gateway under either tested policy.** (Corrected 2026-12-07:
single instance; the trust-floor attribution is not isolated from other gateway
effects, and the per-call verdict logs are not committed.)
The raw-SGLang run produced a correct 504-byte patch (✓ in the official harness);
both fak-gateway runs ended with an empty patch:

- **DefaultPolicy → `DEFAULT_DENY`.** SUMMARY.md records 224 `DEFAULT_DENY`
  verdicts on `bash` calls; the agent looped to its step limit (`LimitsExceeded`)
  and submitted an empty patch. The per-call gateway log is not committed.
- **Allow `bash` + `sources: {"bash": "trusted_local"}` → `TRUST_VIOLATION`.**
  SUMMARY.md records 246 `TRUST_VIOLATION` (`disposition: ESCALATE`) denials. The
  arm changed the allow list and the source label together, so the isolated effect
  of `trusted_local` is not shown. Empty patch again.

The committed data show that fak's gateway denied these calls under these policies.
They do not separate the policy floor from other gateway effects, and the
gateway tool-call passthrough was not control-tested.

## So what is the honest answer to "does fak preserve completion vs SGLang"?

**No — not transparently, and that is the point.** The comparison isolates exactly
what fak adds and costs:

- **Raw SGLang**: completed 1/1 on the one selected instance (n=1), with no gateway
  in the request path. The agent's every command runs verbatim; an injected or
  poisoned tool result would too.
- **fak gateway**: the agent's actions are adjudicated against a policy and an
  information-flow/trust floor. Under the two tested policies (default deny, and
  bash allowed with `trusted_local`) the gateway arms did not complete. Whether an
  escalation-approver or authorized-data-flow arm would complete is untested: no such
  arm was run (corrected 2026-12-07: requirement not measured).

On one instance, the gateway arms and the raw arm differed in completion (1/1 vs
0/1). The committed data do not separate the policy floor from other gateway
effects (corrected 2026-12-07: n=1, no passthrough control).

## Method (exactly reproducible)

One self-contained driver, a private SWE-bench compare runner (private lab
tooling, not published in this repo), launched detached on the GPU server via
the private control bridge and polled from a host-shared `/tmp` log:

1. **Serve** `Qwen/Qwen3.6-27B`, SGLang TP=8 (mem-fraction not recorded for this run), **`--tool-call-parser qwen3_coder`**. Qwen3.6's chat template emits XML
   `<function=…><parameter=…>` tool calls; `qwen25`/Hermes mismatches and collapses
   generation to a single token (empty patches) — see [[qwen36-sglang-tool-call-parser]].
2. **Front** with `fak serve --provider openai --base-url …:30000/v1` on `:8080`,
   `--policy <manifest>` for the allow arms
   (manifest built by a private gateway policy helper, not published in this repo).
3. **Tool-call self-test** on both endpoints before the agent runs (no record for
   this run is committed; the committed surface smoke from 2026-06-22 03:39Z (`experiments/qwen36/gpu-server-r4-20260622/surface-smoke.json`, agent surface, run directly against the SGLang endpoint: tool calls 0 / 0) made
   zero tool calls and does not show `tool_calls` or a gateway verdict).
4. Per arm: `mini-extra swebench --subset verified --split test
   --filter astropy__astropy-12907` against that arm's `model.model_kwargs.api_base`
   → `preds.json`.
5. **Grade** each with `python -m swebench.harness.run_evaluation
   --dataset_name princeton-nlp/SWE-bench_Verified` (resolve denominator = the 1
   instance submitted, *not* the report's 500-set `total_instances`).

Allow-arm policy: [`examples/swebench-coding-agent-policy.json`](https://raw.githubusercontent.com/anthony-chaudhary/fak/main/examples/swebench-coding-agent-policy.json)
— `allow: ["read_file", "write_file", "finish", "bash"]`, `posture: "fail_closed"`,
`arg_rules` blocking `rm -rf`/`sudo`/`mkfs`/`curl|sh`/`git push`,
`sources: {"bash": "trusted_local"}` (corrected 2026-12-07: the allow list in the
original text omitted three tools and the posture).

## Honest fences

- This is **SGLang-serves + fak-fronts**, *not* fak's native CUDA engine (no
  quantized multi-GPU 27B path yet; f32 27B is about 108 GB by nominal parameter count; no committed file sources the 80 GB device capacity). Same fence as the
  throughput doc (corrected 2026-12-07: "not yet", not "cannot").
- A 1-instance selection is a **single sample**. The data do not support a
  500-set score or a general claim that completion is decided by the trust floor.
- The raw-SGLang resolve (1/1) is one instance. It is consistent with the model,
  harness, and `qwen3_coder` serving path working on this instance. The fak 0/1
  coincides with gateway denial verdicts (counts in SUMMARY.md only). Plumbing was
  not excluded, because no gateway passthrough control was run (corrected 2026-12-07:
  n=1; plumbing unverified).
- Earlier failed configs are themselves findings: with an unparseable tool format
  (`qwen25`), the fak gateway returns HTTP 502 `"upstream tool-call format not
  recognized; refusing to skip adjudication"` (`cmd/fak/up_stream.go:300`). The raw-SGLang
  behavior under the same parser is not recorded in committed artifacts, so the
  "raw fails silent" comparison has no raw record (corrected 2026-12-07: no raw
  record for either arm; qwen25 run not committed).
- Committed artifacts: `raw-vs-fakdefault.compare.json`, `fak-allow-trustedlocal.compare.json`,
  `raw-vs-fakdefault.COMPARE.md`, `raw-sglang.preds.json`, and `SUMMARY.md` under
  `experiments/qwen36/swebench-gpu-server-20260622/`. Agent trajectories, gateway
  verdict logs, and fak-arm `preds.json` are not committed; turn and denial counts
  come from SUMMARY.md only (corrected 2026-12-07: agent and gateway logs are not committed; no run-root location is asserted).
