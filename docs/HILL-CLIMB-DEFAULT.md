# Hill-Climb Default

Every non-trivial optimization or engineering task should be framed as a measurable climb: name the metric, read its baseline, select the move with the highest expected gain per unit cost, and report the verified delta.

## The Climb Loop

1. **Name the hill:** Identify the target metric and its authoritative reader before editing.
2. **Read the baseline:** Capture the baseline value with scope, units, and observation window.
3. **Choose by expected gain per cost:** Rank candidate moves using observed evidence; prefer the largest measured bottleneck over speculative tuning.
4. **Break-even gate before building:** Price five terms before building a speculative optimization lever:
   - **Baseline cost** on the scored budget line
   - **Maximum plausible gain**
   - **Minimum gain needed to matter** (clearing the noise floor and target bar)
   - **Quality cost** (including any correctness rescue pass)
   - **Implementation cost** (engineering turns, code surface, and verification runs)
   Classify each candidate as:
   - `GREEN`: minimum gain comfortably clears both quality and implementation costs with cheap verification.
   - `AMBER`: narrow margin or unproved feasibility — run a one-step probe or mock first.
   - `RED`: ceiling fails break-even — kill before building.
5. **Take one step and re-measure:** Use the same reader and comparable scope, then report `<metric>: <before> -> <after>` and the next highest-gain move.

## Context-Aware Pre-Climb Gate

Before measuring baselines or running rungs, `pkg/enginekit/climb.EvaluateContext` (wired into `Runner.Run` via `Config.ContextSpec`) enforces ten pre-climb checks (`PROCEED`, `JUMP`, or `BLOCK`):

1. `P01_DOMINATED_QUANT_CLIMB` (`JUMP`): Target quant is dominated by a higher-ranked supported quant for the hardware/regime (`BestQuantFor`), unless an explicit exception (`regression`, `parity_reference`, `hardware_constraint`, `upstream_artifact_only`) applies.
2. `P02_RANDOM_FORMAT_SPRAWL` (`BLOCK`): Unrequested format variant or non-optimal quant without a verified `demand_source` or exception.
3. `P03_COLD_LOOP_WHEN_HOT_EXISTS` (`JUMP`): Cold reload loop used when a hot-reload path is available.
4. `P04_ROOF_SATURATED_MICRO_CLIMB` (`BLOCK`): Target already at `>= 80%` of physical floor or `<= 1.25x` token floor.
5. `P05_SUB_THRESHOLD_BOTTLENECK_SHARE` (`BLOCK`): Component Amdahl share is below `MinSharePct` (default `5.0%`, clamped `>= 2.0%`).
6. `P06_REGIME_MISMATCH_OPTIMIZATION` (`JUMP`): Lever or quant mismatches active `BatchRegime` or `Phase` (e.g., weight-only quant in `serving` when `W8A8_FP8` is available, `decode` lever in `prefill`, or `fp8_compute`/`w8a8` in `single`).
7. `P07_LOCAL_TUNE_OVER_STRUCTURAL_UNLOCK` (`JUMP`): Local parameter tuning attempted while a structural unlock is pending.
8. `P08_SUPERSEDED_MODEL_OR_DRAFT_CLIMB` (`BLOCK`/`JUMP`): Climbing on a superseded model without an exception (`BLOCK`) or external draft speculation when native MTP is available (`JUMP`).
9. `P09_UNGROUNDED_PROXY_OR_NOISE_FLOOR` (`BLOCK`): Proxy-only metric or expected gain below `1.5x` baseline noise.
10. `P10_UNCHECKED_PRIOR_ART_RETRY` (`BLOCK`): `kernel`/`perf` climb without `PriorArtChecked`, or retrying a killed lever without a valid `FailureClass` (`implementation_bug`, `wrong_regime`, `ceiling_hit`, `quality_regression`, `measurement_noise`).
