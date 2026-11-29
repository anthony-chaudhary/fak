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
