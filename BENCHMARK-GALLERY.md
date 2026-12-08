# The benchmark gallery — fak, the way a lab ships a model card

Four headline visuals, in the visual grammar a frontier lab releases a model with —
adapted to fak's context. They are **not hand-drawn**: each is generated from one
source-of-truth JSON by a pure-stdlib Python renderer, with a `--check` drift gate in CI
and a honesty-guard test suite, so a number can never change in a picture without
changing in the data (and its commit) first.

Every figure traces to **[BENCHMARK-AUTHORITY.md](BENCHMARK-AUTHORITY.md)** by commit.
The framing law is the same one the rest of the repo follows: compare only against the
**best already-shipped SOTA**, state the absolute number first, mark a `[NAIVE]`
baseline so it can never read as a SOTA win, and show the single-stream throughput fak
**does not** target — where llama.cpp leads — in the same frame, never hidden.

Each visual ships as a **PNG** — the bullet-proof artifact that renders in any markdown
viewer (a standalone `.svg` can preview as whitespace in a non-browser renderer) — plus
its crisp **SVG** vector source. The PNGs are rasterized from the SVGs by
[`visuals/render-hero-pngs.sh`](visuals/render-hero-pngs.sh); re-run it after
regenerating any hero SVG.

| # | Visual | The reference grammar it borrows | What it shows |
|---|--------|----------------------------------|---------------|
| 55 | Benchmark breadth card | model "stats card" (Anthropic / MLPerf) | the three pillars + the honest single-stream fence, on one card |
| 59 | Capability matrix | the model-vs-model comparison table | fak spans the whole boundary; the serving stacks span one band of it |
| 60 | Turn-tax curves | the attention-efficiency 3-panel chart | re-prefill cost is linear; resident, addressable KV is not |
| 61 | Benchmark sweep (README hero) | the per-benchmark bar grid | Inkling-2-Mini on RTX 5080 and kernel checks, sorted from strongest wins to the single-stream fence |

---

## 55 · Benchmark breadth card

A capabilities sweep across the three pillars fak spans — **serving efficiency**,
**correctness** (the reuse is bit-exact — the thing no serving engine proves), and a
**security kernel** (default-deny, at syscall speed) — with the single-stream rows it
does not target shown below the line. The `4.1×` is `[SOTA-style]` (its baseline is
fak's own kernel held constant, isolating reuse, not kernel speed), never a green win;
the seductive `139.3×` is greyed and `[NAIVE]`-tagged.

![fak benchmark breadth card](visuals/55-hero-statcard.png)

- **Regenerate:** `python tools/hero_statcard_gen.py` · **data:** `tools/hero_statcard.data.json` · **vector:** [55-hero-statcard.svg](visuals/55-hero-statcard.svg)

## 59 · Capability matrix

fak's analog of the model-comparison table: capabilities grouped by category down the
left, the serving stacks (`vLLM`, `SGLang`, `llama.cpp`, an API prompt cache) across the
top, the **fak column washed and highlighted**. Each column carries its *type* — fak is
**`addressable`** (it reaches into the middle of a kept run), the serving stacks are
`front-prefix` / `front-only` — the one-word statement of why fak owns rows they can't.
Every row has an inline **coverage pip-strip** (one pip per stack, filled if shipped): the
security and correctness rows visibly carry a single green pip — the moat, at a glance.
fak carries a value in every row; the serving stacks carry an honest **em-dash** outside
the serving band — "not a capability that stack ships," **not a measured zero**. Only
fak's column carries measured numbers; competitor cells are coverage marks, never
fabricated figures. The single-stream fence **inverts** the highlight to the SOTA leader.

![fak capability matrix vs the serving stacks](visuals/59-hero-capability-matrix.png)

- **Regenerate:** `python tools/hero_matrix_gen.py` · **data:** `tools/hero_matrix.data.json` · **vector:** [59-hero-capability-matrix.svg](visuals/59-hero-capability-matrix.svg)

## 60 · Turn-tax curves

Three lenses on one structural win, in the grammar of an attention-efficiency chart: a
baseline curve that rises ~linearly and a fak curve that stays ~flat, the gap shaded, one
big multiplier per panel. The shape is real, not stylised — re-prefill cost **is** linear
in context / fleet / turns, and resident, addressable KV is not. Each panel names its own
baseline: a structural per-cold-miss tax (vs re-prefill), a **modeled** WebVoyager
elimination vs the naive floor (`9.7×`, 643 tasks), and the conservative `4.1×` vs a tuned warm-cache SOTA
stack (the `~60×` vs naive is mentioned only as the thing we *don't* lead with).

![fak turn-tax efficiency curves](visuals/60-hero-turntax-curves.png)

- **Regenerate:** `fak turntax visual` · **data:** `tools/hero_turntax.data.json` · **vector:** [60-hero-turntax-curves.svg](visuals/60-hero-turntax-curves.svg)

## 61 · Benchmark sweep

fak's analog of the per-benchmark bar grid, and the README hero: eight panels, each a grouped bar chart with **fak in the bright accent** against one named reference, sorted from the strongest leads to the one fence where fak trails. On the 16 GB RTX 5080 (`sm_120f`, Inkling-2-Mini `UD-Q3_K_XL`) the panels are:

- **128k all-resident prefill** with `nvfp4` KV against `fp16` KV, `1,190` against `283` tok/s (`4.21×`). Best available comparison: different builds and runs; the FP16 arm spilled 12 of 24 expert layers, and the prompts were 121,352 vs 121,906 tokens. The NVFP4 figure is a summary receipt.
- **NVFP4 W4A4 `pp512` prefill**, `5,861` against `3,012` fork and `2,145` stock llama.cpp tok/s. Best available comparison: the W4A4 path changes numerics (KL 0.0037 vs 0.0015 for int8). The `1.95×` and `2.73×` come from one window. The same-day int8 pair is `3,880` against `3,092` (`1.25×`), prompt-processing time only: the native KV dtype is unrecorded (the fork runs f16 KV), endpoint token IDs are unverified, all 12 timed samples per engine ended at `finish_reason=length`, and end-to-end request wall was slower on native (`456.5` against `439.8` ms). That int8 path spread about 18% across windows.
- **Served `C4_p2048_d256` median TTFT**, `2.02 s` against `3.72 s` fork and `4.68 s` stock. Best available comparison: the fak receipt is from an earlier build; the llama.cpp and fork KV dtype and run window were not recorded.
- **Concurrent HTTP `pp512` prefill at `C=2`**, a mixed result: `6,038` against `3,337` fork and `1,966` llama.cpp tok/s on 2026-11-26, but a same-revision re-run on 2026-11-30 reversed it (`1,505` native against `1,756` OSS). The harness verdict was NOT_PASS and the timing and configs differ, so these are absolute rates with no ratio.
- **`C=16` batch decode** on the 96 GB RTX PRO 6000, `558.2` against `555.1` llama.cpp and `545.1` fork: an honest tie. Best available comparison: fak from a separate session (build `19c562aa68`), and the baselines from a different 2026-11-27 run, not same-window. The tie rests on that cross-run comparison.
- **Greedy speculative decode**, `136.2` tok/s with spec on against `115.6` with spec off (`1.18×`). Best available comparison: spec decode on vs off, the feature under test. Summary receipt.
- **512k deep-KV decode**, `59.3` tok/s with FP8 KV against `48.3` and `34.4` tok/s for the f16 forks, with no ratio across KV dtypes. Best available comparison: FP8 KV against f16 forks from different sessions (2026-11-28 and 2026-11-27); matched f16 fak `45.1` trails the `48.3` fork, and `34.4` is stock llama.cpp, not a fork.
- **The fence**: AMD Vulkan decode of DeepSeek-V4.1-Flash Q2_K (fak native, one 128 GB Strix Halo) at `4.61` tok/s against a `30` tok/s target (last run October 2026; AMD deprioritized).

The guard-hop overhead is projected, not measured: a spawned hook at 6.9 ms against 2.4 µs in-process is a modeled baseline with no measured ratio (see `docs/benchmarks/GUARD-HOP-OVERHEAD-PENDING.md`).

The figures come from [the RTX 5080 receipt](docs/benchmarks/published/rtx5080-inkling2-v060/RESULTS.md),
[the NVFP4 W4A4 prefill receipt](docs/benchmarks/published/aegis-inkling2-prefill-nvfp4-w4a4/RESULTS.md),
[the 512K Blackwell receipt](docs/benchmarks/published/rtx6000-inkling2-512k-20261128/RESULTS.md),
[docs/benchmarks/README.md](docs/benchmarks/README.md), and
[BENCHMARK-AUTHORITY.md](BENCHMARK-AUTHORITY.md).

![fak benchmark sweep grid](visuals/61-hero-benchmark-sweep.png)

- **Regenerate:** `python tools/hero_sweep_gen.py` · **data:** `tools/hero_sweep.data.json` · **vector:** [61-hero-benchmark-sweep.svg](visuals/61-hero-benchmark-sweep.svg)

---

### Why generated, not drawn

A hand-made chart rots the moment a benchmark moves: the number in the picture and the
number in the data drift apart silently, and a reader has no way to tell. These four are
each one `data.json` → one renderer → one `.svg` (→ one rasterized `.png`), with:

- a **`--check`** mode that fails CI if the committed SVG no longer matches the data, and
- a **honesty-guard test** (`tools/hero_*_gen_test.py`) that asserts the structural
  invariants hold — breadth not a single number, the `[NAIVE]` row fenced from the SOTA
  rows, competitor cells never carrying a fabricated number, the single-stream fence
  inverted and visible, every figure carrying a commit.

So "generated, not hand-maintained" is *enforced*, not a promise. To change a number,
edit the data file (and land the commit it cites), then re-run the generator — the
picture follows, or CI stops the build.

> Machine: Apple M3 Pro 6P+6E 36 GB · app_version 0.30.0 · llama.cpp b9707, same box.
> Every figure → [BENCHMARK-AUTHORITY.md](BENCHMARK-AUTHORITY.md) (commit + artifact).
