# serve-receipt facts

Facts documents for `fak serve-receipt plan` — one JSON file per model,
schema `fak.serve-receipt.facts/1` (field-by-field reference: the package doc
in `internal/servereceipt/doc.go`).

Regenerate the receipt for the bundled model (markdown to stdout):

    go run ./cmd/fak serve-receipt plan --facts examples/serve-receipt/kimi-k31-pro-nvfp4.facts.json --gpu rtx-pro-6000-blackwell-96gb --tp 8 --pp 3

A captured run is in [`EXAMPLE-OUTPUT.md`](EXAMPLE-OUTPUT.md).

Regenerate with other inputs (JSON with `--format json`):

    go build -o fak ./cmd/fak
    ./fak serve-receipt plan --facts examples/serve-receipt/kimi-k31-pro-nvfp4.facts.json --gpu rtx-pro-6000-blackwell-96gb --tp 8 --pp 3
    ./fak serve-receipt validate --receipt <receipt.json>

`weights_bytes` here is the provisional decimal total; reconcile against the
exact shard sum before quoting a receipt downstream (see each file's `notes`).

## How long it takes

Measured on a Windows 11 x86-64 workstation:

- With a prebuilt binary, `fak serve-receipt plan` finishes in 0.23-0.56 s
  wall clock over 5 runs, and `fak serve-receipt validate` in 0.38-0.89 s over
  2 runs. The work is arithmetic over one small JSON file; the time is mostly
  process start.
- `go run ./cmd/fak ...` compiles and links `fak` on every call: 42-43 s
  over 2 runs with a warm Go build cache, and 831 s (about 14 min) for the
  first run on a cold cache. Build once and reuse the binary if you plan to
  run it more than once.

## What a re-run repeats

- `plan` is deterministic: 3 markdown runs gave byte-identical output, matching
  [`EXAMPLE-OUTPUT.md`](EXAMPLE-OUTPUT.md) byte-for-byte, and 2 `--format json`
  runs were byte-identical too. Nothing is fetched from the network.
- What varies: only the inputs. Edit the facts file or change `--gpu`, `--tp`
  or `--pp` and the numbers change; a newer `fak` can also change the receipt
  layout.

## What this does not claim

- The receipt is arithmetic over the facts file. It does not claim the model
  loads, fits, or serves at the planned layout; the witness checklist in the
  output lists what still has to be measured on hardware.
- The `max_cached_tokens` figure is a planning bound from the stated KV layout
  and reserves, not a measured KV capacity.
- The facts are as observed on the date in the file. They are not a live check
  against the model hub.

## Runtime and determinism

- Runtime: the plan is pure arithmetic over the facts file and completes in seconds, with no network and no model load.
- Determinism: the same facts file and flags produce a byte-identical receipt on every run, so a re-run is repeatable and safe.
