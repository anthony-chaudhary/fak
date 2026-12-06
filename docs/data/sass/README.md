# Structured SASS, Cubin, PTX-to-SASS, and Cross-Vendor ISA Datasets

This directory stores versioned, schema-validated, machine-queryable datasets grounding `fak` compute kernels, analytical performance models (`sassmodel`), static auditors (`sassaudit`), minimal ELF-64 cubin emitters (`cubinjit`/`cubinstrip`), and multi-backend IR targets (`gokernel`).

## Dataset files

| File | Schema | Axis | Records | Focus |
|---|---|---|---:|---|
| [manifest.json](manifest.json) | `fak.sass-corpus-manifest/1` | index | — | SHA-256 checksums, record counts, provenance vocabulary, silicon capture tickets |
| [fak_kernel_sass_corpus.jsonl](fak_kernel_sass_corpus.jsonl) | `fak.sass-corpus/1` | (a) Kernel corpus | 508 | PTXAS register/smem/stack profiles (`registers_excerpt.json`) + CUDA, Metal, AVX-512, NEON, RDNA3.5 kernel inventory |
| [fak_climb_pairs.jsonl](fak_climb_pairs.jsonl) | `fak.sass-climb-pairs/1` | (a) Climb pairs | 23 | Measured & structural before/after pairs (`k_ink2_expert_iq` `I2F.U64`, `k_ink2_expert_nvfp4` v1->v2, `k_ink2_q8_rows` 128b, `sm_120f` `OMMA.SF`) |
| [ptx_cuda_to_sass_lowering.jsonl](ptx_cuda_to_sass_lowering.jsonl) | `fak.ptx-sass-lowering/1` | (b) PTX/CUDA -> SASS | 80 | Instruction lowerings & anti-pattern/fix pairs (`I2F.U64`, FP64 `1/64`, `LDL/STL` spills, `LDG.E.128`, `BSSY/BSYNC`, `FFMA`, `MUFU`, `OMMA.SF`) |
| [nvidia_microarch_and_cubin_abi.jsonl](nvidia_microarch_and_cubin_abi.jsonl) | `fak.gpu-microarch-abi/1` | (c) Microarch & ELF | 107 | `sm_80..sm_120f` SM limits, bits `105–127` scheduling fields, 8-section ELF-64 cubin, `EIATTR_*`, `c[0x0][0x380]+` ABI, pipe envelopes |
| [nvidia_microarch_and_cubin_abi.json](nvidia_microarch_and_cubin_abi.json) | `fak.gpu-microarch-abi-summary/1` | (c) JSON summary | 107 | Combined object view of all SM, scheduling control word, ELF, EIATTR, and pipe records |
| [cross_vendor_baremetal_isa.jsonl](cross_vendor_baremetal_isa.jsonl) | `fak.cross-vendor-isa/1` | (d) Cross-vendor ISA | 83 | Apple Silicon Metal (`M1..M4`), Zen5 AVX-512, ARM64 NEON, RDNA 3.5 `gfx1151` rooflines, ISA Rosetta, memory/barrier ABI & kernel pairs |

## Provenance and hardware capture discipline

Every record declares `provenance_tag` from `{source, measured, derived}`:

- **`measured`**: observed directly from `ptxas` logs (`registers_excerpt.json`), compiled `nvdisasm` contrast receipts (`OMMA.SF`), or ABBA benchmark receipts.
- **`source`**: parsed or quoted verbatim from committed `.cuh`, `.metal`, `.s`, and `.go` files at exact `source_file:source_line`.
- **`derived`**: architecture-specification limits or modeling rules inferred from published vendor ISA specs or Go occupancy formulas.

Live GPU `nvdisasm -c`, scheduling-bit delay sweeps, and macOS/Zen5 silicon counter captures cannot run on a CUDA-less Windows workstation and remain tagged `hw_pending_nvdisasm` / `hw_pending_counter` referencing capture queues (`pending-nvdisasm-corpus-capture`, `pending-blackwell-sched-sweep`, `pending-metal-cpu-isa-capture`).

## Query and validation

```bash
go test -count=1 ./internal/compute/sasscorpus/... ./cmd/fak-dev/...
go run ./cmd/fak-dev sass-corpus summary --json
go run ./cmd/fak-dev sass-corpus query I2F.U64 --json
go run ./cmd/fak-dev sass-corpus show lower:i2f_u64_vs_bitcast --json
go run ./cmd/fak-dev sass-corpus check --json
```
