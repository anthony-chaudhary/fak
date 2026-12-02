//go:build cuda && cgo

package compute

// cuda_v41_prefill_layer_bench_test.go -- per-layer microbench for the DS4.1 batched routed-expert
// prefill panel: resident weights against the staged copy-stream ring (ticket ds41-prefill-gemm-20261202,
// step 4). Shapes are the DS4.1 census: gate/up 2304x5120, down 5120x2304, 384 experts, top-6.
//
// Routing is modelled as uniform: a ubatch of R tokens makes R*6 picks, so each expert gets
// rowsPerExpert = max(2, R*6/E) rows. One layer iteration dispatches gate, up and down for every
// expert. The reported tok/s is R divided by the per-layer time.
//
// Resident arm: 8 distinct device weight sets are cycled over the E experts (GEMM cost depends on
// shape, not on the bytes). Staged arm: a host blob of all E experts' raw IQ bytes is uploaded per
// layer, prefetched one layer ahead, and each projection is read from its offset in the ticket.
//
// Caveats: the staged arm's host pageable-to-pinned memcpy is inside the timed region, as it is in
// the real path. Output buffers are freed outside the timer so cudaFree does not sync the copy
// stream during timing. The last output is read back once per iteration as the completion fence.
//
// Env knobs: FAK_V41_BENCH_DT (IQ2_XXS default, IQ2_XS, IQ1_M) and FAK_V41_BENCH_EXPERTS (384
// default). The staged blob is about 3.5 GB host and 2 x that device at IQ2_XXS/384.
//
// Run on G4: see _scratch/ds41-bigswing/g4/prefill-witness.md in fak-private.

import (
	"fmt"
	"os"
	"strconv"
	"testing"
)

const (
	v41BenchHidden   = 5120
	v41BenchInter    = 2304
	v41BenchTopK     = 6
	v41BenchPatterns = 8
)

func v41BenchDType() Dtype {
	switch os.Getenv("FAK_V41_BENCH_DT") {
	case "IQ1_M":
		return IQ1_M
	case "IQ2_XS":
		return IQ2_XS
	}
	return IQ2_XXS
}

func v41BenchExperts() int {
	n, err := strconv.Atoi(os.Getenv("FAK_V41_BENCH_EXPERTS"))
	if err != nil || n <= 0 {
		return 384
	}
	return n
}

// v41BenchRowsPerExpert is the uniform-routing panel height for a ubatch of tokens rows, floored at
// the panel minimum of two rows.
func v41BenchRowsPerExpert(tokens, experts int) int {
	r := tokens * v41BenchTopK / experts
	if r < 2 {
		r = 2
	}
	return r
}

// BenchmarkV41PrefillLayerCUDA reports tok/s per layer for resident and staged weights at ubatch
// 512, 1024 and 2048. Run with -tags cuda on a device:
// go test -tags cuda -run x -bench V41PrefillLayer -benchtime 3x ./internal/compute/
func BenchmarkV41PrefillLayerCUDA(b *testing.B) {
	be, ok := Lookup("cuda")
	if !ok {
		b.Skip("cuda backend not registered (build without -tags cuda or no device)")
	}
	cb, ok := be.(*cudaBackend)
	if !ok {
		b.Fatal("cuda backend is not *cudaBackend")
	}
	panel, ok := be.(V41PrefillExpertPanelBackend)
	if !ok {
		b.Fatal("cuda backend does not implement V41PrefillExpertPanelBackend")
	}
	dt := v41BenchDType()
	experts := v41BenchExperts()
	H, I := v41BenchHidden, v41BenchInter
	// gate and up are [I, H]; down is [H, I].
	rawGU, err := cudaV41PrefillRawBytes(dt, I, H)
	if err != nil {
		b.Fatal(err)
	}
	rawD, err := cudaV41PrefillRawBytes(dt, H, I)
	if err != nil {
		b.Fatal(err)
	}
	perExpert := 2*rawGU + rawD

	type weightSet struct{ gate, up, down []byte }
	sets := make([]weightSet, v41BenchPatterns)
	for k := range sets {
		seed := uint64(0x41c0 + k)
		sets[k] = weightSet{
			gate: iqGEMVTestRawFor(dt, I, H, seed),
			up:   iqGEMVTestRawFor(dt, I, H, seed+0x100),
			down: iqGEMVTestRawFor(dt, H, I, seed+0x200),
		}
	}
	resGate := make([]Tensor, len(sets))
	resUp := make([]Tensor, len(sets))
	resDown := make([]Tensor, len(sets))
	for k, s := range sets {
		resGate[k] = be.Upload(NewRawIQ(be, dt, []int{I, H}, s.gate), dt)
		resUp[k] = be.Upload(NewRawIQ(be, dt, []int{I, H}, s.up), dt)
		resDown[k] = be.Upload(NewRawIQ(be, dt, []int{H, I}, s.down), dt)
	}
	defer func() {
		for k := range sets {
			be.Free(resGate[k])
			be.Free(resUp[k])
			be.Free(resDown[k])
		}
	}()

	blob := make([]byte, experts*perExpert)
	for e := 0; e < experts; e++ {
		s := sets[e%len(sets)]
		base := e * perExpert
		copy(blob[base:], s.gate)
		copy(blob[base+rawGU:], s.up)
		copy(blob[base+2*rawGU:], s.down)
	}
	if err := cb.V41PrefillStageReserve(len(blob), I*H*2); err != nil {
		b.Fatal(err)
	}

	for _, tokens := range []int{512, 1024, 2048} {
		rows := v41BenchRowsPerExpert(tokens, experts)
		xg := make([]float32, 0, rows*H)
		xd := make([]float32, 0, rows*I)
		for tok := 0; tok < rows; tok++ {
			xg = append(xg, iqGEMVTestX(H, tok)...)
			xd = append(xd, iqGEMVTestX(I, tok)...)
		}
		devXG := be.Upload(NewF32(be, []int{rows * H}, xg), F32)
		devXD := be.Upload(NewF32(be, []int{rows * I}, xd), F32)

		b.Run(fmt.Sprintf("resident/R%d", tokens), func(b *testing.B) {
			outs := make([]Tensor, 0, 3*experts)
			b.ResetTimer()
			for it := 0; it < b.N; it++ {
				var last Tensor
				for e := 0; e < experts; e++ {
					k := e % len(sets)
					for _, p := range []struct {
						w Tensor
						x Tensor
					}{{resGate[k], devXG}, {resUp[k], devXG}, {resDown[k], devXD}} {
						y, err := panel.V41PrefillExpertPanel(p.w, p.x, rows)
						if err != nil {
							b.Fatal(err)
						}
						outs = append(outs, y)
						last = y
					}
				}
				be.Read(last)
				b.StopTimer()
				for _, y := range outs {
					be.Free(y)
				}
				outs = outs[:0]
				b.StartTimer()
			}
			b.StopTimer()
			b.ReportMetric(float64(tokens)*float64(b.N)/b.Elapsed().Seconds(), "tok/s")
			b.ReportMetric(float64(tokens*v41BenchTopK)*float64(b.N)/b.Elapsed().Seconds(), "picks/s")
		})

		b.Run(fmt.Sprintf("staged/R%d", tokens), func(b *testing.B) {
			cur, err := cb.V41PrefillStageUpload(blob)
			if err != nil {
				b.Fatal(err)
			}
			outs := make([]Tensor, 0, 3*experts)
			before := cb.V41PrefillStageSnapshot()
			b.ResetTimer()
			for it := 0; it < b.N; it++ {
				// Prefetch the next layer's blob before this layer's panels, so the copy overlaps.
				next, err := cb.V41PrefillStageUpload(blob)
				if err != nil {
					b.Fatal(err)
				}
				var last Tensor
				for e := 0; e < experts; e++ {
					base := e * perExpert
					for _, p := range []struct {
						off, out, in int
						x            Tensor
					}{{base, I, H, devXG}, {base + rawGU, I, H, devXG}, {base + 2*rawGU, H, I, devXD}} {
						y, err := cb.V41PrefillExpertPanelStaged(cur, p.off, dt, p.out, p.in, p.x, rows)
						if err != nil {
							b.Fatal(err)
						}
						outs = append(outs, y)
						last = y
					}
				}
				if err := cb.V41PrefillStageRelease(&cur); err != nil {
					b.Fatal(err)
				}
				cur = next
				be.Read(last)
				b.StopTimer()
				for _, y := range outs {
					be.Free(y)
				}
				outs = outs[:0]
				b.StartTimer()
			}
			b.StopTimer()
			after := cb.V41PrefillStageSnapshot()
			if err := cb.V41PrefillStageRelease(&cur); err != nil {
				b.Fatal(err)
			}
			n := float64(b.N)
			b.ReportMetric(float64(tokens)*n/b.Elapsed().Seconds(), "tok/s")
			b.ReportMetric(float64(tokens*v41BenchTopK)*n/b.Elapsed().Seconds(), "picks/s")
			b.ReportMetric(float64(after.UploadIssueNs-before.UploadIssueNs)/n/1e6, "upload_issue_ms/layer")
			b.ReportMetric((after.UploadDeviceMs-before.UploadDeviceMs)/n, "h2d_device_ms/layer")
			b.ReportMetric(float64(after.PanelNs-before.PanelNs)/n/1e6, "panel_dispatch_ms/layer")
		})

		be.Free(devXG)
		be.Free(devXD)
	}
}
