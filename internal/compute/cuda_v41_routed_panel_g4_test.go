//go:build cuda && cgo && fak_cuda_v41_routed_panel_g4 && fak_cuda_v41_routed_mmid && fak_cuda_v41_routed_swiglu && fak_cuda_v41_bf16_publish && fak_cuda_v41_deferred_full_qualification

package compute

import (
	"bytes"
	"encoding/binary"
	"errors"
	"math"
	"os"
	"testing"
)

// G4 witness for the CUDA union panels. Run on the GPU host only:
//   FAK_CUDA_V41_ROUTED_PANEL_G4=1 CGO_ENABLED=1 go test -tags "cuda fak_cuda_v41_routed_panel_g4 \
//     fak_cuda_v41_routed_mmid fak_cuda_v41_routed_swiglu fak_cuda_v41_bf16_publish \
//     fak_cuda_v41_deferred_full_qualification" ./internal/compute/ -run V41RoutedPanelG4 -count=1 -v
// Each row's bytes must equal the per-row synchronous op for the same expert, and each
// status verdict must name the same lowest fault as the per-row path.

func v41PanelBytes(xs []float32) []byte {
	out := make([]byte, 4*len(xs))
	for i, x := range xs {
		binary.LittleEndian.PutUint32(out[4*i:], math.Float32bits(x))
	}
	return out
}

func v41PanelFault(err error) (V41RoutedSwiGLUStage, int, bool) {
	var f *V41RoutedSwiGLUFault
	if errors.As(err, &f) {
		return f.Stage, f.Index, true
	}
	return 0, 0, false
}

func TestV41RoutedPanelG4SwiGLUBitIdenticalToPerRow(t *testing.T) {
	if os.Getenv("FAK_CUDA_V41_ROUTED_PANEL_G4") != "1" {
		t.Skip("explicit device opt-in required; skip is not acceptance")
	}
	t.Setenv("FAK_CUDA_V41_GROUPED_UNION", "on")
	c, ok := Pick("cuda").(*cudaBackend)
	if !ok {
		t.Fatal("cuda backend unavailable")
	}
	const panelRows = 8
	for _, rows := range []int{2, 4, 8} {
		for _, width := range []int{2048, 1000} {
			for _, limit := range []float32{0, 3} {
				first := panelRows - rows
				gateData := make([]float32, panelRows*width)
				upData := make([]float32, panelRows*width)
				for i := range gateData {
					gateData[i] = float32((i*37)%29-14) / 5
					upData[i] = float32((i*11)%23-11) / 4
				}
				// Injected faults: NaN gate lane (first row, index 5), Inf up lane (last row, last index).
				gateData[first*width+5] = float32(math.NaN())
				upData[(panelRows-1)*width+width-1] = float32(math.Inf(1))
				weights := make([]float32, rows)
				for r := range weights {
					weights[r] = -float32(r+1) / 4
				}
				gate := c.UploadClass(NewF32(Default(), []int{panelRows, width}, gateData), F32, MemoryActivation, "g4-gate")
				up := c.UploadClass(NewF32(Default(), []int{panelRows, width}, upData), F32, MemoryActivation, "g4-up")
				if !c.SupportsV41RoutedSwiGLUPanelChunk(gate, up, first, rows) {
					t.Fatalf("rows=%d width=%d: chunk not admitted on the target device", rows, width)
				}
				panel, st, err := c.V41RoutedSwiGLUPanelChunkDeferred(gate, up, first, limit, weights)
				if err != nil {
					t.Fatalf("rows=%d width=%d: panel issue: %v", rows, width, err)
				}
				verdicts, values, err := v41PanelOwner(t, c).V41ReadDeferred([]V41DeferredStatus{st}, []Tensor{panel})
				if err != nil {
					t.Fatalf("rows=%d width=%d: read: %v", rows, width, err)
				}
				for r := 0; r < rows; r++ {
					gRow := c.UploadClass(NewF32(Default(), []int{width}, gateData[(first+r)*width:(first+r+1)*width]), F32, MemoryActivation, "g4-gate-row")
					uRow := c.UploadClass(NewF32(Default(), []int{width}, upData[(first+r)*width:(first+r+1)*width]), F32, MemoryActivation, "g4-up-row")
					want, werr := c.V41RoutedSwiGLU(gRow, uRow, limit, weights[r])
					wantStage, wantIdx, wantFault := v41PanelFault(werr)
					gotStage, gotIdx, gotFault := v41PanelFault(verdicts[r])
					if wantFault != gotFault || wantStage != gotStage || wantIdx != gotIdx {
						t.Fatalf("rows=%d width=%d row=%d: verdict %v (stage %d idx %d) != per-row %v", rows, width, r, verdicts[r], gotStage, gotIdx, werr)
					}
					if werr != nil {
						continue
					}
					got := v41PanelBytes(values[0][r*width : (r+1)*width])
					ref := v41PanelBytes(c.Read(want))
					if !bytes.Equal(got, ref) {
						t.Fatalf("rows=%d width=%d limit=%g row=%d: bytes differ from per-row SwiGLU", rows, width, limit, r)
					}
				}
			}
		}
	}
}

func TestV41RoutedPanelG4DownPublishBitIdenticalToPerRow(t *testing.T) {
	if os.Getenv("FAK_CUDA_V41_ROUTED_PANEL_G4") != "1" {
		t.Skip("explicit device opt-in required; skip is not acceptance")
	}
	t.Setenv("FAK_CUDA_V41_GROUPED_UNION", "on")
	c, ok := Pick("cuda").(*cudaBackend)
	if !ok {
		t.Fatal("cuda backend unavailable")
	}
	const panelRows = 8
	for _, rows := range []int{2, 4, 8} {
		for _, width := range []int{2048, 1000} {
			first := panelRows - rows
			data := make([]float32, panelRows*width)
			for i := range data {
				data[i] = float32((i*13)%31-15) * 1.37
			}
			data[first*width+3] = float32(math.Inf(-1))
			panel := c.UploadClass(NewF32(Default(), []int{panelRows, width}, data), F32, MemoryActivation, "g4-down-panel")
			if !c.SupportsV41RoutedDownPanelChunk(panel, first, rows) {
				t.Fatalf("rows=%d width=%d: down chunk not admitted on the target device", rows, width)
			}
			out, st, err := c.V41RoutedDownPanelChunkDeferred(panel, first, rows)
			if err != nil {
				t.Fatalf("rows=%d width=%d: down issue: %v", rows, width, err)
			}
			verdicts, values, err := v41PanelOwner(t, c).V41ReadDeferred([]V41DeferredStatus{st}, []Tensor{out})
			if err != nil {
				t.Fatalf("rows=%d width=%d: read: %v", rows, width, err)
			}
			for r := 0; r < rows; r++ {
				row := c.UploadClass(NewF32(Default(), []int{width}, data[(first+r)*width:(first+r+1)*width]), F32, MemoryActivation, "g4-down-row")
				want, werr := c.V41BF16Publish(row, V41BF16PublishRoutedDown)
				if (werr != nil) != (verdicts[r] != nil) {
					t.Fatalf("rows=%d width=%d row=%d: verdict %v != per-row %v", rows, width, r, verdicts[r], werr)
				}
				if werr != nil {
					continue
				}
				if !bytes.Equal(v41PanelBytes(values[0][r*width:(r+1)*width]), v41PanelBytes(c.Read(want))) {
					t.Fatalf("rows=%d width=%d row=%d: BF16 bytes differ from per-row publish", rows, width, r)
				}
			}
		}
	}
}

// v41PanelOwner returns the routed status reader the model uses, so panel statuses are read
// by the same cancellation owner as the per-row routed path.
func v41PanelOwner(t *testing.T, c *cudaBackend) V41DeferredStatusBackend {
	t.Helper()
	owner, ok := ResolveV41RoutedDeferredStatus(c)
	if !ok {
		t.Fatal("routed deferred status owner not admitted on the target device")
	}
	return owner
}
