//go:build cuda && cgo

package ggufload

import "testing"

// Cutting a prompt into prefill forwards must not change the single-sequence greedy
// continuation: a prompt longer than the chunk, prefilled in chunk-sized forwards,
// gives the tokens the same prompt gives in one forward. The unchunked arm runs
// first and is the reference. Each arm opens its own model because the chunk sizes
// the rings at bind.
//
// The device may admit less than the asked wide chunk (a 16 GB card with a resident
// model narrows it), so the reference prompt is sized to the width the device
// admits for the wide arm: one forward then genuinely covers the whole prompt.
func TestInkling2CUDAResidentPrefillChunkParity(t *testing.T) {
	const n = 16
	t.Setenv(inkling2PrefillChunkEnv, "2048")
	t.Setenv("FAK_INKLING2_BATCHED_PREFILL", "1")
	probe, be := openInkling2CUDAForTest(t, "")
	s, err := newInkling2Resident(probe, be)
	if err != nil {
		probe.Close()
		t.Fatal(err)
	}
	admitted := s.chunkMax
	s.close()
	probe.Close()
	if admitted < inkling2PrefillChunkBase {
		t.Skipf("device admits a wide chunk of %d tokens, below the %d-token base; no unchunked reference fits",
			admitted, inkling2PrefillChunkBase)
	}
	promptLen := admitted
	prompt := inkling2PrefillPrompt(promptLen)
	t.Logf("CHUNK_PARITY admitted wide chunk %d tokens; reference prompt %d tokens", admitted, promptLen)
	arms := []struct {
		env    string
		widest int
	}{
		{"2048", promptLen},
		{"512", min(512, promptLen)},
		{"256", 256},
	}
	var ref []int
	for _, arm := range arms {
		t.Run("chunk="+arm.env, func(t *testing.T) {
			t.Setenv(inkling2PrefillChunkEnv, arm.env)
			t.Setenv("FAK_INKLING2_BATCHED_PREFILL", "1")
			m, be := openInkling2CUDAForTest(t, "")
			defer m.Close()
			got, st, err := inkling2ResidentGreedy(m, be, prompt, n)
			if err != nil {
				t.Fatal(err)
			}
			t.Logf("CHUNK_PARITY prompt %d tokens, chunk %s: widest forward %d, prefill %s, greedy %v",
				promptLen, arm.env, st.PrefillChunk, st.Prefill, got)
			if st.PrefillChunk != arm.widest {
				t.Fatalf("chunk %s: widest prefill forward %d tokens, want %d (the device refused this width or the plan did not chunk)",
					arm.env, st.PrefillChunk, arm.widest)
			}
			if ref == nil {
				ref = got
				return
			}
			for j := range ref {
				if got[j] != ref[j] {
					t.Errorf("chunk %s: greedy token %d = %d, unchunked = %d (chunked %v, unchunked %v)",
						arm.env, j, got[j], ref[j], got, ref)
					break
				}
			}
		})
	}
}
