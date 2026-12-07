package engine

import (
	"context"
	"errors"
	"testing"
)

// fak-test:runtime fast est=10ms lane=default
// fak-test:justify verifies LoopsControlPlane CAS adapter swap, unsafe pickle rejection, logprobs/weights_rev sampling, and pause/resume gating
func TestLoopsControlPlaneSampleSwapPauseResume(t *testing.T) {
	cp := NewLoopsControlPlane("rev-0", nil, nil)

	resp, err := cp.Sample(context.Background(), SampleRequest{
		Prompt:    "hello",
		MaxTokens: 3,
	})
	if err != nil {
		t.Fatalf("Sample: %v", err)
	}
	if resp.WeightsRev != "rev-0" {
		t.Fatalf("WeightsRev = %q, want rev-0", resp.WeightsRev)
	}
	if len(resp.Tokens) != 3 || len(resp.Logprobs) != 3 {
		t.Fatalf("tokens/logprobs len = %d/%d, want 3/3", len(resp.Tokens), len(resp.Logprobs))
	}
	for i, lp := range resp.Logprobs {
		if lp.Logprob > 0 {
			t.Fatalf("logprob[%d] = %v, want <= 0", i, lp.Logprob)
		}
	}

	if _, err := cp.SwapAdapter(AdapterSwapRequest{
		ExpectedWeightsRev: "wrong-rev",
		AdapterID:          "lora-a",
		AdapterPath:        "adapter.safetensors",
	}); !errors.Is(err, ErrWeightsRevMismatch) {
		t.Fatalf("stale CAS SwapAdapter err = %v, want ErrWeightsRevMismatch", err)
	}

	for _, bad := range []AdapterSwapRequest{
		{ExpectedWeightsRev: "rev-0", AdapterID: "bad", AdapterPath: "weights.pkl"},
		{ExpectedWeightsRev: "rev-0", AdapterID: "bad", AdapterPath: "model.pt"},
		{ExpectedWeightsRev: "rev-0", AdapterID: "bad", Payload: []byte{0x80, 0x04, 0x95}},
		{ExpectedWeightsRev: "rev-0", AdapterID: "bad", Payload: []byte("c__builtin__\neval\n")},
	} {
		if _, err := cp.SwapAdapter(bad); !errors.Is(err, ErrUnsafePickleRejected) {
			t.Fatalf("pickle SwapAdapter(%+v) err = %v, want ErrUnsafePickleRejected", bad.AdapterPath, err)
		}
	}

	rec, err := cp.SwapAdapter(AdapterSwapRequest{
		ExpectedWeightsRev: "rev-0",
		AdapterID:          "lora-a",
		AdapterPath:        "adapter.safetensors",
	})
	if err != nil {
		t.Fatalf("SwapAdapter: %v", err)
	}
	if !rec.Swapped || rec.PrevWeightsRev != "rev-0" || rec.WeightsRev == "rev-0" || rec.Epoch != 1 {
		t.Fatalf("unexpected receipt: %+v", rec)
	}

	if _, err := cp.Sample(context.Background(), SampleRequest{
		Prompt:             "hello",
		ExpectedWeightsRev: "rev-0",
	}); !errors.Is(err, ErrWeightsRevMismatch) {
		t.Fatalf("Sample with stale expected_weights_rev err = %v, want ErrWeightsRevMismatch", err)
	}

	p := cp.Pause()
	if !p.Paused {
		t.Fatal("Pause() did not mark paused")
	}
	if _, err := cp.Sample(context.Background(), SampleRequest{Prompt: "hello"}); !errors.Is(err, ErrServerPaused) {
		t.Fatalf("Sample while paused err = %v, want ErrServerPaused", err)
	}

	r := cp.Resume()
	if r.Paused {
		t.Fatal("Resume() did not clear paused")
	}
	resp2, err := cp.Sample(context.Background(), SampleRequest{Prompt: "hello", MaxTokens: 2})
	if err != nil {
		t.Fatalf("Sample after Resume: %v", err)
	}
	if resp2.WeightsRev != rec.WeightsRev || resp2.AdapterID != "lora-a" || resp2.Epoch != 1 {
		t.Fatalf("post-swap Sample metadata = (%q, %q, %d), want (%q, lora-a, 1)",
			resp2.WeightsRev, resp2.AdapterID, resp2.Epoch, rec.WeightsRev)
	}
}
