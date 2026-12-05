//go:build darwin && arm64 && cgo

package model

import (
	"testing"

	"github.com/anthony-chaudhary/fak/internal/metalgemm"
)

func TestQwen35FusedDecodeBlockOneCommandBufferPerLayer(t *testing.T) {
	f := newQwen35DecodeBlockFixture(t)
	defer f.close()

	state, err := metalgemm.NewGDNState(f.geom)
	if err != nil {
		t.Fatal(err)
	}
	defer state.Close()
	cpu := f.m.NewSession()
	cpu.Q4K = true
	seedQwen35DecodeBlockStates(t, f, state, cpu)
	defer cpu.Close()

	input := randomVecF(f.m.Cfg.HiddenSize, 94900)
	want := qwen35DecodeBlockCPU(f, cpu, input)
	got, receipt, accepted, runErr := metalgemm.RunQwen35Decode(metalgemm.Qwen35DecodeRequest{
		Input: input, Weights: f.weights, State: state, Panel: f.panel, Block: &f.block,
	})
	if runErr != nil || !accepted {
		t.Fatalf("fused block accepted=%v err=%v", accepted, runErr)
	}
	if receipt.CommandBuffers != 1 || receipt.Commits != 1 || receipt.CompletionWaits != 1 {
		t.Fatalf("fused block command buffers=%d commits=%d waits=%d, want 1/1/1", receipt.CommandBuffers, receipt.Commits, receipt.CompletionWaits)
	}
	if receipt.Encoders <= 1 {
		t.Fatalf("fused block encoders=%d, want many dispatches inside one command buffer", receipt.Encoders)
	}
	assertQwen35DecodeBlockParity(t, "fused block hidden", want, got)
}

func TestQwen35MetalCommandBufferAccountingCountsGraph(t *testing.T) {
	s := &Session{}
	s.ResetMetalCommandBuffers()
	s.countMetalGraphCommandBuffer(1)
	s.countMetalCommandBuffer(1) // the LM head GEMV that follows the graph
	if got, want := s.MetalCommandBuffers(), 2; got != want {
		t.Fatalf("per-token Metal command buffers=%d, want %d", got, want)
	}
	if got, want := s.MetalGraphCommandBuffers(), 1; got != want {
		t.Fatalf("graph command buffers=%d, want %d", got, want)
	}
	if got, want := s.MetalDispatchCommandBuffers(), 1; got != want {
		t.Fatalf("dispatch command buffers=%d, want %d", got, want)
	}
}
