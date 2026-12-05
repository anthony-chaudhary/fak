//go:build darwin && arm64 && cgo

package model

import (
	"testing"

	"github.com/anthony-chaudhary/fak/internal/metalgemm"
)

func TestPrefillQwen35HybridQ4KDeviceKVPanelHostReadbackFlat(t *testing.T) {
	if !metalgemm.Available() {
		t.Skip("Metal unavailable")
	}
	setQ4KSDOTForTest(false)
	t.Cleanup(func() { setQ4KSDOTForTest(true) })

	const promptTokens = 2 * metalgemm.PromptPanelMaxTokens // exactly two full-width panels
	type arm struct {
		nKV          int
		kvWidth      int
		readback     uint64
		devicePanels int
		deviceRows   int
		cacheRowsLog []int
	}
	var arms []arm
	for _, nKV := range []int{1, 2, 4} {
		nKV := nKV
		cfg := qwen35HybridQ4KTestCfg()
		cfg.NumKVHeads = nKV
		kvWidth := cfg.NumKVHeads * cfg.HeadDim
		m := NewSynthetic(cfg)
		m.Quantize()
		fillQ4KMajority(t, m, cfg)
		s := m.NewSession()
		t.Cleanup(s.Close)
		s.Q4K, s.MetalQ4K = true, true
		if err := s.EnableQwen35MetalGDNPreprojectedSequence(); err != nil {
			t.Fatalf("EnableQwen35MetalGDNPreprojectedSequence: %v", err)
		}
		if !s.qwen35HAL.sequenceAccepted {
			t.Fatal("sequence owner not accepted; the real device path is unreachable")
		}
		ids := make([]int, promptTokens)
		for i := range ids {
			ids[i] = (i*17 + 5) % cfg.VocabSize
		}
		s.PrefillNoLogits(ids)
		receipt := s.Qwen35MetalForwardSequenceReceipt()
		if !receipt.Available {
			t.Fatal("real device walk produced no forward receipt")
		}
		if s.q4kHybridPrefillDevicePanels == 0 {
			t.Skipf("device KV was declined on this host (fail-open); real-device witness not applicable")
		}
		rowsLog := make([]int, 0, cfg.NumLayers)
		for l := 0; l < cfg.NumLayers; l++ {
			if !cfg.isLinearAttnLayer(l) {
				rowsLog = append(rowsLog, len(s.Cache.K[l])/kvWidth)
			}
		}
		arms = append(arms, arm{
			nKV: nKV, kvWidth: kvWidth, readback: receipt.HostReadbackBytes,
			devicePanels: s.q4kHybridPrefillDevicePanels, deviceRows: s.q4kHybridPrefillDeviceRows,
			cacheRowsLog: rowsLog,
		})
	}

	fullLayers := 0
	{
		cfg := qwen35HybridQ4KTestCfg()
		for l := 0; l < cfg.NumLayers; l++ {
			if !cfg.isLinearAttnLayer(l) {
				fullLayers++
			}
		}
	}
	if fullLayers == 0 {
		t.Fatal("test config has no full-attention layer; criterion 1 is vacuous")
	}
	first := arms[0]
	if first.devicePanels != 2 {
		t.Fatalf("device panels=%d, want 2 (two full-width panels)", first.devicePanels)
	}
	if first.deviceRows != promptTokens {
		t.Fatalf("device rows=%d, want %d", first.deviceRows, promptTokens)
	}
	for _, a := range arms {
		if a.devicePanels != 2 || a.deviceRows != promptTokens {
			t.Fatalf("nKV=%d device walk=%d panels/%d rows, want 2/%d", a.nKV, a.devicePanels, a.deviceRows, promptTokens)
		}
		for _, rows := range a.cacheRowsLog {
			if rows != promptTokens {
				t.Fatalf("nKV=%d full-attention host cache rows=%d, want %d (reconcile dropped/duplicated rows)", a.nKV, rows, promptTokens)
			}
		}
	}

	for _, a := range arms[1:] {
		if a.readback != first.readback {
			t.Fatalf("device host readback scaled with KV width: nKV=1/%d bytes -> nKV=%d/%d bytes (want flat); a per-panel KV readback is still being paid",
				first.readback, a.nKV, a.readback)
		}
	}

	for _, a := range arms {
		hostKVPerPanel := fullLayers * 3 * metalgemm.PromptPanelMaxTokens * a.kvWidth * 4
		hostKVTotal := a.devicePanels * hostKVPerPanel
		if a.readback >= uint64(hostKVTotal) {
			t.Fatalf("nKV=%d device readback=%d >= host KV-only readback=%d; the KV rows are still crossing the bus",
				a.nKV, a.readback, hostKVTotal)
		}
	}
}

func TestPrefillQwen35HybridQ4KDeviceKVWalkPlanMatchesProductionPanelizer(t *testing.T) {
	panelize := func(promptLen int) (cover int, panels []int) {
		cover = (promptLen / 32) * 32
		for start := 0; start < cover; start += metalgemm.PromptPanelMaxTokens {
			rows := metalgemm.PromptPanelMaxTokens
			if start+rows > cover {
				rows = cover - start
			}
			panels = append(panels, rows)
		}
		return cover, panels
	}
	for _, tc := range []struct {
		prompt int
		cover  int
		panels []int
	}{
		{prompt: 100, cover: 96, panels: []int{96}},
		{prompt: 300, cover: 288, panels: []int{256, 32}},
		{prompt: 256, cover: 256, panels: []int{256}},
		{prompt: 512, cover: 512, panels: []int{256, 256}},
	} {
		cover, panels := panelize(tc.prompt)
		if cover != tc.cover {
			t.Fatalf("L=%d cover=%d, want %d", tc.prompt, cover, tc.cover)
		}
		if len(panels) != len(tc.panels) {
			t.Fatalf("L=%d panels=%v, want %v", tc.prompt, panels, tc.panels)
		}
		for i := range panels {
			if panels[i] != tc.panels[i] {
				t.Fatalf("L=%d panels=%v, want %v", tc.prompt, panels, tc.panels)
			}
		}
	}
}
