package ggufload

import (
	"fmt"
	"strings"
	"testing"
)

// fak-test:runtime fast est=1s lane=default

type b300TestModelBudget struct {
	name             string
	layers           int
	f16BytesPerToken int64
	otherBaseBytes   int64
	draftReserve     int64
}

func (b b300TestModelBudget) Validate() error {
	if b.layers <= 0 || b.f16BytesPerToken <= 0 {
		return fmt.Errorf("invalid test budget %s", b.name)
	}
	return nil
}

func (b b300TestModelBudget) Layers() int { return b.layers }

func (b b300TestModelBudget) DeviceHeadroom(freeBytes int64) int64 {
	h := freeBytes / 20
	if h < 512<<20 {
		return 512 << 20
	}
	return h
}

func (b b300TestModelBudget) ResidentKVBytes(ctx int, _ bool, _ int, dtype ServeKVDType) int64 {
	if ctx <= 0 {
		return 0
	}
	perTok := b.f16BytesPerToken
	switch dtype {
	case ServeKVF32:
		perTok *= 2
	case ServeKVFP8:
		perTok /= 2
	case ServeKVNVFP4:
		perTok /= 4
	}
	if perTok < 1 {
		perTok = 1
	}
	return int64(ctx) * perTok
}

func (b b300TestModelBudget) ResidentOtherBytes(chunk int) int64 {
	if chunk <= 0 {
		chunk = 64
	}
	return b.otherBaseBytes + int64(chunk)*256*1024
}

func (b b300TestModelBudget) KVFit(ctx int, batched bool, chunk int, dtype ServeKVDType, other, freeBytes int64) (int64, error) {
	kv := b.ResidentKVBytes(ctx, batched, chunk, dtype)
	avail := freeBytes - b.DeviceHeadroom(freeBytes)
	if kv+other > avail {
		return kv, fmt.Errorf("kv %d + other %d exceeds avail %d", kv, other, avail)
	}
	return kv, nil
}

func (b b300TestModelBudget) MaxResidentCtx(batched bool, chunk int, dtype ServeKVDType, ceil int, budget int64) int {
	if budget <= 0 || ceil <= 0 {
		return 0
	}
	lo, hi := 0, ceil
	for lo < hi {
		mid := (lo + hi + 1) / 2
		if b.ResidentKVBytes(mid, batched, chunk, dtype) <= budget {
			lo = mid
		} else {
			hi = mid - 1
		}
	}
	return lo
}

func (b b300TestModelBudget) BatchNeedBytes(concurrency, ctx, chunk int, dtype ServeKVDType) int64 {
	return int64(concurrency)*b.ResidentKVBytes(ctx, chunk > 0, chunk, dtype) + b.ResidentOtherBytes(chunk)
}

func (b b300TestModelBudget) EnvelopeConstraints(_ string) ServeEnvelopeConstraints {
	return ServeEnvelopeConstraints{
		DefaultCtx:        65536,
		MinCtx:            8192,
		AutoCtxCeiling:    262144,
		ResidentCtxFitMax: 262144,
		HardMaxCtx:        262144,
		MaxBatch:          16,
		DraftReserveBytes: b.draftReserve,
	}
}

func TestHardwareEnvelopeForCUDA(t *testing.T) {
	t.Parallel()

	const b300Free = int64(268) << 30

	b300 := HardwareEnvelopeForCUDA(10, 3, b300Free, 120900, true)
	if b300.SMArch != 103 || !b300.HasFP16 || !b300.HasFP8 || !b300.HasNVFP4 || !b300.HasDSparkDraft || b300.FreeVRAMBytes != b300Free {
		t.Fatalf("B300 sm_103 cuBLAS 120900 envelope mismatch: %+v", b300)
	}

	b300OldCuBLAS := HardwareEnvelopeForCUDA(10, 3, b300Free, 120899, false)
	if b300OldCuBLAS.SMArch != 103 || !b300OldCuBLAS.HasFP16 || !b300OldCuBLAS.HasFP8 || b300OldCuBLAS.HasNVFP4 || b300OldCuBLAS.HasDSparkDraft {
		t.Fatalf("B300 sm_103 cuBLAS 120899 should gate NVFP4: %+v", b300OldCuBLAS)
	}

	cases := []struct {
		name      string
		major     int
		minor     int
		cublas    int
		wantSM    int
		wantFP16  bool
		wantFP8   bool
		wantNVFP4 bool
	}{
		{"sm_100", 10, 0, 120900, 100, true, true, true},
		{"sm_103", 10, 3, 120900, 103, true, true, true},
		{"sm_120", 12, 0, 120900, 120, true, true, true},
		{"sm_90_hopper", 9, 0, 120900, 90, true, true, false},
		{"sm_89_ada", 8, 9, 120900, 89, true, true, false},
		{"sm_80_ampere", 8, 0, 120900, 80, true, false, false},
		{"unknown", 0, 0, 120900, 0, false, false, false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			got := HardwareEnvelopeForCUDA(tc.major, tc.minor, 64<<30, tc.cublas, false)
			if got.SMArch != tc.wantSM || got.HasFP16 != tc.wantFP16 || got.HasFP8 != tc.wantFP8 || got.HasNVFP4 != tc.wantNVFP4 {
				t.Fatalf("HardwareEnvelopeForCUDA(%d,%d) = %+v, want sm=%d fp16=%v fp8=%v nvfp4=%v",
					tc.major, tc.minor, got, tc.wantSM, tc.wantFP16, tc.wantFP8, tc.wantNVFP4)
			}
		})
	}
}

func TestResolveServeIntentB300MultiModel(t *testing.T) {
	t.Parallel()

	const (
		gib             = int64(1) << 30
		b300UsableHBM3e = int64(268) * gib
	)

	models := []struct {
		name        string
		budget      ModelMemoryBudget
		weightsUsed int64
	}{
		{
			name: "Qwen3.8-27B",
			budget: b300TestModelBudget{
				name:             "Qwen3.8-27B",
				layers:           64,
				f16BytesPerToken: 128 << 10,
				otherBaseBytes:   2 * gib,
				draftReserve:     512 << 20,
			},
			weightsUsed: 15 * gib,
		},
		{
			name: "DeepSeek-V4.1-EP2",
			budget: b300TestModelBudget{
				name:             "DeepSeek-V4.1-EP2",
				layers:           61,
				f16BytesPerToken: 140 << 10,
				otherBaseBytes:   4 * gib,
				draftReserve:     1 * gib,
			},
			weightsUsed: 190 * gib,
		},
		{
			name: "DeepSeek-V4.1-EP8",
			budget: b300TestModelBudget{
				name:             "DeepSeek-V4.1-EP8",
				layers:           61,
				f16BytesPerToken: 140 << 10,
				otherBaseBytes:   2 * gib,
				draftReserve:     1 * gib,
			},
			weightsUsed: 55 * gib,
		},
		{
			name: "MiniMax-M4",
			budget: b300TestModelBudget{
				name:             "MiniMax-M4",
				layers:           80,
				f16BytesPerToken: 160 << 10,
				otherBaseBytes:   3 * gib,
				draftReserve:     512 << 20,
			},
			weightsUsed: 120 * gib,
		},
		{
			name:        "Inkling-2",
			budget:      inkling2MemoryBudget{hp: inkling2MiniKVShape()},
			weightsUsed: 12 * gib,
		},
	}

	profiles := []struct {
		profile    ServeProfile
		wantConc   int
		wantMinCtx int
		wantSpec   bool
	}{
		{ServeProfileCoding, 1, 65536, true},
		{ServeProfileChat, 1, 16384, true},
		{ServeProfileBatch, 4, 16384, false},
		{ServeProfileLongDoc, 1, 131072, true},
	}

	for _, m := range models {
		m := m
		t.Run(m.name, func(t *testing.T) {
			t.Parallel()
			free := b300UsableHBM3e - m.weightsUsed
			hw := HardwareEnvelopeForCUDA(10, 3, free, 120900, true)
			if hw.SMArch != 103 || !hw.HasNVFP4 || !hw.HasFP8 || !hw.HasFP16 {
				t.Fatalf("unexpected B300 hw envelope: %+v", hw)
			}

			for _, p := range profiles {
				p := p
				t.Run(string(p.profile), func(t *testing.T) {
					plan, err := ResolveServeIntent(m.budget, ServeIntent{Profile: p.profile}, hw)
					if err != nil {
						t.Fatalf("ResolveServeIntent(%s, %s) failed: %v", m.name, p.profile, err)
					}
					if plan.SpillLayers != 0 {
						t.Fatalf("%s %s spilled %d layers on 268 GiB B300 (free=%d): %s", m.name, p.profile, plan.SpillLayers, free, plan.Summary)
					}
					if plan.Concurrency != p.wantConc {
						t.Fatalf("concurrency=%d, want %d", plan.Concurrency, p.wantConc)
					}
					if plan.Ctx < p.wantMinCtx {
						t.Fatalf("ctx=%d < min %d", plan.Ctx, p.wantMinCtx)
					}
					if plan.EnableSpec != p.wantSpec {
						t.Fatalf("enableSpec=%v, want %v (%s)", plan.EnableSpec, p.wantSpec, plan.Summary)
					}
					if !strings.Contains(plan.Summary, "sm_103") {
						t.Fatalf("summary %q missing sm_103", plan.Summary)
					}
				})
			}

			nvfp4 := ServeKVNVFP4
			plan, err := ResolveServeIntent(m.budget, ServeIntent{
				Profile:         ServeProfileLongDoc,
				ExpertOverrides: ExpertOverrides{KVDType: &nvfp4},
			}, hw)
			if err != nil || plan.KVDType != ServeKVNVFP4 || plan.SpillLayers != 0 {
				t.Fatalf("%s NVFP4 override on B300 failed: plan=%+v err=%v", m.name, plan, err)
			}
		})
	}
}
