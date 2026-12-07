package model

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"
	"time"
)

func TestStartupProfilePhaseAccounting(t *testing.T) {
	prof := NewStartupProfile()
	prof.RecordPhase(StartupPhaseCUDACtxInit, 12*time.Millisecond, 0)
	prof.RecordPhase(StartupPhaseModuleLoad, 8*time.Millisecond, 100<<20)
	prof.RecordPhase(StartupPhaseManifestParse, 5*time.Millisecond, 1<<20)
	prof.RecordPhase(StartupPhaseIORead, 200*time.Millisecond, 2_000_000_000)
	prof.RecordPhase(StartupPhaseIORead, 50*time.Millisecond, 500_000_000)
	prof.RecordPhase(StartupPhaseH2DDMA, 100*time.Millisecond, 2_500_000_000)
	prof.RecordPhase(StartupPhaseGPURepack, 40*time.Millisecond, 2_500_000_000)
	prof.RecordPhase(StartupPhaseKVAlloc, 10*time.Millisecond, 512<<20)
	prof.RecordPhase(StartupPhaseGraphCapture, 25*time.Millisecond, 0)
	prof.Finish()

	snap := prof.Snapshot()
	if snap.SchemaVersion != StartupProfileSchema {
		t.Fatalf("schema = %q, want %q", snap.SchemaVersion, StartupProfileSchema)
	}
	if len(snap.Phases) != len(canonicalStartupPhases) {
		t.Fatalf("phases = %d, want %d", len(snap.Phases), len(canonicalStartupPhases))
	}

	wantOrder := []string{
		StartupPhaseCUDACtxInit,
		StartupPhaseModuleLoad,
		StartupPhaseManifestParse,
		StartupPhaseIORead,
		StartupPhaseH2DDMA,
		StartupPhaseGPURepack,
		StartupPhaseKVAlloc,
		StartupPhaseGraphCapture,
	}
	byName := make(map[string]StartupPhase, len(snap.Phases))
	for i, ph := range snap.Phases {
		if ph.Name != wantOrder[i] {
			t.Fatalf("phase[%d] = %q, want %q", i, ph.Name, wantOrder[i])
		}
		byName[ph.Name] = ph
	}

	ioPhase := byName[StartupPhaseIORead]
	if ioPhase.Calls != 2 {
		t.Fatalf("io_read calls = %d, want 2", ioPhase.Calls)
	}
	if ioPhase.Bytes != 2_500_000_000 {
		t.Fatalf("io_read bytes = %d, want 2500000000", ioPhase.Bytes)
	}
	if math.Abs(ioPhase.DurationMS-250.0) > 0.01 {
		t.Fatalf("io_read duration_ms = %v, want 250", ioPhase.DurationMS)
	}
	if math.Abs(ioPhase.ThroughputGBSec-10.0) > 0.01 {
		t.Fatalf("io_read throughput_gb_s = %v, want 10.0", ioPhase.ThroughputGBSec)
	}

	if math.Abs(snap.AccountedMS-450.0) > 0.01 {
		t.Fatalf("accounted_ms = %v, want 450", snap.AccountedMS)
	}

	var buf bytes.Buffer
	if err := prof.WriteJSON(&buf); err != nil {
		t.Fatalf("WriteJSON: %v", err)
	}
	var decoded StartupSummary
	if err := json.Unmarshal(buf.Bytes(), &decoded); err != nil {
		t.Fatalf("Unmarshal: %v", err)
	}
	if len(decoded.Phases) != len(canonicalStartupPhases) || decoded.SchemaVersion != StartupProfileSchema {
		t.Fatalf("decoded summary mismatch: %+v", decoded)
	}
}

func TestStartupProfileNilDisabled(t *testing.T) {
	var prof *StartupProfile
	span := prof.StartPhase(StartupPhaseIORead)
	span.End(4096)
	prof.RecordPhase(StartupPhaseH2DDMA, time.Millisecond, 1024)
	prof.Finish()
	snap := prof.Snapshot()
	if snap.SchemaVersion != StartupProfileSchema || len(snap.Phases) != 0 {
		t.Fatalf("unexpected nil snapshot: %+v", snap)
	}
	var buf bytes.Buffer
	if err := prof.WriteJSON(&buf); err != nil {
		t.Fatalf("nil WriteJSON: %v", err)
	}
	if buf.Len() != 0 {
		t.Fatalf("nil WriteJSON wrote %d bytes", buf.Len())
	}
}

func TestStartupProfileSafetensorsAndLoad(t *testing.T) {
	dir := t.TempDir()
	cfg := Config{
		ModelType:        "llama",
		HiddenSize:       4,
		NumLayers:        1,
		NumHeads:         1,
		NumKVHeads:       1,
		HeadDim:          4,
		IntermediateSize: 8,
		VocabSize:        4,
	}

	hdrBytes, err := json.Marshal(map[string]stEntry{
		"model.embed_tokens.weight": {
			Dtype:       "F32",
			Shape:       []int{4, 4},
			DataOffsets: []int{0, 64},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	var stBuf bytes.Buffer
	var lenBuf [8]byte
	binary.LittleEndian.PutUint64(lenBuf[:], uint64(len(hdrBytes)))
	stBuf.Write(lenBuf[:])
	stBuf.Write(hdrBytes)
	payload := make([]byte, 64)
	stBuf.Write(payload)

	stPath := filepath.Join(dir, "model.safetensors")
	if err := os.WriteFile(stPath, stBuf.Bytes(), 0o600); err != nil {
		t.Fatal(err)
	}

	prof := NewStartupProfile()
	m, err := LoadSafetensorsWithStartupProfile(stPath, cfg, prof)
	if err != nil {
		t.Fatalf("LoadSafetensorsWithStartupProfile: %v", err)
	}
	prof.Finish()
	if ModelStartupProfile(m) != prof {
		t.Fatalf("model.StartupProfile not attached")
	}
	snap := prof.Snapshot()
	byName := make(map[string]StartupPhase, len(snap.Phases))
	for _, ph := range snap.Phases {
		byName[ph.Name] = ph
	}
	if byName[StartupPhaseManifestParse].Calls == 0 {
		t.Fatalf("expected manifest_parse calls > 0")
	}
	if byName[StartupPhaseIORead].Bytes != 64 {
		t.Fatalf("io_read bytes = %d, want 64", byName[StartupPhaseIORead].Bytes)
	}
	if byName[StartupPhaseGPURepack].Calls == 0 {
		t.Fatalf("expected gpu_repack calls > 0")
	}
}

func TestStartupProfileOverlapAndDeferredPhases(t *testing.T) {
	prof := NewStartupProfile()
	prof.RecordPhase(StartupPhaseCUDACtxInit, 80*time.Millisecond, 0)
	prof.RecordPhase(StartupPhaseManifestPreScan, 60*time.Millisecond, 4096)
	prof.RecordOverlap(85*time.Millisecond, 140*time.Millisecond)
	prof.RecordDeferredPhase(StartupPhaseGraphCaptureDeferred, 120*time.Millisecond, 0)
	prof.RecordDeferredPhase(StartupPhaseRepackDeferred, 30*time.Millisecond, 1<<20)
	prof.Finish()

	snap := prof.Snapshot()
	if math.Abs(snap.AccountedMS-140.0) > 0.01 {
		t.Fatalf("accounted_ms = %v, want 140", snap.AccountedMS)
	}
	if math.Abs(snap.OverlapSavedMS-55.0) > 0.01 {
		t.Fatalf("overlap_saved_ms = %v, want 55", snap.OverlapSavedMS)
	}
	if math.Abs(snap.CriticalPathMS-85.0) > 0.01 {
		t.Fatalf("critical_path_ms = %v, want 85", snap.CriticalPathMS)
	}
	if math.Abs(snap.DeferredMS-150.0) > 0.01 {
		t.Fatalf("deferred_ms = %v, want 150", snap.DeferredMS)
	}

	byName := make(map[string]StartupPhase, len(snap.Phases))
	for _, ph := range snap.Phases {
		byName[ph.Name] = ph
	}
	if !byName[StartupPhaseGraphCaptureDeferred].Deferred {
		t.Fatalf("expected graph_capture_deferred to have Deferred=true")
	}
	if !byName[StartupPhaseRepackDeferred].Deferred {
		t.Fatalf("expected repack_deferred to have Deferred=true")
	}
	if byName[StartupPhaseManifestPreScan].Deferred {
		t.Fatalf("expected manifest_prescan to have Deferred=false")
	}

	var buf bytes.Buffer
	if err := prof.WriteJSON(&buf); err != nil {
		t.Fatalf("WriteJSON: %v", err)
	}
	var decoded StartupSummary
	if err := json.Unmarshal(buf.Bytes(), &decoded); err != nil {
		t.Fatalf("Unmarshal: %v", err)
	}
	if math.Abs(decoded.OverlapSavedMS-55.0) > 0.01 || math.Abs(decoded.DeferredMS-150.0) > 0.01 || math.Abs(decoded.CriticalPathMS-85.0) > 0.01 {
		t.Fatalf("decoded JSON mismatch: %+v", decoded)
	}
}

func TestStartupProfileConcurrentSpanIntervalOverlap(t *testing.T) {
	prof := NewStartupProfile()
	s1 := prof.StartPhase(StartupPhaseCUDACtxInit)
	s2 := prof.StartPhase(StartupPhaseManifestPreScan)
	time.Sleep(15 * time.Millisecond)
	s1.End(0)
	s2.End(1024)
	d := prof.StartDeferredPhase(StartupPhaseGraphCaptureDeferred)
	time.Sleep(5 * time.Millisecond)
	d.End(0)
	prof.Finish()

	snap := prof.Snapshot()
	if snap.OverlapSavedMS <= 0 {
		t.Fatalf("expected positive overlap_saved_ms for concurrent spans, got %v", snap.OverlapSavedMS)
	}
	if snap.CriticalPathMS >= snap.AccountedMS {
		t.Fatalf("expected critical_path_ms (%v) < accounted_ms (%v)", snap.CriticalPathMS, snap.AccountedMS)
	}
	if snap.DeferredMS <= 0 {
		t.Fatalf("expected positive deferred_ms, got %v", snap.DeferredMS)
	}
}

func BenchmarkStartupProfileWaterfall(b *testing.B) {
	b.Run("disabled_nil", func(b *testing.B) {
		var prof *StartupProfile
		b.ReportAllocs()
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			span := prof.StartPhase(StartupPhaseIORead)
			span.End(4096)
		}
	})

	b.Run("enabled", func(b *testing.B) {
		prof := NewStartupProfile()
		b.ReportAllocs()
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			prof.RecordPhase(StartupPhaseIORead, time.Microsecond, 4096)
		}
	})
}
