package modelengine

import (
	"context"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/model"
)

func TestBorrowWiringServeKnobsAndEngineMetrics(t *testing.T) {
	t.Setenv("FAK_MODELENGINE_TRANSFER_ADMISSION", "1")
	t.Setenv("FAK_MODELENGINE_LORA_ADAPTERS", "lora-a,lora-b")
	t.Setenv("FAK_MODELENGINE_QWEN_PREFILL_CHUNK_ALIGN", "1")

	e := New()
	sched := e.nativeScheduler()
	defer sched.Close()

	if _, ok := sched.KVLoadAggregates(); !ok {
		t.Fatal("expected KVLoadAggregates enabled by default")
	}
	if _, ok := sched.TransferAdmissionStats(); !ok {
		t.Fatal("expected TransferAdmissionStats enabled when FAK_MODELENGINE_TRANSFER_ADMISSION=1")
	}
	if sched.LoRAGeneration() == 0 {
		t.Fatal("expected LoRAGeneration > 0 when FAK_MODELENGINE_LORA_ADAPTERS is set")
	}
	if got := sched.QwenPrefillChunkAlign(); got != 16 {
		t.Fatalf("QwenPrefillChunkAlign = %d, want 16", got)
	}
	_ = e.SchedulerMetrics()
}

func TestBorrowWiringKVLoadCertificate(t *testing.T) {
	bk, err := NewKVLoadBookkeeper(8)
	if err != nil {
		t.Fatal(err)
	}
	if err := bk.StartLoad("req-1", 2); err != nil {
		t.Fatal(err)
	}
	cert, ok := bk.Certificate("req-1")
	if !ok {
		t.Fatal("expected certificate for req-1")
	}
	if cert.Blocks != 2 || cert.LayoutDesc != "contiguous" {
		t.Fatalf("unexpected cert: %+v", cert)
	}
}

func TestBorrowWiringSchedulerStepPaths(t *testing.T) {
	t.Setenv("FAK_MODELENGINE_KV_CONTINUATION", "1")
	t.Setenv("FAK_MODELENGINE_DECODE_BATCH_BUCKET_PAD", "1")
	t.Setenv("FAK_MODELENGINE_STEP_META_PRECOMPUTE", "1")
	t.Setenv("FAK_MODELENGINE_MIXED_STEP_SPLIT", "1")
	t.Setenv("FAK_NATIVE_MOE_DISPATCH_MODE_SPLIT", "1")

	m := model.NewSynthetic(SyntheticConfig())
	sched := NewNativeScheduler(m)
	defer sched.Close()

	call := &abi.ToolCall{
		Tool: "ping",
		Meta: map[string]string{
			"kv_continuation_handle": "42",
			"kv_continuation_depth":  "1",
		},
	}
	req1, err := sched.Admit(context.Background(), call)
	if err != nil {
		t.Fatal(err)
	}
	req2, err := sched.Admit(context.Background(), &abi.ToolCall{Tool: "pong"})
	if err != nil {
		t.Fatal(err)
	}
	done2 := make(chan struct{})
	go func() {
		defer close(done2)
		for range req2.Tokens() {
		}
	}()
	for range req1.Tokens() {
	}
	<-done2
	if _, err := req1.Result(); err != nil {
		t.Fatal(err)
	}
	if _, err := req2.Result(); err != nil {
		t.Fatal(err)
	}

	if snap := sched.stepLatencySnapshot(); snap.Count == 0 {
		t.Fatal("expected stepLatencySnapshot.Count > 0")
	}
	if stats := sched.inferStatsSnapshot(); len(stats) == 0 {
		t.Fatal("expected inferStatsSnapshot non-empty")
	}
	sched.mu.Lock()
	bucket := sched.lastDecodeBucket
	meta := sched.lastStepMeta
	moeNoOp := sched.lastMoENoOp
	sched.mu.Unlock()
	if bucket == 0 {
		t.Fatalf("lastDecodeBucket = 0, want > 0")
	}
	if meta == nil || !meta.Sealed() {
		t.Fatal("expected sealed StepMetaSnapshot")
	}
	if !moeNoOp {
		t.Fatalf("expected homogeneous decode MoEDispatchPlan NoOp=true")
	}
}

func TestBorrowWiringNativePDCluster(t *testing.T) {
	t.Setenv("FAK_MODELENGINE_INDEXER_CP_MERGE", "1")

	m := model.NewSynthetic(SyntheticConfig())
	cluster := NewNativePDCluster(m, 2)
	defer cluster.Close()

	if cluster.specKV == nil {
		t.Fatal("expected SpecKVBootstrap initialized on NativePDCluster")
	}
	cluster.residency.Observe("decode-1", []string{"p0", "p1"})
	w, _, hit := cluster.routeDecode([]string{"p0", "p1"})
	if !hit || w.Name() != "decode-1" {
		t.Fatalf("routeDecode = (%s, hit=%v), want (decode-1, true)", w.Name(), hit)
	}

	adm, err := cluster.Admit(context.Background(), NativePDRequest{
		Call:   &abi.ToolCall{Tool: "ping"},
		Prompt: []int{1, 2, 3, 4},
	})
	if err != nil {
		t.Fatal(err)
	}
	for range adm.Request.Tokens() {
	}
	if _, err := adm.Request.Result(); err != nil {
		t.Fatal(err)
	}
	if free := cluster.specKV.Free(); free != cluster.specKV.PoolBlocks() {
		t.Fatalf("specKV.Free() = %d, want %d after Admit completion", free, cluster.specKV.PoolBlocks())
	}
}
