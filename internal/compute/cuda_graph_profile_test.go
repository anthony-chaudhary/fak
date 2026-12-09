package compute

import (
	"errors"
	"fmt"
	"math"
	"os"
	"reflect"
	"strings"
	"testing"
)

// fak-test:runtime fast est=5ms lane=default
func TestCUDAGraphProfileLinearChain(t *testing.T) {
	nodes := []CUDAGraphNodeProfile{
		{NodeID: "n0", Kernel: "rmsnorm", DurationUs: 5.0, Stream: "s0", Stage: "layer0"},
		{NodeID: "n1", Kernel: "k_q4k_mmvq_gemv", DurationUs: 40.0, Deps: []string{"n0"}, Stream: "s0", Stage: "layer0"},
		{NodeID: "n2", Kernel: "k_rope", DurationUs: 4.0, Deps: []string{"n1"}, Stream: "s0", Stage: "layer0"},
		{NodeID: "n3", Kernel: "k_flash_attention", DurationUs: 21.0, Deps: []string{"n2"}, Stream: "s0", Stage: "layer0"},
	}

	report, err := AnalyzeCUDAGraphProfile(nodes)
	if err != nil {
		t.Fatalf("AnalyzeCUDAGraphProfile failed: %v", err)
	}
	if report.NodeCount != 4 || report.EdgeCount != 3 || report.UntimedNodes != 0 {
		t.Fatalf("counts = (%d, %d, %d), want (4, 3, 0)", report.NodeCount, report.EdgeCount, report.UntimedNodes)
	}
	if math.Abs(report.CriticalPathUs-70.0) > 1e-9 || math.Abs(report.TotalWorkUs-70.0) > 1e-9 {
		t.Fatalf("times = (crit=%g, work=%g), want (70, 70)", report.CriticalPathUs, report.TotalWorkUs)
	}
	if math.Abs(report.OverlapRatio-1.0) > 1e-9 {
		t.Fatalf("OverlapRatio = %g, want 1.0", report.OverlapRatio)
	}
	wantPath := []string{"n0", "n1", "n2", "n3"}
	if !reflect.DeepEqual(report.CriticalPath, wantPath) {
		t.Fatalf("CriticalPath = %v, want %v", report.CriticalPath, wantPath)
	}
	for _, n := range report.Nodes {
		if !n.IsCritical || n.Slack != 0 {
			t.Fatalf("node %s: IsCritical=%v Slack=%g, want critical with 0 slack", n.NodeID, n.IsCritical, n.Slack)
		}
		if n.EarliestStart != n.LatestStart || n.EarliestFinish != n.LatestFinish {
			t.Fatalf("node %s: ES/LS=(%g,%g) EF/LF=(%g,%g)", n.NodeID, n.EarliestStart, n.LatestStart, n.EarliestFinish, n.LatestFinish)
		}
	}
	if len(report.OpBreakdown) != 4 || report.OpBreakdown[0].OpClass != KernelOpMatvec {
		t.Fatalf("OpBreakdown = %#v, want matvec first", report.OpBreakdown)
	}
}

// fak-test:runtime fast est=5ms lane=default
func TestCUDAGraphProfileDiamondDAG(t *testing.T) {
	nodes := []CUDAGraphNodeProfile{
		{NodeID: "join", Kernel: "k_add", DurationUs: 5.0, Deps: []string{"fast", "slow", "slow"}},
		{NodeID: "fast", Kernel: "k_rope", DurationUs: 10.0, Deps: []string{"root"}},
		{NodeID: "slow", Kernel: "k_q4k_mmvq_gemv", DurationUs: 30.0, Deps: []string{"root"}},
		{NodeID: "root", Kernel: "rmsnorm", DurationUs: 10.0},
	}

	report, err := AnalyzeCUDAGraphProfile(nodes)
	if err != nil {
		t.Fatalf("AnalyzeCUDAGraphProfile failed: %v", err)
	}
	if report.EdgeCount != 4 {
		t.Fatalf("EdgeCount = %d, want 4 (deduplicated)", report.EdgeCount)
	}
	if math.Abs(report.CriticalPathUs-45.0) > 1e-9 {
		t.Fatalf("CriticalPathUs = %g, want 45", report.CriticalPathUs)
	}
	if math.Abs(report.TotalWorkUs-55.0) > 1e-9 {
		t.Fatalf("TotalWorkUs = %g, want 55", report.TotalWorkUs)
	}
	wantOverlap := 55.0 / 45.0
	if math.Abs(report.OverlapRatio-wantOverlap) > 1e-9 {
		t.Fatalf("OverlapRatio = %g, want %g", report.OverlapRatio, wantOverlap)
	}
	wantPath := []string{"root", "slow", "join"}
	if !reflect.DeepEqual(report.CriticalPath, wantPath) {
		t.Fatalf("CriticalPath = %v, want %v", report.CriticalPath, wantPath)
	}

	byID := make(map[string]CUDAGraphNodeTiming, len(report.Nodes))
	for _, n := range report.Nodes {
		byID[n.NodeID] = n
	}
	fast := byID["fast"]
	if fast.IsCritical {
		t.Fatal("fast branch must not be critical")
	}
	if math.Abs(fast.Slack-20.0) > 1e-9 || fast.EarliestStart != 10.0 || fast.EarliestFinish != 20.0 || fast.LatestStart != 30.0 || fast.LatestFinish != 40.0 {
		t.Fatalf("fast timing = %#v, want ES=10 EF=20 LS=30 LF=40 Slack=20", fast)
	}
	slow := byID["slow"]
	if !slow.IsCritical || slow.Slack != 0 {
		t.Fatalf("slow timing = %#v, want critical with 0 slack", slow)
	}

	var critSum, workSum float64
	for _, op := range report.OpBreakdown {
		critSum += op.CriticalPathUs
		workSum += op.TotalWorkUs
		if op.OpClass == KernelOpRope && op.CriticalPathUs != 0 {
			t.Fatalf("non-critical rope op got CriticalPathUs=%g, want 0", op.CriticalPathUs)
		}
	}
	if math.Abs(critSum-report.CriticalPathUs) > 1e-9 || math.Abs(workSum-report.TotalWorkUs) > 1e-9 {
		t.Fatalf("op breakdown sums = (crit=%g, work=%g), want (%g, %g)", critSum, workSum, report.CriticalPathUs, report.TotalWorkUs)
	}

	reversed := make([]CUDAGraphNodeProfile, len(nodes))
	for i := range nodes {
		reversed[i] = nodes[len(nodes)-1-i]
	}
	reportRev, err := AnalyzeCUDAGraphProfile(reversed)
	if err != nil {
		t.Fatalf("reversed AnalyzeCUDAGraphProfile failed: %v", err)
	}
	if !reflect.DeepEqual(report, reportRev) {
		t.Fatalf("report not deterministic across input permutations:\n%#v\nvs\n%#v", report, reportRev)
	}
}

// fak-test:runtime fast est=5ms lane=default
func TestCUDAGraphProfileMultiStreamParallel(t *testing.T) {
	nodes := []CUDAGraphNodeProfile{
		{NodeID: "prep", Kernel: "rmsnorm", StartUs: 0, EndUs: 5, Stream: "main"},
		{NodeID: "s1_a", Kernel: "k_q4k_mmvq_gemv", DurationUs: 25, Deps: []string{"prep"}, Stream: "s1"},
		{NodeID: "s1_b", Kernel: "k_swiglu", DurationUs: 10, Deps: []string{"s1_a"}, Stream: "s1"},
		{NodeID: "s2_a", Kernel: "k_flash_attention", DurationUs: 40, Deps: []string{"prep"}, Stream: "s2"},
		{NodeID: "s3_a", Kernel: "d2d_copy", DurationUs: 15, Deps: []string{"prep"}, Stream: "s3"},
		{NodeID: "sync_barrier", Kernel: "k_graph_once_position", DurationUs: 0, Deps: []string{"s1_b", "s2_a", "s3_a"}, Stream: "main", Untimed: true},
		{NodeID: "tail", Kernel: "argmax_pairs", DurationUs: 8, Deps: []string{"sync_barrier"}, Stream: "main"},
	}

	report, err := AnalyzeCUDAGraphProfile(nodes)
	if err != nil {
		t.Fatalf("AnalyzeCUDAGraphProfile failed: %v", err)
	}
	if report.UntimedNodes != 1 {
		t.Fatalf("UntimedNodes = %d, want 1", report.UntimedNodes)
	}
	if math.Abs(report.CriticalPathUs-53.0) > 1e-9 {
		t.Fatalf("CriticalPathUs = %g, want 53", report.CriticalPathUs)
	}
	if math.Abs(report.TotalWorkUs-103.0) > 1e-9 {
		t.Fatalf("TotalWorkUs = %g, want 103", report.TotalWorkUs)
	}
	wantPath := []string{"prep", "s2_a", "sync_barrier", "tail"}
	if !reflect.DeepEqual(report.CriticalPath, wantPath) {
		t.Fatalf("CriticalPath = %v, want %v", report.CriticalPath, wantPath)
	}

	kp := KernelProfileFromCUDAGraph("cuda", report)
	if kp == nil || kp.Backend != "cuda" || kp.Ops != 6 || kp.UntimedCompute != 1 {
		t.Fatalf("KernelProfileFromCUDAGraph = %#v", kp)
	}
	sum := KernelProfileAdd(kp, kp)
	if sum == nil || sum.Ops != 12 || math.Abs(sum.GPUNS-206000.0) > 1e-6 || math.Abs(sum.WallNS-106000.0) > 1e-6 {
		t.Fatalf("KernelProfileAdd(kp, kp) = %#v", sum)
	}
	delta := KernelProfileDelta(kp, sum)
	if !reflect.DeepEqual(delta, kp) {
		t.Fatalf("KernelProfileDelta(kp, kp+kp) = %#v, want %#v", delta, kp)
	}
}

// fak-test:runtime fast est=20ms lane=default
func TestCUDAGraphProfileDecodeScale1576Nodes(t *testing.T) {
	const totalNodes = 1576
	const blockSize = 4
	const blocks = totalNodes / blockSize
	nodes := make([]CUDAGraphNodeProfile, 0, totalNodes)
	var prevJoin string
	for b := 0; b < blocks; b++ {
		stage := fmt.Sprintf("block_%03d", b)
		normID := fmt.Sprintf("b%03d_norm", b)
		attnID := fmt.Sprintf("b%03d_attn", b)
		mlpID := fmt.Sprintf("b%03d_mlp", b)
		joinID := fmt.Sprintf("b%03d_join", b)

		var normDeps []string
		if prevJoin != "" {
			normDeps = []string{prevJoin}
		}
		nodes = append(nodes,
			CUDAGraphNodeProfile{NodeID: normID, Kernel: "rmsnorm", DurationUs: 2.0, Deps: normDeps, Stream: "main", Stage: stage},
			CUDAGraphNodeProfile{NodeID: attnID, Kernel: "k_flash_attention", DurationUs: 12.0, Deps: []string{normID}, Stream: "attn", Stage: stage},
			CUDAGraphNodeProfile{NodeID: mlpID, Kernel: "k_q4k_mmvq_gemv", DurationUs: 8.0, Deps: []string{normID}, Stream: "mlp", Stage: stage},
			CUDAGraphNodeProfile{NodeID: joinID, Kernel: "k_add", DurationUs: 1.0, Deps: []string{attnID, mlpID}, Stream: "main", Stage: stage},
		)
		prevJoin = joinID
	}

	report, err := AnalyzeCUDAGraphProfile(nodes)
	if err != nil {
		t.Fatalf("AnalyzeCUDAGraphProfile(1576) failed: %v", err)
	}
	if report.NodeCount != totalNodes {
		t.Fatalf("NodeCount = %d, want %d", report.NodeCount, totalNodes)
	}
	wantCrit := float64(blocks) * (2.0 + 12.0 + 1.0)
	wantWork := float64(blocks) * (2.0 + 12.0 + 8.0 + 1.0)
	if math.Abs(report.CriticalPathUs-wantCrit) > 1e-6 {
		t.Fatalf("CriticalPathUs = %g, want %g", report.CriticalPathUs, wantCrit)
	}
	if math.Abs(report.TotalWorkUs-wantWork) > 1e-6 {
		t.Fatalf("TotalWorkUs = %g, want %g", report.TotalWorkUs, wantWork)
	}
	if len(report.CriticalPath) != blocks*3 {
		t.Fatalf("len(CriticalPath) = %d, want %d", len(report.CriticalPath), blocks*3)
	}
	if report.OverlapRatio <= 1.0 {
		t.Fatalf("OverlapRatio = %g, want > 1.0", report.OverlapRatio)
	}

	var critSum, workSum float64
	for _, op := range report.OpBreakdown {
		critSum += op.CriticalPathUs
		workSum += op.TotalWorkUs
	}
	if math.Abs(critSum-wantCrit) > 1e-6 || math.Abs(workSum-wantWork) > 1e-6 {
		t.Fatalf("OpBreakdown sums = (%g, %g), want (%g, %g)", critSum, workSum, wantCrit, wantWork)
	}
}

// fak-test:runtime fast est=5ms lane=default
func TestCUDAGraphProfileFailClosedErrors(t *testing.T) {
	emptyReport, err := AnalyzeCUDAGraphProfile(nil)
	if err != nil || emptyReport.NodeCount != 0 || emptyReport.CriticalPathUs != 0 {
		t.Fatalf("empty graph = (%#v, %v), want empty report with nil error", emptyReport, err)
	}

	cases := []struct {
		name  string
		nodes []CUDAGraphNodeProfile
		want  error
	}{
		{
			name:  "empty_node_id",
			nodes: []CUDAGraphNodeProfile{{NodeID: "", Kernel: "rmsnorm", DurationUs: 1}},
			want:  ErrCUDAGraphProfileEmptyNodeID,
		},
		{
			name: "duplicate_node_id",
			nodes: []CUDAGraphNodeProfile{
				{NodeID: "a", Kernel: "rmsnorm", DurationUs: 1},
				{NodeID: "a", Kernel: "k_add", DurationUs: 2},
			},
			want: ErrCUDAGraphProfileDuplicateNode,
		},
		{
			name: "unknown_dependency",
			nodes: []CUDAGraphNodeProfile{
				{NodeID: "a", Kernel: "rmsnorm", DurationUs: 1, Deps: []string{"missing"}},
			},
			want: ErrCUDAGraphProfileUnknownDep,
		},
		{
			name: "negative_duration",
			nodes: []CUDAGraphNodeProfile{
				{NodeID: "a", Kernel: "rmsnorm", DurationUs: -0.5},
			},
			want: ErrCUDAGraphProfileNegativeDuration,
		},
		{
			name: "nan_duration",
			nodes: []CUDAGraphNodeProfile{
				{NodeID: "a", Kernel: "rmsnorm", DurationUs: math.NaN()},
			},
			want: ErrCUDAGraphProfileNegativeDuration,
		},
		{
			name: "inf_duration",
			nodes: []CUDAGraphNodeProfile{
				{NodeID: "a", Kernel: "rmsnorm", DurationUs: math.Inf(1)},
			},
			want: ErrCUDAGraphProfileNegativeDuration,
		},
		{
			name: "start_after_end",
			nodes: []CUDAGraphNodeProfile{
				{NodeID: "a", Kernel: "rmsnorm", StartUs: 10, EndUs: 5},
			},
			want: ErrCUDAGraphProfileNegativeDuration,
		},
		{
			name: "self_loop_cycle",
			nodes: []CUDAGraphNodeProfile{
				{NodeID: "a", Kernel: "rmsnorm", DurationUs: 1, Deps: []string{"a"}},
			},
			want: ErrCUDAGraphProfileCycle,
		},
		{
			name: "two_node_cycle",
			nodes: []CUDAGraphNodeProfile{
				{NodeID: "a", Kernel: "rmsnorm", DurationUs: 1, Deps: []string{"b"}},
				{NodeID: "b", Kernel: "k_add", DurationUs: 2, Deps: []string{"a"}},
			},
			want: ErrCUDAGraphProfileCycle,
		},
		{
			name: "three_node_cycle",
			nodes: []CUDAGraphNodeProfile{
				{NodeID: "a", Kernel: "rmsnorm", DurationUs: 1, Deps: []string{"c"}},
				{NodeID: "b", Kernel: "k_add", DurationUs: 2, Deps: []string{"a"}},
				{NodeID: "c", Kernel: "k_rope", DurationUs: 3, Deps: []string{"b"}},
			},
			want: ErrCUDAGraphProfileCycle,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got, err := AnalyzeCUDAGraphProfile(tc.nodes)
			if !errors.Is(err, tc.want) || got != nil {
				t.Fatalf("got (%#v, %v), want (nil, %v)", got, err, tc.want)
			}
		})
	}

	oversized := make([]CUDAGraphNodeProfile, MaxCUDAGraphProfileNodes+1)
	if got, err := AnalyzeCUDAGraphProfile(oversized); !errors.Is(err, ErrCUDAGraphProfileNodeCapExceeded) || got != nil {
		t.Fatalf("oversized graph = (%#v, %v), want ErrCUDAGraphProfileNodeCapExceeded", got, err)
	}
}

// fak-test:runtime fast est=5ms lane=default
func TestCUDAGraphProfileShimContract(t *testing.T) {
	raw, err := os.ReadFile("cuda/kernel_profile.cuh")
	if err != nil {
		t.Fatal(err)
	}
	src := string(raw)
	for _, want := range []string{
		`getenv("FAK_CUDA_GRAPH_TIMESTAMP_PROFILE")`,
		"static const size_t kGraphTsPairs = 4096;",
		"static const int kGraphTsSlotBit = 0x40000000;",
		"cudaEventRecordWithFlags(ev, stream, cudaEventRecordExternal)",
		"cudaEventRecord(ev, stream)",
		"if (g_capture_open)",
		"if (!g_ts_graph_on)",
		"++g_ts_untimed_compute;",
		"g_graph_ts_nodes.size() >= kGraphTsPairs",
		"cudaEventElapsedTime(&ms, g_graph_ts_events[2 * i], g_graph_ts_events[2 * i + 1])",
		`extern "C" int fcuda_graph_ts_enabled(void)`,
		`extern "C" void fcuda_graph_ts_reset(void)`,
		`extern "C" int fcuda_graph_ts_collect(void)`,
		`extern "C" int fcuda_graph_ts_snapshot(fak_cuda_graph_ts_node *out, int cap, uint64_t *replays_out, uint64_t *overflow_out)`,
		`extern "C" const char *fcuda_graph_ts_node_name(uint32_t node_index)`,
		"if (!g_ts_on) return -1;",
	} {
		if !strings.Contains(src, want) {
			t.Errorf("cuda/kernel_profile.cuh missing %q", want)
		}
	}
}
