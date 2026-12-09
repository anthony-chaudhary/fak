package compute

import (
	"errors"
	"fmt"
	"math"
	"reflect"
	"testing"
)

func TestCUDAGraphHazardSafeSequentialCompletion(t *testing.T) {
	spec := CUDAGraphSpec{
		Nodes: []CUDAGraphNode{
			{
				NodeID: "n0_write",
				Op:     "rmsnorm",
				Stream: "s0",
				Accesses: []CUDAGraphBufferAccess{
					{BufferID: 10, Offset: 0, Length: 256, Mode: CUDAGraphAccessWrite},
				},
			},
			{
				NodeID: "n1_read",
				Op:     "qkv_proj",
				Stream: "s0",
				Accesses: []CUDAGraphBufferAccess{
					{BufferID: 10, Offset: 0, Length: 256, Mode: CUDAGraphAccessRead},
				},
			},
			{
				NodeID: "n2_overwrite",
				Op:     "mlp_up",
				Stream: "s0",
				Accesses: []CUDAGraphBufferAccess{
					{BufferID: 10, Offset: 64, Length: 128, Mode: CUDAGraphAccessWrite},
				},
			},
			{
				NodeID: "n3_readwrite",
				Op:     "residual_add",
				Stream: "s0",
				Accesses: []CUDAGraphBufferAccess{
					{BufferID: 10, Offset: 0, Length: 256, Mode: CUDAGraphAccessReadWrite},
				},
			},
		},
		Edges: []CUDAGraphEdge{
			{From: "n0_write", To: "n1_read", Kind: CUDAGraphEdgeCompletion},
			{From: "n1_read", To: "n2_overwrite", Kind: CUDAGraphEdgeStreamOrder},
			{From: "n2_overwrite", To: "n3_readwrite", Kind: CUDAGraphEdgeCompletion},
		},
	}

	report, err := VerifyCUDAGraphHazards(spec)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if !report.Safe || len(report.Hazards) != 0 {
		t.Fatalf("expected safe report, got safe=%v hazards=%+v", report.Safe, report.Hazards)
	}
}

func TestCUDAGraphHazardConcurrentRAWWarWawAndDisjoint(t *testing.T) {
	t.Run("raw_hazard", func(t *testing.T) {
		spec := CUDAGraphSpec{
			Nodes: []CUDAGraphNode{
				{
					NodeID: "writer",
					Accesses: []CUDAGraphBufferAccess{
						{BufferID: 1, Offset: 0, Length: 128, Mode: CUDAGraphAccessWrite},
					},
				},
				{
					NodeID: "reader",
					Accesses: []CUDAGraphBufferAccess{
						{BufferID: 1, Offset: 64, Length: 128, Mode: CUDAGraphAccessRead},
					},
				},
			},
		}
		report, err := VerifyCUDAGraphHazards(spec)
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if report.Safe || len(report.Hazards) != 1 || report.Hazards[0].Kind != CUDAGraphHazardRAW {
			t.Fatalf("got safe=%v hazards=%+v, want 1 RAW hazard", report.Safe, report.Hazards)
		}
	})

	t.Run("war_hazard", func(t *testing.T) {
		spec := CUDAGraphSpec{
			Nodes: []CUDAGraphNode{
				{
					NodeID: "reader",
					Accesses: []CUDAGraphBufferAccess{
						{BufferID: 2, Offset: 0, Length: 64, Mode: CUDAGraphAccessRead},
					},
				},
				{
					NodeID: "writer",
					Accesses: []CUDAGraphBufferAccess{
						{BufferID: 2, Offset: 32, Length: 64, Mode: CUDAGraphAccessWrite},
					},
				},
			},
		}
		report, err := VerifyCUDAGraphHazards(spec)
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if report.Safe || len(report.Hazards) != 1 || report.Hazards[0].Kind != CUDAGraphHazardWAR {
			t.Fatalf("got safe=%v hazards=%+v, want 1 WAR hazard", report.Safe, report.Hazards)
		}
	})

	t.Run("waw_hazard_and_base_addr_overlap", func(t *testing.T) {
		spec := CUDAGraphSpec{
			Nodes: []CUDAGraphNode{
				{
					NodeID: "w0",
					Accesses: []CUDAGraphBufferAccess{
						{BaseAddr: 0x10000, Offset: 0, Length: 128, Mode: CUDAGraphAccessWrite},
					},
				},
				{
					NodeID: "w1",
					Accesses: []CUDAGraphBufferAccess{
						{BaseAddr: 0x10040, Offset: 0, Length: 128, Mode: CUDAGraphAccessWrite},
					},
				},
			},
		}
		report, err := VerifyCUDAGraphHazards(spec)
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if report.Safe || len(report.Hazards) != 1 || report.Hazards[0].Kind != CUDAGraphHazardWAW {
			t.Fatalf("got safe=%v hazards=%+v, want 1 WAW hazard", report.Safe, report.Hazards)
		}
	})

	t.Run("disjoint_ranges_and_rar_are_safe", func(t *testing.T) {
		spec := CUDAGraphSpec{
			Nodes: []CUDAGraphNode{
				{
					NodeID: "n0",
					Accesses: []CUDAGraphBufferAccess{
						{BufferID: 5, Offset: 0, Length: 64, Mode: CUDAGraphAccessWrite},
						{BufferID: 6, Offset: 0, Length: 128, Mode: CUDAGraphAccessRead},
					},
				},
				{
					NodeID: "n1",
					Accesses: []CUDAGraphBufferAccess{
						{BufferID: 5, Offset: 64, Length: 64, Mode: CUDAGraphAccessWrite},
						{BufferID: 6, Offset: 0, Length: 128, Mode: CUDAGraphAccessRead},
					},
				},
			},
		}
		report, err := VerifyCUDAGraphHazards(spec)
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if !report.Safe || len(report.Hazards) != 0 {
			t.Fatalf("expected safe report, got safe=%v hazards=%+v", report.Safe, report.Hazards)
		}
	})
}

func TestCUDAGraphHazardPDLEdges(t *testing.T) {
	t.Run("pdl_non_overlapping_is_safe", func(t *testing.T) {
		spec := CUDAGraphSpec{
			Nodes: []CUDAGraphNode{
				{
					NodeID: "primary",
					Accesses: []CUDAGraphBufferAccess{
						{BufferID: 20, Offset: 0, Length: 128, Mode: CUDAGraphAccessWrite},
					},
				},
				{
					NodeID: "secondary",
					Accesses: []CUDAGraphBufferAccess{
						{BufferID: 20, Offset: 128, Length: 128, Mode: CUDAGraphAccessWrite},
					},
				},
			},
			Edges: []CUDAGraphEdge{
				{From: "primary", To: "secondary", Kind: CUDAGraphEdgePDL},
			},
		}
		report, err := VerifyCUDAGraphHazards(spec)
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if !report.Safe || len(report.Hazards) != 0 {
			t.Fatalf("expected safe non-overlapping PDL launch, got %+v", report)
		}
	})

	t.Run("pdl_overlapping_war_and_waw_flagged", func(t *testing.T) {
		for _, tc := range []struct {
			name string
			m0   CUDAGraphAccessMode
			m1   CUDAGraphAccessMode
		}{
			{"war", CUDAGraphAccessRead, CUDAGraphAccessWrite},
			{"waw", CUDAGraphAccessWrite, CUDAGraphAccessWrite},
			{"raw_without_pdl_safe", CUDAGraphAccessWrite, CUDAGraphAccessRead},
		} {
			t.Run(tc.name, func(t *testing.T) {
				spec := CUDAGraphSpec{
					Nodes: []CUDAGraphNode{
						{
							NodeID: "primary",
							Accesses: []CUDAGraphBufferAccess{
								{BufferID: 21, Offset: 0, Length: 256, Mode: tc.m0},
							},
						},
						{
							NodeID: "secondary",
							Accesses: []CUDAGraphBufferAccess{
								{BufferID: 21, Offset: 128, Length: 256, Mode: tc.m1},
							},
						},
					},
					Edges: []CUDAGraphEdge{
						{From: "primary", To: "secondary", Kind: CUDAGraphEdgePDL},
					},
				}
				report, err := VerifyCUDAGraphHazards(spec)
				if err != nil {
					t.Fatalf("unexpected error: %v", err)
				}
				if report.Safe || len(report.Hazards) != 1 || report.Hazards[0].Kind != CUDAGraphHazardPDL {
					t.Fatalf("got safe=%v hazards=%+v, want 1 PDL hazard", report.Safe, report.Hazards)
				}
			})
		}
	})

	t.Run("pdl_with_parallel_completion_edge_is_safe", func(t *testing.T) {
		spec := CUDAGraphSpec{
			Nodes: []CUDAGraphNode{
				{
					NodeID: "primary",
					Accesses: []CUDAGraphBufferAccess{
						{BufferID: 22, Offset: 0, Length: 128, Mode: CUDAGraphAccessRead},
					},
				},
				{
					NodeID: "secondary",
					Accesses: []CUDAGraphBufferAccess{
						{BufferID: 22, Offset: 0, Length: 128, Mode: CUDAGraphAccessWrite},
					},
				},
			},
			Edges: []CUDAGraphEdge{
				{From: "primary", To: "secondary", Kind: CUDAGraphEdgePDL},
				{From: "primary", To: "secondary", Kind: CUDAGraphEdgeCompletion},
			},
		}
		report, err := VerifyCUDAGraphHazards(spec)
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if !report.Safe || len(report.Hazards) != 0 {
			t.Fatalf("expected safe report with completion edge, got %+v", report)
		}
	})
}

func TestCUDAGraphHazardArenaBufferReuse(t *testing.T) {
	baseNodes := func() []CUDAGraphNode {
		return []CUDAGraphNode{
			{
				NodeID: "write_a",
				Accesses: []CUDAGraphBufferAccess{
					{ArenaID: 99, ArenaSlot: 1, TensorID: "tensor_a", Offset: 0, Length: 1024, Mode: CUDAGraphAccessWrite},
				},
			},
			{
				NodeID: "read_a",
				Accesses: []CUDAGraphBufferAccess{
					{ArenaID: 99, ArenaSlot: 1, TensorID: "tensor_a", Offset: 0, Length: 1024, Mode: CUDAGraphAccessRead},
				},
			},
			{
				NodeID: "write_b_alias",
				Accesses: []CUDAGraphBufferAccess{
					{ArenaID: 99, ArenaSlot: 2, TensorID: "tensor_b", Offset: 512, Length: 1024, Mode: CUDAGraphAccessWrite},
				},
			},
		}
	}

	t.Run("safe_with_transitive_completion", func(t *testing.T) {
		spec := CUDAGraphSpec{
			Nodes: baseNodes(),
			Edges: []CUDAGraphEdge{
				{From: "write_a", To: "read_a", Kind: CUDAGraphEdgeCompletion},
				{From: "read_a", To: "write_b_alias", Kind: CUDAGraphEdgeCompletion},
			},
		}
		report, err := VerifyCUDAGraphHazards(spec)
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if !report.Safe || len(report.Hazards) != 0 {
			t.Fatalf("expected safe arena reuse, got %+v", report)
		}
	})

	t.Run("rejected_when_unordered", func(t *testing.T) {
		spec := CUDAGraphSpec{
			Nodes: baseNodes(),
			Edges: []CUDAGraphEdge{
				{From: "write_a", To: "read_a", Kind: CUDAGraphEdgeCompletion},
			},
		}
		report, err := VerifyCUDAGraphHazards(spec)
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if report.Safe || len(report.Hazards) == 0 {
			t.Fatalf("expected arena reuse hazard, got %+v", report)
		}
		for _, h := range report.Hazards {
			if h.Kind != CUDAGraphHazardArenaReuse {
				t.Fatalf("got hazard kind %q, want %q", h.Kind, CUDAGraphHazardArenaReuse)
			}
		}
	})

	t.Run("rejected_when_only_pdl_ordered", func(t *testing.T) {
		spec := CUDAGraphSpec{
			Nodes: baseNodes(),
			Edges: []CUDAGraphEdge{
				{From: "write_a", To: "read_a", Kind: CUDAGraphEdgeCompletion},
				{From: "read_a", To: "write_b_alias", Kind: CUDAGraphEdgePDL},
			},
		}
		report, err := VerifyCUDAGraphHazards(spec)
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if report.Safe || len(report.Hazards) != 2 {
			t.Fatalf("expected 2 arena reuse hazards (write_a and read_a vs write_b_alias), got %+v", report)
		}
		for _, h := range report.Hazards {
			if h.Kind != CUDAGraphHazardArenaReuse {
				t.Fatalf("got hazard kind %q, want %q", h.Kind, CUDAGraphHazardArenaReuse)
			}
		}
	})
}

func TestCUDAGraphHazardFailClosedValidation(t *testing.T) {
	cases := []struct {
		name    string
		spec    CUDAGraphSpec
		wantErr error
	}{
		{
			name: "empty_node_id",
			spec: CUDAGraphSpec{
				Nodes: []CUDAGraphNode{{NodeID: ""}},
			},
			wantErr: ErrCUDAGraphEmptyNodeID,
		},
		{
			name: "duplicate_node_id",
			spec: CUDAGraphSpec{
				Nodes: []CUDAGraphNode{{NodeID: "dup"}, {NodeID: "dup"}},
			},
			wantErr: ErrCUDAGraphDuplicateNode,
		},
		{
			name: "undeclared_access",
			spec: CUDAGraphSpec{
				Nodes: []CUDAGraphNode{{NodeID: "n0", UndeclaredAccess: true}},
			},
			wantErr: ErrCUDAGraphUndeclaredAccess,
		},
		{
			name: "dynamic_access",
			spec: CUDAGraphSpec{
				Nodes: []CUDAGraphNode{{NodeID: "n0", DynamicAccess: true}},
			},
			wantErr: ErrCUDAGraphUndeclaredAccess,
		},
		{
			name: "unknown_edge_from",
			spec: CUDAGraphSpec{
				Nodes: []CUDAGraphNode{{NodeID: "a"}},
				Edges: []CUDAGraphEdge{{From: "missing", To: "a", Kind: CUDAGraphEdgeCompletion}},
			},
			wantErr: ErrCUDAGraphUnknownEdgeNode,
		},
		{
			name: "unknown_edge_to",
			spec: CUDAGraphSpec{
				Nodes: []CUDAGraphNode{{NodeID: "a"}},
				Edges: []CUDAGraphEdge{{From: "a", To: "missing", Kind: CUDAGraphEdgeCompletion}},
			},
			wantErr: ErrCUDAGraphUnknownEdgeNode,
		},
		{
			name: "invalid_edge_kind",
			spec: CUDAGraphSpec{
				Nodes: []CUDAGraphNode{{NodeID: "a"}, {NodeID: "b"}},
				Edges: []CUDAGraphEdge{{From: "a", To: "b", Kind: CUDAGraphEdgeKind("bogus")}},
			},
			wantErr: ErrCUDAGraphInvalidEdgeKind,
		},
		{
			name: "self_loop_cycle",
			spec: CUDAGraphSpec{
				Nodes: []CUDAGraphNode{{NodeID: "a"}},
				Edges: []CUDAGraphEdge{{From: "a", To: "a", Kind: CUDAGraphEdgeCompletion}},
			},
			wantErr: ErrCUDAGraphCycle,
		},
		{
			name: "multi_node_cycle",
			spec: CUDAGraphSpec{
				Nodes: []CUDAGraphNode{{NodeID: "a"}, {NodeID: "b"}, {NodeID: "c"}},
				Edges: []CUDAGraphEdge{
					{From: "a", To: "b", Kind: CUDAGraphEdgeCompletion},
					{From: "b", To: "c", Kind: CUDAGraphEdgeCompletion},
					{From: "c", To: "a", Kind: CUDAGraphEdgeCompletion},
				},
			},
			wantErr: ErrCUDAGraphCycle,
		},
		{
			name: "negative_offset",
			spec: CUDAGraphSpec{
				Nodes: []CUDAGraphNode{{
					NodeID:   "a",
					Accesses: []CUDAGraphBufferAccess{{BufferID: 1, Offset: -1, Length: 16, Mode: CUDAGraphAccessRead}},
				}},
			},
			wantErr: ErrCUDAGraphInvalidRange,
		},
		{
			name: "zero_length",
			spec: CUDAGraphSpec{
				Nodes: []CUDAGraphNode{{
					NodeID:   "a",
					Accesses: []CUDAGraphBufferAccess{{BufferID: 1, Offset: 0, Length: 0, Mode: CUDAGraphAccessRead}},
				}},
			},
			wantErr: ErrCUDAGraphInvalidRange,
		},
		{
			name: "int64_range_overflow",
			spec: CUDAGraphSpec{
				Nodes: []CUDAGraphNode{{
					NodeID:   "a",
					Accesses: []CUDAGraphBufferAccess{{BufferID: 1, Offset: math.MaxInt64 - 8, Length: 16, Mode: CUDAGraphAccessWrite}},
				}},
			},
			wantErr: ErrCUDAGraphInvalidRange,
		},
		{
			name: "base_addr_uint64_overflow",
			spec: CUDAGraphSpec{
				Nodes: []CUDAGraphNode{{
					NodeID:   "a",
					Accesses: []CUDAGraphBufferAccess{{BaseAddr: math.MaxUint64 - 8, Offset: 4, Length: 16, Mode: CUDAGraphAccessWrite}},
				}},
			},
			wantErr: ErrCUDAGraphInvalidRange,
		},
		{
			name: "missing_resource_identity",
			spec: CUDAGraphSpec{
				Nodes: []CUDAGraphNode{{
					NodeID:   "a",
					Accesses: []CUDAGraphBufferAccess{{Offset: 0, Length: 16, Mode: CUDAGraphAccessRead}},
				}},
			},
			wantErr: ErrCUDAGraphInvalidAccess,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			report, err := VerifyCUDAGraphHazards(tc.spec)
			if !errors.Is(err, tc.wantErr) {
				t.Fatalf("err=%v, want %v", err, tc.wantErr)
			}
			if report.Safe {
				t.Fatalf("report must fail closed (Safe=false) on %v", err)
			}
			if !errors.Is(report.Err, tc.wantErr) {
				t.Fatalf("report.Err=%v, want %v", report.Err, tc.wantErr)
			}
		})
	}
}

func TestCUDAGraphHazardBudgetExhaustion(t *testing.T) {
	nodes := make([]CUDAGraphNode, 300)
	for i := range nodes {
		nodes[i] = CUDAGraphNode{
			NodeID: fmt.Sprintf("n%03d", i),
			Accesses: []CUDAGraphBufferAccess{
				{BufferID: uint64(i + 1), Offset: 0, Length: 64, Mode: CUDAGraphAccessWrite},
			},
		}
	}
	report, err := VerifyCUDAGraphHazards(CUDAGraphSpec{Nodes: nodes})
	if !errors.Is(err, ErrCUDAGraphBudgetExceeded) {
		t.Fatalf("err=%v, want %v", err, ErrCUDAGraphBudgetExceeded)
	}
	if report.Safe || !report.BudgetExhausted {
		t.Fatalf("expected Safe=false BudgetExhausted=true, got %+v", report)
	}
}

func TestCUDAGraphHazardDeterministicReport(t *testing.T) {
	spec := CUDAGraphSpec{
		Nodes: []CUDAGraphNode{
			{
				NodeID: "a",
				Accesses: []CUDAGraphBufferAccess{
					{BufferID: 100, Offset: 0, Length: 128, Mode: CUDAGraphAccessWrite},
				},
			},
			{
				NodeID: "b",
				Accesses: []CUDAGraphBufferAccess{
					{BufferID: 100, Offset: 64, Length: 128, Mode: CUDAGraphAccessRead},
				},
			},
			{
				NodeID: "c",
				Accesses: []CUDAGraphBufferAccess{
					{ArenaID: 7, ArenaSlot: 1, TensorID: "t1", Offset: 0, Length: 64, Mode: CUDAGraphAccessWrite},
				},
			},
			{
				NodeID: "d",
				Accesses: []CUDAGraphBufferAccess{
					{ArenaID: 7, ArenaSlot: 2, TensorID: "t2", Offset: 32, Length: 64, Mode: CUDAGraphAccessWrite},
				},
			},
		},
		Edges: []CUDAGraphEdge{
			{From: "c", To: "d", Kind: CUDAGraphEdgePDL},
		},
	}

	first, err1 := VerifyCUDAGraphHazards(spec)
	second, err2 := VerifyCUDAGraphHazards(spec)
	if err1 != nil || err2 != nil {
		t.Fatalf("unexpected errors: %v / %v", err1, err2)
	}
	if !reflect.DeepEqual(first, second) {
		t.Fatalf("reports not deterministic:\n%+v\n%+v", first, second)
	}
}
