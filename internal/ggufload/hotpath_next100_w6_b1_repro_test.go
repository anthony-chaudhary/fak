package ggufload

import (
	"bytes"
	"math"
	"os"
	"path/filepath"
	"testing"
	"unsafe"

	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/model"
)

func TestHotPathNext100Bug54_UnpackHostVecsBounds(t *testing.T) {
	validArena := make([]byte, 8)
	cases := []struct {
		name  string
		hp    model.Inkling2LoopHParams
		arena []byte
		vecs  []Inkling2SlabHostVec
	}{
		{
			name: "empty_arena_oob_offset",
			hp:   model.Inkling2LoopHParams{Layers: 1},
			vecs: []Inkling2SlabHostVec{{Role: "tok_norm", Layer: -1, Offset: 100, Len: 10}},
		},
		{
			name:  "offset_len_int_overflow",
			hp:    model.Inkling2LoopHParams{Layers: 1},
			arena: validArena,
			vecs:  []Inkling2SlabHostVec{{Role: "tok_norm", Layer: -1, Offset: math.MaxInt, Len: 2}},
		},
		{
			name:  "negative_offset",
			hp:    model.Inkling2LoopHParams{Layers: 1},
			arena: validArena,
			vecs:  []Inkling2SlabHostVec{{Role: "tok_norm", Layer: -1, Offset: -1, Len: 1}},
		},
		{
			name:  "negative_len",
			hp:    model.Inkling2LoopHParams{Layers: 1},
			arena: validArena,
			vecs:  []Inkling2SlabHostVec{{Role: "tok_norm", Layer: -1, Offset: 0, Len: -1}},
		},
		{
			name:  "layer_negative",
			hp:    model.Inkling2LoopHParams{Layers: 1},
			arena: validArena,
			vecs:  []Inkling2SlabHostVec{{Role: "attn_norm", Layer: -1, Offset: 0, Len: 2}},
		},
		{
			name:  "layer_oob",
			hp:    model.Inkling2LoopHParams{Layers: 1},
			arena: validArena,
			vecs:  []Inkling2SlabHostVec{{Role: "attn_norm", Layer: 1, Offset: 0, Len: 2}},
		},
		{
			name:  "attn_res_subidx_negative",
			hp:    model.Inkling2LoopHParams{Layers: 1},
			arena: validArena,
			vecs:  []Inkling2SlabHostVec{{Role: "attn_res_query", Layer: 0, SubIdx: -1, Offset: 0, Len: 2}},
		},
		{
			name:  "attn_res_subidx_overflow",
			hp:    model.Inkling2LoopHParams{Layers: 1},
			arena: validArena,
			vecs:  []Inkling2SlabHostVec{{Role: "attn_res_query", Layer: 0, SubIdx: math.MaxInt, Offset: 0, Len: 2}},
		},
		{
			name:  "ctrl_layer_oob",
			hp:    model.Inkling2LoopHParams{Layers: 1, CoreStart: 0, CoreEnd: 1},
			arena: validArena,
			vecs:  []Inkling2SlabHostVec{{Role: "ctrl_msg_query", Layer: 1, SubIdx: 0, Offset: 0, Len: 2}},
		},
		{
			name:  "ctrl_subidx_negative",
			hp:    model.Inkling2LoopHParams{Layers: 1, CoreStart: 0, CoreEnd: 1},
			arena: validArena,
			vecs:  []Inkling2SlabHostVec{{Role: "ctrl_msg_query", Layer: 0, SubIdx: -1, Offset: 0, Len: 2}},
		},
		{
			name:  "ctrl_subidx_oob",
			hp:    model.Inkling2LoopHParams{Layers: 1, CoreStart: 0, CoreEnd: 1},
			arena: validArena,
			vecs:  []Inkling2SlabHostVec{{Role: "ctrl_msg_query", Layer: 0, SubIdx: 4, Offset: 0, Len: 2}},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			be := newFakeVMMSlabBackend(16<<20, 16<<20)
			manifest := &Inkling2SlabManifest{
				Version:           Inkling2SlabLayoutVersion,
				Arch:              "inkling2_loop",
				HP:                tc.hp,
				SlabBytes:         4096,
				Float32ArenaBytes: tc.arena,
				HostVecs:          tc.vecs,
			}
			m, err := AttachInkling2LoopDeviceFromVMMSlab(be, 42, "", manifest)
			if err == nil {
				_ = m.Close()
				t.Fatalf("expected error for malformed HostVecs %+v", tc.vecs)
			}
			if be.importCalls != 1 || be.releaseCalls != 1 {
				t.Fatalf("expected 1 import and 1 release on error, got import=%d release=%d", be.importCalls, be.releaseCalls)
			}
		})
	}
}

type bug55FailingRowViewBackend struct {
	*fakeVMMSlabBackend
}

func (b *bug55FailingRowViewBackend) NewSlabTensor(ptr unsafe.Pointer, n int, scales unsafe.Pointer, scaleN int, shape []int, dt compute.Dtype, lo compute.Layout, q *compute.QuantSpec) compute.Tensor {
	return compute.Tensor{Dtype: dt, Layout: lo, Shape: shape}
}

func TestHotPathNext100Bug55_BindSlabEntriesRowViewLeak(t *testing.T) {
	be := &bug55FailingRowViewBackend{fakeVMMSlabBackend: newFakeVMMSlabBackend(16<<20, 16<<20)}
	manifest := &Inkling2SlabManifest{
		Version:   Inkling2SlabLayoutVersion,
		Arch:      "inkling2_loop",
		HP:        model.Inkling2LoopHParams{Layers: 1, Experts: 2, ExpertsUsed: 1},
		SlabBytes: 4096,
		DeviceEntries: []Inkling2SlabDeviceEntry{
			{
				IsExpert: true,
				Role:     "gate_up",
				Layer:    0,
				Typ:      TensorQ3_K,
				Dtype:    compute.Q3_K,
				Layout:   compute.RowMajor,
				Rows:     1,
				Cols:     256,
				PadK:     256,
				Experts:  2,
				Offset:   0,
				Bytes:    220,
			},
		},
	}
	m, err := AttachInkling2LoopDeviceFromVMMSlab(be, 42, "", manifest)
	if err == nil {
		_ = m.Close()
		t.Fatal("expected RowView error from bindInkling2SlabEntries")
	}
	if be.importCalls != 1 {
		t.Fatalf("importCalls = %d, want 1", be.importCalls)
	}
	if be.releaseCalls != 1 {
		t.Fatalf("releaseCalls = %d, want 1 (VMM slab leaked)", be.releaseCalls)
	}
}

func buildBug56V41EngramGGUF(t *testing.T, rows uint64) string {
	t.Helper()
	const align = 32
	arch := v41TestEngramArch
	p := arch + "."
	kvPairs := [][2]any{}
	addU64 := func(k string, v uint64) { kvPairs = append(kvPairs, [2]any{k, v}) }
	addU32 := func(k string, v uint32) { kvPairs = append(kvPairs, [2]any{k, v}) }
	addF32 := func(k string, v float32) { kvPairs = append(kvPairs, [2]any{k, v}) }
	addStr := func(k, v string) { kvPairs = append(kvPairs, [2]any{k, v}) }
	addU32Arr := func(k string, v []uint32) { kvPairs = append(kvPairs, [2]any{k, v}) }
	addU64Arr := func(k string, v []uint64) { kvPairs = append(kvPairs, [2]any{k, v}) }
	addI32Arr := func(k string, v []int32) { kvPairs = append(kvPairs, [2]any{k, v}) }

	addU32("general.alignment", align)
	addStr("general.architecture", arch)
	addU64(p+"embedding_length", 5120)
	addU64(p+"block_count", 40)
	addU64(p+"attention.head_count", 128)
	addU64(p+"attention.head_count_kv", 128)
	addU64(p+"feed_forward_length", 18432)
	addF32(p+"attention.layer_norm_rms_epsilon", 1e-6)
	addU64(p+"expert_count", 384)
	addU64(p+"expert_used_count", 6)
	addU64(p+"expert_feed_forward_length", 2304)
	addU64(p+"expert_shared_count", 1)
	addU64(p+"expert_shared_feed_forward_length", 2304)
	addU64(p+"attention.q_lora_rank", 1280)
	addU64(p+"attention.kv_lora_rank", 512)
	addU64(p+"attention.key_length_mla", 512)
	addU64(p+"attention.value_length_mla", 512)
	addU64(p+"attention.qk_nope_head_dim", 448)
	addU64(p+"attention.qk_rope_head_dim", 64)
	addU64(p+"attention.indexer.head_count", 32)
	addU64(p+"attention.indexer.key_length", 128)
	addU64(p+"attention.indexer.top_k", 512)
	addU64(p+"attention.output_group_count", 8)
	addU64(p+"attention.output_lora_rank", 1024)
	addI32Arr(p+"attention.compress_ratios", []int32{1, 2, 4})
	addU64(p+"hyper_connection.count", 4)
	addU64(p+"hyper_connection.sinkhorn_iterations", 20)
	addF32(p+"hyper_connection.epsilon", 1e-6)

	layerIDs := []uint32{0}
	multipliers := []uint64{1, 2, 3, 4}
	primes := make([]uint32, 24)
	for i := range primes {
		primes[i] = uint32(17 + i)
	}
	addStr(p+"engram.encoding", v41TestEncode)
	addU32Arr(p+"engram.layer_ids", layerIDs)
	addU64Arr(p+"engram.rows", []uint64{rows})
	addU32(p+"engram.compressed_vocab_size", 262144)
	addU32(p+"engram.pad_id", 0)
	addU32Arr(p+"engram.token_map", []uint32{0, 1, 2, 3})
	addU32Arr(p+"engram.primes", primes)
	addU64Arr(p+"engram.multipliers", multipliers)

	var infos bytes.Buffer
	writeTensorInfoForTest(&infos, "blk.0.engram_embd.weight", []uint64{v41EngramRowBytes, rows}, v41TensorRawI8(), 0)

	var b bytes.Buffer
	writeMinimalHeader(&b, 1, uint64(len(kvPairs)))
	for _, kv := range kvPairs {
		switch v := kv[1].(type) {
		case uint64:
			writeKVUint64(&b, kv[0].(string), v)
		case uint32:
			writeKVUint32(&b, kv[0].(string), v)
		case float32:
			writeKVFloat32(&b, kv[0].(string), v)
		case string:
			writeKVString(&b, kv[0].(string), v)
		case []uint32:
			v41WriteKVUint32Array(&b, kv[0].(string), v)
		case []uint64:
			v41WriteKVUint64Array(&b, kv[0].(string), v)
		case []int32:
			writeKVIntArrayForTest(&b, kv[0].(string), v)
		}
	}
	b.Write(infos.Bytes())
	padToAlignment(&b, align)
	b.Write(v41TestRow(0xA1))
	padToAlignment(&b, align)

	path := filepath.Join(t.TempDir(), "v41_overflow.gguf")
	if err := os.WriteFile(path, b.Bytes(), 0o600); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestHotPathNext100Bug56_V41EngramExtentOverflow(t *testing.T) {
	cases := []struct {
		name string
		rows uint64
	}{
		{
			name: "wrap_past_maxuint64_positive",
			rows: math.MaxUint64/v41EngramRowBytes + 1,
		},
		{
			name: "wrap_past_maxint64_negative",
			rows: math.MaxInt64/v41EngramRowBytes + 1000,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			path := buildBug56V41EngramGGUF(t, tc.rows)
			ws, err := OpenWeights(path)
			if err != nil {
				t.Fatalf("OpenWeights: %v", err)
			}
			defer ws.Close()
			if _, err := V41EngramGGUFOpen(ws, 0); err == nil {
				t.Fatalf("V41EngramGGUFOpen succeeded for overflowing rows=%d on 1-row GGUF", tc.rows)
			}
		})
	}
}
