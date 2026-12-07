package ggufload

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"math"
	"os"
	"path/filepath"
	"sync/atomic"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/newmodel"
)

type countingSliceReaderAt struct {
	data  []byte
	reads atomic.Int64
	bytes atomic.Int64
}

func (r *countingSliceReaderAt) ReadAt(p []byte, off int64) (int, error) {
	r.reads.Add(1)
	n, err := bytes.NewReader(r.data).ReadAt(p, off)
	r.bytes.Add(int64(n))
	return n, err
}

func makeSyntheticMXFP8Row264() []byte {
	// Unsloth MXFP8 row for width 256: eight [1-byte E8M0 scale + 32 E4M3 codes] blocks = 264 bytes.
	const blocks = 8
	const blockBytes = 33
	row := make([]byte, blocks*blockBytes)
	for b := 0; b < blocks; b++ {
		base := b * blockBytes
		row[base] = 127 // E8M0 scale 2^0 = 1.0
		for j := 1; j < blockBytes; j++ {
			row[base+j] = byte(0x38 ^ ((b*7 + j) & 0x1f))
		}
	}
	return row
}

func assertType43DialectRefusal(t *testing.T, err error, wantTensor string) {
	t.Helper()
	if err == nil {
		t.Fatalf("expected Type43DialectError for %s, got nil", wantTensor)
	}
	if !errors.Is(err, ErrAmbiguousType43Dialect) {
		t.Fatalf("err = %v; want errors.Is(ErrAmbiguousType43Dialect)", err)
	}
	var dialectErr *Type43DialectError
	if !errors.As(err, &dialectErr) {
		t.Fatalf("err = %v; want errors.As(*Type43DialectError)", err)
	}
	if wantTensor != "" && dialectErr.Tensor != wantTensor {
		t.Fatalf("Type43DialectError.Tensor = %q, want %q (err=%v)", dialectErr.Tensor, wantTensor, err)
	}
}

func syntheticDeepSeek41Type43File(tensorName string) *File {
	u32 := func(v uint32) Value { return Value{Type: TypeUint32, Value: v} }
	return &File{
		Version: Version,
		Metadata: map[string]Value{
			"general.architecture":                        {Type: TypeString, Value: "deepseek41"},
			"deepseek41.block_count":                      u32(2),
			"deepseek41.embedding_length":                 u32(256),
			"deepseek41.expert_feed_forward_length":       u32(512),
			"deepseek41.expert_count":                     u32(4),
			"deepseek41.expert_used_count":                u32(2),
			"deepseek41.attention.head_count":             u32(4),
			"deepseek41.attention.head_count_kv":          u32(1),
			"deepseek41.attention.key_length":             u32(64),
			"deepseek41.attention.value_length":           u32(64),
			"deepseek41.attention.layer_norm_rms_epsilon": {Type: TypeFloat32, Value: float32(1e-6)},
		},
		Tensors: []TensorInfo{
			{
				Name:       tensorName,
				Dims:       []uint64{256, 1},
				Type:       TensorQ1_0,
				Offset:     0,
				FileOffset: 64,
			},
		},
		Alignment:        32,
		TensorDataOffset: 64,
	}
}

// fak-test:justify why=regression when=changed:internal/ggufload/**
// fak-test:runtime fast est=10ms
func TestType43DeepSeek41MXFP8RefusesBeforeSizingAndRead(t *testing.T) {
	mxfp8Row := makeSyntheticMXFP8Row264()
	if len(mxfp8Row) != 264 { //boundarylint:ignore CHANGE_DETECTOR_TEST type-43 row byte width is the on-disk format layout
		t.Fatalf("synthetic MXFP8 row len = %d, want 264", len(mxfp8Row))
	}

	var buf bytes.Buffer
	writeMinimalHeader(&buf, 1, 2)
	writeKVString(&buf, "general.architecture", "deepseek41")
	writeKVUint32(&buf, "general.alignment", 32)
	writeTensorInfoForTest(&buf, "per_layer_token_embd.weight", []uint64{256, 1}, TensorQ1_0, 0)
	padToAlignment(&buf, 32)
	buf.Write(mxfp8Row)
	rawFile := buf.Bytes()

	// Header entry points refuse before returning *File.
	_, err := Read(bytes.NewReader(rawFile))
	assertType43DialectRefusal(t, err, "per_layer_token_embd.weight")

	_, err = ReadSize(bytes.NewReader(rawFile), int64(len(rawFile)))
	assertType43DialectRefusal(t, err, "per_layer_token_embd.weight")

	dir := t.TempDir()
	// Spoofed Bonsai filename must never bypass metadata provenance check.
	path := filepath.Join(dir, "bonsai-27b-1bit.gguf")
	if err := os.WriteFile(path, rawFile, 0o644); err != nil {
		t.Fatalf("write fixture: %v", err)
	}
	_, err = Open(path)
	assertType43DialectRefusal(t, err, "per_layer_token_embd.weight")

	_, err = OpenHeaders(path)
	assertType43DialectRefusal(t, err, "per_layer_token_embd.weight")

	_, err = OpenWeights(path)
	assertType43DialectRefusal(t, err, "per_layer_token_embd.weight")

	_, err = OpenWeightsMapped(path)
	assertType43DialectRefusal(t, err, "per_layer_token_embd.weight")

	// Authenticated open refuses and closes shard readers cleanly.
	fileSum := sha256.Sum256(rawFile)
	shards := []ShardIdentity{{
		Path:          filepath.Clean(path),
		Size:          int64(len(rawFile)),
		RawFileSHA256: hex.EncodeToString(fileSum[:]),
	}}
	manifestBytes, err := json.Marshal(shards)
	if err != nil {
		t.Fatalf("marshal shard manifest: %v", err)
	}
	manifestSum := sha256.Sum256(manifestBytes)
	_, err = OpenWeightsAuthenticated(context.Background(), shards, hex.EncodeToString(manifestSum[:]))
	assertType43DialectRefusal(t, err, "per_layer_token_embd.weight")

	// Planner, constructor, and raw-reader entry points on an in-memory File must
	// refuse with zero ReaderAt calls, zero 36-byte Q1_0 sizing, and untouched arena.
	backing := make([]byte, 64+len(mxfp8Row))
	copy(backing[64:], mxfp8Row)
	reader := &countingSliceReaderAt{data: backing}
	memFile := syntheticDeepSeek41Type43File("per_layer_token_embd.weight")

	_, err = memFile.Config()
	assertType43DialectRefusal(t, err, "per_layer_token_embd.weight")

	preflight := BuildManifestPreflight(ManifestPreflightInput{File: memFile})
	if preflight.Verdict != ManifestPreflightRefused {
		t.Fatalf("BuildManifestPreflight verdict = %q, want %q", preflight.Verdict, ManifestPreflightRefused)
	}
	if preflight.DTypes["Q1_0"] != 0 {
		t.Fatalf("BuildManifestPreflight mislabeled conflicting type 43 as Q1_0: %v", preflight.DTypes)
	}
	if preflight.Counts[string(newmodel.RefusalHeaderConfigInvalid)] == 0 || preflight.Counts[string(newmodel.RefusalUnsupportedDtype)] == 0 {
		t.Fatalf("BuildManifestPreflight counts = %v, want HEADER_CONFIG_INVALID and UNSUPPORTED_DTYPE", preflight.Counts)
	}

	_, err = NewWeightSource(memFile, reader, int64(len(backing)))
	assertType43DialectRefusal(t, err, "per_layer_token_embd.weight")
	if reader.reads.Load() != 0 || reader.bytes.Load() != 0 {
		t.Fatalf("NewWeightSource issued reads=%d bytes=%d, want 0", reader.reads.Load(), reader.bytes.Load())
	}

	// Direct struct-literal WeightSource (bypassing Read and NewWeightSource).
	rawWS := &WeightSource{
		File:   memFile,
		r:      reader,
		size:   int64(len(backing)),
		byName: map[string]int{"per_layer_token_embd.weight": 0},
	}
	if payload, _, err := rawWS.TensorBytes("per_layer_token_embd.weight"); len(payload) != 0 {
		t.Fatalf("TensorBytes returned %d bytes (err=%v), want 0 bytes", len(payload), err)
	} else {
		assertType43DialectRefusal(t, err, "per_layer_token_embd.weight")
	}
	if vals, _, err := rawWS.TensorF32("per_layer_token_embd.weight"); len(vals) != 0 {
		t.Fatalf("TensorF32 returned %d values (err=%v), want 0", len(vals), err)
	} else {
		assertType43DialectRefusal(t, err, "per_layer_token_embd.weight")
	}
	if rowVals, _, err := rawWS.TensorRowF32("per_layer_token_embd.weight", 0); len(rowVals) != 0 {
		t.Fatalf("TensorRowF32 returned %d values (err=%v), want 0", len(rowVals), err)
	} else {
		if !errors.Is(err, ErrTensorRow) {
			t.Fatalf("TensorRowF32 err = %v, want errors.Is(ErrTensorRow)", err)
		}
		assertType43DialectRefusal(t, err, "per_layer_token_embd.weight")
	}
	if _, err := rawWS.EstimateLoadMemoryPlan(); err == nil {
		t.Fatal("EstimateLoadMemoryPlan accepted DeepSeek41 type 43 tensor")
	} else {
		assertType43DialectRefusal(t, err, "per_layer_token_embd.weight")
	}
	if _, err := rawWS.EstimateQ4KLoadMemoryPlan(); err == nil {
		t.Fatal("EstimateQ4KLoadMemoryPlan accepted DeepSeek41 type 43 tensor")
	} else {
		assertType43DialectRefusal(t, err, "per_layer_token_embd.weight")
	}
	if _, _, err := rawWS.RoutedExpertActiveSet(); err == nil {
		t.Fatal("RoutedExpertActiveSet accepted DeepSeek41 type 43 tensor")
	} else {
		assertType43DialectRefusal(t, err, "per_layer_token_embd.weight")
	}
	if reader.reads.Load() != 0 || reader.bytes.Load() != 0 {
		t.Fatalf("WeightSource entry points issued reads=%d bytes=%d, want 0", reader.reads.Load(), reader.bytes.Load())
	}

	// Bare sizing and dequantization refuse published combined PLE geometry without
	// computing 36-byte or 27,648,822,600-byte Q1_0 sizes or touching scratch arena.
	publishedTable := TensorInfo{
		Name: "per_layer_token_embd.weight",
		Dims: []uint64{256, 768022850},
		Type: TensorQ1_0,
	}
	if gotBytes, err := tensorPayloadBytes(publishedTable); gotBytes != 0 {
		t.Fatalf("tensorPayloadBytes(published PLE) = %d, want 0", gotBytes)
	} else {
		assertType43DialectRefusal(t, err, "per_layer_token_embd.weight")
	}
	if onDisk := publishedTable.OnDiskBytes(); onDisk != 0 {
		t.Fatalf("publishedTable.OnDiskBytes() = %d, want 0", onDisk)
	}

	arena := []float32{42.5, -17.25, 9.0, 3.5}
	singleRow := TensorInfo{Name: "per_layer_token_embd.weight", Dims: []uint64{256}, Type: TensorQ1_0}
	if out, err := dequantF32Into(arena, singleRow, mxfp8Row); out != nil {
		t.Fatalf("dequantF32Into returned %d floats, want nil", len(out))
	} else {
		assertType43DialectRefusal(t, err, "per_layer_token_embd.weight")
	}
	if arena[0] != 42.5 || arena[1] != -17.25 || arena[2] != 9.0 || arena[3] != 3.5 {
		t.Fatalf("dequantF32Into mutated caller arena on refusal: %v", arena)
	}
}

// fak-test:justify why=regression when=changed:internal/ggufload/**
// fak-test:runtime fast est=10ms
func TestType43AmbiguousAndConflictingProvenanceRefuses(t *testing.T) {
	rawQ1, _ := bonsaiQ1_0Fixture()

	cases := []struct {
		name   string
		kvs    []b11870KVEntry
		tensor string
	}{
		{
			name:   "missing_architecture",
			kvs:    []b11870KVEntry{{"general.alignment", TypeUint32, 0, uint32(32)}},
			tensor: "blk.0.ffn_down.weight",
		},
		{
			name: "non_string_architecture",
			kvs: []b11870KVEntry{
				{"general.architecture", TypeUint32, 0, uint32(1)},
				{"general.alignment", TypeUint32, 0, uint32(32)},
			},
			tensor: "blk.0.ffn_down.weight",
		},
		{
			name: "empty_architecture",
			kvs: []b11870KVEntry{
				{"general.architecture", TypeString, 0, ""},
				{"general.alignment", TypeUint32, 0, uint32(32)},
			},
			tensor: "blk.0.ffn_down.weight",
		},
		{
			name: "qwen35_without_prism_provenance",
			kvs: []b11870KVEntry{
				{"general.architecture", TypeString, 0, "qwen35"},
				{"general.alignment", TypeUint32, 0, uint32(32)},
			},
			tensor: "blk.0.ffn_down.weight",
		},
		{
			name: "deepseek4_engram_standalone",
			kvs: []b11870KVEntry{
				{"general.architecture", TypeString, 0, "deepseek41-engram"},
				{"general.alignment", TypeUint32, 0, uint32(32)},
			},
			tensor: "blk.1.per_layer_token_embd.weight",
		},
		{
			name: "bonsai_with_unsloth_quantizer_conflict",
			kvs: []b11870KVEntry{
				{"general.architecture", TypeString, 0, "bonsai"},
				{"general.quantized_by", TypeString, 0, "Unsloth"},
				{"general.alignment", TypeUint32, 0, uint32(32)},
			},
			tensor: "blk.0.ffn_down.weight",
		},
		{
			name: "bonsai_with_mxfp8_name_conflict",
			kvs: []b11870KVEntry{
				{"general.architecture", TypeString, 0, "bonsai"},
				{"general.name", TypeString, 0, "DeepSeek-V4.1-Flash-1017-engram-MXFP8"},
				{"general.alignment", TypeUint32, 0, uint32(32)},
			},
			tensor: "blk.0.ffn_down.weight",
		},
		{
			name: "bonsai_with_deepseek_key_conflict",
			kvs: []b11870KVEntry{
				{"general.architecture", TypeString, 0, "bonsai"},
				{"deepseek41.embedding_length_per_layer_input", TypeUint32, 0, uint32(256)},
			},
			tensor: "blk.0.ffn_down.weight",
		},
		{
			name: "bonsai_with_engram_tensor_conflict",
			kvs: []b11870KVEntry{
				{"general.architecture", TypeString, 0, "bonsai"},
				{"general.alignment", TypeUint32, 0, uint32(32)},
			},
			tensor: "per_layer_token_embd.weight",
		},
		{
			name: "qwen36_with_malformed_prism_hadamard",
			kvs: []b11870KVEntry{
				{"general.architecture", TypeString, 0, "qwen3.6"},
				{"prism.hadamard.version", TypeUint32, 0, uint32(1)},
			},
			tensor: "blk.0.ffn_down.weight",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			ggufBytes := buildB11870GGUFBytes(t, tc.kvs, []b11870TensorSpec{
				{name: tc.tensor, dims: []uint64{256}, typ: TensorQ1_0, data: rawQ1},
			})
			_, err := Read(bytes.NewReader(ggufBytes))
			assertType43DialectRefusal(t, err, tc.tensor)
		})
	}

	// MergeShardHeaders also refuses when a split shard contributes type 43 under DeepSeek41.
	shard1 := &File{
		Metadata: map[string]Value{"general.architecture": {Type: TypeString, Value: "deepseek41"}},
		Tensors:  []TensorInfo{{Name: "token_embd.weight", Dims: []uint64{256, 4}, Type: TensorF16}},
	}
	shard2 := &File{
		Tensors: []TensorInfo{{Name: "per_layer_token_embd.weight", Dims: []uint64{256, 1}, Type: TensorQ1_0}},
	}
	_, err := MergeShardHeaders(shard1, shard2)
	assertType43DialectRefusal(t, err, "per_layer_token_embd.weight")
}

// fak-test:justify why=regression when=changed:internal/ggufload/**
// fak-test:runtime fast est=10ms
func TestType43PreservesExplicitLegacyBonsaiAndNormalControls(t *testing.T) {
	// 1. Explicit legacy Prism/Bonsai Q1_0 fixtures stay admitted, including when
	// tokenizer vocabulary strings happen to contain "deepseek" or "unsloth".
	rawQ1, wantQ1 := bonsaiQ1_0Fixture()
	for _, tc := range []struct {
		name string
		kvs  []b11870KVEntry
	}{
		{
			name: "ternary_bonsai_arch",
			kvs: []b11870KVEntry{
				{"general.architecture", TypeString, 0, "ternary-bonsai"},
				{"general.alignment", TypeUint32, 0, uint32(32)},
				{"tokenizer.ggml.tokens", TypeArray, TypeString, []string{"hello", "deepseek", "unsloth", "mxfp8"}},
			},
		},
		{
			name: "qwen36_with_prism_producer",
			kvs: []b11870KVEntry{
				{"general.architecture", TypeString, 0, "qwen3.6"},
				{"general.quantized_by", TypeString, 0, "prism-ml"},
				{"general.alignment", TypeUint32, 0, uint32(32)},
			},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ggufBytes := buildB11870GGUFBytes(t, tc.kvs, []b11870TensorSpec{
				{name: "blk.0.ffn_down.weight", dims: []uint64{256}, typ: TensorQ1_0, data: rawQ1},
			})
			path := filepath.Join(t.TempDir(), tc.name+".gguf")
			if err := os.WriteFile(path, ggufBytes, 0o644); err != nil {
				t.Fatalf("write %s: %v", path, err)
			}
			ws, err := OpenWeights(path)
			if err != nil {
				t.Fatalf("OpenWeights(%s): %v", tc.name, err)
			}
			defer ws.Close()

			payload, _, err := ws.TensorBytes("blk.0.ffn_down.weight")
			if err != nil {
				t.Fatalf("TensorBytes(%s): %v", tc.name, err)
			}
			if len(payload) != 2*blockQ1_0Bytes {
				t.Fatalf("len(payload) = %d, want %d", len(payload), 2*blockQ1_0Bytes)
			}
			got, _, err := ws.TensorF32("blk.0.ffn_down.weight")
			if err != nil {
				t.Fatalf("TensorF32(%s): %v", tc.name, err)
			}
			for i := range wantQ1 {
				if math.Abs(float64(got[i]-wantQ1[i])) > 1e-6 {
					t.Fatalf("got[%d] = %g, want %g", i, got[i], wantQ1[i])
				}
			}
		})
	}

	// 2. Normal IQ4_NL, Q5_K, and Q6_K DeepSeek41 PLE fixtures retain existing verdicts,
	// including split-shard routing and truncated-payload rejection.
	//enumlint:exempt Focused control matrix exercises the three non-type-43 Engram/PLE encodings named in GH #14127.
	normalQuants := []struct {
		typ       TensorType
		rowBytes  int
		makeBytes func() []byte
	}{
		{TensorIQ4_NL, 8 * blockIQ4NLBytes, func() []byte { return makeTestIQ4NLRow(0x2a) }},
		{TensorQ5_K, blockQ5KBytes, func() []byte { return make([]byte, blockQ5KBytes) }},
		{TensorQ6_K, blockQ6KBytes, func() []byte { return make([]byte, blockQ6KBytes) }},
	}
	for _, nq := range normalQuants {
		rowData := nq.makeBytes()
		dir := t.TempDir()
		shard1 := filepath.Join(dir, "ds41-00001-of-00002.gguf")
		shard2 := filepath.Join(dir, "ds41-00002-of-00002.gguf")
		s1Bytes := buildB11870GGUFBytes(t, []b11870KVEntry{
			{"general.architecture", TypeString, 0, "deepseek41"},
			{"general.alignment", TypeUint32, 0, uint32(32)},
			{"split.no", TypeUint16, 0, uint16(0)},
			{"split.count", TypeUint16, 0, uint16(2)},
			{"split.tensors.count", TypeInt32, 0, int32(2)},
		}, []b11870TensorSpec{
			{name: "token_embd.weight", dims: []uint64{4, 2}, typ: TensorF32, data: make([]byte, 32)},
		})
		s2Bytes := buildB11870GGUFBytes(t, []b11870KVEntry{
			{"general.alignment", TypeUint32, 0, uint32(32)},
			{"split.no", TypeUint16, 0, uint16(1)},
			{"split.count", TypeUint16, 0, uint16(2)},
			{"split.tensors.count", TypeInt32, 0, int32(2)},
		}, []b11870TensorSpec{
			{name: "per_layer_token_embd.weight", dims: []uint64{256, 1}, typ: nq.typ, data: rowData},
		})
		if err := os.WriteFile(shard1, s1Bytes, 0o644); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(shard2, s2Bytes, 0o644); err != nil {
			t.Fatal(err)
		}

		ws, err := OpenWeights(shard1)
		if err != nil {
			t.Fatalf("OpenWeights(split %s): %v", nq.typ, err)
		}
		gotRaw, _, err := ws.TensorBytes("per_layer_token_embd.weight")
		if err != nil || len(gotRaw) != nq.rowBytes {
			_ = ws.Close()
			t.Fatalf("TensorBytes(%s) len=%d err=%v, want %d", nq.typ, len(gotRaw), err, nq.rowBytes)
		}
		gotRow, _, err := ws.TensorRowF32("per_layer_token_embd.weight", 0)
		if err != nil || len(gotRow) != 256 { //boundarylint:ignore CHANGE_DETECTOR_TEST type-43 row width is the on-disk format layout
			_ = ws.Close()
			t.Fatalf("TensorRowF32(%s) len=%d err=%v, want 256", nq.typ, len(gotRow), err)
		}
		_ = ws.Close()

		// Split shard 2 carrying type 43 must refuse on OpenWeights(shard1).
		badS2 := buildB11870GGUFBytes(t, []b11870KVEntry{
			{"general.alignment", TypeUint32, 0, uint32(32)},
			{"split.no", TypeUint16, 0, uint16(1)},
			{"split.count", TypeUint16, 0, uint16(2)},
			{"split.tensors.count", TypeInt32, 0, int32(2)},
		}, []b11870TensorSpec{
			{name: "per_layer_token_embd.weight", dims: []uint64{256, 1}, typ: TensorQ1_0, data: makeSyntheticMXFP8Row264()},
		})
		if err := os.WriteFile(shard2, badS2, 0o644); err != nil {
			t.Fatal(err)
		}
		if badWS, err := OpenWeights(shard1); err == nil {
			_ = badWS.Close()
			t.Fatalf("OpenWeights accepted split shard 2 carrying type 43")
		} else {
			assertType43DialectRefusal(t, err, "per_layer_token_embd.weight")
		}
	}

	// 3. Unknown dimensions, truncated payload, and element/byte overflow controls stay intact.
	var badDimBuf bytes.Buffer
	writeMinimalHeader(&badDimBuf, 1, 1)
	writeKVString(&badDimBuf, "general.architecture", "bonsai")
	writeStringForTest(&badDimBuf, "bad_rank.weight")
	_ = binary.Write(&badDimBuf, binary.LittleEndian, uint32(5))
	for range 5 {
		_ = binary.Write(&badDimBuf, binary.LittleEndian, uint64(128))
	}
	_ = binary.Write(&badDimBuf, binary.LittleEndian, uint32(TensorQ1_0))
	_ = binary.Write(&badDimBuf, binary.LittleEndian, uint64(0))
	if _, err := Read(bytes.NewReader(badDimBuf.Bytes())); err == nil || errors.Is(err, ErrAmbiguousType43Dialect) {
		t.Fatalf("5D tensor header err = %v, want rank error (not dialect error)", err)
	}

	bonsaiMeta := map[string]Value{"general.architecture": {Type: TypeString, Value: "bonsai"}}
	for _, badInfo := range []TensorInfo{
		{Name: "missing_dims", Type: TensorQ1_0},
		{Name: "zero_dim", Type: TensorQ1_0, Dims: []uint64{128, 0}},
		{Name: "elem_overflow", Type: TensorQ1_0, Dims: []uint64{math.MaxUint64, 2}},
	} {
		ws := &WeightSource{
			File:   &File{Metadata: bonsaiMeta, Tensors: []TensorInfo{badInfo}},
			r:      bytes.NewReader(rawQ1),
			size:   int64(len(rawQ1)),
			byName: map[string]int{badInfo.Name: 0},
		}
		if _, _, err := ws.TensorBytes(badInfo.Name); err == nil || errors.Is(err, ErrAmbiguousType43Dialect) {
			t.Fatalf("TensorBytes(%s) err = %v, want dimension/overflow error", badInfo.Name, err)
		}
	}

	truncInfo := TensorInfo{Name: "trunc_q1", Type: TensorQ1_0, Dims: []uint64{256}, FileOffset: 0}
	truncWS := &WeightSource{
		File:   &File{Metadata: bonsaiMeta, Tensors: []TensorInfo{truncInfo}},
		r:      bytes.NewReader(rawQ1[:len(rawQ1)-1]),
		size:   int64(len(rawQ1) - 1),
		byName: map[string]int{truncInfo.Name: 0},
	}
	if _, _, err := truncWS.TensorBytes(truncInfo.Name); err == nil || errors.Is(err, ErrAmbiguousType43Dialect) {
		t.Fatalf("truncated Bonsai Q1_0 TensorBytes err = %v, want file-overrun error", err)
	}
}
