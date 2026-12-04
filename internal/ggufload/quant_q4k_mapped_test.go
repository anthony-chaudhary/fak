package ggufload

import (
	"bytes"
	"context"
	"encoding/binary"
	"io"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"runtime/metrics"
	"sync/atomic"
	"testing"
	"unsafe"

	"github.com/anthony-chaudhary/fak/internal/model"
)

const mappedFixtureRows = 8192

type mappedFixtureTensor struct {
	name  string
	canon string
	typ   TensorType
	dims  []uint64
	data  []byte
}

func mappedFixturePayload(seed byte, n int) []byte {
	payload := make([]byte, n)
	for i := range payload {
		payload[i] = byte((int(seed)*131 + i*7 + i>>9 + 17) & 0xff)
	}
	return payload
}

func writeMappedQ4KFixture(t *testing.T, path string) []mappedFixtureTensor {
	t.Helper()
	const align = 32
	tensors := []mappedFixtureTensor{
		{name: "blk.0.ffn_down.weight", canon: "model.layers.0.mlp.down_proj.weight", typ: TensorQ4_K, dims: []uint64{256, mappedFixtureRows}, data: mappedFixturePayload(0x41, mappedFixtureRows*blockQ4KBytes)},
		{name: "blk.0.ffn_up.weight", canon: "model.layers.0.mlp.up_proj.weight", typ: TensorQ4_K, dims: []uint64{256, mappedFixtureRows}, data: mappedFixturePayload(0x52, mappedFixtureRows*blockQ4KBytes)},
		{name: "blk.0.ffn_gate.weight", canon: "model.layers.0.mlp.gate_proj.weight", typ: TensorQ2_K, dims: []uint64{256, mappedFixtureRows}, data: mappedFixturePayload(0x63, mappedFixtureRows*blockQ2KBytes)},
		{name: "blk.0.attn_v.weight", typ: TensorF32, dims: []uint64{256, 1}, data: make([]byte, 256*4)},
	}
	var b bytes.Buffer
	writeMinimalHeader(&b, uint64(len(tensors)), 9)
	writeKVString(&b, "general.architecture", "qwen2")
	writeKVString(&b, "general.name", "mapped-resident-fixture")
	writeKVUint32(&b, "general.alignment", align)
	writeKVUint32(&b, "qwen2.embedding_length", 256)
	writeKVUint32(&b, "qwen2.block_count", 0)
	writeKVUint32(&b, "qwen2.attention.head_count", 1)
	writeKVUint32(&b, "qwen2.attention.head_count_kv", 1)
	writeKVUint32(&b, "qwen2.feed_forward_length", 256)
	writeKVFloat32(&b, "qwen2.attention.layer_norm_rms_epsilon", 1e-6)
	var offset uint64
	for _, tensor := range tensors {
		writeTensorInfoForTest(&b, tensor.name, tensor.dims, tensor.typ, offset)
		offset += uint64(len(tensor.data))
		offset = (offset + align - 1) / align * align
	}
	padToAlignment(&b, align)
	for _, tensor := range tensors {
		b.Write(tensor.data)
		padToAlignment(&b, align)
	}
	b.Write(make([]byte, 64<<10))
	if err := os.WriteFile(path, b.Bytes(), 0o644); err != nil {
		t.Fatalf("write mapped fixture: %v", err)
	}
	return tensors
}

func mappedFixtureOptions() []Q4KLoadOption {
	return []Q4KLoadOption{WithDenseKQuantResident(false), WithDenseQ2KResident(true)}
}

func mappedFixtureRaw(t *testing.T, m interface {
	Q4KRaw(string) ([]byte, bool)
	KQuantRaw(string) ([]byte, bool)
}, tensor mappedFixtureTensor) []byte {
	t.Helper()
	if tensor.typ == TensorQ4_K {
		raw, ok := m.Q4KRaw(tensor.canon)
		if !ok {
			t.Fatalf("missing Q4_K tensor %s", tensor.canon)
		}
		return raw
	}
	raw, ok := m.KQuantRaw(tensor.canon)
	if !ok {
		t.Fatalf("missing k-quant tensor %s", tensor.canon)
	}
	return raw
}

func mappedSliceInside(inner, outer []byte) bool {
	if len(inner) == 0 || len(outer) == 0 {
		return false
	}
	outerStart := uintptr(unsafe.Pointer(&outer[0]))
	outerEnd := outerStart + uintptr(len(outer))
	innerStart := uintptr(unsafe.Pointer(&inner[0]))
	return innerStart >= outerStart && innerStart+uintptr(len(inner)) <= outerEnd
}

// fak-test:runtime fast est=300ms lane=default
func TestMappedResidentQ4KOwnsCheckpointUntilClose(t *testing.T) {
	path := filepath.Join(t.TempDir(), "mapped.gguf")
	tensors := writeMappedQ4KFixture(t, path)
	owned, err := LoadModelQ4KProfileOptions(path, nil, mappedFixtureOptions()...)
	if err != nil {
		t.Fatalf("owned load: %v", err)
	}
	defer owned.CloseWeights()

	var source *WeightSource
	open := func(path string) (*WeightSource, error) {
		var err error
		source, err = OpenWeightsMapped(path)
		return source, err
	}
	mapped, err := loadModelQ4KMappedResidentContext(context.Background(), path, nil, open, mappedFixtureOptions()...)
	if err != nil {
		t.Fatalf("mapped load: %v", err)
	}
	for _, tensor := range tensors {
		if tensor.typ == TensorF32 {
			continue
		}
		ownedRaw := mappedFixtureRaw(t, owned, tensor)
		mappedRaw := mappedFixtureRaw(t, mapped, tensor)
		if !bytes.Equal(mappedRaw, tensor.data) || !bytes.Equal(mappedRaw, ownedRaw) {
			t.Fatalf("mapped bytes differ for %s", tensor.canon)
		}
		if source != nil && len(source.data) > 0 && !mappedSliceInside(mappedRaw, source.data) {
			t.Fatalf("%s is not backed by the mapped checkpoint", tensor.canon)
		}
	}
	if err := mapped.CloseWeights(); err != nil {
		t.Fatalf("CloseWeights: %v", err)
	}
	for _, tensor := range tensors {
		if tensor.typ == TensorQ4_K {
			if raw, _ := mapped.Q4KRaw(tensor.canon); len(raw) != 0 {
				t.Fatalf("%s remains reachable after CloseWeights", tensor.canon)
			}
		}
	}
}

// fak-test:runtime fast est=50ms lane=default
func TestMappedResidentQ4KRefusesSeparateLifetimeRoutesBeforeOpen(t *testing.T) {
	path := filepath.Join(t.TempDir(), "mapped.gguf")
	writeMappedQ4KFixture(t, path)
	for name, option := range map[string]Q4KLoadOption{
		"unbounded dense": WithStreamedDenseQ4K(true),
		"bounded dense":   WithStreamedDenseQ4KWorkingSet(1 << 20),
		"experts":         WithStreamedExperts(0),
		"shard":           WithExpertShard(0, 1),
	} {
		t.Run(name, func(t *testing.T) {
			opened := false
			open := func(path string) (*WeightSource, error) {
				opened = true
				return OpenWeightsMapped(path)
			}
			model, err := loadModelQ4KMappedResidentContext(context.Background(), path, nil, open, option)
			if model != nil {
				_ = model.CloseWeights()
			}
			if err == nil {
				t.Fatal("alternate lifetime route was admitted")
			}
			if opened {
				t.Fatal("refused option opened the checkpoint")
			}
		})
	}
}

func pageAlignedCopyForTest(src []byte) (view []byte, keepAlive []byte) {
	page := os.Getpagesize()
	if page <= 0 {
		page = 4096
	}
	backing := make([]byte, len(src)+page)
	rem := int(uintptr(unsafe.Pointer(&backing[0])) % uintptr(page))
	pad := (page - rem) % page
	copy(backing[pad:pad+len(src)], src)
	return backing[pad : pad+len(src) : pad+len(src)], backing
}

type trackedShardReader struct {
	backing   []byte
	reads     atomic.Int64
	bytesRead atomic.Int64
	q4kReads  atomic.Int64
	q4kLo     int64
	q4kHi     int64
	closes    atomic.Int64
	onClose   func()
}

func (r *trackedShardReader) ReadAt(p []byte, off int64) (int, error) {
	r.reads.Add(1)
	if off < 0 {
		return 0, io.EOF
	}
	if off >= int64(len(r.backing)) {
		return 0, io.EOF
	}
	n := copy(p, r.backing[off:])
	r.bytesRead.Add(int64(n))
	if r.q4kHi > r.q4kLo && off < r.q4kHi && off+int64(n) > r.q4kLo {
		r.q4kReads.Add(1)
	}
	if n < len(p) {
		return n, io.EOF
	}
	return n, nil
}

func (r *trackedShardReader) Close() error {
	if r.onClose != nil {
		r.onClose()
	}
	r.closes.Add(1)
	return nil
}

func mappedFiniteF32(count int, ones bool) []byte {
	out := make([]byte, count*4)
	for i := range count {
		v := float32(i%29-14) / 32
		if ones {
			v = 1
		}
		binary.LittleEndian.PutUint32(out[i*4:], math.Float32bits(v))
	}
	return out
}

func mappedFiniteQ4K(rows, seed int) []byte {
	out := make([]byte, rows*blockQ4KBytes)
	for row := range rows {
		blk := out[row*blockQ4KBytes : (row+1)*blockQ4KBytes]
		binary.LittleEndian.PutUint16(blk[0:2], 0x2400) // 1/64
		binary.LittleEndian.PutUint16(blk[2:4], 0x2000) // 1/128
		for i := 4; i < 16; i++ {
			blk[i] = byte(1 + (row+seed+i)%3)
		}
		for i := 16; i < blockQ4KBytes; i++ {
			blk[i] = byte(1+(row+seed+i)%15) | byte(1+(2*row+seed+3*i)%15)<<4
		}
	}
	return out
}

type mappedSplitFixture struct {
	shard1Path string
	shard2Path string
	payloads   map[string][]byte
	canons     map[string]string
}

func writeMappedSplitCompleteGGUF(t *testing.T, dir string, equalShardSize bool) mappedSplitFixture {
	t.Helper()
	const (
		dim   = 256
		vocab = 16
		align = 32
	)
	page := os.Getpagesize()
	if page <= 0 {
		page = 4096
	}

	type shardTensorSpec struct {
		name   string
		canon  string
		dims   []uint64
		typ    TensorType
		bytes  []byte
		offset uint64
	}
	s1 := []shardTensorSpec{
		{name: "token_embd.weight", canon: "model.embed_tokens.weight", dims: []uint64{dim, vocab}, typ: TensorF32, bytes: mappedFiniteF32(dim*vocab, false)},
		{name: "blk.0.attn_norm.weight", canon: "model.layers.0.input_layernorm.weight", dims: []uint64{dim}, typ: TensorF32, bytes: mappedFiniteF32(dim, true)},
		{name: "blk.0.ffn_norm.weight", canon: "model.layers.0.post_attention_layernorm.weight", dims: []uint64{dim}, typ: TensorF32, bytes: mappedFiniteF32(dim, true)},
		{name: "output_norm.weight", canon: "model.norm.weight", dims: []uint64{dim}, typ: TensorF32, bytes: mappedFiniteF32(dim, true)},
		{name: "blk.0.attn_q.weight", canon: "model.layers.0.self_attn.q_proj.weight", dims: []uint64{dim, dim}, typ: TensorQ4_K, bytes: mappedFiniteQ4K(dim, 1)},
		{name: "blk.0.attn_k.weight", canon: "model.layers.0.self_attn.k_proj.weight", dims: []uint64{dim, dim}, typ: TensorQ4_K, bytes: mappedFiniteQ4K(dim, 2)},
		{name: "blk.0.attn_v.weight", canon: "model.layers.0.self_attn.v_proj.weight", dims: []uint64{dim, dim}, typ: TensorQ4_K, bytes: mappedFiniteQ4K(dim, 3)},
		{name: "blk.0.attn_output.weight", canon: "model.layers.0.self_attn.o_proj.weight", dims: []uint64{dim, dim}, typ: TensorQ4_K, bytes: mappedFiniteQ4K(dim, 4)},
		{name: "blk.0.ffn_gate.weight", canon: "model.layers.0.mlp.gate_proj.weight", dims: []uint64{dim, dim}, typ: TensorQ4_K, bytes: mappedFiniteQ4K(dim, 5)},
	}
	s2 := []shardTensorSpec{
		{name: "blk.0.ffn_up.weight", canon: "model.layers.0.mlp.up_proj.weight", dims: []uint64{dim, dim}, typ: TensorQ4_K, bytes: mappedFiniteQ4K(dim, 6)},
		{name: "blk.0.ffn_down.weight", canon: "model.layers.0.mlp.down_proj.weight", dims: []uint64{dim, dim}, typ: TensorQ4_K, bytes: mappedFiniteQ4K(dim, 7)},
		{name: "output.weight", canon: "lm_head.weight", dims: []uint64{dim, vocab}, typ: TensorQ4_K, bytes: mappedFiniteQ4K(vocab, 17)},
	}
	totalTensors := uint32(len(s1) + len(s2))

	buildShard1Header := func(specs []shardTensorSpec) bytes.Buffer {
		var h bytes.Buffer
		writeMinimalHeader(&h, uint64(len(specs)), 15)
		writeKVString(&h, "general.architecture", "llama")
		writeKVUint32(&h, "general.alignment", align)
		writeKVUint32(&h, "llama.embedding_length", dim)
		writeKVUint32(&h, "llama.block_count", 1)
		writeKVUint32(&h, "llama.attention.head_count", 1)
		writeKVUint32(&h, "llama.attention.head_count_kv", 1)
		writeKVUint32(&h, "llama.attention.key_length", dim)
		writeKVUint32(&h, "llama.feed_forward_length", dim)
		writeKVUint32(&h, "llama.context_length", 16)
		writeKVFloat32(&h, "llama.attention.layer_norm_rms_epsilon", 1e-6)
		writeKVFloat32(&h, "llama.rope.freq_base", 10000)
		tokens := make([]string, vocab)
		for i := range vocab {
			tokens[i] = string(rune('a' + i))
		}
		writeKVStringArray(&h, "tokenizer.ggml.tokens", tokens)
		writeKVUint32(&h, "split.no", 0)
		writeKVUint32(&h, "split.count", 2)
		writeKVUint32(&h, "split.tensors.count", totalTensors)
		for _, sp := range specs {
			writeTensorInfoForTest(&h, sp.name, sp.dims, sp.typ, sp.offset)
		}
		padToAlignment(&h, align)
		return h
	}

	var s1Payload bytes.Buffer
	for i := range s1 {
		padToAlignment(&s1Payload, align)
		s1[i].offset = uint64(s1Payload.Len())
		s1Payload.Write(s1[i].bytes)
	}
	s1File := buildShard1Header(s1)
	s1File.Write(s1Payload.Bytes())
	padToAlignment(&s1File, page)

	buildShard2Header := func(specs []shardTensorSpec) bytes.Buffer {
		var h bytes.Buffer
		writeMinimalHeader(&h, uint64(len(specs)), 4)
		writeKVUint32(&h, "general.alignment", align)
		writeKVUint32(&h, "split.no", 1)
		writeKVUint32(&h, "split.count", 2)
		writeKVUint32(&h, "split.tensors.count", totalTensors)
		for _, sp := range specs {
			writeTensorInfoForTest(&h, sp.name, sp.dims, sp.typ, sp.offset)
		}
		padToAlignment(&h, align)
		return h
	}

	probeS2Hdr := buildShard2Header(s2)
	s2HeaderLen := probeS2Hdr.Len()

	var s2Payload bytes.Buffer
	for i := range s2 {
		padToAlignment(&s2Payload, align)
		if !equalShardSize && i == len(s2)-1 {
			// Align header+payload to an exact OS page boundary right before output.weight,
			// then leave output.weight unpadded so it always sits in shard 2's partial final page.
			for (s2HeaderLen+s2Payload.Len())%page != 0 {
				s2Payload.WriteByte(0)
			}
		}
		s2[i].offset = uint64(s2Payload.Len())
		s2Payload.Write(s2[i].bytes)
	}
	s2File := buildShard2Header(s2)
	s2File.Write(s2Payload.Bytes())
	if equalShardSize {
		padToAlignment(&s2File, page)
		target := max(s1File.Len(), s2File.Len())
		padToLen(&s1File, target)
		padToLen(&s2File, target)
	} else if s2File.Len()%page == 0 {
		s2File.Write(make([]byte, align))
	}

	p1 := filepath.Join(dir, "split-00001-of-00002.gguf")
	p2 := filepath.Join(dir, "split-00002-of-00002.gguf")
	if err := os.WriteFile(p1, s1File.Bytes(), 0o600); err != nil {
		t.Fatalf("write shard 1: %v", err)
	}
	if err := os.WriteFile(p2, s2File.Bytes(), 0o600); err != nil {
		t.Fatalf("write shard 2: %v", err)
	}

	payloads := make(map[string][]byte, len(s1)+len(s2))
	canons := make(map[string]string, len(s1)+len(s2))
	for _, sp := range append(append([]shardTensorSpec(nil), s1...), s2...) {
		payloads[sp.name] = sp.bytes
		canons[sp.name] = sp.canon
	}
	return mappedSplitFixture{
		shard1Path: p1,
		shard2Path: p2,
		payloads:   payloads,
		canons:     canons,
	}
}

type syntheticSplitOpen struct {
	ws   *WeightSource
	r1   *trackedShardReader
	r2   *trackedShardReader
	map1 []byte
	map2 []byte
	pin1 []byte
	pin2 []byte
}

func openSyntheticSplitWeightSource(t *testing.T, fix mappedSplitFixture, mapShard1, mapShard2 bool) *syntheticSplitOpen {
	t.Helper()
	parsed, err := OpenWeights(fix.shard1Path)
	if err != nil {
		t.Fatalf("OpenWeights(parse): %v", err)
	}
	merged := *parsed.File
	merged.Tensors = append([]TensorInfo(nil), parsed.File.Tensors...)
	isShard2 := make([]bool, len(merged.Tensors))
	for i := range merged.Tensors {
		isShard2[i] = i < len(parsed.readerFor) && parsed.readerFor[i] != parsed.r
	}
	if err := parsed.Close(); err != nil {
		t.Fatalf("Close(parse): %v", err)
	}

	b1, err := os.ReadFile(fix.shard1Path)
	if err != nil {
		t.Fatalf("read shard 1: %v", err)
	}
	b2, err := os.ReadFile(fix.shard2Path)
	if err != nil {
		t.Fatalf("read shard 2: %v", err)
	}
	r1 := &trackedShardReader{backing: b1}
	r2 := &trackedShardReader{backing: b2}

	var map1, pin1, map2, pin2 []byte
	if mapShard1 {
		map1, pin1 = pageAlignedCopyForTest(b1)
	}
	if mapShard2 {
		map2, pin2 = pageAlignedCopyForTest(b2)
	}

	ws, err := NewWeightSource(&merged, r1, int64(len(b1)))
	if err != nil {
		t.Fatalf("NewWeightSource: %v", err)
	}
	ws.readerFor = make([]io.ReaderAt, len(merged.Tensors))
	ws.sizeFor = make([]int64, len(merged.Tensors))
	ws.dataFor = make([][]byte, len(merged.Tensors))
	for i := range merged.Tensors {
		if isShard2[i] {
			ws.readerFor[i] = r2
			ws.sizeFor[i] = int64(len(b2))
			ws.dataFor[i] = map2
		} else {
			ws.readerFor[i] = r1
			ws.sizeFor[i] = int64(len(b1))
			ws.dataFor[i] = map1
		}
	}
	ws.data = map1
	ws.closers = []io.Closer{r1, r2}
	return &syntheticSplitOpen{
		ws:   ws,
		r1:   r1,
		r2:   r2,
		map1: map1,
		map2: map2,
		pin1: pin1,
		pin2: pin2,
	}
}

func runMappedQ4KTestLogits(t *testing.T, m *model.Model) [][]uint32 {
	t.Helper()
	s := m.NewSession()
	defer s.Close()
	s.Q4K = true
	tokens := []int{2, 7, 3}
	out := make([][]uint32, len(tokens))
	for step, tok := range tokens {
		logits := s.Step(tok)
		if len(logits) != m.Cfg.VocabSize {
			t.Fatalf("step %d logits=%d, want %d", step, len(logits), m.Cfg.VocabSize)
		}
		bits := make([]uint32, len(logits))
		nonzero := false
		for i, v := range logits {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				t.Fatalf("step %d logit %d is nonfinite: %v", step, i, v)
			}
			nonzero = nonzero || v != 0
			bits[i] = math.Float32bits(v)
		}
		if !nonzero {
			t.Fatalf("step %d produced all-zero logits", step)
		}
		out[step] = bits
	}
	return out
}

func assertIdenticalLogitBits(t *testing.T, label string, want, got [][]uint32) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s step count=%d, want %d", label, len(got), len(want))
	}
	for step := range want {
		if len(got[step]) != len(want[step]) {
			t.Fatalf("%s step %d len=%d, want %d", label, step, len(got[step]), len(want[step]))
		}
		for i := range want[step] {
			if got[step][i] != want[step][i] {
				t.Fatalf("%s step %d logit %d bits=%08x, want %08x", label, step, i, got[step][i], want[step][i])
			}
		}
	}
}

// fak-test:runtime fast est=400ms lane=default
func TestMappedResidentQ4KSplitShardShortSpanFallbackAndParity(t *testing.T) {
	fix := writeMappedSplitCompleteGGUF(t, t.TempDir(), false)

	// Baseline ground truth: historical closing owned-copy loader.
	baseline, err := LoadModelQ4K(fix.shard1Path)
	if err != nil {
		t.Fatalf("baseline LoadModelQ4K: %v", err)
	}
	defer baseline.CloseWeights()
	wantBits := runMappedQ4KTestLogits(t, baseline)

	// 1. Direct WeightSource view contract: eligible whole-page Q4_K tensors on both shards
	// return bounded zero-copy views; rotary-normalized, short-span, and non-Q4_K tensors
	// decline or error cleanly; TensorBytes preserves its fresh-copy contract past Close.
	viewOpen := openSyntheticSplitWeightSource(t, fix, true, true)
	for _, name := range []string{"blk.0.attn_v.weight", "blk.0.attn_output.weight", "blk.0.ffn_gate.weight"} {
		view, info, ok, err := viewOpen.ws.TensorMappedQ4K(name)
		if err != nil || !ok {
			t.Fatalf("TensorMappedQ4K(%s) ok=%v err=%v, want mapped shard-1 view", name, ok, err)
		}
		got := view.Bytes()
		if !bytes.Equal(got, fix.payloads[name]) || cap(got) != len(got) || !mappedSliceInside(got, viewOpen.map1) || view.Offset != int(info.FileOffset) {
			t.Fatalf("TensorMappedQ4K(%s) did not alias shard 1 at offset %d", name, info.FileOffset)
		}
	}
	for _, name := range []string{"blk.0.ffn_up.weight", "blk.0.ffn_down.weight"} {
		view, info, ok, err := viewOpen.ws.TensorMappedQ4K(name)
		if err != nil || !ok {
			t.Fatalf("TensorMappedQ4K(%s) ok=%v err=%v, want mapped shard-2 view", name, ok, err)
		}
		got := view.Bytes()
		if !bytes.Equal(got, fix.payloads[name]) || cap(got) != len(got) || !mappedSliceInside(got, viewOpen.map2) || view.Offset != int(info.FileOffset) {
			t.Fatalf("TensorMappedQ4K(%s) did not alias shard 2 at offset %d", name, info.FileOffset)
		}
	}
	if view, _, ok, err := viewOpen.ws.TensorMappedQ4K("blk.0.attn_q.weight"); err != nil || ok || len(view.Bytes()) != 0 {
		t.Fatalf("ineligible rotary Q4_K tensor admitted as raw mapped view: ok=%v err=%v", ok, err)
	}
	if view, _, ok, err := viewOpen.ws.TensorMappedQ4K("output.weight"); err != nil || ok || len(view.Bytes()) != 0 {
		t.Fatalf("short-span final-page Q4_K tensor admitted as mapped view: ok=%v err=%v", ok, err)
	}
	if _, _, _, err := viewOpen.ws.TensorMappedQ4K("token_embd.weight"); err == nil {
		t.Fatal("non-Q4_K tensor admitted by TensorMappedQ4K")
	}
	if _, _, _, err := viewOpen.ws.TensorMappedQ4K("missing.weight"); err == nil {
		t.Fatal("missing tensor admitted by TensorMappedQ4K")
	}
	copiedUp, _, err := viewOpen.ws.TensorBytes("blk.0.ffn_up.weight")
	if err != nil || !bytes.Equal(copiedUp, fix.payloads["blk.0.ffn_up.weight"]) || mappedSliceInside(copiedUp, viewOpen.map2) {
		t.Fatalf("TensorBytes did not return an independent heap copy: err=%v", err)
	}
	if err := viewOpen.ws.Close(); err != nil {
		t.Fatalf("viewOpen.Close: %v", err)
	}
	clear(viewOpen.map2)
	if !bytes.Equal(copiedUp, fix.payloads["blk.0.ffn_up.weight"]) {
		t.Fatal("TensorBytes copy mutated when underlying mapping changed after Close")
	}
	runtime.KeepAlive(viewOpen.pin1)
	runtime.KeepAlive(viewOpen.pin2)

	// 2. Mapped split-shard + short-span load: eligible whole-page tensors on shard 1 and
	// shard 2 alias their own shard mappings without ReadAt on their ranges, while the
	// short-span output.weight in shard 2's partial final page takes owned fallback;
	// mappings stay open across forward execution, drop views before unmap, and close once.
	mappedOpen := openSyntheticSplitWeightSource(t, fix, true, true)
	for _, info := range mappedOpen.ws.File.Tensors {
		if info.Name == "blk.0.attn_v.weight" {
			mappedOpen.r1.q4kLo = info.FileOffset
		}
		if info.Name == "blk.0.ffn_gate.weight" {
			n, _ := tensorPayloadBytes(info)
			mappedOpen.r1.q4kHi = info.FileOffset + int64(n)
		}
		if info.Name == "blk.0.ffn_up.weight" {
			mappedOpen.r2.q4kLo = info.FileOffset
		}
		if info.Name == "blk.0.ffn_down.weight" {
			n, _ := tensorPayloadBytes(info)
			mappedOpen.r2.q4kHi = info.FileOffset + int64(n)
		}
	}
	mappedModel, err := loadModelQ4KMappedResidentContext(context.Background(), fix.shard1Path, nil, func(string) (*WeightSource, error) {
		return mappedOpen.ws, nil
	})
	if err != nil {
		t.Fatalf("mapped split load: %v", err)
	}
	if mappedOpen.r1.q4kReads.Load() != 0 || mappedOpen.r2.q4kReads.Load() != 0 {
		t.Fatalf("mapped eligible Q4_K ranges triggered ReadAt: shard1=%d shard2=%d", mappedOpen.r1.q4kReads.Load(), mappedOpen.r2.q4kReads.Load())
	}
	if mappedOpen.r2.reads.Load() == 0 {
		t.Fatal("short-span final-page tensor output.weight did not fall back to shard 2 ReadAt")
	}
	for _, name := range []string{"blk.0.attn_v.weight", "blk.0.attn_output.weight", "blk.0.ffn_gate.weight"} {
		raw, ok := mappedModel.Q4KRaw(fix.canons[name])
		if !ok || !bytes.Equal(raw, fix.payloads[name]) || !mappedSliceInside(raw, mappedOpen.map1) {
			t.Fatalf("shard 1 %s not retained in shard 1 mapping", name)
		}
	}
	for _, name := range []string{"blk.0.ffn_up.weight", "blk.0.ffn_down.weight"} {
		raw, ok := mappedModel.Q4KRaw(fix.canons[name])
		if !ok || !bytes.Equal(raw, fix.payloads[name]) || !mappedSliceInside(raw, mappedOpen.map2) {
			t.Fatalf("shard 2 %s not retained in shard 2 mapping", name)
		}
	}
	headRaw, ok := mappedModel.Q4KRaw("lm_head.weight")
	if !ok || !bytes.Equal(headRaw, fix.payloads["output.weight"]) || mappedSliceInside(headRaw, mappedOpen.map2) {
		t.Fatal("short-span lm_head.weight must use owned fallback storage, not partial-page mapping")
	}
	mappedOpen.r2.backing[len(mappedOpen.r2.backing)-1] ^= 0xff
	if !bytes.Equal(headRaw, fix.payloads["output.weight"]) {
		t.Fatal("short-span fallback bytes still alias reader storage")
	}
	if mappedOpen.r1.closes.Load() != 0 || mappedOpen.r2.closes.Load() != 0 {
		t.Fatalf("checkpoint closed before teardown: r1=%d r2=%d", mappedOpen.r1.closes.Load(), mappedOpen.r2.closes.Load())
	}
	assertIdenticalLogitBits(t, "mapped-split-short-span", wantBits, runMappedQ4KTestLogits(t, mappedModel))
	if mappedOpen.r1.closes.Load() != 0 || mappedOpen.r2.closes.Load() != 0 {
		t.Fatalf("checkpoint closed during session execution: r1=%d r2=%d", mappedOpen.r1.closes.Load(), mappedOpen.r2.closes.Load())
	}

	viewsDroppedBeforeUnmap := true
	checkDropped := func() {
		for _, canon := range []string{
			"model.layers.0.self_attn.v_proj.weight",
			"model.layers.0.mlp.up_proj.weight",
			"lm_head.weight",
		} {
			if raw, _ := mappedModel.Q4KRaw(canon); len(raw) != 0 {
				viewsDroppedBeforeUnmap = false
			}
		}
	}
	mappedOpen.r1.onClose = checkDropped
	mappedOpen.r2.onClose = checkDropped
	if err := mappedModel.CloseWeights(); err != nil {
		t.Fatalf("CloseWeights #1: %v", err)
	}
	if !viewsDroppedBeforeUnmap {
		t.Fatal("tensor views remained reachable when shard closer unmapped backing")
	}
	if mappedOpen.r1.closes.Load() != 1 || mappedOpen.r2.closes.Load() != 1 {
		t.Fatalf("shard close counts after first CloseWeights = (%d,%d), want (1,1)", mappedOpen.r1.closes.Load(), mappedOpen.r2.closes.Load())
	}
	if err := mappedModel.CloseWeights(); err != nil {
		t.Fatalf("CloseWeights #2: %v", err)
	}
	if mappedOpen.r1.closes.Load() != 1 || mappedOpen.r2.closes.Load() != 1 {
		t.Fatalf("shard close counts after repeat CloseWeights = (%d,%d), want (1,1)", mappedOpen.r1.closes.Load(), mappedOpen.r2.closes.Load())
	}
	runtime.KeepAlive(mappedOpen.pin1)
	runtime.KeepAlive(mappedOpen.pin2)

	// 3. Mixed split-shard regression: equal-size shards where shard 1 is mapped and shard 2
	// is unmapped must never alias shard 1's mapping for shard 2's tensors.
	equalFix := writeMappedSplitCompleteGGUF(t, t.TempDir(), true)
	equalBaseline, err := LoadModelQ4K(equalFix.shard1Path)
	if err != nil {
		t.Fatalf("equal LoadModelQ4K: %v", err)
	}
	defer equalBaseline.CloseWeights()
	equalWantBits := runMappedQ4KTestLogits(t, equalBaseline)

	mixedOpen := openSyntheticSplitWeightSource(t, equalFix, true, false)
	ownedPeak, err := mixedOpen.ws.EstimateQ4KHostLoadPeak(false)
	if err != nil {
		t.Fatal(err)
	}
	var admitted HostLoadPeak
	mixedModel, err := loadModelQ4KMappedResidentWithHostCheck(context.Background(), equalFix.shard1Path, nil, func(string) (*WeightSource, error) {
		return mixedOpen.ws, nil
	}, func(peak HostLoadPeak) error {
		admitted = peak
		if mixedOpen.r1.reads.Load() != 0 || mixedOpen.r2.reads.Load() != 0 {
			t.Fatal("admission ran after payload reads")
		}
		return nil
	}, WithStreamedDenseDeviceResident(func(string) bool { return true }))
	if err != nil {
		t.Fatalf("mixed split load: %v", err)
	}
	if admitted.MappedBytes <= 0 || ownedPeak.SteadyAnonBytes-admitted.SteadyAnonBytes != admitted.MappedBytes {
		t.Fatalf("mixed source mapped and anonymous bytes disagree: got %+v, owned %+v", admitted, ownedPeak)
	}
	var retainedMapped int64
	for _, canon := range equalFix.canons {
		raw, ok := mixedModel.Q4KRaw(canon)
		if ok && mappedSliceInside(raw, mixedOpen.map1) {
			retainedMapped += int64(len(raw))
		}
	}
	if admitted.MappedBytes != retainedMapped {
		t.Fatalf("charged %d mapped bytes, retained %d", admitted.MappedBytes, retainedMapped)
	}
	if vRaw, ok := mixedModel.Q4KRaw("model.layers.0.self_attn.v_proj.weight"); !ok || !mappedSliceInside(vRaw, mixedOpen.map1) {
		t.Fatal("mixed split shard 1 tensor lost its mapped view")
	}
	for _, name := range []string{"blk.0.ffn_up.weight", "blk.0.ffn_down.weight", "output.weight"} {
		raw, ok := mixedModel.Q4KRaw(equalFix.canons[name])
		if !ok || !bytes.Equal(raw, equalFix.payloads[name]) || mappedSliceInside(raw, mixedOpen.map1) {
			t.Fatalf("unmapped shard 2 tensor %s aliased shard 1 mapping or corrupted bytes", name)
		}
	}
	assertIdenticalLogitBits(t, "mixed-split-unmapped-shard2", equalWantBits, runMappedQ4KTestLogits(t, mixedModel))
	if err := mixedModel.CloseWeights(); err != nil {
		t.Fatalf("mixedModel.CloseWeights: %v", err)
	}
	runtime.KeepAlive(mixedOpen.pin1)

	// 4. Unsupported-mmap / no-map fallback arm + production LoadModelQ4KMappedResident entry:
	// owned copies survive reader mutation, close once, and produce bit-identical logits.
	unmappedOpen := openSyntheticSplitWeightSource(t, fix, false, false)
	unmappedModel, err := loadModelQ4KMappedResidentContext(context.Background(), fix.shard1Path, nil, func(string) (*WeightSource, error) {
		return unmappedOpen.ws, nil
	})
	if err != nil {
		t.Fatalf("unmapped fallback load: %v", err)
	}
	for i := range unmappedOpen.r1.backing {
		unmappedOpen.r1.backing[i] ^= 0x5a
	}
	for i := range unmappedOpen.r2.backing {
		unmappedOpen.r2.backing[i] ^= 0xa5
	}
	for _, name := range []string{"blk.0.attn_v.weight", "blk.0.ffn_up.weight", "output.weight"} {
		raw, ok := unmappedModel.Q4KRaw(fix.canons[name])
		if !ok || !bytes.Equal(raw, fix.payloads[name]) {
			t.Fatalf("unsupported-mmap fallback did not retain owned bytes for %s", name)
		}
	}
	assertIdenticalLogitBits(t, "unsupported-mmap-fallback", wantBits, runMappedQ4KTestLogits(t, unmappedModel))
	if err := unmappedModel.CloseWeights(); err != nil {
		t.Fatalf("unmappedModel.CloseWeights: %v", err)
	}
	if unmappedOpen.r1.closes.Load() != 1 || unmappedOpen.r2.closes.Load() != 1 {
		t.Fatalf("unmapped close counts = (%d,%d), want (1,1)", unmappedOpen.r1.closes.Load(), unmappedOpen.r2.closes.Load())
	}

	prodMapped, err := LoadModelQ4KMappedResident(fix.shard1Path, nil)
	if err != nil {
		t.Fatalf("LoadModelQ4KMappedResident(split): %v", err)
	}
	assertIdenticalLogitBits(t, "prod-LoadModelQ4KMappedResident", wantBits, runMappedQ4KTestLogits(t, prodMapped))
	if err := prodMapped.CloseWeights(); err != nil {
		t.Fatalf("prodMapped.CloseWeights: %v", err)
	}
}

func readLiveHeapObjectBytes(t *testing.T) uint64 {
	t.Helper()
	runtime.GC()
	runtime.GC()
	samples := []metrics.Sample{{Name: "/memory/classes/heap/objects:bytes"}}
	metrics.Read(samples)
	if samples[0].Value.Kind() != metrics.KindUint64 {
		t.Fatalf("unexpected heap metric kind %v", samples[0].Value.Kind())
	}
	return samples[0].Value.Uint64()
}

// fak-test:runtime fast est=300ms lane=default
func TestMappedResidentQ4KRetainedHeapAvoidsFullTensorCopy(t *testing.T) {
	const (
		rows  = 16384 // 16384 * 144 B = 2.25 MiB per Q4_K tensor (9.0 MiB across 4 tensors)
		align = 32
	)
	page := os.Getpagesize()
	if page <= 0 {
		page = 4096
	}
	q4kBytesPerTensor := rows * blockQ4KBytes
	totalQ4KBytes := uint64(4 * q4kBytesPerTensor)

	names := [][2]string{
		{"blk.0.attn_v.weight", "model.layers.0.self_attn.v_proj.weight"},
		{"blk.0.attn_output.weight", "model.layers.0.self_attn.o_proj.weight"},
		{"blk.0.ffn_up.weight", "model.layers.0.mlp.up_proj.weight"},
		{"blk.0.ffn_down.weight", "model.layers.0.mlp.down_proj.weight"},
	}
	var b bytes.Buffer
	writeMinimalHeader(&b, uint64(len(names)), 9)
	writeKVString(&b, "general.architecture", "qwen2")
	writeKVString(&b, "general.name", "mapped-heap-witness")
	writeKVUint32(&b, "general.alignment", align)
	writeKVUint32(&b, "qwen2.embedding_length", 256)
	writeKVUint32(&b, "qwen2.block_count", 0)
	writeKVUint32(&b, "qwen2.attention.head_count", 1)
	writeKVUint32(&b, "qwen2.attention.head_count_kv", 1)
	writeKVUint32(&b, "qwen2.feed_forward_length", 256)
	writeKVFloat32(&b, "qwen2.attention.layer_norm_rms_epsilon", 1e-6)
	var off uint64
	for _, pair := range names {
		writeTensorInfoForTest(&b, pair[0], []uint64{256, rows}, TensorQ4_K, off)
		off += uint64(q4kBytesPerTensor)
		off = (off + align - 1) / align * align
	}
	padToAlignment(&b, align)
	for idx := range names {
		b.Write(mappedFiniteQ4K(rows, idx+11))
		padToAlignment(&b, align)
	}
	padToAlignment(&b, page)
	fileBytes := append([]byte(nil), b.Bytes()...)
	b.Reset()

	path := filepath.Join(t.TempDir(), "heap-witness.gguf")
	if err := os.WriteFile(path, fileBytes, 0o600); err != nil {
		t.Fatalf("write heap fixture: %v", err)
	}

	// Pre-stage the page-aligned shard mapping and reader backing BEFORE baseline GC so
	// both arms measure only what model loading retains on the Go heap.
	mappedSpan, pin := pageAlignedCopyForTest(fileBytes)
	parsedHdr, err := Open(path)
	if err != nil {
		t.Fatalf("Open(header): %v", err)
	}

	mappedReader := &trackedShardReader{backing: fileBytes, q4kLo: parsedHdr.Tensors[0].FileOffset, q4kHi: int64(len(fileBytes))}
	mappedWS, err := NewWeightSource(parsedHdr, mappedReader, int64(len(fileBytes)))
	if err != nil {
		t.Fatalf("NewWeightSource(mapped): %v", err)
	}
	mappedWS.data = mappedSpan
	mappedWS.closers = []io.Closer{mappedReader}

	beforeMapped := readLiveHeapObjectBytes(t)
	mappedModel, err := loadModelQ4KMappedResidentContext(context.Background(), path, nil, func(string) (*WeightSource, error) {
		return mappedWS, nil
	})
	if err != nil {
		t.Fatalf("mapped load: %v", err)
	}
	afterMapped := readLiveHeapObjectBytes(t)
	var mappedDelta uint64
	if afterMapped > beforeMapped {
		mappedDelta = afterMapped - beforeMapped
	}
	if mappedReader.q4kReads.Load() != 0 {
		t.Fatalf("mapped arm issued %d ReadAt calls over Q4_K bytes, want 0", mappedReader.q4kReads.Load())
	}
	for _, pair := range names {
		raw, ok := mappedModel.Q4KRaw(pair[1])
		if !ok || !mappedSliceInside(raw, mappedSpan) {
			t.Fatalf("mapped arm %s did not alias pre-mapped span", pair[1])
		}
	}
	if rep := mappedModel.ResidentReport(); rep.Q4KBytes != int64(totalQ4KBytes) || rep.F32Bytes != 0 || rep.Q8Bytes != 0 {
		t.Fatalf("mapped ResidentReport=%+v, want Q4KBytes=%d F32Bytes=0 Q8Bytes=0", rep, totalQ4KBytes)
	}
	runtime.KeepAlive(mappedModel)
	if err := mappedModel.CloseWeights(); err != nil {
		t.Fatalf("mappedModel.CloseWeights: %v", err)
	}

	unmappedReader := &trackedShardReader{backing: fileBytes}
	unmappedWS, err := NewWeightSource(parsedHdr, unmappedReader, int64(len(fileBytes)))
	if err != nil {
		t.Fatalf("NewWeightSource(unmapped): %v", err)
	}
	unmappedWS.closers = []io.Closer{unmappedReader}

	beforeOwned := readLiveHeapObjectBytes(t)
	ownedModel, err := loadModelQ4KMappedResidentContext(context.Background(), path, nil, func(string) (*WeightSource, error) {
		return unmappedWS, nil
	})
	if err != nil {
		t.Fatalf("unmapped fallback load: %v", err)
	}
	afterOwned := readLiveHeapObjectBytes(t)
	var ownedDelta uint64
	if afterOwned > beforeOwned {
		ownedDelta = afterOwned - beforeOwned
	}
	runtime.KeepAlive(ownedModel)
	if err := ownedModel.CloseWeights(); err != nil {
		t.Fatalf("ownedModel.CloseWeights: %v", err)
	}
	runtime.KeepAlive(pin)

	const maxBookkeepingBytes = 2 << 20
	if mappedDelta > maxBookkeepingBytes {
		t.Fatalf("mapped arm retained %d B on Go heap for %d B of Q4_K weights (want <= %d B bookkeeping, zero full-tensor copy)", mappedDelta, totalQ4KBytes, maxBookkeepingBytes)
	}
	if ownedDelta+maxBookkeepingBytes < totalQ4KBytes {
		t.Fatalf("owned fallback arm retained %d B on Go heap, want >= %d B (within %d B tolerance)", ownedDelta, totalQ4KBytes, maxBookkeepingBytes)
	}
	t.Logf("retained heap witness: raw_q4k_bytes=%d mapped_heap_delta_bytes=%d owned_heap_delta_bytes=%d", totalQ4KBytes, mappedDelta, ownedDelta)
}
