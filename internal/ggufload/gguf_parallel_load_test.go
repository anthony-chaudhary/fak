package ggufload

import (
	"bytes"
	"context"
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"sync"
	"sync/atomic"
	"testing"
	"unsafe"

	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/model"
)

type synthGGUFTensor struct {
	name string
	dims []uint64
	typ  TensorType
	data []byte
}

func writeSynthGGUF(t testing.TB, path string, meta map[string]Value, tensors []synthGGUFTensor) {
	t.Helper()
	var buf bytes.Buffer
	buf.WriteString(Magic)
	_ = binary.Write(&buf, binary.LittleEndian, uint32(Version))
	_ = binary.Write(&buf, binary.LittleEndian, uint64(len(tensors)))
	_ = binary.Write(&buf, binary.LittleEndian, uint64(len(meta)))

	writeStr := func(s string) {
		_ = binary.Write(&buf, binary.LittleEndian, uint64(len(s)))
		buf.WriteString(s)
	}
	for k, v := range meta {
		writeStr(k)
		_ = binary.Write(&buf, binary.LittleEndian, uint32(v.Type))
		switch v.Type {
		case TypeString:
			writeStr(v.Value.(string))
		case TypeUint32:
			_ = binary.Write(&buf, binary.LittleEndian, v.Value.(uint32))
		case TypeUint64:
			_ = binary.Write(&buf, binary.LittleEndian, v.Value.(uint64))
		case TypeFloat32:
			_ = binary.Write(&buf, binary.LittleEndian, v.Value.(float32))
		case TypeBool:
			if v.Value.(bool) {
				buf.WriteByte(1)
			} else {
				buf.WriteByte(0)
			}
		default:
			t.Fatalf("unsupported synth metadata type %d", v.Type)
		}
	}

	const align = uint64(32)
	var relOff uint64
	offsets := make([]uint64, len(tensors))
	for i, ts := range tensors {
		offsets[i] = relOff
		relOff += uint64(len(ts.data))
		if rem := relOff % align; rem != 0 {
			relOff += align - rem
		}
	}

	for i, ts := range tensors {
		writeStr(ts.name)
		_ = binary.Write(&buf, binary.LittleEndian, uint32(len(ts.dims)))
		for _, d := range ts.dims {
			_ = binary.Write(&buf, binary.LittleEndian, d)
		}
		_ = binary.Write(&buf, binary.LittleEndian, uint32(ts.typ))
		_ = binary.Write(&buf, binary.LittleEndian, offsets[i])
	}

	for uint64(buf.Len())%align != 0 {
		buf.WriteByte(0)
	}
	dataStart := buf.Len()
	for i, ts := range tensors {
		wantPos := dataStart + int(offsets[i])
		for buf.Len() < wantPos {
			buf.WriteByte(0)
		}
		buf.Write(ts.data)
	}
	if err := os.WriteFile(path, buf.Bytes(), 0o600); err != nil {
		t.Fatal(err)
	}
}

func synthPattern(n int, seed byte) []byte {
	out := make([]byte, n)
	for i := range out {
		out[i] = byte((int(seed) + i*7) % 251)
	}
	return out
}

func synthF32Bytes(n int, base float32) []byte {
	out := make([]byte, n*4)
	for i := 0; i < n; i++ {
		v := base + float32(i)*0.01
		binary.LittleEndian.PutUint32(out[i*4:(i+1)*4], math.Float32bits(v))
	}
	return out
}

type testBulkSlab struct {
	bytes   int64
	be      compute.Backend
	freed   atomic.Int32
	offsets []int64
	mu      sync.Mutex
}

func (s *testBulkSlab) Bytes() int64 { return s.bytes }

func (s *testBulkSlab) SliceTensor(offset int64, spec model.BulkWeightSpec) compute.Tensor {
	s.mu.Lock()
	s.offsets = append(s.offsets, offset)
	s.mu.Unlock()
	n := 1
	for _, d := range spec.Shape {
		n *= d
	}
	return compute.NewF32(s.be, spec.Shape, make([]float32, n))
}

func (s *testBulkSlab) Free() {
	s.freed.Add(1)
}

type testBulkBackend struct {
	compute.Backend
	mu    sync.Mutex
	slabs []*testBulkSlab
}

func newTestBulkBackend() *testBulkBackend {
	return &testBulkBackend{Backend: compute.Default()}
}

func (b *testBulkBackend) Caps() compute.Caps {
	c := b.Backend.Caps()
	c.DeviceMemory = true
	return c
}

func (b *testBulkBackend) AllocWeightSlab(bytes int64, site string) (model.BulkWeightSlab, error) {
	slab := &testBulkSlab{bytes: bytes, be: b.Backend}
	b.mu.Lock()
	b.slabs = append(b.slabs, slab)
	b.mu.Unlock()
	return slab, nil
}

func TestParallelGGUFReaderSinglePassAndOffsetSorted(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "multi.gguf")
	tensors := []synthGGUFTensor{
		{name: "z_tensor", dims: []uint64{64, 32}, typ: TensorF32, data: synthF32Bytes(64*32, 1.0)},
		{name: "a_q4k", dims: []uint64{256, 8}, typ: TensorQ4_K, data: synthPattern(8*blockQ4KBytes, 11)},
		{name: "m_q8", dims: []uint64{32, 16}, typ: TensorQ8_0, data: synthPattern(16*blockQ8_0Bytes, 29)},
		{name: "b_large", dims: []uint64{128, 64}, typ: TensorF32, data: synthF32Bytes(128*64, 2.0)},
	}
	meta := map[string]Value{
		"general.architecture": {Type: TypeString, Value: "llama"},
	}
	writeSynthGGUF(t, path, meta, tensors)

	ws, err := OpenWeights(path)
	if err != nil {
		t.Fatalf("OpenWeights: %v", err)
	}
	defer ws.Close()

	for _, cfg := range []ParallelGGUFConfig{
		{Concurrency: 1, ChunkSize: 4096, UseDirectIO: false, Fadvise: true},
		{Concurrency: 4, ChunkSize: 4096, UseDirectIO: false, Fadvise: true},
		{Concurrency: 4, ChunkSize: 8192, UseDirectIO: true, Fadvise: false},
	} {
		pr, err := OpenParallelGGUFReader(path, cfg)
		if err != nil {
			t.Fatalf("OpenParallelGGUFReader(%+v): %v", cfg, err)
		}
		spans := pr.OffsetSortedSpans()
		if len(spans) != len(tensors) {
			pr.Close()
			t.Fatalf("spans=%d want %d", len(spans), len(tensors))
		}
		for i := 1; i < len(spans); i++ {
			if spans[i].FileOffset < spans[i-1].FileOffset {
				pr.Close()
				t.Fatalf("spans not sorted by FileOffset at %d: %d < %d", i, spans[i].FileOffset, spans[i-1].FileOffset)
			}
		}

		names := []string{"b_large", "z_tensor", "m_q8", "a_q4k"}
		dsts := make([][]byte, len(names))
		for i, name := range names {
			sp, ok := pr.TensorSpan(name)
			if !ok {
				pr.Close()
				t.Fatalf("TensorSpan(%s) missing", name)
			}
			dsts[i] = AllocAlignedBuffer(int(sp.ByteLen), directIOBlockAlign)
		}
		if err := pr.ReadTensorsInto(names, dsts); err != nil {
			pr.Close()
			t.Fatalf("ReadTensorsInto: %v", err)
		}
		for i, name := range names {
			want, _, err := ws.TensorBytes(name)
			if err != nil {
				pr.Close()
				t.Fatalf("ws.TensorBytes(%s): %v", name, err)
			}
			if !bytes.Equal(want, dsts[i]) {
				pr.Close()
				t.Fatalf("ReadTensorsInto(%s) mismatch", name)
			}
			single := make([]byte, len(want))
			if _, err := pr.ReadTensorInto(name, single); err != nil {
				pr.Close()
				t.Fatalf("ReadTensorInto(%s): %v", name, err)
			}
			if !bytes.Equal(want, single) {
				pr.Close()
				t.Fatalf("ReadTensorInto(%s) mismatch", name)
			}
		}
		if err := pr.Close(); err != nil {
			t.Fatalf("Close: %v", err)
		}
	}
}

func TestParallelGGUFDirectIOAlignmentAndFallback(t *testing.T) {
	for _, size := range []int{1, 37, 4096, 65536} {
		buf := AllocAlignedBuffer(size, directIOBlockAlign)
		if len(buf) != size {
			t.Fatalf("AllocAlignedBuffer(%d) len=%d", size, len(buf))
		}
		if uintptr(unsafe.Pointer(&buf[0]))&uintptr(directIOBlockAlign-1) != 0 {
			t.Fatalf("AllocAlignedBuffer(%d) not 4096-aligned", size)
		}
		if !isPtrAligned(buf, directIOBlockAlign) {
			t.Fatalf("isPtrAligned(%d)=false", size)
		}
	}
	if runtime.GOOS == "linux" && !directIOAvailable() {
		t.Fatal("expected directIOAvailable=true on linux")
	}
	if runtime.GOOS != "linux" && directIOAvailable() {
		t.Fatal("expected directIOAvailable=false on non-linux")
	}

	dir := t.TempDir()
	path := filepath.Join(dir, "unaligned.gguf")
	payload := synthPattern(13579, 5)
	writeSynthGGUF(t, path, map[string]Value{
		"general.architecture": {Type: TypeString, Value: "llama"},
	}, []synthGGUFTensor{
		{name: "odd_f32", dims: []uint64{uint64(len(payload) / 4)}, typ: TensorF32, data: payload[:(len(payload)/4)*4]},
	})

	pr, err := OpenParallelGGUFReader(path, ParallelGGUFConfig{
		Concurrency: 2,
		ChunkSize:   4096,
		UseDirectIO: true,
		Fadvise:     false,
	})
	if err != nil {
		t.Fatalf("OpenParallelGGUFReader: %v", err)
	}
	defer pr.Close()

	sp, ok := pr.TensorSpan("odd_f32")
	if !ok {
		t.Fatal("odd_f32 missing")
	}
	unalignedDst := make([]byte, sp.ByteLen+7)[3 : 3+sp.ByteLen]
	n, err := pr.ReadAt(unalignedDst, sp.FileOffset)
	if err != nil || int64(n) != sp.ByteLen {
		t.Fatalf("ReadAt n=%d err=%v", n, err)
	}
	if !bytes.Equal(unalignedDst, payload[:sp.ByteLen]) {
		t.Fatal("unaligned ReadAt payload mismatch")
	}
}

func TestParallelGGUFStreamTensorsPinnedRing(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "stream.gguf")
	t0 := synthPattern(12288, 3)
	t1 := synthPattern(16384, 9)
	writeSynthGGUF(t, path, map[string]Value{
		"general.architecture": {Type: TypeString, Value: "llama"},
	}, []synthGGUFTensor{
		{name: "w0", dims: []uint64{3072}, typ: TensorF32, data: t0},
		{name: "w1", dims: []uint64{4096}, typ: TensorF32, data: t1},
	})

	pr, err := OpenParallelGGUFReader(path, ParallelGGUFConfig{
		Concurrency: 4,
		ChunkSize:   4096,
		UseDirectIO: true,
		Fadvise:     false,
	})
	if err != nil {
		t.Fatalf("OpenParallelGGUFReader: %v", err)
	}
	defer pr.Close()

	ring := compute.NewPinnedSlotRing(compute.CUDAPinnedRingConfig{
		Slots:        4,
		SlotCapBytes: 1 << 20,
		Streams:      2,
		MaxTotal:     8 << 20,
	})
	alloc := NewPinnedRingChunkAllocator(ring)

	got := map[string][]byte{
		"w0": make([]byte, len(t0)),
		"w1": make([]byte, len(t1)),
	}
	var mu sync.Mutex
	var chunks int
	err = pr.StreamTensors(context.Background(), nil, alloc, func(ch GGUFStreamChunk) error {
		mu.Lock()
		copy(got[ch.Tensor.Name][ch.Offset:ch.Offset+int64(len(ch.Data))], ch.Data)
		chunks++
		mu.Unlock()
		return nil
	})
	if err != nil {
		t.Fatalf("StreamTensors: %v", err)
	}
	if chunks != 7 {
		t.Fatalf("chunks=%d want 7", chunks)
	}
	if !bytes.Equal(got["w0"], t0) || !bytes.Equal(got["w1"], t1) {
		t.Fatal("streamed bytes mismatch")
	}
	_, issued, recycled := ring.Stats()
	if issued == 0 || issued != recycled {
		t.Fatalf("pinned ring stats issued=%d recycled=%d", issued, recycled)
	}
}

func TestParallelGGUFBulkArenaPackingAndStaging(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "arena.gguf")
	tensors := []synthGGUFTensor{
		{name: "t0", dims: []uint64{128}, typ: TensorF32, data: synthF32Bytes(128, 1)},
		{name: "t1", dims: []uint64{100}, typ: TensorF32, data: synthF32Bytes(100, 2)},
		{name: "t2", dims: []uint64{256}, typ: TensorF32, data: synthF32Bytes(256, 3)},
	}
	writeSynthGGUF(t, path, map[string]Value{
		"general.architecture": {Type: TypeString, Value: "llama"},
	}, tensors)

	pr, err := OpenParallelGGUFReader(path, ParallelGGUFConfig{Concurrency: 2, ChunkSize: 4096})
	if err != nil {
		t.Fatalf("OpenParallelGGUFReader: %v", err)
	}
	defer pr.Close()

	spans := pr.OffsetSortedSpans()
	plans := PlanGGUFBulkArena(spans, 256, 1280)
	if len(plans) != 2 {
		t.Fatalf("plans=%d want 2", len(plans))
	}
	if plans[0].TotalBytes != 1024 || len(plans[0].Entries) != 2 {
		t.Fatalf("plan[0]=%+v want 1024 bytes, 2 entries", plans[0])
	}
	if plans[0].Entries[1].Offset != 512 {
		t.Fatalf("plan[0].Entries[1].Offset=%d want 512", plans[0].Entries[1].Offset)
	}
	if plans[1].TotalBytes != 1024 || len(plans[1].Entries) != 1 {
		t.Fatalf("plan[1]=%+v want 1024 bytes, 1 entry", plans[1])
	}

	m := &model.Model{}
	be := newTestBulkBackend()
	staged, err := StageGGUFBulkWeights(m, be, pr, []string{"t0", "t1", "t2"}, nil)
	if err != nil {
		t.Fatalf("StageGGUFBulkWeights: %v", err)
	}
	if len(staged) != 3 {
		t.Fatalf("staged=%d want 3", len(staged))
	}
	if len(be.slabs) != 1 {
		t.Fatalf("slabs=%d want 1 coalesced slab", len(be.slabs))
	}
	if err := m.CloseWeights(); err != nil {
		t.Fatalf("CloseWeights: %v", err)
	}
	if got := be.slabs[0].freed.Load(); got != 1 {
		t.Fatalf("slab freed=%d want 1", got)
	}
}

func TestParallelGGUFOpenWeightsAndSplitShards(t *testing.T) {
	dir := t.TempDir()
	shard1 := filepath.Join(dir, "ds41-00001-of-00002.gguf")
	shard2 := filepath.Join(dir, "ds41-00002-of-00002.gguf")
	w1 := synthF32Bytes(64, 1.0)
	w2 := synthF32Bytes(64, 2.0)

	writeSynthGGUF(t, shard1, map[string]Value{
		"general.architecture": {Type: TypeString, Value: "deepseek41"},
		"split.no":             {Type: TypeUint32, Value: uint32(0)},
		"split.count":          {Type: TypeUint32, Value: uint32(2)},
	}, []synthGGUFTensor{
		{name: "token_embd.weight", dims: []uint64{8, 8}, typ: TensorF32, data: w1},
	})
	writeSynthGGUF(t, shard2, map[string]Value{
		"split.no":    {Type: TypeUint32, Value: uint32(1)},
		"split.count": {Type: TypeUint32, Value: uint32(2)},
	}, []synthGGUFTensor{
		{name: "output_norm.weight", dims: []uint64{64}, typ: TensorF32, data: w2},
	})

	ws, err := OpenDeepSeek41WeightsParallel(shard2, ParallelGGUFConfig{
		Concurrency: 2,
		ChunkSize:   4096,
		UseDirectIO: true,
	})
	if err != nil {
		t.Fatalf("OpenDeepSeek41WeightsParallel: %v", err)
	}
	defer ws.Close()

	if len(ws.ParallelReaders()) != 2 {
		t.Fatalf("ParallelReaders=%d want 2", len(ws.ParallelReaders()))
	}
	got1, _, err := ws.TensorBytes("token_embd.weight")
	if err != nil || !bytes.Equal(got1, w1) {
		t.Fatalf("token_embd mismatch err=%v", err)
	}
	got2, _, err := ws.TensorBytes("output_norm.weight")
	if err != nil || !bytes.Equal(got2, w2) {
		t.Fatalf("output_norm mismatch err=%v", err)
	}

	m := &model.Model{}
	be := newTestBulkBackend()
	staged, err := StageDeepSeek41BulkWeights(ws, m, be, []string{"token_embd.weight", "output_norm.weight"}, nil)
	if err != nil {
		t.Fatalf("StageDeepSeek41BulkWeights: %v", err)
	}
	if len(staged) != 2 || len(be.slabs) != 1 {
		t.Fatalf("staged=%d slabs=%d", len(staged), len(be.slabs))
	}
	if err := m.CloseWeights(); err != nil {
		t.Fatalf("CloseWeights: %v", err)
	}

	wsFast, err := OpenWeightsFast(shard1)
	if err != nil {
		t.Fatalf("OpenWeightsFast: %v", err)
	}
	defer wsFast.Close()
	if !ggufMmapResolved() && wsFast.ParallelReader() == nil {
		t.Fatal("expected OpenWeightsFast to attach ParallelGGUFReader")
	}
}

func BenchmarkParallelGGUFRead(b *testing.B) {
	dir := b.TempDir()
	path := filepath.Join(dir, "bench.gguf")
	const tensorBytes = 1 << 20
	tensors := make([]synthGGUFTensor, 8)
	names := make([]string, len(tensors))
	for i := range tensors {
		name := "blk." + string(rune('0'+i)) + ".weight"
		names[i] = name
		tensors[i] = synthGGUFTensor{
			name: name,
			dims: []uint64{tensorBytes / 4},
			typ:  TensorF32,
			data: synthPattern(tensorBytes, byte(i+1)),
		}
	}
	writeSynthGGUF(b, path, map[string]Value{
		"general.architecture": {Type: TypeString, Value: "llama"},
	}, tensors)

	dsts := make([][]byte, len(tensors))
	for i := range dsts {
		dsts[i] = AllocAlignedBuffer(tensorBytes, directIOBlockAlign)
	}

	for _, conc := range []int{1, 4} {
		label := "conc=1"
		if conc == 4 {
			label = "conc=4"
		}
		b.Run(label, func(b *testing.B) {
			pr, err := OpenParallelGGUFReader(path, ParallelGGUFConfig{
				Concurrency: conc,
				ChunkSize:   256 << 10,
				UseDirectIO: false,
				Fadvise:     true,
			})
			if err != nil {
				b.Fatalf("OpenParallelGGUFReader: %v", err)
			}
			defer pr.Close()
			b.SetBytes(int64(len(tensors) * tensorBytes))
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if err := pr.ReadTensorsInto(names, dsts); err != nil {
					b.Fatalf("ReadTensorsInto: %v", err)
				}
			}
		})
	}
}
