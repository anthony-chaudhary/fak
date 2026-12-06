package model

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"testing"
	"unsafe"
)

func TestParallelLoadParity(t *testing.T) {
	path, cfg := writeSingleFileSafetensors(t)
	baseModel, err := LoadSafetensors(path, cfg)
	if err != nil {
		t.Fatalf("LoadSafetensors: %v", err)
	}

	configs := []ParallelLoadConfig{
		{Concurrency: 1, ChunkSize: 4096, UseDirectIO: false, Fadvise: true},
		{Concurrency: 4, ChunkSize: 4096, UseDirectIO: false, Fadvise: true},
		{Concurrency: 4, ChunkSize: 16 << 20, UseDirectIO: true, Fadvise: false},
	}
	for i, pcfg := range configs {
		parModel, err := LoadSafetensorsParallel(path, cfg, pcfg)
		if err != nil {
			t.Fatalf("config[%d] LoadSafetensorsParallel: %v", i, err)
		}
		if len(parModel.manifest) != len(baseModel.manifest) {
			t.Fatalf("config[%d] manifest len %d != %d", i, len(parModel.manifest), len(baseModel.manifest))
		}
		for name, bm := range baseModel.manifest {
			pm, ok := parModel.manifest[name]
			if !ok {
				t.Fatalf("config[%d] missing tensor %s", i, name)
			}
			if !reflect.DeepEqual(bm.Shape, pm.Shape) || bm.Dtype != pm.Dtype || bm.Nbytes != pm.Nbytes {
				t.Fatalf("config[%d] meta mismatch for %s: %+v vs %+v", i, name, bm, pm)
			}
		}
		if !bytes.Equal(baseModel.raw, parModel.raw) {
			t.Fatalf("config[%d] raw bytes mismatch: %d vs %d", i, len(baseModel.raw), len(parModel.raw))
		}
	}
}

func TestParallelLoadReaderTensorsAndRanges(t *testing.T) {
	path, _ := writeSingleFileSafetensors(t)
	sf, err := openSafetensorsFileReadAt(path)
	if err != nil {
		t.Fatalf("openSafetensorsFileReadAt: %v", err)
	}
	defer sf.Close()

	pr, err := OpenParallelSafetensorsReader(path, ParallelLoadConfig{
		Concurrency: 4,
		ChunkSize:   4096,
		UseDirectIO: true,
		Fadvise:     true,
	})
	if err != nil {
		t.Fatalf("OpenParallelSafetensorsReader: %v", err)
	}
	defer pr.Close()

	if pr.DataBase() != sf.dataBase || pr.FileSize() != sf.size {
		t.Fatalf("header bounds mismatch: (%d,%d) vs (%d,%d)", pr.DataBase(), pr.FileSize(), sf.dataBase, sf.size)
	}

	names := pr.TensorNames()
	if len(names) == 0 {
		t.Fatal("no tensors found")
	}

	dataBuf := AllocAlignedBuffer(int(pr.FileSize()-pr.DataBase()), directIOBlockAlign)
	if err := pr.ReadDataInto(dataBuf); err != nil {
		t.Fatalf("ReadDataInto: %v", err)
	}

	var ranges []Range
	rangeDsts := make([][]byte, len(names))
	wantBytes := make([][]byte, len(names))
	for i, name := range names {
		e, ok := pr.TensorEntry(name)
		if !ok {
			t.Fatalf("TensorEntry(%s) missing", name)
		}
		start, end, err := safetensorsDataBounds(sf.dataBase, sf.size, e)
		if err != nil {
			t.Fatalf("bounds(%s): %v", name, err)
		}
		want, err := sf.tensorBytes(e)
		if err != nil {
			t.Fatalf("sf.tensorBytes(%s): %v", name, err)
		}
		wantBytes[i] = want

		gotSingle := AllocAlignedBuffer(len(want), directIOBlockAlign)
		if _, err := pr.ReadTensorInto(name, gotSingle); err != nil {
			t.Fatalf("ReadTensorInto(%s): %v", name, err)
		}
		if !bytes.Equal(want, gotSingle) {
			t.Fatalf("ReadTensorInto(%s) byte mismatch", name)
		}
		relStart := e.DataOffsets[0]
		relEnd := e.DataOffsets[1]
		if !bytes.Equal(want, dataBuf[relStart:relEnd]) {
			t.Fatalf("ReadDataInto(%s) byte mismatch", name)
		}
		rangeDsts[i] = AllocAlignedBuffer(int(end-start), directIOBlockAlign)
		ranges = append(ranges, Range{Offset: start, Dst: rangeDsts[i]})
	}

	if err := pr.ReadRangesInto(ranges); err != nil {
		t.Fatalf("ReadRangesInto: %v", err)
	}
	for i, name := range names {
		if !bytes.Equal(wantBytes[i], rangeDsts[i]) {
			t.Fatalf("ReadRangesInto(%s) byte mismatch", name)
		}
	}
}

func TestParallelLoadDirParity(t *testing.T) {
	dir := t.TempDir()
	const H, I, V = 64, 96, 32
	cfg := Config{
		HiddenSize: H, NumLayers: 1, NumHeads: 4, NumKVHeads: 2, HeadDim: 16,
		IntermediateSize: I, VocabSize: V, RMSNormEps: 1e-5, RopeTheta: 10000,
		TieWordEmbeddings: true,
	}
	nH, nKV, hd := cfg.NumHeads, cfg.NumKVHeads, cfg.HeadDim
	shard1 := []stTensor{
		{"model.embed_tokens.weight", []int{V, H}, rampF32(V*H, 1)},
		{"model.layers.0.self_attn.q_proj.weight", []int{nH * hd, H}, rampF32(nH*hd*H, 2)},
		{"model.layers.0.self_attn.k_proj.weight", []int{nKV * hd, H}, rampF32(nKV*hd*H, 3)},
		{"model.layers.0.self_attn.v_proj.weight", []int{nKV * hd, H}, rampF32(nKV*hd*H, 4)},
		{"model.layers.0.self_attn.o_proj.weight", []int{H, nH * hd}, rampF32(H*nH*hd, 5)},
	}
	shard2 := []stTensor{
		{"model.layers.0.mlp.gate_proj.weight", []int{I, H}, rampF32(I*H, 6)},
		{"model.layers.0.mlp.up_proj.weight", []int{I, H}, rampF32(I*H, 7)},
		{"model.layers.0.mlp.down_proj.weight", []int{H, I}, rampF32(H*I, 8)},
		{"model.layers.0.input_layernorm.weight", []int{H}, ones(H)},
		{"model.layers.0.post_attention_layernorm.weight", []int{H}, ones(H)},
		{"model.norm.weight", []int{H}, ones(H)},
	}
	writeSafetensorsShard(t, filepath.Join(dir, "model-00001-of-00002.safetensors"), shard1)
	writeSafetensorsShard(t, filepath.Join(dir, "model-00002-of-00002.safetensors"), shard2)
	weightMap := map[string]string{}
	for _, ts := range shard1 {
		weightMap[ts.name] = "model-00001-of-00002.safetensors"
	}
	for _, ts := range shard2 {
		weightMap[ts.name] = "model-00002-of-00002.safetensors"
	}
	idxBytes, err := json.Marshal(map[string]any{"weight_map": weightMap})
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "model.safetensors.index.json"), idxBytes, 0o600); err != nil {
		t.Fatal(err)
	}

	want, err := LoadSafetensorsDir(dir, cfg)
	if err != nil {
		t.Fatalf("LoadSafetensorsDir: %v", err)
	}
	got, err := LoadSafetensorsDirParallel(dir, cfg, DefaultParallelLoadConfig())
	if err != nil {
		t.Fatalf("LoadSafetensorsDirParallel: %v", err)
	}
	if !bytes.Equal(want.raw, got.raw) {
		t.Fatalf("sharded dir raw mismatch: %d vs %d", len(want.raw), len(got.raw))
	}
}

func TestDirectIOHelpers(t *testing.T) {
	for _, size := range []int{1, 64, 4096, 65536} {
		buf := AllocAlignedBuffer(size, 4096)
		if len(buf) != size {
			t.Fatalf("AllocAlignedBuffer(%d) len=%d", size, len(buf))
		}
		if uintptr(unsafe.Pointer(&buf[0]))&4095 != 0 {
			t.Fatalf("AllocAlignedBuffer(%d) not 4096-aligned", size)
		}
		if !isPtrAligned(buf, 4096) {
			t.Fatalf("isPtrAligned(%d) false", size)
		}
	}
	if runtime.GOOS == "linux" && !directIOAvailable() {
		t.Fatal("expected directIOAvailable=true on linux")
	}
	if runtime.GOOS != "linux" && directIOAvailable() {
		t.Fatal("expected directIOAvailable=false on non-linux")
	}
	path, _ := writeSingleFileSafetensors(t)
	f, sz, _, err := openDirectIO(path)
	if err != nil {
		t.Fatalf("openDirectIO: %v", err)
	}
	defer f.Close()
	if sz <= 0 {
		t.Fatalf("openDirectIO size=%d", sz)
	}
	if err := fadviseWillNeed(f, 0, sz); err != nil {
		t.Fatalf("fadviseWillNeed: %v", err)
	}
	if err := adviseMmapWillNeed(nil); err != nil {
		t.Fatalf("adviseMmapWillNeed(nil): %v", err)
	}
	if err := adviseMmapHugepage(nil); err != nil {
		t.Fatalf("adviseMmapHugepage(nil): %v", err)
	}
}

func TestParallelSafetensorsDefaultToggleAndStreamRangeIntoSlots(t *testing.T) {
	prevEnabled := DefaultParallelSafetensorsEnabled(nil)
	prevCfg := ActiveParallelLoadConfig(nil)
	t.Cleanup(func() {
		SetDefaultParallelSafetensorsLoad(prevEnabled, prevCfg)
	})

	env := map[string]string{
		"FAK_SAFETENSORS_CONCURRENCY": "6",
		"FAK_SAFETENSORS_CHUNK_MB":    "8",
		"FAK_SAFETENSORS_DIRECT_IO":   "0",
	}
	resolved := ResolveParallelLoadConfig(func(k string) string { return env[k] })
	if resolved.Concurrency != 6 || resolved.ChunkSize != 8<<20 || resolved.UseDirectIO {
		t.Fatalf("unexpected resolved parallel config: %+v", resolved)
	}

	SetDefaultParallelSafetensorsLoad(true, resolved)
	if !DefaultParallelSafetensorsEnabled(func(string) string { return "" }) {
		t.Fatal("expected DefaultParallelSafetensorsEnabled=true")
	}
	if DefaultParallelSafetensorsEnabled(func(k string) string {
		if k == "FAK_SAFETENSORS_PARALLEL" {
			return "0"
		}
		return ""
	}) {
		t.Fatal("expected FAK_SAFETENSORS_PARALLEL=0 to disable default parallel load")
	}
	if DefaultParallelSafetensorsEnabled(func(k string) string {
		if k == "FAK_CUDA_FAST_BOOT" {
			return "off"
		}
		return ""
	}) {
		t.Fatal("expected FAK_CUDA_FAST_BOOT=off to disable default parallel load")
	}

	path, cfg := writeSingleFileSafetensors(t)
	mPar, err := LoadSafetensors(path, cfg)
	if err != nil {
		t.Fatalf("LoadSafetensors with parallel default: %v", err)
	}
	SetDefaultParallelSafetensorsLoad(false, ParallelLoadConfig{})
	mLeg, err := LoadSafetensors(path, cfg)
	if err != nil {
		t.Fatalf("LoadSafetensors legacy: %v", err)
	}
	if !bytes.Equal(mPar.raw, mLeg.raw) {
		t.Fatalf("default parallel vs legacy raw mismatch: %d vs %d", len(mPar.raw), len(mLeg.raw))
	}

	pr, err := OpenParallelSafetensorsReader(path, ParallelLoadConfig{
		Concurrency: 2,
		ChunkSize:   4096,
		UseDirectIO: true,
	})
	if err != nil {
		t.Fatalf("OpenParallelSafetensorsReader: %v", err)
	}
	defer pr.Close()

	dataLen := pr.FileSize() - pr.DataBase()
	want := AllocAlignedBuffer(int(dataLen), directIOBlockAlign)
	if err := pr.ReadDataInto(want); err != nil {
		t.Fatalf("ReadDataInto: %v", err)
	}

	var streamed []byte
	chunks := 0
	slotBuf := make([]byte, 4096)
	err = pr.StreamRangeIntoSlots(pr.DataBase(), dataLen, 4096, func(n int) ([]byte, func(int) error, func(), error) {
		chunks++
		return slotBuf[:n], func(written int) error {
			streamed = append(streamed, slotBuf[:written]...)
			return nil
		}, func() {}, nil
	})
	if err != nil {
		t.Fatalf("StreamRangeIntoSlots: %v", err)
	}
	if chunks < 2 {
		t.Fatalf("expected multi-chunk stream, got %d chunks", chunks)
	}
	if !bytes.Equal(want, streamed) {
		t.Fatalf("StreamRangeIntoSlots byte mismatch: got %d want %d", len(streamed), len(want))
	}
}

func writeBenchSafetensors(b *testing.B, payloadBytes int) string {
	b.Helper()
	path := filepath.Join(b.TempDir(), "bench.safetensors")
	numTensors := 16
	perTensor := payloadBytes / numTensors
	perTensor &^= 3
	hdrMap := make(map[string]map[string]any, numTensors)
	off := 0
	for i := 0; i < numTensors; i++ {
		name := fmt.Sprintf("model.layers.%d.weight", i)
		hdrMap[name] = map[string]any{
			"dtype":        "F32",
			"shape":        []int{perTensor / 4},
			"data_offsets": []int{off, off + perTensor},
		}
		off += perTensor
	}
	hdrBytes, err := json.Marshal(hdrMap)
	if err != nil {
		b.Fatal(err)
	}
	var lenBuf [8]byte
	binary.LittleEndian.PutUint64(lenBuf[:], uint64(len(hdrBytes)))
	f, err := os.Create(path)
	if err != nil {
		b.Fatal(err)
	}
	if _, err := f.Write(lenBuf[:]); err != nil {
		_ = f.Close()
		b.Fatal(err)
	}
	if _, err := f.Write(hdrBytes); err != nil {
		_ = f.Close()
		b.Fatal(err)
	}
	chunk := make([]byte, 1<<20)
	for i := range chunk {
		chunk[i] = byte(i)
	}
	rem := off
	for rem > 0 {
		n := len(chunk)
		if n > rem {
			n = rem
		}
		if _, err := f.Write(chunk[:n]); err != nil {
			_ = f.Close()
			b.Fatal(err)
		}
		rem -= n
	}
	if err := f.Close(); err != nil {
		b.Fatal(err)
	}
	return path
}

func BenchmarkSafetensorsParallelLoad(b *testing.B) {
	const payloadSize = 64 << 20
	path := writeBenchSafetensors(b, payloadSize)

	b.Run("baseline-readat-per-tensor", func(b *testing.B) {
		b.SetBytes(payloadSize)
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			sf, err := openSafetensorsFileReadAt(path)
			if err != nil {
				b.Fatal(err)
			}
			for _, name := range safetensorsTensorNames(sf.hdr) {
				var e stEntry
				if err := json.Unmarshal(sf.hdr[name], &e); err != nil {
					b.Fatal(err)
				}
				if _, err := sf.tensorBytes(e); err != nil {
					b.Fatal(err)
				}
			}
			_ = sf.Close()
		}
	})

	b.Run("parallel-chunked-aligned-buffer", func(b *testing.B) {
		dst := AllocAlignedBuffer(payloadSize, directIOBlockAlign)
		pcfg := ParallelLoadConfig{
			Concurrency: 8,
			ChunkSize:   8 << 20,
			UseDirectIO: false,
			Fadvise:     true,
		}
		b.SetBytes(payloadSize)
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			pr, err := OpenParallelSafetensorsReader(path, pcfg)
			if err != nil {
				b.Fatal(err)
			}
			if err := pr.ReadDataInto(dst); err != nil {
				_ = pr.Close()
				b.Fatal(err)
			}
			_ = pr.Close()
		}
	})
}

func BenchmarkSafetensorsHeaderParse(b *testing.B) {
	hdrMap := make(map[string]map[string]any, 1024)
	off := 0
	for i := 0; i < 1024; i++ {
		name := fmt.Sprintf("model.layers.%d.self_attn.q_proj.weight", i)
		hdrMap[name] = map[string]any{
			"dtype":        "BF16",
			"shape":        []int{4096, 4096},
			"data_offsets": []int{off, off + 33554432},
		}
		off += 33554432
	}
	raw, err := json.Marshal(hdrMap)
	if err != nil {
		b.Fatal(err)
	}
	b.SetBytes(int64(len(raw)))
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		var out map[string]json.RawMessage
		if err := unmarshalUniqueJSON(raw, &out); err != nil {
			b.Fatal(err)
		}
	}
}
