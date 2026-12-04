package ggufload

import (
	"bytes"
	"encoding/binary"
	"errors"
	"os"
	"path/filepath"
	"sync/atomic"
	"syscall"
	"testing"
	"time"
	"unsafe"

	"github.com/anthony-chaudhary/fak/internal/model"
)

func makeTestSlabItemsFromShards(t *testing.T) ([]inkling2SlabUploadItem, []inkling2MappedShard, int64) {
	t.Helper()
	dir := t.TempDir()

	q3kBytes := 4 * 110
	q4kBytes := 2 * 144
	q80Rows, q80Cols := 8, 64
	q80Bytes := (q80Rows * q80Cols / 32) * 34
	iq4nlRows, iq4nlCols := 4, 32
	iq4nlBytes := (iq4nlRows * iq4nlCols / 32) * 18
	f16Rows, f16Cols := 16, 32
	f16Bytes := f16Rows * f16Cols * 2

	shard1 := make([]byte, q3kBytes+q4kBytes+q80Bytes)
	for i := range shard1 {
		shard1[i] = byte((i*37 + 13) & 0xff)
	}
	shard2 := make([]byte, iq4nlBytes+f16Bytes)
	for i := 0; i < iq4nlBytes; i++ {
		shard2[i] = byte((i*19 + 7) & 0xff)
	}
	for i := 0; i < f16Rows*f16Cols; i++ {
		off := iq4nlBytes + i*2
		binary.LittleEndian.PutUint16(shard2[off:off+2], uint16(0x3c00+(i%7)))
	}

	p1 := filepath.Join(dir, "shard-00001-of-00002.gguf")
	p2 := filepath.Join(dir, "shard-00002-of-00002.gguf")
	if err := os.WriteFile(p1, shard1, 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(p2, shard2, 0o600); err != nil {
		t.Fatal(err)
	}
	shards := []inkling2MappedShard{
		{data: shard1, path: p1},
		{data: shard2, path: p2},
	}

	rawItems := []inkling2SlabUploadItem{
		{
			exps: &inkling2QuantExperts{
				typ: TensorQ3_K, raw: shard1[0:q3kBytes], experts: 4, rows: 1, cols: 256,
			},
		},
		{
			mat: &inkling2QuantMatrix{
				name: "blk.0.attn_q.weight", typ: TensorQ4_K, raw: shard1[q3kBytes : q3kBytes+q4kBytes], rows: 2, cols: 256, rowBytes: 144,
			},
		},
		{
			mat: &inkling2QuantMatrix{
				name: "blk.0.attn_k.weight", typ: TensorQ8_0, raw: shard1[q3kBytes+q4kBytes:], rows: q80Rows, cols: q80Cols, rowBytes: (q80Cols / 32) * 34,
			},
		},
		{
			mat: &inkling2QuantMatrix{
				name: "blk.0.attn_v.weight", typ: TensorIQ4_NL, raw: shard2[0:iq4nlBytes], rows: iq4nlRows, cols: iq4nlCols, rowBytes: (iq4nlCols / 32) * 18,
			},
		},
		{
			mat: &inkling2QuantMatrix{
				name: "blk.0.attn_o.weight", typ: TensorF16, raw: shard2[iq4nlBytes:], rows: f16Rows, cols: f16Cols, rowBytes: f16Cols * 2,
			},
		},
	}

	var totalBytes int64
	for i := range rawItems {
		it := &rawItems[i]
		var p inkling2PreparedSlabPayload
		var err error
		if it.exps != nil {
			p, err = prepareInkling2SlabPayload(it.exps.typ, it.exps.raw, it.exps.experts*it.exps.rows, it.exps.cols)
		} else {
			p, err = prepareInkling2SlabPayload(it.mat.typ, it.mat.raw, it.mat.rows, it.mat.cols)
		}
		if err != nil {
			t.Fatalf("prepare item %d: %v", i, err)
		}
		it.entry = p.entry
		it.entry.Offset = totalBytes
		it.entry.Bytes = int64(len(p.mainBytes))
		totalBytes = align256(totalBytes + it.entry.Bytes)
		if len(p.scaleBytes) > 0 {
			it.entry.ScaleOffset = totalBytes
			it.entry.ScaleBytes = int64(len(p.scaleBytes))
			totalBytes = align256(totalBytes + it.entry.ScaleBytes)
		}
	}
	return rawItems, shards, totalBytes
}

func TestInkling2ParUploadByteIdenticalVsSerial(t *testing.T) {
	items, shards, totalBytes := makeTestSlabItemsFromShards(t)

	serialBE := newFakeVMMSlabBackend(64<<20, 64<<20)
	serialBase, _, _, err := serialBE.CreateVMMSlab(totalBytes)
	if err != nil {
		t.Fatal(err)
	}
	for _, it := range items {
		var p inkling2PreparedSlabPayload
		if it.exps != nil {
			p, err = prepareInkling2SlabPayload(it.exps.typ, it.exps.raw, it.exps.experts*it.exps.rows, it.exps.cols)
		} else {
			p, err = prepareInkling2SlabPayload(it.mat.typ, it.mat.raw, it.mat.rows, it.mat.cols)
		}
		if err != nil {
			t.Fatal(err)
		}
		if len(p.mainBytes) > 0 {
			if err := serialBE.CopyToVMMSlab(unsafe.Add(serialBase, it.entry.Offset), p.mainBytes); err != nil {
				t.Fatal(err)
			}
		}
		if len(p.scaleBytes) > 0 {
			if err := serialBE.CopyToVMMSlab(unsafe.Add(serialBase, it.entry.ScaleOffset), p.scaleBytes); err != nil {
				t.Fatal(err)
			}
		}
	}

	parBE := newFakeVMMSlabBackend(64<<20, 64<<20)
	parBase, _, _, err := parBE.CreateVMMSlab(totalBytes)
	if err != nil {
		t.Fatal(err)
	}
	if err := uploadInkling2VMMSlabParallel(parBE, parBase, items, shards); err != nil {
		t.Fatalf("uploadInkling2VMMSlabParallel: %v", err)
	}

	if !bytes.Equal(serialBE.slabBuf, parBE.slabBuf) {
		t.Fatalf("parallel slab bytes differ from serial load")
	}
	if serialBE.copyCalls != parBE.copyCalls || serialBE.copiedBytes != parBE.copiedBytes {
		t.Fatalf("copy stats mismatch: serial=(%d,%d) parallel=(%d,%d)",
			serialBE.copyCalls, serialBE.copiedBytes, parBE.copyCalls, parBE.copiedBytes)
	}
}

func TestInkling2ParUploadBoundsConcurrencyAndHeap(t *testing.T) {
	const (
		numNormal = 20
		rows      = 32
		cols      = 128
		ringSlots = 4
		maxBudget = int64(10000)
	)
	q80Bytes := (rows * cols / 32) * 34
	bigRows := 128
	bigBytes := (bigRows * cols / 32) * 34

	items := make([]inkling2SlabUploadItem, 0, numNormal+1)
	for i := 0; i < numNormal; i++ {
		raw := make([]byte, q80Bytes)
		for j := range raw {
			raw[j] = byte((i + j) & 0xff)
		}
		p, err := prepareInkling2SlabPayload(TensorQ8_0, raw, rows, cols)
		if err != nil {
			t.Fatal(err)
		}
		e := p.entry
		e.Bytes = int64(len(p.mainBytes))
		e.ScaleBytes = int64(len(p.scaleBytes))
		items = append(items, inkling2SlabUploadItem{
			entry: e,
			mat:   &inkling2QuantMatrix{typ: TensorQ8_0, raw: raw, rows: rows, cols: cols},
		})
	}
	bigRaw := make([]byte, bigBytes)
	bigP, err := prepareInkling2SlabPayload(TensorQ8_0, bigRaw, bigRows, cols)
	if err != nil {
		t.Fatal(err)
	}
	bigEntry := bigP.entry
	bigEntry.Bytes = int64(len(bigP.mainBytes))
	bigEntry.ScaleBytes = int64(len(bigP.scaleBytes))
	items = append(items, inkling2SlabUploadItem{
		entry: bigEntry,
		mat:   &inkling2QuantMatrix{typ: TensorQ8_0, raw: bigRaw, rows: bigRows, cols: cols},
	})

	var activePopulate atomic.Int32
	var maxActivePopulate atomic.Int32
	var advised atomic.Int32
	var consumed int
	cfg := Inkling2ParUploadConfig{
		Workers:          16,
		RingSlots:        ringSlots,
		ChunkBytes:       1024,
		MaxInflightBytes: maxBudget,
		Advise: func(regions [][]byte) {
			advised.Add(int32(len(regions)))
		},
		Populate: func(_ []byte) error {
			cur := activePopulate.Add(1)
			for {
				prev := maxActivePopulate.Load()
				if cur <= prev || maxActivePopulate.CompareAndSwap(prev, cur) {
					break
				}
			}
			time.Sleep(time.Millisecond)
			activePopulate.Add(-1)
			return nil
		},
	}

	err = parallelPrepareInkling2SlabItems(items, nil, cfg, func(idx int, _ inkling2SlabUploadItem, p inkling2PreparedSlabPayload) error {
		if idx != consumed {
			t.Errorf("out-of-order consume: got %d want %d", idx, consumed)
		}
		if len(p.mainBytes) == 0 || len(p.scaleBytes) == 0 {
			t.Errorf("empty payload at idx %d", idx)
		}
		consumed++
		return nil
	})
	if err != nil {
		t.Fatalf("parallelPrepareInkling2SlabItems: %v", err)
	}
	if consumed != len(items) {
		t.Fatalf("consumed = %d, want %d", consumed, len(items))
	}
	if advised.Load() != int32(len(items)) {
		t.Fatalf("advised = %d, want %d", advised.Load(), len(items))
	}
	if maxActivePopulate.Load() > 16 {
		t.Fatalf("maxActivePopulate = %d, exceeded worker cap 16", maxActivePopulate.Load())
	}
	if maxActivePopulate.Load() < 2 {
		t.Fatalf("expected parallel chunk prefetch across workers, got maxActivePopulate=%d", maxActivePopulate.Load())
	}
}

func TestPrefetchMappedShardRangesPreadFallbackAndAdvise(t *testing.T) {
	dir := t.TempDir()
	data1 := bytes.Repeat([]byte{0x5a}, 32768)
	data2 := bytes.Repeat([]byte{0xa5}, 32768)
	p1 := filepath.Join(dir, "s1.gguf")
	p2 := filepath.Join(dir, "s2.gguf")
	if err := os.WriteFile(p1, data1, 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(p2, data2, 0o600); err != nil {
		t.Fatal(err)
	}
	shards := []inkling2MappedShard{
		{data: data1, path: p1},
		{data: data2, path: p2},
	}

	var adviseCalls atomic.Int32
	var populateCalls atomic.Int32
	cfg := Inkling2ParUploadConfig{
		Workers:    16,
		ChunkBytes: 4096,
		Advise: func(r [][]byte) {
			adviseCalls.Add(int32(len(r)))
		},
		Populate: func(_ []byte) error {
			populateCalls.Add(1)
			return syscall.ENOSYS
		},
	}
	prefetchMappedShardRanges([][]byte{data1[4096:28672], data2[0:24576]}, shards, cfg)

	if adviseCalls.Load() != 2 {
		t.Fatalf("adviseCalls = %d, want 2", adviseCalls.Load())
	}
	if populateCalls.Load() == 0 {
		t.Fatalf("expected populate to be probed before pread fallback")
	}
	if err := os.Remove(p1); err != nil {
		t.Fatalf("shard 1 file handle leaked: %v", err)
	}
	if err := os.Remove(p2); err != nil {
		t.Fatalf("shard 2 file handle leaked: %v", err)
	}
}

func TestInkling2ParUploadErrorCancelsCleanly(t *testing.T) {
	t.Run("prepare_error", func(t *testing.T) {
		items, shards, _ := makeTestSlabItemsFromShards(t)
		bad := inkling2SlabUploadItem{
			mat: &inkling2QuantMatrix{typ: TensorType(9999), raw: []byte{1, 2, 3, 4}, rows: 1, cols: 4},
		}
		items = append(items[:2], append([]inkling2SlabUploadItem{bad}, items[2:]...)...)

		cfg := Inkling2ParUploadConfig{
			Workers:   4,
			RingSlots: 4,
			Advise:    func([][]byte) {},
			Populate:  func([]byte) error { return nil },
		}
		err := parallelPrepareInkling2SlabItems(items, shards, cfg, func(_ int, _ inkling2SlabUploadItem, _ inkling2PreparedSlabPayload) error {
			return nil
		})
		if err == nil {
			t.Fatal("expected prepare error")
		}
	})

	t.Run("consume_error", func(t *testing.T) {
		items, shards, _ := makeTestSlabItemsFromShards(t)
		sentinel := errors.New("copy failed")
		cfg := Inkling2ParUploadConfig{
			Workers:   4,
			RingSlots: 4,
			Advise:    func([][]byte) {},
			Populate:  func([]byte) error { return nil },
		}
		err := parallelPrepareInkling2SlabItems(items, shards, cfg, func(idx int, _ inkling2SlabUploadItem, _ inkling2PreparedSlabPayload) error {
			if idx == 1 {
				return sentinel
			}
			return nil
		})
		if !errors.Is(err, sentinel) {
			t.Fatalf("err = %v, want %v", err, sentinel)
		}
	})
}

func TestPrefetchInkling2UploadItemsStandardUpload(t *testing.T) {
	var m1 model.Inkling2LoopMatrix = &inkling2QuantMatrix{typ: TensorQ4_K, raw: make([]byte, 4096), rows: 1, cols: 256}
	var m2 model.Inkling2LoopMatrix = &inkling2QuantMatrix{typ: TensorF32, raw: make([]byte, 16), rows: 2, cols: 2}
	var e1 model.Inkling2LoopExperts = &inkling2QuantExperts{typ: TensorQ3_K, raw: make([]byte, 8192), experts: 2, rows: 1, cols: 256}
	items := []inkling2UploadItem{
		{mat: &m1},
		{mat: &m2},
		{exps: &e1},
	}

	var advised atomic.Int32
	var populated atomic.Int32
	var seen []int
	cfg := Inkling2ParUploadConfig{
		Workers:    8,
		RingSlots:  4,
		ChunkBytes: 2048,
		Advise:     func(r [][]byte) { advised.Add(int32(len(r))) },
		Populate:   func(_ []byte) error { populated.Add(1); return nil },
	}
	err := prefetchInkling2UploadItems(items, nil, cfg, func(idx int, _ inkling2UploadItem) error {
		seen = append(seen, idx)
		return nil
	})
	if err != nil {
		t.Fatalf("prefetchInkling2UploadItems: %v", err)
	}
	if len(seen) != 3 || seen[0] != 0 || seen[1] != 1 || seen[2] != 2 {
		t.Fatalf("unexpected upload order: %v", seen)
	}
	if advised.Load() != 2 {
		t.Fatalf("advised = %d, want 2 (device-bound items only)", advised.Load())
	}
	if populated.Load() != 6 {
		t.Fatalf("populated chunks = %d, want 6", populated.Load())
	}
}

func TestDefaultInkling2ParUploadConfigEnv(t *testing.T) {
	cfg := defaultInkling2ParUploadConfig(func(string) (string, bool) { return "", false })
	if cfg.Workers != 16 || cfg.RingSlots != 6 || cfg.MaxInflightBytes >= 2<<30 {
		t.Fatalf("unexpected defaults: %+v", cfg)
	}
	env := map[string]string{
		"FAK_INKLING2_PAR_UPLOAD_WORKERS": "32",
		"FAK_INKLING2_PAR_UPLOAD_SLOTS":   "8",
	}
	cfg2 := defaultInkling2ParUploadConfig(func(k string) (string, bool) { v, ok := env[k]; return v, ok })
	if cfg2.Workers != 32 || cfg2.RingSlots != 8 {
		t.Fatalf("unexpected env overrides: %+v", cfg2)
	}
}
