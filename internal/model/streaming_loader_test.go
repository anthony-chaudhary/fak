package model

import (
	"bytes"
	"errors"
	"io"
	"os"
	"testing"
)

var errStreamDropped = errors.New("model: weight stream dropped (simulated network failure)")

type dropAfterReaderAt struct {
	inner    io.ReaderAt
	dataBase int64
}

func (d dropAfterReaderAt) ReadAt(p []byte, off int64) (int, error) {
	if off >= d.dataBase {
		return 0, errStreamDropped
	}
	return d.inner.ReadAt(p, off)
}

func TestStreamingLoaderCleanErrorOnNetworkFailure(t *testing.T) {
	path, cfg := writeSingleFileSafetensors(t)
	blob, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read fixture: %v", err)
	}
	_, dataBase, err := parseSafetensorsHeader(blob)
	if err != nil {
		t.Fatalf("parse header: %v", err)
	}

	cleanOpen := func(string) (*safetensorsFile, error) {
		return newSafetensorsFile(bytes.NewReader(blob), int64(len(blob)), nil)
	}
	got, err := loadSafetensorsQuantFile(path, cfg, cleanOpen)
	if err != nil {
		t.Fatalf("clean streaming quant load: %v", err)
	}
	want, err := readFileLoadSafetensorsQuantForTest(path, cfg)
	if err != nil {
		t.Fatalf("readfile quant reference: %v", err)
	}
	assertModelRawEqual(t, want, got)
	assertQ8MapsEqual(t, want.q8w, got.q8w)

	projDropped := 0
	for name := range got.q8w {
		if !isQuantWeight(name) {
			continue
		}
		if _, kept := got.manifest[name]; kept {
			t.Fatalf("quant-on-load kept the f32 copy of projection %s; the memory win requires dropping it", name)
		}
		projDropped++
	}
	if projDropped == 0 {
		t.Fatalf("no projection weight had its f32 dropped; nothing to reduce")
	}

	flakyOpen := func(string) (*safetensorsFile, error) {
		r := dropAfterReaderAt{inner: bytes.NewReader(blob), dataBase: int64(dataBase)}
		return newSafetensorsFile(r, int64(len(blob)), nil)
	}
	m, err := loadSafetensorsQuantFile(path, cfg, flakyOpen)
	if err == nil {
		t.Fatalf("expected a clean error on a mid-stream weight read failure, got nil")
	}
	if !errors.Is(err, errStreamDropped) {
		t.Fatalf("loader must surface the underlying stream failure (wrapped), got: %v", err)
	}
	if m != nil {
		t.Fatalf("a failed streaming load must return no model, got a non-nil *Model")
	}
}

func TestStreamingLoaderCleanErrorOnTruncatedCheckpoint(t *testing.T) {
	path, cfg := writeSingleFileSafetensors(t)
	blob, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read fixture: %v", err)
	}
	_, dataBase, err := parseSafetensorsHeader(blob)
	if err != nil {
		t.Fatalf("parse header: %v", err)
	}
	if int64(dataBase)+8 >= int64(len(blob)) {
		t.Fatalf("fixture data section too small to truncate meaningfully")
	}
	if err := os.Truncate(path, int64(dataBase)+8); err != nil {
		t.Fatalf("truncate: %v", err)
	}
	m, err := LoadSafetensorsQuant(path, cfg)
	if err == nil {
		t.Fatalf("expected a clean error loading a truncated checkpoint, got nil")
	}
	if m != nil {
		t.Fatalf("a failed load must return no model, got a non-nil *Model")
	}
}
