package main

import (
	"bytes"
	"context"
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/model"
)

func TestModelSteerAndProjectCLI(t *testing.T) {
	dir := t.TempDir()
	steerPath := filepath.Join(dir, "steer.json")
	if err := os.WriteFile(steerPath, []byte(`{"name":"caa","vectors":[{"layer":0,"strength":0.5,"vector":[1,0]}]}`), 0o644); err != nil {
		t.Fatal(err)
	}
	var out, errBuf bytes.Buffer
	if code := runModelSteer(&out, &errBuf, []string{"--spec", steerPath, "--inspect"}); code != 0 {
		t.Fatalf("runModelSteer failed (%d): %s", code, errBuf.String())
	}

	inPath := filepath.Join(dir, "stock.safetensors")
	outPath := filepath.Join(dir, "proj.safetensors")
	dirPath := filepath.Join(dir, "dir.json")
	b := make([]byte, 16)
	for i, v := range []float32{2, 3, 4, 5} {
		binary.LittleEndian.PutUint32(b[i*4:], math.Float32bits(v))
	}
	_ = model.WriteSafetensors(context.Background(), inPath, []model.SafetensorsTensor{
		{Name: "w.weight", Dtype: "F32", Shape: []int{2, 2}, Data: b},
	}, model.SafetensorsWriteOptions{})
	_ = os.WriteFile(dirPath, []byte(`[1, 0]`), 0o644)

	out.Reset()
	if code := runModelProject(&out, &errBuf, []string{"--input", inPath, "--output", outPath, "--direction", dirPath}); code != 0 {
		t.Fatalf("runModelProject failed (%d): %s", code, errBuf.String())
	}
}
