package ggufload

import (
	"bytes"
	"compress/gzip"
	"context"
	"encoding/binary"
	"io"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/model"
)

func ergoTinyFixturePath(t *testing.T) string {
	t.Helper()
	src := os.Getenv("FAK_ERGO_TINY_GGUF_GZ")
	if src == "" {
		t.Skip("FAK_ERGO_TINY_GGUF_GZ unset")
	}
	gz, err := os.ReadFile(src)
	if err != nil {
		t.Fatal(err)
	}
	zr, err := gzip.NewReader(bytes.NewReader(gz))
	if err != nil {
		t.Fatal(err)
	}
	raw, err := io.ReadAll(io.LimitReader(zr, 32<<20))
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), ergoTinyFixture)
	if err := os.WriteFile(path, raw, 0o600); err != nil {
		t.Fatal(err)
	}
	return path
}

func quantizeQ8_0Stream(r io.Reader, w io.Writer) error {
	raw, err := io.ReadAll(r)
	if err != nil {
		return err
	}
	block := make([]byte, blockQ8_0Bytes)
	for off := 0; off < len(raw); off += 4 * qk8_0 {
		var amax float64
		vals := make([]float32, qk8_0)
		for i := range vals {
			vals[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[off+4*i:]))
			amax = math.Max(amax, math.Abs(float64(vals[i])))
		}
		d := float32(amax / 127)
		binary.LittleEndian.PutUint16(block, float32ToFloat16Bits(d))
		for i, v := range vals {
			q := 0.0
			if d != 0 {
				q = math.Round(float64(v / d))
			}
			block[2+i] = byte(int8(max(-127, min(127, q))))
		}
		if _, err := w.Write(block); err != nil {
			return err
		}
	}
	return nil
}

func ergoTinyQ8Fixture(t *testing.T) string {
	t.Helper()
	in := ergoTinyFixturePath(t)
	out := filepath.Join(t.TempDir(), "ergo_tiny_q8_0.gguf")
	qkv := 0
	report, err := RewriteGGUF(t.Context(), in, out, RewriteOptions{
		PlanTensor: func(info TensorInfo) (TensorRewritePlan, error) {
			if info.Type == TensorF32 && len(info.Dims) == 2 && info.Dims[0]%qk8_0 == 0 {
				if len(info.Name) > len("attn_qkv.weight") && info.Name[len(info.Name)-len("attn_qkv.weight"):] == "attn_qkv.weight" {
					qkv++
				}
				return TensorRewritePlan{Type: TensorQ8_0, Convert: true}, nil
			}
			return TensorRewritePlan{}, nil
		},
		StreamTensor: func(_ context.Context, _ TensorInfo, dst TensorType, r io.Reader, w io.Writer) error {
			if dst != TensorQ8_0 {
				t.Fatalf("unexpected rewrite target %v", dst)
			}
			return quantizeQ8_0Stream(r, w)
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if qkv != 4 || report.ConvertedTensors <= qkv {
		t.Fatalf("rewrite converted %d tensors (%d attn_qkv), want every 2-D weight incl. 4 attn_qkv", report.ConvertedTensors, qkv)
	}
	return out
}

func ergoTeacherForcedAgreement(t *testing.T, m *model.Model, ref [][]float32, ids []int) int {
	t.Helper()
	act := m.Forward(ids)
	agree := 0
	for p := range ref {
		if ergoArgmax(act.Logits[p]) == ergoArgmax(ref[p]) {
			agree++
		}
	}
	return agree
}

// fak-test:runtime fast est=4s
func TestErgoTinyQ8QKVLoadsUnpermutedOnEveryRoute(t *testing.T) {
	path := ergoTinyQ8Fixture(t)
	ref := ergoTinyLlamaCPPRefs[0]
	ids := append(append([]int(nil), ref.prompt...), ref.ids[:len(ref.ids)-1]...)

	f32Route, err := LoadModel(path)
	if err != nil {
		t.Fatal(err)
	}
	want := f32Route.Forward(ids).Logits
	llama := 0
	for i, id := range ref.ids {
		if ergoArgmax(want[len(ref.prompt)-1+i]) == id {
			llama++
		}
	}
	if llama < len(ref.ids)*3/4 {
		t.Fatalf("Q8_0 checkpoint on the f32 route agrees with f32 llama.cpp on %d/%d greedy steps", llama, len(ref.ids))
	}

	for _, tc := range []struct {
		name string
		opts []Q4KLoadOption
	}{
		{"q4k-default", nil},
		{"dense-kquant-raw", []Q4KLoadOption{WithDenseKQuantResident(true)}},
	} {
		m, err := LoadModelQ4KProfileOptions(path, nil, tc.opts...)
		if err != nil {
			t.Fatalf("%s: %v", tc.name, err)
		}
		if agree := ergoTeacherForcedAgreement(t, m, want, ids); agree < len(ids)*9/10 {
			t.Fatalf("%s: teacher-forced argmax agrees with the un-permuted f32 route on %d/%d positions", tc.name, agree, len(ids))
		}
	}
}

// fak-test:runtime fast est=10ms
func TestErgoQKVHasNoRawRowRouteWithoutUnpermute(t *testing.T) {
	cfg := model.Config{ModelType: ergoArch, Architectures: []string{"ErgoForCausalLM"}, HiddenSize: 256, NumHeads: 4, NumKVHeads: 2, HeadDim: 64, NumLayers: 1}
	canon := "model.layers.0.self_attn.qkv_proj.weight"
	shape := []int{(4 + 2*2) * 64, 256}
	opts := q4kLoadOptions{residentDenseKQuant: true, residentDenseIQ: map[TensorType]bool{TensorIQ4_XS: true}}
	if model.ResidentQ4KEligible(cfg, canon) || model.ResidentKQuantEligible(cfg, canon) {
		t.Fatal("Ergo fused qkv admitted to a raw resident route that skips the NORM-rope un-permute")
	}
	for _, typ := range []TensorType{TensorQ8_0, TensorQ4_K, TensorQ5_K, TensorQ6_K, TensorIQ4_XS} {
		if qwen35NativeRowResident(cfg, canon, typ, shape, opts) || qwen35TiledOutProjResident(cfg, canon, typ, shape, opts) ||
			lazyDenseKQuantBoundedEligible(cfg, typ, canon) || streamedDenseLazy(cfg, q4kLoadOptions{streamedDenseQ4K: true, residentDenseKQuant: true}, typ, canon) {
			t.Fatalf("%v Ergo qkv admitted to a raw row route", typ)
		}
	}
	src, err := qwen35CanonicalRowSource(canon, shape[0], cfg)
	if err != nil {
		t.Fatal(err)
	}
	half := cfg.HeadDim / 2
	for h := 0; h < cfg.NumHeads+cfg.NumKVHeads; h++ {
		for j := 0; j < half; j++ {
			for p := 0; p < 2; p++ {
				if got, want := src[(h*2+p)*half+j], (h*half+j)*2+p; got != want {
					t.Fatalf("row map head %d pair %d.%d: GGUF row %d, want %d", h, j, p, got, want)
				}
			}
		}
	}
	for r := (cfg.NumHeads + cfg.NumKVHeads) * cfg.HeadDim; r < shape[0]; r++ {
		if src[r] != r {
			t.Fatalf("v row %d moved to %d", r, src[r])
		}
	}
}
