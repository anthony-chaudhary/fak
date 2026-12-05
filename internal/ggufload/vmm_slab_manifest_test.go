package ggufload

import (
	"bytes"
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"testing"
	"unsafe"

	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/model"
)

func makeTestQ8_0(rows, cols int, val int8, scale float32) []byte {
	const blk, blkBytes = 32, 34
	nblk := (rows * cols) / blk
	out := make([]byte, nblk*blkBytes)
	s16 := float32ToF16Bits(scale)
	for b := 0; b < nblk; b++ {
		off := b * blkBytes
		binary.LittleEndian.PutUint16(out[off:], s16)
		for i := 0; i < blk; i++ {
			out[off+2+i] = byte(val)
		}
	}
	return out
}

func float32ToF16Bits(f float32) uint16 {
	u := math.Float32bits(f)
	sign := uint16((u >> 16) & 0x8000)
	exp := int((u>>23)&0xff) - 127 + 15
	mant := uint16((u >> 13) & 0x3ff)
	if exp <= 0 {
		return sign
	}
	if exp >= 31 {
		return sign | 0x7c00
	}
	return sign | uint16(exp<<10) | mant
}

func TestGGUFTensorSlabManifestMultiModelRoundTripAndValidation(t *testing.T) {
	dir := t.TempDir()
	ggufPath := filepath.Join(dir, "qwen38.gguf")
	if err := os.WriteFile(ggufPath, []byte("GGUF-qwen38-test-payload"), 0o600); err != nil {
		t.Fatal(err)
	}
	sz, mt, sum, err := GGUFIdentity(ggufPath)
	if err != nil {
		t.Fatal(err)
	}

	cases := []struct {
		name     string
		manifest *GGUFTensorSlabManifest
	}{
		{
			name: "inkling2_loop",
			manifest: &GGUFTensorSlabManifest{
				Version:            TensorSlabLayoutVersion,
				ModelFamily:        "inkling2",
				Arch:               "inkling2_loop",
				GGUFPath:           ggufPath,
				GGUFSize:           sz,
				GGUFMtimeUnixNano:  mt,
				GGUFIdentitySHA256: sum,
				HParams: TensorSlabHParams{
					Arch:        "inkling2_loop",
					ModelFamily: "inkling2",
					Layers:      2,
					CoreStart:   0,
					CoreEnd:     1,
					Passes:      2,
					Inkling2:    &model.Inkling2LoopHParams{Layers: 2, CoreStart: 0, CoreEnd: 1, Passes: 2},
				},
				SlabBytes: 4096,
				DeviceEntries: []SlabDeviceEntry{
					{Role: "wq", Layer: 0, Offset: 0, Bytes: 512, Dtype: compute.Q8_0, Layout: compute.RowMajor, Rows: 16, Cols: 32, PadK: 32},
				},
			},
		},
		{
			name: "qwen38_gqa_moe",
			manifest: &GGUFTensorSlabManifest{
				Version:            TensorSlabLayoutVersion,
				ModelFamily:        "qwen3.8",
				Arch:               "qwen3_moe",
				GGUFPath:           ggufPath,
				GGUFSize:           sz,
				GGUFMtimeUnixNano:  mt,
				GGUFIdentitySHA256: sum,
				HParams: TensorSlabHParams{
					Arch:        "qwen3_moe",
					ModelFamily: "qwen3.8",
					Layers:      2,
					HiddenDim:   64,
					Heads:       4,
					KVHeads:     2,
					HeadDim:     16,
					VocabSize:   128,
					Experts:     4,
					ExpertsUsed: 2,
				},
				SlabBytes: 8192,
				DeviceEntries: []SlabDeviceEntry{
					{Role: "attn_q", TensorName: "blk.0.attn_q.weight", Layer: 0, Offset: 0, Bytes: 1024, ScaleOffset: 1024, ScaleBytes: 128, Dtype: compute.Q8_0, Layout: compute.RowMajor, Rows: 32, Cols: 32, PadK: 32, QuantBlock: 32},
					{IsExpert: true, Role: "ffn_gate_exps", TensorName: "blk.0.ffn_gate_exps.weight", Layer: 0, Offset: 1280, Bytes: 2048, Experts: 4, Dtype: compute.Q4_K, Layout: compute.RowMajor, Rows: 16, Cols: 32, PadK: 32},
				},
			},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var buf bytes.Buffer
			if err := tc.manifest.Encode(&buf); err != nil {
				t.Fatal(err)
			}
			got, err := DecodeTensorSlabManifest(&buf)
			if err != nil {
				t.Fatal(err)
			}
			if err := ValidateTensorSlabManifest(got, ggufPath); err != nil {
				t.Fatalf("valid manifest rejected: %v", err)
			}
			if got.ModelFamily != tc.manifest.ModelFamily || got.Arch != tc.manifest.Arch {
				t.Fatalf("family/arch mismatch: got %q/%q want %q/%q", got.ModelFamily, got.Arch, tc.manifest.ModelFamily, tc.manifest.Arch)
			}

			got.DeviceEntries[0].Offset = got.SlabBytes
			if err := ValidateTensorSlabManifest(got, ggufPath); err == nil {
				t.Fatal("expected out-of-bounds entry error")
			}
			got.DeviceEntries[0].Offset = 0

			got.Version = 999
			if err := ValidateTensorSlabManifest(got, ggufPath); err == nil {
				t.Fatal("expected version mismatch error")
			}
		})
	}
}

type genericFakeVMMSlabBackend struct {
	*fakeVMMSlabBackend
}

func (b *genericFakeVMMSlabBackend) NewSlabTensor(ptr unsafe.Pointer, n int, scales unsafe.Pointer, scaleN int, shape []int, dt compute.Dtype, lo compute.Layout, q *compute.QuantSpec) compute.Tensor {
	if dt == compute.Q8_0 || dt == compute.F32 {
		return compute.Tensor{Dtype: dt, Layout: lo, Shape: shape}
	}
	return b.fakeVMMSlabBackend.NewSlabTensor(ptr, n, scales, scaleN, shape, dt, lo, q)
}

func TestAttachModelFromVMMSlabMultiFamily(t *testing.T) {
	dir := t.TempDir()
	ggufPath := filepath.Join(dir, "generic.gguf")
	if err := os.WriteFile(ggufPath, []byte("GGUF-generic-vmm-payload"), 0o600); err != nil {
		t.Fatal(err)
	}
	sz, mt, sum, err := GGUFIdentity(ggufPath)
	if err != nil {
		t.Fatal(err)
	}

	q8Raw := makeTestQ8_0(4, 32, 3, 0.5)
	prepQ, err := PrepareSlabTensorPayload(TensorQ8_0, q8Raw, 4, 32)
	if err != nil {
		t.Fatal(err)
	}
	f32Raw := make([]byte, 4*32*4)
	prepO, err := PrepareSlabTensorPayload(TensorF32, f32Raw, 4, 32)
	if err != nil {
		t.Fatal(err)
	}

	var off int64
	eQ := prepQ.Entry
	eQ.Role = "attn_q"
	eQ.TensorName = "blk.0.attn_q.weight"
	eQ.Layer = 0
	eQ.Offset = off
	eQ.Bytes = int64(len(prepQ.MainBytes))
	off = align256(off + eQ.Bytes)
	eQ.ScaleOffset = off
	eQ.ScaleBytes = int64(len(prepQ.ScaleBytes))
	off = align256(off + eQ.ScaleBytes)

	eO := prepO.Entry
	eO.Role = "attn_output"
	eO.TensorName = "blk.0.attn_output.weight"
	eO.Layer = 0
	eO.Offset = off
	eO.Bytes = int64(len(prepO.MainBytes))
	off = align256(off + eO.Bytes)

	be := &genericFakeVMMSlabBackend{fakeVMMSlabBackend: newFakeVMMSlabBackend(1<<30, 1<<30)}
	base, alignedBytes, exportFD, err := be.CreateVMMSlab(off)
	if err != nil {
		t.Fatal(err)
	}
	if err := be.CopyToVMMSlab(unsafe.Add(base, eQ.Offset), prepQ.MainBytes); err != nil {
		t.Fatal(err)
	}
	if err := be.CopyToVMMSlab(unsafe.Add(base, eQ.ScaleOffset), prepQ.ScaleBytes); err != nil {
		t.Fatal(err)
	}
	if err := be.CopyToVMMSlab(unsafe.Add(base, eO.Offset), prepO.MainBytes); err != nil {
		t.Fatal(err)
	}

	vec := []float32{1.25, -2.5}
	arenaBytes := make([]byte, len(vec)*4)
	copy(arenaBytes, unsafe.Slice((*byte)(unsafe.Pointer(&vec[0])), len(arenaBytes)))

	manifest := &GGUFTensorSlabManifest{
		Version:            TensorSlabLayoutVersion,
		ModelFamily:        "qwen3.8",
		Arch:               "qwen3_moe",
		GGUFPath:           ggufPath,
		GGUFSize:           sz,
		GGUFMtimeUnixNano:  mt,
		GGUFIdentitySHA256: sum,
		HParams: TensorSlabHParams{
			Arch:        "qwen3_moe",
			ModelFamily: "qwen3.8",
			Layers:      2,
			HiddenDim:   32,
			Heads:       2,
			KVHeads:     1,
			HeadDim:     16,
		},
		SlabBytes:         alignedBytes,
		Float32ArenaBytes: arenaBytes,
		HostVecs: []SlabHostVec{
			{Role: "attn_norm", Layer: 0, Offset: 0, Len: 2},
		},
		HostMats: []SlabHostMat{
			{Role: "tok_embd", Layer: -1, Name: "token_embd.weight", Typ: TensorF32, Rows: 2, Cols: 4, RowBytes: 16, Raw: make([]byte, 32)},
		},
		DeviceEntries: []SlabDeviceEntry{eQ, eO},
	}

	loaded, err := AttachModelFromVMMSlab(be, exportFD, ggufPath, manifest)
	if err != nil {
		t.Fatalf("AttachModelFromVMMSlab: %v", err)
	}
	if loaded.Inkling2 != nil {
		t.Fatal("expected generic LoadedSlabModel, got Inkling2")
	}
	if _, ok := loaded.Tensors["blk.0.attn_q.weight"]; !ok {
		t.Fatal("missing bound blk.0.attn_q.weight")
	}
	if _, ok := loaded.LayerTensors[0]["attn_output"]; !ok {
		t.Fatal("missing layer 0 attn_output")
	}
	if gotVec := loaded.HostVecs["L0.attn_norm.0"]; len(gotVec) != 2 || gotVec[0] != 1.25 || gotVec[1] != -2.5 {
		t.Fatalf("unexpected host vec: %v", gotVec)
	}
	if _, ok := loaded.HostMats["token_embd.weight"]; !ok {
		t.Fatal("missing host mat token_embd.weight")
	}
	if err := loaded.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if be.releaseCalls != 1 {
		t.Fatalf("expected 1 VMM release call, got %d", be.releaseCalls)
	}
}
