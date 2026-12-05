package ggufload

import (
	"math"
	"os"
	"path/filepath"
	"testing"
)

func TestHotPathNext100Bug57_ValidateTensorSlabManifestOverflow(t *testing.T) {
	cases := []struct {
		name  string
		entry SlabDeviceEntry
	}{
		{
			name: "device_entry_offset_bytes_overflow",
			entry: SlabDeviceEntry{
				Role:   "attn_q",
				Offset: math.MaxInt64 - 8,
				Bytes:  64,
			},
		},
		{
			name: "device_entry_scale_offset_bytes_overflow",
			entry: SlabDeviceEntry{
				Role:        "attn_q",
				Offset:      0,
				Bytes:       64,
				ScaleOffset: math.MaxInt64 - 8,
				ScaleBytes:  64,
			},
		},
		{
			name: "device_entry_huge_bytes_overflow",
			entry: SlabDeviceEntry{
				Role:   "attn_q",
				Offset: 64,
				Bytes:  math.MaxInt64,
			},
		},
		{
			name: "device_entry_huge_scale_bytes_overflow",
			entry: SlabDeviceEntry{
				Role:        "attn_q",
				Offset:      0,
				Bytes:       64,
				ScaleOffset: 64,
				ScaleBytes:  math.MaxInt64,
			},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			m := &GGUFTensorSlabManifest{
				Version:       TensorSlabLayoutVersion,
				SlabBytes:     4096,
				DeviceEntries: []SlabDeviceEntry{tc.entry},
			}
			if err := ValidateTensorSlabManifest(m, ""); err == nil {
				t.Fatalf("expected out-of-bounds error for %+v, got nil", tc.entry)
			}
		})
	}
}

func TestHotPathNext100Bug58_AttachModelFromVMMSlabOverflow(t *testing.T) {
	shardPath := filepath.Join(t.TempDir(), "shard.bin")
	if err := os.WriteFile(shardPath, make([]byte, 64), 0o600); err != nil {
		t.Fatal(err)
	}

	cases := []struct {
		name     string
		manifest func(slabBytes int64) *GGUFTensorSlabManifest
	}{
		{
			name: "host_vec_overflow",
			manifest: func(slabBytes int64) *GGUFTensorSlabManifest {
				return &GGUFTensorSlabManifest{
					Version:           TensorSlabLayoutVersion,
					ModelFamily:       "qwen3.8",
					Arch:              "qwen3_moe",
					SlabBytes:         slabBytes,
					Float32ArenaBytes: make([]byte, 16),
					HostVecs: []SlabHostVec{
						{Role: "attn_norm", Layer: 0, Offset: math.MaxInt - 1, Len: 16},
					},
				}
			},
		},
		{
			name: "host_vec_len_overflow",
			manifest: func(slabBytes int64) *GGUFTensorSlabManifest {
				return &GGUFTensorSlabManifest{
					Version:           TensorSlabLayoutVersion,
					ModelFamily:       "qwen3.8",
					Arch:              "qwen3_moe",
					SlabBytes:         slabBytes,
					Float32ArenaBytes: make([]byte, 16),
					HostVecs: []SlabHostVec{
						{Role: "attn_norm", Layer: 0, Offset: 2, Len: math.MaxInt},
					},
				}
			},
		},
		{
			name: "host_mat_file_offset_overflow",
			manifest: func(slabBytes int64) *GGUFTensorSlabManifest {
				return &GGUFTensorSlabManifest{
					Version:     TensorSlabLayoutVersion,
					ModelFamily: "qwen3.8",
					Arch:        "qwen3_moe",
					SlabBytes:   slabBytes,
					HostMats: []SlabHostMat{
						{
							Role:       "tok_embd",
							Layer:      -1,
							Name:       "token_embd.weight",
							Typ:        TensorF32,
							Rows:       2,
							Cols:       2,
							RowBytes:   8,
							ShardPath:  shardPath,
							FileOffset: math.MaxInt64 - 1,
							ByteLen:    16,
						},
					},
				}
			},
		},
		{
			name: "host_mat_byte_len_overflow",
			manifest: func(slabBytes int64) *GGUFTensorSlabManifest {
				return &GGUFTensorSlabManifest{
					Version:     TensorSlabLayoutVersion,
					ModelFamily: "qwen3.8",
					Arch:        "qwen3_moe",
					SlabBytes:   slabBytes,
					HostMats: []SlabHostMat{
						{
							Role:       "tok_embd",
							Layer:      -1,
							Name:       "token_embd.weight",
							Typ:        TensorF32,
							Rows:       2,
							Cols:       2,
							RowBytes:   8,
							ShardPath:  shardPath,
							FileOffset: 16,
							ByteLen:    math.MaxInt64,
						},
					},
				}
			},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			be := &genericFakeVMMSlabBackend{fakeVMMSlabBackend: newFakeVMMSlabBackend(1<<30, 1<<30)}
			_, alignedBytes, exportFD, err := be.CreateVMMSlab(4096)
			if err != nil {
				t.Fatal(err)
			}
			var loaded *LoadedSlabModel
			var attachErr error
			func() {
				defer func() {
					if r := recover(); r != nil {
						t.Fatalf("AttachModelFromVMMSlab panicked: %v", r)
					}
				}()
				loaded, attachErr = AttachModelFromVMMSlab(be, exportFD, "", tc.manifest(alignedBytes))
			}()
			if loaded != nil {
				_ = loaded.Close()
			}
			if attachErr == nil {
				t.Fatal("expected out-of-bounds error, got nil")
			}
			if be.releaseCalls != 1 {
				t.Fatalf("expected VMM slab to be released on error, got %d release calls", be.releaseCalls)
			}
		})
	}
}
