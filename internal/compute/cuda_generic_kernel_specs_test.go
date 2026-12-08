package compute

import "testing"

func TestGenericCUDAKernelSpecs(t *testing.T) {
	families := []struct {
		name       string
		headDim    int
		kvHeads    int
		qHeads     int
		quantType  Dtype
		numExperts int
		topK       int
		wantGridZ  int
	}{
		{
			name:       "qwen38_gqa",
			headDim:    128,
			kvHeads:    8,
			qHeads:     32,
			quantType:  FP8,
			numExperts: 0,
			topK:       0,
			wantGridZ:  1,
		},
		{
			name:       "deepseek_v41_mla_moe",
			headDim:    576,
			kvHeads:    1,
			qHeads:     128,
			quantType:  Q4_K,
			numExperts: 256,
			topK:       8,
			wantGridZ:  8,
		},
		{
			name:       "inkling2_hybrid",
			headDim:    64,
			kvHeads:    8,
			qHeads:     32,
			quantType:  NVFP4,
			numExperts: 64,
			topK:       4,
			wantGridZ:  4,
		},
	}

	for _, fam := range families {
		t.Run(fam.name, func(t *testing.T) {
			kv := GenericKVIngressLaunchSpec{
				HeadDim:    fam.headDim,
				KVHeads:    fam.kvHeads,
				QHeads:     fam.qHeads,
				QuantType:  fam.quantType,
				NumExperts: fam.numExperts,
				TopK:       fam.topK,
				Tokens:     16,
				Layers:     4,
			}
			kvGB, err := kv.GridBlock()
			if err != nil {
				t.Fatalf("kv GridBlock failed: %v", err)
			}
			if kvGB.GridX != 16 || kvGB.GridY != fam.qHeads || kvGB.GridZ != 4 {
				t.Fatalf("unexpected kv grid: %+v", kvGB)
			}
			if kvGB.BlockX < 32 || kvGB.BlockX > 256 || kvGB.BlockX%32 != 0 {
				t.Fatalf("unexpected kv blockX: %d", kvGB.BlockX)
			}

			mmq := GenericMMQPrefillSpec{
				HeadDim:        fam.headDim,
				KVHeads:        fam.kvHeads,
				QHeads:         fam.qHeads,
				QuantType:      fam.quantType,
				NumExperts:     fam.numExperts,
				TopK:           fam.topK,
				Tokens:         65,
				OutDim:         256,
				InDim:          4096,
				SM:             120,
				LibraryVersion: 120804,
			}
			mmqGB, err := mmq.GridBlock()
			if err != nil {
				t.Fatalf("mmq GridBlock failed: %v", err)
			}
			if mmqGB.GridX != 4 || mmqGB.GridY != 3 || mmqGB.GridZ != fam.wantGridZ || mmqGB.BlockX != 128 {
				t.Fatalf("unexpected mmq grid/block: %+v", mmqGB)
			}

			mtp := GenericMTPLaunchSpec{
				HeadDim:     fam.headDim,
				KVHeads:     fam.kvHeads,
				QHeads:      fam.qHeads,
				QuantType:   fam.quantType,
				NumExperts:  fam.numExperts,
				TopK:        fam.topK,
				BatchSize:   2,
				DraftTokens: 4,
				VocabSize:   151936,
			}
			mtpGB, err := mtp.GridBlock()
			if err != nil {
				t.Fatalf("mtp GridBlock failed: %v", err)
			}
			if mtpGB.GridX != 594 || mtpGB.GridY != 4 || mtpGB.GridZ != 2 || mtpGB.BlockX != 256 {
				t.Fatalf("unexpected mtp grid/block: %+v", mtpGB)
			}
		})
	}

	t.Run("fail_closed", func(t *testing.T) {
		invalidKV := []GenericKVIngressLaunchSpec{
			{HeadDim: 0, KVHeads: 8, QHeads: 32, QuantType: FP8, Tokens: 1, Layers: 1},
			{HeadDim: 63, KVHeads: 8, QHeads: 32, QuantType: FP8, Tokens: 1, Layers: 1},
			{HeadDim: 128, KVHeads: 8, QHeads: 30, QuantType: FP8, Tokens: 1, Layers: 1},
			{HeadDim: 128, KVHeads: 8, QHeads: 32, QuantType: Dtype(255), Tokens: 1, Layers: 1},
			{HeadDim: 128, KVHeads: 8, QHeads: 32, QuantType: FP8, NumExperts: 0, TopK: 2, Tokens: 1, Layers: 1},
			{HeadDim: 128, KVHeads: 8, QHeads: 32, QuantType: FP8, NumExperts: 8, TopK: 9, Tokens: 1, Layers: 1},
			{HeadDim: 128, KVHeads: 8, QHeads: 32, QuantType: FP8, Tokens: 0, Layers: 1},
			{HeadDim: 128, KVHeads: 8, QHeads: 32, QuantType: FP8, Tokens: 1, Layers: 0},
		}
		for i, spec := range invalidKV {
			if _, err := spec.GridBlock(); err == nil {
				t.Fatalf("invalidKV[%d] unexpectedly succeeded", i)
			}
		}

		invalidMMQ := []GenericMMQPrefillSpec{
			{HeadDim: 128, KVHeads: 8, QHeads: 32, QuantType: Q4_K, Tokens: 0, OutDim: 128, InDim: 128},
			{HeadDim: 128, KVHeads: 8, QHeads: 32, QuantType: NVFP4, Tokens: 16, OutDim: 128, InDim: 128, SM: 89, LibraryVersion: 120804},
			{HeadDim: 128, KVHeads: 8, QHeads: 32, QuantType: NVFP4, Tokens: 16, OutDim: 128, InDim: 128, SM: 120, LibraryVersion: 120800},
		}
		for i, spec := range invalidMMQ {
			if _, err := spec.GridBlock(); err == nil {
				t.Fatalf("invalidMMQ[%d] unexpectedly succeeded", i)
			}
		}

		invalidMTP := []GenericMTPLaunchSpec{
			{HeadDim: 128, KVHeads: 8, QHeads: 32, QuantType: FP8, BatchSize: 0, DraftTokens: 4, VocabSize: 1024},
			{HeadDim: 128, KVHeads: 8, QHeads: 32, QuantType: FP8, BatchSize: 1, DraftTokens: 0, VocabSize: 1024},
			{HeadDim: 128, KVHeads: 8, QHeads: 32, QuantType: FP8, BatchSize: 1, DraftTokens: 4, VocabSize: 0},
		}
		for i, spec := range invalidMTP {
			if _, err := spec.GridBlock(); err == nil {
				t.Fatalf("invalidMTP[%d] unexpectedly succeeded", i)
			}
		}
	})
}
