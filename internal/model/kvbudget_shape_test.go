package model

import (
	"testing"

	"github.com/anthony-chaudhary/fak/internal/kvbudget"
)

func TestKVCacheShapeGLM52ReproducesHardcode(t *testing.T) {
	cfg := Config{
		NumLayers:     92,
		KVLoraRank:    512,
		QKRopeHeadDim: 64,
		IndexNHeads:   64, // any > 0 declares the DSA lightning indexer
		IndexHeadDim:  128,
	}
	got := cfg.KVCacheShape()
	if want := kvbudget.GLM52DSA; got != want {
		t.Fatalf("KVCacheShape() = %+v, want GLM52DSA %+v", got, want)
	}
	if e := got.KVElemsPerToken(); e != 64768 {
		t.Errorf("KVElemsPerToken = %d, want 64768", e)
	}
	if b := got.KVBytesPerToken(kvbudget.F16); b != 129536.0 {
		t.Errorf("KVBytesPerToken(F16) = %v, want 129536", b)
	}
}

func TestKVCacheShapeMHA(t *testing.T) {
	cfg := Config{NumLayers: 32, NumKVHeads: 8, HeadDim: 128}
	got := cfg.KVCacheShape()
	if got.Kind != kvbudget.MHA {
		t.Fatalf("Kind = %v, want MHA", got.Kind)
	}
	if got.VHeadDim != 128 {
		t.Errorf("VHeadDim = %d, want 128 (squared to HeadDim)", got.VHeadDim)
	}
	if e := got.KVElemsPerToken(); e != 65536 {
		t.Errorf("KVElemsPerToken = %d, want 65536", e)
	}
	if b := got.KVBytesPerToken(kvbudget.F16); b != 131072.0 {
		t.Errorf("KVBytesPerToken(F16) = %v, want 131072", b)
	}
	rect := Config{NumLayers: 4, NumKVHeads: 2, HeadDim: 128, VHeadDim: 64}.KVCacheShape()
	if e := rect.KVElemsPerToken(); e != 4*2*(128+64) {
		t.Errorf("rectangular-head KVElemsPerToken = %d, want %d", e, 4*2*(128+64))
	}
}

func TestKVCacheShapeMLANoIndexer(t *testing.T) {
	cfg := Config{NumLayers: 60, KVLoraRank: 512, QKRopeHeadDim: 64}
	got := cfg.KVCacheShape()
	if got.Kind != kvbudget.MLA {
		t.Fatalf("Kind = %v, want MLA", got.Kind)
	}
	if idx := got.IndexElemsPerToken(); idx != 0 {
		t.Errorf("IndexElemsPerToken = %d, want 0 (no indexer declared)", idx)
	}
	if e, want := got.KVElemsPerToken(), 60*(512+64); e != want {
		t.Errorf("KVElemsPerToken = %d, want %d", e, want)
	}
}
