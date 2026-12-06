package ctxmmu

import (
	"testing"

	"github.com/anthony-chaudhary/fak/internal/kvbudget"
)

func TestKVGeometryDerivedFromModelShape(t *testing.T) {
	gqaShape := kvbudget.Shape{
		Kind:       kvbudget.MHA,
		Layers:     40,
		NumKVHeads: 4,
		HeadDim:    96,
	}
	poolCfg := KVPoolConfigFromShape(gqaShape)
	if poolCfg.Topology != KVTopologyGQA || poolCfg.NumLayers != 40 || poolCfg.NumKVHeads != 4 || poolCfg.HeadDim != 96 {
		t.Fatalf("unexpected GQA pool config: %+v", poolCfg)
	}
	if poolCfg.TokensPerPage != DefaultTokensPerPage || poolCfg.TotalPages != DefaultKVPoolPages {
		t.Fatalf("unexpected pool defaults: %+v", poolCfg)
	}
	wantGQAPage := DefaultTokensPerPage * 40 * 2 * 4 * 96 * BytesPerF16
	if got := poolCfg.PageBytes(); got != wantGQAPage {
		t.Fatalf("GQA PageBytes = %d, want %d", got, wantGQAPage)
	}

	contigGQA := KVContigConfigFromShape(gqaShape)
	if contigGQA.NumHeads != 4 || contigGQA.HeadDim != 96 || contigGQA.BlockSizeTokens != ContigBlockSizeTokens || contigGQA.SubChannels != LPDDR5XSubChannels {
		t.Fatalf("unexpected GQA contig config: %+v", contigGQA)
	}

	mlaShape := kvbudget.Shape{
		Kind:          kvbudget.MLA,
		Layers:        61,
		KVLoraRank:    512,
		QKRopeHeadDim: 64,
	}
	mlaPoolCfg := KVPoolConfigFromShape(mlaShape)
	if mlaPoolCfg.Topology != KVTopologyMLA || mlaPoolCfg.NumLayers != 61 || mlaPoolCfg.KVLoraRank != 512 || mlaPoolCfg.QKRopeHeadDim != 64 {
		t.Fatalf("unexpected MLA pool config: %+v", mlaPoolCfg)
	}
	wantMLAPage := DefaultTokensPerPage * 61 * (512 + 64) * BytesPerF16
	if got := mlaPoolCfg.PageBytes(); got != wantMLAPage {
		t.Fatalf("MLA PageBytes = %d, want %d", got, wantMLAPage)
	}

	contigMLA := KVContigConfigFromShape(mlaShape)
	if contigMLA.NumHeads != 1 || contigMLA.HeadDim != 576 {
		t.Fatalf("unexpected MLA contig config: %+v", contigMLA)
	}

	zeroPoolCfg := KVPoolConfigFromShape(kvbudget.Shape{})
	if zeroPoolCfg.Topology != KVTopologyGQA || zeroPoolCfg.NumLayers != DefaultKVNumLayers || zeroPoolCfg.NumKVHeads != DefaultGQAHeads || zeroPoolCfg.HeadDim != DefaultGQAHeadDim {
		t.Fatalf("unexpected zero-shape fallback: %+v", zeroPoolCfg)
	}
}
