//go:build amd64

package model

func init() {
	kQuantF32BlockPairArch = kQuantF32BlockPairAVX2
}

func kQuantF32BlockPairAVX2() kQuantF32BlockPair {
	if qtier < tierAVX2 || qgemmMode == qgemmModeLegacy || qgemmMode == qgemmModeAccel {
		return nil
	}
	return q4kBlockDot256x2AVX2
}
