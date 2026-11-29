//go:build cuda && cgo

package compute

var _ Inkling2DFlash2Device = (*cudaBackend)(nil)

func (c *cudaBackend) Ink2DFSiluMul(g, u, out Ink2Ref, n int) error {
	return c.Ink2DSiluMul(g, u, out, n)
}

// The common draft path uses the existing target verify rows and prefill fallbacks.
func (*cudaBackend) Ink2DFHead(Tensor, Ink2Ref, Ink2Ref, int) (bool, error) {
	return false, nil
}

func (*cudaBackend) Ink2DFSelectScratchWords(rows, k int) int {
	return ink2DFSelectCUDAScratchWords(rows, k)
}

func (c *cudaBackend) Ink2DFSelect(logits Ink2Ref, rows, rowStride, vocab, k int, proj Ink2Ref,
	pred, succ Tensor, anchor Ink2Ref, softcap float32, scratch, path, cand Ink2Ref) error {
	return c.ink2DFSelectCUDA(logits, rows, rowStride, vocab, k, proj, pred, succ, anchor, softcap, scratch, path, cand)
}
