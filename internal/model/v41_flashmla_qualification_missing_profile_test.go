//go:build fak_v41_flashmla_component_witness && (!cuda || !cgo || !cudaarchspecific || !fak_cuda_flashmla_decode)

package model

import "testing"

// fak-test:runtime integration est=1ms lane=optin
func TestV41FlashQualificationOwnedPhysical(t *testing.T) {
	t.Fatal("required FlashMLA component witness missing cuda+cgo+cudaarchspecific+fak_cuda_flashmla_decode profile; no host fallback")
}
