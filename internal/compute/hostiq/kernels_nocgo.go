//go:build !cgo || !(cuda || fak_hostiq_cgo)

package hostiq

// Without cgo the C kernels are not built, so haveAVX2 stays false and each row is
// computed by the Go reference. RefExactRow and RefQ8KRow fix the same float order
// as the C kernels, so both builds give the same outputs.

// runExact writes out[o-lo] = dot(row o, x) for o in [lo, hi), with f32 activations.
func runExact(m *Matrix, x []float32, lo, hi int, out []float32, _ bool) {
	rb := m.RowBytes()
	for o := lo; o < hi; o++ {
		out[o-lo] = RefExactRow(m.Format, m.Raw[o*rb:(o+1)*rb], x)
	}
}

// runQ8K writes out[o-lo] = dot(row o, q) for o in [lo, hi), with q8_K activations.
func runQ8K(m *Matrix, q []Q8KBlock, lo, hi int, out []float32, _ bool) {
	rb := m.RowBytes()
	for o := lo; o < hi; o++ {
		out[o-lo] = RefQ8KRow(m.Format, m.Raw[o*rb:(o+1)*rb], q)
	}
}
