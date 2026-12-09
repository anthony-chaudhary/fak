package compute

import "math"

const (
	cudaHRQ4KPrefillOutDim  = 256
	cudaHRQ4KPrefillInDim   = 1024
	cudaHRQ4KPrefillRows    = 4
	cudaHRQ80PrefillOutDim  = 256
	cudaHRQ80PrefillInDim   = 1024
	cudaHRQ80PrefillRows    = 4
	cudaHRQ80PrefillBlock   = 32
	cudaHRQ80PrefillXScale  = float32(1.0 / 128.0)
	cudaHRCascadeHeads      = 16
	cudaHRCascadeKVHeads    = 4
	cudaHRCascadeHeadDim    = 128
	cudaHRCascadeRelLen     = 16
	cudaHRCascadeExtent     = 32
	cudaHRCascadeWindow     = 0
	cudaHRCascadePrefLen    = 64
	cudaHRCascadePrefCap    = 64
	cudaHRCascadeSufCap     = 64
	cudaHRCascadeKVHalf     = 0
	cudaHRCascadeSeqCount   = 2
	cudaHRCascadeStrideSize = 15
)

type detCascadeAttendFixture struct {
	heads    int
	kvHeads  int
	headDim  int
	relLen   int
	extent   int
	window   int
	prefLen  int
	prefCap  int
	sufCap   int
	kvHalf   int
	seqCount int
	scale    float32
	strides  [cudaHRCascadeStrideSize]int64
	q        []float32
	r        []float32
	sinks    []float32
	relBias  []float32
	prefKC   []float32
	prefVC   []float32
	sufKC    []float32
	sufVC    []float32
	meta     []float32
}

func makeDetQ4KPrefillFixture(outDim, inDim, p int) ([]byte, []float32) {
	const q4kBlockBytes = 144
	nsb := inDim / 256
	w := make([]byte, outDim*nsb*q4kBlockBytes)
	for row := 0; row < outDim; row++ {
		for sb := 0; sb < nsb; sb++ {
			off := (row*nsb + sb) * q4kBlockBytes
			w[off] = 0x00
			w[off+1] = 0x18
			w[off+2] = 0x00
			w[off+3] = 0x14
			for j := 4; j < q4kBlockBytes; j++ {
				w[off+j] = byte((row*7 + sb*13 + j) & 0xFF)
			}
		}
	}
	x := make([]float32, p*inDim)
	for i := range x {
		x[i] = float32(((i*11)%43)-21) * 0.025
	}
	return w, x
}

func makeDetQ80PrefillFixture(outDim, inDim, p, block int) ([]int8, []float32, []float32) {
	nblk := inDim / block
	codes := make([]int8, outDim*inDim)
	scales := make([]float32, outDim*nblk)
	for i := range codes {
		codes[i] = int8(((i * 13) % 63) - 31)
	}
	for i := range scales {
		scales[i] = float32(2+(i%7)) * (1.0 / 1024.0)
	}
	x := make([]float32, p*inDim)
	for t := 0; t < p; t++ {
		for b := 0; b < nblk; b++ {
			base := t*inDim + b*block
			for j := 0; j < block; j++ {
				var q int
				if j == 0 {
					if (t+b)%2 == 0 {
						q = 127
					} else {
						q = -127
					}
				} else {
					q = ((t*37 + b*19 + j*13) % 253) - 126
				}
				x[base+j] = float32(q) * cudaHRQ80PrefillXScale
			}
		}
	}
	return codes, scales, x
}

func makeDetCascadeAttendFixture() detCascadeAttendFixture {
	fx := detCascadeAttendFixture{
		heads:    cudaHRCascadeHeads,
		kvHeads:  cudaHRCascadeKVHeads,
		headDim:  cudaHRCascadeHeadDim,
		relLen:   cudaHRCascadeRelLen,
		extent:   cudaHRCascadeExtent,
		window:   cudaHRCascadeWindow,
		prefLen:  cudaHRCascadePrefLen,
		prefCap:  cudaHRCascadePrefCap,
		sufCap:   cudaHRCascadeSufCap,
		kvHalf:   cudaHRCascadeKVHalf,
		seqCount: cudaHRCascadeSeqCount,
		scale:    float32(1.0 / math.Sqrt(float64(cudaHRCascadeHeadDim))),
	}
	kvDim := fx.kvHeads * fx.headDim
	fx.strides[0] = int64(fx.heads * fx.headDim)
	fx.strides[1] = int64(fx.heads * fx.relLen)
	fx.strides[6] = int64(fx.heads)
	fx.strides[7] = int64(fx.sufCap * kvDim)
	fx.strides[8] = int64(fx.sufCap * kvDim)
	fx.strides[11] = int64(fx.heads * fx.headDim)
	fx.strides[12] = 1

	fx.q = make([]float32, fx.seqCount*fx.heads*fx.headDim)
	fx.r = make([]float32, fx.seqCount*fx.heads*fx.relLen)
	fx.sinks = make([]float32, fx.seqCount*fx.heads)
	fx.relBias = make([]float32, fx.extent*fx.relLen)
	fx.prefKC = make([]float32, fx.prefCap*kvDim)
	fx.prefVC = make([]float32, fx.prefCap*kvDim)
	fx.sufKC = make([]float32, fx.seqCount*fx.sufCap*kvDim)
	fx.sufVC = make([]float32, fx.seqCount*fx.sufCap*kvDim)
	fx.meta = []float32{
		math.Float32frombits(uint32(fx.prefLen + fx.sufCap - 1)),
		math.Float32frombits(uint32(fx.prefLen + fx.sufCap - 13)),
	}
	for i := range fx.q {
		fx.q[i] = float32(((i*11)%47)-23) * 0.04
	}
	for i := range fx.r {
		fx.r[i] = float32(((i*7)%31)-15) * 0.03
	}
	for i := range fx.sinks {
		fx.sinks[i] = 0.1 * float32(i%5)
	}
	for i := range fx.relBias {
		fx.relBias[i] = float32(((i*5)%29)-14) * 0.02
	}
	for i := range fx.prefKC {
		fx.prefKC[i] = float32(((i*7)%53)-26) * 0.03
		fx.prefVC[i] = float32(((i*13)%59)-29) * 0.03
	}
	for i := range fx.sufKC {
		fx.sufKC[i] = float32(((i*17)%47)-23) * 0.03
		fx.sufVC[i] = float32(((i*19)%43)-21) * 0.03
	}
	return fx
}
