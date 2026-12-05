package model

import (
	"encoding/binary"
	"fmt"
	"math"
)

const fp8BlockDim = 128

func fp8E4M3ToF32(b byte) float32 { return fp8E4M3Lookup(b) }

func FP8E4M3ToF32(b byte) float32 { return fp8E4M3ToF32(b) }

func CheckedShapeProduct(dims ...int) (int, bool) { return checkedShapeProduct(dims...) }

func decodeFP8BlockScale(name string, O, I int, weight []byte, scaleInv []float32) ([]float32, error) {
	if O <= 0 || I <= 0 {
		return nil, fmt.Errorf("fp8 block-scale %s: shape [%d %d] has a non-positive dimension", name, O, I)
	}
	elems, ok := checkedShapeProduct(O, I)
	if !ok {
		return nil, fmt.Errorf("fp8 block-scale %s: shape [%d %d] overflows element count", name, O, I)
	}
	if len(weight) != elems {
		return nil, fmt.Errorf("fp8 block-scale %s: weight has %d bytes, shape [%d %d] implies %d", name, len(weight), O, I, elems)
	}
	sO := (O + fp8BlockDim - 1) / fp8BlockDim
	sI := (I + fp8BlockDim - 1) / fp8BlockDim
	scaleElems, ok := checkedShapeProduct(sO, sI)
	if !ok {
		return nil, fmt.Errorf("fp8 block-scale %s: scale shape [%d %d] overflows element count", name, sO, sI)
	}
	if len(scaleInv) != scaleElems {
		return nil, fmt.Errorf("fp8 block-scale %s: scaleInv has %d entries, shape [%d %d] (blocks of %d) implies %d", name, len(scaleInv), O, I, fp8BlockDim, scaleElems)
	}
	out := make([]float32, elems)
	for o := 0; o < O; o++ {
		scaleRow := (o / fp8BlockDim) * sI
		for i := 0; i < I; i++ {
			out[o*I+i] = fp8E4M3ToF32(weight[o*I+i]) * scaleInv[scaleRow+i/fp8BlockDim]
		}
	}
	return out, nil
}

func decodeFP8BlockScaleTensor(name string, weightShape []int, weight, scaleF32 []byte) ([]byte, []int, error) {
	if len(weightShape) != 2 {
		return nil, nil, fmt.Errorf("fp8 block-scale %s: shape %v, want rank-2 [O,I]", name, weightShape)
	}
	O, I := weightShape[0], weightShape[1]
	if len(scaleF32)%4 != 0 {
		return nil, nil, fmt.Errorf("fp8 block-scale %s: scale byte length %d not divisible by 4", name, len(scaleF32))
	}
	scaleInv := make([]float32, len(scaleF32)/4)
	for i := range scaleInv {
		scaleInv[i] = math.Float32frombits(binary.LittleEndian.Uint32(scaleF32[i*4:]))
	}
	f32, err := decodeFP8BlockScale(name, O, I, weight, scaleInv)
	if err != nil {
		return nil, nil, err
	}
	out := make([]byte, len(f32)*4)
	for i, v := range f32 {
		binary.LittleEndian.PutUint32(out[i*4:], math.Float32bits(v))
	}
	return out, []int{O, I}, nil
}
