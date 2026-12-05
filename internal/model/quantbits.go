package model

import "github.com/anthony-chaudhary/fak/internal/kquantbits"

func F16BitsToF32Bits(h uint16) uint32 { return kquantbits.F16BitsToF32Bits(h) }

func GetScaleMinK4(j int, q []byte) (scale, min uint8) { return kquantbits.ScaleMinK4(j, q) }
