package gokernel

import "math"

type Dim3 struct {
	X uint32
	Y uint32
	Z uint32
}

type GridCtx struct {
	ThreadIdx Dim3
	BlockIdx  Dim3
	BlockDim  Dim3
	GridDim   Dim3
}

func (c GridCtx) Gid() uint32 {
	return c.BlockIdx.X*c.BlockDim.X + c.ThreadIdx.X
}

func (c GridCtx) Tid() uint32 {
	return c.ThreadIdx.X
}

func (c GridCtx) Bid() uint32 {
	return c.BlockIdx.X
}

func (c GridCtx) GlobalX() uint32 {
	return c.BlockIdx.X*c.BlockDim.X + c.ThreadIdx.X
}

func (c GridCtx) GlobalY() uint32 {
	return c.BlockIdx.Y*c.BlockDim.Y + c.ThreadIdx.Y
}

func (c GridCtx) GlobalZ() uint32 {
	return c.BlockIdx.Z*c.BlockDim.Z + c.ThreadIdx.Z
}

func RunCPUGrid(grid, block [3]int, fn func(ctx GridCtx)) {
	if fn == nil || grid[0] <= 0 || grid[1] <= 0 || grid[2] <= 0 || block[0] <= 0 || block[1] <= 0 || block[2] <= 0 {
		return
	}
	bdim := Dim3{X: uint32(block[0]), Y: uint32(block[1]), Z: uint32(block[2])}
	gdim := Dim3{X: uint32(grid[0]), Y: uint32(grid[1]), Z: uint32(grid[2])}
	for bz := 0; bz < grid[2]; bz++ {
		for by := 0; by < grid[1]; by++ {
			for bx := 0; bx < grid[0]; bx++ {
				bidx := Dim3{X: uint32(bx), Y: uint32(by), Z: uint32(bz)}
				for tz := 0; tz < block[2]; tz++ {
					for ty := 0; ty < block[1]; ty++ {
						for tx := 0; tx < block[0]; tx++ {
							fn(GridCtx{
								ThreadIdx: Dim3{X: uint32(tx), Y: uint32(ty), Z: uint32(tz)},
								BlockIdx:  bidx,
								BlockDim:  bdim,
								GridDim:   gdim,
							})
						}
					}
				}
			}
		}
	}
}

func Load4(s []float32, idx uint32) [4]float32 {
	base := idx * 4
	return [4]float32{s[base], s[base+1], s[base+2], s[base+3]}
}

func Store4(s []float32, idx uint32, v [4]float32) {
	base := idx * 4
	s[base] = v[0]
	s[base+1] = v[1]
	s[base+2] = v[2]
	s[base+3] = v[3]
}

func Exp32(x float32) float32 {
	return float32(math.Exp(float64(x)))
}

func Sqrt32(x float32) float32 {
	return float32(math.Sqrt(float64(x)))
}

func Rsqrt32(x float32) float32 {
	return float32(1.0 / math.Sqrt(float64(x)))
}

func Fma32(a, b, c float32) float32 {
	return float32(math.FMA(float64(a), float64(b), float64(c)))
}

func Abs32(x float32) float32 {
	return float32(math.Abs(float64(x)))
}

func Min32(a, b float32) float32 {
	if a < b {
		return a
	}
	return b
}

func Max32(a, b float32) float32 {
	if a > b {
		return a
	}
	return b
}

func Clamp32(x, lo, hi float32) float32 {
	if x < lo {
		return lo
	}
	if x > hi {
		return hi
	}
	return x
}
