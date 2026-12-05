package model

import (
	"math"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

type v41TailRoPERowsBackend interface {
	V41TailRoPERowsAvailable() bool
	V41TailRoPERows(x, sinCos compute.Tensor, rows, headDim, rotaryDim int) (compute.Tensor, error)
}

type v41InverseOutputRoPEFunc func(layer int, out, cos, conjSin []float32, heads, headDim, rotaryDim int) ([]float32, error)

func (s *Session) v41InverseOutputRoPEFunc() v41InverseOutputRoPEFunc {
	if s == nil || s.M == nil || s.Backend == nil || !s.Backend.Caps().DeviceMemory ||
		!compute.BackendSupportsDeviceWeightDtype(s.Backend, compute.F32) {
		return nil
	}
	operation, ok := s.Backend.(v41TailRoPERowsBackend)
	if !ok || !operation.V41TailRoPERowsAvailable() {
		return nil
	}
	keys := [2]string{"v41-inverse-rope-table:0", "v41-inverse-rope-table:1"}
	type tableEntry struct {
		values []float32
		tensor compute.Tensor
		model  *Model
		epoch  uint64
	}
	var tables [2]tableEntry
	next := 0
	return func(layer int, out, cos, conjSin []float32, heads, headDim, rotaryDim int) ([]float32, error) {
		return v41SelectedDeviceCall(s, layer, "v41-inverse-output-rope", func(stage *string) ([]float32, error) {
			width, valid := checkedMulInt(heads, headDim)
			if !valid || heads <= 0 || headDim <= 0 || rotaryDim <= 0 || rotaryDim > headDim || rotaryDim%2 != 0 ||
				len(out) != width || len(cos) != rotaryDim/2 || len(conjSin) != rotaryDim/2 {
				return nil, errV41TailRoPEResult
			}
			for _, row := range [][]float32{out, cos, conjSin} {
				for _, value := range row {
					if !finite32(value) {
						return nil, errV41TailRoPEResult
					}
				}
			}
			table := make([]float32, rotaryDim)
			for j := range conjSin {
				table[2*j], table[2*j+1] = conjSin[j], cos[j]
			}

			run := func() (result []float32, cause error) {
				var owned [2]compute.Tensor
				ownedCount := 0
				bodyComplete := false
				defer func() {
					failed := !bodyComplete || cause != nil
					var cleanup any
					cleanupPresent := false
					func() {
						for _, tensor := range owned[:ownedCount] {
							defer func(tensor compute.Tensor) {
								returned := false
								defer func() {
									value := recover()
									if !returned && !cleanupPresent {
										cleanup, cleanupPresent = value, true
									}
								}()
								s.Backend.Free(tensor)
								returned = true
							}(tensor)
						}
					}()
					if cleanupPresent && !failed {
						panic(cleanup)
					}
				}()
				result, cause = func() ([]float32, error) {
					*stage = "output upload"
					xt := s.uploadHostF32([]int{heads, headDim}, out, compute.MemoryActivation, "V4.1 inverse-RoPE output")
					owned[ownedCount] = xt
					ownedCount++
					*stage = "table upload"
					var tt compute.Tensor
					for i, entry := range tables {
						live, present := s.halW[keys[i]]
						if !present || live.Buf() == nil || live.Buf() != entry.tensor.Buf() ||
							live.Backend() != s.Backend || entry.model != s.M || entry.epoch != s.cacheGeometryEpoch || len(entry.values) != len(table) {
							continue
						}
						equal := true
						for j, value := range table {
							if math.Float32bits(value) != math.Float32bits(entry.values[j]) {
								equal = false
								break
							}
						}
						if equal {
							tt = live
							break
						}
					}
					if tt.Buf() == nil {
						if s.halW == nil {
							s.halW = make(map[string]compute.Tensor)
						}
						key := keys[next]
						if old, present := s.halW[key]; present {
							// Every prior consumer completed its readback before replacement.
							delete(s.halW, key)
							s.Backend.Free(old)
						}
						tt = s.uploadHostF32([]int{rotaryDim / 2, 2}, table, compute.MemoryActivation, "V4.1 inverse-RoPE table")
						s.halW[key] = tt
						tables[next] = tableEntry{values: table, tensor: tt, model: s.M, epoch: s.cacheGeometryEpoch}
						next = (next + 1) % len(tables)
					}
					*stage = "inverse-rope"
					rotated, err := operation.V41TailRoPERows(xt, tt, heads, headDim, rotaryDim)
					fresh := rotated.Buf() != nil && rotated.Backend() == s.Backend && rotated.Buf() != xt.Buf() && rotated.Buf() != tt.Buf()
					if fresh {
						owned[ownedCount] = rotated
						ownedCount++
					}
					if err != nil {
						return nil, err
					}
					if !fresh || rotated.Dtype != compute.F32 || rotated.Layout != compute.RowMajor || rotated.Quant != nil ||
						len(rotated.Shape) != 2 || rotated.Shape[0] != heads || rotated.Shape[1] != headDim {
						return nil, errV41TailRoPEResult
					}
					*stage = "output readback"
					values, valid := compute.ReadV41InverseRoPEOutput(s.Backend, rotated, out, headDim, rotaryDim)
					if !valid {
						return nil, errV41TailRoPEResult
					}
					return values, nil
				}()
				bodyComplete = true
				return result, cause
			}
			return run()
		})
	}
}
