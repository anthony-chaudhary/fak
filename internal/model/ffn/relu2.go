// Package ffn contains dependency-light feed-forward network composition helpers.
package ffn

import "fmt"

// ReLU2 returns the squared ReLU activation max(0, x)^2.
func ReLU2(x float32) float32 {
	if x <= 0 {
		return 0
	}
	return x * x
}

// ReLU2InPlace applies ReLU2 elementwise to up in increasing index order.
//
// The caller owns up. Every contract check runs before the first mutation, so
// an empty slice returns an error without side effects.
func ReLU2InPlace(up []float32) error {
	if len(up) == 0 {
		return fmt.Errorf("ffn: up must be nonempty")
	}
	for i := range up {
		up[i] = ReLU2(up[i])
	}
	return nil
}

// NonGatedReLU2 applies ReLU2 in place to an already-projected up row and
// projects the activated row through down exactly once: down(ReLU2(up)).
//
// The caller owns up. Every contract check runs before the first mutation, so a
// refused call leaves up byte-identical. Down errors are returned unchanged.
func NonGatedReLU2(up []float32, down DownProject) ([]float32, error) {
	if down == nil {
		return nil, fmt.Errorf("ffn: down projection is nil")
	}
	if err := ReLU2InPlace(up); err != nil {
		return nil, err
	}
	return down(up)
}

// NonGatedReLU2Forward evaluates a pure-Go non-gated ReLU^2 feed-forward layer:
// out = wDown @ ReLU2(wUp @ x).
//
// Weight matrices are row-major: wUp has shape [interDim, inDim] and wDown has
// shape [outDim, interDim].
func NonGatedReLU2Forward(x, wUp, wDown []float32, inDim, interDim, outDim int) ([]float32, error) {
	if inDim <= 0 || interDim <= 0 || outDim <= 0 {
		return nil, fmt.Errorf("ffn: invalid dimensions in=%d inter=%d out=%d", inDim, interDim, outDim)
	}
	if len(x) != inDim {
		return nil, fmt.Errorf("ffn: x length %d does not match inDim %d", len(x), inDim)
	}
	if len(wUp) < interDim*inDim {
		return nil, fmt.Errorf("ffn: wUp length %d < interDim*inDim %d", len(wUp), interDim*inDim)
	}
	if len(wDown) < outDim*interDim {
		return nil, fmt.Errorf("ffn: wDown length %d < outDim*interDim %d", len(wDown), outDim*interDim)
	}

	hidden := make([]float32, interDim)
	for i := 0; i < interDim; i++ {
		row := wUp[i*inDim : (i+1)*inDim]
		var dot float32
		for j := 0; j < inDim; j++ {
			dot += row[j] * x[j]
		}
		hidden[i] = dot
	}

	return NonGatedReLU2(hidden, func(act []float32) ([]float32, error) {
		out := make([]float32, outDim)
		for i := 0; i < outDim; i++ {
			row := wDown[i*interDim : (i+1)*interDim]
			var dot float32
			for j := 0; j < interDim; j++ {
				dot += row[j] * act[j]
			}
			out[i] = dot
		}
		return out, nil
	})
}
