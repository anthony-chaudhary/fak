package quantmatrix

import (
	"fmt"
	"math"
)

// GGMLCodebookSearchResult holds the outcome of Hessian-weighted codebook choice search.
type GGMLCodebookSearchResult struct {
	Indices     []int
	Scale       float64
	Dequantized []float64
	InitialLoss float64
	FinalLoss   float64
}

// GGMLCodebookChoiceSearch selects per-group codebook entries minimizing
// (w - scale*c)^T H (w - scale*c), followed by scale updates and refineSweeps
// coordinate-descent refinement passes across groups.
//
// weights has length numGroups*groupSize; hessian is a row-major [n x n] matrix
// where n = len(weights); codebook contains candidate vectors each of length groupSize.
func GGMLCodebookChoiceSearch(
	weights []float64,
	hessian []float64,
	codebook [][]float64,
	groupSize int,
	refineSweeps int,
) (*GGMLCodebookSearchResult, error) {
	n := len(weights)
	if n == 0 {
		return nil, fmt.Errorf("quantmatrix: weights must be non-empty")
	}
	if groupSize < 1 || n%groupSize != 0 {
		return nil, fmt.Errorf("quantmatrix: weights length %d not divisible by groupSize %d", n, groupSize)
	}
	if len(hessian) != n*n {
		return nil, fmt.Errorf("quantmatrix: hessian length %d != %d*%d", len(hessian), n, n)
	}
	if len(codebook) == 0 {
		return nil, fmt.Errorf("quantmatrix: codebook must be non-empty")
	}
	for k, entry := range codebook {
		if len(entry) != groupSize {
			return nil, fmt.Errorf("quantmatrix: codebook[%d] length %d != groupSize %d", k, len(entry), groupSize)
		}
	}
	if refineSweeps < 0 {
		return nil, fmt.Errorf("quantmatrix: refineSweeps must be >= 0, got %d", refineSweeps)
	}

	numGroups := n / groupSize
	indices := make([]int, numGroups)

	// Estimate initial scale from RMS weight magnitude vs RMS codebook magnitude.
	scale := initialCodebookScale(weights, codebook)

	// Initial pass: independent per-group Hessian-weighted argmin.
	for g := 0; g < numGroups; g++ {
		off := g * groupSize
		bestIdx := 0
		bestScore := math.Inf(1)
		for k, entry := range codebook {
			score := groupBlockQuadraticLoss(weights[off:off+groupSize], entry, scale, hessian, n, off)
			if score < bestScore {
				bestScore = score
				bestIdx = k
			}
		}
		indices[g] = bestIdx
	}

	cHat := materializeCodebook(codebook, indices, groupSize, n)
	initialLoss := fullQuadraticLoss(weights, cHat, scale, hessian, n)

	// Refinement sweeps: update optimal global scale, then coordinate-descent re-select each group
	// accounting for cross-group Hessian coupling.
	for sweep := 0; sweep < refineSweeps; sweep++ {
		scale = optimalQuadraticScale(weights, cHat, hessian, n, scale)
		for g := 0; g < numGroups; g++ {
			off := g * groupSize
			// Compute residual with group g zeroed out from cHat.
			saved := make([]float64, groupSize)
			copy(saved, cHat[off:off+groupSize])
			for i := 0; i < groupSize; i++ {
				cHat[off+i] = 0
			}
			// rOther[j] = weights[j] - scale*cHat[j] for j outside group g.
			rOther := make([]float64, n)
			for j := 0; j < n; j++ {
				if j >= off && j < off+groupSize {
					continue
				}
				rOther[j] = weights[j] - scale*cHat[j]
			}
			// Precompute H_{g, other} * rOther for cross-term 2 * e_g^T * H_{g, other} * rOther.
			crossVec := make([]float64, groupSize)
			for i := 0; i < groupSize; i++ {
				row := (off + i) * n
				var sum float64
				for j := 0; j < n; j++ {
					if j >= off && j < off+groupSize {
						continue
					}
					sum += hessian[row+j] * rOther[j]
				}
				crossVec[i] = sum
			}

			bestIdx := indices[g]
			bestScore := math.Inf(1)
			for k, entry := range codebook {
				diagScore := groupBlockQuadraticLoss(weights[off:off+groupSize], entry, scale, hessian, n, off)
				var crossScore float64
				for i := 0; i < groupSize; i++ {
					ei := weights[off+i] - scale*entry[i]
					crossScore += ei * crossVec[i]
				}
				total := diagScore + 2.0*crossScore
				if total < bestScore {
					bestScore = total
					bestIdx = k
				}
			}
			indices[g] = bestIdx
			copy(cHat[off:off+groupSize], codebook[bestIdx])
		}
	}
	if refineSweeps > 0 {
		scale = optimalQuadraticScale(weights, cHat, hessian, n, scale)
	}

	dequant := make([]float64, n)
	for i := 0; i < n; i++ {
		dequant[i] = scale * cHat[i]
	}
	finalLoss := fullQuadraticLoss(weights, cHat, scale, hessian, n)

	return &GGMLCodebookSearchResult{
		Indices:     indices,
		Scale:       scale,
		Dequantized: dequant,
		InitialLoss: initialLoss,
		FinalLoss:   finalLoss,
	}, nil
}

func initialCodebookScale(weights []float64, codebook [][]float64) float64 {
	var wSq float64
	for _, w := range weights {
		wSq += w * w
	}
	if wSq == 0 {
		return 0
	}
	var cSq float64
	var cCount int
	for _, entry := range codebook {
		for _, v := range entry {
			cSq += v * v
			cCount++
		}
	}
	if cSq == 0 || cCount == 0 {
		return 1.0
	}
	wRMS := math.Sqrt(wSq / float64(len(weights)))
	cRMS := math.Sqrt(cSq / float64(cCount))
	return wRMS / cRMS
}

func groupBlockQuadraticLoss(wGroup, cEntry []float64, scale float64, hessian []float64, n, off int) float64 {
	gSize := len(wGroup)
	errVec := make([]float64, gSize)
	for i := 0; i < gSize; i++ {
		errVec[i] = wGroup[i] - scale*cEntry[i]
	}
	var loss float64
	for i := 0; i < gSize; i++ {
		row := (off + i) * n
		var rowDot float64
		for j := 0; j < gSize; j++ {
			rowDot += hessian[row+off+j] * errVec[j]
		}
		loss += errVec[i] * rowDot
	}
	return loss
}

func materializeCodebook(codebook [][]float64, indices []int, groupSize, n int) []float64 {
	out := make([]float64, n)
	for g, idx := range indices {
		copy(out[g*groupSize:(g+1)*groupSize], codebook[idx])
	}
	return out
}

func optimalQuadraticScale(weights, cHat, hessian []float64, n int, fallback float64) float64 {
	var num, den float64
	for i := 0; i < n; i++ {
		row := i * n
		var hw, hc float64
		for j := 0; j < n; j++ {
			hij := hessian[row+j]
			hw += hij * weights[j]
			hc += hij * cHat[j]
		}
		num += cHat[i] * hw
		den += cHat[i] * hc
	}
	if den <= 1e-12 {
		return fallback
	}
	return num / den
}

func fullQuadraticLoss(weights, cHat []float64, scale float64, hessian []float64, n int) float64 {
	return fullQuadraticLossVec(weights, cHat, scale, hessian, n)
}

func fullQuadraticLossVec(weights, cHat []float64, scale float64, hessian []float64, n int) float64 {
	errVec := make([]float64, n)
	for i := 0; i < n; i++ {
		errVec[i] = weights[i] - scale*cHat[i]
	}
	var loss float64
	for i := 0; i < n; i++ {
		row := i * n
		var rowDot float64
		for j := 0; j < n; j++ {
			rowDot += hessian[row+j] * errVec[j]
		}
		loss += errVec[i] * rowDot
	}
	return loss
}
