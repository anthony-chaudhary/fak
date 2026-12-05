package model

import "slices"

func (o *v41ExpertCohortOptions) tileEnd(start, count int) int {
	if o == nil {
		return count // Cold prefill supplies one common triple.
	}
	first := o.triples[start]
	for end := start + 1; end < count; end++ {
		for i, weight := range o.triples[end] {
			prior := first[i]
			if weight.Buf() == nil || weight.Buf() != prior.Buf() || weight.Backend() != prior.Backend() ||
				weight.Dtype != prior.Dtype || weight.Layout != prior.Layout || weight.Quant != prior.Quant || !slices.Equal(weight.Shape, prior.Shape) {
				return end
			}
		}
	}
	return count
}
