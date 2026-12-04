package spec

import (
	"fmt"
	"math/rand"
)

// DraftNode represents a single candidate token in a speculative draft tree.
// Nodes are indexed 0..N-1 in topological (parent-before-child) order.
// Root children have Parent == -1 and Depth == 1.
type DraftNode struct {
	Token      int
	Parent     int
	Depth      int
	DraftProbs []float64
}

// DraftTree holds a candidate token tree of depth <= K for one sequence.
type DraftTree struct {
	Nodes []DraftNode
}

// TargetTreeEval holds the target model's probability distributions for every node
// in a DraftTree (TargetProbs[i] is the target distribution predicting node i's token
// given the sequence prefix + node i's ancestors), plus BonusProbs[i] which is the
// target distribution for the *next* token after accepting node i.
type TargetTreeEval struct {
	TargetProbs [][]float64
	BonusProbs  [][]float64
	// RootProbs is used when the tree is empty (K == 0) to sample/pick 1 token.
	RootProbs []float64
}

// TreeVerifyResult records the outcome of lossless tree verification for one step.
type TreeVerifyResult struct {
	// EmittedTokens are the verified tokens to append (1..K+1 tokens).
	EmittedTokens []int
	// AcceptedDraftCount is how many drafted tree tokens were accepted before
	// either a correction or bonus token was emitted.
	AcceptedDraftCount int
	// DraftedNodeCount is the total number of candidate nodes in the verified tree.
	DraftedNodeCount int
}

// VerifyTreeLossless performs lossless speculative tree verification.
//
// When greedy is true, a draft node is accepted iff its token equals argmax(targetProbs),
// and on rejection (or empty tree) argmax(targetProbs) is emitted as the exact target
// token, guaranteeing token-for-token equivalence with greedy autoregressive decoding.
//
// When greedy is false, standard speculative rejection sampling (u < p(x)/q(x)) with
// residual distribution norm(max(0, p - q)) is used, preserving the exact target
// marginal distribution.
func VerifyTreeLossless(tree DraftTree, eval TargetTreeEval, greedy bool, rng *rand.Rand) (TreeVerifyResult, error) {
	if rng == nil {
		greedy = true
	}
	n := len(tree.Nodes)
	if n == 0 {
		if len(eval.RootProbs) == 0 {
			return TreeVerifyResult{}, fmt.Errorf("spec: empty draft tree requires non-empty RootProbs")
		}
		tok := sampleOrArgmax(eval.RootProbs, greedy, rng)
		return TreeVerifyResult{
			EmittedTokens:      []int{tok},
			AcceptedDraftCount: 0,
			DraftedNodeCount:   0,
		}, nil
	}
	if len(eval.TargetProbs) != n || len(eval.BonusProbs) != n {
		return TreeVerifyResult{}, fmt.Errorf("spec: eval length mismatch (nodes=%d target=%d bonus=%d)", n, len(eval.TargetProbs), len(eval.BonusProbs))
	}

	// Build adjacency list from parent -> children in node order.
	children := make([][]int, n)
	var roots []int
	for i, node := range tree.Nodes {
		if node.Parent < 0 {
			roots = append(roots, i)
		} else {
			if node.Parent >= i {
				return TreeVerifyResult{}, fmt.Errorf("spec: draft node %d has non-topological parent %d", i, node.Parent)
			}
			children[node.Parent] = append(children[node.Parent], i)
		}
	}

	var emitted []int
	accepted := 0
	lastAcceptedNode := -1
	candidates := roots

	for len(candidates) > 0 {
		// Evaluate sibling candidates at this level.
		acceptedIdx := -1
		var rejectedProbs []float64
		var rejectedDraft []float64

		for _, idx := range candidates {
			node := tree.Nodes[idx]
			p := eval.TargetProbs[idx]
			q := node.DraftProbs
			if node.Token < 0 || node.Token >= len(p) || node.Token >= len(q) {
				return TreeVerifyResult{}, fmt.Errorf("spec: node %d token %d out of vocab range", idx, node.Token)
			}

			if greedy {
				if node.Token == argmax(p) {
					acceptedIdx = idx
					break
				}
				rejectedProbs = p
				rejectedDraft = q
			} else {
				px := p[node.Token]
				qx := q[node.Token]
				accept := false
				if qx <= 0 {
					accept = px > 0
				} else if px >= qx {
					accept = true
				} else {
					accept = rng.Float64() < (px / qx)
				}
				if accept {
					acceptedIdx = idx
					break
				}
				rejectedProbs = p
				rejectedDraft = q
			}
		}

		if acceptedIdx >= 0 {
			emitted = append(emitted, tree.Nodes[acceptedIdx].Token)
			accepted++
			lastAcceptedNode = acceptedIdx
			candidates = children[acceptedIdx]
			continue
		}

		// All siblings at this level were rejected: emit correction token from target/residual.
		var corr int
		if greedy {
			corr = argmax(rejectedProbs)
		} else {
			corr = sampleResidual(rejectedProbs, rejectedDraft, rng)
		}
		emitted = append(emitted, corr)
		return TreeVerifyResult{
			EmittedTokens:      emitted,
			AcceptedDraftCount: accepted,
			DraftedNodeCount:   n,
		}, nil
	}

	// Reached a leaf with all ancestors accepted: emit 1 bonus token from BonusProbs.
	if lastAcceptedNode >= 0 {
		bonus := sampleOrArgmax(eval.BonusProbs[lastAcceptedNode], greedy, rng)
		emitted = append(emitted, bonus)
	}
	return TreeVerifyResult{
		EmittedTokens:      emitted,
		AcceptedDraftCount: accepted,
		DraftedNodeCount:   n,
	}, nil
}

// DraftModel generates a candidate DraftTree of depth K for a sequence prefix.
type DraftModel interface {
	DraftTree(prefix []int, depth int) DraftTree
}

// TargetModel evaluates a batch of (prefix, DraftTree) pairs in a single verify step.
type TargetModel interface {
	VerifyBatch(prefixes [][]int, trees []DraftTree) []TargetTreeEval
}

// BatchStepStats summarizes one batched speculative decode iteration.
type BatchStepStats struct {
	BatchSize       int
	ScheduledDepth  int
	TotalDraftNodes int
	TotalAccepted   int
	TotalEmitted    int
	DecisionReason  string
}

// SpeculativeBatchDecoder orchestrates load-aware bs -> K scheduling and lossless
// tree verification across a batch of active sequences.
type SpeculativeBatchDecoder struct {
	Scheduler *DepthScheduler
	Draft     DraftModel
	Target    TargetModel
	Greedy    bool
	RNG       *rand.Rand
}

// DecodeStep runs one batched speculative decode step for all sequences in prefixes,
// returning the newly emitted tokens per sequence and step statistics.
func (d *SpeculativeBatchDecoder) DecodeStep(prefixes [][]int, loadState BatchLoadState) ([][]int, BatchStepStats, error) {
	bs := len(prefixes)
	if bs == 0 {
		return nil, BatchStepStats{}, nil
	}
	state := loadState
	state.BatchSize = bs
	decision := d.Scheduler.Schedule(state)

	trees := make([]DraftTree, bs)
	totalDraft := 0
	if decision.Depth > 0 && d.Draft != nil {
		for i, p := range prefixes {
			trees[i] = d.Draft.DraftTree(p, decision.Depth)
			totalDraft += len(trees[i].Nodes)
		}
	}

	evals := d.Target.VerifyBatch(prefixes, trees)
	if len(evals) != bs {
		return nil, BatchStepStats{}, fmt.Errorf("spec: target VerifyBatch returned %d evals for batch size %d", len(evals), bs)
	}

	emittedBatch := make([][]int, bs)
	totalAccepted := 0
	totalEmitted := 0
	for i := 0; i < bs; i++ {
		res, err := VerifyTreeLossless(trees[i], evals[i], d.Greedy, d.RNG)
		if err != nil {
			return nil, BatchStepStats{}, err
		}
		emittedBatch[i] = res.EmittedTokens
		totalAccepted += res.AcceptedDraftCount
		totalEmitted += len(res.EmittedTokens)
	}

	return emittedBatch, BatchStepStats{
		BatchSize:       bs,
		ScheduledDepth:  decision.Depth,
		TotalDraftNodes: totalDraft,
		TotalAccepted:   totalAccepted,
		TotalEmitted:    totalEmitted,
		DecisionReason:  decision.Reason,
	}, nil
}

func argmax(probs []float64) int {
	if len(probs) == 0 {
		return 0
	}
	bestIdx := 0
	bestVal := probs[0]
	for i := 1; i < len(probs); i++ {
		if probs[i] > bestVal {
			bestVal = probs[i]
			bestIdx = i
		}
	}
	return bestIdx
}

func sampleOrArgmax(probs []float64, greedy bool, rng *rand.Rand) int {
	if greedy || rng == nil {
		return argmax(probs)
	}
	return sampleCategorical(probs, rng)
}

func sampleResidual(p, q []float64, rng *rand.Rand) int {
	res := make([]float64, len(p))
	sum := 0.0
	for i := range p {
		qi := 0.0
		if i < len(q) {
			qi = q[i]
		}
		diff := p[i] - qi
		if diff > 0 {
			res[i] = diff
			sum += diff
		}
	}
	if sum <= 0 {
		return sampleCategorical(p, rng)
	}
	for i := range res {
		res[i] /= sum
	}
	return sampleCategorical(res, rng)
}

func sampleCategorical(probs []float64, rng *rand.Rand) int {
	if rng == nil {
		return argmax(probs)
	}
	sum := 0.0
	for _, p := range probs {
		if p > 0 {
			sum += p
		}
	}
	if sum <= 0 {
		return 0
	}
	r := rng.Float64() * sum
	acc := 0.0
	for i, p := range probs {
		if p <= 0 {
			continue
		}
		acc += p
		if r <= acc {
			return i
		}
	}
	return len(probs) - 1
}
