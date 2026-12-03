package spec

import (
	"math"
	"math/rand"
	"reflect"
	"testing"
)

// synthTargetModel is a deterministic context-dependent target model over vocab [0..vocabSize-1].
type synthTargetModel struct {
	vocabSize int
}

func (m *synthTargetModel) probsForPrefix(prefix []int) []float64 {
	probs := make([]float64, m.vocabSize)
	h := 17
	for i, tok := range prefix {
		h = (h*31 + tok*(i+1) + 7) % 1000003
	}
	peak := h % m.vocabSize
	sum := 0.0
	for v := 0; v < m.vocabSize; v++ {
		val := 0.05
		if v == peak {
			val = 0.70
		} else if v == (peak+1)%m.vocabSize {
			val = 0.20
		}
		probs[v] = val
		sum += val
	}
	for v := range probs {
		probs[v] /= sum
	}
	return probs
}

func (m *synthTargetModel) VerifyBatch(prefixes [][]int, trees []DraftTree) []TargetTreeEval {
	evals := make([]TargetTreeEval, len(prefixes))
	for b, prefix := range prefixes {
		tree := trees[b]
		if len(tree.Nodes) == 0 {
			evals[b] = TargetTreeEval{RootProbs: m.probsForPrefix(prefix)}
			continue
		}
		nodePrefixes := make([][]int, len(tree.Nodes))
		targetProbs := make([][]float64, len(tree.Nodes))
		bonusProbs := make([][]float64, len(tree.Nodes))

		for i, node := range tree.Nodes {
			var ctx []int
			if node.Parent < 0 {
				ctx = append([]int(nil), prefix...)
			} else {
				ctx = append([]int(nil), nodePrefixes[node.Parent]...)
			}
			targetProbs[i] = m.probsForPrefix(ctx)
			nextCtx := append(ctx, node.Token)
			nodePrefixes[i] = nextCtx
			bonusProbs[i] = m.probsForPrefix(nextCtx)
		}
		evals[b] = TargetTreeEval{
			TargetProbs: targetProbs,
			BonusProbs:  bonusProbs,
		}
	}
	return evals
}

// synthDraftModel builds a 2-branch-at-depth-1 + linear-chain tree up to depth K,
// intentionally introducing occasional mismatches against synthTargetModel to exercise
// both tree-branch acceptance and lossless rejection/correction.
type synthDraftModel struct {
	target    *synthTargetModel
	vocabSize int
}

func (d *synthDraftModel) DraftTree(prefix []int, depth int) DraftTree {
	if depth <= 0 {
		return DraftTree{}
	}
	var nodes []DraftNode
	// Root level: propose 2 sibling candidates (one matching target peak most of the time,
	// one perturbed) so tree-verify exercises sibling selection.
	p0 := d.target.probsForPrefix(prefix)
	best0 := argmax(p0)
	alt0 := (best0 + 1) % d.vocabSize

	// Intentionally flip order every 3rd step to test rejection/fallback onto second sibling.
	firstTok, secondTok := best0, alt0
	if len(prefix)%3 == 0 {
		firstTok, secondTok = alt0, best0
	}

	q0 := make([]float64, d.vocabSize)
	copy(q0, p0)
	nodes = append(nodes, DraftNode{
		Token:      firstTok,
		Parent:     -1,
		Depth:      1,
		DraftProbs: q0,
	})
	nodes = append(nodes, DraftNode{
		Token:      secondTok,
		Parent:     -1,
		Depth:      1,
		DraftProbs: q0,
	})

	// Extend a linear chain from the matching branch up to depth K.
	parentIdx := 0
	if firstTok != best0 {
		parentIdx = 1
	}
	ctx := append(append([]int(nil), prefix...), best0)
	for lvl := 2; lvl <= depth; lvl++ {
		p := d.target.probsForPrefix(ctx)
		tok := argmax(p)
		// Introduce a deliberate mismatch at depth 3 when prefix len is odd.
		if lvl == 3 && len(prefix)%2 == 1 {
			tok = (tok + 2) % d.vocabSize
		}
		q := make([]float64, d.vocabSize)
		copy(q, p)
		idx := len(nodes)
		nodes = append(nodes, DraftNode{
			Token:      tok,
			Parent:     parentIdx,
			Depth:      lvl,
			DraftProbs: q,
		})
		parentIdx = idx
		ctx = append(ctx, tok)
	}

	return DraftTree{Nodes: nodes}
}

func TestE2ELosslessTreeVerifyBatchScaling(t *testing.T) {
	const (
		vocabSize = 16
		genTokens = 24
	)
	target := &synthTargetModel{vocabSize: vocabSize}
	draft := &synthDraftModel{target: target, vocabSize: vocabSize}
	sched := NewDepthScheduler(DefaultDepthScheduleConfig())

	batchSizes := []int{1, 4, 8, 16, 32}
	prevScheduledK := math.MaxInt

	for _, bs := range batchSizes {
		// Compute ground-truth autoregressive greedy sequences (K=0).
		initialPrefixes := make([][]int, bs)
		expected := make([][]int, bs)
		for i := 0; i < bs; i++ {
			initialPrefixes[i] = []int{i % vocabSize, (i*3 + 1) % vocabSize}
			seq := append([]int(nil), initialPrefixes[i]...)
			for len(seq)-len(initialPrefixes[i]) < genTokens {
				tok := argmax(target.probsForPrefix(seq))
				seq = append(seq, tok)
			}
			expected[i] = seq[:len(initialPrefixes[i])+genTokens]
		}

		// Run batched speculative tree-verify decoding with bs -> K scheduler.
		dec := &SpeculativeBatchDecoder{
			Scheduler: sched,
			Draft:     draft,
			Target:    target,
			Greedy:    true,
		}
		seqs := make([][]int, bs)
		for i := 0; i < bs; i++ {
			seqs[i] = append([]int(nil), initialPrefixes[i]...)
		}

		var stepK int
		steps := 0
		for {
			done := true
			for i := 0; i < bs; i++ {
				if len(seqs[i])-len(initialPrefixes[i]) < genTokens {
					done = false
					break
				}
			}
			if done {
				break
			}

			emitted, stats, err := dec.DecodeStep(seqs, BatchLoadState{BatchSize: bs})
			if err != nil {
				t.Fatalf("bs=%d DecodeStep failed: %v", bs, err)
			}
			if steps == 0 {
				stepK = stats.ScheduledDepth
			}
			steps++
			if stats.TotalDraftNodes == 0 {
				t.Fatalf("bs=%d expected non-zero draft nodes in mid-market regime", bs)
			}
			for i := 0; i < bs; i++ {
				seqs[i] = append(seqs[i], emitted[i]...)
			}
		}

		if stepK > prevScheduledK {
			t.Fatalf("bs=%d scheduled K=%d > prev K=%d (must taper monotonically)", bs, stepK, prevScheduledK)
		}
		prevScheduledK = stepK

		for i := 0; i < bs; i++ {
			got := seqs[i][:len(initialPrefixes[i])+genTokens]
			if !reflect.DeepEqual(got, expected[i]) {
				t.Fatalf("bs=%d seq=%d lossless mismatch:\n got: %v\nwant: %v", bs, i, got, expected[i])
			}
		}
	}
}

func TestVerifyTreeLosslessStochasticDistribution(t *testing.T) {
	// Verify that stochastic speculative sampling preserves the exact target marginal
	// distribution p when drafting from a skewed distribution q.
	p := []float64{0.50, 0.30, 0.15, 0.05}
	q := []float64{0.25, 0.45, 0.20, 0.10}
	bonus := []float64{0.25, 0.25, 0.25, 0.25}

	tree := DraftTree{
		Nodes: []DraftNode{
			{Token: 1, Parent: -1, Depth: 1, DraftProbs: q},
		},
	}
	eval := TargetTreeEval{
		TargetProbs: [][]float64{p},
		BonusProbs:  [][]float64{bonus},
	}

	const trials = 40000
	counts := make([]int, len(p))
	rng := rand.New(rand.NewSource(42))
	for i := 0; i < trials; i++ {
		tree.Nodes[0].Token = sampleCategorical(q, rng)
		res, err := VerifyTreeLossless(tree, eval, false, rng)
		if err != nil {
			t.Fatalf("VerifyTreeLossless failed: %v", err)
		}
		if len(res.EmittedTokens) == 0 {
			t.Fatal("expected at least 1 emitted token")
		}
		counts[res.EmittedTokens[0]]++
	}

	for tok, wantP := range p {
		gotP := float64(counts[tok]) / float64(trials)
		if math.Abs(gotP-wantP) > 0.015 {
			t.Fatalf("token %d empirical prob = %.4f, want %.4f (+/- 0.015)", tok, gotP, wantP)
		}
	}
}
