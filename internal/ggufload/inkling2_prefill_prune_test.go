package ggufload

import (
	"math"
	"math/rand"
	"slices"
	"testing"
)

func softmaxKL(logitsP, logitsQ []float64) float64 {
	maxP := logitsP[0]
	maxQ := logitsQ[0]
	for i := 1; i < len(logitsP); i++ {
		if logitsP[i] > maxP {
			maxP = logitsP[i]
		}
		if logitsQ[i] > maxQ {
			maxQ = logitsQ[i]
		}
	}
	var sumP, sumQ float64
	p := make([]float64, len(logitsP))
	q := make([]float64, len(logitsQ))
	for i := range logitsP {
		p[i] = math.Exp(logitsP[i] - maxP)
		q[i] = math.Exp(logitsQ[i] - maxQ)
		sumP += p[i]
		sumQ += q[i]
	}
	var kl float64
	for i := range p {
		pi := p[i] / sumP
		qi := q[i] / sumQ
		if pi > 1e-12 {
			if qi < 1e-12 {
				qi = 1e-12
			}
			kl += pi * math.Log(pi/qi)
		}
	}
	return kl
}

func makeZipfRouterBatch(seed int64, T, k, nExperts int) ([]int32, []float32) {
	rng := rand.New(rand.NewSource(seed))
	ids := make([]int32, T*k)
	wts := make([]float32, T*k)
	perm := make([]int32, nExperts)
	for i := range perm {
		perm[i] = int32(i)
	}
	for t := 0; t < T; t++ {
		for i := nExperts - 1; i > 0; i-- {
			j := rng.Intn(i + 1)
			perm[i], perm[j] = perm[j], perm[i]
		}
		var sum float64
		raw := make([]float64, k)
		for r := 0; r < k; r++ {
			alpha := 1.45 + 0.35*rng.Float64()
			raw[r] = math.Pow(float64(r+1), -alpha) * (0.9 + 0.2*rng.Float64())
			sum += raw[r]
		}
		slotOrder := rng.Perm(k)
		for r := 0; r < k; r++ {
			slot := t*k + slotOrder[r]
			ids[slot] = perm[r]
			wts[slot] = float32(raw[r] / sum)
		}
	}
	return ids, wts
}

func TestInkling2PrefillBreakthroughPruningParity(t *testing.T) {
	t.Run("ExpertMassPruning", func(t *testing.T) {
		const (
			T        = 512
			k        = 8
			minK     = 2
			nExperts = 64
			vocab    = 64
		)
		origIDs, origWts := makeZipfRouterBatch(42, T, k, nExperts)

		rng := rand.New(rand.NewSource(99))
		expertProj := make([][]float64, nExperts)
		for e := 0; e < nExperts; e++ {
			expertProj[e] = make([]float64, vocab)
			for v := 0; v < vocab; v++ {
				expertProj[e][v] = rng.NormFloat64() * 0.35
			}
		}

		taus := []float64{1.0, 0.90, 0.85, 0.75}
		prevKept := T*k + 1
		for _, tau := range taus {
			ids := slices.Clone(origIDs)
			wts := slices.Clone(origWts)
			kept, total := prunePrefillExpertsByMass(ids, wts, T, k, tau, minK)
			if total != T*k {
				t.Fatalf("tau=%.2f total=%d want %d", tau, total, T*k)
			}
			if tau >= 1.0 {
				if kept != total {
					t.Fatalf("tau=1.0 kept=%d want %d", kept, total)
				}
				for i := range ids {
					if ids[i] != origIDs[i] || math.Float32bits(wts[i]) != math.Float32bits(origWts[i]) {
						t.Fatalf("tau=1.0 modified slot %d", i)
					}
				}
			} else {
				if kept >= total {
					t.Fatalf("tau=%.2f expected pruning, got kept=%d total=%d", tau, kept, total)
				}
				if kept > prevKept {
					t.Fatalf("tau=%.2f kept=%d > prevKept=%d", tau, kept, prevKept)
				}
			}
			prevKept = kept

			var maxMassErr float64
			var sumKL float64
			logitsP := make([]float64, vocab)
			logitsQ := make([]float64, vocab)

			for tok := 0; tok < T; tok++ {
				clear(logitsP)
				clear(logitsQ)
				var massOrig, massPruned float64
				activeCount := 0
				for j := 0; j < k; j++ {
					slot := tok*k + j
					wo := float64(origWts[slot])
					wp := float64(wts[slot])
					massOrig += wo
					massPruned += wp
					eo := origIDs[slot]
					ep := ids[slot]
					for v := 0; v < vocab; v++ {
						logitsP[v] += wo * expertProj[eo][v]
						if ep >= 0 && wp > 0 {
							logitsQ[v] += wp * expertProj[ep][v]
						}
					}
					if ep == -1 {
						if wp != 0 {
							t.Fatalf("tau=%.2f dropped slot %d has nonzero weight %v", tau, slot, wp)
						}
					} else {
						activeCount++
					}
				}
				if activeCount < minK {
					t.Fatalf("tau=%.2f token %d activeCount=%d < minK=%d", tau, tok, activeCount, minK)
				}
				if err := math.Abs(massPruned - massOrig); err > maxMassErr {
					maxMassErr = err
				}
				sumKL += softmaxKL(logitsP, logitsQ)
			}

			meanKL := sumKL / float64(T)
			speedup := float64(total) / float64(kept)
			t.Logf("tau=%.2f kept=%d/%d (%.1f%%) theo_moe_speedup=%.2fx max_mass_err=%.2e mean_kl=%.6f",
				tau, kept, total, 100*float64(kept)/float64(total), speedup, maxMassErr, meanKL)

			if tau >= 1.0 && (maxMassErr != 0 || meanKL != 0) {
				t.Fatalf("tau=1.0 expected exact 0 error, got massErr=%v meanKL=%v", maxMassErr, meanKL)
			}
			if maxMassErr > 1e-5 {
				t.Fatalf("tau=%.2f mass conservation error too high: %v", tau, maxMassErr)
			}
			if meanKL > 0.05 {
				t.Fatalf("tau=%.2f mean KL too high: %v", tau, meanKL)
			}
		}
	})

	t.Run("LoopCoreSalienceMasking", func(t *testing.T) {
		const (
			T            = 256
			hidden       = 128
			sinkTokens   = 4
			recentTokens = 32
		)
		states := make([]float32, T*hidden)
		for tok := 0; tok < T; tok++ {
			scale := float32(0.1)
			if tok >= sinkTokens && tok < T-recentTokens && tok%2 == 0 {
				scale = 3.0
			}
			for h := 0; h < hidden; h++ {
				states[tok*hidden+h] = scale * float32((h%7)+1)
			}
		}

		for _, keepRatio := range []float64{1.0, 0.50, 0.33} {
			active := selectLoopCoreActiveTokens(states, T, hidden, keepRatio, sinkTokens, recentTokens)
			wantCount := int(math.Ceil(keepRatio * float64(T)))
			if wantCount < sinkTokens+recentTokens {
				wantCount = sinkTokens + recentTokens
			}
			if wantCount > T {
				wantCount = T
			}
			if len(active) != wantCount {
				t.Fatalf("keepRatio=%.2f len(active)=%d want %d", keepRatio, len(active), wantCount)
			}
			if !slices.IsSorted(active) {
				t.Fatalf("keepRatio=%.2f active indices not sorted", keepRatio)
			}

			activeSet := make(map[int]bool, len(active))
			for _, idx := range active {
				activeSet[idx] = true
			}
			for i := 0; i < sinkTokens; i++ {
				if !activeSet[i] {
					t.Fatalf("keepRatio=%.2f missing sink token %d", keepRatio, i)
				}
			}
			for i := T - recentTokens; i < T; i++ {
				if !activeSet[i] {
					t.Fatalf("keepRatio=%.2f missing recent token %d", keepRatio, i)
				}
			}
			if keepRatio == 0.33 {
				for _, idx := range active {
					if idx >= sinkTokens && idx < T-recentTokens && idx%2 != 0 {
						t.Fatalf("keepRatio=%.2f selected low-salience odd middle token %d", keepRatio, idx)
					}
				}
			}

			fullStates := slices.Clone(states)
			activeOut := make([]float32, len(active)*hidden)
			for i := range activeOut {
				activeOut[i] = 99.0 + float32(i%5)
			}
			scatterPass0Residuals(fullStates, activeOut, active, hidden)

			for tok := 0; tok < T; tok++ {
				row := fullStates[tok*hidden : (tok+1)*hidden]
				if activeSet[tok] {
					pos := slices.Index(active, tok)
					wantRow := activeOut[pos*hidden : (pos+1)*hidden]
					if !slices.Equal(row, wantRow) {
						t.Fatalf("keepRatio=%.2f active token %d not scattered", keepRatio, tok)
					}
				} else {
					origRow := states[tok*hidden : (tok+1)*hidden]
					if !slices.Equal(row, origRow) {
						t.Fatalf("keepRatio=%.2f skipped token %d was mutated", keepRatio, tok)
					}
				}
			}
			t.Logf("keepRatio=%.2f active=%d/%d (%.1f%%) sink=%d recent=%d",
				keepRatio, len(active), T, 100*float64(len(active))/float64(T), sinkTokens, recentTokens)
		}
	})

	t.Run("EnvParsing", func(t *testing.T) {
		t.Setenv("FAK_INKLING2_PREFILL_EXPERT_MASS", "")
		t.Setenv("FAK_INKLING2_PREFILL_LOOP_KEEP", "")
		if got := inkling2PrefillExpertMass(); got != 1.0 {
			t.Fatalf("unset expert mass = %v want 1.0", got)
		}
		if got := inkling2PrefillLoopKeep(); got != 1.0 {
			t.Fatalf("unset loop keep = %v want 1.0", got)
		}

		t.Setenv("FAK_INKLING2_PREFILL_EXPERT_MASS", "0.85")
		t.Setenv("FAK_INKLING2_PREFILL_LOOP_KEEP", "0.50")
		if got := inkling2PrefillExpertMass(); got != 0.85 {
			t.Fatalf("expert mass = %v want 0.85", got)
		}
		if got := inkling2PrefillLoopKeep(); got != 0.50 {
			t.Fatalf("loop keep = %v want 0.50", got)
		}

		t.Setenv("FAK_INKLING2_PREFILL_EXPERT_MASS", "-0.5")
		t.Setenv("FAK_INKLING2_PREFILL_LOOP_KEEP", "1.5")
		if got := inkling2PrefillExpertMass(); got != 1.0 {
			t.Fatalf("negative expert mass = %v want 1.0", got)
		}
		if got := inkling2PrefillLoopKeep(); got != 1.0 {
			t.Fatalf("clamped loop keep = %v want 1.0", got)
		}
	})
}

func BenchmarkInkling2PrefillPrune(b *testing.B) {
	b.Run("ExpertMass_T512_K8_Tau085", func(b *testing.B) {
		const T, k = 512, 8
		origIDs, origWts := makeZipfRouterBatch(7, T, k, 64)
		ids := make([]int32, len(origIDs))
		wts := make([]float32, len(origWts))
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			copy(ids, origIDs)
			copy(wts, origWts)
			prunePrefillExpertsByMass(ids, wts, T, k, 0.85, 2)
		}
	})

	b.Run("LoopCoreMaskAndScatter_T512_H1024_Keep050", func(b *testing.B) {
		const T, hidden = 512, 1024
		states := make([]float32, T*hidden)
		for i := range states {
			states[i] = float32(i%19) * 0.1
		}
		activeOut := make([]float32, (T/2)*hidden)
		for i := range activeOut {
			activeOut[i] = 1.0
		}
		fullStates := make([]float32, T*hidden)
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			active := selectLoopCoreActiveTokens(states, T, hidden, 0.50, 4, 32)
			scatterPass0Residuals(fullStates, activeOut, active, hidden)
		}
	})
}
