//go:build cuda && cgo

package ggufload

import (
	"errors"
	"fmt"
	"os"
	"strconv"
	"strings"
	"testing"
)

func swarmParityInt(t *testing.T, key string, def int) int {
	t.Helper()
	v := strings.TrimSpace(os.Getenv(key))
	if v == "" {
		return def
	}
	n, err := strconv.Atoi(v)
	if err != nil || n < 1 {
		t.Fatalf("%s=%q: want a positive integer", key, v)
	}
	return n
}

func swarmParityPrompts(n, prefixLen, suffixLen int, heldout bool) [][]int {
	base := inkling2OracleCases[0].prompt
	pref := make([]int, 0, prefixLen)
	for len(pref) < prefixLen {
		pref = append(pref, base[:min(len(base), prefixLen-len(pref))]...)
	}
	if heldout {
		pref[prefixLen-2]++
	}
	prompts := make([][]int, n)
	for i := range prompts {
		p := append([]int(nil), pref...)
		if suffixLen == 1 {
			p = append(p, 10+i)
		} else {
			p = append(p, 10+i%50, 10+i/50)
		}
		prompts[i] = p
	}
	return prompts
}

func swarmParityTok(s []int, j int) int {
	if j < len(s) {
		return s[j]
	}
	return -1
}

func TestInkling2SwarmCascadeParityCUDA(t *testing.T) {
	m, be := openInkling2CUDAForTest(t, "")
	defer m.Close()

	rows := swarmParityInt(t, "FAK_INKLING2_SWARM_PARITY_ROWS", 104)
	if rows < 100 && os.Getenv("FAK_INKLING2_SWARM_PARITY_ALLOW_SMALL") != "1" {
		t.Fatalf("rows=%d: the parity gate needs at least 100 rows (FAK_INKLING2_SWARM_PARITY_ALLOW_SMALL=1 for a smoke run)", rows)
	}
	suffix := swarmParityInt(t, "FAK_INKLING2_SWARM_PARITY_SUFFIX", 2)
	if suffix != 1 && suffix != 2 {
		t.Fatalf("FAK_INKLING2_SWARM_PARITY_SUFFIX=%d: want 1 or 2", suffix)
	}
	if suffix == 2 && rows > 50*50 {
		t.Fatalf("rows=%d: the two-token suffixes are distinct for at most 2500 rows", rows)
	}
	if suffix == 1 && rows > 2000-10 {
		t.Fatalf("rows=%d: the one-token suffix 10+i must stay below 2000 (at most 1990 rows)", rows)
	}
	tokens := swarmParityInt(t, "FAK_INKLING2_SWARM_PARITY_TOKENS", 32)
	cohort := swarmParityInt(t, "FAK_INKLING2_SWARM_PARITY_COHORT", 8)
	minPct := swarmParityInt(t, "FAK_INKLING2_SWARM_PARITY_MIN_ROWS_PCT", 75)
	strict := os.Getenv("FAK_INKLING2_SWARM_PARITY_STRICT") == "1"
	const prefix, ctx = 256, 512

	var diverged []string
	for _, fixture := range []struct {
		name    string
		heldout bool
	}{{"primary", false}, {"heldout", true}} {
		prompts := swarmParityPrompts(rows, prefix, suffix, fixture.heldout)
		rowsExact, tokensExact, idleCohorts, first := 0, 0, 0, "none"
		for lo := 0; lo < rows; lo += cohort {
			hi := min(lo+cohort, rows)
			t.Setenv("FAK_INKLING2_SWARM_CASCADE", "0")
			t.Setenv("FAK_INKLING2_COHORT_SHARED_PREFIX", "0")
			want, wantSt, err := inkling2BatchGreedy(m, be, prompts[lo:hi], tokens, ctx)
			if err != nil {
				t.Fatalf("%s rows %d-%d baseline: %v", fixture.name, lo, hi, err)
			}
			t.Setenv("FAK_INKLING2_SWARM_CASCADE", "1")
			t.Setenv("FAK_INKLING2_COHORT_SHARED_PREFIX", "16")
			got, gotSt, err := inkling2BatchGreedy(m, be, prompts[lo:hi], tokens, ctx)
			if err != nil {
				t.Fatalf("%s rows %d-%d cascade: %v", fixture.name, lo, hi, err)
			}
			for i := range want {
				exact := true
				for j := 0; j < tokens; j++ {
					g, w := swarmParityTok(got[i], j), swarmParityTok(want[i], j)
					if g == w {
						tokensExact++
						continue
					}
					exact = false
					if first == "none" {
						first = fmt.Sprintf("row=%d token=%d cascade_id=%d baseline_id=%d", lo+i, j, g, w)
					}
				}
				if exact {
					rowsExact++
				}
			}
			if gotSt.StateBytes >= wantSt.StateBytes {
				idleCohorts++
			}
		}
		t.Logf("swarm cascade parity: fixture=%s rows_exact=%d/%d tokens_exact=%d/%d cohort=%d tokens=%d prefix=%d suffix=%d cascade_idle_cohorts=%d strict=%t min_rows_pct=%d first_diverge=%s",
			fixture.name, rowsExact, rows, tokensExact, rows*tokens, cohort, tokens, prefix, suffix, idleCohorts, strict, minPct, first)
		if strict && rowsExact != rows {
			diverged = append(diverged, fixture.name+": "+first)
		} else if !strict && rowsExact*100 < rows*minPct {
			diverged = append(diverged, fmt.Sprintf("%s: rows_exact=%d/%d below min_rows_pct=%d (%s)", fixture.name, rowsExact, rows, minPct, first))
		}
		if idleCohorts > 0 {
			diverged = append(diverged, fmt.Sprintf("%s: cascade did not engage in %d cohorts", fixture.name, idleCohorts))
		}
	}
	if len(diverged) > 0 {
		t.Errorf("cascade parity failed: %s", strings.Join(diverged, "; "))
	}
}

func TestInkling2SwarmBenchCUDA(t *testing.T) {
	m, be := openInkling2CUDAForTest(t, "FAK_INKLING2_SWARM_BENCH")
	defer m.Close()

	prefLen := 4096
	if v, err := strconv.Atoi(os.Getenv("FAK_INKLING2_SWARM_PREF")); err == nil && v > 0 {
		prefLen = v
	}
	n := 64
	if v, err := strconv.Atoi(os.Getenv("FAK_INKLING2_BENCH")); err == nil && v > 1 {
		n = v
	}
	ctx := prefLen + n + 8
	base := inkling2OracleCases[0].prompt
	pref := make([]int, 0, prefLen)
	for len(pref) < prefLen {
		rem := prefLen - len(pref)
		if rem >= len(base) {
			pref = append(pref, base...)
		} else {
			pref = append(pref, base[:rem]...)
		}
	}

	t.Setenv("FAK_INKLING2_SWARM_CASCADE", "1")
	t.Setenv("FAK_INKLING2_COHORT_SHARED_PREFIX", "16")
	t.Setenv("FAK_INKLING2_MAX_BATCH", "512")

	for _, f := range strings.Split(os.Getenv("FAK_INKLING2_SWARM_BENCH"), ",") {
		c, err := strconv.Atoi(strings.TrimSpace(f))
		if err != nil || c < 1 {
			t.Fatalf("bad batch size %q", f)
		}
		prompts := make([][]int, c)
		for i := range prompts {
			prompts[i] = append(append([]int(nil), pref...), 10+(i%50))
		}
		got, st, err := inkling2BatchGreedy(m, be, prompts, n, ctx)
		var refused *Inkling2BatchMemoryError
		if errors.As(err, &refused) {
			t.Logf("swarm bench: C=%d P=%d refused: %v", c, prefLen, err)
			continue
		}
		if err != nil {
			t.Fatalf("C=%d: %v", c, err)
		}
		agg := st.AggregateTokensPerSecond()
		t.Logf("swarm bench: C=%d P=%d decode %d steps %s = %.2f aggregate tok/s (%.2f tok/s/seq, %.3f ms/step) state=%.1f MiB need=%.1f MiB freeAfter=%s tok0=%v",
			c, prefLen, st.DecodeSteps, st.Decode, agg, agg/float64(c),
			st.Decode.Seconds()*1000/float64(max(st.DecodeSteps, 1)),
			float64(st.StateBytes)/(1<<20), float64(st.NeedBytes)/(1<<20),
			fmt.Sprintf("%.1f MiB", float64(st.FreeAfter)/(1<<20)),
			got[0][:min(4, len(got[0]))])
	}
}
