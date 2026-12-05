package model

import (
	"testing"
)

func TestOptionalOrnithOracleGreedyDecodeMatchesHF(t *testing.T) {
	dir := ornithFixtureDir()
	m, oracle := loadFixtureDir(t, dir, true)
	for pi, p := range oracle.Prompts {
		s := m.NewSession()
		logits := s.Prefill(p.Ids)
		for step, want := range p.GreedyIds {
			got := argmax(logits)
			if got != want {
				t.Fatalf("prompt %d step %d: greedy token=%d want HF=%d", pi, step, got, want)
			}
			if step+1 < len(p.GreedyIds) {
				logits = s.Step(got)
			}
		}
	}
}
