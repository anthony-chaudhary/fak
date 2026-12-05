package model

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"testing"
)

const (
	v41SelectionRefPath   = "testdata/v41_oracle/selection_reference.json"
	v41SelectionRefSchema = "fak-v41-oracle-selection-reference/1"
	v41SelectionRefRung   = "HAND-DERIVED-FROM-REFERENCE-EQUATIONS"
)

type v41SelectionRefCase struct {
	Name        string    `json:"name"`
	Description string    `json:"description"`
	Arm         string    `json:"arm"`
	Logits      []float32 `json:"logits"`
	CompressLen int       `json:"compress_len"`
	TopK        int       `json:"top_k"`
	Offset      int       `json:"offset"`
	Candidates  *[]bool   `json:"candidates"`
	Rows        []int32   `json:"rows"`
	NaiveRows   []int32   `json:"naive_positional_rows"`
}

type v41SelectionRefFixture struct {
	Schema    string                `json:"schema"`
	Rung      string                `json:"rung"`
	Revision  string                `json:"revision"`
	Semantics string                `json:"semantics"`
	Cases     []v41SelectionRefCase `json:"cases"`
}

func v41SelectionRefRowsExec(logits []float32, compressLen, topK, offset int, candidates []bool) []int32 {
	type ranked struct {
		pos     int
		score   float64
		visible bool
	}
	rows := make([]ranked, 0, len(logits))
	for t := 0; t < len(logits); t++ {
		vis := t < compressLen && (candidates == nil || candidates[t])
		score := float64(logits[t])
		if !vis {
			score = math.Inf(-1)
		}
		rows = append(rows, ranked{pos: t, score: score, visible: vis})
	}
	for i := 1; i < len(rows); i++ {
		for j := i; j > 0; j-- {
			better := rows[j].score > rows[j-1].score ||
				(rows[j].score == rows[j-1].score && rows[j].pos < rows[j-1].pos)
			if !better {
				break
			}
			rows[j], rows[j-1] = rows[j-1], rows[j]
		}
	}
	keep := topK
	if keep > len(rows) {
		keep = len(rows)
	}
	rows = rows[:keep]
	for i := 1; i < len(rows); i++ {
		for j := i; j > 0 && rows[j].pos < rows[j-1].pos; j-- {
			rows[j], rows[j-1] = rows[j-1], rows[j]
		}
	}
	out := make([]int32, 0, keep)
	for _, r := range rows {
		if !r.visible {
			out = append(out, -1)
			continue
		}
		out = append(out, int32(r.pos+offset))
	}
	return out
}

func v41SelectionRefNaiveRows(compressLen, topK, offset int) []int32 {
	out := make([]int32, 0, topK)
	start := compressLen - topK
	if start < 0 {
		start = 0
	}
	for i := 0; i < topK; i++ {
		pos := start + i
		if pos >= compressLen {
			out = append(out, -1)
			continue
		}
		out = append(out, int32(pos+offset))
	}
	return out
}

func v41SelectionRefMask(c v41SelectionRefCase) []bool {
	if c.Candidates == nil {
		return nil
	}
	return *c.Candidates
}

func TestV41SelectionReferenceVector(t *testing.T) {
	raw, err := os.ReadFile(filepath.Join(v41SelectionRefPath))
	if err != nil {
		t.Fatalf("read selection reference fixture: %v", err)
	}
	var want v41SelectionRefFixture
	if err := json.Unmarshal(raw, &want); err != nil {
		t.Fatalf("decode selection reference fixture: %v", err)
	}
	if want.Schema != v41SelectionRefSchema {
		t.Fatalf("fixture schema %q, want %q", want.Schema, v41SelectionRefSchema)
	}
	if want.Rung != v41SelectionRefRung {
		t.Fatalf("fixture rung %q, want %q", want.Rung, v41SelectionRefRung)
	}
	if want.Revision != v41OracleRevision {
		t.Fatalf("fixture revision %q, want pinned %q", want.Revision, v41OracleRevision)
	}
	if len(want.Cases) < 3 {
		t.Fatalf("fixture carries %d cases, want >= 3 (unmasked, tie, control)", len(want.Cases))
	}

	for _, c := range want.Cases {
		got := v41SelectionRefRowsExec(c.Logits, c.CompressLen, c.TopK, c.Offset, v41SelectionRefMask(c))
		if !v41RefRowsEqual(got, c.Rows) {
			t.Fatalf("case %q: fixture rows %v are stale; the reference equation now yields %v",
				c.Name, c.Rows, got)
		}
		naive := v41SelectionRefNaiveRows(c.CompressLen, c.TopK, c.Offset)
		if !v41RefRowsEqual(naive, c.NaiveRows) {
			t.Fatalf("case %q: recorded positional rows %v are stale, want %v",
				c.Name, c.NaiveRows, naive)
		}
	}

	discriminating := 0
	for _, c := range want.Cases {
		if !v41RefRowsEqual(c.Rows, c.NaiveRows) {
			discriminating++
		}
	}
	if discriminating < 2 {
		t.Fatalf("only %d cases disagree with the positional run; the vector is vacuous", discriminating)
	}

	for _, c := range want.Cases {
		c := c
		t.Run(c.Name, func(t *testing.T) {
			rows, err := V41SelectIndexRows(c.Logits, c.CompressLen, c.TopK, c.Offset, v41SelectionRefMask(c))
			if err != nil {
				t.Fatalf("V41SelectIndexRows: %v", err)
			}
			if !reflect.DeepEqual(rows, c.Rows) {
				t.Fatalf("rows = %v, want fixture %v", rows, c.Rows)
			}
		})
	}

	t.Run("unmasked_arm_is_covered_and_non_vacuous", func(t *testing.T) {
		unmasked, unmaskedDiscriminating := 0, 0
		for _, c := range want.Cases {
			if c.Candidates != nil {
				continue
			}
			unmasked++
			rows, err := V41SelectIndexRows(c.Logits, c.CompressLen, c.TopK, c.Offset, nil)
			if err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(rows, c.Rows) {
				t.Fatalf("case %q unmasked rows = %v, want %v", c.Name, rows, c.Rows)
			}
			if !v41RefRowsEqual(rows, c.NaiveRows) {
				unmaskedDiscriminating++
			}
		}
		if unmasked < 2 {
			t.Fatalf("fixture carries %d unmasked cases, want >= 2", unmasked)
		}
		if unmaskedDiscriminating == 0 {
			t.Fatal("no unmasked case disagrees with the positional run; the vector is vacuous")
		}
	})

	t.Run("masked_arm_matches_reference_transcription", func(t *testing.T) {
		masked := 0
		for _, c := range want.Cases {
			if c.Candidates == nil {
				continue
			}
			masked++
			rows, err := V41SelectIndexRows(c.Logits, c.CompressLen, c.TopK, c.Offset, *c.Candidates)
			if err != nil {
				t.Fatal(err)
			}
			ref := v41SelectionRefRowsExec(c.Logits, c.CompressLen, c.TopK, c.Offset, *c.Candidates)
			if !reflect.DeepEqual(rows, ref) {
				t.Fatalf("case %q masked rows = %v, reference transcription %v", c.Name, rows, ref)
			}
		}
		if masked < 1 {
			t.Fatal("fixture carries no masked case")
		}
	})

	t.Run("negative_one_pad_placement_is_not_a_fixed_end_pad", func(t *testing.T) {
		padBefore := 0
		for _, c := range want.Cases {
			seenVisible := false
			for _, r := range c.Rows {
				if r == -1 && !seenVisible {
					padBefore++
					break
				}
				if r != -1 {
					seenVisible = true
				}
			}
		}
		if padBefore == 0 {
			t.Fatal("no case places a -1 before a visible row; a fixed end-pad implementation would pass")
		}
	})
}
