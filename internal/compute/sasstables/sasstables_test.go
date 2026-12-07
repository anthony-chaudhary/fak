package sasstables

import (
	"bytes"
	"context"
	"fmt"
	"go/format"
	"go/parser"
	"go/token"
	"slices"
	"testing"
)

type syntheticFADDOracle struct {
	expectedOpcode uint64
}

func (o syntheticFADDOracle) Disassemble(_ context.Context, _ string, word Word128) (DisasmResult, error) {
	opcode := word.GetField(BitRange{LoBit: 0, Width: 12})
	if opcode != o.expectedOpcode {
		return DisasmResult{Valid: false, Text: "INVALID"}, nil
	}
	pred := word.GetField(BitRange{LoBit: 12, Width: 3})
	predNeg := word.GetField(BitRange{LoBit: 15, Width: 1})
	dst := word.GetField(BitRange{LoBit: 16, Width: 8})
	src0 := word.GetField(BitRange{LoBit: 24, Width: 8})
	src1 := word.GetField(BitRange{LoBit: 32, Width: 8})
	negSrc1 := word.GetField(BitRange{LoBit: 62, Width: 1})
	absSrc1 := word.GetField(BitRange{LoBit: 63, Width: 1})
	ftz := word.GetField(BitRange{LoBit: 72, Width: 1})
	imm := word.GetField(BitRange{LoBit: 80, Width: 8})

	predStr := fmt.Sprintf("P%d", pred)
	if pred == 7 {
		predStr = "PT"
	}
	if predNeg == 1 {
		predStr = "!" + predStr
	}

	s1 := fmt.Sprintf("R%d", src1)
	if absSrc1 == 1 {
		s1 = "|" + s1 + "|"
	}
	if negSrc1 == 1 {
		s1 = "-" + s1
	}

	var mods []string
	if ftz == 1 {
		mods = append(mods, "FTZ")
	}

	dstStr := fmt.Sprintf("R%d", dst)
	s0 := fmt.Sprintf("R%d", src0)
	immStr := fmt.Sprintf("0x%02x", imm)

	return DisasmResult{
		Text:      fmt.Sprintf("@%s FADD %s, %s, %s, %s;", predStr, dstStr, s0, s1, immStr),
		Mnemonic:  "FADD",
		Predicate: predStr,
		Dst:       dstStr,
		Srcs:      []string{s0, s1},
		Modifiers: mods,
		Imm:       immStr,
		Valid:     true,
	}, nil
}

func TestSeedVocabulary(t *testing.T) {
	vocab := SeedVocabulary()
	if len(vocab) != len(seedVocabulary) {
		t.Fatalf("expected 28 seed ops, got %d", len(vocab))
	}
	seen := make(map[string]bool, len(vocab))
	for _, op := range vocab {
		if op.Name == "" || op.Mnemonic == "" || op.PTXSeed == "" {
			t.Fatalf("incomplete seed op: %+v", op)
		}
		if seen[op.Name] {
			t.Fatalf("duplicate seed op %q", op.Name)
		}
		seen[op.Name] = true
	}
	required := []string{
		"LDC.32", "LDC.64", "LDCU.64", "S2R", "IMAD", "IADD3", "ISETP",
		"BSSY", "BRA", "BSYNC", "LDG.E", "LDG.E.128", "STG.E", "STG.E.128",
		"FADD", "FMUL", "FFMA", "EXIT",
	}
	for _, name := range required {
		if !seen[name] {
			t.Errorf("missing required seed op %q", name)
		}
	}
}

func TestWord128BitFieldRoundTrip(t *testing.T) {
	cases := []struct {
		name  string
		r     BitRange
		value uint64
	}{
		{name: "low_word", r: BitRange{LoBit: 16, Width: 8}, value: 0xab},
		{name: "cross_boundary", r: BitRange{LoBit: 60, Width: 8}, value: 0xd5},
		{name: "high_word_ctrl", r: BitRange{LoBit: 105, Width: 23}, value: 0x5a3c1f},
		{name: "wide_48_cross", r: BitRange{LoBit: 34, Width: 48}, value: 0x0000cafe12345678},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			var w Word128
			w = w.SetField(tc.r, tc.value)
			got := w.GetField(tc.r)
			if got != tc.value {
				t.Fatalf("GetField(%+v) = 0x%x, want 0x%x", tc.r, got, tc.value)
			}
			flipped := w.FlipBit(uint(tc.r.LoBit))
			if flipped.Bit(uint(tc.r.LoBit)) == w.Bit(uint(tc.r.LoBit)) {
				t.Fatalf("FlipBit(%d) did not toggle bit", tc.r.LoBit)
			}
		})
	}
}

func TestBitFlipProbeMockOracle(t *testing.T) {
	oracle := syntheticFADDOracle{expectedOpcode: 0x221}
	base := Word128{}
	base = base.SetField(BitRange{LoBit: 0, Width: 12}, 0x221)
	base = base.SetField(BitRange{LoBit: 12, Width: 3}, 7)
	base = base.SetField(BitRange{LoBit: 16, Width: 8}, 5)
	base = base.SetField(BitRange{LoBit: 24, Width: 8}, 2)
	base = base.SetField(BitRange{LoBit: 32, Width: 8}, 3)

	seed := SeedOp{Name: "FADD", Mnemonic: "FADD", PTXSeed: "add.f32 %f1, %f2, %f3;"}

	t1, err := ProbeOpTemplate(context.Background(), oracle, "sm_100", seed, base, 1)
	if err != nil {
		t.Fatalf("ProbeOpTemplate(workers=1): %v", err)
	}
	t8, err := ProbeOpTemplate(context.Background(), oracle, "sm_100", seed, base, 8)
	if err != nil {
		t.Fatalf("ProbeOpTemplate(workers=8): %v", err)
	}
	if t1.ProvenanceSHA256 != t8.ProvenanceSHA256 {
		t.Fatalf("non-deterministic provenance: %s != %s", t1.ProvenanceSHA256, t8.ProvenanceSHA256)
	}

	expected := []BitRange{
		{Name: "opcode", Kind: FieldOpcode, LoBit: 0, Width: 12},
		{Name: "pred", Kind: FieldPred, LoBit: 12, Width: 3},
		{Name: "pred_neg", Kind: FieldPredNeg, LoBit: 15, Width: 1},
		{Name: "dst", Kind: FieldDst, LoBit: 16, Width: 8},
		{Name: "src0", Kind: FieldSrc0, LoBit: 24, Width: 8},
		{Name: "src1", Kind: FieldSrc1, LoBit: 32, Width: 8},
		{Name: "neg", Kind: FieldNeg, LoBit: 62, Width: 1},
		{Name: "abs", Kind: FieldAbs, LoBit: 63, Width: 1},
		{Name: "width", Kind: FieldWidth, LoBit: 72, Width: 1},
		{Name: "imm", Kind: FieldImm, LoBit: 80, Width: 8},
		{Name: "control", Kind: FieldControl, LoBit: 105, Width: 23},
	}
	if !slices.Equal(t1.Fields, expected) {
		t.Fatalf("inferred fields mismatch:\ngot:  %+v\nwant: %+v", t1.Fields, expected)
	}
}

func TestGF2NullspaceExactness(t *testing.T) {
	t.Run("small_rank_deficient_matrix", func(t *testing.T) {
		m := NewGF2Matrix(3, 5)
		rows := [][]int{
			{1, 0, 1, 0, 1},
			{0, 1, 1, 1, 0},
			{1, 1, 0, 1, 1},
		}
		for r, row := range rows {
			for c, v := range row {
				m.Set(r, c, v != 0)
			}
		}

		rank := m.Rank()
		if rank != 2 {
			t.Fatalf("Rank() = %d, want 2", rank)
		}
		ns := m.Nullspace()
		if len(ns) != 5-rank {
			t.Fatalf("len(Nullspace) = %d, want %d", len(ns), 5-rank)
		}

		for i, v := range ns {
			prod := m.MulVec(v)
			for r, bit := range prod {
				if bit {
					t.Fatalf("basis[%d] not in nullspace: row %d product is 1", i, r)
				}
			}
		}

		basisMat := NewGF2Matrix(len(ns), 5)
		for r, v := range ns {
			for c := range 5 {
				basisMat.Set(r, c, v.Bit(c))
			}
		}
		if basisMat.Rank() != len(ns) {
			t.Fatalf("nullspace basis not linearly independent: rank %d < %d", basisMat.Rank(), len(ns))
		}

		sol, ok := m.Solve([]bool{true, false, true})
		if !ok {
			t.Fatalf("expected consistent system to be solvable")
		}
		if !slices.Equal(m.MulVec(sol), []bool{true, false, true}) {
			t.Fatalf("Solve returned invalid solution: %v", m.MulVec(sol))
		}

		if _, ok := m.Solve([]bool{true, false, false}); ok {
			t.Fatalf("expected inconsistent system to fail")
		}
	})

	t.Run("word128_invariant_basis", func(t *testing.T) {
		var deltas []Word128
		for bit := uint(16); bit < 24; bit++ {
			deltas = append(deltas, (Word128{}).FlipBit(bit))
		}
		basis := RecoverInvariantBasis(deltas)
		if len(basis) != 128-8 {
			t.Fatalf("len(basis) = %d, want 120", len(basis))
		}
		m := FromWords128(deltas)
		for i, b := range basis {
			v := NewGF2Vec(128)
			v.Words[0] = b.Lo
			v.Words[1] = b.Hi
			for r, bit := range m.MulVec(v) {
				if bit {
					t.Fatalf("invariant basis[%d] failed orthogonality at row %d", i, r)
				}
			}
		}
	})
}

func TestRecoverFieldBitsSplitAndContiguous(t *testing.T) {
	t.Run("contiguous_8bit_reg", func(t *testing.T) {
		base := Word128{Lo: 0x0000000908097221}
		regRange := BitRange{LoBit: 16, Width: 8}
		baseVal := base.GetField(regRange)

		var samples []FieldSample
		for k := range uint(8) {
			v := baseVal ^ (uint64(1) << k)
			samples = append(samples, FieldSample{
				Word:  base.SetField(regRange, v),
				Value: v,
			})
		}

		got, err := RecoverFieldBits(base, baseVal, samples, 8, FieldDst)
		if err != nil {
			t.Fatalf("RecoverFieldBits: %v", err)
		}
		want := []BitRange{{Name: "dst", Kind: FieldDst, LoBit: 16, Width: 8, Shift: 0}}
		if !slices.Equal(got, want) {
			t.Fatalf("got %+v, want %+v", got, want)
		}
	})

	t.Run("split_branch_offset", func(t *testing.T) {
		base := Word128{Lo: 0x0000000000007947, Hi: 0x0000000380000000}
		loRange := BitRange{LoBit: 16, Width: 8}
		hiRange := BitRange{LoBit: 34, Width: 8}
		encode := func(val uint64) Word128 {
			w := base.SetField(loRange, val&0xff)
			return w.SetField(hiRange, (val>>8)&0xff)
		}

		var samples []FieldSample
		for k := range uint(16) {
			v := uint64(1) << k
			samples = append(samples, FieldSample{
				Word:  encode(v),
				Value: v,
			})
		}

		got, err := RecoverFieldBits(base, 0, samples, 16, FieldImm)
		if err != nil {
			t.Fatalf("RecoverFieldBits(split): %v", err)
		}
		want := []BitRange{
			{Name: "imm", Kind: FieldImm, LoBit: 16, Width: 8, Shift: 0},
			{Name: "imm_1", Kind: FieldImm, LoBit: 34, Width: 8, Shift: 8},
		}
		if !slices.Equal(got, want) {
			t.Fatalf("got %+v, want %+v", got, want)
		}
	})
}

func TestSM100VsSM120DistinctTables(t *testing.T) {
	sm89, ok := ArchTable("sm_89")
	if !ok {
		t.Fatalf("missing sm_89 table")
	}
	sm90, ok := ArchTable("sm_90")
	if !ok {
		t.Fatalf("missing sm_90 table")
	}
	sm100, ok := ArchTable("sm_100")
	if !ok {
		t.Fatalf("missing sm_100 table")
	}
	sm120, ok := ArchTable("sm_120")
	if !ok {
		t.Fatalf("missing sm_120 table")
	}

	if sm89.ParamBase != ParamBasePreBlackwell || sm90.ParamBase != ParamBasePreBlackwell {
		t.Fatalf("pre-Blackwell ParamBase must be 0x160, got sm_89=0x%x sm_90=0x%x", sm89.ParamBase, sm90.ParamBase)
	}
	if sm100.ParamBase != ParamBaseBlackwell || sm120.ParamBase != ParamBaseBlackwell {
		t.Fatalf("Blackwell ParamBase must be 0x380, got sm_100=0x%x sm_120=0x%x", sm100.ParamBase, sm120.ParamBase)
	}
	if !sm100.HasTMEM || !sm100.HasTCGen05 || sm100.MMAKind != "tcgen05.mma" {
		t.Fatalf("sm_100 must advertise TMEM + tcgen05.mma, got %+v", sm100)
	}
	if sm120.HasTMEM || sm120.HasTCGen05 || sm120.MMAKind != "mma.sync.aligned.kind::f8f6f4" {
		t.Fatalf("sm_120 must have no TMEM/tcgen05 and use mma.sync.aligned.kind::f8f6f4, got %+v", sm120)
	}
	if sm100.ProvenanceSHA256 == sm120.ProvenanceSHA256 {
		t.Fatalf("sm_100 and sm_120 must have distinct provenance digests")
	}
	ldcu100, ok := sm100.Lookup("LDCU.64")
	if !ok {
		t.Fatalf("sm_100 missing LDCU.64")
	}
	ldcu120, ok := sm120.Lookup("LDCU.64")
	if !ok {
		t.Fatalf("sm_120 missing LDCU.64")
	}
	if ldcu100.Base == ldcu120.Base {
		t.Fatalf("expected sm_100 and sm_120 LDCU.64 templates to be distinct")
	}
}

func TestEmitGoTableDeterministicAndValidGo(t *testing.T) {
	for _, arch := range []string{"sm_100", "sm_120"} {
		t.Run(arch, func(t *testing.T) {
			tbl, ok := ArchTable(arch)
			if !ok {
				t.Fatalf("missing arch %s", arch)
			}
			out1, err := EmitGoTable("sasstables", tbl)
			if err != nil {
				t.Fatalf("EmitGoTable first pass: %v", err)
			}
			slices.Reverse(tbl.Templates)
			out2, err := EmitGoTable("sasstables", tbl)
			if err != nil {
				t.Fatalf("EmitGoTable second pass: %v", err)
			}
			if !bytes.Equal(out1, out2) {
				t.Fatalf("EmitGoTable output not deterministic across template permutations")
			}

			fset := token.NewFileSet()
			if _, err := parser.ParseFile(fset, arch+"_generated.go", out1, parser.AllErrors); err != nil {
				t.Fatalf("emitted Go failed to parse: %v", err)
			}

			reformatted, err := format.Source(out1)
			if err != nil {
				t.Fatalf("format.Source: %v", err)
			}
			if !bytes.Equal(out1, reformatted) {
				t.Fatalf("emitted Go is not gofmt-clean")
			}
		})
	}
}
