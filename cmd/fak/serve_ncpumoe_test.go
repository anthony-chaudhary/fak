package main

import (
	"errors"
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/agent"
	fakmodel "github.com/anthony-chaudhary/fak/internal/model"
)

// The flag is the STRICT door: a grade that is not auto/off/a count refuses the launch, and it does
// so BEFORE anything is mutated. A refusal that had already written the env var would leave the
// process carrying a placement the operator never successfully asked for.
func TestServeNCPUMoERefusesABadGradeWithoutMutatingTheEnv(t *testing.T) {
	for _, bad := range []string{"atuo", "-1", "abc", "auto3", "1.5"} {
		t.Run(bad, func(t *testing.T) {
			t.Setenv(agent.ExpertSpillEnv, "sentinel")
			err := applyServeNCPUMoE(bad)
			if err == nil {
				t.Fatalf("--%s %q was admitted; a misspelled grade must not fall back to a placement the operator did not choose", serveNCPUMoEFlag, bad)
			}
			if !strings.Contains(err.Error(), serveNCPUMoEFlag) {
				t.Errorf("refusal %q does not name the flag the operator typed", err)
			}
			if got := os.Getenv(agent.ExpertSpillEnv); got != "sentinel" {
				t.Errorf("a REFUSED grade mutated %s to %q — validation must precede the write", agent.ExpertSpillEnv, got)
			}
		})
	}
}

// An un-passed flag must be byte-for-byte the previous path, INCLUDING on a host whose profile
// already exports the env var. Clobbering an ambient export with "the flag's default" would silently
// disable a spill the operator configured elsewhere.
func TestServeNCPUMoEUnpassedLeavesTheAmbientEnvAlone(t *testing.T) {
	for _, unpassed := range []string{"", "   "} {
		t.Setenv(agent.ExpertSpillEnv, "auto")
		if err := applyServeNCPUMoE(unpassed); err != nil {
			t.Fatalf("an un-passed flag (%q) refused: %v", unpassed, err)
		}
		if got := os.Getenv(agent.ExpertSpillEnv); got != "auto" {
			t.Fatalf("un-passed flag (%q) changed %s to %q, want the ambient \"auto\" untouched", unpassed, agent.ExpertSpillEnv, got)
		}
	}
}

// A passed flag wins over the ambient environment. The load-bearing case is the explicit "off":
// the operator at the terminal is more specific than the host profile, so typing off on a box that
// exports FAK_N_CPU_MOE=auto must actually serve the ungraded placement.
func TestServeNCPUMoEPassedGradeWinsOverTheAmbientEnv(t *testing.T) {
	for _, tc := range []struct {
		name    string
		ambient string
		flag    string
		want    string
	}{
		{"off overrides an ambient auto", "auto", "off", "off"},
		{"auto overrides an ambient off", "off", "auto", "auto"},
		{"a count overrides an ambient auto", "auto", "12", "12"},
		{"case and padding are normalized", "", "  AUTO ", "auto"},
		{"zero is a real grade, not an absent one", "auto", "0", "0"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Setenv(agent.ExpertSpillEnv, tc.ambient)
			if err := applyServeNCPUMoE(tc.flag); err != nil {
				t.Fatalf("--%s %q refused: %v", serveNCPUMoEFlag, tc.flag, err)
			}
			if got := os.Getenv(agent.ExpertSpillEnv); got != tc.want {
				t.Fatalf("--%s %q over ambient %q left %s=%q, want %q", serveNCPUMoEFlag, tc.flag, tc.ambient, agent.ExpertSpillEnv, got, tc.want)
			}
		})
	}
}

// Whatever the flag writes must parse back to the SAME grade the operator's spelling parsed to,
// or the flag and the planner disagree about what was asked for.
func TestServeNCPUMoEWritesAGradeThePlannerParsesIdentically(t *testing.T) {
	for _, in := range []string{"auto", "AUTO", " off ", "0", "7", "none"} {
		wantN, wantSet, err := agent.ParseExpertSpillGrade(in)
		if err != nil {
			t.Fatalf("fixture %q is not a valid grade: %v", in, err)
		}
		t.Setenv(agent.ExpertSpillEnv, "")
		if err := applyServeNCPUMoE(in); err != nil {
			t.Fatalf("--%s %q refused: %v", serveNCPUMoEFlag, in, err)
		}
		gotN, gotSet, err := agent.ParseExpertSpillGrade(os.Getenv(agent.ExpertSpillEnv))
		if err != nil {
			t.Fatalf("--%s %q wrote %q, which the planner then REFUSES: %v", serveNCPUMoEFlag, in, os.Getenv(agent.ExpertSpillEnv), err)
		}
		if gotN != wantN || gotSet != wantSet {
			t.Fatalf("--%s %q parsed to (n=%d set=%v) but reaches the planner as (n=%d set=%v)", serveNCPUMoEFlag, in, wantN, wantSet, gotN, gotSet)
		}
	}
}

// The whole point of #5628's operator half: the knob is discoverable from `fak serve --help`, not
// only from a source file. A registration that drifts out of the flag set is the regression.
func TestServeNCPUMoEIsRegisteredAndDocumented(t *testing.T) {
	fs, sf := newServeFlagSet()
	f := fs.Lookup(serveNCPUMoEFlag)
	if f == nil {
		t.Fatalf("`fak serve --help` does not list --%s — the grade stays reachable only by env var", serveNCPUMoEFlag)
	}
	if sf.nCPUMoE == nil {
		t.Fatal("serveFlags.nCPUMoE is not bound to the registered flag")
	}
	if f.DefValue != "" {
		t.Errorf("--%s defaults to %q; it must default to empty so an un-passed flag cannot clobber the ambient %s", serveNCPUMoEFlag, f.DefValue, agent.ExpertSpillEnv)
	}
	for _, want := range []string{"auto", "off", agent.ExpertSpillEnv} {
		if !strings.Contains(f.Usage, want) {
			t.Errorf("--%s usage does not mention %q, so an operator cannot tell what to pass", serveNCPUMoEFlag, want)
		}
	}
	// The flag must actually parse into the bound field.
	if err := fs.Parse([]string{"--" + serveNCPUMoEFlag, "auto"}); err != nil {
		t.Fatalf("parse --%s auto: %v", serveNCPUMoEFlag, err)
	}
	if *sf.nCPUMoE != "auto" {
		t.Fatalf("--%s auto bound %q", serveNCPUMoEFlag, *sf.nCPUMoE)
	}
}

func syntheticServeFourLayerMoEModel() *fakmodel.Model {
	return fakmodel.NewSyntheticMoE(fakmodel.Config{
		HiddenSize:       32,
		NumLayers:        4,
		NumHeads:         4,
		NumKVHeads:       2,
		HeadDim:          8,
		IntermediateSize: 32,
		VocabSize:        64,
		RMSNormEps:       1e-5,
		RopeTheta:        10000,
		EOSTokenID:       63,
		NumExperts:       2,
		NumExpertsPerTok: 1,
	})
}

func syntheticServeFourLayerDenseModel() *fakmodel.Model {
	return fakmodel.NewSynthetic(fakmodel.Config{
		HiddenSize:       32,
		NumLayers:        4,
		NumHeads:         4,
		NumKVHeads:       2,
		HeadDim:          8,
		IntermediateSize: 32,
		VocabSize:        64,
		RMSNormEps:       1e-5,
		RopeTheta:        10000,
		EOSTokenID:       63,
	})
}

func TestServeNCPUMoEPostLoadValidatesResidentLayerRange(t *testing.T) {
	m := syntheticServeFourLayerMoEModel()
	if got := len(m.MoEExpertLayers()); got != 4 {
		t.Fatalf("MoEExpertLayers len = %d, want 4", got)
	}
	for _, admitted := range []string{"0", "1", "2", "3", "4", " 4 "} {
		if err := validateServeNCPUMoEPostLoad(admitted, m); err != nil {
			t.Fatalf("--%s %q refused on 4-MoE-layer model: %v", serveNCPUMoEFlag, admitted, err)
		}
	}
	for _, tc := range []struct {
		flag  string
		wantN int
	}{
		{flag: "5", wantN: 5},
		{flag: "999", wantN: 999},
	} {
		err := validateServeNCPUMoEPostLoad(tc.flag, m)
		if err == nil {
			t.Fatalf("--%s %q was admitted on a 4-MoE-layer model", serveNCPUMoEFlag, tc.flag)
		}
		if !strings.Contains(err.Error(), serveNCPUMoEFlag) {
			t.Fatalf("refusal %q does not name --%s", err, serveNCPUMoEFlag)
		}
		var rangeErr *fakmodel.ExpertSpillRangeError
		if !errors.As(err, &rangeErr) {
			t.Fatalf("--%s %q error = %T (%v), want *model.ExpertSpillRangeError", serveNCPUMoEFlag, tc.flag, err, err)
		}
		if rangeErr.N != tc.wantN || rangeErr.Layers != 4 {
			t.Fatalf("range error = %+v, want N=%d Layers=4", rangeErr, tc.wantN)
		}
	}
}

func TestServeNCPUMoEPostLoadRefusesPositiveCountWithoutGradeableResidency(t *testing.T) {
	ungradeable := []struct {
		name  string
		model *fakmodel.Model
	}{
		{name: "nil_model", model: nil},
		{name: "empty_ungradeable_model", model: &fakmodel.Model{}},
		{name: "dense_model_without_experts", model: syntheticServeFourLayerDenseModel()},
	}
	for _, tc := range ungradeable {
		t.Run(tc.name, func(t *testing.T) {
			for _, positive := range []string{"1", "4"} {
				err := validateServeNCPUMoEPostLoad(positive, tc.model)
				if err == nil {
					t.Fatalf("--%s %q admitted on %s", serveNCPUMoEFlag, positive, tc.name)
				}
				if !strings.Contains(err.Error(), serveNCPUMoEFlag) {
					t.Fatalf("refusal %q does not name --%s", err, serveNCPUMoEFlag)
				}
			}
		})
	}
}

func TestServeNCPUMoEPostLoadNeverMutatesEnvAndPreservesAmbientFallback(t *testing.T) {
	moe := syntheticServeFourLayerMoEModel()
	dense := syntheticServeFourLayerDenseModel()
	models := []*fakmodel.Model{nil, {}, dense, moe}
	for _, untouched := range []string{"", "   ", "off", "OFF", " Off ", "none", "0", " 0 ", "auto", "AUTO", "  Auto  "} {
		for _, m := range models {
			t.Setenv(agent.ExpertSpillEnv, "999")
			if err := validateServeNCPUMoEPostLoad(untouched, m); err != nil {
				t.Fatalf("validateServeNCPUMoEPostLoad(%q) refused: %v", untouched, err)
			}
			if got := os.Getenv(agent.ExpertSpillEnv); got != "999" {
				t.Fatalf("validateServeNCPUMoEPostLoad(%q) mutated %s to %q", untouched, agent.ExpertSpillEnv, got)
			}
		}
	}
	for _, tc := range []struct {
		flag    string
		model   *fakmodel.Model
		wantErr bool
	}{
		{flag: "2", model: moe, wantErr: false},
		{flag: "5", model: moe, wantErr: true},
		{flag: "999", model: moe, wantErr: true},
		{flag: "1", model: nil, wantErr: true},
		{flag: "1", model: dense, wantErr: true},
		{flag: "atuo", model: moe, wantErr: true},
	} {
		t.Setenv(agent.ExpertSpillEnv, "sentinel")
		err := validateServeNCPUMoEPostLoad(tc.flag, tc.model)
		if (err != nil) != tc.wantErr {
			t.Fatalf("validateServeNCPUMoEPostLoad(%q) err=%v, wantErr=%v", tc.flag, err, tc.wantErr)
		}
		if got := os.Getenv(agent.ExpertSpillEnv); got != "sentinel" {
			t.Fatalf("validateServeNCPUMoEPostLoad(%q) mutated %s to %q", tc.flag, agent.ExpertSpillEnv, got)
		}
	}
	t.Setenv(agent.ExpertSpillEnv, "999")
	if err := applyServeNCPUMoE(""); err != nil {
		t.Fatalf("applyServeNCPUMoE empty: %v", err)
	}
	if err := validateServeNCPUMoEPostLoad("", moe); err != nil {
		t.Fatalf("validateServeNCPUMoEPostLoad empty with ambient 999: %v", err)
	}
	planner := agent.NewInKernelPlanner(moe, nil, "synthetic-moe", false, nil, false)
	if _, ok := planner.ExpertSpillPlacement(); ok {
		t.Fatal("out-of-range ambient env installed a graded placement instead of falling back ungraded")
	}
}

func TestServeNCPUMoEPostLoadStageOrderInLoadModel(t *testing.T) {
	fset := token.NewFileSet()
	file, err := parser.ParseFile(fset, "serve_stages.go", nil, 0)
	if err != nil {
		t.Fatalf("parse serve_stages.go: %v", err)
	}
	var loadModelFn *ast.FuncDecl
	for _, decl := range file.Decls {
		fn, ok := decl.(*ast.FuncDecl)
		if ok && fn.Name.Name == "loadModel" && fn.Body != nil {
			loadModelFn = fn
			break
		}
	}
	if loadModelFn == nil {
		t.Fatal("loadModel not found in serve_stages.go")
	}
	var (
		loadPos       token.Pos
		validatePos   token.Pos
		dialPos       token.Pos
		loadedModelID string
		validateCalls int
		directMust    bool
	)
	for _, stmt := range loadModelFn.Body.List {
		if assign, ok := stmt.(*ast.AssignStmt); ok && len(assign.Rhs) == 1 && len(assign.Lhs) > 0 {
			if call, ok := assign.Rhs[0].(*ast.CallExpr); ok {
				if sel, ok := call.Fun.(*ast.SelectorExpr); ok && sel.Sel.Name == "loadServeInKernelModelFitted" {
					if id, ok := assign.Lhs[0].(*ast.Ident); ok {
						loadedModelID = id.Name
					}
				}
			}
		}
		exprStmt, ok := stmt.(*ast.ExprStmt)
		if !ok {
			continue
		}
		mustCall, ok := exprStmt.X.(*ast.CallExpr)
		if !ok || len(mustCall.Args) != 1 {
			continue
		}
		mustIdent, ok := mustCall.Fun.(*ast.Ident)
		if !ok || mustIdent.Name != "must" {
			continue
		}
		valCall, ok := mustCall.Args[0].(*ast.CallExpr)
		if !ok {
			continue
		}
		valIdent, ok := valCall.Fun.(*ast.Ident)
		if !ok || valIdent.Name != "validateServeNCPUMoEPostLoad" {
			continue
		}
		if len(valCall.Args) != 2 {
			t.Fatalf("validateServeNCPUMoEPostLoad arg count = %d, want 2", len(valCall.Args))
		}
		starArg, ok := valCall.Args[0].(*ast.StarExpr)
		if !ok {
			t.Fatalf("validateServeNCPUMoEPostLoad arg[0] = %T, want *sf.nCPUMoE", valCall.Args[0])
		}
		selArg, ok := starArg.X.(*ast.SelectorExpr)
		if !ok || selArg.Sel.Name != "nCPUMoE" {
			t.Fatalf("validateServeNCPUMoEPostLoad arg[0] does not dereference sf.nCPUMoE")
		}
		recvIdent, ok := selArg.X.(*ast.Ident)
		if !ok || recvIdent.Name != "sf" {
			t.Fatalf("validateServeNCPUMoEPostLoad arg[0] receiver = %v, want sf", selArg.X)
		}
		modelIdent, ok := valCall.Args[1].(*ast.Ident)
		if !ok || loadedModelID == "" || modelIdent.Name != loadedModelID {
			t.Fatalf("validateServeNCPUMoEPostLoad arg[1] = %v, want loaded model %q", valCall.Args[1], loadedModelID)
		}
		directMust = true
	}
	ast.Inspect(loadModelFn.Body, func(n ast.Node) bool {
		call, ok := n.(*ast.CallExpr)
		if !ok {
			return true
		}
		switch fn := call.Fun.(type) {
		case *ast.SelectorExpr:
			if fn.Sel.Name == "loadServeInKernelModelFitted" && loadPos == token.NoPos {
				loadPos = call.Pos()
			}
		case *ast.Ident:
			switch fn.Name {
			case "validateServeNCPUMoEPostLoad":
				validateCalls++
				if validatePos == token.NoPos {
					validatePos = call.Pos()
				}
			case "dialEPGroup":
				if dialPos == token.NoPos {
					dialPos = call.Pos()
				}
			}
		}
		return true
	})
	if !directMust {
		t.Fatal("loadModel must invoke must(validateServeNCPUMoEPostLoad(*sf.nCPUMoE, inKernelModel)) directly")
	}
	if validateCalls != 1 {
		t.Fatalf("validateServeNCPUMoEPostLoad call count in loadModel = %d, want 1", validateCalls)
	}
	if loadPos == token.NoPos || validatePos == token.NoPos || dialPos == token.NoPos {
		t.Fatalf("missing stage positions: load=%d validate=%d dial=%d", loadPos, validatePos, dialPos)
	}
	if !(loadPos < validatePos && validatePos < dialPos) {
		t.Fatalf("stage order violation: load=%d validate=%d dial=%d, want load < validate < dial", loadPos, validatePos, dialPos)
	}
}
