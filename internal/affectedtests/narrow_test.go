package affectedtests

import (
	"reflect"
	"strings"
	"testing"
)

func TestParseUnifiedDiffLines(t *testing.T) {
	diff := []byte(strings.Join([]string{
		"diff --git a/pkg/a.go b/pkg/a.go",
		"--- a/pkg/a.go",
		"+++ b/pkg/a.go",
		"@@ -10,0 +11,2 @@ func Foo() {",
		"+	x := 1",
		"+	y := 2",
		"@@ -25 +27 @@ func Bar() {",
		"-	return 1",
		"+	return 2",
		"diff --git a/pkg/deleted.go b/pkg/deleted.go",
		"--- a/pkg/deleted.go",
		"+++ /dev/null",
		"@@ -1,3 +0,0 @@",
		"-package pkg",
		"diff --git a/pkg/b.go b/pkg/b.go",
		"--- a/pkg/b.go",
		"+++ b/pkg/b.go",
		"@@ -5,2 +5,0 @@ func Baz() {",
		"-	a()",
		"-	b()",
	}, "\n"))

	got := ParseUnifiedDiffLines(diff)
	want := map[string]map[int]bool{
		"pkg/a.go": {11: true, 12: true, 27: true},
		"pkg/b.go": {5: true},
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("ParseUnifiedDiffLines = %v, want %v", got, want)
	}
}

func TestNarrowPackageSingleFunctionAndClosure(t *testing.T) {
	files := []SourceFile{
		{
			RelPath: "internal/sample/sample.go",
			Src: []byte(`package sample

func Leaf(x int) int {
	return x + 1
}

func Caller(x int) int {
	return Leaf(x) * 2
}

func Unrelated(x int) int {
	return x - 1
}
`),
		},
		{
			RelPath: "internal/sample/sample_test.go",
			Src: []byte(`package sample

import "testing"

func assertCaller(t *testing.T, in, want int) {
	t.Helper()
	if got := Caller(in); got != want {
		t.Fatalf("got %d, want %d", got, want)
	}
}

func TestDirectLeaf(t *testing.T) {
	if Leaf(1) != 2 {
		t.Fatal("bad")
	}
}

func TestViaHelper(t *testing.T) {
	assertCaller(t, 2, 6)
}

func TestUnrelated(t *testing.T) {
	if Unrelated(3) != 2 {
		t.Fatal("bad")
	}
}
`),
		},
	}

	diffByFile := map[string]map[int]bool{
		"internal/sample/sample.go": {4: true},
	}

	nr := NarrowPackage("internal/sample", files, []string{"internal/sample/sample.go"}, diffByFile)
	if !nr.Narrowed() {
		t.Fatalf("expected Narrowed()=true, got %+v", nr)
	}
	wantTests := []string{"TestDirectLeaf", "TestViaHelper"}
	if !reflect.DeepEqual(nr.MatchedTests, wantTests) {
		t.Fatalf("MatchedTests = %v, want %v", nr.MatchedTests, wantTests)
	}
	if nr.RunRegex != "^(TestDirectLeaf|TestViaHelper)$" {
		t.Fatalf("RunRegex = %q, want ^(TestDirectLeaf|TestViaHelper)$", nr.RunRegex)
	}
	if nr.TotalTests != 3 {
		t.Fatalf("TotalTests = %d, want 3", nr.TotalTests)
	}

	nr2 := NarrowPackage("internal/sample", files, []string{"internal/sample/sample.go"}, diffByFile)
	if !reflect.DeepEqual(nr, nr2) {
		t.Fatalf("non-deterministic NarrowPackage: %+v vs %+v", nr, nr2)
	}
}

func TestNarrowPackageMethodReceiver(t *testing.T) {
	files := []SourceFile{
		{
			RelPath: "pkg/svc.go",
			Src: []byte(`package pkg

type Server struct{}

func (s *Server) Handle() int {
	return 42
}

func Other() int {
	return 7
}
`),
		},
		{
			RelPath: "pkg/svc_test.go",
			Src: []byte(`package pkg

import "testing"

func TestServerHandle(t *testing.T) {
	var s Server
	if s.Handle() != 42 {
		t.Fatal("bad")
	}
}

func TestOther(t *testing.T) {
	if Other() != 7 {
		t.Fatal("bad")
	}
}
`),
		},
	}

	nr := NarrowPackage("pkg", files, []string{"pkg/svc.go"}, map[string]map[int]bool{
		"pkg/svc.go": {6: true},
	})
	if !nr.Narrowed() || nr.RunRegex != "^TestServerHandle$" {
		t.Fatalf("got %+v, want narrowed ^TestServerHandle$", nr)
	}
}

func TestNarrowPackageFailClosedFallbacks(t *testing.T) {
	baseTest := []byte(`package p

import "testing"

func TestMain(m *testing.M) {
	m.Run()
}

func TestA(t *testing.T) {
	if F() != 1 {
		t.Fatal("bad")
	}
}

func TestB(t *testing.T) {
	if G() != 2 {
		t.Fatal("bad")
	}
}
`)
	baseProd := []byte(`package p

import "fmt"

var Global = 1

type Config struct{}

func init() {
	_ = fmt.Sprint(Global)
}

func F() int { return 1 }
func G() int { return 2 }
`)

	files := []SourceFile{
		{RelPath: "p/p.go", Src: baseProd},
		{RelPath: "p/p_test.go", Src: baseTest},
	}

	cases := []struct {
		name    string
		changed []string
		diff    map[string]map[int]bool
		wantSub string
	}{
		{
			name:    "init",
			changed: []string{"p/p.go"},
			diff:    map[string]map[int]bool{"p/p.go": {10: true}},
			wantSub: "init()",
		},
		{
			name:    "TestMain",
			changed: []string{"p/p_test.go"},
			diff:    map[string]map[int]bool{"p/p_test.go": {6: true}},
			wantSub: "TestMain",
		},
		{
			name:    "global",
			changed: []string{"p/p.go"},
			diff:    map[string]map[int]bool{"p/p.go": {5: true}},
			wantSub: "global",
		},
		{
			name:    "type",
			changed: []string{"p/p.go"},
			diff:    map[string]map[int]bool{"p/p.go": {7: true}},
			wantSub: "type/interface",
		},
		{
			name:    "import",
			changed: []string{"p/p.go"},
			diff:    map[string]map[int]bool{"p/p.go": {3: true}},
			wantSub: "import",
		},
		{
			name:    "non-go",
			changed: []string{"p/README.md"},
			diff:    map[string]map[int]bool{"p/README.md": {1: true}},
			wantSub: "non-Go",
		},
		{
			name:    "empty-diff",
			changed: []string{"p/p.go"},
			diff:    map[string]map[int]bool{},
			wantSub: "no diff hunks",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			nr := NarrowPackage("p", files, tc.changed, tc.diff)
			if nr.Narrowed() {
				t.Fatalf("expected fail-closed (Narrowed=false), got %+v", nr)
			}
			if nr.RunRegex != "" {
				t.Fatalf("expected empty RunRegex on fallback, got %q", nr.RunRegex)
			}
			if !strings.Contains(nr.FallbackReason, tc.wantSub) {
				t.Fatalf("FallbackReason = %q, want substring %q", nr.FallbackReason, tc.wantSub)
			}
		})
	}
}

func TestNarrowPackageSeededFaultRecall(t *testing.T) {
	files := []SourceFile{
		{
			RelPath: "calc/calc.go",
			Src: []byte(`package calc

func Alpha() int {
	return 1
}

func Beta() int {
	return 2
}

func GammaHelper() int {
	return 3
}

func Gamma() int {
	return GammaHelper()
}
`),
		},
		{
			RelPath: "calc/calc_test.go",
			Src: []byte(`package calc

import "testing"

func checkGamma(t *testing.T) {
	t.Helper()
	if Gamma() != 3 {
		t.Fatal("gamma")
	}
}

func TestAlpha(t *testing.T) {
	if Alpha() != 1 {
		t.Fatal("alpha")
	}
}

func TestBeta(t *testing.T) {
	if Beta() != 2 {
		t.Fatal("beta")
	}
}

func TestGamma(t *testing.T) {
	checkGamma(t)
}
`),
		},
	}

	faults := []struct {
		line     int
		wantTest string
	}{
		{line: 4, wantTest: "TestAlpha"},
		{line: 8, wantTest: "TestBeta"},
		{line: 12, wantTest: "TestGamma"},
	}

	for _, f := range faults {
		nr := NarrowPackage("calc", files, []string{"calc/calc.go"}, map[string]map[int]bool{
			"calc/calc.go": {f.line: true},
		})
		if nr.FallbackReason != "" {
			continue
		}
		found := false
		for _, m := range nr.MatchedTests {
			if m == f.wantTest {
				found = true
				break
			}
		}
		if !found {
			t.Fatalf("line %d missed %s; MatchedTests=%v", f.line, f.wantTest, nr.MatchedTests)
		}
	}
}

func TestPlanExecutionAndGroupExecutionBatches(t *testing.T) {
	pkgs := []string{"m/z", "m/a", "m/b", "m/c"}
	narrowed := map[string]NarrowResult{
		"m/z": {RunRegex: "^(Test1|Test2|Test3)$", MatchedTests: []string{"Test1", "Test2", "Test3"}, TotalTests: 5},
		"m/b": {RunRegex: "^TestOnly$", MatchedTests: []string{"TestOnly"}, TotalTests: 4},
		"m/a": {FallbackReason: "init() changed"},
	}
	steps := PlanExecution(pkgs, narrowed)
	wantOrder := []string{"m/b", "m/z", "m/a", "m/c"}
	for i, s := range steps {
		if s.Pkg != wantOrder[i] {
			t.Fatalf("step[%d].Pkg = %q, want %q (steps=%+v)", i, s.Pkg, wantOrder[i], steps)
		}
	}
	batches := GroupExecutionBatches(steps)
	wantBatches := []ExecutionBatch{
		{RunRegex: "^TestOnly$", Packages: []string{"m/b"}},
		{RunRegex: "^(Test1|Test2|Test3)$", Packages: []string{"m/z"}},
		{RunRegex: "", Packages: []string{"m/a", "m/c"}},
	}
	if !reflect.DeepEqual(batches, wantBatches) {
		t.Fatalf("batches = %+v, want %+v", batches, wantBatches)
	}
}
