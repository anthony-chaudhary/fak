package ctxmmu

import (
	"fmt"
	"strings"
	"testing"
)

func TestCompressBuildErrors_Table(t *testing.T) {
	tests := []struct {
		name      string
		raw       string
		wantLines []string
	}{
		{
			name:      "empty input",
			raw:       "   \n\t\n",
			wantLines: nil,
		},
		{
			name: "go compiler errors",
			raw: strings.Join([]string{
				`.\internal\ctxmmu\skeleton.go:18:2: undefined: fooBar`,
				`internal/ctxmmu/skeleton.go:25:6: cannot use x (variable of type int) as string value in return statement`,
				`internal/ctxmmu/skeleton.go:30:1: syntax error: unexpected newline, expecting }`,
				`internal/ctxmmu/skeleton.go:40:6: NewService redeclared in this block`,
				`internal/ctxmmu/skeleton.go:45:2: tmp declared and not used`,
			}, "\n"),
			wantLines: []string{
				"internal/ctxmmu/skeleton.go:18 | fooBar | undefined_symbol",
				"internal/ctxmmu/skeleton.go:25 | x | type_mismatch",
				"internal/ctxmmu/skeleton.go:30 | - | syntax_error",
				"internal/ctxmmu/skeleton.go:40 | NewService | redeclared",
				"internal/ctxmmu/skeleton.go:45 | tmp | unused",
			},
		},
		{
			name: "go test failures and panic",
			raw: strings.Join([]string{
				`=== RUN   TestSliceGoSymbol`,
				`    slice_test.go:42: expected 3, got 5`,
				`--- FAIL: TestSliceGoSymbol (0.01s)`,
				`=== RUN   TestOrphanFail`,
				`--- FAIL: TestOrphanFail (0.00s)`,
				`panic: runtime error: index out of range [3] with length 2 [recovered]`,
				"\tinternal/ctxmmu/slice.go:88 +0x45",
			}, "\n"),
			wantLines: []string{
				"slice_test.go:42 | TestSliceGoSymbol | test_fail",
				"<test>:0 | TestOrphanFail | test_fail",
				"internal/ctxmmu/slice.go:88 | - | panic",
			},
		},
		{
			name: "go test failure with line after FAIL header",
			raw: strings.Join([]string{
				`--- FAIL: TestAlpha (0.01s)`,
				`    alpha_test.go:19: mismatch`,
			}, "\n"),
			wantLines: []string{
				"alpha_test.go:19 | TestAlpha | test_fail",
			},
		},
		{
			name: "cuda nvcc and ptxas errors",
			raw: strings.Join([]string{
				`src/gemm.cu(108): error #20: identifier "warp_size" is undefined`,
				`ptxas error   : Entry function '_Z6kernelPf' uses too much shared data (0xc000 bytes, 0xc000 max)`,
			}, "\n"),
			wantLines: []string{
				"src/gemm.cu:108 | warp_size | undefined_symbol",
				"ptxas:0 | _Z6kernelPf | resource_limit",
			},
		},
		{
			name: "metal compiler errors",
			raw: strings.Join([]string{
				`kernels/attn.metal:55:12: error: use of undeclared identifier 'half4x4'`,
				`kernels/attn.metal:102:5: error: no matching function for call to 'simdgroup_multiply_accumulate'`,
				`metal: error: cannot open file 'missing.metal'`,
			}, "\n"),
			wantLines: []string{
				"kernels/attn.metal:55 | half4x4 | undefined_symbol",
				"kernels/attn.metal:102 | simdgroup_multiply_accumulate | type_mismatch",
				"metal:0 | missing.metal | build_error",
			},
		},
		{
			name: "deduplicates identical errors",
			raw: strings.Join([]string{
				`pkg/a.go:10:2: undefined: mySym`,
				`pkg/a.go:10:9: undefined: mySym`,
				`pkg/a.go:10:2: undefined: mySym`,
			}, "\n"),
			wantLines: []string{
				"pkg/a.go:10 | mySym | undefined_symbol",
			},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := CompressBuildErrors(tc.raw)
			if len(tc.wantLines) == 0 {
				if got != "" {
					t.Fatalf("expected empty output, got %q", got)
				}
				return
			}
			gotLines := strings.Split(got, "\n")
			if len(gotLines) != len(tc.wantLines) {
				t.Fatalf("line count mismatch: got %d, want %d\nGot:\n%s", len(gotLines), len(tc.wantLines), got)
			}
			for i := range tc.wantLines {
				if gotLines[i] != tc.wantLines[i] {
					t.Errorf("line %d: got %q, want %q", i, gotLines[i], tc.wantLines[i])
				}
			}
		})
	}
}

func TestCompressBuildErrors_CappedAt20(t *testing.T) {
	var b strings.Builder
	for i := 1; i <= 35; i++ {
		fmt.Fprintf(&b, "pkg/file%d.go:%d:2: undefined: sym%d\n", i, i*10, i)
	}

	got := CompressBuildErrors(b.String())
	lines := strings.Split(got, "\n")
	if len(lines) != maxCompressedErrors {
		t.Fatalf("expected %d lines, got %d\n%s", maxCompressedErrors, len(lines), got)
	}
	if lines[0] != "pkg/file1.go:10 | sym1 | undefined_symbol" {
		t.Errorf("unexpected first line: %q", lines[0])
	}
	if lines[19] != "pkg/file20.go:200 | sym20 | undefined_symbol" {
		t.Errorf("unexpected 20th line: %q", lines[19])
	}
}
