package compute

import (
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

func extractGoFuncSource(t *testing.T, path, name string) string {
	t.Helper()
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	fset := token.NewFileSet()
	file, err := parser.ParseFile(fset, path, raw, 0)
	if err != nil {
		t.Fatal(err)
	}
	src := string(raw)
	for _, decl := range file.Decls {
		fn, ok := decl.(*ast.FuncDecl)
		if !ok || fn.Name.Name != name {
			continue
		}
		return src[fset.Position(fn.Pos()).Offset:fset.Position(fn.End()).Offset]
	}
	t.Fatalf("%s: missing function %s", path, name)
	return ""
}

func TestIQ4NLSequenceMatrixBytes(t *testing.T) {
	fnSrc := extractGoFuncSource(t, "cuda_qwen35_sequence.go", "qwen35SequenceMatrixBytes")
	prog := `package main

import (
	"fmt"
	"os"
)

type Dtype int

const (
	F32 Dtype = iota
	F16
	Q8_0
	Q4_K
	Q5_K
	Q6_K
	Q2_K
	Q3_K
	IQ4_XS
	IQ4_NL
	Q2_0
	IQ2_XXS
	IQ2_XS
)

func (d Dtype) Bytes() int {
	if d == F32 {
		return 4
	}
	if d == F16 {
		return 2
	}
	return 1
}

type Tensor struct {
	Dtype Dtype
	Shape []int
}

func (t Tensor) Numel() int {
	n := 1
	for _, d := range t.Shape {
		n *= d
	}
	return n
}

const (
	qwen35GDNMaxCInt = 2147483647
	q3kSuperBlock    = 110
	iq4xsSuperBlock  = 136
	rawIQSuper       = 256
	iq4nlSuperBlock  = 144
)

func qwen35GDNCheckedMul(limit int64, values ...int64) (int64, bool) {
	n := int64(1)
	for _, v := range values {
		if v <= 0 || n > limit/v {
			return 0, false
		}
		n *= v
	}
	return n, true
}

func qwen35GDNShapeBytes(shape []int, bytes int) (int, bool) {
	v := []int64{int64(bytes)}
	for _, x := range shape {
		v = append(v, int64(x))
	}
	n, ok := qwen35GDNCheckedMul(int64(^uint(0)>>1), v...)
	return int(n), ok
}

func qwen35SequenceIQ2MatrixBytes(Tensor) (int, bool) { return 0, false }

` + fnSrc + `

func main() {
	cases := []struct {
		name      string
		shape     []int
		wantBytes int
		wantOK    bool
	}{
		{"qwen38_mlp_up", []int{17408, 5120}, 17408 * (5120 / 256) * 144, true},
		{"qwen38_mlp_down", []int{5120, 17408}, 5120 * (17408 / 256) * 144, true},
		{"qwen38_attn_qg", []int{12288, 5120}, 12288 * (5120 / 256) * 144, true},
		{"qwen38_attn_o", []int{5120, 6144}, 5120 * (6144 / 256) * 144, true},
		{"qwen38_output", []int{248320, 5120}, 248320 * (5120 / 256) * 144, true},
		{"min_valid", []int{1, 256}, 144, true},
		{"max_cint_out", []int{qwen35GDNMaxCInt - 7, 256}, (qwen35GDNMaxCInt - 7) * 144, true},
		{"overflow_out_plus_7", []int{qwen35GDNMaxCInt - 6, 256}, 0, false},
		{"overflow_cint_in", []int{1, qwen35GDNMaxCInt + 1}, 0, false},
		{"rank_1", []int{256}, 0, false},
		{"rank_3", []int{2, 4, 256}, 0, false},
		{"zero_out", []int{0, 256}, 0, false},
		{"neg_out", []int{-1, 256}, 0, false},
		{"zero_in", []int{4, 0}, 0, false},
		{"neg_in", []int{4, -256}, 0, false},
		{"misaligned_row_numel_div_256", []int{2, 128}, 0, false},
		{"misaligned_row_32", []int{8, 32}, 0, false},
	}
	for _, tc := range cases {
		got, ok := qwen35SequenceMatrixBytes(Tensor{Dtype: IQ4_NL, Shape: tc.shape})
		if ok != tc.wantOK || got != tc.wantBytes {
			fmt.Fprintf(os.Stderr, "%s: shape=%v got (%d,%v), want (%d,%v)\n", tc.name, tc.shape, got, ok, tc.wantBytes, tc.wantOK)
			os.Exit(1)
		}
	}
}
`
	dir := t.TempDir()
	srcPath := filepath.Join(dir, "main.go")
	if err := os.WriteFile(srcPath, []byte(prog), 0o600); err != nil {
		t.Fatal(err)
	}
	cmd := exec.Command("go", "run", srcPath)
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("extracted qwen35SequenceMatrixBytes check failed: %v\n%s", err, out)
	}
}

func TestCUDAQwen35SequenceIQ4NLDispatchContract(t *testing.T) {
	if !IsRawIQ(IQ4_NL) {
		t.Fatal("IQ4_NL must be a registered raw IQ dtype")
	}
	if iq4nlSuperBlock != 144 {
		t.Fatalf("iq4nlSuperBlock = %d, want 144", iq4nlSuperBlock)
	}
	if bb, ok := RawIQBlockBytes(IQ4_NL); !ok || bb != iq4nlSuperBlock {
		t.Fatalf("RawIQBlockBytes(IQ4_NL) = (%d,%v), want (144,true)", bb, ok)
	}
	if rawIQSuper != 256 {
		t.Fatalf("rawIQSuper = %d, want 256", rawIQSuper)
	}

	matMulSrc := extractGoFuncSource(t, "cuda_kernels.go", "qwen35SequenceMatMulLocked")
	for _, needle := range []string{
		"case IQ4_NL:",
		"tokens < 1 || tokens > cudaIQGEMVMaxTokens || in%rawIQSuper != 0",
		"c.releaseTransientBuffers([]*cudaBuf{b})",
		"cudaIQGEMV(IQ4_NL, wb, c.cf(x), c.cf(y), out, in, tokens)",
	} {
		if !strings.Contains(matMulSrc, needle) {
			t.Fatalf("qwen35SequenceMatMulLocked missing %q", needle)
		}
	}

	gemvSrc, err := os.ReadFile("cuda_iq_gemv.go")
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(gemvSrc), "case IQ4_NL:") || !strings.Contains(string(gemvSrc), "C.fcuda_iq4nl_gemv(") {
		t.Fatal("cuda_iq_gemv.go must dispatch IQ4_NL to fcuda_iq4nl_gemv")
	}

	cuhSrc, err := os.ReadFile(filepath.Join("cuda", "iq_gemv.cuh"))
	if err != nil {
		t.Fatal(err)
	}
	for _, needle := range []string{
		"fcuda_iq4nl_gemv(",
		"k_iq4nl_gemv<<<dim3((out + 7) / 8, P)",
		"fcuda_kvalues_iq4nl",
	} {
		if !strings.Contains(string(cuhSrc), needle) {
			t.Fatalf("cuda/iq_gemv.cuh missing %q", needle)
		}
	}

	req := Qwen35SequencePrefillRequest{
		TokenIDs: make([]int, 256),
		Layers: []Qwen35SequenceLayer{{
			Linear: false,
			Q:      Tensor{Dtype: IQ4_NL, Shape: []int{12288, 5120}},
			K:      Tensor{Dtype: IQ4_NL, Shape: []int{1024, 5120}},
			V:      Tensor{Dtype: IQ4_NL, Shape: []int{1024, 5120}},
			O:      Tensor{Dtype: IQ4_NL, Shape: []int{5120, 6144}},
			Gate:   Tensor{Dtype: IQ4_NL, Shape: []int{17408, 5120}},
			Up:     Tensor{Dtype: IQ4_NL, Shape: []int{17408, 5120}},
			Down:   Tensor{Dtype: IQ4_NL, Shape: []int{5120, 17408}},
		}},
	}
	plan, err := planCUDASequenceSplitScratch(req, CUDAQ4KPrefillCompensated, nil)
	if err != nil {
		t.Fatalf("planCUDASequenceSplitScratch(IQ4_NL) unexpected error: %v", err)
	}
	if plan.weightHalfBytes != 0 || plan.activationHalfBytes != 0 {
		t.Fatalf("planCUDASequenceSplitScratch(IQ4_NL) = %+v, want zero split-half scratch", plan)
	}
}
