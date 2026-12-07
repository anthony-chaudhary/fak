package gokernel

import (
	"math"
	"strings"
	"testing"
)

func TestParseAndValidateValidKernels(t *testing.T) {
	cases := []struct {
		name        string
		src         string
		wantName    string
		wantParams  int
		wantGrid    bool
		wantVector4 bool
	}{
		{
			name: "Saxpy",
			src: `package kernel

func Saxpy(a float32, x []float32, y []float32, out []float32, n uint32) {
	gid := BlockIdx.X*BlockDim.X + ThreadIdx.X
	if gid < n {
		out[gid] = float32(a*x[gid]) + y[gid]
	}
}
`,
			wantName:    "Saxpy",
			wantParams:  5,
			wantGrid:    true,
			wantVector4: false,
		},
		{
			name: "SiLUMulWithHelper",
			src: `package kernel

func silu(x float32) float32 {
	return x / (1.0 + Exp32(-x))
}

func SiLUMul(gate []float32, up []float32, out []float32, n uint32) {
	gid := Gid()
	if gid < n {
		out[gid] = silu(gate[gid]) * up[gid]
	}
}
`,
			wantName:    "SiLUMul",
			wantParams:  4,
			wantGrid:    true,
			wantVector4: false,
		},
		{
			name: "L2ClipStructuredLoop",
			src: `package kernel

func L2Clip(x []float32, out []float32, scale *float32, maxNorm float32, n uint32) {
	var sum float32
	for i := uint32(0); i < n; i++ {
		v := x[i]
		sum += v * v
	}
	norm := Sqrt32(sum)
	s := float32(1.0)
	if norm > maxNorm {
		s = maxNorm / norm
	}
	*scale = s
	for i := uint32(0); i < n; i++ {
		out[i] = x[i] * s
	}
}
`,
			wantName:    "L2Clip",
			wantParams:  5,
			wantGrid:    false,
			wantVector4: false,
		},
		{
			name: "Vector4BiasAdd",
			src: `package kernel

func Vector4BiasAdd(ctx GridCtx, a []float32, b []float32, out []float32, bias [4]float32, nVec uint32) {
	gid := ctx.Gid()
	if gid < nVec {
		va := Load4(a, gid)
		vb := Load4(b, gid)
		var vc [4]float32
		for i := 0; i < 4; i++ {
			vc[i] = va[i] + vb[i] + bias[i]
		}
		Store4(out, gid, vc)
	}
}
`,
			wantName:    "Vector4BiasAdd",
			wantParams:  6,
			wantGrid:    true,
			wantVector4: true,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			ir, err := ParseAndValidate(tc.src)
			if err != nil {
				t.Fatalf("ParseAndValidate(%s) unexpected error: %v", tc.name, err)
			}
			if ir.Name != tc.wantName {
				t.Fatalf("ir.Name = %q, want %q", ir.Name, tc.wantName)
			}
			if len(ir.Params) != tc.wantParams {
				t.Fatalf("len(ir.Params) = %d, want %d", len(ir.Params), tc.wantParams)
			}
			if ir.UsesGrid != tc.wantGrid {
				t.Fatalf("ir.UsesGrid = %v, want %v", ir.UsesGrid, tc.wantGrid)
			}
			if ir.UsesVector4 != tc.wantVector4 {
				t.Fatalf("ir.UsesVector4 = %v, want %v", ir.UsesVector4, tc.wantVector4)
			}
		})
	}
}

func TestParseAndValidateRejectsDisallowedConstructs(t *testing.T) {
	cases := []struct {
		name    string
		src     string
		wantSub string
	}{
		{
			name: "MapLocal",
			src: `package kernel
func Bad(x []float32) {
	var m map[int32]float32
	_ = m
}
`,
			wantSub: "maps",
		},
		{
			name: "MapParam",
			src: `package kernel
func Bad(m map[int32]float32) {}
`,
			wantSub: "maps",
		},
		{
			name: "Goroutine",
			src: `package kernel
func helper(x float32) float32 { return x }
func Bad(x []float32) {
	go helper(x[0])
}
`,
			wantSub: "goroutines",
		},
		{
			name: "ChannelParam",
			src: `package kernel
func Bad(ch chan float32) {
	ch <- 1.0
}
`,
			wantSub: "channels",
		},
		{
			name: "ChannelMake",
			src: `package kernel
func Bad(x []float32) {
	ch := make(chan float32, 1)
	_ = ch
}
`,
			wantSub: "channels",
		},
		{
			name: "InterfaceParam",
			src: `package kernel
func Bad(x any) {
	_ = x
}
`,
			wantSub: "interfaces",
		},
		{
			name: "DirectRecursion",
			src: `package kernel
func Bad(x []float32, n uint32) {
	if n > 0 {
		Bad(x, n-1)
	}
}
`,
			wantSub: "recursion",
		},
		{
			name: "MutualRecursion",
			src: `package kernel
func ping(x float32, n uint32) float32 {
	if n == 0 {
		return x
	}
	return pong(x, n-1)
}
func pong(x float32, n uint32) float32 {
	return ping(x, n)
}
func Bad(x []float32, n uint32) {
	x[0] = ping(x[0], n)
}
`,
			wantSub: "recursion",
		},
		{
			name: "DynamicMakeSlice",
			src: `package kernel
func Bad(n uint32) {
	buf := make([]float32, n)
	_ = buf
}
`,
			wantSub: "make",
		},
		{
			name: "DynamicNew",
			src: `package kernel
func Bad() {
	p := new(float32)
	_ = p
}
`,
			wantSub: "new",
		},
		{
			name: "DynamicAppend",
			src: `package kernel
func Bad(x []float32) {
	x = append(x, 1.0)
	_ = x
}
`,
			wantSub: "append",
		},
		{
			name: "SliceCompositeLiteral",
			src: `package kernel
func Bad() {
	x := []float32{1.0, 2.0}
	_ = x
}
`,
			wantSub: "composite literal",
		},
		{
			name: "NestedSliceParam",
			src: `package kernel
func Bad(x [][]float32) {}
`,
			wantSub: "nested slice",
		},
		{
			name: "NestedPointerParam",
			src: `package kernel
func Bad(x **float32) {}
`,
			wantSub: "nested pointer",
		},
		{
			name: "Closure",
			src: `package kernel
func Bad(x []float32) {
	f := func(v float32) float32 { return v * 2 }
	x[0] = f(x[0])
}
`,
			wantSub: "closures",
		},
		{
			name: "DeferStmt",
			src: `package kernel
func noop() {}
func Bad() {
	defer noop()
}
`,
			wantSub: "defer",
		},
		{
			name: "ImportDisallowed",
			src: `package kernel
import "math"
func Bad(x []float32) {
	x[0] = float32(math.Abs(float64(x[0])))
}
`,
			wantSub: "imports",
		},
		{
			name: "MutateReadonlyThreadIdx",
			src: `package kernel
func Bad() {
	ThreadIdx.X = 1
}
`,
			wantSub: "readonly GPU grid builtin",
		},
		{
			name: "PackageVarDisallowed",
			src: `package kernel
var global float32
func Bad() {
	global = 1.0
}
`,
			wantSub: "package-level var",
		},
		{
			name: "EntryReturnsValue",
			src: `package kernel
func Bad(x float32) float32 {
	return x
}
`,
			wantSub: "must not return values",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			ir, err := ParseAndValidate(tc.src)
			if err == nil {
				t.Fatalf("ParseAndValidate(%s) unexpectedly succeeded: %+v", tc.name, ir)
			}
			if !strings.Contains(strings.ToLower(err.Error()), strings.ToLower(tc.wantSub)) {
				t.Fatalf("ParseAndValidate(%s) error = %q, want substring %q", tc.name, err.Error(), tc.wantSub)
			}
		})
	}
}

func TestExtractABILayoutBlackwellVsPreBlackwell(t *testing.T) {
	src := `package kernel

func Saxpy(a float32, x []float32, y []float32, out []float32, n uint32) {
	gid := BlockIdx.X*BlockDim.X + ThreadIdx.X
	if gid < n {
		out[gid] = a*x[gid] + y[gid]
	}
}
`
	ir, err := ParseAndValidate(src)
	if err != nil {
		t.Fatalf("ParseAndValidate failed: %v", err)
	}

	t.Run("BlackwellSM120", func(t *testing.T) {
		abi, err := ExtractABILayout(ir, 120)
		if err != nil {
			t.Fatalf("ExtractABILayout(sm_120) failed: %v", err)
		}
		if abi.ParamBaseOffset != 0x380 {
			t.Fatalf("ParamBaseOffset = 0x%x, want 0x380", abi.ParamBaseOffset)
		}
		if abi.UniformParamBaseReg != "UR4" || abi.UniformParamBaseOffset != 0x358 {
			t.Fatalf("UR4 base = (%q, 0x%x), want (\"UR4\", 0x358)", abi.UniformParamBaseReg, abi.UniformParamBaseOffset)
		}
		want := []struct {
			name   string
			rel    uint32
			offset uint32
			size   uint32
			align  uint32
		}{
			{"a", 0x00, 0x380, 4, 4},
			{"x", 0x08, 0x388, 8, 8},
			{"y", 0x10, 0x390, 8, 8},
			{"out", 0x18, 0x398, 8, 8},
			{"n", 0x20, 0x3a0, 4, 4},
		}
		if len(abi.Params) != len(want) {
			t.Fatalf("len(abi.Params) = %d, want %d", len(abi.Params), len(want))
		}
		for i, w := range want {
			got := abi.Params[i]
			if got.Ordinal != uint16(i) || got.Name != w.name || got.RelativeOffset != w.rel || got.Offset != w.offset || got.Size != w.size || got.Align != w.align {
				t.Fatalf("param[%d] = %+v, want name=%s rel=0x%x off=0x%x size=%d align=%d", i, got, w.name, w.rel, w.offset, w.size, w.align)
			}
		}
		if abi.ParamSize != 0x24 || abi.AlignedParamSize != 0x28 || abi.EndOffset != 0x3a4 {
			t.Fatalf("sizes = (param=0x%x, aligned=0x%x, end=0x%x), want (0x24, 0x28, 0x3a4)", abi.ParamSize, abi.AlignedParamSize, abi.EndOffset)
		}
	})

	t.Run("BlackwellSM100", func(t *testing.T) {
		abi, err := ExtractABILayout(ir, 100)
		if err != nil {
			t.Fatalf("ExtractABILayout(sm_100) failed: %v", err)
		}
		if abi.ParamBaseOffset != 0x380 || abi.UniformParamBaseReg != "UR4" || abi.UniformParamBaseOffset != 0x358 {
			t.Fatalf("sm_100 ABI header mismatch: %+v", abi)
		}
	})

	t.Run("AmpereHopperSM89", func(t *testing.T) {
		abi, err := ExtractABILayout(ir, 89)
		if err != nil {
			t.Fatalf("ExtractABILayout(sm_89) failed: %v", err)
		}
		if abi.ParamBaseOffset != 0x160 {
			t.Fatalf("ParamBaseOffset = 0x%x, want 0x160", abi.ParamBaseOffset)
		}
		if abi.UniformParamBaseReg != "" || abi.UniformParamBaseOffset != 0 {
			t.Fatalf("pre-Blackwell UR4 = (%q, 0x%x), want (\"\", 0)", abi.UniformParamBaseReg, abi.UniformParamBaseOffset)
		}
		wantOffsets := []uint32{0x160, 0x168, 0x170, 0x178, 0x180}
		for i, wantOff := range wantOffsets {
			if abi.Params[i].Offset != wantOff {
				t.Fatalf("param[%d].Offset = 0x%x, want 0x%x", i, abi.Params[i].Offset, wantOff)
			}
		}
		if abi.EndOffset != 0x184 {
			t.Fatalf("EndOffset = 0x%x, want 0x184", abi.EndOffset)
		}
	})

	t.Run("Vector16ByteAlignmentAndGridCtxSkip", func(t *testing.T) {
		vecSrc := `package kernel

func VecKernel(ctx GridCtx, flag bool, v [4]float32, out *float32) {
	if flag && ctx.Gid() == 0 {
		*out = v[0] + v[1] + v[2] + v[3]
	}
}
`
		vecIR, err := ParseAndValidate(vecSrc)
		if err != nil {
			t.Fatalf("ParseAndValidate(VecKernel) failed: %v", err)
		}
		abi, err := ExtractABILayout(vecIR, 120)
		if err != nil {
			t.Fatalf("ExtractABILayout(VecKernel) failed: %v", err)
		}
		if len(abi.Params) != 3 {
			t.Fatalf("len(abi.Params) = %d, want 3 (GridCtx skipped)", len(abi.Params))
		}
		if abi.Params[0].Name != "flag" || abi.Params[0].Offset != 0x380 || abi.Params[0].Size != 1 {
			t.Fatalf("flag param mismatch: %+v", abi.Params[0])
		}
		if abi.Params[1].Name != "v" || abi.Params[1].Offset != 0x390 || abi.Params[1].Size != 16 || abi.Params[1].Align != 16 {
			t.Fatalf("v param mismatch: %+v", abi.Params[1])
		}
		if abi.Params[2].Name != "out" || abi.Params[2].Offset != 0x3a0 || abi.Params[2].Size != 8 || abi.Params[2].Align != 8 {
			t.Fatalf("out param mismatch: %+v", abi.Params[2])
		}
		p, ok := abi.ParamByName("v")
		if !ok || p.Offset != 0x390 {
			t.Fatalf("ParamByName(v) = (%+v, %v), want offset 0x390", p, ok)
		}
	})

	t.Run("InvalidInputs", func(t *testing.T) {
		if _, err := ExtractABILayout(nil, 120); err == nil {
			t.Fatal("expected error for nil KernelIR")
		}
		if _, err := ExtractABILayout(ir, 75); err == nil {
			t.Fatal("expected error for unsupported sm_75")
		}
	})
}

func TestRunCPUGridOracle(t *testing.T) {
	t.Run("VectorAddBitExact", func(t *testing.T) {
		const n = 137
		a := make([]float32, n)
		b := make([]float32, n)
		out := make([]float32, n)
		want := make([]float32, n)
		for i := 0; i < n; i++ {
			a[i] = float32(i)*0.25 - 10.5
			b[i] = float32(n-i) * 0.125
			want[i] = a[i] + b[i]
		}

		const blockX = 32
		gridX := (n + blockX - 1) / blockX
		RunCPUGrid([3]int{gridX, 1, 1}, [3]int{blockX, 1, 1}, func(ctx GridCtx) {
			gid := ctx.BlockIdx.X*ctx.BlockDim.X + ctx.ThreadIdx.X
			if gid < n {
				out[gid] = a[gid] + b[gid]
			}
		})

		for i := 0; i < n; i++ {
			if math.Float32bits(out[i]) != math.Float32bits(want[i]) {
				t.Fatalf("VectorAdd mismatch at %d: got %g (0x%08x), want %g (0x%08x)", i, out[i], math.Float32bits(out[i]), want[i], math.Float32bits(want[i]))
			}
		}
	})

	t.Run("SaxpyAndSiLUMul", func(t *testing.T) {
		const n = 64
		x := make([]float32, n)
		y := make([]float32, n)
		saxpyOut := make([]float32, n)
		siluOut := make([]float32, n)
		const alpha float32 = 2.5
		for i := 0; i < n; i++ {
			x[i] = float32(i-32) * 0.1
			y[i] = float32(i) * 0.05
		}

		RunCPUGrid([3]int{2, 1, 1}, [3]int{32, 1, 1}, func(ctx GridCtx) {
			gid := ctx.Gid()
			if gid < n {
				saxpyOut[gid] = float32(alpha*x[gid]) + y[gid]
				siluOut[gid] = (x[gid] / (1.0 + Exp32(-x[gid]))) * y[gid]
			}
		})

		for i := 0; i < n; i++ {
			wantSaxpy := float32(alpha*x[i]) + y[i]
			if math.Float32bits(saxpyOut[i]) != math.Float32bits(wantSaxpy) {
				t.Fatalf("Saxpy mismatch at %d", i)
			}
			wantSilu := (x[i] / (1.0 + float32(math.Exp(float64(-x[i]))))) * y[i]
			if math.Float32bits(siluOut[i]) != math.Float32bits(wantSilu) {
				t.Fatalf("SiLUMul mismatch at %d", i)
			}
		}
	})

	t.Run("Vector4LoadStore", func(t *testing.T) {
		const nVec = 8
		a := make([]float32, nVec*4)
		b := make([]float32, nVec*4)
		out := make([]float32, nVec*4)
		for i := range a {
			a[i] = float32(i)
			b[i] = float32(i) * 0.5
		}

		RunCPUGrid([3]int{1, 1, 1}, [3]int{nVec, 1, 1}, func(ctx GridCtx) {
			gid := ctx.Gid()
			va := Load4(a, gid)
			vb := Load4(b, gid)
			var vc [4]float32
			for i := 0; i < 4; i++ {
				vc[i] = va[i] + vb[i]
			}
			Store4(out, gid, vc)
		})

		for i := range out {
			want := a[i] + b[i]
			if math.Float32bits(out[i]) != math.Float32bits(want) {
				t.Fatalf("Load4/Store4 mismatch at %d: got %g, want %g", i, out[i], want)
			}
		}
	})

	t.Run("Deterministic3DGridAndZeroGuards", func(t *testing.T) {
		var order []uint32
		grid, block := [3]int{2, 2, 1}, [3]int{2, 1, 1}
		RunCPUGrid(grid, block, func(ctx GridCtx) {
			id := ctx.GlobalY()*ctx.GridDim.X*ctx.BlockDim.X + ctx.GlobalX()
			order = append(order, id)
		})
		want := grid[0] * grid[1] * grid[2] * block[0] * block[1] * block[2]
		if len(order) != want {
			t.Fatalf("visited %d threads, want %d", len(order), want)
		}
		var order2 []uint32
		RunCPUGrid([3]int{2, 2, 1}, [3]int{2, 1, 1}, func(ctx GridCtx) {
			id := ctx.GlobalY()*ctx.GridDim.X*ctx.BlockDim.X + ctx.GlobalX()
			order2 = append(order2, id)
		})
		for i := range order {
			if order[i] != order2[i] {
				t.Fatalf("non-deterministic order at %d: %d vs %d", i, order[i], order2[i])
			}
		}

		called := false
		RunCPUGrid([3]int{0, 1, 1}, [3]int{32, 1, 1}, func(ctx GridCtx) {
			called = true
		})
		if called {
			t.Fatal("zero grid dimension should not invoke fn")
		}
	})
}
