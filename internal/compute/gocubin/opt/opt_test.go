package opt

import (
	"errors"
	"go/ast"
	"go/token"
	"math"
	"reflect"
	"strconv"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/compute/gokernel"
)

type evalStats struct {
	load4Calls  int
	store4Calls int
}

type astEvaluator struct {
	ir       *gokernel.KernelIR
	ctx      gokernel.GridCtx
	ptrAddrs map[string]uint64
	stats    *evalStats
}

func execKernelOnCPUGrid(t *testing.T, ir *gokernel.KernelIR, grid, block [3]int, args map[string]any, ptrAddrs map[string]uint64) evalStats {
	t.Helper()
	var stats evalStats
	gokernel.RunCPUGrid(grid, block, func(ctx gokernel.GridCtx) {
		env := make(map[string]any, len(args)+1)
		for k, v := range args {
			env[k] = v
		}
		for _, p := range ir.Params {
			if p.Kind == gokernel.ParamGridCtx {
				env[p.Name] = ctx
			}
		}
		ev := &astEvaluator{
			ir:       ir,
			ctx:      ctx,
			ptrAddrs: ptrAddrs,
			stats:    &stats,
		}
		ev.execBlock(ir.FuncDecl.Body, env)
	})
	return stats
}

func (e *astEvaluator) execBlock(b *ast.BlockStmt, env map[string]any) (any, bool) {
	if b == nil {
		return nil, false
	}
	for _, s := range b.List {
		if val, ret := e.execStmt(s, env); ret {
			return val, true
		}
	}
	return nil, false
}

func (e *astEvaluator) execStmt(s ast.Stmt, env map[string]any) (any, bool) {
	if s == nil {
		return nil, false
	}
	switch x := s.(type) {
	case *ast.BlockStmt:
		return e.execBlock(x, env)
	case *ast.ReturnStmt:
		if len(x.Results) == 0 {
			return nil, true
		}
		return e.evalExpr(x.Results[0], env), true
	case *ast.DeclStmt:
		if gd, ok := x.Decl.(*ast.GenDecl); ok && gd.Tok == token.VAR {
			for _, sp := range gd.Specs {
				vs := sp.(*ast.ValueSpec)
				for i, n := range vs.Names {
					if i < len(vs.Values) {
						env[n.Name] = e.evalExpr(vs.Values[i], env)
					} else {
						env[n.Name] = zeroValueForType(vs.Type)
					}
				}
			}
		}
	case *ast.AssignStmt:
		vals := make([]any, len(x.Rhs))
		for i, r := range x.Rhs {
			vals[i] = e.evalExpr(r, env)
		}
		for i, lhs := range x.Lhs {
			v := vals[i]
			switch x.Tok {
			case token.DEFINE, token.ASSIGN:
				e.assignLhs(lhs, v, env)
			case token.ADD_ASSIGN:
				cur := e.evalExpr(lhs, env)
				e.assignLhs(lhs, evalBinOp(cur, v, token.ADD), env)
			case token.SUB_ASSIGN:
				cur := e.evalExpr(lhs, env)
				e.assignLhs(lhs, evalBinOp(cur, v, token.SUB), env)
			case token.MUL_ASSIGN:
				cur := e.evalExpr(lhs, env)
				e.assignLhs(lhs, evalBinOp(cur, v, token.MUL), env)
			case token.QUO_ASSIGN:
				cur := e.evalExpr(lhs, env)
				e.assignLhs(lhs, evalBinOp(cur, v, token.QUO), env)
			}
		}
	case *ast.IncDecStmt:
		cur := e.evalExpr(x.X, env)
		delta := any(int(1))
		switch cur.(type) {
		case uint32:
			delta = uint32(1)
		case int32:
			delta = int32(1)
		case uint64:
			delta = uint64(1)
		case int64:
			delta = int64(1)
		}
		if x.Tok == token.INC {
			e.assignLhs(x.X, evalBinOp(cur, delta, token.ADD), env)
		} else {
			e.assignLhs(x.X, evalBinOp(cur, delta, token.SUB), env)
		}
	case *ast.ExprStmt:
		_ = e.evalExpr(x.X, env)
	case *ast.IfStmt:
		if x.Init != nil {
			e.execStmt(x.Init, env)
		}
		if e.evalExpr(x.Cond, env).(bool) {
			return e.execBlock(x.Body, env)
		}
		if x.Else != nil {
			return e.execStmt(x.Else, env)
		}
	case *ast.ForStmt:
		if x.Init != nil {
			e.execStmt(x.Init, env)
		}
		for x.Cond == nil || e.evalExpr(x.Cond, env).(bool) {
			if val, ret := e.execBlock(x.Body, env); ret {
				return val, true
			}
			if x.Post != nil {
				e.execStmt(x.Post, env)
			}
		}
	}
	return nil, false
}

func (e *astEvaluator) assignLhs(lhs ast.Expr, val any, env map[string]any) {
	switch t := lhs.(type) {
	case *ast.Ident:
		if t.Name == "_" {
			return
		}
		if existing, ok := env[t.Name]; ok && existing != nil {
			val = coerceToType(val, existing)
		}
		env[t.Name] = val
	case *ast.StarExpr:
		ptr := e.evalExpr(t.X, env)
		switch p := ptr.(type) {
		case *float32:
			*p = asFloat32(val)
		}
	case *ast.IndexExpr:
		idx := asInt(e.evalExpr(t.Index, env))
		switch base := t.X.(type) {
		case *ast.Ident:
			target := env[base.Name]
			switch arr := target.(type) {
			case []float32:
				arr[idx] = asFloat32(val)
			case [4]float32:
				arr[idx] = asFloat32(val)
				env[base.Name] = arr
			}
		}
	}
}

func (e *astEvaluator) evalExpr(expr ast.Expr, env map[string]any) any {
	switch x := expr.(type) {
	case *ast.BasicLit:
		switch x.Kind {
		case token.INT:
			v, _ := strconv.ParseInt(x.Value, 0, 64)
			return int(v)
		case token.FLOAT:
			v, _ := strconv.ParseFloat(x.Value, 64)
			return v
		}
	case *ast.Ident:
		switch x.Name {
		case "true":
			return true
		case "false":
			return false
		case "ThreadIdx":
			return e.ctx.ThreadIdx
		case "BlockIdx":
			return e.ctx.BlockIdx
		case "BlockDim":
			return e.ctx.BlockDim
		case "GridDim":
			return e.ctx.GridDim
		}
		return env[x.Name]
	case *ast.ParenExpr:
		return e.evalExpr(x.X, env)
	case *ast.UnaryExpr:
		v := e.evalExpr(x.X, env)
		switch x.Op {
		case token.SUB:
			switch n := v.(type) {
			case float32:
				return -n
			case float64:
				return -n
			case int:
				return -n
			case int32:
				return -n
			case int64:
				return -n
			}
		case token.NOT:
			return !v.(bool)
		}
	case *ast.StarExpr:
		ptr := e.evalExpr(x.X, env)
		if p, ok := ptr.(*float32); ok {
			return *p
		}
	case *ast.BinaryExpr:
		if x.Op == token.LAND {
			return e.evalExpr(x.X, env).(bool) && e.evalExpr(x.Y, env).(bool)
		}
		if x.Op == token.LOR {
			return e.evalExpr(x.X, env).(bool) || e.evalExpr(x.Y, env).(bool)
		}
		lv := e.evalExpr(x.X, env)
		rv := e.evalExpr(x.Y, env)
		return evalBinOp(lv, rv, x.Op)
	case *ast.IndexExpr:
		base := e.evalExpr(x.X, env)
		idx := asInt(e.evalExpr(x.Index, env))
		switch arr := base.(type) {
		case []float32:
			return arr[idx]
		case [4]float32:
			return arr[idx]
		}
	case *ast.SelectorExpr:
		recv := e.evalExpr(x.X, env)
		switch r := recv.(type) {
		case gokernel.Dim3:
			switch x.Sel.Name {
			case "X":
				return r.X
			case "Y":
				return r.Y
			case "Z":
				return r.Z
			}
		case gokernel.GridCtx:
			switch x.Sel.Name {
			case "ThreadIdx":
				return r.ThreadIdx
			case "BlockIdx":
				return r.BlockIdx
			case "BlockDim":
				return r.BlockDim
			case "GridDim":
				return r.GridDim
			}
		}
	case *ast.CallExpr:
		return e.evalCall(x, env)
	}
	return nil
}

func (e *astEvaluator) evalCall(call *ast.CallExpr, env map[string]any) any {
	switch fn := call.Fun.(type) {
	case *ast.SelectorExpr:
		recv := e.evalExpr(fn.X, env)
		if gc, ok := recv.(gokernel.GridCtx); ok {
			switch fn.Sel.Name {
			case "Gid":
				return gc.Gid()
			case "Tid":
				return gc.Tid()
			case "Bid":
				return gc.Bid()
			case "GlobalX":
				return gc.GlobalX()
			case "GlobalY":
				return gc.GlobalY()
			case "GlobalZ":
				return gc.GlobalZ()
			}
		}
	case *ast.Ident:
		switch fn.Name {
		case "float32":
			return asFloat32(e.evalExpr(call.Args[0], env))
		case "float64":
			return asFloat64(e.evalExpr(call.Args[0], env))
		case "uint32":
			return uint32(asUint64(e.evalExpr(call.Args[0], env)))
		case "int32":
			return int32(asInt64(e.evalExpr(call.Args[0], env)))
		case "uint64":
			return asUint64(e.evalExpr(call.Args[0], env))
		case "int64":
			return asInt64(e.evalExpr(call.Args[0], env))
		case "Gid":
			return e.ctx.Gid()
		case "Tid":
			return e.ctx.Tid()
		case "Bid":
			return e.ctx.Bid()
		case "Load4":
			e.stats.load4Calls++
			s := e.evalExpr(call.Args[0], env).([]float32)
			idx := uint32(asUint64(e.evalExpr(call.Args[1], env)))
			return gokernel.Load4(s, idx)
		case "Store4":
			e.stats.store4Calls++
			s := e.evalExpr(call.Args[0], env).([]float32)
			idx := uint32(asUint64(e.evalExpr(call.Args[1], env)))
			v := e.evalExpr(call.Args[2], env).([4]float32)
			gokernel.Store4(s, idx, v)
			return nil
		case "Exp32":
			return gokernel.Exp32(asFloat32(e.evalExpr(call.Args[0], env)))
		case "Sqrt32":
			return gokernel.Sqrt32(asFloat32(e.evalExpr(call.Args[0], env)))
		case "Rsqrt32":
			return gokernel.Rsqrt32(asFloat32(e.evalExpr(call.Args[0], env)))
		case "Fma32":
			return gokernel.Fma32(asFloat32(e.evalExpr(call.Args[0], env)), asFloat32(e.evalExpr(call.Args[1], env)), asFloat32(e.evalExpr(call.Args[2], env)))
		case "Abs32":
			return gokernel.Abs32(asFloat32(e.evalExpr(call.Args[0], env)))
		case "Min32":
			return gokernel.Min32(asFloat32(e.evalExpr(call.Args[0], env)), asFloat32(e.evalExpr(call.Args[1], env)))
		case "Max32":
			return gokernel.Max32(asFloat32(e.evalExpr(call.Args[0], env)), asFloat32(e.evalExpr(call.Args[1], env)))
		case "Clamp32":
			return gokernel.Clamp32(asFloat32(e.evalExpr(call.Args[0], env)), asFloat32(e.evalExpr(call.Args[1], env)), asFloat32(e.evalExpr(call.Args[2], env)))
		case "ptrAddr":
			if id, ok := call.Args[0].(*ast.Ident); ok && e.ptrAddrs != nil {
				if addr, exists := e.ptrAddrs[id.Name]; exists {
					return addr
				}
			}
			s := e.evalExpr(call.Args[0], env).([]float32)
			if len(s) == 0 {
				return uint64(0)
			}
			return uint64(reflect.ValueOf(s).Pointer())
		default:
			if h, ok := e.ir.Helpers[fn.Name]; ok {
				hEnv := make(map[string]any)
				argIdx := 0
				for _, f := range h.Type.Params.List {
					for _, n := range f.Names {
						hEnv[n.Name] = e.evalExpr(call.Args[argIdx], env)
						argIdx++
					}
				}
				val, _ := e.execBlock(h.Body, hEnv)
				return val
			}
		}
	}
	return nil
}

func zeroValueForType(t ast.Expr) any {
	switch x := t.(type) {
	case *ast.Ident:
		switch x.Name {
		case "float32":
			return float32(0)
		case "float64":
			return float64(0)
		case "uint32":
			return uint32(0)
		case "int32":
			return int32(0)
		case "uint64":
			return uint64(0)
		case "int64":
			return int64(0)
		case "bool":
			return false
		}
	case *ast.ArrayType:
		return [4]float32{}
	}
	return nil
}

func coerceToType(v, target any) any {
	switch target.(type) {
	case float32:
		return asFloat32(v)
	case float64:
		return asFloat64(v)
	case uint32:
		return uint32(asUint64(v))
	case int32:
		return int32(asInt64(v))
	case uint64:
		return asUint64(v)
	case int64:
		return asInt64(v)
	default:
		return v
	}
}

func evalBinOp(lv, rv any, op token.Token) any {
	switch l := lv.(type) {
	case float32:
		r := asFloat32(rv)
		switch op {
		case token.ADD:
			return l + r
		case token.SUB:
			return l - r
		case token.MUL:
			return l * r
		case token.QUO:
			return l / r
		case token.LSS:
			return l < r
		case token.LEQ:
			return l <= r
		case token.GTR:
			return l > r
		case token.GEQ:
			return l >= r
		case token.EQL:
			return l == r
		case token.NEQ:
			return l != r
		}
	case float64:
		if _, isF32 := rv.(float32); isF32 {
			return evalBinOp(float32(l), rv, op)
		}
		r := asFloat64(rv)
		switch op {
		case token.ADD:
			return l + r
		case token.SUB:
			return l - r
		case token.MUL:
			return l * r
		case token.QUO:
			return l / r
		case token.LSS:
			return l < r
		case token.GTR:
			return l > r
		}
	case uint32:
		r := uint32(asUint64(rv))
		switch op {
		case token.ADD:
			return l + r
		case token.SUB:
			return l - r
		case token.MUL:
			return l * r
		case token.QUO:
			return l / r
		case token.REM:
			return l % r
		case token.SHR:
			return l >> r
		case token.SHL:
			return l << r
		case token.AND:
			return l & r
		case token.OR:
			return l | r
		case token.LSS:
			return l < r
		case token.LEQ:
			return l <= r
		case token.GTR:
			return l > r
		case token.GEQ:
			return l >= r
		case token.EQL:
			return l == r
		case token.NEQ:
			return l != r
		}
	case uint64:
		r := asUint64(rv)
		switch op {
		case token.ADD:
			return l + r
		case token.SUB:
			return l - r
		case token.MUL:
			return l * r
		case token.AND:
			return l & r
		case token.OR:
			return l | r
		case token.EQL:
			return l == r
		case token.NEQ:
			return l != r
		case token.LSS:
			return l < r
		}
	case int:
		if _, isF32 := rv.(float32); isF32 {
			return evalBinOp(float32(l), rv, op)
		}
		if _, isU32 := rv.(uint32); isU32 {
			return evalBinOp(uint32(l), rv, op)
		}
		r := asInt(rv)
		switch op {
		case token.ADD:
			return l + r
		case token.SUB:
			return l - r
		case token.MUL:
			return l * r
		case token.LSS:
			return l < r
		case token.LEQ:
			return l <= r
		case token.GTR:
			return l > r
		case token.GEQ:
			return l >= r
		case token.EQL:
			return l == r
		case token.NEQ:
			return l != r
		}
	}
	return nil
}

func asFloat32(v any) float32 {
	switch x := v.(type) {
	case float32:
		return x
	case float64:
		return float32(x)
	case int:
		return float32(x)
	case int32:
		return float32(x)
	case uint32:
		return float32(x)
	}
	return 0
}

func asFloat64(v any) float64 {
	switch x := v.(type) {
	case float64:
		return x
	case float32:
		return float64(x)
	case int:
		return float64(x)
	}
	return 0
}

func asUint64(v any) uint64 {
	switch x := v.(type) {
	case uint64:
		return x
	case uint32:
		return uint64(x)
	case int:
		return uint64(x)
	case int32:
		return uint64(x)
	case int64:
		return uint64(x)
	}
	return 0
}

func asInt64(v any) int64 {
	switch x := v.(type) {
	case int64:
		return x
	case int32:
		return int64(x)
	case int:
		return int64(x)
	case uint32:
		return int64(x)
	case uint64:
		return int64(x)
	}
	return 0
}

func asInt(v any) int {
	return int(asInt64(v))
}

func assertBitExact(t *testing.T, label string, got, want []float32) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: len(got)=%d != len(want)=%d", label, len(got), len(want))
	}
	for i := range got {
		if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
			t.Fatalf("%s[%d]: got %g (0x%08x), want %g (0x%08x)", label, i, got[i], math.Float32bits(got[i]), want[i], math.Float32bits(want[i]))
		}
	}
}

func TestVectorizeBitExactParityAlignedAndUnaligned(t *testing.T) {
	const saxpySrc = `package kernel

func Saxpy(a float32, x []float32, y []float32, out []float32, n uint32) {
	gid := Gid()
	if gid < n {
		out[gid] = float32(a*x[gid]) + y[gid]
	}
}
`
	scalarIR, err := gokernel.ParseAndValidate(saxpySrc)
	if err != nil {
		t.Fatalf("ParseAndValidate failed: %v", err)
	}

	vecRes, err := Vectorize(scalarIR, VectorizeOptions{})
	if err != nil {
		t.Fatalf("Vectorize failed: %v", err)
	}
	if !vecRes.Vectorized || vecRes.VectorWidth != 4 {
		t.Fatalf("VectorizeResult = (vectorized=%v, width=%d), want (true, 4)", vecRes.Vectorized, vecRes.VectorWidth)
	}
	if !vecRes.IR.UsesVector4 {
		t.Fatal("vectorized IR UsesVector4 = false, want true")
	}
	if vecRes.Stats.Load4Count != 2 || vecRes.Stats.Store4Count != 1 {
		t.Fatalf("Load4/Store4 counts = (%d, %d), want (2, 1)", vecRes.Stats.Load4Count, vecRes.Stats.Store4Count)
	}
	if vecRes.AlignmentGuard.Mask != 15 || vecRes.AlignmentGuard.AlignBytes != 16 {
		t.Fatalf("unexpected alignment guard: %+v", vecRes.AlignmentGuard)
	}
	if vecRes.AlignmentGuard.Expr != "((x | y | out) & 15) == 0" {
		t.Fatalf("AlignmentGuard.Expr = %q, want %q", vecRes.AlignmentGuard.Expr, "((x | y | out) & 15) == 0")
	}
	if !vecRes.AlignmentGuard.CheckAligned(0x1000, 0x2010, 0x3020) {
		t.Fatal("CheckAligned returned false for 16-byte aligned pointers")
	}
	if vecRes.AlignmentGuard.CheckAligned(0x1000, 0x2004, 0x3020) {
		t.Fatal("CheckAligned returned true for unaligned pointer")
	}
	for _, needle := range []string{"Load4(", "Store4(", "ptrAddr(", "& 15) == 0", ">> 2"} {
		if !strings.Contains(vecRes.Source, needle) {
			t.Fatalf("vectorized source missing %q:\n%s", needle, vecRes.Source)
		}
	}

	sizes := []int{0, 1, 3, 4, 10, 257, 1024}
	for _, n := range sizes {
		t.Run("n="+strconv.Itoa(n), func(t *testing.T) {
			x := make([]float32, n)
			y := make([]float32, n)
			for i := 0; i < n; i++ {
				x[i] = float32(i)*0.25 - 7.5
				y[i] = float32(n-i) * 0.125
			}
			const alpha float32 = 2.75

			want := make([]float32, n)
			blockX := 32
			gridX := (n + blockX - 1) / blockX
			if gridX == 0 {
				gridX = 1
			}
			execKernelOnCPUGrid(t, scalarIR, [3]int{gridX, 1, 1}, [3]int{blockX, 1, 1}, map[string]any{
				"a": alpha, "x": x, "y": y, "out": want, "n": uint32(n),
			}, nil)

			gotAligned := make([]float32, n)
			alignedAddrs := map[string]uint64{"x": 0x1000, "y": 0x2000, "out": 0x3000}
			vecGridX := ((n+3)/4 + blockX - 1) / blockX
			if vecGridX == 0 {
				vecGridX = 1
			}
			stAligned := execKernelOnCPUGrid(t, vecRes.IR, [3]int{vecGridX, 1, 1}, [3]int{blockX, 1, 1}, map[string]any{
				"a": alpha, "x": x, "y": y, "out": gotAligned, "n": uint32(n),
			}, alignedAddrs)
			assertBitExact(t, "aligned", gotAligned, want)
			if n >= 4 && (stAligned.load4Calls == 0 || stAligned.store4Calls == 0) {
				t.Fatalf("n=%d aligned path did not invoke Load4/Store4: %+v", n, stAligned)
			}

			gotUnaligned := make([]float32, n)
			unalignedAddrs := map[string]uint64{"x": 0x1000, "y": 0x2004, "out": 0x3000}
			stUnaligned := execKernelOnCPUGrid(t, vecRes.IR, [3]int{vecGridX, 1, 1}, [3]int{blockX, 1, 1}, map[string]any{
				"a": alpha, "x": x, "y": y, "out": gotUnaligned, "n": uint32(n),
			}, unalignedAddrs)
			assertBitExact(t, "unaligned", gotUnaligned, want)
			if stUnaligned.load4Calls != 0 || stUnaligned.store4Calls != 0 {
				t.Fatalf("n=%d unaligned path unexpectedly invoked Load4/Store4: %+v", n, stUnaligned)
			}
		})
	}
}

func TestVectorizeStructuredLoopL2Clip(t *testing.T) {
	const src = `package kernel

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
`
	scalarIR, err := gokernel.ParseAndValidate(src)
	if err != nil {
		t.Fatalf("ParseAndValidate failed: %v", err)
	}

	vecRes, err := Vectorize(scalarIR, VectorizeOptions{})
	if err != nil {
		t.Fatalf("Vectorize failed: %v", err)
	}
	if !vecRes.IR.UsesVector4 || vecRes.Stats.Load4Count != 1 || vecRes.Stats.Store4Count != 1 {
		t.Fatalf("unexpected L2Clip vectorize stats: %+v", vecRes.Stats)
	}

	for _, n := range []int{0, 1, 3, 4, 10, 257, 1024} {
		x := make([]float32, n)
		for i := range x {
			x[i] = float32(i+1) * 0.5
		}
		want := make([]float32, n)
		var wantScale float32
		execKernelOnCPUGrid(t, scalarIR, [3]int{1, 1, 1}, [3]int{1, 1, 1}, map[string]any{
			"x": x, "out": want, "scale": &wantScale, "maxNorm": float32(5.0), "n": uint32(n),
		}, nil)

		got := make([]float32, n)
		var gotScale float32
		st := execKernelOnCPUGrid(t, vecRes.IR, [3]int{1, 1, 1}, [3]int{1, 1, 1}, map[string]any{
			"x": x, "out": got, "scale": &gotScale, "maxNorm": float32(5.0), "n": uint32(n),
		}, map[string]uint64{"x": 0x1000, "out": 0x2000})

		assertBitExact(t, "L2Clip/n="+strconv.Itoa(n), got, want)
		if math.Float32bits(gotScale) != math.Float32bits(wantScale) {
			t.Fatalf("n=%d scale mismatch: got %g, want %g", n, gotScale, wantScale)
		}
		if n >= 4 && (st.load4Calls == 0 || st.store4Calls == 0) {
			t.Fatalf("n=%d expected Load4/Store4 calls, got %+v", n, st)
		}
	}
}

func TestSpecializeConstantsAndFolding(t *testing.T) {
	const src = `package kernel

func ScaleBias(x []float32, out []float32, scale float32, eps float32, n uint32) {
	gid := Gid()
	if gid < n {
		out[gid] = x[gid]*(scale*2.0) + eps
	}
}
`
	ir, err := gokernel.ParseAndValidate(src)
	if err != nil {
		t.Fatalf("ParseAndValidate failed: %v", err)
	}

	abiBefore, err := gokernel.ExtractABILayout(ir, 120)
	if err != nil {
		t.Fatalf("ExtractABILayout(before) failed: %v", err)
	}

	vecRes, err := Vectorize(ir, VectorizeOptions{
		Constants: map[string]any{
			"scale": float32(1.5),
			"eps":   float32(1e-5),
			"n":     uint32(1024),
		},
	})
	if err != nil {
		t.Fatalf("Vectorize+Specialize failed: %v", err)
	}
	if vecRes.Stats.SpecializedParams != 3 {
		t.Fatalf("SpecializedParams = %d, want 3", vecRes.Stats.SpecializedParams)
	}
	if vecRes.Stats.FoldedConsts == 0 {
		t.Fatalf("expected folded constant expressions, got 0\n%s", vecRes.Source)
	}
	if vecRes.HasScalarTail {
		t.Fatalf("expected HasScalarTail=false for compile-time n=1024\n%s", vecRes.Source)
	}

	abiAfter, err := gokernel.ExtractABILayout(vecRes.IR, 120)
	if err != nil {
		t.Fatalf("ExtractABILayout(after) failed: %v", err)
	}
	if len(abiAfter.Params) != len(abiBefore.Params)-3 {
		t.Fatalf("ABI param count = %d, want %d", len(abiAfter.Params), len(abiBefore.Params)-3)
	}
	for _, removed := range []string{"scale", "eps", "n"} {
		if _, found := abiAfter.ParamByName(removed); found {
			t.Fatalf("specialized param %q still present in ABI", removed)
		}
	}

	const n = 1024
	x := make([]float32, n)
	for i := range x {
		x[i] = float32(i-512) * 0.03125
	}
	want := make([]float32, n)
	execKernelOnCPUGrid(t, ir, [3]int{32, 1, 1}, [3]int{32, 1, 1}, map[string]any{
		"x": x, "out": want, "scale": float32(1.5), "eps": float32(1e-5), "n": uint32(n),
	}, nil)

	got := make([]float32, n)
	execKernelOnCPUGrid(t, vecRes.IR, [3]int{8, 1, 1}, [3]int{32, 1, 1}, map[string]any{
		"x": x, "out": got,
	}, map[string]uint64{"x": 0x1000, "out": 0x2000})

	assertBitExact(t, "ScaleBiasSpecialized", got, want)
}

func TestFusePairBiasAddSiLU(t *testing.T) {
	const biasAddSrc = `package kernel

func BiasAdd(x []float32, bias []float32, tmp []float32, n uint32) {
	gid := Gid()
	if gid < n {
		tmp[gid] = x[gid] + bias[gid]
	}
}
`
	const siluSrc = `package kernel

func silu(v float32) float32 {
	return v / (1.0 + Exp32(-v))
}

func SiLU(tmp []float32, out []float32, n uint32) {
	gid := Gid()
	if gid < n {
		out[gid] = silu(tmp[gid])
	}
}
`
	biasIR, err := gokernel.ParseAndValidate(biasAddSrc)
	if err != nil {
		t.Fatalf("ParseAndValidate(BiasAdd) failed: %v", err)
	}
	siluIR, err := gokernel.ParseAndValidate(siluSrc)
	if err != nil {
		t.Fatalf("ParseAndValidate(SiLU) failed: %v", err)
	}

	fuseRes, err := FusePair(biasIR, siluIR, FuseOptions{})
	if err != nil {
		t.Fatalf("FusePair failed: %v", err)
	}
	if len(fuseRes.EliminatedBuffers) != 1 || fuseRes.EliminatedBuffers[0] != "tmp" {
		t.Fatalf("EliminatedBuffers = %v, want [tmp]", fuseRes.EliminatedBuffers)
	}
	for _, p := range fuseRes.IR.Params {
		if p.Name == "tmp" {
			t.Fatalf("intermediate buffer tmp still present in fused params: %+v", fuseRes.IR.Params)
		}
	}
	if _, hasHelper := fuseRes.IR.Helpers["silu"]; !hasHelper {
		t.Fatalf("helper silu missing in fused IR:\n%s", fuseRes.Source)
	}

	for _, n := range []int{0, 1, 3, 4, 10, 257, 1024} {
		t.Run("n="+strconv.Itoa(n), func(t *testing.T) {
			x := make([]float32, n)
			bias := make([]float32, n)
			for i := 0; i < n; i++ {
				x[i] = float32(i-n/2) * 0.0625
				bias[i] = float32(i%7) * 0.125
			}
			tmp := make([]float32, n)
			want := make([]float32, n)
			blockX := 32
			gridX := (n + blockX - 1) / blockX
			if gridX == 0 {
				gridX = 1
			}
			execKernelOnCPUGrid(t, biasIR, [3]int{gridX, 1, 1}, [3]int{blockX, 1, 1}, map[string]any{
				"x": x, "bias": bias, "tmp": tmp, "n": uint32(n),
			}, nil)
			execKernelOnCPUGrid(t, siluIR, [3]int{gridX, 1, 1}, [3]int{blockX, 1, 1}, map[string]any{
				"tmp": tmp, "out": want, "n": uint32(n),
			}, nil)

			got := make([]float32, n)
			execKernelOnCPUGrid(t, fuseRes.IR, [3]int{gridX, 1, 1}, [3]int{blockX, 1, 1}, map[string]any{
				"x": x, "bias": bias, "out": got, "n": uint32(n),
			}, nil)

			assertBitExact(t, "FusedBiasAddSiLU", got, want)
		})
	}
}

func TestFuseChainThreeStageAndVectorizePipeline(t *testing.T) {
	const stage1Src = `package kernel

func BiasAdd(x []float32, bias []float32, h1 []float32, n uint32) {
	gid := Gid()
	if gid < n {
		h1[gid] = x[gid] + bias[gid]
	}
}
`
	const stage2Src = `package kernel

func silu(v float32) float32 {
	return v / (1.0 + Exp32(-v))
}

func SiLU(h1 []float32, h2 []float32, n uint32) {
	gid := Gid()
	if gid < n {
		h2[gid] = silu(h1[gid])
	}
}
`
	const stage3Src = `package kernel

func ResidualAdd(h2 []float32, residual []float32, out []float32, alpha float32, n uint32) {
	gid := Gid()
	if gid < n {
		out[gid] = h2[gid] + alpha*residual[gid]
	}
}
`
	k1, err := gokernel.ParseAndValidate(stage1Src)
	if err != nil {
		t.Fatalf("stage1 parse: %v", err)
	}
	k2, err := gokernel.ParseAndValidate(stage2Src)
	if err != nil {
		t.Fatalf("stage2 parse: %v", err)
	}
	k3, err := gokernel.ParseAndValidate(stage3Src)
	if err != nil {
		t.Fatalf("stage3 parse: %v", err)
	}

	fused, err := FuseChain([]*gokernel.KernelIR{k1, k2, k3}, FuseOptions{
		FusedName: "FusedBiasSiLUResidual",
		Constants: map[string]any{"alpha": float32(0.5)},
	})
	if err != nil {
		t.Fatalf("FuseChain failed: %v", err)
	}
	if len(fused.EliminatedBuffers) != 2 || fused.EliminatedBuffers[0] != "h1" || fused.EliminatedBuffers[1] != "h2" {
		t.Fatalf("EliminatedBuffers = %v, want [h1 h2]", fused.EliminatedBuffers)
	}

	vec, err := Vectorize(fused.IR, VectorizeOptions{})
	if err != nil {
		t.Fatalf("Vectorize(fused) failed: %v", err)
	}
	if !vec.IR.UsesVector4 || vec.Stats.Load4Count != 3 || vec.Stats.Store4Count != 1 {
		t.Fatalf("unexpected fused+vectorized stats: %+v", vec.Stats)
	}

	for _, n := range []int{0, 1, 3, 4, 10, 257, 1024} {
		t.Run("n="+strconv.Itoa(n), func(t *testing.T) {
			x := make([]float32, n)
			bias := make([]float32, n)
			res := make([]float32, n)
			for i := 0; i < n; i++ {
				x[i] = float32(i%19-9) * 0.2
				bias[i] = float32(i%5) * 0.1
				res[i] = float32(i) * 0.01
			}
			h1 := make([]float32, n)
			h2 := make([]float32, n)
			want := make([]float32, n)

			blockX := 32
			gridX := (n + blockX - 1) / blockX
			if gridX == 0 {
				gridX = 1
			}
			execKernelOnCPUGrid(t, k1, [3]int{gridX, 1, 1}, [3]int{blockX, 1, 1}, map[string]any{
				"x": x, "bias": bias, "h1": h1, "n": uint32(n),
			}, nil)
			execKernelOnCPUGrid(t, k2, [3]int{gridX, 1, 1}, [3]int{blockX, 1, 1}, map[string]any{
				"h1": h1, "h2": h2, "n": uint32(n),
			}, nil)
			execKernelOnCPUGrid(t, k3, [3]int{gridX, 1, 1}, [3]int{blockX, 1, 1}, map[string]any{
				"h2": h2, "residual": res, "out": want, "alpha": float32(0.5), "n": uint32(n),
			}, nil)

			gotAligned := make([]float32, n)
			vecGridX := ((n+3)/4 + blockX - 1) / blockX
			if vecGridX == 0 {
				vecGridX = 1
			}
			st := execKernelOnCPUGrid(t, vec.IR, [3]int{vecGridX, 1, 1}, [3]int{blockX, 1, 1}, map[string]any{
				"x": x, "bias": bias, "residual": res, "out": gotAligned, "n": uint32(n),
			}, map[string]uint64{"x": 0x1000, "bias": 0x2000, "residual": 0x3000, "out": 0x4000})
			assertBitExact(t, "FusedVec3StageAligned", gotAligned, want)
			if n >= 4 && (st.load4Calls == 0 || st.store4Calls == 0) {
				t.Fatalf("n=%d expected Load4/Store4 on aligned path, got %+v", n, st)
			}

			gotUnaligned := make([]float32, n)
			stUn := execKernelOnCPUGrid(t, vec.IR, [3]int{vecGridX, 1, 1}, [3]int{blockX, 1, 1}, map[string]any{
				"x": x, "bias": bias, "residual": res, "out": gotUnaligned, "n": uint32(n),
			}, map[string]uint64{"x": 0x1004, "bias": 0x2000, "residual": 0x3000, "out": 0x4000})
			assertBitExact(t, "FusedVec3StageUnaligned", gotUnaligned, want)
			if stUn.load4Calls != 0 || stUn.store4Calls != 0 {
				t.Fatalf("n=%d expected scalar fallback on unaligned path, got %+v", n, stUn)
			}
		})
	}
}

func TestVectorizeAndFuseLegalityRejections(t *testing.T) {
	t.Run("AlreadyVectorized", func(t *testing.T) {
		ir, err := gokernel.ParseAndValidate(`package kernel
func Vec(a []float32, out []float32, n uint32) {
	gid := Gid()
	if gid < n {
		v := Load4(a, gid)
		Store4(out, gid, v)
	}
}
`)
		if err != nil {
			t.Fatalf("parse: %v", err)
		}
		if _, err := Vectorize(ir, VectorizeOptions{}); !errors.Is(err, ErrAlreadyVectorized) {
			t.Fatalf("err = %v, want ErrAlreadyVectorized", err)
		}
	})

	t.Run("NonUnitStrideNotVectorizable", func(t *testing.T) {
		ir, err := gokernel.ParseAndValidate(`package kernel
func Stencil(x []float32, out []float32, n uint32) {
	gid := Gid()
	if gid < n {
		out[gid] = x[gid+1]
	}
}
`)
		if err != nil {
			t.Fatalf("parse: %v", err)
		}
		if _, err := Vectorize(ir, VectorizeOptions{}); !errors.Is(err, ErrNotVectorizable) {
			t.Fatalf("err = %v, want ErrNotVectorizable", err)
		}
	})

	t.Run("FuseCrossThreadDataRace", func(t *testing.T) {
		p, err := gokernel.ParseAndValidate(`package kernel
func Prod(x []float32, tmp []float32, n uint32) {
	gid := Gid()
	if gid < n {
		tmp[gid] = x[gid] * 2.0
	}
}
`)
		if err != nil {
			t.Fatalf("parse prod: %v", err)
		}
		c, err := gokernel.ParseAndValidate(`package kernel
func Cons(tmp []float32, out []float32, n uint32) {
	gid := Gid()
	if gid < n {
		out[gid] = tmp[gid] + tmp[gid+1]
	}
}
`)
		if err != nil {
			t.Fatalf("parse cons: %v", err)
		}
		if _, err := FusePair(p, c, FuseOptions{}); !errors.Is(err, ErrCrossThreadDataRace) {
			t.Fatalf("err = %v, want ErrCrossThreadDataRace", err)
		}
	})

	t.Run("FuseIncompatibleBounds", func(t *testing.T) {
		p, _ := gokernel.ParseAndValidate(`package kernel
func Prod(x []float32, tmp []float32, n uint32) {
	gid := Gid()
	if gid < n {
		tmp[gid] = x[gid]
	}
}
`)
		c, _ := gokernel.ParseAndValidate(`package kernel
func Cons(tmp []float32, out []float32, m uint32) {
	gid := Gid()
	if gid < m {
		out[gid] = tmp[gid]
	}
}
`)
		if _, err := FusePair(p, c, FuseOptions{}); !errors.Is(err, ErrIncompatibleBounds) {
			t.Fatalf("err = %v, want ErrIncompatibleBounds", err)
		}
	})

	t.Run("FuseParamTypeConflict", func(t *testing.T) {
		p, _ := gokernel.ParseAndValidate(`package kernel
func Prod(x []float32, k float32, tmp []float32, n uint32) {
	gid := Gid()
	if gid < n {
		tmp[gid] = x[gid] + k
	}
}
`)
		c, _ := gokernel.ParseAndValidate(`package kernel
func Cons(tmp []float32, k int32, out []float32, n uint32) {
	gid := Gid()
	if gid < n {
		out[gid] = tmp[gid] + float32(k)
	}
}
`)
		if _, err := FusePair(p, c, FuseOptions{}); !errors.Is(err, ErrParamTypeConflict) {
			t.Fatalf("err = %v, want ErrParamTypeConflict", err)
		}
	})

	t.Run("FuseHelperConflict", func(t *testing.T) {
		p, _ := gokernel.ParseAndValidate(`package kernel
func act(v float32) float32 { return v + 1.0 }
func Prod(x []float32, tmp []float32, n uint32) {
	gid := Gid()
	if gid < n {
		tmp[gid] = act(x[gid])
	}
}
`)
		c, _ := gokernel.ParseAndValidate(`package kernel
func act(v float32) float32 { return v * 2.0 }
func Cons(tmp []float32, out []float32, n uint32) {
	gid := Gid()
	if gid < n {
		out[gid] = act(tmp[gid])
	}
}
`)
		if _, err := FusePair(p, c, FuseOptions{}); !errors.Is(err, ErrHelperConflict) {
			t.Fatalf("err = %v, want ErrHelperConflict", err)
		}
	})
}
