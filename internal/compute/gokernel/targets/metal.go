package targets

import (
	"errors"
	"fmt"
	"go/ast"
	"go/token"
	"go/types"
	"sort"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/compute/gokernel"
)

func EmitMSL(k *gokernel.KernelIR) (string, error) {
	if k == nil || k.FuncDecl == nil || k.FuncDecl.Body == nil {
		return "", errors.New("targets: nil KernelIR or missing entry function body")
	}

	e := &mslEmitter{
		ir: k,
	}
	e.scanGridUsage()

	var b strings.Builder
	b.WriteString("#include <metal_stdlib>\n")
	b.WriteString("using namespace metal;\n\n")

	if err := e.emitPackageConsts(&b); err != nil {
		return "", err
	}

	if err := e.emitHelpers(&b); err != nil {
		return "", err
	}

	if err := e.emitEntryKernel(&b); err != nil {
		return "", err
	}

	return b.String(), nil
}

type mslEmitter struct {
	ir       *gokernel.KernelIR
	usesGid  bool
	usesTid  bool
	usesBid  bool
	usesBdim bool
	usesGdim bool
}

func (e *mslEmitter) scanGridUsage() {
	if e.ir.UsesGrid {
		e.usesGid = true
	}
	scanFunc := func(fn *ast.FuncDecl) {
		if fn == nil || fn.Body == nil {
			return
		}
		ast.Inspect(fn.Body, func(n ast.Node) bool {
			switch x := n.(type) {
			case *ast.Ident:
				switch x.Name {
				case "ThreadIdx":
					e.usesTid = true
				case "BlockIdx":
					e.usesBid = true
				case "BlockDim":
					e.usesBdim = true
				case "GridDim":
					e.usesGdim = true
				}
			case *ast.CallExpr:
				switch fun := x.Fun.(type) {
				case *ast.Ident:
					switch fun.Name {
					case "Gid":
						e.usesGid = true
					case "Tid":
						e.usesTid = true
					case "Bid":
						e.usesBid = true
					}
				case *ast.SelectorExpr:
					if e.isGridCtxExpr(fun.X) {
						switch fun.Sel.Name {
						case "Gid", "GlobalX", "GlobalY", "GlobalZ":
							e.usesGid = true
						case "Tid":
							e.usesTid = true
						case "Bid":
							e.usesBid = true
						}
					}
				}
			case *ast.SelectorExpr:
				if e.isGridCtxExpr(x.X) {
					switch x.Sel.Name {
					case "ThreadIdx":
						e.usesTid = true
					case "BlockIdx":
						e.usesBid = true
					case "BlockDim":
						e.usesBdim = true
					case "GridDim":
						e.usesGdim = true
					}
				}
			}
			return true
		})
	}
	scanFunc(e.ir.FuncDecl)
	names := make([]string, 0, len(e.ir.Helpers))
	for name := range e.ir.Helpers {
		names = append(names, name)
	}
	sort.Strings(names)
	for _, name := range names {
		scanFunc(e.ir.Helpers[name])
	}
}

func (e *mslEmitter) emitPackageConsts(b *strings.Builder) error {
	if e.ir.File == nil {
		return nil
	}
	wrote := false
	for _, decl := range e.ir.File.Decls {
		gd, ok := decl.(*ast.GenDecl)
		if !ok || gd.Tok != token.CONST {
			continue
		}
		for _, spec := range gd.Specs {
			vs, ok := spec.(*ast.ValueSpec)
			if !ok {
				continue
			}
			for i, name := range vs.Names {
				if name.Name == "_" {
					continue
				}
				var t types.Type
				if e.ir.TypesInfo != nil {
					if obj := e.ir.TypesInfo.Defs[name]; obj != nil {
						t = obj.Type()
					}
				}
				mslT, err := mslType(t)
				if err != nil {
					return err
				}
				valExpr := zeroMSLValue(t)
				if i < len(vs.Values) {
					valExpr, err = e.emitExpr(vs.Values[i])
					if err != nil {
						return err
					}
				}
				fmt.Fprintf(b, "constant %s %s = %s;\n", mslT, name.Name, valExpr)
				wrote = true
			}
		}
	}
	if wrote {
		b.WriteByte('\n')
	}
	return nil
}

func (e *mslEmitter) emitHelpers(b *strings.Builder) error {
	if len(e.ir.Helpers) == 0 {
		return nil
	}
	names := make([]string, 0, len(e.ir.Helpers))
	for name := range e.ir.Helpers {
		names = append(names, name)
	}
	sort.Strings(names)

	for _, name := range names {
		fn := e.ir.Helpers[name]
		retType := "void"
		var params []string
		if e.ir.TypesInfo != nil {
			if obj, ok := e.ir.TypesInfo.Defs[fn.Name].(*types.Func); ok {
				sig := obj.Type().(*types.Signature)
				if sig.Results().Len() == 1 {
					rt, err := mslType(sig.Results().At(0).Type())
					if err != nil {
						return err
					}
					retType = rt
				}
				for i := 0; i < sig.Params().Len(); i++ {
					p := sig.Params().At(i)
					if isNamedGridCtx(p.Type()) {
						continue
					}
					pt, err := mslHelperParamType(p.Type())
					if err != nil {
						return err
					}
					params = append(params, fmt.Sprintf("%s %s", pt, p.Name()))
				}
			}
		}
		fmt.Fprintf(b, "inline %s %s(%s) {\n", retType, name, strings.Join(params, ", "))
		if err := e.emitBlockStmts(b, fn.Body.List, 1); err != nil {
			return err
		}
		b.WriteString("}\n\n")
	}
	return nil
}

func (e *mslEmitter) emitEntryKernel(b *strings.Builder) error {
	var sigParams []string
	bufIdx := 0
	for _, p := range e.ir.Params {
		switch p.Kind {
		case gokernel.ParamGridCtx:
			continue
		case gokernel.ParamSlice, gokernel.ParamPointer:
			elemT, err := mslElemTypeName(p.ElemType)
			if err != nil {
				return fmt.Errorf("targets: param %q: %w", p.Name, err)
			}
			sigParams = append(sigParams, fmt.Sprintf("device %s* %s [[buffer(%d)]]", elemT, p.Name, bufIdx))
			bufIdx++
		case gokernel.ParamScalar, gokernel.ParamVector:
			valT, err := mslTypeName(p.TypeName)
			if err != nil {
				return fmt.Errorf("targets: param %q: %w", p.Name, err)
			}
			sigParams = append(sigParams, fmt.Sprintf("constant %s& %s [[buffer(%d)]]", valT, p.Name, bufIdx))
			bufIdx++
		default:
			return fmt.Errorf("targets: unsupported parameter kind %s for %q", p.Kind, p.Name)
		}
	}

	if e.usesGid {
		sigParams = append(sigParams, "uint3 _gid [[thread_position_in_grid]]")
	}
	if e.usesTid {
		sigParams = append(sigParams, "uint3 _tid [[thread_position_in_threadgroup]]")
	}
	if e.usesBid {
		sigParams = append(sigParams, "uint3 _bid [[threadgroup_position_in_grid]]")
	}
	if e.usesBdim {
		sigParams = append(sigParams, "uint3 _bdim [[threads_per_threadgroup]]")
	}
	if e.usesGdim {
		sigParams = append(sigParams, "uint3 _gdim [[threadgroups_per_grid]]")
	}

	fmt.Fprintf(b, "kernel void %s(\n", e.ir.Name)
	for i, sp := range sigParams {
		if i < len(sigParams)-1 {
			fmt.Fprintf(b, "    %s,\n", sp)
		} else {
			fmt.Fprintf(b, "    %s\n", sp)
		}
	}
	b.WriteString(") {\n")
	if err := e.emitBlockStmts(b, e.ir.FuncDecl.Body.List, 1); err != nil {
		return err
	}
	b.WriteString("}\n")
	return nil
}

func (e *mslEmitter) emitBlockStmts(b *strings.Builder, stmts []ast.Stmt, indent int) error {
	for _, s := range stmts {
		if err := e.emitStmt(b, s, indent); err != nil {
			return err
		}
	}
	return nil
}

func (e *mslEmitter) emitStmt(b *strings.Builder, stmt ast.Stmt, indent int) error {
	pad := strings.Repeat("    ", indent)
	switch s := stmt.(type) {
	case *ast.EmptyStmt:
		return nil
	case *ast.BlockStmt:
		fmt.Fprintf(b, "%s{\n", pad)
		if err := e.emitBlockStmts(b, s.List, indent+1); err != nil {
			return err
		}
		fmt.Fprintf(b, "%s}\n", pad)
		return nil
	case *ast.DeclStmt:
		gd, ok := s.Decl.(*ast.GenDecl)
		if !ok {
			return fmt.Errorf("targets: unsupported declaration statement %T", s.Decl)
		}
		isConst := gd.Tok == token.CONST
		for _, spec := range gd.Specs {
			vs, ok := spec.(*ast.ValueSpec)
			if !ok {
				continue
			}
			for i, name := range vs.Names {
				if name.Name == "_" {
					continue
				}
				t := e.typeOfIdent(name)
				mslT, err := mslType(t)
				if err != nil {
					return err
				}
				initExpr := zeroMSLValue(t)
				if i < len(vs.Values) {
					initExpr, err = e.emitExpr(vs.Values[i])
					if err != nil {
						return err
					}
				}
				if isConst {
					fmt.Fprintf(b, "%sconst %s %s = %s;\n", pad, mslT, name.Name, initExpr)
				} else {
					fmt.Fprintf(b, "%s%s %s = %s;\n", pad, mslT, name.Name, initExpr)
				}
			}
		}
		return nil
	case *ast.AssignStmt:
		return e.emitAssignStmt(b, s, pad)
	case *ast.IncDecStmt:
		x, err := e.emitExpr(s.X)
		if err != nil {
			return err
		}
		fmt.Fprintf(b, "%s%s%s;\n", pad, x, s.Tok.String())
		return nil
	case *ast.ExprStmt:
		x, err := e.emitExpr(s.X)
		if err != nil {
			return err
		}
		fmt.Fprintf(b, "%s%s;\n", pad, x)
		return nil
	case *ast.ReturnStmt:
		if len(s.Results) == 0 {
			fmt.Fprintf(b, "%sreturn;\n", pad)
			return nil
		}
		res, err := e.emitExpr(s.Results[0])
		if err != nil {
			return err
		}
		fmt.Fprintf(b, "%sreturn %s;\n", pad, res)
		return nil
	case *ast.BranchStmt:
		switch s.Tok {
		case token.BREAK:
			fmt.Fprintf(b, "%sbreak;\n", pad)
		case token.CONTINUE:
			fmt.Fprintf(b, "%scontinue;\n", pad)
		default:
			return fmt.Errorf("targets: unsupported branch %s", s.Tok)
		}
		return nil
	case *ast.IfStmt:
		if s.Init != nil {
			fmt.Fprintf(b, "%s{\n", pad)
			if err := e.emitStmt(b, s.Init, indent+1); err != nil {
				return err
			}
			noInit := *s
			noInit.Init = nil
			if err := e.emitStmt(b, &noInit, indent+1); err != nil {
				return err
			}
			fmt.Fprintf(b, "%s}\n", pad)
			return nil
		}
		return e.emitIfChain(b, s, indent, false)
	case *ast.ForStmt:
		var initStr, condStr, postStr string
		var err error
		if s.Init != nil {
			initStr, err = e.emitSimpleStmtInline(s.Init)
			if err != nil {
				return err
			}
		}
		if s.Cond != nil {
			condStr, err = e.emitExpr(s.Cond)
			if err != nil {
				return err
			}
		}
		if s.Post != nil {
			postStr, err = e.emitSimpleStmtInline(s.Post)
			if err != nil {
				return err
			}
		}
		fmt.Fprintf(b, "%sfor (%s; %s; %s) {\n", pad, initStr, condStr, postStr)
		if err := e.emitBlockStmts(b, s.Body.List, indent+1); err != nil {
			return err
		}
		fmt.Fprintf(b, "%s}\n", pad)
		return nil
	case *ast.RangeStmt:
		return e.emitRangeStmt(b, s, indent)
	case *ast.SwitchStmt:
		return e.emitSwitchStmt(b, s, indent)
	default:
		return fmt.Errorf("targets: unsupported statement %T", stmt)
	}
}

func (e *mslEmitter) emitIfChain(b *strings.Builder, s *ast.IfStmt, indent int, isElseIf bool) error {
	pad := strings.Repeat("    ", indent)
	cond, err := e.emitExpr(s.Cond)
	if err != nil {
		return err
	}
	if isElseIf {
		fmt.Fprintf(b, " else if (%s) {\n", cond)
	} else {
		fmt.Fprintf(b, "%sif (%s) {\n", pad, cond)
	}
	if err := e.emitBlockStmts(b, s.Body.List, indent+1); err != nil {
		return err
	}
	fmt.Fprintf(b, "%s}", pad)
	switch el := s.Else.(type) {
	case nil:
		b.WriteByte('\n')
	case *ast.IfStmt:
		return e.emitIfChain(b, el, indent, true)
	case *ast.BlockStmt:
		b.WriteString(" else {\n")
		if err := e.emitBlockStmts(b, el.List, indent+1); err != nil {
			return err
		}
		fmt.Fprintf(b, "%s}\n", pad)
	default:
		return fmt.Errorf("targets: unsupported else branch %T", el)
	}
	return nil
}

func (e *mslEmitter) emitRangeStmt(b *strings.Builder, s *ast.RangeStmt, indent int) error {
	pad := strings.Repeat("    ", indent)
	xExpr, err := e.emitExpr(s.X)
	if err != nil {
		return err
	}
	keyName := "_i"
	keyType := "uint"
	if id, ok := s.Key.(*ast.Ident); ok && id.Name != "_" {
		keyName = id.Name
		if kt := e.typeOfIdent(id); kt != nil {
			if mt, err := mslType(kt); err == nil {
				keyType = mt
			}
		}
	}

	var bound string
	isVec4 := false
	if rt := e.typeOfExpr(s.X); rt != nil {
		if arr, ok := rt.Underlying().(*types.Array); ok && arr.Len() == 4 {
			bound = "4u"
			isVec4 = true
		} else {
			bound = xExpr
		}
	} else {
		bound = xExpr
	}

	fmt.Fprintf(b, "%sfor (%s %s = 0; %s < %s; %s++) {\n", pad, keyType, keyName, keyName, bound, keyName)
	if valID, ok := s.Value.(*ast.Ident); ok && valID.Name != "_" {
		valType := "float"
		if vt := e.typeOfIdent(valID); vt != nil {
			if mt, err := mslType(vt); err == nil {
				valType = mt
			}
		}
		innerPad := strings.Repeat("    ", indent+1)
		if isVec4 {
			fmt.Fprintf(b, "%s%s %s = %s[%s];\n", innerPad, valType, valID.Name, xExpr, keyName)
		} else {
			fmt.Fprintf(b, "%s%s %s = %s[%s];\n", innerPad, valType, valID.Name, xExpr, keyName)
		}
	}
	if err := e.emitBlockStmts(b, s.Body.List, indent+1); err != nil {
		return err
	}
	fmt.Fprintf(b, "%s}\n", pad)
	return nil
}

func (e *mslEmitter) emitSwitchStmt(b *strings.Builder, s *ast.SwitchStmt, indent int) error {
	pad := strings.Repeat("    ", indent)
	if s.Init != nil {
		fmt.Fprintf(b, "%s{\n", pad)
		if err := e.emitStmt(b, s.Init, indent+1); err != nil {
			return err
		}
		noInit := *s
		noInit.Init = nil
		if err := e.emitStmt(b, &noInit, indent+1); err != nil {
			return err
		}
		fmt.Fprintf(b, "%s}\n", pad)
		return nil
	}
	if s.Tag != nil {
		tag, err := e.emitExpr(s.Tag)
		if err != nil {
			return err
		}
		fmt.Fprintf(b, "%sswitch (%s) {\n", pad, tag)
		for _, item := range s.Body.List {
			cc := item.(*ast.CaseClause)
			if len(cc.List) == 0 {
				fmt.Fprintf(b, "%sdefault:\n", pad)
			} else {
				for _, expr := range cc.List {
					ev, err := e.emitExpr(expr)
					if err != nil {
						return err
					}
					fmt.Fprintf(b, "%scase %s:\n", pad, ev)
				}
			}
			if err := e.emitBlockStmts(b, cc.Body, indent+1); err != nil {
				return err
			}
			fmt.Fprintf(b, "%s    break;\n", pad)
		}
		fmt.Fprintf(b, "%s}\n", pad)
		return nil
	}
	first := true
	for _, item := range s.Body.List {
		cc := item.(*ast.CaseClause)
		if len(cc.List) == 0 {
			if first {
				fmt.Fprintf(b, "%s{\n", pad)
			} else {
				fmt.Fprintf(b, " else {\n")
			}
		} else {
			parts := make([]string, 0, len(cc.List))
			for _, expr := range cc.List {
				ev, err := e.emitExpr(expr)
				if err != nil {
					return err
				}
				parts = append(parts, "("+ev+")")
			}
			cond := strings.Join(parts, " || ")
			if first {
				fmt.Fprintf(b, "%sif (%s) {\n", pad, cond)
			} else {
				fmt.Fprintf(b, " else if (%s) {\n", cond)
			}
		}
		first = false
		if err := e.emitBlockStmts(b, cc.Body, indent+1); err != nil {
			return err
		}
		fmt.Fprintf(b, "%s}", pad)
	}
	if !first {
		b.WriteByte('\n')
	}
	return nil
}

func (e *mslEmitter) emitAssignStmt(b *strings.Builder, s *ast.AssignStmt, pad string) error {
	if len(s.Lhs) != len(s.Rhs) {
		return fmt.Errorf("targets: mismatched assignment arity %d = %d", len(s.Lhs), len(s.Rhs))
	}
	for i := range s.Lhs {
		rhs, err := e.emitExpr(s.Rhs[i])
		if err != nil {
			return err
		}
		if id, ok := s.Lhs[i].(*ast.Ident); ok && id.Name == "_" {
			fmt.Fprintf(b, "%s(void)(%s);\n", pad, rhs)
			continue
		}
		if s.Tok == token.DEFINE {
			id, ok := s.Lhs[i].(*ast.Ident)
			if !ok {
				return fmt.Errorf("targets: unsupported define target %T", s.Lhs[i])
			}
			if e.ir.TypesInfo != nil && e.ir.TypesInfo.Defs[id] != nil {
				mslT, err := mslType(e.ir.TypesInfo.Defs[id].Type())
				if err != nil {
					return err
				}
				fmt.Fprintf(b, "%s%s %s = %s;\n", pad, mslT, id.Name, rhs)
				continue
			}
		}
		lhs, err := e.emitExpr(s.Lhs[i])
		if err != nil {
			return err
		}
		op := s.Tok.String()
		if s.Tok == token.DEFINE {
			op = "="
		}
		fmt.Fprintf(b, "%s%s %s %s;\n", pad, lhs, op, rhs)
	}
	return nil
}

func (e *mslEmitter) emitSimpleStmtInline(stmt ast.Stmt) (string, error) {
	switch s := stmt.(type) {
	case *ast.AssignStmt:
		if len(s.Lhs) != 1 || len(s.Rhs) != 1 {
			return "", errors.New("targets: multi-value for-header assignment is not supported")
		}
		rhs, err := e.emitExpr(s.Rhs[0])
		if err != nil {
			return "", err
		}
		if s.Tok == token.DEFINE {
			if id, ok := s.Lhs[0].(*ast.Ident); ok && e.ir.TypesInfo != nil && e.ir.TypesInfo.Defs[id] != nil {
				mslT, err := mslType(e.ir.TypesInfo.Defs[id].Type())
				if err != nil {
					return "", err
				}
				return fmt.Sprintf("%s %s = %s", mslT, id.Name, rhs), nil
			}
		}
		lhs, err := e.emitExpr(s.Lhs[0])
		if err != nil {
			return "", err
		}
		op := s.Tok.String()
		if s.Tok == token.DEFINE {
			op = "="
		}
		return fmt.Sprintf("%s %s %s", lhs, op, rhs), nil
	case *ast.IncDecStmt:
		x, err := e.emitExpr(s.X)
		if err != nil {
			return "", err
		}
		return x + s.Tok.String(), nil
	case *ast.ExprStmt:
		return e.emitExpr(s.X)
	default:
		return "", fmt.Errorf("targets: unsupported inline stmt %T", stmt)
	}
}

func (e *mslEmitter) emitExpr(expr ast.Expr) (string, error) {
	switch x := expr.(type) {
	case *ast.Ident:
		switch x.Name {
		case "ThreadIdx":
			return "_tid", nil
		case "BlockIdx":
			return "_bid", nil
		case "BlockDim":
			return "_bdim", nil
		case "GridDim":
			return "_gdim", nil
		default:
			return x.Name, nil
		}
	case *ast.BasicLit:
		switch x.Kind {
		case token.FLOAT:
			if strings.HasSuffix(x.Value, "f") || strings.HasSuffix(x.Value, "F") {
				return x.Value, nil
			}
			return x.Value + "f", nil
		case token.INT:
			return x.Value, nil
		default:
			return x.Value, nil
		}
	case *ast.ParenExpr:
		inner, err := e.emitExpr(x.X)
		if err != nil {
			return "", err
		}
		return "(" + inner + ")", nil
	case *ast.UnaryExpr:
		operand, err := e.emitExpr(x.X)
		if err != nil {
			return "", err
		}
		op := x.Op.String()
		if x.Op == token.XOR {
			op = "~"
		}
		return op + operand, nil
	case *ast.StarExpr:
		operand, err := e.emitExpr(x.X)
		if err != nil {
			return "", err
		}
		return "(*" + operand + ")", nil
	case *ast.BinaryExpr:
		lhs, err := e.emitExpr(x.X)
		if err != nil {
			return "", err
		}
		rhs, err := e.emitExpr(x.Y)
		if err != nil {
			return "", err
		}
		return fmt.Sprintf("%s %s %s", lhs, x.Op.String(), rhs), nil
	case *ast.IndexExpr:
		base, err := e.emitExpr(x.X)
		if err != nil {
			return "", err
		}
		idx, err := e.emitExpr(x.Index)
		if err != nil {
			return "", err
		}
		return fmt.Sprintf("%s[%s]", base, idx), nil
	case *ast.SelectorExpr:
		if e.isGridCtxExpr(x.X) {
			switch x.Sel.Name {
			case "ThreadIdx":
				return "_tid", nil
			case "BlockIdx":
				return "_bid", nil
			case "BlockDim":
				return "_bdim", nil
			case "GridDim":
				return "_gdim", nil
			}
		}
		base, err := e.emitExpr(x.X)
		if err != nil {
			return "", err
		}
		field := x.Sel.Name
		switch field {
		case "X":
			field = "x"
		case "Y":
			field = "y"
		case "Z":
			field = "z"
		}
		return base + "." + field, nil
	case *ast.CompositeLit:
		if len(x.Elts) == 0 {
			return "float4(0.0f)", nil
		}
		elts := make([]string, 0, len(x.Elts))
		for _, elt := range x.Elts {
			ev, err := e.emitExpr(elt)
			if err != nil {
				return "", err
			}
			elts = append(elts, ev)
		}
		return fmt.Sprintf("float4(%s)", strings.Join(elts, ", ")), nil
	case *ast.CallExpr:
		return e.emitCallExpr(x)
	default:
		return "", fmt.Errorf("targets: unsupported expression %T", expr)
	}
}

func (e *mslEmitter) emitCallExpr(call *ast.CallExpr) (string, error) {
	if e.ir.TypesInfo != nil {
		if tv, ok := e.ir.TypesInfo.Types[call.Fun]; ok && tv.IsType() {
			if len(call.Args) != 1 {
				return "", fmt.Errorf("targets: type conversion expects 1 argument, got %d", len(call.Args))
			}
			mslT, err := mslType(tv.Type)
			if err != nil {
				return "", err
			}
			arg, err := e.emitExpr(call.Args[0])
			if err != nil {
				return "", err
			}
			return fmt.Sprintf("%s(%s)", mslT, arg), nil
		}
	}

	args := make([]string, 0, len(call.Args))
	for _, a := range call.Args {
		ae, err := e.emitExpr(a)
		if err != nil {
			return "", err
		}
		args = append(args, ae)
	}

	switch fun := call.Fun.(type) {
	case *ast.Ident:
		switch fun.Name {
		case "Gid":
			return "_gid.x", nil
		case "Tid":
			return "_tid.x", nil
		case "Bid":
			return "_bid.x", nil
		case "Load4":
			if len(args) != 2 {
				return "", fmt.Errorf("targets: Load4 expects 2 args, got %d", len(args))
			}
			return fmt.Sprintf("((device const float4*)(%s))[%s]", args[0], args[1]), nil
		case "Store4":
			if len(args) != 3 {
				return "", fmt.Errorf("targets: Store4 expects 3 args, got %d", len(args))
			}
			return fmt.Sprintf("((device float4*)(%s))[%s] = %s", args[0], args[1], args[2]), nil
		case "Exp32":
			return fmt.Sprintf("exp(%s)", strings.Join(args, ", ")), nil
		case "Sqrt32":
			return fmt.Sprintf("sqrt(%s)", strings.Join(args, ", ")), nil
		case "Rsqrt32":
			return fmt.Sprintf("rsqrt(%s)", strings.Join(args, ", ")), nil
		case "Fma32":
			return fmt.Sprintf("fma(%s)", strings.Join(args, ", ")), nil
		case "Abs32":
			return fmt.Sprintf("abs(%s)", strings.Join(args, ", ")), nil
		case "Min32", "min":
			return fmt.Sprintf("min(%s)", strings.Join(args, ", ")), nil
		case "Max32", "max":
			return fmt.Sprintf("max(%s)", strings.Join(args, ", ")), nil
		case "Clamp32":
			return fmt.Sprintf("clamp(%s)", strings.Join(args, ", ")), nil
		default:
			return fmt.Sprintf("%s(%s)", fun.Name, strings.Join(args, ", ")), nil
		}
	case *ast.SelectorExpr:
		if e.isGridCtxExpr(fun.X) {
			switch fun.Sel.Name {
			case "Gid", "GlobalX":
				return "_gid.x", nil
			case "GlobalY":
				return "_gid.y", nil
			case "GlobalZ":
				return "_gid.z", nil
			case "Tid":
				return "_tid.x", nil
			case "Bid":
				return "_bid.x", nil
			}
		}
		return "", fmt.Errorf("targets: unsupported method call %s", fun.Sel.Name)
	default:
		return "", fmt.Errorf("targets: unsupported call target %T", call.Fun)
	}
}

func (e *mslEmitter) isGridCtxExpr(expr ast.Expr) bool {
	t := e.typeOfExpr(expr)
	return isNamedGridCtx(t)
}

func (e *mslEmitter) typeOfExpr(expr ast.Expr) types.Type {
	if e.ir.TypesInfo == nil || expr == nil {
		return nil
	}
	return e.ir.TypesInfo.TypeOf(expr)
}

func (e *mslEmitter) typeOfIdent(id *ast.Ident) types.Type {
	if e.ir.TypesInfo == nil || id == nil {
		return nil
	}
	if obj := e.ir.TypesInfo.Defs[id]; obj != nil {
		return obj.Type()
	}
	if obj := e.ir.TypesInfo.Uses[id]; obj != nil {
		return obj.Type()
	}
	return nil
}

func isNamedGridCtx(t types.Type) bool {
	if t == nil {
		return false
	}
	n, ok := t.(*types.Named)
	return ok && n.Obj() != nil && n.Obj().Name() == "GridCtx"
}

func mslHelperParamType(t types.Type) (string, error) {
	switch u := t.Underlying().(type) {
	case *types.Slice:
		elem, err := mslType(u.Elem())
		if err != nil {
			return "", err
		}
		return "device " + elem + "*", nil
	case *types.Pointer:
		elem, err := mslType(u.Elem())
		if err != nil {
			return "", err
		}
		return "device " + elem + "*", nil
	default:
		return mslType(t)
	}
}

func mslType(t types.Type) (string, error) {
	if t == nil {
		return "float", nil
	}
	switch u := t.Underlying().(type) {
	case *types.Basic:
		switch u.Kind() {
		case types.Bool, types.UntypedBool:
			return "bool", nil
		case types.Int, types.Int32, types.UntypedInt:
			return "int", nil
		case types.Uint, types.Uint32:
			return "uint", nil
		case types.Int64:
			return "long", nil
		case types.Uint64:
			return "ulong", nil
		case types.Float32, types.Float64, types.UntypedFloat:
			return "float", nil
		default:
			return "", fmt.Errorf("targets: unsupported basic type %s", t.String())
		}
	case *types.Array:
		if u.Len() == 4 {
			if b, ok := u.Elem().Underlying().(*types.Basic); ok && b.Kind() == types.Float32 {
				return "float4", nil
			}
		}
		return "", fmt.Errorf("targets: unsupported array type %s", t.String())
	case *types.Slice:
		elem, err := mslType(u.Elem())
		if err != nil {
			return "", err
		}
		return "device " + elem + "*", nil
	case *types.Pointer:
		elem, err := mslType(u.Elem())
		if err != nil {
			return "", err
		}
		return "device " + elem + "*", nil
	default:
		return "", fmt.Errorf("targets: unsupported type %s", t.String())
	}
}

func mslTypeName(name string) (string, error) {
	switch name {
	case "bool":
		return "bool", nil
	case "int", "int32":
		return "int", nil
	case "uint", "uint32":
		return "uint", nil
	case "int64":
		return "long", nil
	case "uint64":
		return "ulong", nil
	case "float32", "float64":
		return "float", nil
	case "[4]float32":
		return "float4", nil
	default:
		return "", fmt.Errorf("targets: unsupported scalar/vector type %q", name)
	}
}

func mslElemTypeName(name string) (string, error) {
	return mslTypeName(name)
}

func zeroMSLValue(t types.Type) string {
	if t == nil {
		return "0.0f"
	}
	switch u := t.Underlying().(type) {
	case *types.Basic:
		switch u.Kind() {
		case types.Bool, types.UntypedBool:
			return "false"
		case types.Uint, types.Uint32:
			return "0u"
		case types.Uint64:
			return "0ul"
		case types.Int, types.Int32, types.UntypedInt:
			return "0"
		case types.Int64:
			return "0l"
		default:
			return "0.0f"
		}
	case *types.Array:
		return "float4(0.0f)"
	default:
		return "0"
	}
}
