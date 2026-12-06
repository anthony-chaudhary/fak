package gokernel

import (
	"errors"
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"go/types"
	"strings"
)

type ParamKind uint8

const (
	ParamScalar ParamKind = iota
	ParamPointer
	ParamSlice
	ParamVector
	ParamGridCtx
)

func (k ParamKind) String() string {
	switch k {
	case ParamScalar:
		return "scalar"
	case ParamPointer:
		return "pointer"
	case ParamSlice:
		return "slice"
	case ParamVector:
		return "vector"
	case ParamGridCtx:
		return "gridctx"
	default:
		return "unknown"
	}
}

type KernelParam struct {
	Name     string
	TypeName string
	ElemType string
	Kind     ParamKind
	Size     uint32
	Align    uint32
	Type     types.Type
}

type KernelIR struct {
	Name        string
	PackageName string
	Params      []KernelParam
	FuncDecl    *ast.FuncDecl
	File        *ast.File
	FileSet     *token.FileSet
	TypesInfo   *types.Info
	Signature   *types.Signature
	Helpers     map[string]*ast.FuncDecl
	UsesGrid    bool
	UsesVector4 bool
}

const kernelPreludeBody = `
type Dim3 struct {
	X uint32
	Y uint32
	Z uint32
}

type GridCtx struct {
	ThreadIdx Dim3
	BlockIdx  Dim3
	BlockDim  Dim3
	GridDim   Dim3
}

func (c GridCtx) Gid() uint32     { return c.BlockIdx.X*c.BlockDim.X + c.ThreadIdx.X }
func (c GridCtx) Tid() uint32     { return c.ThreadIdx.X }
func (c GridCtx) Bid() uint32     { return c.BlockIdx.X }
func (c GridCtx) GlobalX() uint32 { return c.BlockIdx.X*c.BlockDim.X + c.ThreadIdx.X }
func (c GridCtx) GlobalY() uint32 { return c.BlockIdx.Y*c.BlockDim.Y + c.ThreadIdx.Y }
func (c GridCtx) GlobalZ() uint32 { return c.BlockIdx.Z*c.BlockDim.Z + c.ThreadIdx.Z }

var (
	ThreadIdx Dim3
	BlockIdx  Dim3
	BlockDim  Dim3
	GridDim   Dim3
)

func Gid() uint32                         { return 0 }
func Tid() uint32                         { return 0 }
func Bid() uint32                         { return 0 }
func Load4(s []float32, idx uint32) [4]float32 { return [4]float32{} }
func Store4(s []float32, idx uint32, v [4]float32) {}
func Exp32(x float32) float32             { return x }
func Sqrt32(x float32) float32            { return x }
func Rsqrt32(x float32) float32           { return x }
func Fma32(a, b, c float32) float32       { return a*b + c }
func Abs32(x float32) float32             { return x }
func Min32(a, b float32) float32          { return a }
func Max32(a, b float32) float32          { return a }
func Clamp32(x, lo, hi float32) float32   { return x }
`

var allowedPreludeFuncs = map[string]bool{
	"Gid":     true,
	"Tid":     true,
	"Bid":     true,
	"Load4":   true,
	"Store4":  true,
	"Exp32":   true,
	"Sqrt32":  true,
	"Rsqrt32": true,
	"Fma32":   true,
	"Abs32":   true,
	"Min32":   true,
	"Max32":   true,
	"Clamp32": true,
}

var readonlyGridVars = map[string]bool{
	"ThreadIdx": true,
	"BlockIdx":  true,
	"BlockDim":  true,
	"GridDim":   true,
}

var allowedGoBuiltins = map[string]bool{
	"len": true,
	"min": true,
	"max": true,
}

var disallowedGoBuiltins = map[string]string{
	"make":    "dynamic allocation builtin \"make\" is not allowed in GPU kernels",
	"new":     "dynamic allocation builtin \"new\" is not allowed in GPU kernels",
	"append":  "dynamic allocation builtin \"append\" is not allowed in GPU kernels",
	"copy":    "builtin \"copy\" is not allowed in GPU kernels",
	"delete":  "builtin \"delete\" is not allowed in GPU kernels",
	"close":   "channel builtin \"close\" is not allowed in GPU kernels",
	"panic":   "builtin \"panic\" is not allowed in GPU kernels",
	"recover": "builtin \"recover\" is not allowed in GPU kernels",
	"print":   "builtin \"print\" is not allowed in GPU kernels",
	"println": "builtin \"println\" is not allowed in GPU kernels",
	"complex": "complex arithmetic builtin \"complex\" is not allowed in GPU kernels",
	"real":    "complex arithmetic builtin \"real\" is not allowed in GPU kernels",
	"imag":    "complex arithmetic builtin \"imag\" is not allowed in GPU kernels",
	"clear":   "builtin \"clear\" is not allowed in GPU kernels",
}

func ParseAndValidate(src string) (*KernelIR, error) {
	if strings.TrimSpace(src) == "" {
		return nil, errors.New("gokernel: empty kernel source")
	}

	fset := token.NewFileSet()
	userFile, err := parser.ParseFile(fset, "kernel.go", src, 0)
	if err != nil {
		return nil, fmt.Errorf("gokernel: parse error: %w", err)
	}
	if len(userFile.Imports) > 0 {
		return nil, fmt.Errorf("gokernel: imports are not allowed in GPU kernel subset (found %s)", userFile.Imports[0].Path.Value)
	}

	preludeSrc := "package " + userFile.Name.Name + "\n" + kernelPreludeBody
	preludeFile, err := parser.ParseFile(fset, "prelude.go", preludeSrc, 0)
	if err != nil {
		return nil, fmt.Errorf("gokernel: internal prelude parse error: %w", err)
	}

	info := &types.Info{
		Types:      make(map[ast.Expr]types.TypeAndValue),
		Defs:       make(map[*ast.Ident]types.Object),
		Uses:       make(map[*ast.Ident]types.Object),
		Selections: make(map[*ast.SelectorExpr]*types.Selection),
	}
	conf := types.Config{}
	if _, err := conf.Check(userFile.Name.Name, fset, []*ast.File{preludeFile, userFile}, info); err != nil {
		return nil, fmt.Errorf("gokernel: typecheck error: %w", err)
	}

	var funcs []*ast.FuncDecl
	for _, decl := range userFile.Decls {
		switch d := decl.(type) {
		case *ast.GenDecl:
			switch d.Tok {
			case token.VAR:
				return nil, fmt.Errorf("gokernel: %s: package-level var declarations are not allowed in GPU kernels", posStr(fset, d.Pos()))
			case token.TYPE:
				return nil, fmt.Errorf("gokernel: %s: custom type declarations are not allowed in GPU kernels", posStr(fset, d.Pos()))
			case token.IMPORT:
				return nil, fmt.Errorf("gokernel: %s: imports are not allowed in GPU kernels", posStr(fset, d.Pos()))
			case token.CONST:
				for _, spec := range d.Specs {
					vs := spec.(*ast.ValueSpec)
					for _, name := range vs.Names {
						if obj := info.Defs[name]; obj != nil {
							if err := validateLocalType(obj.Type(), fset, name.Pos()); err != nil {
								return nil, err
							}
						}
					}
				}
			}
		case *ast.FuncDecl:
			if d.Recv != nil {
				return nil, fmt.Errorf("gokernel: %s: methods are not allowed in GPU kernels (%s)", posStr(fset, d.Pos()), d.Name.Name)
			}
			if d.Name.Name == "init" {
				return nil, fmt.Errorf("gokernel: %s: init functions are not allowed in GPU kernels", posStr(fset, d.Pos()))
			}
			if d.Type.TypeParams != nil && len(d.Type.TypeParams.List) > 0 {
				return nil, fmt.Errorf("gokernel: %s: generic functions are not allowed in GPU kernels (%s)", posStr(fset, d.Pos()), d.Name.Name)
			}
			if d.Body == nil {
				return nil, fmt.Errorf("gokernel: %s: bodyless function declaration %s is not allowed", posStr(fset, d.Pos()), d.Name.Name)
			}
			funcs = append(funcs, d)
		}
	}

	if len(funcs) == 0 {
		return nil, errors.New("gokernel: no kernel function found")
	}

	var entry *ast.FuncDecl
	helpers := make(map[string]*ast.FuncDecl)
	if len(funcs) == 1 {
		entry = funcs[0]
	} else {
		for _, fn := range funcs {
			if ast.IsExported(fn.Name.Name) {
				if entry != nil {
					return nil, fmt.Errorf("gokernel: multiple exported kernel entry functions (%s, %s)", entry.Name.Name, fn.Name.Name)
				}
				entry = fn
			} else {
				helpers[fn.Name.Name] = fn
			}
		}
		if entry == nil {
			return nil, errors.New("gokernel: multiple functions found with no exported kernel entry function")
		}
	}

	entryObj, ok := info.Defs[entry.Name].(*types.Func)
	if !ok {
		return nil, fmt.Errorf("gokernel: failed to resolve signature for %s", entry.Name.Name)
	}
	sig, ok := entryObj.Type().(*types.Signature)
	if !ok {
		return nil, fmt.Errorf("gokernel: %s is not a function signature", entry.Name.Name)
	}
	if sig.Results().Len() > 0 {
		return nil, fmt.Errorf("gokernel: %s: kernel entry function %s must not return values", posStr(fset, entry.Pos()), entry.Name.Name)
	}

	params, usesGrid, usesVec4, err := extractKernelParams(sig, fset, entry.Pos())
	if err != nil {
		return nil, err
	}

	for _, h := range helpers {
		hObj, ok := info.Defs[h.Name].(*types.Func)
		if !ok {
			return nil, fmt.Errorf("gokernel: failed to resolve helper %s", h.Name.Name)
		}
		hSig := hObj.Type().(*types.Signature)
		if hSig.Results().Len() > 1 {
			return nil, fmt.Errorf("gokernel: %s: helper function %s may return at most 1 value", posStr(fset, h.Pos()), h.Name.Name)
		}
		if hSig.Results().Len() == 1 {
			if err := validateHelperValueType(hSig.Results().At(0).Type(), fset, h.Pos()); err != nil {
				return nil, err
			}
		}
		for i := 0; i < hSig.Params().Len(); i++ {
			if _, err := classifyParamType(hSig.Params().At(i).Name(), hSig.Params().At(i).Type(), fset, h.Pos()); err != nil {
				return nil, err
			}
		}
	}

	v := &validator{
		fset:        fset,
		info:        info,
		userFuncs:   make(map[string]*ast.FuncDecl, len(funcs)),
		callGraph:   make(map[string][]string, len(funcs)),
		usesGrid:    usesGrid,
		usesVector4: usesVec4,
	}
	for _, fn := range funcs {
		v.userFuncs[fn.Name.Name] = fn
	}
	for _, fn := range funcs {
		if err := v.validateFuncBody(fn); err != nil {
			return nil, err
		}
	}
	if err := v.checkRecursion(); err != nil {
		return nil, err
	}

	return &KernelIR{
		Name:        entry.Name.Name,
		PackageName: userFile.Name.Name,
		Params:      params,
		FuncDecl:    entry,
		File:        userFile,
		FileSet:     fset,
		TypesInfo:   info,
		Signature:   sig,
		Helpers:     helpers,
		UsesGrid:    v.usesGrid,
		UsesVector4: v.usesVector4,
	}, nil
}

func extractKernelParams(sig *types.Signature, fset *token.FileSet, pos token.Pos) ([]KernelParam, bool, bool, error) {
	n := sig.Params().Len()
	params := make([]KernelParam, 0, n)
	var usesGrid, usesVec4 bool
	for i := 0; i < n; i++ {
		p := sig.Params().At(i)
		kp, err := classifyParamType(p.Name(), p.Type(), fset, pos)
		if err != nil {
			return nil, false, false, err
		}
		if kp.Kind == ParamGridCtx {
			usesGrid = true
		}
		if kp.Kind == ParamVector || kp.ElemType == "[4]float32" {
			usesVec4 = true
		}
		params = append(params, kp)
	}
	return params, usesGrid, usesVec4, nil
}

func classifyParamType(name string, t types.Type, fset *token.FileSet, pos token.Pos) (KernelParam, error) {
	if isNamedType(t, "GridCtx") {
		return KernelParam{
			Name:     name,
			TypeName: "GridCtx",
			Kind:     ParamGridCtx,
			Type:     t,
		}, nil
	}

	switch u := t.Underlying().(type) {
	case *types.Basic:
		size, align, ok := scalarABI(u.Kind())
		if !ok {
			return KernelParam{}, fmt.Errorf("gokernel: %s: unsupported scalar parameter %q of type %s (use fixed-width float32/float64/int32/uint32/int64/uint64/bool)", posStr(fset, pos), name, t.String())
		}
		return KernelParam{
			Name:     name,
			TypeName: t.String(),
			Kind:     ParamScalar,
			Size:     size,
			Align:    align,
			Type:     t,
		}, nil

	case *types.Array:
		if isFloat32Vec4(u) {
			return KernelParam{
				Name:     name,
				TypeName: "[4]float32",
				ElemType: "float32",
				Kind:     ParamVector,
				Size:     16,
				Align:    16,
				Type:     t,
			}, nil
		}
		return KernelParam{}, fmt.Errorf("gokernel: %s: unsupported array parameter %q of type %s (only [4]float32 is allowed)", posStr(fset, pos), name, t.String())

	case *types.Pointer:
		elem := u.Elem()
		if _, nested := elem.Underlying().(*types.Pointer); nested {
			return KernelParam{}, fmt.Errorf("gokernel: %s: nested pointer parameter %q (%s) is not allowed in GPU kernels", posStr(fset, pos), name, t.String())
		}
		if !isAllowedBufferElem(elem) {
			return KernelParam{}, fmt.Errorf("gokernel: %s: unsupported pointer element type for parameter %q (%s)", posStr(fset, pos), name, t.String())
		}
		return KernelParam{
			Name:     name,
			TypeName: t.String(),
			ElemType: elem.String(),
			Kind:     ParamPointer,
			Size:     8,
			Align:    8,
			Type:     t,
		}, nil

	case *types.Slice:
		elem := u.Elem()
		if _, nested := elem.Underlying().(*types.Slice); nested {
			return KernelParam{}, fmt.Errorf("gokernel: %s: nested slice parameter %q (%s) is not allowed in GPU kernels", posStr(fset, pos), name, t.String())
		}
		if !isAllowedBufferElem(elem) {
			return KernelParam{}, fmt.Errorf("gokernel: %s: unsupported slice element type for parameter %q (%s)", posStr(fset, pos), name, t.String())
		}
		return KernelParam{
			Name:     name,
			TypeName: t.String(),
			ElemType: elem.String(),
			Kind:     ParamSlice,
			Size:     8,
			Align:    8,
			Type:     t,
		}, nil

	case *types.Map:
		return KernelParam{}, fmt.Errorf("gokernel: %s: maps are not allowed in GPU kernels (parameter %q)", posStr(fset, pos), name)
	case *types.Chan:
		return KernelParam{}, fmt.Errorf("gokernel: %s: channels are not allowed in GPU kernels (parameter %q)", posStr(fset, pos), name)
	case *types.Interface:
		return KernelParam{}, fmt.Errorf("gokernel: %s: interfaces are not allowed in GPU kernels (parameter %q)", posStr(fset, pos), name)
	default:
		return KernelParam{}, fmt.Errorf("gokernel: %s: unsupported parameter %q of type %s", posStr(fset, pos), name, t.String())
	}
}

func validateHelperValueType(t types.Type, fset *token.FileSet, pos token.Pos) error {
	switch u := t.Underlying().(type) {
	case *types.Basic:
		if _, _, ok := scalarABI(u.Kind()); ok {
			return nil
		}
	case *types.Array:
		if isFloat32Vec4(u) {
			return nil
		}
	}
	return fmt.Errorf("gokernel: %s: unsupported helper return type %s", posStr(fset, pos), t.String())
}

func validateLocalType(t types.Type, fset *token.FileSet, pos token.Pos) error {
	if t == nil {
		return nil
	}
	if isNamedType(t, "Dim3") || isNamedType(t, "GridCtx") {
		return nil
	}
	switch u := t.Underlying().(type) {
	case *types.Basic:
		switch u.Kind() {
		case types.Bool, types.Int, types.Int32, types.Int64,
			types.Uint, types.Uint32, types.Uint64,
			types.Float32, types.Float64,
			types.UntypedBool, types.UntypedInt, types.UntypedFloat:
			return nil
		default:
			return fmt.Errorf("gokernel: %s: unsupported type %s in GPU kernel", posStr(fset, pos), t.String())
		}
	case *types.Array:
		if isFloat32Vec4(u) {
			return nil
		}
		return fmt.Errorf("gokernel: %s: unsupported array type %s (only [4]float32 is allowed)", posStr(fset, pos), t.String())
	case *types.Pointer:
		if isAllowedBufferElem(u.Elem()) {
			return nil
		}
		return fmt.Errorf("gokernel: %s: unsupported pointer type %s", posStr(fset, pos), t.String())
	case *types.Slice:
		if isAllowedBufferElem(u.Elem()) {
			return nil
		}
		return fmt.Errorf("gokernel: %s: unsupported slice type %s", posStr(fset, pos), t.String())
	case *types.Map:
		return fmt.Errorf("gokernel: %s: maps are not allowed in GPU kernels", posStr(fset, pos))
	case *types.Chan:
		return fmt.Errorf("gokernel: %s: channels are not allowed in GPU kernels", posStr(fset, pos))
	case *types.Interface:
		return fmt.Errorf("gokernel: %s: interfaces are not allowed in GPU kernels", posStr(fset, pos))
	case *types.Signature:
		return fmt.Errorf("gokernel: %s: function values/closures are not allowed in GPU kernels", posStr(fset, pos))
	case *types.Tuple:
		for i := 0; i < u.Len(); i++ {
			if err := validateLocalType(u.At(i).Type(), fset, pos); err != nil {
				return err
			}
		}
		return nil
	default:
		return fmt.Errorf("gokernel: %s: unsupported type %s in GPU kernel", posStr(fset, pos), t.String())
	}
}

func scalarABI(k types.BasicKind) (size, align uint32, ok bool) {
	switch k {
	case types.Bool:
		return 1, 1, true
	case types.Float32, types.Int32, types.Uint32:
		return 4, 4, true
	case types.Float64, types.Int64, types.Uint64:
		return 8, 8, true
	default:
		return 0, 0, false
	}
}

func isFloat32Vec4(a *types.Array) bool {
	if a.Len() != 4 {
		return false
	}
	b, ok := a.Elem().Underlying().(*types.Basic)
	return ok && b.Kind() == types.Float32
}

func isAllowedBufferElem(t types.Type) bool {
	switch u := t.Underlying().(type) {
	case *types.Basic:
		switch u.Kind() {
		case types.Float32, types.Float64, types.Int32, types.Uint32, types.Int64, types.Uint64:
			return true
		}
	case *types.Array:
		return isFloat32Vec4(u)
	}
	return false
}

func isNamedType(t types.Type, name string) bool {
	n, ok := t.(*types.Named)
	return ok && n.Obj() != nil && n.Obj().Name() == name
}

type validator struct {
	fset        *token.FileSet
	info        *types.Info
	userFuncs   map[string]*ast.FuncDecl
	callGraph   map[string][]string
	usesGrid    bool
	usesVector4 bool
}

func (v *validator) validateFuncBody(fn *ast.FuncDecl) error {
	var firstErr error
	caller := fn.Name.Name

	ast.Inspect(fn.Body, func(n ast.Node) bool {
		if firstErr != nil || n == nil {
			return false
		}

		switch x := n.(type) {
		case *ast.GoStmt:
			firstErr = fmt.Errorf("gokernel: %s: goroutines (go statements) are not allowed in GPU kernels", posStr(v.fset, x.Pos()))
			return false
		case *ast.DeferStmt:
			firstErr = fmt.Errorf("gokernel: %s: defer statements are not allowed in GPU kernels", posStr(v.fset, x.Pos()))
			return false
		case *ast.SendStmt:
			firstErr = fmt.Errorf("gokernel: %s: channel send is not allowed in GPU kernels", posStr(v.fset, x.Pos()))
			return false
		case *ast.SelectStmt:
			firstErr = fmt.Errorf("gokernel: %s: select statements are not allowed in GPU kernels", posStr(v.fset, x.Pos()))
			return false
		case *ast.TypeSwitchStmt:
			firstErr = fmt.Errorf("gokernel: %s: type switches are not allowed in GPU kernels", posStr(v.fset, x.Pos()))
			return false
		case *ast.RangeStmt:
			rt := v.info.TypeOf(x.X)
			if rt == nil {
				return true
			}
			switch u := rt.Underlying().(type) {
			case *types.Map:
				firstErr = fmt.Errorf("gokernel: %s: ranging over maps is not allowed in GPU kernels", posStr(v.fset, x.Pos()))
				return false
			case *types.Chan:
				firstErr = fmt.Errorf("gokernel: %s: ranging over channels is not allowed in GPU kernels", posStr(v.fset, x.Pos()))
				return false
			case *types.Basic:
				if u.Info()&types.IsInteger == 0 {
					firstErr = fmt.Errorf("gokernel: %s: ranging over %s is not allowed in GPU kernels", posStr(v.fset, x.Pos()), rt.String())
					return false
				}
			case *types.Slice:
				if !isAllowedBufferElem(u.Elem()) {
					firstErr = fmt.Errorf("gokernel: %s: ranging over %s is not allowed in GPU kernels", posStr(v.fset, x.Pos()), rt.String())
					return false
				}
			case *types.Array:
				if !isFloat32Vec4(u) {
					firstErr = fmt.Errorf("gokernel: %s: ranging over %s is not allowed in GPU kernels", posStr(v.fset, x.Pos()), rt.String())
					return false
				}
			default:
				firstErr = fmt.Errorf("gokernel: %s: ranging over %s is not allowed in GPU kernels", posStr(v.fset, x.Pos()), rt.String())
				return false
			}
		case *ast.FuncLit:
			firstErr = fmt.Errorf("gokernel: %s: closures / function literals are not allowed in GPU kernels", posStr(v.fset, x.Pos()))
			return false
		case *ast.MapType:
			firstErr = fmt.Errorf("gokernel: %s: maps are not allowed in GPU kernels", posStr(v.fset, x.Pos()))
			return false
		case *ast.ChanType:
			firstErr = fmt.Errorf("gokernel: %s: channels are not allowed in GPU kernels", posStr(v.fset, x.Pos()))
			return false
		case *ast.InterfaceType:
			firstErr = fmt.Errorf("gokernel: %s: interfaces are not allowed in GPU kernels", posStr(v.fset, x.Pos()))
			return false
		case *ast.TypeAssertExpr:
			firstErr = fmt.Errorf("gokernel: %s: type assertions are not allowed in GPU kernels", posStr(v.fset, x.Pos()))
			return false
		case *ast.UnaryExpr:
			if x.Op == token.ARROW {
				firstErr = fmt.Errorf("gokernel: %s: channel receive is not allowed in GPU kernels", posStr(v.fset, x.Pos()))
				return false
			}
			if x.Op == token.AND {
				firstErr = fmt.Errorf("gokernel: %s: taking address (&) is not allowed in GPU kernels", posStr(v.fset, x.Pos()))
				return false
			}
		case *ast.CompositeLit:
			ct := v.info.TypeOf(x)
			if ct == nil {
				return true
			}
			if arr, ok := ct.Underlying().(*types.Array); ok && isFloat32Vec4(arr) {
				v.usesVector4 = true
				return true
			}
			firstErr = fmt.Errorf("gokernel: %s: dynamic composite literal %s is not allowed in GPU kernels (only [4]float32{} is allowed)", posStr(v.fset, x.Pos()), ct.String())
			return false
		case *ast.AssignStmt:
			for _, lhs := range x.Lhs {
				if v.isReadonlyGridTarget(lhs) {
					firstErr = fmt.Errorf("gokernel: %s: cannot assign to readonly GPU grid builtin", posStr(v.fset, lhs.Pos()))
					return false
				}
			}
		case *ast.IncDecStmt:
			if v.isReadonlyGridTarget(x.X) {
				firstErr = fmt.Errorf("gokernel: %s: cannot mutate readonly GPU grid builtin", posStr(v.fset, x.X.Pos()))
				return false
			}
		case *ast.CallExpr:
			if err := v.validateCall(caller, x); err != nil {
				firstErr = err
				return false
			}
		case *ast.ValueSpec:
			for _, id := range x.Names {
				if obj := v.info.Defs[id]; obj != nil {
					if err := validateLocalType(obj.Type(), v.fset, id.Pos()); err != nil {
						firstErr = err
						return false
					}
					if arr, ok := obj.Type().Underlying().(*types.Array); ok && isFloat32Vec4(arr) {
						v.usesVector4 = true
					}
				}
			}
		case *ast.Ident:
			if readonlyGridVars[x.Name] {
				if obj := v.info.Uses[x]; obj != nil {
					if _, isVar := obj.(*types.Var); isVar && obj.Parent() == obj.Pkg().Scope() {
						v.usesGrid = true
					}
				}
			}
			if obj := v.info.Defs[x]; obj != nil {
				if _, isVar := obj.(*types.Var); isVar {
					if err := validateLocalType(obj.Type(), v.fset, x.Pos()); err != nil {
						firstErr = err
						return false
					}
					if arr, ok := obj.Type().Underlying().(*types.Array); ok && isFloat32Vec4(arr) {
						v.usesVector4 = true
					}
				}
			}
		}

		return true
	})

	return firstErr
}

func (v *validator) validateCall(caller string, call *ast.CallExpr) error {
	if tv, ok := v.info.Types[call.Fun]; ok && tv.IsType() {
		return validateLocalType(tv.Type, v.fset, call.Pos())
	}

	switch fun := call.Fun.(type) {
	case *ast.Ident:
		obj := v.info.Uses[fun]
		if obj == nil {
			return fmt.Errorf("gokernel: %s: unresolved call target %s", posStr(v.fset, call.Pos()), fun.Name)
		}
		switch o := obj.(type) {
		case *types.Builtin:
			if msg, bad := disallowedGoBuiltins[o.Name()]; bad {
				return fmt.Errorf("gokernel: %s: %s", posStr(v.fset, call.Pos()), msg)
			}
			if !allowedGoBuiltins[o.Name()] {
				return fmt.Errorf("gokernel: %s: builtin %q is not allowed in GPU kernels", posStr(v.fset, call.Pos()), o.Name())
			}
			return nil
		case *types.Func:
			if allowedPreludeFuncs[o.Name()] {
				if o.Name() == "Gid" || o.Name() == "Tid" || o.Name() == "Bid" {
					v.usesGrid = true
				}
				if o.Name() == "Load4" || o.Name() == "Store4" {
					v.usesVector4 = true
				}
				return nil
			}
			if _, ok := v.userFuncs[o.Name()]; ok {
				v.callGraph[caller] = append(v.callGraph[caller], o.Name())
				return nil
			}
			return fmt.Errorf("gokernel: %s: call to disallowed function %q", posStr(v.fset, call.Pos()), o.Name())
		default:
			return fmt.Errorf("gokernel: %s: indirect call through %q is not allowed in GPU kernels", posStr(v.fset, call.Pos()), fun.Name)
		}

	case *ast.SelectorExpr:
		sel := v.info.Selections[fun]
		if sel != nil && isNamedType(sel.Recv(), "GridCtx") {
			v.usesGrid = true
			return nil
		}
		return fmt.Errorf("gokernel: %s: method call %s is not allowed in GPU kernels", posStr(v.fset, call.Pos()), fun.Sel.Name)

	default:
		return fmt.Errorf("gokernel: %s: indirect function calls are not allowed in GPU kernels", posStr(v.fset, call.Pos()))
	}
}

func (v *validator) isReadonlyGridTarget(expr ast.Expr) bool {
	switch e := expr.(type) {
	case *ast.Ident:
		if readonlyGridVars[e.Name] {
			if obj := v.info.Uses[e]; obj != nil && obj.Pkg() != nil && obj.Parent() == obj.Pkg().Scope() {
				return true
			}
		}
	case *ast.SelectorExpr:
		return v.isReadonlyGridTarget(e.X)
	}
	return false
}

func (v *validator) checkRecursion() error {
	const (
		unvisited = 0
		visiting  = 1
		visited   = 2
	)
	state := make(map[string]int, len(v.userFuncs))
	var stack []string

	var dfs func(name string) error
	dfs = func(name string) error {
		state[name] = visiting
		stack = append(stack, name)
		for _, callee := range v.callGraph[name] {
			if state[callee] == visiting {
				cycle := append(append([]string(nil), stack...), callee)
				return fmt.Errorf("gokernel: recursion is not allowed in GPU kernels (%s)", strings.Join(cycle, " -> "))
			}
			if state[callee] == unvisited {
				if err := dfs(callee); err != nil {
					return err
				}
			}
		}
		stack = stack[:len(stack)-1]
		state[name] = visited
		return nil
	}

	for name := range v.userFuncs {
		if state[name] == unvisited {
			if err := dfs(name); err != nil {
				return err
			}
		}
	}
	return nil
}

func posStr(fset *token.FileSet, pos token.Pos) string {
	p := fset.Position(pos)
	if p.IsValid() {
		return fmt.Sprintf("%s:%d:%d", p.Filename, p.Line, p.Column)
	}
	return "kernel.go"
}
