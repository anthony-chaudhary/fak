package opt

import (
	"bytes"
	"errors"
	"fmt"
	"go/ast"
	"go/format"
	"go/token"
	"math"
	"sort"
	"strconv"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/compute/gokernel"
)

var (
	ErrNilKernel         = errors.New("opt: nil kernel IR")
	ErrAlreadyVectorized = errors.New("opt: kernel already uses vector4 operations")
	ErrNotVectorizable   = errors.New("opt: kernel is not an eligible contiguous elementwise pattern")
	ErrInvalidConstant   = errors.New("opt: invalid constant specialization value")
)

type AlignmentGuard struct {
	Params     []string
	AlignBytes uint64
	Mask       uint64
	Expr       string
}

func (g AlignmentGuard) CheckAligned(ptrs ...uintptr) bool {
	var acc uintptr
	for _, p := range ptrs {
		acc |= p
	}
	return (uint64(acc) & g.Mask) == 0
}

type VectorizeOptions struct {
	DisableAlignmentGuard bool
	Constants             map[string]any
}

type VectorizeStats struct {
	Load4Count        int
	Store4Count       int
	FoldedConsts      int
	SpecializedParams int
}

type VectorizeResult struct {
	IR                *gokernel.KernelIR
	Source            string
	Vectorized        bool
	VectorWidth       int
	VectorizedSlices  []string
	AlignmentGuard    AlignmentGuard
	HasScalarTail     bool
	SpecializedConsts map[string]any
	Stats             VectorizeStats
}

type SpecializeResult struct {
	IR                *gokernel.KernelIR
	Source            string
	EliminatedParams  []string
	FoldedExpressions int
}

type patternKind uint8

const (
	patternGridIf patternKind = iota + 1
	patternGridEarlyReturn
	patternForLoop
)

type gridStyle uint8

const (
	gridStyleGidFunc gridStyle = iota + 1
	gridStyleCtxGid
	gridStyleGlobalVars
	gridStyleCtxFields
)

type elementwisePattern struct {
	kind          patternKind
	gridStyle     gridStyle
	ctxParamName  string
	idxVar        string
	boundExpr     ast.Expr
	body          []ast.Stmt
	targetStmtIdx int
	initStmtIdx   int
}

type sliceAccessInfo struct {
	reads         int
	writes        int
	nonUnitAccess bool
}

func SpecializeConstants(ir *gokernel.KernelIR, constants map[string]any) (*SpecializeResult, error) {
	if ir == nil || ir.FuncDecl == nil || ir.File == nil {
		return nil, ErrNilKernel
	}
	if len(constants) == 0 {
		src, err := formatFile(ir.FileSet, ir.File)
		if err != nil {
			return nil, err
		}
		parsed, err := gokernel.ParseAndValidate(src)
		if err != nil {
			return nil, err
		}
		return &SpecializeResult{IR: parsed, Source: src}, nil
	}

	paramMap := make(map[string]gokernel.KernelParam, len(ir.Params))
	for _, p := range ir.Params {
		paramMap[p.Name] = p
	}

	constExprs := make(map[string]ast.Expr)
	var eliminated []string
	for name, val := range constants {
		kp, ok := paramMap[name]
		if !ok {
			continue
		}
		if kp.Kind != gokernel.ParamScalar {
			return nil, fmt.Errorf("%w: parameter %q has kind %s (only scalar parameters can be specialized)", ErrInvalidConstant, name, kp.Kind)
		}
		expr, err := makeTypedConstExpr(kp.TypeName, val)
		if err != nil {
			return nil, fmt.Errorf("%w: parameter %q: %v", ErrInvalidConstant, name, err)
		}
		constExprs[name] = expr
		eliminated = append(eliminated, name)
	}
	sort.Strings(eliminated)

	clonedFile := cloneFile(ir.File)
	entry := findEntryFunc(clonedFile, ir.Name)
	if entry == nil {
		return nil, fmt.Errorf("opt: entry function %q not found", ir.Name)
	}

	if len(constExprs) > 0 {
		entry.Type.Params = filterParams(entry.Type.Params, constExprs)
		substStmts(entry.Body.List, constExprs)
	}

	folded := foldConstantsInBlock(entry.Body)

	src, err := formatFile(token.NewFileSet(), clonedFile)
	if err != nil {
		return nil, err
	}
	parsed, err := gokernel.ParseAndValidate(src)
	if err != nil {
		return nil, fmt.Errorf("opt: specialized kernel failed validation: %w\n%s", err, src)
	}

	return &SpecializeResult{
		IR:                parsed,
		Source:            src,
		EliminatedParams:  eliminated,
		FoldedExpressions: folded,
	}, nil
}

func Vectorize(ir *gokernel.KernelIR, opts VectorizeOptions) (*VectorizeResult, error) {
	if ir == nil || ir.FuncDecl == nil || ir.File == nil {
		return nil, ErrNilKernel
	}
	if ir.UsesVector4 {
		return nil, ErrAlreadyVectorized
	}

	workIR := ir
	var specStats VectorizeStats
	var specMap map[string]any
	if len(opts.Constants) > 0 {
		specRes, err := SpecializeConstants(ir, opts.Constants)
		if err != nil {
			return nil, err
		}
		workIR = specRes.IR
		specStats.SpecializedParams = len(specRes.EliminatedParams)
		specStats.FoldedConsts = specRes.FoldedExpressions
		if len(specRes.EliminatedParams) > 0 {
			specMap = make(map[string]any, len(specRes.EliminatedParams))
			for _, name := range specRes.EliminatedParams {
				specMap[name] = opts.Constants[name]
			}
		}
	}

	float32Slices := collectFloat32SliceParams(workIR)
	if len(float32Slices) == 0 {
		return nil, fmt.Errorf("%w: no []float32 slice parameters", ErrNotVectorizable)
	}

	pat, err := detectElementwisePattern(workIR, float32Slices)
	if err != nil {
		return nil, err
	}

	accesses, err := analyzeVectorizableBody(pat.body, pat.idxVar, float32Slices, outerDeclaredScalars(workIR, pat))
	if err != nil {
		return nil, err
	}

	var readSlices, writeSlices, allSlices []string
	for _, p := range workIR.Params {
		info, ok := accesses[p.Name]
		if !ok || (info.reads == 0 && info.writes == 0) {
			continue
		}
		allSlices = append(allSlices, p.Name)
		if info.reads > 0 {
			readSlices = append(readSlices, p.Name)
		}
		if info.writes > 0 {
			writeSlices = append(writeSlices, p.Name)
		}
	}
	if len(writeSlices) == 0 {
		return nil, fmt.Errorf("%w: no []float32 slice writes in elementwise body", ErrNotVectorizable)
	}

	clonedFile := cloneFile(workIR.File)
	entry := findEntryFunc(clonedFile, workIR.Name)
	if entry == nil {
		return nil, fmt.Errorf("opt: entry function %q not found", workIR.Name)
	}

	vecIndexName := pat.idxVar
	if pat.kind == patternForLoop {
		vecIndexName = "_vIdx"
	}

	vecFastStmts, load4Count, store4Count := buildVec4Body(pat.body, pat.idxVar, vecIndexName, allSlices, accesses)
	tailStmts := buildScalarTailBody(pat.body, pat.idxVar, "_tail")

	boundConst, hasConstBound := extractUint32Const(pat.boundExpr)
	hasTail := !hasConstBound || (boundConst&3) != 0

	var fastBlock []ast.Stmt
	switch pat.kind {
	case patternGridIf, patternGridEarlyReturn:
		fastBlock = buildGridVec4Path(pat.idxVar, pat.boundExpr, vecFastStmts, tailStmts, hasTail, hasConstBound, boundConst)
	case patternForLoop:
		fastBlock = buildLoopVec4Path(pat.boundExpr, vecIndexName, vecFastStmts, tailStmts, hasTail, hasConstBound, boundConst)
	}

	var guard AlignmentGuard
	var replacement []ast.Stmt
	if !opts.DisableAlignmentGuard {
		guard = AlignmentGuard{
			Params:     append([]string(nil), allSlices...),
			AlignBytes: 16,
			Mask:       15,
			Expr:       formatAlignExpr(allSlices),
		}
		ensurePtrAddrHelper(clonedFile)
		guardCond := buildAlignGuardExpr(allSlices)
		var fallbackBlock []ast.Stmt
		switch pat.kind {
		case patternGridIf, patternGridEarlyReturn:
			fallbackBlock = buildGridScalarFallback(pat)
		case patternForLoop:
			fallbackBlock = []ast.Stmt{cloneStmt(workIR.FuncDecl.Body.List[pat.targetStmtIdx])}
		}
		replacement = []ast.Stmt{
			&ast.IfStmt{
				Cond: guardCond,
				Body: &ast.BlockStmt{List: fastBlock},
				Else: &ast.BlockStmt{List: fallbackBlock},
			},
		}
	} else {
		replacement = fastBlock
	}

	switch pat.kind {
	case patternGridIf:
		newList := make([]ast.Stmt, 0, len(entry.Body.List)+len(replacement))
		newList = append(newList, entry.Body.List[:pat.targetStmtIdx]...)
		newList = append(newList, replacement...)
		newList = append(newList, entry.Body.List[pat.targetStmtIdx+1:]...)
		entry.Body.List = newList
	case patternGridEarlyReturn:
		newList := make([]ast.Stmt, 0, pat.targetStmtIdx+len(replacement))
		newList = append(newList, entry.Body.List[:pat.targetStmtIdx]...)
		newList = append(newList, replacement...)
		entry.Body.List = newList
	case patternForLoop:
		newList := make([]ast.Stmt, 0, len(entry.Body.List)+len(replacement))
		newList = append(newList, entry.Body.List[:pat.targetStmtIdx]...)
		newList = append(newList, replacement...)
		newList = append(newList, entry.Body.List[pat.targetStmtIdx+1:]...)
		entry.Body.List = newList
	}

	folded := foldConstantsInBlock(entry.Body)
	specStats.Load4Count = load4Count
	specStats.Store4Count = store4Count
	specStats.FoldedConsts += folded

	src, err := formatFile(token.NewFileSet(), clonedFile)
	if err != nil {
		return nil, err
	}
	parsed, err := gokernel.ParseAndValidate(src)
	if err != nil {
		return nil, fmt.Errorf("opt: vectorized kernel failed validation: %w\n%s", err, src)
	}

	return &VectorizeResult{
		IR:                parsed,
		Source:            src,
		Vectorized:        true,
		VectorWidth:       4,
		VectorizedSlices:  allSlices,
		AlignmentGuard:    guard,
		HasScalarTail:     hasTail,
		SpecializedConsts: specMap,
		Stats:             specStats,
	}, nil
}

func collectFloat32SliceParams(ir *gokernel.KernelIR) map[string]bool {
	m := make(map[string]bool)
	for _, p := range ir.Params {
		if p.Kind == gokernel.ParamSlice && p.ElemType == "float32" {
			m[p.Name] = true
		}
	}
	return m
}

func detectElementwisePattern(ir *gokernel.KernelIR, float32Slices map[string]bool) (*elementwisePattern, error) {
	stmts := ir.FuncDecl.Body.List
	if len(stmts) == 0 {
		return nil, fmt.Errorf("%w: empty kernel body", ErrNotVectorizable)
	}

	if pat := detectGridPattern(ir, stmts); pat != nil {
		return pat, nil
	}

	for i, s := range stmts {
		fs, ok := s.(*ast.ForStmt)
		if !ok {
			continue
		}
		idxVar, boundExpr, ok := matchUnitStrideFor(fs)
		if !ok {
			continue
		}
		outerScalars := collectDeclaredBefore(ir, stmts[:i])
		if _, err := analyzeVectorizableBody(fs.Body.List, idxVar, float32Slices, outerScalars); err == nil {
			return &elementwisePattern{
				kind:          patternForLoop,
				idxVar:        idxVar,
				boundExpr:     boundExpr,
				body:          fs.Body.List,
				targetStmtIdx: i,
				initStmtIdx:   -1,
			}, nil
		}
	}

	return nil, fmt.Errorf("%w: no contiguous grid or unit-stride loop found", ErrNotVectorizable)
}

func detectGridPattern(ir *gokernel.KernelIR, stmts []ast.Stmt) *elementwisePattern {
	var ctxParam string
	for _, p := range ir.Params {
		if p.Kind == gokernel.ParamGridCtx {
			ctxParam = p.Name
			break
		}
	}

	var idxVar string
	var style gridStyle
	initIdx := -1
	for i, s := range stmts {
		assign, ok := s.(*ast.AssignStmt)
		if !ok || (assign.Tok != token.DEFINE && assign.Tok != token.ASSIGN) || len(assign.Lhs) != 1 || len(assign.Rhs) != 1 {
			continue
		}
		lhsIdent, ok := assign.Lhs[0].(*ast.Ident)
		if !ok {
			continue
		}
		if gs, ok := matchGridIndexExpr(assign.Rhs[0], ctxParam); ok {
			idxVar = lhsIdent.Name
			style = gs
			initIdx = i
			break
		}
	}
	if idxVar == "" {
		return nil
	}

	for i := initIdx + 1; i < len(stmts); i++ {
		ifStmt, ok := stmts[i].(*ast.IfStmt)
		if !ok || ifStmt.Init != nil || ifStmt.Else != nil {
			continue
		}
		bin, ok := ifStmt.Cond.(*ast.BinaryExpr)
		if !ok {
			continue
		}
		if bin.Op == token.LSS {
			if ident, ok := bin.X.(*ast.Ident); ok && ident.Name == idxVar {
				return &elementwisePattern{
					kind:          patternGridIf,
					gridStyle:     style,
					ctxParamName:  ctxParam,
					idxVar:        idxVar,
					boundExpr:     bin.Y,
					body:          ifStmt.Body.List,
					targetStmtIdx: i,
					initStmtIdx:   initIdx,
				}
			}
		}
		if bin.Op == token.GEQ && isPureReturnBlock(ifStmt.Body) && i+1 < len(stmts) {
			if ident, ok := bin.X.(*ast.Ident); ok && ident.Name == idxVar {
				return &elementwisePattern{
					kind:          patternGridEarlyReturn,
					gridStyle:     style,
					ctxParamName:  ctxParam,
					idxVar:        idxVar,
					boundExpr:     bin.Y,
					body:          stmts[i+1:],
					targetStmtIdx: i,
					initStmtIdx:   initIdx,
				}
			}
		}
	}

	return nil
}

func matchGridIndexExpr(expr ast.Expr, ctxParam string) (gridStyle, bool) {
	switch e := expr.(type) {
	case *ast.CallExpr:
		switch fn := e.Fun.(type) {
		case *ast.Ident:
			if fn.Name == "Gid" && len(e.Args) == 0 {
				return gridStyleGidFunc, true
			}
		case *ast.SelectorExpr:
			if x, ok := fn.X.(*ast.Ident); ok && x.Name == ctxParam && len(e.Args) == 0 {
				if fn.Sel.Name == "Gid" || fn.Sel.Name == "GlobalX" {
					return gridStyleCtxGid, true
				}
			}
		}
	case *ast.BinaryExpr:
		if e.Op != token.ADD {
			return 0, false
		}
		if isBlockMulDim(e.X, "") && isThreadX(e.Y, "") {
			return gridStyleGlobalVars, true
		}
		if isThreadX(e.X, "") && isBlockMulDim(e.Y, "") {
			return gridStyleGlobalVars, true
		}
		if ctxParam != "" {
			if isBlockMulDim(e.X, ctxParam) && isThreadX(e.Y, ctxParam) {
				return gridStyleCtxFields, true
			}
			if isThreadX(e.X, ctxParam) && isBlockMulDim(e.Y, ctxParam) {
				return gridStyleCtxFields, true
			}
		}
	}
	return 0, false
}

func isBlockMulDim(expr ast.Expr, ctxParam string) bool {
	bin, ok := expr.(*ast.BinaryExpr)
	if !ok || bin.Op != token.MUL {
		return false
	}
	return (isGridField(bin.X, ctxParam, "BlockIdx", "X") && isGridField(bin.Y, ctxParam, "BlockDim", "X")) ||
		(isGridField(bin.X, ctxParam, "BlockDim", "X") && isGridField(bin.Y, ctxParam, "BlockIdx", "X"))
}

func isThreadX(expr ast.Expr, ctxParam string) bool {
	return isGridField(expr, ctxParam, "ThreadIdx", "X")
}

func isGridField(expr ast.Expr, ctxParam, container, field string) bool {
	sel, ok := expr.(*ast.SelectorExpr)
	if !ok || sel.Sel.Name != field {
		return false
	}
	if ctxParam == "" {
		id, ok := sel.X.(*ast.Ident)
		return ok && id.Name == container
	}
	inner, ok := sel.X.(*ast.SelectorExpr)
	if !ok || inner.Sel.Name != container {
		return false
	}
	id, ok := inner.X.(*ast.Ident)
	return ok && id.Name == ctxParam
}

func isPureReturnBlock(b *ast.BlockStmt) bool {
	if b == nil || len(b.List) != 1 {
		return false
	}
	ret, ok := b.List[0].(*ast.ReturnStmt)
	return ok && len(ret.Results) == 0
}

func matchUnitStrideFor(fs *ast.ForStmt) (string, ast.Expr, bool) {
	if fs.Init == nil || fs.Cond == nil || fs.Post == nil || fs.Body == nil {
		return "", nil, false
	}
	initAssign, ok := fs.Init.(*ast.AssignStmt)
	if !ok || initAssign.Tok != token.DEFINE || len(initAssign.Lhs) != 1 || len(initAssign.Rhs) != 1 {
		return "", nil, false
	}
	idxIdent, ok := initAssign.Lhs[0].(*ast.Ident)
	if !ok {
		return "", nil, false
	}
	if !isZeroExpr(initAssign.Rhs[0]) {
		return "", nil, false
	}
	condBin, ok := fs.Cond.(*ast.BinaryExpr)
	if !ok || condBin.Op != token.LSS {
		return "", nil, false
	}
	condIdent, ok := condBin.X.(*ast.Ident)
	if !ok || condIdent.Name != idxIdent.Name {
		return "", nil, false
	}
	postInc, ok := fs.Post.(*ast.IncDecStmt)
	if !ok || postInc.Tok != token.INC {
		return "", nil, false
	}
	postIdent, ok := postInc.X.(*ast.Ident)
	if !ok || postIdent.Name != idxIdent.Name {
		return "", nil, false
	}
	return idxIdent.Name, condBin.Y, true
}

func isZeroExpr(e ast.Expr) bool {
	switch x := e.(type) {
	case *ast.BasicLit:
		return x.Kind == token.INT && x.Value == "0"
	case *ast.CallExpr:
		if len(x.Args) == 1 {
			if id, ok := x.Fun.(*ast.Ident); ok && (id.Name == "uint32" || id.Name == "int32" || id.Name == "int" || id.Name == "uint64" || id.Name == "int64") {
				return isZeroExpr(x.Args[0])
			}
		}
	}
	return false
}

func outerDeclaredScalars(ir *gokernel.KernelIR, pat *elementwisePattern) map[string]bool {
	if pat.kind != patternForLoop {
		return nil
	}
	return collectDeclaredBefore(ir, ir.FuncDecl.Body.List[:pat.targetStmtIdx])
}

func collectDeclaredBefore(ir *gokernel.KernelIR, stmts []ast.Stmt) map[string]bool {
	m := make(map[string]bool)
	for _, p := range ir.Params {
		if p.Kind == gokernel.ParamScalar || p.Kind == gokernel.ParamPointer {
			m[p.Name] = true
		}
	}
	for _, s := range stmts {
		switch x := s.(type) {
		case *ast.DeclStmt:
			if gd, ok := x.Decl.(*ast.GenDecl); ok {
				for _, spec := range gd.Specs {
					if vs, ok := spec.(*ast.ValueSpec); ok {
						for _, n := range vs.Names {
							m[n.Name] = true
						}
					}
				}
			}
		case *ast.AssignStmt:
			if x.Tok == token.DEFINE {
				for _, lhs := range x.Lhs {
					if id, ok := lhs.(*ast.Ident); ok {
						m[id.Name] = true
					}
				}
			}
		}
	}
	return m
}

func analyzeVectorizableBody(body []ast.Stmt, idxVar string, float32Slices map[string]bool, outerScalars map[string]bool) (map[string]*sliceAccessInfo, error) {
	accesses := make(map[string]*sliceAccessInfo)
	getInfo := func(name string) *sliceAccessInfo {
		info := accesses[name]
		if info == nil {
			info = &sliceAccessInfo{}
			accesses[name] = info
		}
		return info
	}

	var firstErr error
	var checkExpr func(e ast.Expr, isWrite bool)
	checkExpr = func(e ast.Expr, isWrite bool) {
		if firstErr != nil || e == nil {
			return
		}
		switch x := e.(type) {
		case *ast.IndexExpr:
			if base, ok := x.X.(*ast.Ident); ok && float32Slices[base.Name] {
				info := getInfo(base.Name)
				if idx, ok := x.Index.(*ast.Ident); ok && idx.Name == idxVar {
					if isWrite {
						info.writes++
					} else {
						info.reads++
					}
				} else {
					info.nonUnitAccess = true
					firstErr = fmt.Errorf("%w: non-unit-stride access to %q", ErrNotVectorizable, base.Name)
				}
				return
			}
			checkExpr(x.X, false)
			checkExpr(x.Index, false)
		case *ast.SliceExpr:
			if base, ok := x.X.(*ast.Ident); ok && float32Slices[base.Name] {
				firstErr = fmt.Errorf("%w: slicing %q inside elementwise body", ErrNotVectorizable, base.Name)
				return
			}
			checkExpr(x.X, false)
			checkExpr(x.Low, false)
			checkExpr(x.High, false)
			checkExpr(x.Max, false)
		case *ast.Ident:
			if float32Slices[x.Name] {
				firstErr = fmt.Errorf("%w: direct non-indexed reference to slice %q", ErrNotVectorizable, x.Name)
			}
		case *ast.BinaryExpr:
			checkExpr(x.X, false)
			checkExpr(x.Y, false)
		case *ast.UnaryExpr:
			checkExpr(x.X, false)
		case *ast.ParenExpr:
			checkExpr(x.X, false)
		case *ast.StarExpr:
			if isWrite {
				firstErr = fmt.Errorf("%w: pointer write inside elementwise body", ErrNotVectorizable)
				return
			}
			checkExpr(x.X, false)
		case *ast.CallExpr:
			for _, arg := range x.Args {
				checkExpr(arg, false)
			}
		case *ast.SelectorExpr:
			checkExpr(x.X, false)
		case *ast.CompositeLit:
			for _, elt := range x.Elts {
				checkExpr(elt, false)
			}
		}
	}

	var checkStmt func(s ast.Stmt)
	checkStmt = func(s ast.Stmt) {
		if firstErr != nil || s == nil {
			return
		}
		switch x := s.(type) {
		case *ast.AssignStmt:
			for _, rhs := range x.Rhs {
				checkExpr(rhs, false)
			}
			for _, lhs := range x.Lhs {
				if x.Tok != token.ASSIGN && x.Tok != token.DEFINE {
					checkExpr(lhs, false)
				}
				if id, ok := lhs.(*ast.Ident); ok && outerScalars != nil && outerScalars[id.Name] && x.Tok != token.DEFINE {
					firstErr = fmt.Errorf("%w: loop-carried mutation of outer variable %q", ErrNotVectorizable, id.Name)
					return
				}
				checkExpr(lhs, true)
			}
		case *ast.IncDecStmt:
			if id, ok := x.X.(*ast.Ident); ok && outerScalars != nil && outerScalars[id.Name] {
				firstErr = fmt.Errorf("%w: loop-carried mutation of outer variable %q", ErrNotVectorizable, id.Name)
				return
			}
			checkExpr(x.X, false)
			checkExpr(x.X, true)
		case *ast.ExprStmt:
			checkExpr(x.X, false)
		case *ast.DeclStmt:
			if gd, ok := x.Decl.(*ast.GenDecl); ok {
				for _, spec := range gd.Specs {
					if vs, ok := spec.(*ast.ValueSpec); ok {
						for _, v := range vs.Values {
							checkExpr(v, false)
						}
					}
				}
			}
		case *ast.IfStmt:
			checkStmt(x.Init)
			checkExpr(x.Cond, false)
			for _, bs := range x.Body.List {
				checkStmt(bs)
			}
			if x.Else != nil {
				checkStmt(x.Else)
			}
		case *ast.BlockStmt:
			for _, bs := range x.List {
				checkStmt(bs)
			}
		case *ast.ForStmt:
			checkStmt(x.Init)
			checkExpr(x.Cond, false)
			checkStmt(x.Post)
			for _, bs := range x.Body.List {
				checkStmt(bs)
			}
		case *ast.ReturnStmt, *ast.BranchStmt:
			firstErr = fmt.Errorf("%w: control-flow jump inside elementwise body", ErrNotVectorizable)
		}
	}

	for _, s := range body {
		checkStmt(s)
		if firstErr != nil {
			return nil, firstErr
		}
	}
	return accesses, nil
}

func buildVec4Body(body []ast.Stmt, idxVar, vecIdxVar string, allSlices []string, accesses map[string]*sliceAccessInfo) ([]ast.Stmt, int, int) {
	var stmts []ast.Stmt
	var load4Count, store4Count int

	vecVarName := func(sliceName string) string {
		return "_v_" + sliceName
	}

	for _, s := range allSlices {
		info := accesses[s]
		vName := vecVarName(s)
		if info.reads > 0 {
			stmts = append(stmts, &ast.AssignStmt{
				Lhs: []ast.Expr{ast.NewIdent(vName)},
				Tok: token.DEFINE,
				Rhs: []ast.Expr{
					&ast.CallExpr{
						Fun:  ast.NewIdent("Load4"),
						Args: []ast.Expr{ast.NewIdent(s), ast.NewIdent(vecIdxVar)},
					},
				},
			})
			load4Count++
		} else if info.writes > 0 {
			stmts = append(stmts, &ast.DeclStmt{
				Decl: &ast.GenDecl{
					Tok: token.VAR,
					Specs: []ast.Spec{
						&ast.ValueSpec{
							Names: []*ast.Ident{ast.NewIdent(vName)},
							Type: &ast.ArrayType{
								Len: &ast.BasicLit{Kind: token.INT, Value: "4"},
								Elt: ast.NewIdent("float32"),
							},
						},
					},
				},
			})
		}
	}

	sliceSet := make(map[string]string, len(allSlices))
	for _, s := range allSlices {
		sliceSet[s] = vecVarName(s)
	}
	laneBody := make([]ast.Stmt, 0, len(body))
	for _, s := range body {
		cloned := cloneStmt(s)
		rewriteSliceIndexToVecLane(cloned, idxVar, "_lane", sliceSet)
		laneBody = append(laneBody, cloned)
	}

	stmts = append(stmts, &ast.ForStmt{
		Init: &ast.AssignStmt{
			Lhs: []ast.Expr{ast.NewIdent("_lane")},
			Tok: token.DEFINE,
			Rhs: []ast.Expr{&ast.BasicLit{Kind: token.INT, Value: "0"}},
		},
		Cond: &ast.BinaryExpr{
			X:  ast.NewIdent("_lane"),
			Op: token.LSS,
			Y:  &ast.BasicLit{Kind: token.INT, Value: "4"},
		},
		Post: &ast.IncDecStmt{
			X:   ast.NewIdent("_lane"),
			Tok: token.INC,
		},
		Body: &ast.BlockStmt{List: laneBody},
	})

	for _, s := range allSlices {
		info := accesses[s]
		if info.writes > 0 {
			stmts = append(stmts, &ast.ExprStmt{
				X: &ast.CallExpr{
					Fun: ast.NewIdent("Store4"),
					Args: []ast.Expr{
						ast.NewIdent(s),
						ast.NewIdent(vecIdxVar),
						ast.NewIdent(vecVarName(s)),
					},
				},
			})
			store4Count++
		}
	}

	return stmts, load4Count, store4Count
}

func buildScalarTailBody(body []ast.Stmt, idxVar, tailVar string) []ast.Stmt {
	out := make([]ast.Stmt, 0, len(body))
	subst := map[string]ast.Expr{idxVar: ast.NewIdent(tailVar)}
	for _, s := range body {
		cloned := cloneStmt(s)
		substStmt(cloned, subst)
		out = append(out, cloned)
	}
	return out
}

func buildGridVec4Path(idxVar string, boundExpr ast.Expr, vecBody, tailBody []ast.Stmt, hasTail, hasConstBound bool, boundConst uint32) []ast.Stmt {
	var nVecExpr ast.Expr
	if hasConstBound {
		nVecExpr = uint32Lit(boundConst >> 2)
	} else {
		nVecExpr = &ast.BinaryExpr{
			X:  cloneExpr(boundExpr),
			Op: token.SHR,
			Y:  &ast.BasicLit{Kind: token.INT, Value: "2"},
		}
	}

	stmts := []ast.Stmt{
		&ast.AssignStmt{
			Lhs: []ast.Expr{ast.NewIdent("_nVec")},
			Tok: token.DEFINE,
			Rhs: []ast.Expr{nVecExpr},
		},
		&ast.IfStmt{
			Cond: &ast.BinaryExpr{
				X:  ast.NewIdent(idxVar),
				Op: token.LSS,
				Y:  ast.NewIdent("_nVec"),
			},
			Body: &ast.BlockStmt{List: vecBody},
		},
	}

	if hasTail {
		var tailStart ast.Expr
		if hasConstBound {
			tailStart = uint32Lit((boundConst >> 2) << 2)
		} else {
			tailStart = &ast.BinaryExpr{
				X:  ast.NewIdent("_nVec"),
				Op: token.SHL,
				Y:  &ast.BasicLit{Kind: token.INT, Value: "2"},
			}
		}
		stmts = append(stmts, &ast.IfStmt{
			Cond: &ast.BinaryExpr{
				X:  ast.NewIdent(idxVar),
				Op: token.EQL,
				Y:  &ast.BasicLit{Kind: token.INT, Value: "0"},
			},
			Body: &ast.BlockStmt{
				List: []ast.Stmt{
					&ast.ForStmt{
						Init: &ast.AssignStmt{
							Lhs: []ast.Expr{ast.NewIdent("_tail")},
							Tok: token.DEFINE,
							Rhs: []ast.Expr{tailStart},
						},
						Cond: &ast.BinaryExpr{
							X:  ast.NewIdent("_tail"),
							Op: token.LSS,
							Y:  cloneExpr(boundExpr),
						},
						Post: &ast.IncDecStmt{
							X:   ast.NewIdent("_tail"),
							Tok: token.INC,
						},
						Body: &ast.BlockStmt{List: tailBody},
					},
				},
			},
		})
	}

	return stmts
}

func buildLoopVec4Path(boundExpr ast.Expr, vecIdxVar string, vecBody, tailBody []ast.Stmt, hasTail, hasConstBound bool, boundConst uint32) []ast.Stmt {
	var nVecExpr ast.Expr
	if hasConstBound {
		nVecExpr = uint32Lit(boundConst >> 2)
	} else {
		nVecExpr = &ast.BinaryExpr{
			X:  cloneExpr(boundExpr),
			Op: token.SHR,
			Y:  &ast.BasicLit{Kind: token.INT, Value: "2"},
		}
	}

	stmts := []ast.Stmt{
		&ast.AssignStmt{
			Lhs: []ast.Expr{ast.NewIdent("_nVec")},
			Tok: token.DEFINE,
			Rhs: []ast.Expr{nVecExpr},
		},
		&ast.ForStmt{
			Init: &ast.AssignStmt{
				Lhs: []ast.Expr{ast.NewIdent(vecIdxVar)},
				Tok: token.DEFINE,
				Rhs: []ast.Expr{uint32Lit(0)},
			},
			Cond: &ast.BinaryExpr{
				X:  ast.NewIdent(vecIdxVar),
				Op: token.LSS,
				Y:  ast.NewIdent("_nVec"),
			},
			Post: &ast.IncDecStmt{
				X:   ast.NewIdent(vecIdxVar),
				Tok: token.INC,
			},
			Body: &ast.BlockStmt{List: vecBody},
		},
	}

	if hasTail {
		var tailStart ast.Expr
		if hasConstBound {
			tailStart = uint32Lit((boundConst >> 2) << 2)
		} else {
			tailStart = &ast.BinaryExpr{
				X:  ast.NewIdent("_nVec"),
				Op: token.SHL,
				Y:  &ast.BasicLit{Kind: token.INT, Value: "2"},
			}
		}
		stmts = append(stmts, &ast.ForStmt{
			Init: &ast.AssignStmt{
				Lhs: []ast.Expr{ast.NewIdent("_tail")},
				Tok: token.DEFINE,
				Rhs: []ast.Expr{tailStart},
			},
			Cond: &ast.BinaryExpr{
				X:  ast.NewIdent("_tail"),
				Op: token.LSS,
				Y:  cloneExpr(boundExpr),
			},
			Post: &ast.IncDecStmt{
				X:   ast.NewIdent("_tail"),
				Tok: token.INC,
			},
			Body: &ast.BlockStmt{List: tailBody},
		})
	}

	return stmts
}

func buildGridScalarFallback(pat *elementwisePattern) []ast.Stmt {
	var gridDimX, blockDimX ast.Expr
	if pat.ctxParamName != "" && (pat.gridStyle == gridStyleCtxGid || pat.gridStyle == gridStyleCtxFields) {
		gridDimX = &ast.SelectorExpr{
			X:   &ast.SelectorExpr{X: ast.NewIdent(pat.ctxParamName), Sel: ast.NewIdent("GridDim")},
			Sel: ast.NewIdent("X"),
		}
		blockDimX = &ast.SelectorExpr{
			X:   &ast.SelectorExpr{X: ast.NewIdent(pat.ctxParamName), Sel: ast.NewIdent("BlockDim")},
			Sel: ast.NewIdent("X"),
		}
	} else {
		gridDimX = &ast.SelectorExpr{X: ast.NewIdent("GridDim"), Sel: ast.NewIdent("X")}
		blockDimX = &ast.SelectorExpr{X: ast.NewIdent("BlockDim"), Sel: ast.NewIdent("X")}
	}

	body := buildScalarTailBody(pat.body, pat.idxVar, "_idx")
	return []ast.Stmt{
		&ast.AssignStmt{
			Lhs: []ast.Expr{ast.NewIdent("_stride")},
			Tok: token.DEFINE,
			Rhs: []ast.Expr{
				&ast.BinaryExpr{X: gridDimX, Op: token.MUL, Y: blockDimX},
			},
		},
		&ast.ForStmt{
			Init: &ast.AssignStmt{
				Lhs: []ast.Expr{ast.NewIdent("_idx")},
				Tok: token.DEFINE,
				Rhs: []ast.Expr{ast.NewIdent(pat.idxVar)},
			},
			Cond: &ast.BinaryExpr{
				X:  ast.NewIdent("_idx"),
				Op: token.LSS,
				Y:  cloneExpr(pat.boundExpr),
			},
			Post: &ast.AssignStmt{
				Lhs: []ast.Expr{ast.NewIdent("_idx")},
				Tok: token.ADD_ASSIGN,
				Rhs: []ast.Expr{ast.NewIdent("_stride")},
			},
			Body: &ast.BlockStmt{List: body},
		},
	}
}

func formatAlignExpr(params []string) string {
	if len(params) == 1 {
		return fmt.Sprintf("(%s & 15) == 0", params[0])
	}
	return fmt.Sprintf("((%s) & 15) == 0", strings.Join(params, " | "))
}

func buildAlignGuardExpr(params []string) ast.Expr {
	var combined ast.Expr
	for i, p := range params {
		call := &ast.CallExpr{
			Fun:  ast.NewIdent("ptrAddr"),
			Args: []ast.Expr{ast.NewIdent(p)},
		}
		if i == 0 {
			combined = call
		} else {
			combined = &ast.BinaryExpr{X: combined, Op: token.OR, Y: call}
		}
	}
	masked := &ast.BinaryExpr{
		X:  &ast.ParenExpr{X: combined},
		Op: token.AND,
		Y:  &ast.BasicLit{Kind: token.INT, Value: "15"},
	}
	return &ast.BinaryExpr{
		X:  &ast.ParenExpr{X: masked},
		Op: token.EQL,
		Y:  &ast.BasicLit{Kind: token.INT, Value: "0"},
	}
}

func ensurePtrAddrHelper(file *ast.File) {
	for _, d := range file.Decls {
		if fn, ok := d.(*ast.FuncDecl); ok && fn.Name.Name == "ptrAddr" {
			return
		}
	}
	helper := &ast.FuncDecl{
		Name: ast.NewIdent("ptrAddr"),
		Type: &ast.FuncType{
			Params: &ast.FieldList{
				List: []*ast.Field{
					{
						Names: []*ast.Ident{ast.NewIdent("s")},
						Type:  &ast.ArrayType{Elt: ast.NewIdent("float32")},
					},
				},
			},
			Results: &ast.FieldList{
				List: []*ast.Field{
					{Type: ast.NewIdent("uint64")},
				},
			},
		},
		Body: &ast.BlockStmt{
			List: []ast.Stmt{
				&ast.ReturnStmt{
					Results: []ast.Expr{&ast.BasicLit{Kind: token.INT, Value: "0"}},
				},
			},
		},
	}
	file.Decls = append([]ast.Decl{helper}, file.Decls...)
}

func rewriteSliceIndexToVecLane(s ast.Stmt, idxVar, laneVar string, sliceToVec map[string]string) {
	var rwExpr func(e ast.Expr) ast.Expr
	rwExpr = func(e ast.Expr) ast.Expr {
		if e == nil {
			return nil
		}
		switch x := e.(type) {
		case *ast.IndexExpr:
			if base, ok := x.X.(*ast.Ident); ok {
				if vecName, ok := sliceToVec[base.Name]; ok {
					if idx, ok := x.Index.(*ast.Ident); ok && idx.Name == idxVar {
						return &ast.IndexExpr{
							X:     ast.NewIdent(vecName),
							Index: ast.NewIdent(laneVar),
						}
					}
				}
			}
			x.X = rwExpr(x.X)
			x.Index = rwExpr(x.Index)
			return x
		case *ast.BinaryExpr:
			x.X = rwExpr(x.X)
			x.Y = rwExpr(x.Y)
		case *ast.UnaryExpr:
			x.X = rwExpr(x.X)
		case *ast.ParenExpr:
			x.X = rwExpr(x.X)
		case *ast.CallExpr:
			for i, a := range x.Args {
				x.Args[i] = rwExpr(a)
			}
		case *ast.CompositeLit:
			for i, elt := range x.Elts {
				x.Elts[i] = rwExpr(elt)
			}
		}
		return e
	}

	var rwStmt func(st ast.Stmt)
	rwStmt = func(st ast.Stmt) {
		if st == nil {
			return
		}
		switch x := st.(type) {
		case *ast.AssignStmt:
			for i, lhs := range x.Lhs {
				x.Lhs[i] = rwExpr(lhs)
			}
			for i, rhs := range x.Rhs {
				x.Rhs[i] = rwExpr(rhs)
			}
		case *ast.ExprStmt:
			x.X = rwExpr(x.X)
		case *ast.DeclStmt:
			if gd, ok := x.Decl.(*ast.GenDecl); ok {
				for _, spec := range gd.Specs {
					if vs, ok := spec.(*ast.ValueSpec); ok {
						for i, v := range vs.Values {
							vs.Values[i] = rwExpr(v)
						}
					}
				}
			}
		case *ast.IfStmt:
			rwStmt(x.Init)
			x.Cond = rwExpr(x.Cond)
			for _, bs := range x.Body.List {
				rwStmt(bs)
			}
			rwStmt(x.Else)
		case *ast.BlockStmt:
			for _, bs := range x.List {
				rwStmt(bs)
			}
		case *ast.ForStmt:
			rwStmt(x.Init)
			x.Cond = rwExpr(x.Cond)
			rwStmt(x.Post)
			for _, bs := range x.Body.List {
				rwStmt(bs)
			}
		}
	}
	rwStmt(s)
}

func makeTypedConstExpr(typeName string, val any) (ast.Expr, error) {
	switch typeName {
	case "float32":
		f, ok := toFloat64(val)
		if !ok || math.IsNaN(f) || math.IsInf(f, 0) {
			return nil, fmt.Errorf("expected finite float32, got %T (%v)", val, val)
		}
		return float32Lit(float32(f)), nil
	case "float64":
		f, ok := toFloat64(val)
		if !ok || math.IsNaN(f) || math.IsInf(f, 0) {
			return nil, fmt.Errorf("expected finite float64, got %T (%v)", val, val)
		}
		return &ast.CallExpr{
			Fun:  ast.NewIdent("float64"),
			Args: []ast.Expr{&ast.BasicLit{Kind: token.FLOAT, Value: formatFloat(f, 64)}},
		}, nil
	case "uint32":
		u, ok := toUint64(val)
		if !ok || u > math.MaxUint32 {
			return nil, fmt.Errorf("expected uint32, got %T (%v)", val, val)
		}
		return uint32Lit(uint32(u)), nil
	case "int32":
		i, ok := toInt64(val)
		if !ok || i < math.MinInt32 || i > math.MaxInt32 {
			return nil, fmt.Errorf("expected int32, got %T (%v)", val, val)
		}
		return int32Lit(int32(i)), nil
	case "uint64":
		u, ok := toUint64(val)
		if !ok {
			return nil, fmt.Errorf("expected uint64, got %T (%v)", val, val)
		}
		return &ast.CallExpr{
			Fun:  ast.NewIdent("uint64"),
			Args: []ast.Expr{&ast.BasicLit{Kind: token.INT, Value: strconv.FormatUint(u, 10)}},
		}, nil
	case "int64":
		i, ok := toInt64(val)
		if !ok {
			return nil, fmt.Errorf("expected int64, got %T (%v)", val, val)
		}
		return &ast.CallExpr{
			Fun:  ast.NewIdent("int64"),
			Args: []ast.Expr{signedIntLit(i)},
		}, nil
	case "bool":
		b, ok := val.(bool)
		if !ok {
			return nil, fmt.Errorf("expected bool, got %T", val)
		}
		if b {
			return ast.NewIdent("true"), nil
		}
		return ast.NewIdent("false"), nil
	default:
		return nil, fmt.Errorf("unsupported constant type %q", typeName)
	}
}

func toFloat64(v any) (float64, bool) {
	switch x := v.(type) {
	case float32:
		return float64(x), true
	case float64:
		return x, true
	case int:
		return float64(x), true
	case int32:
		return float64(x), true
	case int64:
		return float64(x), true
	case uint32:
		return float64(x), true
	case uint64:
		return float64(x), true
	default:
		return 0, false
	}
}

func toUint64(v any) (uint64, bool) {
	switch x := v.(type) {
	case uint32:
		return uint64(x), true
	case uint64:
		return x, true
	case uint:
		return uint64(x), true
	case int:
		if x < 0 {
			return 0, false
		}
		return uint64(x), true
	case int32:
		if x < 0 {
			return 0, false
		}
		return uint64(x), true
	case int64:
		if x < 0 {
			return 0, false
		}
		return uint64(x), true
	default:
		return 0, false
	}
}

func toInt64(v any) (int64, bool) {
	switch x := v.(type) {
	case int:
		return int64(x), true
	case int32:
		return int64(x), true
	case int64:
		return x, true
	case uint32:
		return int64(x), true
	default:
		return 0, false
	}
}

func formatFloat(f float64, bits int) string {
	s := strconv.FormatFloat(f, 'g', -1, bits)
	if !strings.ContainsAny(s, ".eE") {
		s += ".0"
	}
	return s
}

func float32Lit(v float32) ast.Expr {
	return &ast.CallExpr{
		Fun:  ast.NewIdent("float32"),
		Args: []ast.Expr{&ast.BasicLit{Kind: token.FLOAT, Value: formatFloat(float64(v), 32)}},
	}
}

func uint32Lit(v uint32) ast.Expr {
	return &ast.CallExpr{
		Fun:  ast.NewIdent("uint32"),
		Args: []ast.Expr{&ast.BasicLit{Kind: token.INT, Value: strconv.FormatUint(uint64(v), 10)}},
	}
}

func int32Lit(v int32) ast.Expr {
	return &ast.CallExpr{
		Fun:  ast.NewIdent("int32"),
		Args: []ast.Expr{signedIntLit(int64(v))},
	}
}

func signedIntLit(v int64) ast.Expr {
	if v < 0 {
		return &ast.UnaryExpr{
			Op: token.SUB,
			X:  &ast.BasicLit{Kind: token.INT, Value: strconv.FormatInt(-v, 10)},
		}
	}
	return &ast.BasicLit{Kind: token.INT, Value: strconv.FormatInt(v, 10)}
}

func filterParams(fl *ast.FieldList, drop map[string]ast.Expr) *ast.FieldList {
	if fl == nil {
		return nil
	}
	out := &ast.FieldList{}
	for _, f := range fl.List {
		var kept []*ast.Ident
		for _, n := range f.Names {
			if _, removed := drop[n.Name]; !removed {
				kept = append(kept, n)
			}
		}
		if len(kept) > 0 {
			out.List = append(out.List, &ast.Field{Names: kept, Type: f.Type})
		}
	}
	return out
}

func substStmts(stmts []ast.Stmt, subst map[string]ast.Expr) {
	for _, s := range stmts {
		substStmt(s, subst)
	}
}

func substStmt(s ast.Stmt, subst map[string]ast.Expr) {
	if s == nil {
		return
	}
	switch x := s.(type) {
	case *ast.AssignStmt:
		for i, rhs := range x.Rhs {
			x.Rhs[i] = substExpr(rhs, subst)
		}
		for i, lhs := range x.Lhs {
			if x.Tok != token.DEFINE {
				x.Lhs[i] = substExpr(lhs, subst)
			}
		}
	case *ast.ExprStmt:
		x.X = substExpr(x.X, subst)
	case *ast.ReturnStmt:
		for i, r := range x.Results {
			x.Results[i] = substExpr(r, subst)
		}
	case *ast.DeclStmt:
		if gd, ok := x.Decl.(*ast.GenDecl); ok {
			for _, spec := range gd.Specs {
				if vs, ok := spec.(*ast.ValueSpec); ok {
					for i, v := range vs.Values {
						vs.Values[i] = substExpr(v, subst)
					}
				}
			}
		}
	case *ast.IfStmt:
		substStmt(x.Init, subst)
		x.Cond = substExpr(x.Cond, subst)
		substStmts(x.Body.List, subst)
		substStmt(x.Else, subst)
	case *ast.BlockStmt:
		substStmts(x.List, subst)
	case *ast.ForStmt:
		substStmt(x.Init, subst)
		x.Cond = substExpr(x.Cond, subst)
		substStmt(x.Post, subst)
		substStmts(x.Body.List, subst)
	case *ast.IncDecStmt:
		x.X = substExpr(x.X, subst)
	}
}

func substExpr(e ast.Expr, subst map[string]ast.Expr) ast.Expr {
	if e == nil {
		return nil
	}
	switch x := e.(type) {
	case *ast.Ident:
		if repl, ok := subst[x.Name]; ok {
			return cloneExpr(repl)
		}
		return x
	case *ast.BinaryExpr:
		x.X = substExpr(x.X, subst)
		x.Y = substExpr(x.Y, subst)
	case *ast.UnaryExpr:
		x.X = substExpr(x.X, subst)
	case *ast.ParenExpr:
		x.X = substExpr(x.X, subst)
	case *ast.IndexExpr:
		x.X = substExpr(x.X, subst)
		x.Index = substExpr(x.Index, subst)
	case *ast.CallExpr:
		for i, a := range x.Args {
			x.Args[i] = substExpr(a, subst)
		}
	case *ast.SelectorExpr:
		x.X = substExpr(x.X, subst)
	case *ast.StarExpr:
		x.X = substExpr(x.X, subst)
	case *ast.CompositeLit:
		for i, elt := range x.Elts {
			x.Elts[i] = substExpr(elt, subst)
		}
	}
	return e
}

func foldConstantsInBlock(b *ast.BlockStmt) int {
	if b == nil {
		return 0
	}
	total := 0
	for _, s := range b.List {
		total += foldConstantsInStmt(s)
	}
	return total
}

func foldConstantsInStmt(s ast.Stmt) int {
	if s == nil {
		return 0
	}
	count := 0
	switch x := s.(type) {
	case *ast.AssignStmt:
		for i, rhs := range x.Rhs {
			var c int
			x.Rhs[i], c = foldExpr(rhs)
			count += c
		}
	case *ast.ExprStmt:
		var c int
		x.X, c = foldExpr(x.X)
		count += c
	case *ast.ReturnStmt:
		for i, r := range x.Results {
			var c int
			x.Results[i], c = foldExpr(r)
			count += c
		}
	case *ast.DeclStmt:
		if gd, ok := x.Decl.(*ast.GenDecl); ok {
			for _, spec := range gd.Specs {
				if vs, ok := spec.(*ast.ValueSpec); ok {
					for i, v := range vs.Values {
						var c int
						vs.Values[i], c = foldExpr(v)
						count += c
					}
				}
			}
		}
	case *ast.IfStmt:
		count += foldConstantsInStmt(x.Init)
		var c int
		x.Cond, c = foldExpr(x.Cond)
		count += c
		count += foldConstantsInBlock(x.Body)
		count += foldConstantsInStmt(x.Else)
	case *ast.BlockStmt:
		count += foldConstantsInBlock(x)
	case *ast.ForStmt:
		count += foldConstantsInStmt(x.Init)
		var c int
		x.Cond, c = foldExpr(x.Cond)
		count += c
		count += foldConstantsInStmt(x.Post)
		count += foldConstantsInBlock(x.Body)
	}
	return count
}

func foldExpr(e ast.Expr) (ast.Expr, int) {
	if e == nil {
		return nil, 0
	}
	switch x := e.(type) {
	case *ast.ParenExpr:
		inner, c := foldExpr(x.X)
		x.X = inner
		return x, c
	case *ast.UnaryExpr:
		inner, c := foldExpr(x.X)
		x.X = inner
		if x.Op == token.SUB {
			if v, ok := extractFloat32Const(inner); ok {
				return float32Lit(-v), c + 1
			}
		}
		return x, c
	case *ast.CallExpr:
		c := 0
		for i, a := range x.Args {
			var ac int
			x.Args[i], ac = foldExpr(a)
			c += ac
		}
		return x, c
	case *ast.BinaryExpr:
		lx, lc := foldExpr(x.X)
		rx, rc := foldExpr(x.Y)
		x.X, x.Y = lx, rx
		c := lc + rc

		if lv, lok := extractUint32Const(lx); lok {
			if rv, rok := extractUint32OrUntypedInt(rx); rok {
				if res, ok := evalUint32Bin(lv, rv, x.Op); ok {
					return uint32Lit(res), c + 1
				}
			}
		}
		if lv, lok := extractFloat32Const(lx); lok {
			if rv, rok := extractFloat32OrUntyped(rx); rok {
				if res, ok := evalFloat32Bin(lv, rv, x.Op); ok {
					return float32Lit(res), c + 1
				}
			}
		}
		return x, c
	}
	return e, 0
}

func extractUint32Const(e ast.Expr) (uint32, bool) {
	call, ok := e.(*ast.CallExpr)
	if !ok || len(call.Args) != 1 {
		return 0, false
	}
	id, ok := call.Fun.(*ast.Ident)
	if !ok || id.Name != "uint32" {
		return 0, false
	}
	lit, ok := call.Args[0].(*ast.BasicLit)
	if !ok || lit.Kind != token.INT {
		return 0, false
	}
	v, err := strconv.ParseUint(lit.Value, 0, 32)
	if err != nil {
		return 0, false
	}
	return uint32(v), true
}

func extractUint32OrUntypedInt(e ast.Expr) (uint32, bool) {
	if v, ok := extractUint32Const(e); ok {
		return v, true
	}
	if lit, ok := e.(*ast.BasicLit); ok && lit.Kind == token.INT {
		v, err := strconv.ParseUint(lit.Value, 0, 32)
		if err == nil {
			return uint32(v), true
		}
	}
	return 0, false
}

func extractFloat32Const(e ast.Expr) (float32, bool) {
	call, ok := e.(*ast.CallExpr)
	if !ok || len(call.Args) != 1 {
		return 0, false
	}
	id, ok := call.Fun.(*ast.Ident)
	if !ok || id.Name != "float32" {
		return 0, false
	}
	return parseFloat32Arg(call.Args[0])
}

func extractFloat32OrUntyped(e ast.Expr) (float32, bool) {
	if v, ok := extractFloat32Const(e); ok {
		return v, true
	}
	return parseFloat32Arg(e)
}

func parseFloat32Arg(e ast.Expr) (float32, bool) {
	sign := float32(1)
	if u, ok := e.(*ast.UnaryExpr); ok && u.Op == token.SUB {
		sign = -1
		e = u.X
	}
	lit, ok := e.(*ast.BasicLit)
	if !ok || (lit.Kind != token.FLOAT && lit.Kind != token.INT) {
		return 0, false
	}
	f, err := strconv.ParseFloat(lit.Value, 32)
	if err != nil {
		return 0, false
	}
	return sign * float32(f), true
}

func evalUint32Bin(a, b uint32, op token.Token) (uint32, bool) {
	switch op {
	case token.ADD:
		return a + b, true
	case token.SUB:
		return a - b, true
	case token.MUL:
		return a * b, true
	case token.QUO:
		if b == 0 {
			return 0, false
		}
		return a / b, true
	case token.REM:
		if b == 0 {
			return 0, false
		}
		return a % b, true
	case token.SHR:
		return a >> b, true
	case token.SHL:
		return a << b, true
	case token.AND:
		return a & b, true
	case token.OR:
		return a | b, true
	case token.XOR:
		return a ^ b, true
	default:
		return 0, false
	}
}

func evalFloat32Bin(a, b float32, op token.Token) (float32, bool) {
	var r float32
	switch op {
	case token.ADD:
		r = a + b
	case token.SUB:
		r = a - b
	case token.MUL:
		r = a * b
	case token.QUO:
		if b == 0 {
			return 0, false
		}
		r = a / b
	default:
		return 0, false
	}
	if math.IsNaN(float64(r)) || math.IsInf(float64(r), 0) {
		return 0, false
	}
	return r, true
}

func findEntryFunc(file *ast.File, name string) *ast.FuncDecl {
	for _, d := range file.Decls {
		if fn, ok := d.(*ast.FuncDecl); ok && fn.Name.Name == name {
			return fn
		}
	}
	return nil
}

func formatFile(fset *token.FileSet, file *ast.File) (string, error) {
	var buf bytes.Buffer
	if err := format.Node(&buf, fset, file); err != nil {
		return "", err
	}
	formatted, err := format.Source(buf.Bytes())
	if err != nil {
		return buf.String(), err
	}
	return string(formatted), nil
}

func cloneFile(f *ast.File) *ast.File {
	out := &ast.File{
		Name:  ast.NewIdent(f.Name.Name),
		Decls: make([]ast.Decl, len(f.Decls)),
	}
	for i, d := range f.Decls {
		out.Decls[i] = cloneDecl(d)
	}
	return out
}

func cloneDecl(d ast.Decl) ast.Decl {
	switch x := d.(type) {
	case *ast.FuncDecl:
		return cloneFuncDecl(x)
	case *ast.GenDecl:
		specs := make([]ast.Spec, len(x.Specs))
		for i, sp := range x.Specs {
			if vs, ok := sp.(*ast.ValueSpec); ok {
				names := make([]*ast.Ident, len(vs.Names))
				for j, n := range vs.Names {
					names[j] = ast.NewIdent(n.Name)
				}
				var vals []ast.Expr
				if len(vs.Values) > 0 {
					vals = make([]ast.Expr, len(vs.Values))
					for j, v := range vs.Values {
						vals[j] = cloneExpr(v)
					}
				}
				specs[i] = &ast.ValueSpec{Names: names, Type: cloneExpr(vs.Type), Values: vals}
			}
		}
		return &ast.GenDecl{Tok: x.Tok, Specs: specs}
	default:
		return d
	}
}

func cloneFuncDecl(fn *ast.FuncDecl) *ast.FuncDecl {
	return &ast.FuncDecl{
		Name: ast.NewIdent(fn.Name.Name),
		Type: &ast.FuncType{
			Params:  cloneFieldList(fn.Type.Params),
			Results: cloneFieldList(fn.Type.Results),
		},
		Body: cloneBlock(fn.Body),
	}
}

func cloneFieldList(fl *ast.FieldList) *ast.FieldList {
	if fl == nil {
		return nil
	}
	out := &ast.FieldList{List: make([]*ast.Field, len(fl.List))}
	for i, f := range fl.List {
		names := make([]*ast.Ident, len(f.Names))
		for j, n := range f.Names {
			names[j] = ast.NewIdent(n.Name)
		}
		out.List[i] = &ast.Field{Names: names, Type: cloneExpr(f.Type)}
	}
	return out
}

func cloneBlock(b *ast.BlockStmt) *ast.BlockStmt {
	if b == nil {
		return nil
	}
	out := &ast.BlockStmt{List: make([]ast.Stmt, len(b.List))}
	for i, s := range b.List {
		out.List[i] = cloneStmt(s)
	}
	return out
}

func cloneStmt(s ast.Stmt) ast.Stmt {
	if s == nil {
		return nil
	}
	switch x := s.(type) {
	case *ast.AssignStmt:
		lhs := make([]ast.Expr, len(x.Lhs))
		for i, e := range x.Lhs {
			lhs[i] = cloneExpr(e)
		}
		rhs := make([]ast.Expr, len(x.Rhs))
		for i, e := range x.Rhs {
			rhs[i] = cloneExpr(e)
		}
		return &ast.AssignStmt{Lhs: lhs, Tok: x.Tok, Rhs: rhs}
	case *ast.ExprStmt:
		return &ast.ExprStmt{X: cloneExpr(x.X)}
	case *ast.ReturnStmt:
		res := make([]ast.Expr, len(x.Results))
		for i, e := range x.Results {
			res[i] = cloneExpr(e)
		}
		return &ast.ReturnStmt{Results: res}
	case *ast.DeclStmt:
		return &ast.DeclStmt{Decl: cloneDecl(x.Decl)}
	case *ast.IfStmt:
		return &ast.IfStmt{
			Init: cloneStmt(x.Init),
			Cond: cloneExpr(x.Cond),
			Body: cloneBlock(x.Body),
			Else: cloneStmt(x.Else),
		}
	case *ast.BlockStmt:
		return cloneBlock(x)
	case *ast.ForStmt:
		return &ast.ForStmt{
			Init: cloneStmt(x.Init),
			Cond: cloneExpr(x.Cond),
			Post: cloneStmt(x.Post),
			Body: cloneBlock(x.Body),
		}
	case *ast.IncDecStmt:
		return &ast.IncDecStmt{X: cloneExpr(x.X), Tok: x.Tok}
	case *ast.BranchStmt:
		var lbl *ast.Ident
		if x.Label != nil {
			lbl = ast.NewIdent(x.Label.Name)
		}
		return &ast.BranchStmt{Tok: x.Tok, Label: lbl}
	default:
		return s
	}
}

func cloneExpr(e ast.Expr) ast.Expr {
	if e == nil {
		return nil
	}
	switch x := e.(type) {
	case *ast.Ident:
		return ast.NewIdent(x.Name)
	case *ast.BasicLit:
		return &ast.BasicLit{Kind: x.Kind, Value: x.Value}
	case *ast.BinaryExpr:
		return &ast.BinaryExpr{X: cloneExpr(x.X), Op: x.Op, Y: cloneExpr(x.Y)}
	case *ast.UnaryExpr:
		return &ast.UnaryExpr{Op: x.Op, X: cloneExpr(x.X)}
	case *ast.ParenExpr:
		return &ast.ParenExpr{X: cloneExpr(x.X)}
	case *ast.IndexExpr:
		return &ast.IndexExpr{X: cloneExpr(x.X), Index: cloneExpr(x.Index)}
	case *ast.SelectorExpr:
		return &ast.SelectorExpr{X: cloneExpr(x.X), Sel: ast.NewIdent(x.Sel.Name)}
	case *ast.StarExpr:
		return &ast.StarExpr{X: cloneExpr(x.X)}
	case *ast.ArrayType:
		return &ast.ArrayType{Len: cloneExpr(x.Len), Elt: cloneExpr(x.Elt)}
	case *ast.CallExpr:
		args := make([]ast.Expr, len(x.Args))
		for i, a := range x.Args {
			args[i] = cloneExpr(a)
		}
		return &ast.CallExpr{Fun: cloneExpr(x.Fun), Args: args}
	case *ast.CompositeLit:
		elts := make([]ast.Expr, len(x.Elts))
		for i, elt := range x.Elts {
			elts[i] = cloneExpr(elt)
		}
		return &ast.CompositeLit{Type: cloneExpr(x.Type), Elts: elts}
	default:
		return e
	}
}
