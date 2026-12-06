package opt

import (
	"bytes"
	"errors"
	"fmt"
	"go/ast"
	"go/format"
	"go/token"
	"sort"

	"github.com/anthony-chaudhary/fak/internal/compute/gokernel"
)

var (
	ErrNotFusable            = errors.New("opt: kernels are not eligible for elementwise fusion")
	ErrIncompatibleBounds    = errors.New("opt: producer and consumer have incompatible index bounds")
	ErrCrossThreadDataRace   = errors.New("opt: fusion rejected due to cross-thread data dependency")
	ErrAmbiguousIntermediate = errors.New("opt: cannot determine intermediate buffer between producer and consumer")
	ErrParamTypeConflict     = errors.New("opt: incompatible parameter types between producer and consumer")
	ErrHelperConflict        = errors.New("opt: conflicting helper function definitions between producer and consumer")
)

type FuseOptions struct {
	FusedName      string
	ProducerOutput string
	ConsumerInput  string
	Constants      map[string]any
}

type FuseResult struct {
	IR                *gokernel.KernelIR
	Source            string
	EliminatedBuffers []string
	StageNames        []string
	SpecializedParams []string
	FoldedExpressions int
}

func FuseChain(stages []*gokernel.KernelIR, opts FuseOptions) (*FuseResult, error) {
	if len(stages) < 2 {
		return nil, fmt.Errorf("%w: FuseChain requires at least 2 stages, got %d", ErrNotFusable, len(stages))
	}
	cur := stages[0]
	var eliminated []string
	stageNames := []string{cur.Name}

	for i := 1; i < len(stages); i++ {
		stepOpts := FuseOptions{}
		if i == 1 {
			stepOpts.ProducerOutput = opts.ProducerOutput
			stepOpts.ConsumerInput = opts.ConsumerInput
		}
		if i == len(stages)-1 && opts.FusedName != "" {
			stepOpts.FusedName = opts.FusedName
		}
		res, err := FusePair(cur, stages[i], stepOpts)
		if err != nil {
			return nil, fmt.Errorf("opt: stage %d (%s -> %s): %w", i, cur.Name, stages[i].Name, err)
		}
		cur = res.IR
		eliminated = append(eliminated, res.EliminatedBuffers...)
		stageNames = append(stageNames, stages[i].Name)
	}

	finalSrc, err := formatFile(token.NewFileSet(), cur.File)
	if err != nil {
		return nil, err
	}
	var specParams []string
	var folded int
	if len(opts.Constants) > 0 {
		specRes, err := SpecializeConstants(cur, opts.Constants)
		if err != nil {
			return nil, err
		}
		cur = specRes.IR
		finalSrc = specRes.Source
		specParams = specRes.EliminatedParams
		folded = specRes.FoldedExpressions
	}

	return &FuseResult{
		IR:                cur,
		Source:            finalSrc,
		EliminatedBuffers: eliminated,
		StageNames:        stageNames,
		SpecializedParams: specParams,
		FoldedExpressions: folded,
	}, nil
}

func FusePair(producer, consumer *gokernel.KernelIR, opts FuseOptions) (*FuseResult, error) {
	if producer == nil || consumer == nil || producer.FuncDecl == nil || consumer.FuncDecl == nil {
		return nil, ErrNilKernel
	}
	if producer.UsesVector4 || consumer.UsesVector4 {
		return nil, fmt.Errorf("%w: fuse scalar kernels before vectorization", ErrNotFusable)
	}

	prodPat := detectGridPattern(producer, producer.FuncDecl.Body.List)
	if prodPat == nil {
		return nil, fmt.Errorf("%w: producer %q is not a grid-indexed elementwise kernel", ErrNotFusable, producer.Name)
	}
	consPat := detectGridPattern(consumer, consumer.FuncDecl.Body.List)
	if consPat == nil {
		return nil, fmt.Errorf("%w: consumer %q is not a grid-indexed elementwise kernel", ErrNotFusable, consumer.Name)
	}

	if !boundsCompatible(prodPat.boundExpr, consPat.boundExpr) {
		return nil, fmt.Errorf("%w: producer bound %q != consumer bound %q", ErrIncompatibleBounds, exprString(prodPat.boundExpr), exprString(consPat.boundExpr))
	}

	prodSlices := collectFloat32SliceParams(producer)
	consSlices := collectFloat32SliceParams(consumer)

	prodAccess, prodBadSlice, err := inspectFuseAccesses(prodPat.body, prodPat.idxVar, prodSlices)
	if err != nil {
		return nil, fmt.Errorf("%w: producer %q (%s): %v", ErrCrossThreadDataRace, producer.Name, prodBadSlice, err)
	}
	consAccess, consBadSlice, err := inspectFuseAccesses(consPat.body, consPat.idxVar, consSlices)
	if err != nil {
		return nil, fmt.Errorf("%w: consumer %q (%s): %v", ErrCrossThreadDataRace, consumer.Name, consBadSlice, err)
	}

	prodOut, consIn, err := resolveIntermediate(producer, consumer, prodAccess, consAccess, opts.ProducerOutput, opts.ConsumerInput)
	if err != nil {
		return nil, err
	}

	if consAccess[consIn].writes > 0 {
		return nil, fmt.Errorf("%w: consumer writes to intermediate buffer %q", ErrNotFusable, consIn)
	}

	mergedParams, err := mergeKernelParams(producer, consumer, prodOut, consIn)
	if err != nil {
		return nil, err
	}

	mergedHelpers, err := mergeHelpers(producer, consumer)
	if err != nil {
		return nil, err
	}

	regName := uniqueFusedRegName(prodPat.body, consPat.body, prodOut)

	prodBody := make([]ast.Stmt, 0, len(prodPat.body))
	prodLocals := collectBodyLocals(prodPat.body)
	prodRename := make(map[string]ast.Expr, len(prodLocals))
	for name := range prodLocals {
		prodRename[name] = ast.NewIdent("_p_" + name)
	}
	for _, s := range prodPat.body {
		cl := cloneStmt(s)
		renameLocalsInStmt(cl, prodRename)
		rewriteSliceElemToScalar(cl, prodOut, prodPat.idxVar, regName)
		prodBody = append(prodBody, cl)
	}

	consBody := make([]ast.Stmt, 0, len(consPat.body))
	consLocals := collectBodyLocals(consPat.body)
	consRename := make(map[string]ast.Expr, len(consLocals)+1)
	for name := range consLocals {
		consRename[name] = ast.NewIdent("_c_" + name)
	}
	if consPat.idxVar != prodPat.idxVar {
		consRename[consPat.idxVar] = ast.NewIdent(prodPat.idxVar)
	}
	for _, s := range consPat.body {
		cl := cloneStmt(s)
		renameLocalsInStmt(cl, consRename)
		rewriteSliceElemToScalar(cl, consIn, prodPat.idxVar, regName)
		consBody = append(consBody, cl)
	}

	fusedIfBody := make([]ast.Stmt, 0, 1+len(prodBody)+len(consBody))
	fusedIfBody = append(fusedIfBody, &ast.DeclStmt{
		Decl: &ast.GenDecl{
			Tok: token.VAR,
			Specs: []ast.Spec{
				&ast.ValueSpec{
					Names: []*ast.Ident{ast.NewIdent(regName)},
					Type:  ast.NewIdent("float32"),
				},
			},
		},
	})
	fusedIfBody = append(fusedIfBody, prodBody...)
	fusedIfBody = append(fusedIfBody, consBody...)

	fusedName := opts.FusedName
	if fusedName == "" {
		fusedName = "Fused" + producer.Name + consumer.Name
	}

	initStmt := cloneStmt(producer.FuncDecl.Body.List[prodPat.initStmtIdx])
	entryDecl := &ast.FuncDecl{
		Name: ast.NewIdent(fusedName),
		Type: &ast.FuncType{
			Params: mergedParams,
		},
		Body: &ast.BlockStmt{
			List: []ast.Stmt{
				initStmt,
				&ast.IfStmt{
					Cond: &ast.BinaryExpr{
						X:  ast.NewIdent(prodPat.idxVar),
						Op: token.LSS,
						Y:  cloneExpr(prodPat.boundExpr),
					},
					Body: &ast.BlockStmt{List: fusedIfBody},
				},
			},
		},
	}

	decls := make([]ast.Decl, 0, len(mergedHelpers)+1)
	for _, h := range mergedHelpers {
		decls = append(decls, h)
	}
	decls = append(decls, entryDecl)

	pkgName := producer.PackageName
	if pkgName == "" {
		pkgName = "kernel"
	}
	fusedFile := &ast.File{
		Name:  ast.NewIdent(pkgName),
		Decls: decls,
	}

	src, err := formatFile(token.NewFileSet(), fusedFile)
	if err != nil {
		return nil, err
	}
	parsed, err := gokernel.ParseAndValidate(src)
	if err != nil {
		return nil, fmt.Errorf("opt: fused kernel failed validation: %w\n%s", err, src)
	}

	var specParams []string
	var folded int
	if len(opts.Constants) > 0 {
		specRes, err := SpecializeConstants(parsed, opts.Constants)
		if err != nil {
			return nil, err
		}
		parsed = specRes.IR
		src = specRes.Source
		specParams = specRes.EliminatedParams
		folded = specRes.FoldedExpressions
	}

	return &FuseResult{
		IR:                parsed,
		Source:            src,
		EliminatedBuffers: []string{prodOut},
		StageNames:        []string{producer.Name, consumer.Name},
		SpecializedParams: specParams,
		FoldedExpressions: folded,
	}, nil
}

func boundsCompatible(a, b ast.Expr) bool {
	if ua, oka := extractUint32Const(a); oka {
		if ub, okb := extractUint32Const(b); okb {
			return ua == ub
		}
	}
	return exprString(a) == exprString(b)
}

func exprString(e ast.Expr) string {
	var buf bytes.Buffer
	_ = format.Node(&buf, token.NewFileSet(), e)
	return buf.String()
}

func inspectFuseAccesses(body []ast.Stmt, idxVar string, slices map[string]bool) (map[string]*sliceAccessInfo, string, error) {
	accesses := make(map[string]*sliceAccessInfo)
	getInfo := func(name string) *sliceAccessInfo {
		info := accesses[name]
		if info == nil {
			info = &sliceAccessInfo{}
			accesses[name] = info
		}
		return info
	}

	var badSlice string
	var firstErr error

	var walkExpr func(e ast.Expr, isWrite bool)
	walkExpr = func(e ast.Expr, isWrite bool) {
		if firstErr != nil || e == nil {
			return
		}
		switch x := e.(type) {
		case *ast.IndexExpr:
			if base, ok := x.X.(*ast.Ident); ok && slices[base.Name] {
				info := getInfo(base.Name)
				if idx, ok := x.Index.(*ast.Ident); ok && idx.Name == idxVar {
					if isWrite {
						info.writes++
					} else {
						info.reads++
					}
				} else {
					info.nonUnitAccess = true
					badSlice = base.Name
					firstErr = fmt.Errorf("non-local index %q on slice %q", exprString(x.Index), base.Name)
				}
				return
			}
			walkExpr(x.X, false)
			walkExpr(x.Index, false)
		case *ast.BinaryExpr:
			walkExpr(x.X, false)
			walkExpr(x.Y, false)
		case *ast.UnaryExpr:
			walkExpr(x.X, false)
		case *ast.ParenExpr:
			walkExpr(x.X, false)
		case *ast.CallExpr:
			for _, arg := range x.Args {
				walkExpr(arg, false)
			}
		case *ast.SelectorExpr:
			walkExpr(x.X, false)
		case *ast.StarExpr:
			walkExpr(x.X, false)
		}
	}

	var walkStmt func(s ast.Stmt)
	walkStmt = func(s ast.Stmt) {
		if firstErr != nil || s == nil {
			return
		}
		switch x := s.(type) {
		case *ast.AssignStmt:
			for _, rhs := range x.Rhs {
				walkExpr(rhs, false)
			}
			for _, lhs := range x.Lhs {
				if x.Tok != token.ASSIGN && x.Tok != token.DEFINE {
					walkExpr(lhs, false)
				}
				walkExpr(lhs, true)
			}
		case *ast.ExprStmt:
			walkExpr(x.X, false)
		case *ast.DeclStmt:
			if gd, ok := x.Decl.(*ast.GenDecl); ok {
				for _, spec := range gd.Specs {
					if vs, ok := spec.(*ast.ValueSpec); ok {
						for _, v := range vs.Values {
							walkExpr(v, false)
						}
					}
				}
			}
		case *ast.IfStmt:
			walkStmt(x.Init)
			walkExpr(x.Cond, false)
			for _, bs := range x.Body.List {
				walkStmt(bs)
			}
			walkStmt(x.Else)
		case *ast.BlockStmt:
			for _, bs := range x.List {
				walkStmt(bs)
			}
		case *ast.ForStmt:
			walkStmt(x.Init)
			walkExpr(x.Cond, false)
			walkStmt(x.Post)
			for _, bs := range x.Body.List {
				walkStmt(bs)
			}
		case *ast.IncDecStmt:
			walkExpr(x.X, false)
			walkExpr(x.X, true)
		}
	}

	for _, s := range body {
		walkStmt(s)
		if firstErr != nil {
			return nil, badSlice, firstErr
		}
	}
	return accesses, "", nil
}

func resolveIntermediate(producer, consumer *gokernel.KernelIR, prodAccess, consAccess map[string]*sliceAccessInfo, wantProdOut, wantConsIn string) (string, string, error) {
	prodOut := wantProdOut
	if prodOut == "" {
		var written []string
		for _, p := range producer.Params {
			if info := prodAccess[p.Name]; info != nil && info.writes > 0 {
				written = append(written, p.Name)
			}
		}
		if len(written) != 1 {
			return "", "", fmt.Errorf("%w: producer %q writes %d buffers (%v)", ErrAmbiguousIntermediate, producer.Name, len(written), written)
		}
		prodOut = written[0]
	} else {
		if info := prodAccess[prodOut]; info == nil || info.writes == 0 {
			return "", "", fmt.Errorf("%w: producer %q does not write %q", ErrAmbiguousIntermediate, producer.Name, prodOut)
		}
	}

	consIn := wantConsIn
	if consIn == "" {
		if info := consAccess[prodOut]; info != nil && info.reads > 0 {
			consIn = prodOut
		} else {
			var readOnly []string
			for _, p := range consumer.Params {
				if info := consAccess[p.Name]; info != nil && info.reads > 0 && info.writes == 0 {
					readOnly = append(readOnly, p.Name)
				}
			}
			if len(readOnly) != 1 {
				return "", "", fmt.Errorf("%w: consumer %q has %d candidate input buffers (%v) for producer output %q", ErrAmbiguousIntermediate, consumer.Name, len(readOnly), readOnly, prodOut)
			}
			consIn = readOnly[0]
		}
	} else {
		if info := consAccess[consIn]; info == nil || info.reads == 0 {
			return "", "", fmt.Errorf("%w: consumer %q does not read %q", ErrAmbiguousIntermediate, consumer.Name, consIn)
		}
	}

	return prodOut, consIn, nil
}

func mergeKernelParams(producer, consumer *gokernel.KernelIR, dropProd, dropCons string) (*ast.FieldList, error) {
	seen := make(map[string]gokernel.KernelParam)
	out := &ast.FieldList{}

	prodFields := extractParamFields(producer.FuncDecl.Type.Params)
	consFields := extractParamFields(consumer.FuncDecl.Type.Params)

	addFrom := func(ir *gokernel.KernelIR, fields map[string]ast.Expr, drop string) error {
		for _, p := range ir.Params {
			if p.Name == drop {
				continue
			}
			if prev, exists := seen[p.Name]; exists {
				if prev.Kind != p.Kind || prev.TypeName != p.TypeName {
					return fmt.Errorf("%w: param %q is %s in %s vs %s in %s", ErrParamTypeConflict, p.Name, prev.TypeName, producer.Name, p.TypeName, consumer.Name)
				}
				continue
			}
			seen[p.Name] = p
			out.List = append(out.List, &ast.Field{
				Names: []*ast.Ident{ast.NewIdent(p.Name)},
				Type:  cloneExpr(fields[p.Name]),
			})
		}
		return nil
	}

	if err := addFrom(producer, prodFields, dropProd); err != nil {
		return nil, err
	}
	if err := addFrom(consumer, consFields, dropCons); err != nil {
		return nil, err
	}
	return out, nil
}

func extractParamFields(fl *ast.FieldList) map[string]ast.Expr {
	m := make(map[string]ast.Expr)
	if fl == nil {
		return m
	}
	for _, f := range fl.List {
		for _, n := range f.Names {
			m[n.Name] = f.Type
		}
	}
	return m
}

func mergeHelpers(producer, consumer *gokernel.KernelIR) ([]*ast.FuncDecl, error) {
	byName := make(map[string]*ast.FuncDecl)
	srcByName := make(map[string]string)

	addHelpers := func(helpers map[string]*ast.FuncDecl) error {
		names := make([]string, 0, len(helpers))
		for k := range helpers {
			names = append(names, k)
		}
		sort.Strings(names)
		for _, name := range names {
			h := cloneFuncDecl(helpers[name])
			var buf bytes.Buffer
			_ = format.Node(&buf, token.NewFileSet(), h)
			s := buf.String()
			if prev, exists := srcByName[name]; exists {
				if prev != s {
					return fmt.Errorf("%w: helper %q differs between producer and consumer", ErrHelperConflict, name)
				}
				continue
			}
			byName[name] = h
			srcByName[name] = s
		}
		return nil
	}

	if err := addHelpers(producer.Helpers); err != nil {
		return nil, err
	}
	if err := addHelpers(consumer.Helpers); err != nil {
		return nil, err
	}

	names := make([]string, 0, len(byName))
	for k := range byName {
		names = append(names, k)
	}
	sort.Strings(names)
	res := make([]*ast.FuncDecl, 0, len(names))
	for _, k := range names {
		res = append(res, byName[k])
	}
	return res, nil
}

func uniqueFusedRegName(prodBody, consBody []ast.Stmt, base string) string {
	used := make(map[string]bool)
	collect := func(stmts []ast.Stmt) {
		for _, s := range stmts {
			ast.Inspect(s, func(n ast.Node) bool {
				if id, ok := n.(*ast.Ident); ok {
					used[id.Name] = true
				}
				return true
			})
		}
	}
	collect(prodBody)
	collect(consBody)

	cand := "_fused_" + base
	if !used[cand] {
		return cand
	}
	for i := 1; ; i++ {
		c := fmt.Sprintf("_fused_%s_%d", base, i)
		if !used[c] {
			return c
		}
	}
}

func collectBodyLocals(stmts []ast.Stmt) map[string]bool {
	locals := make(map[string]bool)
	var walk func(s ast.Stmt)
	walk = func(s ast.Stmt) {
		if s == nil {
			return
		}
		switch x := s.(type) {
		case *ast.AssignStmt:
			if x.Tok == token.DEFINE {
				for _, lhs := range x.Lhs {
					if id, ok := lhs.(*ast.Ident); ok && id.Name != "_" {
						locals[id.Name] = true
					}
				}
			}
		case *ast.DeclStmt:
			if gd, ok := x.Decl.(*ast.GenDecl); ok {
				for _, sp := range gd.Specs {
					if vs, ok := sp.(*ast.ValueSpec); ok {
						for _, n := range vs.Names {
							if n.Name != "_" {
								locals[n.Name] = true
							}
						}
					}
				}
			}
		case *ast.IfStmt:
			walk(x.Init)
			for _, bs := range x.Body.List {
				walk(bs)
			}
			walk(x.Else)
		case *ast.BlockStmt:
			for _, bs := range x.List {
				walk(bs)
			}
		case *ast.ForStmt:
			walk(x.Init)
			for _, bs := range x.Body.List {
				walk(bs)
			}
		}
	}
	for _, s := range stmts {
		walk(s)
	}
	return locals
}

func renameLocalsInStmt(s ast.Stmt, rename map[string]ast.Expr) {
	if s == nil || len(rename) == 0 {
		return
	}
	switch x := s.(type) {
	case *ast.AssignStmt:
		for i, lhs := range x.Lhs {
			x.Lhs[i] = substExpr(lhs, rename)
		}
		for i, rhs := range x.Rhs {
			x.Rhs[i] = substExpr(rhs, rename)
		}
	case *ast.DeclStmt:
		if gd, ok := x.Decl.(*ast.GenDecl); ok {
			for _, sp := range gd.Specs {
				if vs, ok := sp.(*ast.ValueSpec); ok {
					for i, n := range vs.Names {
						if repl, ok := rename[n.Name]; ok {
							if rid, ok := repl.(*ast.Ident); ok {
								vs.Names[i] = ast.NewIdent(rid.Name)
							}
						}
					}
					for i, v := range vs.Values {
						vs.Values[i] = substExpr(v, rename)
					}
				}
			}
		}
	case *ast.ExprStmt:
		x.X = substExpr(x.X, rename)
	case *ast.IfStmt:
		renameLocalsInStmt(x.Init, rename)
		x.Cond = substExpr(x.Cond, rename)
		for _, bs := range x.Body.List {
			renameLocalsInStmt(bs, rename)
		}
		renameLocalsInStmt(x.Else, rename)
	case *ast.BlockStmt:
		for _, bs := range x.List {
			renameLocalsInStmt(bs, rename)
		}
	case *ast.ForStmt:
		renameLocalsInStmt(x.Init, rename)
		x.Cond = substExpr(x.Cond, rename)
		renameLocalsInStmt(x.Post, rename)
		for _, bs := range x.Body.List {
			renameLocalsInStmt(bs, rename)
		}
	case *ast.IncDecStmt:
		x.X = substExpr(x.X, rename)
	}
}

func rewriteSliceElemToScalar(s ast.Stmt, sliceName, idxVar, scalarName string) {
	var rwExpr func(e ast.Expr) ast.Expr
	rwExpr = func(e ast.Expr) ast.Expr {
		if e == nil {
			return nil
		}
		switch x := e.(type) {
		case *ast.IndexExpr:
			if base, ok := x.X.(*ast.Ident); ok && base.Name == sliceName {
				if idx, ok := x.Index.(*ast.Ident); ok && idx.Name == idxVar {
					return ast.NewIdent(scalarName)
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
				for _, sp := range gd.Specs {
					if vs, ok := sp.(*ast.ValueSpec); ok {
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
