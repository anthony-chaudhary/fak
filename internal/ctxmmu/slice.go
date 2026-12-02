package ctxmmu

import (
	"bytes"
	"fmt"
	"go/ast"
	"go/format"
	"go/parser"
	"go/token"
	"strings"
)

const maxSliceLines = 150

// SliceGoSymbol extracts a bounded (<= 150 lines) AST context slice for the
// named Go function or method (e.g. "Run", "Service.Run", or "(*Service).Run").
// The slice contains the package clause, referenced type definitions, 1-hop
// callee skeletons (bodies elided), and the full target function.
func SliceGoSymbol(src []byte, symbol string) ([]byte, error) {
	symbol = strings.TrimSpace(symbol)
	if symbol == "" {
		return nil, fmt.Errorf("slice: empty symbol")
	}

	fset := token.NewFileSet()
	file, err := parser.ParseFile(fset, "", src, parser.ParseComments)
	if err != nil {
		return nil, fmt.Errorf("slice parse: %w", err)
	}

	typeDecls, funcDecls := collectFileDecls(file)
	target := findTargetFunc(funcDecls, symbol)
	if target == nil {
		return nil, fmt.Errorf("slice: symbol %q not found", symbol)
	}

	callees := findOneHopCallees(target, funcDecls)
	refTypes := collectReferencedTypes(target, callees, typeDecls)

	var calleeSkeletons []*ast.FuncDecl
	for _, fn := range callees {
		calleeSkeletons = append(calleeSkeletons, skeletonizeFuncDecl(fn))
	}

	out, err := renderBoundedSlice(file.Name, refTypes, calleeSkeletons, target, fset)
	if err != nil {
		return nil, err
	}
	return out, nil
}

type indexedType struct {
	name string
	spec *ast.TypeSpec
	doc  *ast.CommentGroup
}

func collectFileDecls(file *ast.File) (map[string]indexedType, []*ast.FuncDecl) {
	types := make(map[string]indexedType)
	var funcs []*ast.FuncDecl

	for _, decl := range file.Decls {
		switch d := decl.(type) {
		case *ast.GenDecl:
			if d.Tok != token.TYPE {
				continue
			}
			for _, s := range d.Specs {
				ts, ok := s.(*ast.TypeSpec)
				if !ok {
					continue
				}
				doc := ts.Doc
				if doc == nil && len(d.Specs) == 1 {
					doc = d.Doc
				}
				types[ts.Name.Name] = indexedType{
					name: ts.Name.Name,
					spec: ts,
					doc:  doc,
				}
			}
		case *ast.FuncDecl:
			funcs = append(funcs, d)
		}
	}
	return types, funcs
}

func normalizeRecvType(expr ast.Expr) string {
	switch t := expr.(type) {
	case *ast.StarExpr:
		return normalizeRecvType(t.X)
	case *ast.ParenExpr:
		return normalizeRecvType(t.X)
	case *ast.Ident:
		return t.Name
	case *ast.IndexExpr:
		return normalizeRecvType(t.X)
	case *ast.IndexListExpr:
		return normalizeRecvType(t.X)
	default:
		return ""
	}
}

func findTargetFunc(funcs []*ast.FuncDecl, symbol string) *ast.FuncDecl {
	wantRecv := ""
	wantName := symbol
	if idx := strings.LastIndex(symbol, "."); idx >= 0 {
		wantRecv = strings.Trim(symbol[:idx], "()* ")
		wantName = symbol[idx+1:]
	}

	for _, fn := range funcs {
		if fn.Name.Name != wantName {
			continue
		}
		if wantRecv == "" {
			return fn
		}
		if fn.Recv != nil && len(fn.Recv.List) > 0 {
			if normalizeRecvType(fn.Recv.List[0].Type) == wantRecv {
				return fn
			}
		}
	}
	return nil
}

func findOneHopCallees(target *ast.FuncDecl, funcs []*ast.FuncDecl) []*ast.FuncDecl {
	if target.Body == nil {
		return nil
	}

	targetRecvType := ""
	targetRecvVar := ""
	if target.Recv != nil && len(target.Recv.List) > 0 {
		targetRecvType = normalizeRecvType(target.Recv.List[0].Type)
		if len(target.Recv.List[0].Names) > 0 {
			targetRecvVar = target.Recv.List[0].Names[0].Name
		}
	}

	directCalls := make(map[string]bool)
	methodCalls := make(map[string]bool)
	sameRecvMethodCalls := make(map[string]bool)

	ast.Inspect(target.Body, func(n ast.Node) bool {
		call, ok := n.(*ast.CallExpr)
		if !ok {
			return true
		}
		switch fun := call.Fun.(type) {
		case *ast.Ident:
			directCalls[fun.Name] = true
		case *ast.SelectorExpr:
			if id, ok := fun.X.(*ast.Ident); ok && targetRecvVar != "" && id.Name == targetRecvVar {
				sameRecvMethodCalls[fun.Sel.Name] = true
			} else {
				methodCalls[fun.Sel.Name] = true
			}
		}
		return true
	})

	// Count method name occurrences to avoid ambiguous method matches.
	methodCounts := make(map[string]int)
	for _, fn := range funcs {
		if fn.Recv != nil {
			methodCounts[fn.Name.Name]++
		}
	}

	var callees []*ast.FuncDecl
	for _, fn := range funcs {
		if fn == target {
			continue
		}
		if fn.Recv == nil {
			if directCalls[fn.Name.Name] {
				callees = append(callees, fn)
			}
			continue
		}
		recvType := ""
		if len(fn.Recv.List) > 0 {
			recvType = normalizeRecvType(fn.Recv.List[0].Type)
		}
		if sameRecvMethodCalls[fn.Name.Name] && recvType == targetRecvType {
			callees = append(callees, fn)
			continue
		}
		if methodCalls[fn.Name.Name] && methodCounts[fn.Name.Name] == 1 {
			callees = append(callees, fn)
		}
	}
	return callees
}

func collectReferencedTypes(target *ast.FuncDecl, callees []*ast.FuncDecl, typeDecls map[string]indexedType) []indexedType {
	if len(typeDecls) == 0 {
		return nil
	}

	seen := make(map[string]bool)
	var queue []string

	enqueueIdents := func(node ast.Node) {
		if node == nil {
			return
		}
		ast.Inspect(node, func(n ast.Node) bool {
			id, ok := n.(*ast.Ident)
			if !ok {
				return true
			}
			if _, exists := typeDecls[id.Name]; exists && !seen[id.Name] {
				seen[id.Name] = true
				queue = append(queue, id.Name)
			}
			return true
		})
	}

	enqueueIdents(target)
	for _, c := range callees {
		if c.Recv != nil {
			enqueueIdents(c.Recv)
		}
		if c.Type != nil {
			enqueueIdents(c.Type)
		}
	}

	var ordered []indexedType
	for len(queue) > 0 {
		name := queue[0]
		queue = queue[1:]
		td := typeDecls[name]
		ordered = append(ordered, td)
		enqueueIdents(td.spec.Type)
	}
	return ordered
}

func skeletonizeFuncDecl(fn *ast.FuncDecl) *ast.FuncDecl {
	clone := *fn
	if fn.Body != nil {
		clone.Body = &ast.BlockStmt{
			Lbrace: fn.Body.Lbrace,
			Rbrace: fn.Body.Rbrace,
		}
	}
	return &clone
}

func renderSlice(pkgName *ast.Ident, types []indexedType, callees []*ast.FuncDecl, target *ast.FuncDecl, fset *token.FileSet) ([]byte, error) {
	var decls []ast.Decl
	for _, td := range types {
		specCopy := *td.spec
		specCopy.Doc = nil
		decls = append(decls, &ast.GenDecl{
			Doc:   td.doc,
			Tok:   token.TYPE,
			Specs: []ast.Spec{&specCopy},
		})
	}
	for _, c := range callees {
		decls = append(decls, c)
	}
	decls = append(decls, target)

	synthetic := &ast.File{
		Name:  pkgName,
		Decls: decls,
	}

	var buf bytes.Buffer
	if err := format.Node(&buf, fset, synthetic); err != nil {
		return nil, fmt.Errorf("slice format: %w", err)
	}
	if formatted, err := format.Source(buf.Bytes()); err == nil {
		return formatted, nil
	}
	return buf.Bytes(), nil
}

func sliceLineCount(b []byte) int {
	if len(b) == 0 {
		return 0
	}
	trimmed := bytes.TrimRight(b, "\n")
	return bytes.Count(trimmed, []byte{'\n'}) + 1
}

func renderBoundedSlice(pkgName *ast.Ident, types []indexedType, callees []*ast.FuncDecl, target *ast.FuncDecl, fset *token.FileSet) ([]byte, error) {
	curCallees := callees
	curTypes := types

	for {
		out, err := renderSlice(pkgName, curTypes, curCallees, target, fset)
		if err != nil {
			return nil, err
		}
		if sliceLineCount(out) <= maxSliceLines {
			return out, nil
		}
		if len(curCallees) > 0 {
			curCallees = curCallees[:len(curCallees)-1]
			continue
		}
		if len(curTypes) > 0 {
			curTypes = curTypes[:len(curTypes)-1]
			continue
		}
		// Target function alone exceeds maxSliceLines; truncate cleanly.
		lines := strings.Split(strings.TrimRight(string(out), "\n"), "\n")
		if len(lines) > maxSliceLines {
			lines = append(lines[:maxSliceLines-1], "// ... (truncated to 150 lines)")
		}
		return []byte(strings.Join(lines, "\n") + "\n"), nil
	}
}
