package magicnum

import (
	"go/ast"
	"go/token"
	"path/filepath"
	"strconv"
	"strings"
)

var benignLiterals = map[string]bool{
	"0":    true,
	"1":    true,
	"-1":   true,
	"2":    true,
	"10":   true,
	"100":  true,
	"1000": true,
	"1024": true,
	"60":   true,
	"24":   true,
	"3600": true,
	"0.0":  true,
	"1.0":  true,
	"-1.0": true,
}

var knownBinaryMagic = map[string]bool{
	"0x07230203":         true,
	"0x7230203":          true,
	"0x4d5f53665248425f": true,
	"0x4b50414b":         true,
	"0x7f454c46":         true,
	"0x46554747":         true,
	"0x504b0304":         true,
	"0x00004550":         true,
	"0x5a4d":             true,
}

var siScaleLiterals = map[string]bool{
	"1e3":        true,
	"1e6":        true,
	"1e9":        true,
	"1e12":       true,
	"1e-3":       true,
	"1e-6":       true,
	"1e-9":       true,
	"1e-12":      true,
	"1000.0":     true,
	"1000000":    true,
	"1000000.0":  true,
	"1000000000": true,
	"1024.0":     true,
	"1048576":    true,
	"1073741824": true,
}

var bitWidthValues = map[int64]bool{
	4:   true,
	8:   true,
	16:  true,
	32:  true,
	64:  true,
	128: true,
	256: true,
}

var strconvFuncs = map[string]bool{
	"ParseInt":    true,
	"ParseUint":   true,
	"ParseFloat":  true,
	"FormatInt":   true,
	"FormatUint":  true,
	"FormatFloat": true,
	"AppendInt":   true,
	"AppendUint":  true,
	"AppendFloat": true,
}

var fileModeFuncs = map[string]bool{
	"Chmod":     true,
	"OpenFile":  true,
	"Mkdir":     true,
	"MkdirAll":  true,
	"WriteFile": true,
	"FileMode":  true,
}

var timeDurationFuncs = map[string]bool{
	"Duration":     true,
	"After":        true,
	"Sleep":        true,
	"NewTimer":     true,
	"NewTicker":    true,
	"Tick":         true,
	"WithTimeout":  true,
	"WithDeadline": true,
}

var timeUnitNames = map[string]bool{
	"Nanosecond":  true,
	"Microsecond": true,
	"Millisecond": true,
	"Second":      true,
	"Minute":      true,
	"Hour":        true,
}

type literalCandidate struct {
	node    ast.Node
	pos     token.Pos
	raw     string
	norm    string
	kind    string
	path    []ast.Node
	isFloat bool
}

func extractFileFindings(fset *token.FileSet, file *ast.File, repo, pkg, relFile string) []Finding {
	var findings []Finding
	var stack []ast.Node
	fileBase := strings.ToLower(filepath.Base(relFile))

	ast.Inspect(file, func(n ast.Node) bool {
		if n == nil {
			if len(stack) > 0 {
				stack = stack[:len(stack)-1]
			}
			return false
		}

		if gd, ok := n.(*ast.GenDecl); ok && gd.Tok == token.CONST {
			return false
		}

		stack = append(stack, n)

		switch x := n.(type) {
		case *ast.UnaryExpr:
			if x.Op == token.SUB {
				if lit, ok := x.X.(*ast.BasicLit); ok && (lit.Kind == token.INT || lit.Kind == token.FLOAT) {
					raw := "-" + lit.Value
					cand := literalCandidate{
						node:    x,
						pos:     x.Pos(),
						raw:     raw,
						norm:    normalizeLiteral(raw),
						kind:    litKindString(lit.Kind),
						path:    append([]ast.Node(nil), stack...),
						isFloat: lit.Kind == token.FLOAT,
					}
					if f, ok := classifyCandidate(fset, cand, repo, pkg, relFile, fileBase); ok {
						findings = append(findings, f)
					}
					stack = stack[:len(stack)-1]
					return false
				}
			}
		case *ast.BasicLit:
			if x.Kind == token.INT || x.Kind == token.FLOAT {
				cand := literalCandidate{
					node:    x,
					pos:     x.Pos(),
					raw:     x.Value,
					norm:    normalizeLiteral(x.Value),
					kind:    litKindString(x.Kind),
					path:    append([]ast.Node(nil), stack...),
					isFloat: x.Kind == token.FLOAT,
				}
				if f, ok := classifyCandidate(fset, cand, repo, pkg, relFile, fileBase); ok {
					findings = append(findings, f)
				}
			}
		}

		return true
	})

	return findings
}

func normalizeLiteral(raw string) string {
	s := strings.ReplaceAll(raw, "_", "")
	return strings.ToLower(s)
}

func litKindString(k token.Token) string {
	if k == token.FLOAT {
		return "float"
	}
	return "int"
}

func classifyCandidate(fset *token.FileSet, cand literalCandidate, repo, pkg, relFile, fileBase string) (Finding, bool) {
	if isAllowlisted(cand, fileBase) {
		return Finding{}, false
	}

	ctxNames := collectContextNames(cand.path)
	cat := classifyCategory(cand, ctxNames)
	position := fset.Position(cand.pos)

	return Finding{
		Repo:     repo,
		Package:  pkg,
		File:     relFile,
		Line:     position.Line,
		Column:   position.Column,
		Literal:  cand.raw,
		Kind:     cand.kind,
		Category: cat,
		Context:  strings.Join(ctxNames, "."),
	}, true
}

func isAllowlisted(cand literalCandidate, fileBase string) bool {
	if benignLiterals[cand.norm] {
		return true
	}
	if knownBinaryMagic[cand.norm] {
		return true
	}
	if siScaleLiterals[cand.norm] {
		return true
	}
	if isBitShiftOrMask(cand) {
		return true
	}
	if isFileModeLiteral(cand) {
		return true
	}
	if isBucketBoundariesSlice(cand.path) {
		return true
	}
	if isStrconvLiteral(cand.path) {
		return true
	}
	if isHTTPStatusLiteral(cand) {
		return true
	}
	if isSIMDUnrollLiteral(cand, fileBase) {
		return true
	}
	return false
}

func isBitShiftOrMask(cand literalCandidate) bool {
	if len(cand.path) < 2 {
		return false
	}
	parent := cand.path[len(cand.path)-2]
	switch p := parent.(type) {
	case *ast.BinaryExpr:
		if p.Op == token.SHL || p.Op == token.SHR {
			if p.Y == cand.node {
				return true
			}
		}
		if p.Op == token.AND || p.Op == token.OR || p.Op == token.XOR || p.Op == token.AND_NOT {
			if strings.HasPrefix(cand.norm, "0x") {
				return true
			}
			if val, ok := parseIntValue(cand.norm); ok && bitWidthValues[val] {
				return true
			}
		}
	case *ast.AssignStmt:
		if p.Tok == token.SHL_ASSIGN || p.Tok == token.SHR_ASSIGN {
			for _, rhs := range p.Rhs {
				if rhs == cand.node {
					return true
				}
			}
		}
		if p.Tok == token.AND_ASSIGN || p.Tok == token.OR_ASSIGN || p.Tok == token.XOR_ASSIGN || p.Tok == token.AND_NOT_ASSIGN {
			if strings.HasPrefix(cand.norm, "0x") {
				return true
			}
		}
	}
	return false
}

func isFileModeLiteral(cand literalCandidate) bool {
	if !cand.isFloat {
		if strings.HasPrefix(cand.norm, "0o") {
			return true
		}
		if len(cand.norm) >= 4 && cand.norm[0] == '0' && cand.norm[1] >= '0' && cand.norm[1] <= '7' {
			allOctal := true
			for i := 1; i < len(cand.norm); i++ {
				if cand.norm[i] < '0' || cand.norm[i] > '7' {
					allOctal = false
					break
				}
			}
			if allOctal {
				return true
			}
		}
	}
	for i := len(cand.path) - 2; i >= 0; i-- {
		if call, ok := cand.path[i].(*ast.CallExpr); ok {
			_, sel := callPkgAndName(call)
			if fileModeFuncs[sel] {
				return true
			}
		}
	}
	return false
}

func isBucketBoundariesSlice(path []ast.Node) bool {
	hasComposite := false
	for i := len(path) - 2; i >= 0; i-- {
		switch n := path[i].(type) {
		case *ast.CompositeLit:
			hasComposite = true
		case *ast.KeyValueExpr:
			if hasComposite {
				if id, ok := n.Key.(*ast.Ident); ok && strings.Contains(strings.ToLower(id.Name), "bucketboundaries") {
					return true
				}
			}
		case *ast.ValueSpec:
			if hasComposite {
				for _, name := range n.Names {
					if strings.Contains(strings.ToLower(name.Name), "bucketboundaries") {
						return true
					}
				}
			}
		case *ast.AssignStmt:
			if hasComposite {
				for _, lhs := range n.Lhs {
					if exprContainsSubstr(lhs, "bucketboundaries") {
						return true
					}
				}
			}
		}
	}
	return false
}

func isStrconvLiteral(path []ast.Node) bool {
	for i := len(path) - 2; i >= 0; i-- {
		if call, ok := path[i].(*ast.CallExpr); ok {
			pkgName, fnName := callPkgAndName(call)
			if pkgName == "strconv" && strconvFuncs[fnName] {
				return true
			}
		}
	}
	return false
}

func isHTTPStatusLiteral(cand literalCandidate) bool {
	if cand.isFloat {
		return false
	}
	val, ok := parseIntValue(cand.norm)
	if !ok || val < 200 || val > 599 {
		return false
	}
	for i := len(cand.path) - 2; i >= 0; i-- {
		switch n := cand.path[i].(type) {
		case *ast.CallExpr:
			pkgName, fnName := callPkgAndName(n)
			lowFn := strings.ToLower(fnName)
			if pkgName == "http" || pkgName == "httptest" || lowFn == "writeheader" || strings.Contains(lowFn, "status") {
				return true
			}
		case *ast.KeyValueExpr:
			if id, ok := n.Key.(*ast.Ident); ok {
				low := strings.ToLower(id.Name)
				if strings.Contains(low, "status") || low == "code" {
					return true
				}
			}
		case *ast.AssignStmt:
			for _, lhs := range n.Lhs {
				if exprContainsSubstr(lhs, "status") {
					return true
				}
			}
		case *ast.BinaryExpr:
			if exprContainsSubstr(n.X, "status") || exprContainsSubstr(n.Y, "status") ||
				exprContainsSubstr(n.X, "code") || exprContainsSubstr(n.Y, "code") {
				return true
			}
		}
	}
	return false
}

func isSIMDUnrollLiteral(cand literalCandidate, fileBase string) bool {
	if cand.isFloat {
		return false
	}
	if !strings.Contains(fileBase, "_simd") && !strings.Contains(fileBase, "avx") && !strings.Contains(fileBase, "devicecopy") {
		return false
	}
	val, ok := parseIntValue(cand.norm)
	if !ok || val < 0 || val > 64 {
		return false
	}
	return true
}

func parseIntValue(norm string) (int64, bool) {
	v, err := strconv.ParseInt(norm, 0, 64)
	if err != nil {
		return 0, false
	}
	return v, true
}

func classifyCategory(cand literalCandidate, ctxNames []string) Category {
	if isTimeoutDurationContext(cand.path, ctxNames) {
		return CategoryTimeoutDuration
	}
	if hasAnyKeyword(ctxNames, []string{"retry", "retries", "backoff", "attempt", "attempts", "jitter", "cooldown"}) {
		return CategoryRetryBackoff
	}
	if hasAnyKeyword(ctxNames, []string{"port", "listen", "dial", "addr", "tcp", "udp", "grpc", "subnet", "cidr", "mtu", "socket", "endpoint"}) {
		return CategoryPortNetwork
	}
	if isMakeCapacityCall(cand) || hasAnyKeyword(ctxNames, []string{
		"cap", "capacity", "budget", "limit", "max", "min", "size", "pool",
		"buffer", "buf", "queue", "batch", "shard", "worker", "concurrency",
		"token", "window", "cache", "evict", "quota", "page", "chunk", "ring",
		"slot", "depth", "bytes", "alloc", "reserve", "headroom",
	}) {
		return CategoryCapacityBudget
	}
	if hasAnyKeyword(ctxNames, []string{
		"threshold", "weight", "ratio", "score", "pct", "percent", "pressure",
		"factor", "alpha", "beta", "gamma", "epsilon", "tolerance", "slack",
		"margin", "confidence", "quantile", "percentile", "watermark", "floor",
		"ceiling", "prob", "rate", "decay", "ema", "slope",
	}) {
		return CategoryThresholdWeight
	}
	if cand.isFloat && isComparisonExpr(cand.path) {
		return CategoryThresholdWeight
	}
	return CategoryOtherMagic
}

func isTimeoutDurationContext(path []ast.Node, ctxNames []string) bool {
	for i := len(path) - 2; i >= 0; i-- {
		switch n := path[i].(type) {
		case *ast.BinaryExpr:
			if n.Op == token.MUL {
				if isTimeSelector(n.X) || isTimeSelector(n.Y) {
					return true
				}
			}
		case *ast.CallExpr:
			pkgName, fnName := callPkgAndName(n)
			if (pkgName == "time" || pkgName == "context") && timeDurationFuncs[fnName] {
				return true
			}
		}
	}
	for _, name := range ctxNames {
		if hasTimeoutSuffix(name) {
			return true
		}
	}
	return false
}

func isTimeSelector(expr ast.Expr) bool {
	sel, ok := expr.(*ast.SelectorExpr)
	if !ok {
		return false
	}
	id, ok := sel.X.(*ast.Ident)
	if !ok {
		return false
	}
	return id.Name == "time" && timeUnitNames[sel.Sel.Name]
}

func hasTimeoutSuffix(ident string) bool {
	low := strings.ToLower(ident)
	suffixes := []string{"timeout", "deadline", "ttl", "delay", "interval"}
	for _, s := range suffixes {
		if low == s || strings.HasSuffix(low, s) || strings.HasSuffix(low, "_"+s) {
			return true
		}
	}
	return false
}

func isMakeCapacityCall(cand literalCandidate) bool {
	if cand.isFloat || len(cand.path) < 2 {
		return false
	}
	call, ok := cand.path[len(cand.path)-2].(*ast.CallExpr)
	if !ok {
		return false
	}
	id, ok := call.Fun.(*ast.Ident)
	return ok && id.Name == "make"
}

func isComparisonExpr(path []ast.Node) bool {
	if len(path) < 2 {
		return false
	}
	be, ok := path[len(path)-2].(*ast.BinaryExpr)
	if !ok {
		return false
	}
	switch be.Op {
	case token.LSS, token.LEQ, token.GTR, token.GEQ:
		return true
	}
	return false
}

func hasAnyKeyword(names []string, keywords []string) bool {
	for _, name := range names {
		low := strings.ToLower(name)
		for _, kw := range keywords {
			if strings.Contains(low, kw) {
				return true
			}
		}
	}
	return false
}

func collectContextNames(path []ast.Node) []string {
	var names []string
	seen := make(map[string]bool)
	add := func(s string) {
		if s == "" || s == "_" || seen[s] {
			return
		}
		seen[s] = true
		names = append(names, s)
	}

	for i := len(path) - 2; i >= 0; i-- {
		switch n := path[i].(type) {
		case *ast.KeyValueExpr:
			if id, ok := n.Key.(*ast.Ident); ok {
				add(id.Name)
			}
		case *ast.ValueSpec:
			for _, id := range n.Names {
				add(id.Name)
			}
		case *ast.AssignStmt:
			for _, lhs := range n.Lhs {
				addExprIdent(lhs, add)
			}
		case *ast.CallExpr:
			pkgName, fnName := callPkgAndName(n)
			if pkgName != "" && fnName != "" {
				add(pkgName + "." + fnName)
			} else if fnName != "" {
				add(fnName)
			}
		case *ast.BinaryExpr:
			addExprIdent(n.X, add)
			addExprIdent(n.Y, add)
		case *ast.FuncDecl:
			add(n.Name.Name)
		}
	}
	return names
}

func addExprIdent(expr ast.Expr, add func(string)) {
	switch e := expr.(type) {
	case *ast.Ident:
		add(e.Name)
	case *ast.SelectorExpr:
		add(e.Sel.Name)
	}
}

func callPkgAndName(call *ast.CallExpr) (string, string) {
	switch fn := call.Fun.(type) {
	case *ast.Ident:
		return "", fn.Name
	case *ast.SelectorExpr:
		if id, ok := fn.X.(*ast.Ident); ok {
			return id.Name, fn.Sel.Name
		}
		return "", fn.Sel.Name
	}
	return "", ""
}

func exprContainsSubstr(expr ast.Expr, substr string) bool {
	lowSub := strings.ToLower(substr)
	switch e := expr.(type) {
	case *ast.Ident:
		return strings.Contains(strings.ToLower(e.Name), lowSub)
	case *ast.SelectorExpr:
		return strings.Contains(strings.ToLower(e.Sel.Name), lowSub) || exprContainsSubstr(e.X, substr)
	}
	return false
}
