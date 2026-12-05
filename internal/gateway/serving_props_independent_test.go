package gateway

import (
	"encoding/json"
	"go/ast"
	"go/parser"
	"go/token"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"strconv"
	"strings"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/cacheobs"
	"github.com/anthony-chaudhary/fak/pkg/gatewayauth"
)

func indPropsFields(t *testing.T, body []byte) map[string]json.RawMessage {
	t.Helper()
	var out map[string]json.RawMessage
	if err := json.Unmarshal(body, &out); err != nil {
		t.Fatalf("decode /props body: %v\n--- body ---\n%s", err, body)
	}
	return out
}

func indPropsGet(t *testing.T, srv *Server) (int, []byte) {
	t.Helper()
	rec := httptest.NewRecorder()
	srv.handleProps(rec, httptest.NewRequest(http.MethodGet, "/props", nil))
	return rec.Code, rec.Body.Bytes()
}

func indSlotsGet(t *testing.T, srv *Server) (int, []byte) {
	t.Helper()
	rec := httptest.NewRecorder()
	srv.handleSlots(rec, httptest.NewRequest(http.MethodGet, "/slots", nil))
	return rec.Code, rec.Body.Bytes()
}

func indSlotRow(t *testing.T, body []byte) map[string]json.RawMessage {
	t.Helper()
	var rows []map[string]json.RawMessage
	if err := json.Unmarshal(body, &rows); err != nil {
		t.Fatalf("decode /slots body: %v\n--- body ---\n%s", err, body)
	}
	if len(rows) != 1 {
		t.Fatalf("decoded %d /slots rows, want exactly 1: %s", len(rows), body)
	}
	return rows[0]
}

func indUint(t *testing.T, obj map[string]json.RawMessage, key string) uint64 {
	t.Helper()
	raw, ok := obj[key]
	if !ok {
		t.Fatalf("key %q is ABSENT; an unreported field must be omitted, not defaulted", key)
	}
	var n uint64
	if err := json.Unmarshal(raw, &n); err != nil {
		t.Fatalf("key %q is not a JSON uint (%s): %v", key, raw, err)
	}
	return n
}

func indFloat(t *testing.T, obj map[string]json.RawMessage, key string) float64 {
	t.Helper()
	raw, ok := obj[key]
	if !ok {
		t.Fatalf("key %q is ABSENT", key)
	}
	var f float64
	if err := json.Unmarshal(raw, &f); err != nil {
		t.Fatalf("key %q is not a JSON number (%s): %v", key, raw, err)
	}
	return f
}

func indScrapeUint(t *testing.T, scrape, family string) int64 {
	t.Helper()
	line := metricLine(scrape, family)
	if line == "" {
		t.Fatalf("scrape carries no %q sample:\n--- metrics ---\n%s", family, scrape)
	}
	v, err := strconv.ParseInt(strings.TrimSpace(strings.TrimPrefix(line, family)), 10, 64)
	if err != nil {
		t.Fatalf("parse %q sample %q: %v", family, line, err)
	}
	return v
}

func indScrapeFloat(t *testing.T, scrape, familyWithLabels string) float64 {
	t.Helper()
	line := metricLine(scrape, familyWithLabels)
	if line == "" {
		t.Fatalf("scrape carries no %q sample:\n--- metrics ---\n%s", familyWithLabels, scrape)
	}
	v, err := strconv.ParseFloat(strings.TrimSpace(strings.TrimPrefix(line, familyWithLabels)), 64)
	if err != nil {
		t.Fatalf("parse %q sample %q: %v", familyWithLabels, line, err)
	}
	return v
}

func indAbsent(t *testing.T, obj map[string]json.RawMessage, key, why string) {
	t.Helper()
	if raw, ok := obj[key]; ok {
		t.Fatalf("key %q = %s, want ABSENT: %s", key, raw, why)
	}
}

func TestIndependentPropsTotalSlotsIsReadLiveNotConstant(t *testing.T) {
	t.Parallel() // pure: reads only its own admission controllers

	shippedSeqs := DefaultAdmissionPolicy().MaxNumSeqs
	batchCap := DefaultBatchPolicy().MaxBatch

	for _, maxSeqs := range []int{1, 5, 37, 4096, 65537} {
		if maxSeqs == shippedSeqs || maxSeqs == batchCap {
			t.Fatalf("test fixture %d collides with a plausible fabricated constant", maxSeqs)
		}
		ctl := NewAdmissionController(AdmissionPolicy{MaxNumSeqs: maxSeqs})
		srv := &Server{admissionCtl: ctl}

		code, body := indPropsGet(t, srv)
		if code != http.StatusOK {
			t.Fatalf("MaxNumSeqs=%d: GET /props status = %d, want 200", maxSeqs, code)
		}
		fields := indPropsFields(t, body)

		raw, ok := fields["total_slots"]
		if !ok {
			t.Fatalf("MaxNumSeqs=%d: total_slots ABSENT, want the live cap %d read from AdmissionPolicy.MaxNumSeqs", maxSeqs, maxSeqs)
		}
		var got int
		if err := json.Unmarshal(raw, &got); err != nil {
			t.Fatalf("MaxNumSeqs=%d: total_slots is not a JSON int (%s): %v", maxSeqs, raw, err)
		}
		if got != maxSeqs {
			t.Fatalf("MaxNumSeqs=%d: total_slots = %d, want the live admission cap: a constant (shippedSeqs=%d, batchCap=%d) cannot pass this table",
				maxSeqs, got, shippedSeqs, batchCap)
		}
		var src string
		if err := json.Unmarshal(fields["fak_total_slots_source"], &src); err != nil || !strings.Contains(src, "MaxNumSeqs") {
			t.Fatalf("MaxNumSeqs=%d: fak_total_slots_source = %q, want it to name AdmissionPolicy.MaxNumSeqs", maxSeqs, string(fields["fak_total_slots_source"]))
		}
	}

	srv := &Server{admissionCtl: NewAdmissionController(AdmissionPolicy{MaxNumSeqs: 11})}
	srv.SetAdmissionController(NewAdmissionController(AdmissionPolicy{MaxNumSeqs: 90210}))
	_, body := indPropsGet(t, srv)
	fields := indPropsFields(t, body)
	var got int
	if err := json.Unmarshal(fields["total_slots"], &got); err != nil {
		t.Fatalf("total_slots is not a JSON int (%s): %v", fields["total_slots"], err)
	}
	if got != 90210 {
		t.Fatalf("after SetAdmissionController(MaxNumSeqs=90210): total_slots = %d, want 90210: the read is not tracking the live admission controller", got)
	}

	srv.SetAdmissionController(nil)
	_, body = indPropsGet(t, srv)
	indAbsent(t, indPropsFields(t, body), "total_slots",
		"the admission controller was detached, so there is no running-set cap to report")
}

func TestIndependentPropsTotalSlotsAbsentWithoutACap(t *testing.T) {
	t.Parallel() // pure

	cases := []struct {
		name string
		srv  *Server
	}{
		{"no_admission_controller", &Server{}},
		{"max_num_seqs_zero_means_uncapped", &Server{admissionCtl: NewAdmissionController(AdmissionPolicy{MaxNumSeqs: 0})}},
		{"negative_max_num_seqs_also_uncapped", &Server{admissionCtl: NewAdmissionController(AdmissionPolicy{MaxNumSeqs: -4})}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			code, body := indPropsGet(t, tc.srv)
			if code != http.StatusOK {
				t.Fatalf("status = %d, want 200", code)
			}
			fields := indPropsFields(t, body)
			indAbsent(t, fields, "total_slots", "an uncapped/unattached running set has no slot count to report")
			indAbsent(t, fields, "fak_total_slots_source", "no cap was read, so nothing may name a source")
		})
	}
}

func TestIndependentPropsNeverReadsTheUnwiredBatchPolicy(t *testing.T) {
	t.Parallel() // reads a source file only

	fset := token.NewFileSet()
	file, err := parser.ParseFile(fset, "serving_props.go", nil, 0)
	if err != nil {
		t.Fatalf("parse serving_props.go: %v", err)
	}
	var offenders []string
	ast.Inspect(file, func(n ast.Node) bool {
		sel, ok := n.(*ast.SelectorExpr)
		if !ok {
			return true
		}
		if sel.Sel.Name == "MaxBatch" || sel.Sel.Name == "BatchPolicy" {
			offenders = append(offenders, fset.Position(sel.Pos()).String())
		}
		return true
	})
	if len(offenders) > 0 {
		t.Fatalf("serving_props.go reads the unwired batch composition policy at %v: batchsched.go's HONEST FENCE states it is not wired into the live serve path, so reporting it as an engine slot capacity would be a fabricated claim",
			offenders)
	}
}

func TestIndependentPropsSlotsRowCountIsNotMaxNumSeqs(t *testing.T) {
	for _, maxSeqs := range []int{0, 1, 256, 65537} {
		t.Run("max_num_seqs_"+strconv.Itoa(maxSeqs), func(t *testing.T) {
			restore := swapCacheObserver(cacheobs.New())
			defer restore()
			cacheobs.Default.Observe(4096, 2048) // a live turn: counters are non-zero

			srv := &Server{admissionCtl: NewAdmissionController(AdmissionPolicy{MaxNumSeqs: maxSeqs})}
			code, body := indSlotsGet(t, srv)
			if code != http.StatusOK {
				t.Fatalf("GET /slots status = %d, want 200", code)
			}
			var rows []json.RawMessage
			if err := json.Unmarshal(body, &rows); err != nil {
				t.Fatalf("/slots is not a JSON array: %v\n--- body ---\n%s", err, body)
			}
			if len(rows) != 1 {
				t.Fatalf("/slots emitted %d rows at MaxNumSeqs=%d, want exactly 1: fak's in-kernel path has ONE shared resident radix KV prefix, so a per-admission-slot row would be fabricated per-slot KV state",
					len(rows), maxSeqs)
			}
			row := indSlotRow(t, body)
			if got := indUint(t, row, "id"); got != 0 {
				t.Fatalf("the single slot id = %d, want 0 (the one shared KV prefix)", got)
			}
			var model string
			if err := json.Unmarshal(row["fak_slot_model"], &model); err != nil ||
				!strings.Contains(model, "shared") || !strings.Contains(model, "not one slot per request") {
				t.Fatalf("fak_slot_model = %q, want the shared-prefix topology disclosure", string(row["fak_slot_model"]))
			}
		})
	}
}

func TestIndependentPropsSlotsCountersEqualTheMetricsScrape(t *testing.T) {
	restore := swapCacheObserver(cacheobs.New())
	defer restore()

	for _, turn := range [][2]int{{1000, 0}, {1000, 900}, {1000, 500}, {2000, 1000}} {
		cacheobs.Default.Observe(turn[0], turn[1])
	}

	srv := newTestServer(t)
	scrape := srv.renderMetrics()

	wantPrompt := indScrapeUint(t, scrape, "fak_gateway_kv_prefix_prompt_tokens_total")
	wantReused := indScrapeUint(t, scrape, "fak_gateway_kv_prefix_reused_tokens_total")
	wantTurns := indScrapeUint(t, scrape, "fak_gateway_kv_prefix_turns_total")
	if wantPrompt != 5000 || wantReused != 2400 || wantTurns != 4 {
		t.Fatalf("scrape totals = prompt %d / reused %d / turns %d, want 5000 / 2400 / 4",
			wantPrompt, wantReused, wantTurns)
	}

	code, body := indSlotsGet(t, srv)
	if code != http.StatusOK {
		t.Fatalf("GET /slots status = %d, want 200", code)
	}
	row := indSlotRow(t, body)

	if got := indUint(t, row, "n_prompt_tokens"); got != uint64(wantPrompt) {
		t.Fatalf("n_prompt_tokens = %d, want the exact /metrics integer %d (fak_gateway_kv_prefix_prompt_tokens_total)", got, wantPrompt)
	}
	if got := indUint(t, row, "n_prompt_tokens_cache"); got != uint64(wantReused) {
		t.Fatalf("n_prompt_tokens_cache = %d, want the exact /metrics integer %d (fak_gateway_kv_prefix_reused_tokens_total)", got, wantReused)
	}
	if got := indUint(t, row, "fak_kv_prefix_turns_total"); got != uint64(wantTurns) {
		t.Fatalf("fak_kv_prefix_turns_total = %d, want the exact /metrics integer %d", got, wantTurns)
	}
	wantRatio := indScrapeFloat(t, scrape, "fak_gateway_kv_prefix_reuse_ratio")
	if got := indFloat(t, row, "fak_kv_prefix_reuse_ratio"); got != wantRatio {
		t.Fatalf("fak_kv_prefix_reuse_ratio = %v, want the exact /metrics float %v", got, wantRatio)
	}

	cacheobs.Default.Observe(800, 800)
	scrape2 := srv.renderMetrics()
	row2 := indSlotRow(t, func() []byte { _, b := indSlotsGet(t, srv); return b }())
	if got, want := indUint(t, row2, "n_prompt_tokens"), uint64(indScrapeUint(t, scrape2, "fak_gateway_kv_prefix_prompt_tokens_total")); got != want {
		t.Fatalf("after a fifth turn n_prompt_tokens = %d, want %d: the wire and the scrape have diverged", got, want)
	}
	if got, want := indUint(t, row2, "n_prompt_tokens_cache"), uint64(indScrapeUint(t, scrape2, "fak_gateway_kv_prefix_reused_tokens_total")); got != want {
		t.Fatalf("after a fifth turn n_prompt_tokens_cache = %d, want %d: the wire and the scrape have diverged", got, want)
	}

	var src map[string]string
	if err := json.Unmarshal(row["fak_source"], &src); err != nil {
		t.Fatalf("fak_source is not an object: %v", err)
	}
	for field, family := range map[string]string{
		"n_prompt_tokens":           "fak_gateway_kv_prefix_prompt_tokens_total",
		"n_prompt_tokens_cache":     "fak_gateway_kv_prefix_reused_tokens_total",
		"fak_kv_prefix_turns_total": "fak_gateway_kv_prefix_turns_total",
	} {
		if got := src[field]; got != family {
			t.Errorf("fak_source[%q] = %q, want %q", field, got, family)
		}
		if metricLine(scrape, family) == "" {
			t.Errorf("fak_source[%q] names %q, but this scrape publishes no such sample", field, family)
		}
	}
}

func TestIndependentPropsEndpointFlagsTrackTheRouteTable(t *testing.T) {
	srv := newTestServer(t)

	registered := map[string]bool{}
	for _, rt := range srv.routeTable() {
		registered[rt.pattern] = true
	}

	for _, pattern := range []string{"/props", "/slots", "/metrics"} {
		want := registered[pattern]
		if got := srv.servingRouteServed(pattern); got != want {
			t.Errorf("servingRouteServed(%q) = %v, want %v (membership in the live route table)", pattern, got, want)
		}
	}

	for _, absent := range []string{
		"/propsx", "/slot", "/slots/", "/v2/props", "/v2/slots",
		"/PROPS", "/Slots", "/metrics/", "/not-a-fak-route",
	} {
		if registered[absent] {
			t.Fatalf("precondition: %q IS registered in the live route table", absent)
		}
		if srv.servingRouteServed(absent) {
			t.Errorf("servingRouteServed(%q) = true, want false: %q is NOT in routeTable(), so the flag is not a projection of the live table", absent, absent)
		}
	}

	_, body := indPropsGet(t, srv)
	fields := indPropsFields(t, body)
	for key, pattern := range map[string]string{"endpoint_slots": "/slots", "endpoint_metrics": "/metrics"} {
		var b bool
		if err := json.Unmarshal(fields[key], &b); err != nil {
			t.Fatalf("%s is not a JSON bool (%s): %v", key, fields[key], err)
		}
		if want := registered[pattern]; b != want {
			t.Errorf("%s = %v, want %v (membership of %q in the live route table): the endpoint claim did not follow the route table", key, b, want, pattern)
		}
	}
}

func TestIndependentPropsEndpointFlagsAreComputedNotHardcoded(t *testing.T) {
	t.Parallel() // reads a source file only

	fset := token.NewFileSet()
	file, err := parser.ParseFile(fset, "serving_props.go", nil, 0)
	if err != nil {
		t.Fatalf("parse serving_props.go: %v", err)
	}

	fields := map[string]ast.Expr{}
	for _, decl := range file.Decls {
		fn, ok := decl.(*ast.FuncDecl)
		if !ok || fn.Name.Name != "servingProps" || fn.Body == nil {
			continue
		}
		ast.Inspect(fn.Body, func(n ast.Node) bool {
			kv, ok := n.(*ast.KeyValueExpr)
			if !ok {
				return true
			}
			key, ok := kv.Key.(*ast.Ident)
			if !ok {
				return true
			}
			if key.Name == "EndpointSlots" || key.Name == "EndpointMetrics" {
				fields[key.Name] = kv.Value
			}
			return true
		})
	}
	if len(fields) != 2 {
		t.Fatalf("found %d of {EndpointSlots, EndpointMetrics} assignments in servingProps: %v; this oracle is not reading what it claims to", len(fields), fields)
	}
	for _, name := range []string{"EndpointSlots", "EndpointMetrics"} {
		expr := fields[name]
		if _, ok := expr.(*ast.CallExpr); !ok {
			t.Errorf("%s = %T (%s), want a CALL expression reading the live route table: a hardcoded literal makes the endpoint claim survive the route being removed, which is exactly the fabrication this surface must not ship",
				name, expr, fset.Position(expr.Pos()))
		}
	}
}

func TestIndependentPropsHitRateAbsentWhenIdleRealAfterATurn(t *testing.T) {
	for _, tc := range []struct {
		name string
		srv  *Server
	}{
		{"idle_no_controller", &Server{}},
		{"idle_with_controller", &Server{admissionCtl: NewAdmissionController(DefaultAdmissionPolicy())}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			restore := swapCacheObserver(cacheobs.New())
			defer restore()

			code, body := indPropsGet(t, tc.srv)
			if code != http.StatusOK {
				t.Fatalf("status = %d, want 200", code)
			}
			indAbsent(t, indPropsFields(t, body), "fak_prefix_cache_hit_rate",
				"no turn has been observed, so a reported 0.0 would be a fabricated cache reading")
		})
	}

	t.Run("present_and_tracks_the_tap", func(t *testing.T) {
		restore := swapCacheObserver(cacheobs.New())
		defer restore()

		srv := &Server{admissionCtl: NewAdmissionController(DefaultAdmissionPolicy())}
		for i, turn := range [][2]int{{1000, 400}, {1000, 900}, {1000, 500}, {2000, 1000}} {
			cacheobs.Default.Observe(turn[0], turn[1])
			_, body := indPropsGet(t, srv)
			got := indFloat(t, indPropsFields(t, body), "fak_prefix_cache_hit_rate")
			want := cacheobs.Default.Snapshot().ReuseRatio
			if got != want {
				t.Fatalf("turn %d: fak_prefix_cache_hit_rate = %v, want the live tap ratio %v", i+1, got, want)
			}
			if got <= 0 {
				t.Fatalf("turn %d: fak_prefix_cache_hit_rate = %v, want a positive realized ratio: the tap has booked %d reused of %d prompt tokens, so 0 is a fabricated reading",
					i+1, got, turn[1], turn[0])
			}
		}
	})
}

func TestIndependentPropsHitRateEqualsTheServingGauge(t *testing.T) {
	restore := swapCacheObserver(cacheobs.New())
	defer restore()
	cacheobs.Default.Observe(1200, 900) // ratio 0.75

	srv := newTestServer(t)
	srv.SetAdmissionController(NewAdmissionController(DefaultAdmissionPolicy()))

	scrape := srv.renderMetrics()
	const labels = `{worker="local",engine="test",model="test-model"}`
	want := indScrapeFloat(t, scrape, "fak_serving_prefix_cache_hit_rate"+labels)
	if want != 0.75 {
		t.Fatalf("precondition: fak_serving_prefix_cache_hit_rate = %v, want the 0.75 the tap earned", want)
	}

	_, body := indPropsGet(t, srv)
	got := indFloat(t, indPropsFields(t, body), "fak_prefix_cache_hit_rate")
	if got != want {
		t.Fatalf("fak_prefix_cache_hit_rate = %v, want the exact /metrics value %v (fak_serving_prefix_cache_hit_rate): the two surfaces disagree", got, want)
	}
}

func indRegisteredRoutes(t *testing.T) map[string]string {
	t.Helper()
	src, err := os.ReadFile("http.go")
	if err != nil {
		t.Fatalf("read http.go: %v", err)
	}
	fset := token.NewFileSet()
	file, err := parser.ParseFile(fset, "http.go", src, 0)
	if err != nil {
		t.Fatalf("parse http.go: %v", err)
	}

	out := map[string]string{}
	for _, decl := range file.Decls {
		fn, ok := decl.(*ast.FuncDecl)
		if !ok || fn.Name.Name != "routeTable" || fn.Body == nil {
			continue
		}
		ast.Inspect(fn.Body, func(n ast.Node) bool {
			lit, ok := n.(*ast.CompositeLit)
			if !ok {
				return true
			}
			for _, elt := range lit.Elts {
				var patternExpr ast.Expr
				var handlerExpr ast.Expr
				switch e := elt.(type) {
				case *ast.CompositeLit:
					if len(e.Elts) == 2 {
						patternExpr = e.Elts[0]
						handlerExpr = e.Elts[1]
					}
				case *ast.KeyValueExpr:
					patternExpr = e.Key
					handlerExpr = e.Value
				default:
					continue
				}
				var pattern string
				switch e := patternExpr.(type) {
				case *ast.BasicLit:
					if e.Kind != token.STRING {
						continue
					}
					pattern, err = strconv.Unquote(e.Value)
					if err != nil {
						continue
					}
				case *ast.SelectorExpr:
					pkg, ok := e.X.(*ast.Ident)
					if !ok || pkg.Name != "gatewayauth" || e.Sel.Name != "KeyProofPath" {
						continue
					}
					pattern = gatewayauth.KeyProofPath
				default:
					continue
				}
				handler := "<not-a-method-value>"
				if sel, ok := handlerExpr.(*ast.SelectorExpr); ok {
					if recv, ok := sel.X.(*ast.Ident); ok {
						handler = recv.Name + "." + sel.Sel.Name
					}
				}
				out[pattern] = handler
			}
			return true
		})
	}
	if len(out) == 0 {
		t.Fatal("no route registrations parsed out of routeTable() in http.go; the AST walk is broken and this test proves nothing")
	}
	return out
}

func TestPropsRouteRegistrationIsReachableInSource(t *testing.T) {
	parsed := indRegisteredRoutes(t)

	for pattern, handler := range map[string]string{
		"/props": "s.handleProps",
		"/slots": "s.handleSlots",
	} {
		got, ok := parsed[pattern]
		if !ok {
			t.Errorf("http.go routeTable() does not register %q: the handler exists but is unreachable, which is the 404 this surface exists to remove", pattern)
			continue
		}
		if got != handler {
			t.Errorf("http.go registers %q -> %s, want %s", pattern, got, handler)
		}
	}

	for _, path := range []string{"/props", "/slots"} {
		if !readScopedPath(httptest.NewRequest(http.MethodGet, path, nil)) {
			t.Errorf("readScopedPath(%q) = false, want true: a consumer admitted to /metrics must be admitted to the introspection that explains it", path)
		}
	}

	srv := newTestServer(t)
	live := map[string]string{}
	for _, rt := range srv.routeTable() {
		live[rt.pattern] = "<method-value>"
	}
	for pattern := range parsed {
		if _, ok := live[pattern]; !ok {
			t.Errorf("http.go registers %q but the live routeTable() does not contain it: the mux and the source have drifted", pattern)
		}
	}
	for pattern := range live {
		if _, ok := parsed[pattern]; !ok {
			t.Errorf("live routeTable() serves %q but http.go's routeTable() does not register it: the source and the served surface have drifted", pattern)
		}
	}

	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	for path, wantKey := range map[string]string{
		"/props": `"fak_schema":"` + servingPropsSchema + `"`,
		"/slots": `"fak_scope":"`,
	} {
		resp, err := http.Get(ts.URL + path)
		if err != nil {
			t.Fatalf("GET %s: %v", path, err)
		}
		body := func() []byte {
			defer resp.Body.Close()
			b, err := io.ReadAll(resp.Body)
			if err != nil {
				t.Fatalf("read %s body: %v", path, err)
			}
			return b
		}()
		if resp.StatusCode != http.StatusOK {
			t.Errorf("GET %s status = %d, want 200 (registered but not serving; a fall-through to the / catch-all means the route is unrouted)", path, resp.StatusCode)
			continue
		}
		if !strings.Contains(string(body), wantKey) {
			t.Errorf("GET %s body does not carry %q:\n%s", path, wantKey, body)
		}
		if ct := resp.Header.Get("Content-Type"); !strings.Contains(ct, "application/json") {
			t.Errorf("GET %s Content-Type = %q, want application/json (a non-JSON body means the pattern dispatched to the wrong handler)", path, ct)
		}
	}
}
