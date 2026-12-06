package servechain

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	billingkeystore "github.com/anthony-chaudhary/fak/pkg/billing/keystore"
	billingledger "github.com/anthony-chaudhary/fak/pkg/billing/ledger"
	billingmanifest "github.com/anthony-chaudhary/fak/pkg/billing/manifest"
)

type testStatusError struct {
	status int
	code   string
	msg    string
}

func (e testStatusError) Error() string   { return e.msg }
func (e testStatusError) HTTPStatus() int { return e.status }
func (e testStatusError) ErrorCode() string {
	return e.code
}

type poolBackendRecorder struct {
	server    *httptest.Server
	hits      atomic.Int64
	lastModel atomic.Value
	lastPath  atomic.Value
	mu        sync.Mutex
	status    int
	body      string
}

func newPoolBackendRecorder(t *testing.T, status int) *poolBackendRecorder {
	t.Helper()
	rec := &poolBackendRecorder{status: status}
	rec.server = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		rec.hits.Add(1)
		rec.lastPath.Store(r.URL.Path)
		var req struct {
			Model string `json:"model"`
		}
		_ = json.NewDecoder(r.Body).Decode(&req)
		rec.lastModel.Store(req.Model)
		rec.mu.Lock()
		st, body := rec.status, rec.body
		rec.mu.Unlock()
		if body == "" {
			body = completionBody(10, 5)
		}
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(st)
		_, _ = w.Write([]byte(body))
	}))
	t.Cleanup(rec.server.Close)
	return rec
}

func mustParseURL(t *testing.T, raw string) *url.URL {
	t.Helper()
	u, err := url.Parse(raw)
	if err != nil {
		t.Fatalf("parse url %q: %v", raw, err)
	}
	return u
}

func newPoolSelectFixture(t *testing.T, fallbackURL string, selector BackendSelector) (*fixture, *Chain) {
	t.Helper()
	book := `{
	  "schema_version": 1,
	  "models": [
	    {"id": "model-a", "version": 1, "source_revision": "test", "source_time": "2026-01-01T00:00:00Z",
	     "currency": "USD", "units": "per_million_tokens",
	     "fresh_input_rate": 2.0, "cache_read_rate": null, "cache_write_rate": null, "output_rate": 4.0}
	  ]
	}`
	bookPath := filepath.Join(t.TempDir(), "prices.json")
	if err := os.WriteFile(bookPath, []byte(book), 0o600); err != nil {
		t.Fatalf("write price book: %v", err)
	}
	manifestJSON := fmt.Sprintf(`{
	  "version": "fak-billing-manifest/v1",
	  "state_dir": "state",
	  "prices_path": %q,
	  "upstreams": [{"name": "up", "base_url": %q}],
	  "models": [
	    {"name": "model-a", "upstream": "up", "upstream_model": "internal-a"}
	  ]
	}`, bookPath, fallbackURL)
	m, err := billingmanifest.Load([]byte(manifestJSON))
	if err != nil {
		t.Fatalf("load manifest: %v", err)
	}
	ledger := billingledger.New()
	if err := ledger.Deposit("dep-a", "tenant-a", depositTenantA); err != nil {
		t.Fatalf("deposit: %v", err)
	}
	ks, err := billingkeystore.Open(filepath.Join(t.TempDir(), "keys.json"))
	if err != nil {
		t.Fatalf("keystore: %v", err)
	}
	key, _, err := ks.Mint("tenant-a")
	if err != nil {
		t.Fatalf("mint: %v", err)
	}
	chain, err := New(Config{
		Manifest:        m,
		Prices:          mustPriceBook(t, bookPath),
		Ledger:          ledger,
		Keys:            ks,
		Now:             func() time.Time { return time.Unix(1_700_000_000, 0).UTC() },
		BackendSelector: selector,
	})
	if err != nil {
		t.Fatalf("New chain: %v", err)
	}
	f := &fixture{
		t:           t,
		chain:       chain,
		ledger:      ledger,
		keys:        ks,
		keyByTenant: map[string]string{"tenant-a": key},
	}
	t.Cleanup(func() { f.finish() })
	return f, chain
}

func TestPoolSelectorRoutesAcrossTwoBackendsAndReleasesOK(t *testing.T) {
	t.Parallel()
	b1 := newPoolBackendRecorder(t, http.StatusOK)
	b2 := newPoolBackendRecorder(t, http.StatusOK)
	staticFallback := newPoolBackendRecorder(t, http.StatusOK)

	var call atomic.Int64
	var releaseResults []bool
	var mu sync.Mutex

	selector := func(_ context.Context, tenantID, servedModel string, payload map[string]any) (BackendSelection, error) {
		if tenantID != "tenant-a" || servedModel != "model-a" {
			return BackendSelection{}, fmt.Errorf("unexpected tenant=%q model=%q", tenantID, servedModel)
		}
		if payload["model"] != "model-a" {
			return BackendSelection{}, fmt.Errorf("expected served model in payload, got %v", payload["model"])
		}
		n := call.Add(1)
		if n == 1 {
			return BackendSelection{
				BaseURL:       mustParseURL(t, b1.server.URL+"/v1"),
				UpstreamModel: "pool-model-1",
				Release: func(ok bool) {
					mu.Lock()
					releaseResults = append(releaseResults, ok)
					mu.Unlock()
				},
			}, nil
		}
		return BackendSelection{
			BaseURL: mustParseURL(t, b2.server.URL+"/v1"),
			Release: func(ok bool) {
				mu.Lock()
				releaseResults = append(releaseResults, ok)
				mu.Unlock()
			},
		}, nil
	}

	f, _ := newPoolSelectFixture(t, staticFallback.server.URL+"/v1", selector)
	key := f.keyFor(t, "tenant-a")

	resp1 := f.post(t, "/v1/chat/completions", key, "", `{"model":"model-a"}`)
	if resp1.StatusCode != http.StatusOK {
		t.Fatalf("resp1 status=%d, want 200", resp1.StatusCode)
	}
	resp2 := f.post(t, "/v1/chat/completions", key, "", `{"model":"model-a"}`)
	if resp2.StatusCode != http.StatusOK {
		t.Fatalf("resp2 status=%d, want 200", resp2.StatusCode)
	}
	f.finish()

	if staticFallback.hits.Load() != 0 {
		t.Fatalf("static fallback hit %d times, want 0", staticFallback.hits.Load())
	}
	if b1.hits.Load() != 1 || b2.hits.Load() != 1 {
		t.Fatalf("backend hits b1=%d b2=%d, want 1/1", b1.hits.Load(), b2.hits.Load())
	}
	if got := b1.lastModel.Load(); got != "pool-model-1" {
		t.Fatalf("b1 model=%v, want pool-model-1", got)
	}
	if got := b2.lastModel.Load(); got != "internal-a" {
		t.Fatalf("b2 model=%v, want internal-a", got)
	}
	if got := b1.lastPath.Load(); got != "/v1/chat/completions" {
		t.Fatalf("b1 path=%v, want /v1/chat/completions", got)
	}
	mu.Lock()
	defer mu.Unlock()
	if len(releaseResults) != 2 || !releaseResults[0] || !releaseResults[1] {
		t.Fatalf("releaseResults=%v, want [true true]", releaseResults)
	}
	res1 := reservationFor(t, f, "tenant-a", resp1.Header.Get("X-Fak-Billing-Request-Id"))
	res2 := reservationFor(t, f, "tenant-a", resp2.Header.Get("X-Fak-Billing-Request-Id"))
	if res1.Status != billingledger.StatusSettled || res2.Status != billingledger.StatusSettled {
		t.Fatalf("reservations not settled: %s / %s", res1.Status, res2.Status)
	}
}

func TestPoolSelectorReleasesFalseOn502AndTransportError(t *testing.T) {
	t.Parallel()
	badBackend := newPoolBackendRecorder(t, http.StatusBadGateway)
	staticFallback := newPoolBackendRecorder(t, http.StatusOK)

	var releaseCount atomic.Int64
	var lastOK atomic.Bool
	lastOK.Store(true)

	var useClosed atomic.Bool
	selector := func(_ context.Context, _ string, _ string, _ map[string]any) (BackendSelection, error) {
		target := badBackend.server.URL + "/v1"
		if useClosed.Load() {
			target = "http://127.0.0.1:1/v1"
		}
		return BackendSelection{
			BaseURL: mustParseURL(t, target),
			Release: func(ok bool) {
				releaseCount.Add(1)
				lastOK.Store(ok)
			},
		}, nil
	}

	f, _ := newPoolSelectFixture(t, staticFallback.server.URL+"/v1", selector)
	key := f.keyFor(t, "tenant-a")

	resp502 := f.post(t, "/v1/chat/completions", key, "", `{"model":"model-a"}`)
	if resp502.StatusCode != http.StatusBadGateway {
		t.Fatalf("upstream 502 status=%d, want 502", resp502.StatusCode)
	}
	if releaseCount.Load() != 1 || lastOK.Load() {
		t.Fatalf("after 502 releaseCount=%d lastOK=%v, want 1/false", releaseCount.Load(), lastOK.Load())
	}

	useClosed.Store(true)
	respTransport := f.post(t, "/v1/chat/completions", key, "", `{"model":"model-a"}`)
	if respTransport.StatusCode != http.StatusBadGateway {
		t.Fatalf("transport error status=%d, want 502", respTransport.StatusCode)
	}
	if releaseCount.Load() != 2 || lastOK.Load() {
		t.Fatalf("after transport error releaseCount=%d lastOK=%v, want 2/false", releaseCount.Load(), lastOK.Load())
	}
	f.finish()

	res1 := reservationFor(t, f, "tenant-a", resp502.Header.Get("X-Fak-Billing-Request-Id"))
	res2 := reservationFor(t, f, "tenant-a", respTransport.Header.Get("X-Fak-Billing-Request-Id"))
	if res1.Status != billingledger.StatusReleased || res2.Status != billingledger.StatusReleased {
		t.Fatalf("reservations not released: %s / %s", res1.Status, res2.Status)
	}
	acc, err := f.ledger.GetAccount("tenant-a")
	if err != nil {
		t.Fatalf("GetAccount: %v", err)
	}
	if acc.Available != depositTenantA || acc.Reserved != 0 || acc.Settled != 0 {
		t.Fatalf("account=%+v, want full available balance restored", acc)
	}
}

func TestPoolSelectorErrorsAndHTTPStatusErrorReleaseLedger(t *testing.T) {
	t.Parallel()
	staticFallback := newPoolBackendRecorder(t, http.StatusOK)

	var mode atomic.Int32
	var releaseCalls atomic.Int64
	selector := func(_ context.Context, _ string, _ string, _ map[string]any) (BackendSelection, error) {
		switch mode.Load() {
		case 0:
			return BackendSelection{}, testStatusError{
				status: http.StatusTooManyRequests,
				code:   "pool_saturated",
				msg:    "no healthy pool member",
			}
		case 1:
			return BackendSelection{}, errors.New("dial control plane failed")
		default:
			return BackendSelection{
				BaseURL: nil,
				Release: func(bool) { releaseCalls.Add(1) },
			}, nil
		}
	}

	f, _ := newPoolSelectFixture(t, staticFallback.server.URL+"/v1", selector)
	key := f.keyFor(t, "tenant-a")

	respStatus := f.post(t, "/v1/chat/completions", key, "", `{"model":"model-a"}`)
	if respStatus.StatusCode != http.StatusTooManyRequests {
		t.Fatalf("HTTPStatusError status=%d, want 429", respStatus.StatusCode)
	}
	if code := readErrorCode(t, respStatus); code != "pool_saturated" {
		t.Fatalf("HTTPStatusError code=%q, want pool_saturated", code)
	}

	mode.Store(1)
	respGeneric := f.post(t, "/v1/chat/completions", key, "", `{"model":"model-a"}`)
	if respGeneric.StatusCode != http.StatusServiceUnavailable {
		t.Fatalf("generic error status=%d, want 503", respGeneric.StatusCode)
	}
	if code := readErrorCode(t, respGeneric); code != "backend_unavailable" {
		t.Fatalf("generic error code=%q, want backend_unavailable", code)
	}

	mode.Store(2)
	respNilURL := f.post(t, "/v1/chat/completions", key, "", `{"model":"model-a"}`)
	if respNilURL.StatusCode != http.StatusServiceUnavailable {
		t.Fatalf("nil BaseURL status=%d, want 503", respNilURL.StatusCode)
	}
	if code := readErrorCode(t, respNilURL); code != "backend_unavailable" {
		t.Fatalf("nil BaseURL code=%q, want backend_unavailable", code)
	}
	if releaseCalls.Load() != 1 {
		t.Fatalf("nil BaseURL releaseCalls=%d, want 1", releaseCalls.Load())
	}

	f.finish()
	if staticFallback.hits.Load() != 0 {
		t.Fatalf("static fallback hit %d times on selector errors, want 0", staticFallback.hits.Load())
	}
	acc, err := f.ledger.GetAccount("tenant-a")
	if err != nil {
		t.Fatalf("GetAccount: %v", err)
	}
	if acc.Available != depositTenantA || acc.Reserved != 0 || acc.Settled != 0 {
		t.Fatalf("account=%+v, want all reservations released", acc)
	}
	if stats := f.chain.StatsSnapshot(); stats["released"] != 3 {
		t.Fatalf("stats[released]=%d, want 3", stats["released"])
	}
}

func TestPoolSelectorNilPreservesStaticManifestRouting(t *testing.T) {
	t.Parallel()
	staticBackend := newPoolBackendRecorder(t, http.StatusOK)
	f, _ := newPoolSelectFixture(t, staticBackend.server.URL+"/v1", nil)

	resp := f.post(t, "/v1/chat/completions", f.keyFor(t, "tenant-a"), "", `{"model":"model-a"}`)
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status=%d, want 200", resp.StatusCode)
	}
	f.finish()

	if staticBackend.hits.Load() != 1 {
		t.Fatalf("static backend hits=%d, want 1", staticBackend.hits.Load())
	}
	if got := staticBackend.lastModel.Load(); got != "internal-a" {
		t.Fatalf("static backend model=%v, want internal-a", got)
	}
	res := reservationFor(t, f, "tenant-a", resp.Header.Get("X-Fak-Billing-Request-Id"))
	if res.Status != billingledger.StatusSettled || res.ActualUnits != 40 {
		t.Fatalf("reservation=%+v, want settled 40", res)
	}
}
