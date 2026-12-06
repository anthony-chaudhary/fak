package gateway

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"
)

type stubComponentReloader struct {
	mu          sync.Mutex
	id          string
	plane       string
	generation  int
	reloads     int64
	rollbacks   int64
	lastStatus  string
	lastPayload string
	failReload  bool
}

func (s *stubComponentReloader) ID() string    { return s.id }
func (s *stubComponentReloader) Plane() string { return s.plane }

func (s *stubComponentReloader) Status() ComponentReloadStatus {
	s.mu.Lock()
	defer s.mu.Unlock()
	return ComponentReloadStatus{
		ComponentID: s.id,
		Plane:       s.plane,
		Configured:  true,
		Generation:  s.generation,
		Reloads:     s.reloads,
		Rollbacks:   s.rollbacks,
		LastStatus:  s.lastStatus,
	}
}

func (s *stubComponentReloader) Reload(_ context.Context, payload json.RawMessage) (ComponentReloadResult, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.failReload {
		s.lastStatus = "error"
		return ComponentReloadResult{}, errors.New("injected reload error")
	}
	s.generation++
	s.reloads++
	s.lastStatus = "reloaded"
	s.lastPayload = string(payload)
	return ComponentReloadResult{
		ComponentID: s.id,
		Plane:       s.plane,
		Generation:  s.generation,
		Reloaded:    true,
		Summary:     s.lastPayload,
	}, nil
}

func (s *stubComponentReloader) Rollback(_ context.Context, generation int) (ComponentReloadResult, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if generation <= 0 || generation > s.generation {
		return ComponentReloadResult{}, fmt.Errorf("invalid generation %d", generation)
	}
	s.generation = generation
	s.rollbacks++
	s.lastStatus = "rolled_back"
	return ComponentReloadResult{
		ComponentID: s.id,
		Plane:       s.plane,
		Generation:  s.generation,
		RolledBack:  true,
	}, nil
}

func TestComponentReloadRegistryAndEndpoints(t *testing.T) {
	srv := newTestServer(t)
	stub := &stubComponentReloader{id: "scheduler", plane: "control"}
	srv.RegisterComponentReloader(stub)

	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	t.Run("list_registered_components", func(t *testing.T) {
		resp, err := http.Get(ts.URL + "/v1/fak/components")
		if err != nil {
			t.Fatal(err)
		}
		defer resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("GET /v1/fak/components status = %d, want 200", resp.StatusCode)
		}
		var body ComponentListResponse
		if err := json.NewDecoder(resp.Body).Decode(&body); err != nil {
			t.Fatalf("decode list: %v", err)
		}
		if len(body.Components) != 1 || body.Components[0].ComponentID != "scheduler" || body.Components[0].Plane != "control" {
			t.Fatalf("unexpected components list: %+v", body.Components)
		}
	})

	t.Run("reload_component_with_payload", func(t *testing.T) {
		resp, err := http.Post(ts.URL+"/v1/fak/components/reload", "application/json", strings.NewReader(`{"component_id":"scheduler","payload":{"mode":"strict"}}`))
		if err != nil {
			t.Fatal(err)
		}
		defer resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("POST /v1/fak/components/reload status = %d, want 200", resp.StatusCode)
		}
		var res ComponentReloadResult
		if err := json.NewDecoder(resp.Body).Decode(&res); err != nil {
			t.Fatalf("decode reload result: %v", err)
		}
		if res.ComponentID != "scheduler" || res.Generation != 1 || !res.Reloaded || !strings.Contains(res.Summary, "strict") {
			t.Fatalf("unexpected reload result: %+v", res)
		}
	})

	t.Run("rollback_component", func(t *testing.T) {
		resp, err := http.Post(ts.URL+"/v1/fak/components/reload", "application/json", strings.NewReader(`{"component_id":"scheduler","payload":{"mode":"fast"}}`))
		if err != nil {
			t.Fatal(err)
		}
		resp.Body.Close()

		rbResp, err := http.Post(ts.URL+"/v1/fak/components/rollback", "application/json", strings.NewReader(`{"component_id":"scheduler","generation":1}`))
		if err != nil {
			t.Fatal(err)
		}
		defer rbResp.Body.Close()
		if rbResp.StatusCode != http.StatusOK {
			t.Fatalf("POST /v1/fak/components/rollback status = %d, want 200", rbResp.StatusCode)
		}
		var res ComponentReloadResult
		if err := json.NewDecoder(rbResp.Body).Decode(&res); err != nil {
			t.Fatalf("decode rollback result: %v", err)
		}
		if res.ComponentID != "scheduler" || res.Generation != 1 || !res.RolledBack {
			t.Fatalf("unexpected rollback result: %+v", res)
		}
	})

	t.Run("unknown_component_returns_404", func(t *testing.T) {
		r1, err := http.Post(ts.URL+"/v1/fak/components/reload", "application/json", strings.NewReader(`{"component_id":"missing"}`))
		if err != nil {
			t.Fatal(err)
		}
		r1.Body.Close()
		if r1.StatusCode != http.StatusNotFound {
			t.Fatalf("reload unknown status = %d, want 404", r1.StatusCode)
		}

		r2, err := http.Post(ts.URL+"/v1/fak/components/rollback", "application/json", strings.NewReader(`{"component_id":"missing","generation":1}`))
		if err != nil {
			t.Fatal(err)
		}
		r2.Body.Close()
		if r2.StatusCode != http.StatusNotFound {
			t.Fatalf("rollback unknown status = %d, want 404", r2.StatusCode)
		}
	})

	t.Run("invalid_json_returns_400", func(t *testing.T) {
		r1, err := http.Post(ts.URL+"/v1/fak/components/reload", "application/json", strings.NewReader(`{invalid`))
		if err != nil {
			t.Fatal(err)
		}
		r1.Body.Close()
		if r1.StatusCode != http.StatusBadRequest {
			t.Fatalf("reload invalid json status = %d, want 400", r1.StatusCode)
		}

		r2, err := http.Post(ts.URL+"/v1/fak/components/rollback", "application/json", strings.NewReader(`{invalid`))
		if err != nil {
			t.Fatal(err)
		}
		r2.Body.Close()
		if r2.StatusCode != http.StatusBadRequest {
			t.Fatalf("rollback invalid json status = %d, want 400", r2.StatusCode)
		}
	})
}

func TestComponentReloadBuiltinAdapters(t *testing.T) {
	srv := newTestServer(t)
	rolledBack := 0
	srv.reloadPolicy = func(context.Context) (PolicyReloadResponse, error) {
		return PolicyReloadResponse{
			Reloaded:        true,
			Source:          "floor.json",
			Summary:         "ok",
			EffectiveDigest: "sha256:abc",
			Rollback:        func() { rolledBack++ },
		}, nil
	}

	watcher, manifestPath := newRouteReloadWatcher(t, "model-v1")
	srv.SetRouteWatcher(watcher)

	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	resp, err := http.Get(ts.URL + "/v1/fak/components")
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("GET /v1/fak/components status = %d, want 200", resp.StatusCode)
	}
	var list ComponentListResponse
	if err := json.NewDecoder(resp.Body).Decode(&list); err != nil {
		t.Fatalf("decode list: %v", err)
	}
	found := map[string]ComponentReloadStatus{}
	for _, c := range list.Components {
		found[c.ComponentID] = c
	}
	if !found["policy"].Configured || found["policy"].Plane != "policy" {
		t.Fatalf("expected configured policy component, got %+v", found["policy"])
	}
	if !found["route"].Configured || found["route"].Plane != "route" {
		t.Fatalf("expected configured route component, got %+v", found["route"])
	}

	rPolicy, err := http.Post(ts.URL+"/v1/fak/components/reload", "application/json", strings.NewReader(`{"component_id":"policy"}`))
	if err != nil {
		t.Fatal(err)
	}
	defer rPolicy.Body.Close()
	if rPolicy.StatusCode != http.StatusOK {
		t.Fatalf("policy reload status = %d, want 200", rPolicy.StatusCode)
	}
	var policyRes ComponentReloadResult
	if err := json.NewDecoder(rPolicy.Body).Decode(&policyRes); err != nil {
		t.Fatalf("decode policy reload: %v", err)
	}
	if policyRes.Generation != 1 || !policyRes.Reloaded || policyRes.Digest != "sha256:abc" {
		t.Fatalf("unexpected policy reload result: %+v", policyRes)
	}

	rbPolicy, err := http.Post(ts.URL+"/v1/fak/components/rollback", "application/json", strings.NewReader(`{"component_id":"policy","generation":1}`))
	if err != nil {
		t.Fatal(err)
	}
	rbPolicy.Body.Close()
	if rbPolicy.StatusCode != http.StatusOK || rolledBack != 1 {
		t.Fatalf("policy rollback status=%d rolledBack=%d, want 200 and 1", rbPolicy.StatusCode, rolledBack)
	}

	writeRouteManifest(t, manifestPath, "model-v2")
	rRoute, err := http.Post(ts.URL+"/v1/fak/components/reload", "application/json", strings.NewReader(`{"component_id":"route"}`))
	if err != nil {
		t.Fatal(err)
	}
	defer rRoute.Body.Close()
	if rRoute.StatusCode != http.StatusOK {
		t.Fatalf("route reload status = %d, want 200", rRoute.StatusCode)
	}
	var routeRes ComponentReloadResult
	if err := json.NewDecoder(rRoute.Body).Decode(&routeRes); err != nil {
		t.Fatalf("decode route reload: %v", err)
	}
	if !routeRes.Reloaded || routeRes.Source != manifestPath {
		t.Fatalf("unexpected route reload result: %+v", routeRes)
	}
}

func TestComponentReloadConcurrentSafety(t *testing.T) {
	srv := newTestServer(t)
	stub := &stubComponentReloader{id: "kv", plane: "cache"}
	srv.RegisterComponentReloader(stub)

	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	var wg sync.WaitGroup
	errs := make(chan error, 60)
	for i := 0; i < 10; i++ {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			srv.RegisterComponentReloader(&stubComponentReloader{
				id:    fmt.Sprintf("worker-%d", idx%3),
				plane: "control",
			})
			_ = srv.ComponentReloaders()
		}(i)

		wg.Add(1)
		go func() {
			defer wg.Done()
			r, err := http.Post(ts.URL+"/v1/fak/components/reload", "application/json", strings.NewReader(`{"component_id":"kv","payload":{"n":1}}`))
			if err != nil {
				errs <- err
				return
			}
			r.Body.Close()
			if r.StatusCode != http.StatusOK {
				errs <- fmt.Errorf("reload status = %d", r.StatusCode)
			}
		}()

		wg.Add(1)
		go func() {
			defer wg.Done()
			r, err := http.Get(ts.URL + "/v1/fak/components")
			if err != nil {
				errs <- err
				return
			}
			r.Body.Close()
			if r.StatusCode != http.StatusOK {
				errs <- fmt.Errorf("list status = %d", r.StatusCode)
			}
		}()
	}

	done := make(chan struct{})
	go func() {
		wg.Wait()
		close(done)
	}()
	select {
	case <-done:
	case <-time.After(10 * time.Second):
		t.Fatal("concurrent test timed out")
	}
	close(errs)
	for err := range errs {
		if err != nil {
			t.Fatal(err)
		}
	}
}

type stubOpComponentReloader struct {
	stubComponentReloader
	lastRollbackOp  string
	lastRollbackGen int
	rollbackCalls   int
	rollbackOpCalls int
}

func (s *stubOpComponentReloader) Rollback(_ context.Context, generation int) (ComponentReloadResult, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.rollbackCalls++
	s.lastRollbackOp = ""
	s.lastRollbackGen = generation
	s.generation = generation
	s.rollbacks++
	s.lastStatus = "rolled_back"
	return ComponentReloadResult{
		ComponentID: s.id,
		Plane:       s.plane,
		Generation:  generation,
		RolledBack:  true,
		Source:      "default",
	}, nil
}

func (s *stubOpComponentReloader) RollbackOp(_ context.Context, op string, generation int) (ComponentReloadResult, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.rollbackOpCalls++
	s.lastRollbackOp = op
	s.lastRollbackGen = generation
	s.generation = generation
	s.rollbacks++
	s.lastStatus = "rolled_back"
	return ComponentReloadResult{
		ComponentID: s.id,
		Plane:       s.plane,
		Generation:  generation,
		RolledBack:  true,
		Source:      op,
	}, nil
}

func TestComponentReloadRollbackOpSelector(t *testing.T) {
	srv := newTestServer(t)
	opStub := &stubOpComponentReloader{
		stubComponentReloader: stubComponentReloader{id: "kernel-ops", plane: "hardware"},
	}
	plainStub := &stubComponentReloader{id: "scheduler", plane: "control", generation: 2}
	srv.RegisterComponentReloader(opStub)
	srv.RegisterComponentReloader(plainStub)

	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()

	t.Run("explicit_op_routes_to_RollbackOp", func(t *testing.T) {
		resp, err := http.Post(ts.URL+"/v1/fak/components/rollback", "application/json", strings.NewReader(`{"component_id":"kernel-ops","op":"rmsnorm","generation":1}`))
		if err != nil {
			t.Fatal(err)
		}
		defer resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("status = %d, want 200", resp.StatusCode)
		}
		var res ComponentReloadResult
		if err := json.NewDecoder(resp.Body).Decode(&res); err != nil {
			t.Fatalf("decode: %v", err)
		}
		if !res.RolledBack || res.Generation != 1 || res.Source != "rmsnorm" {
			t.Fatalf("unexpected result: %+v", res)
		}
		if opStub.rollbackOpCalls != 1 || opStub.lastRollbackOp != "rmsnorm" || opStub.lastRollbackGen != 1 {
			t.Fatalf("unexpected opStub state: calls=%d op=%q gen=%d", opStub.rollbackOpCalls, opStub.lastRollbackOp, opStub.lastRollbackGen)
		}
	})

	t.Run("empty_op_routes_to_legacy_Rollback", func(t *testing.T) {
		resp, err := http.Post(ts.URL+"/v1/fak/components/rollback", "application/json", strings.NewReader(`{"component_id":"kernel-ops","generation":2}`))
		if err != nil {
			t.Fatal(err)
		}
		defer resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("status = %d, want 200", resp.StatusCode)
		}
		var res ComponentReloadResult
		if err := json.NewDecoder(resp.Body).Decode(&res); err != nil {
			t.Fatalf("decode: %v", err)
		}
		if !res.RolledBack || res.Generation != 2 || res.Source != "default" {
			t.Fatalf("unexpected result: %+v", res)
		}
		if opStub.rollbackCalls != 1 || opStub.lastRollbackGen != 2 {
			t.Fatalf("unexpected legacy rollback state: calls=%d gen=%d", opStub.rollbackCalls, opStub.lastRollbackGen)
		}
	})

	t.Run("unsupported_op_selector_returns_400", func(t *testing.T) {
		resp, err := http.Post(ts.URL+"/v1/fak/components/rollback", "application/json", strings.NewReader(`{"component_id":"scheduler","op":"rmsnorm","generation":1}`))
		if err != nil {
			t.Fatal(err)
		}
		defer resp.Body.Close()
		if resp.StatusCode != http.StatusBadRequest {
			t.Fatalf("status = %d, want 400", resp.StatusCode)
		}
	})
}
