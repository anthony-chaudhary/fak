package gateway

import (
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
)

func TestComponentReloadStressConcurrentAndAuth(t *testing.T) {
	const adminKey = "admin-op-key"
	const inferKey = "infer-only-key"

	srv, err := New(Config{
		EngineID:      "mock",
		Model:         "m",
		RequireKey:    adminKey,
		KeyPrincipals: map[string]string{inferKey: "tenant-a"},
	})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	srv.RegisterComponentReloader(&stubComponentReloader{id: "scheduler", plane: "control"})

	ts := httptest.NewServer(srv.Handler())
	defer ts.Close()
	client := ts.Client()

	doReq := func(method, path, key, body string) (int, error) {
		var r io.Reader
		if body != "" {
			r = strings.NewReader(body)
		}
		req, err := http.NewRequest(method, ts.URL+path, r)
		if err != nil {
			return 0, err
		}
		req.Header.Set("Authorization", "Bearer "+key)
		if body != "" {
			req.Header.Set("Content-Type", "application/json")
		}
		resp, err := client.Do(req)
		if err != nil {
			return 0, err
		}
		_, _ = io.Copy(io.Discard, resp.Body)
		resp.Body.Close()
		return resp.StatusCode, nil
	}

	t.Run("auth_scopes", func(t *testing.T) {
		authCases := []struct {
			method string
			path   string
			body   string
		}{
			{http.MethodGet, "/v1/fak/components", ""},
			{http.MethodPost, "/v1/fak/components/reload", `{"component_id":"scheduler","payload":{"mode":"strict"}}`},
			{http.MethodPost, "/v1/fak/components/rollback", `{"component_id":"scheduler","generation":1}`},
		}
		for _, tc := range authCases {
			code, err := doReq(tc.method, tc.path, inferKey, tc.body)
			if err != nil {
				t.Fatalf("%s %s inferKey: %v", tc.method, tc.path, err)
			}
			if code != http.StatusForbidden {
				t.Fatalf("%s %s with inference key status = %d, want 403", tc.method, tc.path, code)
			}
		}

		if code, err := doReq(http.MethodGet, "/v1/fak/components", adminKey, ""); err != nil || code != http.StatusOK {
			t.Fatalf("GET /v1/fak/components with admin key = %d, err=%v", code, err)
		}
		if code, err := doReq(http.MethodPost, "/v1/fak/components/reload", adminKey, `{"component_id":"scheduler","payload":{"mode":"warm"}}`); err != nil || code != http.StatusOK {
			t.Fatalf("POST /v1/fak/components/reload with admin key = %d, err=%v", code, err)
		}
		if code, err := doReq(http.MethodPost, "/v1/fak/components/rollback", adminKey, `{"component_id":"scheduler","generation":1}`); err != nil || code != http.StatusOK {
			t.Fatalf("POST /v1/fak/components/rollback with admin key = %d, err=%v", code, err)
		}
	})

	t.Run("concurrent_stress", func(t *testing.T) {
		const workers = 12
		const iters = 25
		errCh := make(chan error, workers*iters)
		var wg sync.WaitGroup

		for g := 0; g < workers; g++ {
			wg.Add(1)
			go func(id int) {
				defer wg.Done()
				for i := 0; i < iters; i++ {
					switch (id + i) % 4 {
					case 0:
						code, err := doReq(http.MethodGet, "/v1/fak/components", adminKey, "")
						if err != nil || code != http.StatusOK {
							errCh <- fmt.Errorf("admin GET = %d, err=%v", code, err)
							return
						}
					case 1:
						code, err := doReq(http.MethodPost, "/v1/fak/components/reload", adminKey, fmt.Sprintf(`{"component_id":"scheduler","payload":{"iter":"%d"}}`, i))
						if err != nil || code != http.StatusOK {
							errCh <- fmt.Errorf("admin reload = %d, err=%v", code, err)
							return
						}
					case 2:
						code, err := doReq(http.MethodPost, "/v1/fak/components/rollback", adminKey, `{"component_id":"scheduler","generation":1}`)
						if err != nil || code >= http.StatusInternalServerError {
							errCh <- fmt.Errorf("admin rollback = %d, err=%v", code, err)
							return
						}
					case 3:
						code, err := doReq(http.MethodPost, "/v1/fak/components/reload", inferKey, `{"component_id":"scheduler"}`)
						if err != nil || code != http.StatusForbidden {
							errCh <- fmt.Errorf("infer reload = %d, err=%v", code, err)
							return
						}
					}
				}
			}(g)
		}

		wg.Wait()
		close(errCh)
		for err := range errCh {
			t.Fatalf("concurrent request failed: %v", err)
		}
	})
}
