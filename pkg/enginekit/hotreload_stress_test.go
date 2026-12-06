package enginekit

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
)

func TestHotReloadStressConcurrentTurnsAndSwaps(t *testing.T) {
	eng := testHotReloadEngine(t, false)
	r := NewRunner(eng, *makeDecodeHook("v1", 10.0))
	ts := httptest.NewServer(NewHTTPHandler(r))
	defer ts.Close()

	client := ts.Client()
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	var (
		wg      sync.WaitGroup
		swapErr atomic.Value
		done    = make(chan struct{})
	)

	wg.Add(1)
	go func() {
		defer wg.Done()
		for cycle := 0; ; cycle++ {
			select {
			case <-done:
				return
			default:
			}
			rec, err := r.HotReload(ctx, HotReloadRequest{
				ComponentID: "decode-v1",
				Plane:       PlaneDecoding,
				Hook:        makeDecodeHook("v2", 5.0),
				Provenance:  Provenance{Source: "stress", Version: fmt.Sprintf("2.%d.0", cycle)},
			})
			if err != nil {
				swapErr.Store(fmt.Errorf("HotReload cycle %d: %w", cycle, err))
				return
			}
			if rec.Status != HotReloadApplied {
				swapErr.Store(fmt.Errorf("HotReload cycle %d status = %s", cycle, rec.Status))
				return
			}
			if _, err := r.Rollback(ctx, 1); err != nil {
				swapErr.Store(fmt.Errorf("Rollback cycle %d: %w", cycle, err))
				return
			}
			if cycle >= 12 {
				select {
				case <-done:
					return
				default:
				}
			}
		}
	}()

	const workers = 16
	const iters = 25
	errCh := make(chan error, workers*iters)
	var turnWG sync.WaitGroup
	for g := 0; g < workers; g++ {
		turnWG.Add(1)
		go func(id int) {
			defer turnWG.Done()
			for i := 0; i < iters; i++ {
				body := fmt.Sprintf(`{"messages":[{"role":"user","content":"turn-%d-%d"}],"max_tokens":4}`, id, i)
				resp, err := client.Post(ts.URL+"/v1/chat/completions", "application/json", strings.NewReader(body))
				if err != nil {
					errCh <- err
					return
				}
				var parsed chatCompletionResponse
				decErr := json.NewDecoder(resp.Body).Decode(&parsed)
				resp.Body.Close()
				if resp.StatusCode >= 500 {
					errCh <- fmt.Errorf("unexpected 5xx status %d", resp.StatusCode)
					return
				}
				if resp.StatusCode != http.StatusOK {
					errCh <- fmt.Errorf("status = %d, want 200", resp.StatusCode)
					return
				}
				if decErr != nil {
					errCh <- fmt.Errorf("decode response: %w", decErr)
					return
				}
				hdrGen := resp.Header.Get("X-Fak-Engine-Generation")
				if hdrGen == "" || hdrGen != strconv.Itoa(parsed.FakReceipt.Generation) {
					errCh <- fmt.Errorf("header generation %q != receipt generation %d", hdrGen, parsed.FakReceipt.Generation)
					return
				}
				hdrDigest := resp.Header.Get("X-Fak-Spec-Digest")
				if parsed.FakReceipt.SpecDigest == "" || hdrDigest != parsed.FakReceipt.SpecDigest {
					errCh <- fmt.Errorf("header spec digest %q != receipt spec digest %q", hdrDigest, parsed.FakReceipt.SpecDigest)
					return
				}
			}
		}(g)
	}

	turnWG.Wait()
	close(done)
	wg.Wait()
	close(errCh)

	if v := swapErr.Load(); v != nil {
		t.Fatalf("swapper failed: %v", v)
	}
	for err := range errCh {
		t.Fatalf("concurrent turn failed: %v", err)
	}
}

func TestHotReloadStressCrashingKernelAndLockedFloor(t *testing.T) {
	srcDir := t.TempDir()
	crashSrc := filepath.Join(srcDir, "crash_kernel.go")
	if err := os.WriteFile(crashSrc, []byte("package main\nimport \"os\"\nfunc main() {\n\t_, _ = os.Stderr.WriteString(\"kernel crashed\\n\")\n\tos.Exit(2)\n}\n"), 0o644); err != nil {
		t.Fatalf("write crash kernel source: %v", err)
	}
	ext := ""
	if runtime.GOOS == "windows" {
		ext = ".exe"
	}
	crashBin := filepath.Join(srcDir, "crash_kernel"+ext)
	buildCmd := exec.Command("go", "build", "-o", crashBin, crashSrc)
	if out, err := buildCmd.CombinedOutput(); err != nil {
		t.Fatalf("build crash kernel: %v\n%s", err, out)
	}

	eng := testHotReloadEngine(t, true)
	r := NewRunner(eng, *makeDecodeHook("active", 8.0))
	h := NewHTTPHandler(r)

	postJSON := func(path string, payload any) *httptest.ResponseRecorder {
		raw, err := json.Marshal(payload)
		if err != nil {
			t.Fatalf("marshal %s: %v", path, err)
		}
		req := httptest.NewRequest(http.MethodPost, path, bytes.NewReader(raw))
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)
		return rec
	}

	crashRec := postJSON("/v1/engine/components/reload", HotReloadRequest{
		ComponentID:  "decode-v1",
		Plane:        PlaneDecoding,
		ArtifactPath: crashBin,
	})
	if crashRec.Code == http.StatusOK {
		t.Fatalf("crashing kernel reload unexpectedly succeeded: %s", crashRec.Body.String())
	}
	if r.Generation() != 1 {
		t.Fatalf("Generation() = %d, want 1 after crashing kernel", r.Generation())
	}

	chatReq := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{"tenant_id":"tenant-1","messages":[{"role":"user","content":"still-alive"}],"max_tokens":4}`))
	chatRec := httptest.NewRecorder()
	h.ServeHTTP(chatRec, chatReq)
	if chatRec.Code != http.StatusOK {
		t.Fatalf("chat after crashing kernel = %d, want 200, body=%s", chatRec.Code, chatRec.Body.String())
	}
	var chatResp chatCompletionResponse
	if err := json.Unmarshal(chatRec.Body.Bytes(), &chatResp); err != nil {
		t.Fatalf("decode chat response: %v", err)
	}
	if chatResp.Choices[0].Message.Content != "active:still-alive" || chatResp.FakReceipt.Generation != 1 {
		t.Fatalf("active generation wedged after crashing kernel: %+v", chatResp)
	}

	floorCases := []struct {
		name string
		cfg  map[string]string
	}{
		{name: "drop_locked_floors", cfg: map[string]string{"locked_floors": "tenant_isolation"}},
		{name: "drop_zero_egress", cfg: map[string]string{"zero_egress": "false"}},
		{name: "drop_signed_receipts", cfg: map[string]string{"signed_receipts": "false"}},
	}
	for _, tc := range floorCases {
		t.Run(tc.name, func(t *testing.T) {
			rec := postJSON("/v1/engine/components/reload", HotReloadRequest{
				ComponentID: "cyber-floor",
				Plane:       PlaneCyber,
				Config:      tc.cfg,
			})
			if rec.Code != http.StatusForbidden {
				t.Fatalf("status = %d, want 403, body=%s", rec.Code, rec.Body.String())
			}
			if r.Generation() != 1 {
				t.Fatalf("Generation() = %d, want 1", r.Generation())
			}
		})
	}
}
