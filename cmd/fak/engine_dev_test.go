package main

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"strings"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/pkg/enginekit"
)

func TestEngineDevCLIUsageAndMissingSource(t *testing.T) {
	var out, errOut bytes.Buffer
	if code := runEngineCommand(&out, &errOut, []string{"dev"}); code != 2 {
		t.Fatalf("dev without flags code=%d, want 2", code)
	}
	if !strings.Contains(errOut.String(), "usage: fak engine dev") {
		t.Fatalf("unexpected usage stderr: %s", errOut.String())
	}

	out.Reset()
	errOut.Reset()
	if code := runEngineCommand(&out, &errOut, []string{
		"dev", "--url", "http://127.0.0.1:9999", "--component", "decode-kernel", "--source", "nonexistent_source.go",
	}); code != 1 {
		t.Fatalf("dev missing source code=%d, want 1", code)
	}
}

func TestEngineDevStreamsReloadAndTelemetry(t *testing.T) {
	_, srv := newTestHotReloadServer(t)
	srcDir := t.TempDir()
	srcPath := writeCLIKernelSource(t, srcDir, "dev_kernel.go", "dev:", 8.0)

	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()

	var out, errOut bytes.Buffer
	done := make(chan int, 1)
	go func() {
		done <- runEngineDevWithContext(ctx, &out, &errOut, []string{
			"--url", srv.URL,
			"--component", "decode-kernel",
			"--plane", "hardware",
			"--source", srcPath,
			"--interval", "20ms",
			"--telemetry-interval", "0s",
			"--parity=false",
			"--rollback-on-regression=false",
			"--max-events", "2",
			"--json",
		})
	}()

	time.Sleep(80 * time.Millisecond)
	writeCLIKernelSource(t, srcDir, "dev_kernel.go", "dev:", 4.0)

	select {
	case code := <-done:
		if code != 0 {
			t.Fatalf("dev exited with code=%d, stdout=%s, stderr=%s", code, out.String(), errOut.String())
		}
	case <-ctx.Done():
		t.Fatalf("dev timed out: stdout=%s stderr=%s", out.String(), errOut.String())
	}

	lines := strings.Split(strings.TrimSpace(out.String()), "\n")
	if len(lines) != 2 {
		t.Fatalf("got %d lines, want 2: %s", len(lines), out.String())
	}

	var first, second engineDevOutput
	if err := json.Unmarshal([]byte(lines[0]), &first); err != nil {
		t.Fatalf("unmarshal line 0: %v (%s)", err, lines[0])
	}
	if err := json.Unmarshal([]byte(lines[1]), &second); err != nil {
		t.Fatalf("unmarshal line 1: %v (%s)", err, lines[1])
	}
	if first.Kind != "event" || first.Event == nil || first.Event.Type != enginekit.EventTypeReload {
		t.Fatalf("unexpected first dev output: %+v", first)
	}
	if second.Kind != "telemetry" || second.Telemetry == nil || second.Telemetry.Generation != 2 {
		t.Fatalf("unexpected second dev output: %+v", second)
	}

	polResp, err := srv.Client().Post(srv.URL+"/v1/engine/rsi/policy", "application/json", bytes.NewBufferString(`{"version":"v1","hypothesis":"dev-test"}`))
	if err != nil {
		t.Fatalf("POST policy: %v", err)
	}
	polResp.Body.Close()
	if polResp.StatusCode != http.StatusOK {
		t.Fatalf("policy status = %d", polResp.StatusCode)
	}
}
