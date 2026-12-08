// Command local-router starts `fak serve` on the committed hybrid router config,
// prints the live routing status, then stops the server.
//
// Offline by design: --mock serves scripted responses, so this needs no local
// model server, no API keys, and no network. It proves the roster and manifest
// parse and bind, not that a real model answers.
//
// Run it from the repository root:
//
//	go run ./examples/local-router
//
// FAK_ROUTER_ADDR overrides the listen address (default 127.0.0.1:18190).
// FAK_BIN uses a prebuilt fak binary instead of building ./cmd/fak.
package main

import (
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"time"

	"github.com/anthony-chaudhary/fak/internal/windowgate"
)

const (
	defaultAddr  = "127.0.0.1:18190"
	accountsFile = "examples/local-router/accounts.json"
	manifestFile = "examples/local-router/manifest.json"
	statusWait   = 60 * time.Second
)

func main() {
	if err := run(); err != nil {
		fmt.Printf("[local-router] %v\n", err)
		os.Exit(1)
	}
}

func logf(format string, args ...any) {
	fmt.Printf("[local-router] "+format+"\n", args...)
}

func run() error {
	if _, err := exec.LookPath("go"); err != nil {
		return fmt.Errorf("Go not found - install from https://go.dev/dl")
	}
	if _, err := os.Stat(accountsFile); err != nil {
		return fmt.Errorf("run from the repository root (cannot find %s): %w", accountsFile, err)
	}

	tmp, err := os.MkdirTemp("", "local-router-")
	if err != nil {
		return err
	}
	defer os.RemoveAll(tmp)

	fakBin := os.Getenv("FAK_BIN")
	if fakBin == "" {
		fakBin = filepath.Join(tmp, "fak"+exeSuffix())
		logf("building fak (cold Go cache can take several minutes)")
		build := exec.Command("go", "build", "-o", fakBin, "./cmd/fak")
		windowgate.ConfigureBackgroundCommand(build)
		build.Stdout, build.Stderr = os.Stdout, os.Stderr
		if err := build.Run(); err != nil {
			return fmt.Errorf("building fak: %w", err)
		}
	}

	addr := os.Getenv("FAK_ROUTER_ADDR")
	if addr == "" {
		addr = defaultAddr
	}
	logf("roster:   %s", accountsFile)
	logf("manifest: %s", manifestFile)
	logf("serving on %s (--mock: scripted responses, no model, no keys)", addr)

	logPath := filepath.Join(tmp, "serve.log")
	logFile, err := os.Create(logPath)
	if err != nil {
		return err
	}
	serve := exec.Command(fakBin, "serve", "--addr", addr, "--mock",
		"--route-accounts", accountsFile,
		"--route-manifest", manifestFile,
		"--guard")
	serve.Stdout, serve.Stderr = logFile, logFile
	if err := serve.Start(); err != nil {
		logFile.Close()
		return fmt.Errorf("starting fak serve: %w", err)
	}
	done := make(chan struct{})
	go func() {
		_ = serve.Wait()
		close(done)
	}()
	defer func() {
		select {
		case <-done:
		default:
			_ = serve.Process.Kill()
			<-done
		}
	}()

	body, err := waitForStatus("http://"+addr+"/v1/router/status", done, statusWait)
	if err != nil {
		logFile.Close()
		dumpLog(logPath)
		return err
	}
	logFile.Close()

	logf("GET /v1/router/status")
	if _, err := os.Stdout.Write(body); err != nil {
		return err
	}
	fmt.Println()
	return nil
}

// waitForStatus polls url until it returns 200, the server process exits, or the
// timeout passes. It returns the response body on success.
func waitForStatus(url string, serveDone <-chan struct{}, timeout time.Duration) ([]byte, error) {
	client := &http.Client{Timeout: 2 * time.Second}
	deadline := time.Now().Add(timeout)
	for {
		select {
		case <-serveDone:
			return nil, fmt.Errorf("fak serve exited early")
		default:
		}
		if resp, err := client.Get(url); err == nil {
			body, readErr := io.ReadAll(resp.Body)
			resp.Body.Close()
			if readErr == nil && resp.StatusCode == http.StatusOK {
				return body, nil
			}
		}
		if time.Now().After(deadline) {
			return nil, fmt.Errorf("no /v1/router/status after %s", timeout)
		}
		time.Sleep(time.Second)
	}
}

func dumpLog(path string) {
	data, err := os.ReadFile(path)
	if err != nil {
		return
	}
	fmt.Println("[local-router] fak serve log:")
	os.Stdout.Write(data)
}

func exeSuffix() string {
	if runtime.GOOS == "windows" {
		return ".exe"
	}
	return ""
}
