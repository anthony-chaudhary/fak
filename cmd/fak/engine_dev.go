package main

import (
	"bufio"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"io/fs"
	"net/http"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync/atomic"
	"time"

	"github.com/anthony-chaudhary/fak/pkg/enginekit"
)

type engineTelemetrySnapshot struct {
	ContractVersion    string                       `json:"contract_version"`
	EngineID           string                       `json:"engine_id"`
	SpecDigest         string                       `json:"spec_digest"`
	Generation         int                          `json:"generation"`
	ControlState       enginekit.ControlState       `json:"control_state"`
	PolicyHistoryDepth int                          `json:"policy_history_depth"`
	Telemetry          enginekit.TrafficObservation `json:"telemetry"`
}

type engineDevOutput struct {
	Kind      string                      `json:"kind"`
	Event     *enginekit.EngineEvent      `json:"event,omitempty"`
	Receipt   *enginekit.HotReloadReceipt `json:"receipt,omitempty"`
	Telemetry *engineTelemetrySnapshot    `json:"telemetry,omitempty"`
}

func runEngineDev(stdout, stderr io.Writer, argv []string) int {
	return runEngineDevWithContext(context.Background(), stdout, stderr, argv)
}

func runEngineDevWithContext(ctx context.Context, stdout, stderr io.Writer, argv []string) int {
	fs := flag.NewFlagSet("fak engine dev", flag.ContinueOnError)
	fs.SetOutput(stderr)
	addr := fs.String("url", "", "live enginekit HTTP base URL")
	component := fs.String("component", "", "component ID to watch and hot-reload")
	plane := fs.String("plane", string(enginekit.PlaneHardware), "target engine plane")
	source := fs.String("source", "", "source file or directory path to watch")
	toolchain := fs.String("toolchain", "", "kernel build toolchain (go, c-cc, nvcc-ptx)")
	buildCmd := fs.String("build-cmd", "", "custom space-separated build command with {source}/{output}")
	interval := fs.Duration("interval", 250*time.Millisecond, "source poll interval")
	telemetryInterval := fs.Duration("telemetry-interval", 2*time.Second, "telemetry poll interval")
	parity := fs.Bool("parity", true, "require output parity against baseline")
	rollbackOnReg := fs.Bool("rollback-on-regression", true, "automatically roll back on latency regression")
	maxEvents := fs.Int("max-events", 0, "stop after N dev events (0 = run until interrupted)")
	asJSON := fs.Bool("json", false, "emit machine-readable JSON")
	if err := fs.Parse(argv); err != nil {
		return 2
	}
	if fs.NArg() != 0 || strings.TrimSpace(*addr) == "" || strings.TrimSpace(*component) == "" || strings.TrimSpace(*source) == "" {
		fmt.Fprintln(stderr, "usage: fak engine dev --url <addr> --component <id> --source <path> [--plane hardware] [--interval 250ms] [--telemetry-interval 2s] [--parity] [--rollback-on-regression] [--toolchain go] [--build-cmd \"...\"] [--max-events N] [--json]")
		return 2
	}

	absSrc, err := filepath.Abs(*source)
	if err != nil {
		fmt.Fprintf(stderr, "fak engine dev: %v\n", err)
		return 1
	}
	lastHash, err := sourcePathSHA256(absSrc)
	if err != nil {
		fmt.Fprintf(stderr, "fak engine dev: %v\n", err)
		return 1
	}

	poll := *interval
	if poll <= 0 {
		poll = 250 * time.Millisecond
	}

	baseURL := normalizeEngineURL(*addr)
	loopCtx, cancel := context.WithCancel(ctx)
	defer cancel()

	sseCh := make(chan enginekit.EngineEvent, 32)
	var sseActive atomic.Bool
	go streamEngineEvents(loopCtx, baseURL, sseCh, &sseActive)

	watchTicker := time.NewTicker(poll)
	defer watchTicker.Stop()

	var telCh <-chan time.Time
	if *telemetryInterval > 0 {
		telTicker := time.NewTicker(*telemetryInterval)
		defer telTicker.Stop()
		telCh = telTicker.C
	}

	emitted := 0
	emitRecord := func(rec engineDevOutput) bool {
		if *asJSON {
			if code := writeJSONLine(stdout, stderr, rec); code != 0 {
				return false
			}
		} else {
			fmt.Fprintln(stdout, formatEngineDevOutput(rec))
		}
		emitted++
		return *maxEvents > 0 && emitted >= *maxEvents
	}

	emitTelemetry := func() bool {
		snap, err := fetchEngineTelemetry(baseURL)
		if err != nil {
			return false
		}
		return emitRecord(engineDevOutput{Kind: "telemetry", Telemetry: &snap})
	}

	for {
		select {
		case <-loopCtx.Done():
			return 0
		case ev := <-sseCh:
			evCopy := ev
			if emitRecord(engineDevOutput{Kind: "event", Event: &evCopy}) {
				return 0
			}
		case <-watchTicker.C:
			curHash, err := sourcePathSHA256(absSrc)
			if err != nil || curHash == lastHash {
				continue
			}
			lastHash = curHash
			reqBody := enginekit.HotReloadRequest{
				ComponentID:          *component,
				Plane:                enginekit.EnginePlane(*plane),
				SourcePath:           absSrc,
				Toolchain:            *toolchain,
				BuildCmd:             strings.Fields(*buildCmd),
				RequireParity:        *parity,
				RollbackOnRegression: *rollbackOnReg,
			}
			status, raw, usedFakAPI, err := doEngineReloadRequest(baseURL, reqBody)
			if err != nil {
				fmt.Fprintf(stderr, "fak engine dev: %v\n", err)
				continue
			}
			receipt, ok := decodeHotReloadReceipt(status, raw, usedFakAPI)
			if !ok {
				fmt.Fprintf(stderr, "fak engine dev: %s\n", extractEngineHTTPError(status, raw))
				continue
			}
			if sseActive.Load() {
				select {
				case ev := <-sseCh:
					evCopy := ev
					if emitRecord(engineDevOutput{Kind: "event", Event: &evCopy}) {
						return 0
					}
				case <-time.After(100 * time.Millisecond):
				case <-loopCtx.Done():
					return 0
				}
			} else {
				recCopy := receipt
				if emitRecord(engineDevOutput{Kind: "reload", Receipt: &recCopy}) {
					return 0
				}
			}
			if emitTelemetry() {
				return 0
			}
		case <-telCh:
			if emitTelemetry() {
				return 0
			}
		}
	}
}

func streamEngineEvents(ctx context.Context, baseURL string, out chan<- enginekit.EngineEvent, active *atomic.Bool) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, baseURL+"/v1/engine/events?stream=1", nil)
	if err != nil {
		return
	}
	client := &http.Client{}
	resp, err := client.Do(req)
	if err != nil {
		return
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return
	}
	active.Store(true)
	defer active.Store(false)

	scanner := bufio.NewScanner(resp.Body)
	scanner.Buffer(make([]byte, 0, 64*1024), 1024*1024)
	for scanner.Scan() {
		line := scanner.Text()
		if !strings.HasPrefix(line, "data: ") {
			continue
		}
		var ev enginekit.EngineEvent
		if err := json.Unmarshal([]byte(strings.TrimPrefix(line, "data: ")), &ev); err != nil {
			continue
		}
		select {
		case out <- ev:
		case <-ctx.Done():
			return
		}
	}
}

func fetchEngineTelemetry(baseURL string) (engineTelemetrySnapshot, error) {
	status, raw, err := doEngineJSONRequest(http.MethodGet, baseURL+"/v1/engine/telemetry", nil)
	if err != nil {
		return engineTelemetrySnapshot{}, err
	}
	if status != http.StatusOK {
		return engineTelemetrySnapshot{}, fmt.Errorf("telemetry status %d: %s", status, extractEngineHTTPError(status, raw))
	}
	var snap engineTelemetrySnapshot
	if err := json.Unmarshal(raw, &snap); err != nil {
		return engineTelemetrySnapshot{}, err
	}
	return snap, nil
}

func sourcePathSHA256(path string) (string, error) {
	info, err := os.Stat(path)
	if err != nil {
		return "", err
	}
	if !info.IsDir() {
		return fileSHA256(path)
	}
	var files []string
	err = filepath.WalkDir(path, func(p string, d fs.DirEntry, walkErr error) error {
		if walkErr != nil {
			return walkErr
		}
		if d.IsDir() {
			return nil
		}
		files = append(files, p)
		return nil
	})
	if err != nil {
		return "", err
	}
	sort.Strings(files)
	h := sha256.New()
	for _, f := range files {
		rel, _ := filepath.Rel(path, f)
		raw, err := os.ReadFile(f)
		if err != nil {
			return "", err
		}
		h.Write([]byte(rel))
		h.Write([]byte{0})
		h.Write(raw)
		h.Write([]byte{0})
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

func formatEngineDevOutput(rec engineDevOutput) string {
	switch rec.Kind {
	case "event":
		if rec.Event == nil {
			return "EVENT | empty"
		}
		return fmt.Sprintf("EVENT | seq=%d type=%s gen=%d engine=%s spec=%s", rec.Event.Seq, rec.Event.Type, rec.Event.Generation, rec.Event.EngineID, rec.Event.SpecDigest)
	case "reload":
		if rec.Receipt == nil {
			return "RELOAD | empty"
		}
		return formatHotReloadVerdict(*rec.Receipt)
	case "telemetry":
		if rec.Telemetry == nil {
			return "TELEMETRY | empty"
		}
		t := rec.Telemetry
		return fmt.Sprintf("TELEMETRY | engine=%s gen=%d turns=%d admitted=%d avg_tau=%.2fms/tok avg_ttft=%.2fms kv=%.2f", t.EngineID, t.Generation, t.Telemetry.TotalTurns, t.Telemetry.AdmittedTurns, t.Telemetry.AvgTauMsPerTok, t.Telemetry.AvgTTFTMs, t.Telemetry.AvgKVPressure)
	default:
		return rec.Kind
	}
}
