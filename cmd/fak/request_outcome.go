package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"strings"
	"time"
)

type requestOutcomeCLIWire struct {
	Schema        string `json:"schema"`
	Availability  string `json:"availability"`
	Scope         string `json:"scope"`
	Persistence   string `json:"persistence"`
	MaxRecords    int    `json:"max_records"`
	MaxAgeSeconds int64  `json:"max_age_seconds"`
	Accounting    *struct {
		Offers     uint64 `json:"offers"`
		Dropped    uint64 `json:"dropped"`
		Evicted    uint64 `json:"evicted"`
		Expired    uint64 `json:"expired"`
		Duplicates uint64 `json:"duplicates"`
	} `json:"accounting,omitempty"`
	Record *struct {
		TraceID        string  `json:"trace_id"`
		Traceparent    string  `json:"traceparent"`
		Started        int64   `json:"started_unix_nanos"`
		Finished       int64   `json:"finished_unix_nanos"`
		Outcome        string  `json:"outcome"`
		TerminalSource string  `json:"terminal_source"`
		ErrorClass     string  `json:"terminal_error_class,omitempty"`
		Backend        *string `json:"backend"`
		Model          *string `json:"model"`
		Revision       *string `json:"revision"`
		IdentityStatus string  `json:"identity_status"`
	} `json:"record,omitempty"`
	Error *struct {
		Code    string `json:"code"`
		Message string `json:"message"`
	} `json:"error,omitempty"`
}

func runRequestOutcome(stdout, stderr io.Writer, argv []string) int {
	fs := flag.NewFlagSet("request-outcome", flag.ContinueOnError)
	fs.SetOutput(stderr)
	addr := fs.String("addr", "http://127.0.0.1:8080", "gateway base URL")
	traceID := fs.String("trace-id", "", "accepted X-Trace-Id to look up")
	traceparent := fs.String("traceparent", "", "server-assigned W3C traceparent to look up")
	tokenEnv := fs.String("token-env", "", "environment variable holding bearer token")
	asJSON := fs.Bool("json", false, "emit JSON payload")
	if !parseFlags(fs, argv) {
		return 2
	}
	id := strings.TrimSpace(*traceID)
	parent := strings.TrimSpace(*traceparent)
	if id == "" || parent == "" {
		fmt.Fprintln(stderr, "fak request-outcome: --trace-id and --traceparent are required")
		return 2
	}
	base := strings.TrimRight(strings.TrimSpace(*addr), "/")
	if !strings.HasPrefix(base, "http://") && !strings.HasPrefix(base, "https://") {
		base = "http://" + base
	}
	query := url.Values{"trace_id": {id}, "traceparent": {parent}}
	req, err := http.NewRequest(http.MethodGet, base+"/v1/fak/observation/requests?"+query.Encode(), nil)
	if err != nil {
		fmt.Fprintf(stderr, "fak request-outcome: build request: %v\n", err)
		return 2
	}
	if tok := resolveRequestOutcomeBearer(*tokenEnv); tok != "" {
		req.Header.Set("Authorization", "Bearer "+tok)
	}
	client := &http.Client{Timeout: 5 * time.Second}
	resp, err := client.Do(req)
	if err != nil {
		fmt.Fprintf(stderr, "fak request-outcome: request failed: %v\n", err)
		return 2
	}
	defer resp.Body.Close()
	body, err := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if err != nil {
		fmt.Fprintf(stderr, "fak request-outcome: read response: %v\n", err)
		return 2
	}
	var payload requestOutcomeCLIWire
	if jerr := json.Unmarshal(body, &payload); jerr != nil {
		fmt.Fprintf(stderr, "fak request-outcome: invalid JSON (status %d)\n", resp.StatusCode)
		return 2
	}
	if resp.StatusCode != http.StatusOK && resp.StatusCode != http.StatusNotFound {
		code := "http_error"
		msg := http.StatusText(resp.StatusCode)
		if payload.Error != nil && payload.Error.Code != "" {
			code, msg = payload.Error.Code, payload.Error.Message
		}
		fmt.Fprintf(stderr, "fak request-outcome: status %d (%s: %s)\n", resp.StatusCode, code, msg)
		return 2
	}
	if *asJSON {
		enc, _ := json.MarshalIndent(payload, "", "  ")
		fmt.Fprintln(stdout, string(enc))
	} else if payload.Record != nil {
		r := payload.Record
		fmt.Fprintf(stdout, "availability=%s persistence=%s outcome=%s source=%s identity_status=%s backend=%s model=%s revision=%s trace_id=%s traceparent=%s\n",
			payload.Availability, payload.Persistence, r.Outcome, r.TerminalSource, r.IdentityStatus,
			derefOr(r.Backend, "null"), derefOr(r.Model, "null"), derefOr(r.Revision, "null"),
			r.TraceID, r.Traceparent)
	} else {
		fmt.Fprintf(stdout, "availability=%s persistence=%s\n", payload.Availability, payload.Persistence)
	}
	if resp.StatusCode == http.StatusNotFound {
		return 1
	}
	return 0
}

func resolveRequestOutcomeBearer(explicitEnv string) string {
	if name := strings.TrimSpace(explicitEnv); name != "" {
		return strings.TrimSpace(os.Getenv(name))
	}
	for _, envName := range []string{"FAK_GATEWAY_TOKEN", "OPENAI_API_KEY"} {
		if v := strings.TrimSpace(os.Getenv(envName)); v != "" {
			return v
		}
	}
	return ""
}

func derefOr(p *string, fallback string) string {
	if p == nil {
		return fallback
	}
	return *p
}
