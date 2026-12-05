package gateway

import (
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"os"
	"strings"
	"time"
)

const epFollowerHeader = "X-Fak-EP-Follower"

const (
	epRouteChatCompletions = "/v1/chat/completions"
	epRouteCompletions     = "/v1/completions"
)

var epFanoutClient = &http.Client{}

func (s *Server) startEPFanoutFollowers(w http.ResponseWriter, r *http.Request, route string) (func(), bool) {
	if r.Header.Get(epFollowerHeader) != "" {
		return func() {}, true
	}
	urls := epFanoutURLsFromEnv(route)
	if len(urls) == 0 {
		return func() {}, true
	}
	body, err := io.ReadAll(http.MaxBytesReader(w, r.Body, maxTranscriptBody))
	if err != nil {
		writeErr(w, http.StatusBadRequest, "malformed request body: "+err.Error())
		return nil, false
	}
	r.Body = io.NopCloser(bytes.NewReader(body))
	var meta struct {
		Stream         bool            `json:"stream"`
		ResponseFormat json.RawMessage `json:"response_format"`
		Text           json.RawMessage `json:"text"`
	}
	if err := json.Unmarshal(body, &meta); err != nil {
		// Malformed bodies will be rejected by the normal decoder below.
		return func() {}, true
	}
	if route == epRouteChatCompletions && rejectInvalidResponseFormatCarrier(w, meta.ResponseFormat) {
		return nil, false
	}
	if route == epRouteResponses {
		format, ok := responsesTextResponseFormat(meta.Text)
		if !ok {
			writeErrCode(w, http.StatusBadRequest, "invalid_text_format", "text.format must be an object with a non-empty string type")
			return nil, false
		}
		if rejectInvalidResponseFormatCarrier(w, format) {
			return nil, false
		}
	}
	stream := meta.Stream
	inboundTrace := r.Header.Get(traceHeader)
	results := make(chan epFanoutResult, len(urls))
	for _, target := range urls {
		target := target
		go func() {
			req, err := http.NewRequestWithContext(r.Context(), http.MethodPost, target, bytes.NewReader(body))
			if err != nil {
				results <- epFanoutResult{target: target, err: err}
				return
			}
			req.Header.Set("Content-Type", "application/json")
			req.Header.Set(epFollowerHeader, "1")
			if inboundTrace != "" {
				req.Header.Set(traceHeader, inboundTrace)
			}
			resp, err := epFanoutClient.Do(req)
			if err != nil {
				results <- epFanoutResult{target: target, err: err}
				return
			}
			defer resp.Body.Close()
			var snippet []byte
			if stream {
				_, _ = io.Copy(io.Discard, resp.Body)
			} else {
				snippet, _ = io.ReadAll(io.LimitReader(resp.Body, 512))
			}
			results <- epFanoutResult{target: target, status: resp.StatusCode, body: string(snippet)}
		}()
	}
	return func() {
		timeout := durEnv("FAK_EP_FANOUT_WAIT_TIMEOUT_S", 5*time.Second)
		var timer <-chan time.Time
		if timeout > 0 {
			timer = time.After(timeout)
		}
		for range urls {
			select {
			case res := <-results:
				if res.err != nil {
					s.logEPFanout("gateway: EP fanout follower %s failed: %v", res.target, res.err)
					continue
				}
				if res.status < 200 || res.status >= 300 {
					s.logEPFanout("gateway: EP fanout follower %s status=%d body=%q", res.target, res.status, res.body)
				}
			case <-timer:
				s.logEPFanout("gateway: EP fanout follower wait timed out after %s", timeout)
				return
			}
		}
	}, true
}

type epFanoutResult struct {
	target string
	status int
	body   string
	err    error
}

func (s *Server) logEPFanout(format string, args ...any) {
	if s != nil && s.logf != nil {
		s.logf(format, args...)
	}
}

func epFanoutURLsFromEnv(route string) []string {
	raw := os.Getenv("FAK_EP_FANOUT_ADDRS")
	if strings.TrimSpace(raw) == "" {
		return nil
	}
	parts := strings.FieldsFunc(raw, func(r rune) bool {
		return r == ',' || r == ' ' || r == '\n' || r == '\t' || r == ';'
	})
	urls := make([]string, 0, len(parts))
	for _, part := range parts {
		part = strings.TrimSpace(part)
		if part == "" {
			continue
		}
		if !strings.HasPrefix(part, "http://") && !strings.HasPrefix(part, "https://") {
			part = "http://" + part
		}
		urls = append(urls, strings.TrimRight(part, "/")+route)
	}
	return urls
}
