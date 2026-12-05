package gateway

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"
)

func TestClassifyDecode(t *testing.T) {
	cases := []struct {
		name string
		text string
		want degenerateKind
	}{
		{"empty", "", decodeEmpty},
		{"whitespace only", "  \n\t ", decodeEmpty},
		{"single bang", "!", decodePunctuation},
		{"repeated bang", "!!!!!!!!", decodePunctuation},
		{"mixed punctuation", " ?!?! ... ", decodePunctuation},
		{"repeated word", "the the the the the", decodeRepeatedToken},
		{"repeated rune", "aaaaaaaa", decodeRepeatedToken},
		{"benign ok", "OK", decodeCoherent},
		{"benign hi", "Hi there", decodeCoherent},
		{"benign number", "42", decodeCoherent},
		{"benign hmm", "hmm", decodeCoherent},
		{"benign sentence", "The answer is 4.", decodeCoherent},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := classifyDecode(tc.text); got != tc.want {
				t.Fatalf("classifyDecode(%q) = %q, want %q", tc.text, got, tc.want)
			}
		})
	}
}

func TestHealthzRejectsDegenerateStartupDecode(t *testing.T) {
	benign := &Server{}
	benign.SetStartupDecodeProbe("The answer is 4.")
	if body := healthzBody(t, benign); body["ok"] != true {
		t.Fatalf("benign startup decode: /healthz ok = %v, want true", body["ok"])
	}

	bad := &Server{}
	bad.SetStartupDecodeProbe("!!!!!!!!")
	code, body := healthzStatus(t, bad)
	if code != http.StatusServiceUnavailable {
		t.Fatalf("degenerate startup decode: /healthz status = %d, want 503", code)
	}
	if body["ok"] != false {
		t.Fatalf("degenerate startup decode: /healthz ok = %v, want false", body["ok"])
	}
	dd, ok := body["degenerate_decode"].(map[string]any)
	if !ok {
		t.Fatalf("degenerate startup decode: missing degenerate_decode block, got %v", body)
	}
	if dd["kind"] != string(decodePunctuation) {
		t.Fatalf("degenerate_decode.kind = %v, want %q", dd["kind"], decodePunctuation)
	}

	unprobed := &Server{}
	if body := healthzBody(t, unprobed); body["ok"] != true {
		t.Fatalf("unprobed serve: /healthz ok = %v, want true", body["ok"])
	}

	repeat := &Server{}
	repeat.SetStartupDecodeProbe("the the the the the")
	rcode, rb := healthzStatus(t, repeat)
	if rcode != http.StatusServiceUnavailable {
		t.Fatalf("repeated-token decode: /healthz status = %d, want 503", rcode)
	}
	if rb["ok"] != false {
		t.Fatalf("repeated-token decode: /healthz ok = %v, want false", rb["ok"])
	}
	if dd, _ := rb["degenerate_decode"].(map[string]any); dd["kind"] != string(decodeRepeatedToken) {
		t.Fatalf("repeated-token decode: kind = %v, want %q", dd["kind"], decodeRepeatedToken)
	}
}

func healthzBody(t *testing.T, s *Server) map[string]any {
	t.Helper()
	code, body := healthzStatus(t, s)
	if code != http.StatusOK {
		t.Fatalf("/healthz status = %d, want %d (ready body)", code, http.StatusOK)
	}
	return body
}

func healthzStatus(t *testing.T, s *Server) (int, map[string]any) {
	t.Helper()
	req := httptest.NewRequest(http.MethodGet, "/healthz", nil)
	rec := httptest.NewRecorder()
	s.handleHealth(rec, req)
	var body map[string]any
	if err := json.Unmarshal(rec.Body.Bytes(), &body); err != nil {
		t.Fatalf("decode /healthz body %q: %v", rec.Body.String(), err)
	}
	return rec.Code, body
}
