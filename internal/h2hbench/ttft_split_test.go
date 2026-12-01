package h2hbench

import (
	"context"
	"fmt"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"
)

// A reasoning-only prefix must not count as visible TTFT; the answer text does.
func TestTTFTVisibleExcludesReasoningPrefix(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		fl := w.(http.Flusher)
		fmt.Fprint(w, "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"think\"}}]}\n\n")
		fl.Flush()
		time.Sleep(250 * time.Millisecond)
		fmt.Fprint(w, "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n")
		fl.Flush()
		fmt.Fprint(w, "data: [DONE]\n\n")
	}))
	defer srv.Close()
	cfg := Config{Model: "m", Client: srv.Client(), Timeout: 20 * time.Second}
	arm := Arm{Name: "fak", BaseURL: srv.URL, Role: RoleFak}
	var r Row
	if _, err := measureOnce(context.Background(), cfg, arm, []message{{Role: "user", Content: "x"}}, 8, &r, nil); err != nil {
		t.Fatal(err)
	}
	if r.TTFTAnyMS <= 0 || r.TTFTAnyMS != r.TTFTMS {
		t.Fatalf("ttft_any_ms=%v must equal ttft_ms=%v", r.TTFTAnyMS, r.TTFTMS)
	}
	if r.TTFTVisibleMS < 150 || r.TTFTVisibleMS <= r.TTFTAnyMS {
		t.Fatalf("ttft_visible_ms=%v should lag ttft_any_ms=%v by the reasoning gap", r.TTFTVisibleMS, r.TTFTAnyMS)
	}
	if r.AdmissionWaitMS <= 0 || r.AdmissionWaitMS > r.TTFTAnyMS {
		t.Fatalf("admission_wait_ms=%v must be positive and precede first delta %v", r.AdmissionWaitMS, r.TTFTAnyMS)
	}
	if r.PrefillTPS != 0 {
		t.Fatalf("prefill TPS must not be derived from client admission time: %v", r.PrefillTPS)
	}
}

func TestGradeConcCellVocabulary(t *testing.T) {
	cases := map[string]ConcCell{
		"errored":   {Requests: 3, Errors: 1},
		"contended": {Requests: 3, Contended: 1},
		"single":    {Requests: 1},
		"clean":     {Requests: 4},
	}
	for want, c := range cases {
		if got := gradeConcCell(c); got != want {
			t.Errorf("gradeConcCell(%+v)=%q want %q", c, got, want)
		}
	}
}

func TestCodingPresetIsAtLeast32k(t *testing.T) {
	p := CodingPreset()
	if len(p.ColdSizes) == 0 {
		t.Fatal("coding preset names no cold size")
	}
	for _, s := range p.ColdSizes {
		if s < 32768 {
			t.Errorf("coding preset cold size %d below 32k", s)
		}
	}
	if p.AnswerTokens <= 0 || p.DecodeTokens != 0 {
		t.Errorf("coding preset should be a short-answer cold workload: %+v", p)
	}
}
