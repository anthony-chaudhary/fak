package main

import (
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestDecodeTurnkeyChatRequest(t *testing.T) {
	const tierModel = "tier-default"
	cases := []struct {
		name       string
		body       string
		wantStatus int
		wantErrSub string
		wantModel  string
		wantStream bool
	}{
		{name: "malformed json", body: `{"model":`, wantStatus: http.StatusBadRequest, wantErrSub: "bad request: "},
		{name: "non-object body", body: `[1,2]`, wantStatus: http.StatusBadRequest, wantErrSub: "bad request: "},
		{name: "missing model takes tier default", body: `{"messages":[{"role":"user","content":"hi"}]}`, wantModel: tierModel},
		{name: "explicit model wins", body: `{"model":"m1","messages":[]}`, wantModel: "m1"},
		{name: "stream flag set", body: `{"model":"m1","stream":true}`, wantModel: "m1", wantStream: true},
		{name: "stream flag explicit false", body: `{"stream":false}`, wantModel: tierModel},
		{name: "buffered receipt allowed", body: `{"fak":{"native_inference_receipt":true}}`, wantModel: tierModel},
		{name: "stream with receipt refused", body: `{"stream":true,"fak":{"native_inference_receipt":true}}`, wantStatus: http.StatusBadRequest, wantErrSub: "native inference receipt requires a buffered response"},
		{name: "beam search refused", body: `{"fak":{"beam_search":{"width":2}}}`, wantStatus: http.StatusBadRequest, wantErrSub: "native beam search is not supported by fak up"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got, herr := decodeTurnkeyChatRequest(strings.NewReader(tc.body), tierModel)
			if tc.wantStatus != 0 {
				if herr == nil {
					t.Fatalf("want HTTP %d error, got request %+v", tc.wantStatus, got)
				}
				if herr.Status != tc.wantStatus || !strings.Contains(herr.Message, tc.wantErrSub) {
					t.Fatalf("error = %d %q, want %d containing %q", herr.Status, herr.Message, tc.wantStatus, tc.wantErrSub)
				}
				return
			}
			if herr != nil {
				t.Fatalf("unexpected error %d %q", herr.Status, herr.Message)
			}
			if got.ModelID != tc.wantModel {
				t.Fatalf("ModelID = %q, want %q", got.ModelID, tc.wantModel)
			}
			if got.Req.Stream != tc.wantStream {
				t.Fatalf("Stream = %v, want %v", got.Req.Stream, tc.wantStream)
			}
		})
	}
}

func TestTurnkeyHTTPErrorWritesStatusAndMessage(t *testing.T) {
	rec := httptest.NewRecorder()
	turnkeyBadRequest("nope").write(rec)
	if rec.Code != http.StatusBadRequest {
		t.Fatalf("status = %d, want 400", rec.Code)
	}
	if body := strings.TrimSpace(rec.Body.String()); body != "nope" {
		t.Fatalf("body = %q, want %q", body, "nope")
	}
}
