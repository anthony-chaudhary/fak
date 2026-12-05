package gateway

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/sessionledger"
)

func postCheckpoint(t *testing.T, l *sessionledger.Ledger, trace string, body CheckpointRequest) *httptest.ResponseRecorder {
	t.Helper()
	prev := teleportLedger
	teleportLedger = func() (*sessionledger.Ledger, error) { return l, nil }
	defer func() { teleportLedger = prev }()

	raw, err := json.Marshal(body)
	if err != nil {
		t.Fatalf("marshal body: %v", err)
	}
	srv := &Server{logf: func(string, ...any) {}}
	rr := httptest.NewRecorder()
	srv.handleFakSession(rr, httptest.NewRequest(http.MethodPost, "/v1/fak/session/"+trace+"/checkpoint", bytes.NewReader(raw)))
	return rr
}

func decodeCheckpointResp(t *testing.T, rr *httptest.ResponseRecorder) CheckpointResponse {
	t.Helper()
	var got CheckpointResponse
	if err := json.Unmarshal(rr.Body.Bytes(), &got); err != nil {
		t.Fatalf("decode response %s: %v", rr.Body.String(), err)
	}
	return got
}

func TestSessionCheckpointRouteBindsBothAxes(t *testing.T) {
	l, trace := seedHostA(t)
	head := l.Head(trace)
	witness := CheckpointRequest{
		HeadSHA: "9a8b7c6d5e4f30211122334455667788990aabbc",
		Dirty: []sessionledger.DirtyEntry{
			{Path: "internal/gateway/http.go", Status: " M", SHA256: "11aa"},
		},
	}

	rr := postCheckpoint(t, l, trace, witness)
	if rr.Code != http.StatusOK {
		t.Fatalf("mint status = %d, want 200 (body %s)", rr.Code, rr.Body.String())
	}
	got := decodeCheckpointResp(t, rr)
	if got.TraceID != trace {
		t.Fatalf("trace_id = %q, want %q", got.TraceID, trace)
	}
	if got.Checkpoint.LedgerHead != head {
		t.Fatalf("ledger_head = %q, want the pre-checkpoint head %q", got.Checkpoint.LedgerHead, head)
	}
	if got.Checkpoint.Tree.HeadSHA != witness.HeadSHA {
		t.Fatalf("tree head_sha = %q, want %q", got.Checkpoint.Tree.HeadSHA, witness.HeadSHA)
	}
	if got.Checkpoint.Hash == "" || got.Checkpoint.Hash == got.Checkpoint.LedgerHead {
		t.Fatalf("checkpoint id %q must be the record hash binding both axes", got.Checkpoint.Hash)
	}
	if got.Checkpoint.Hash != l.Head(trace) {
		t.Fatalf("the checkpoint should be the trace's new head: %s vs %s", got.Checkpoint.Hash, l.Head(trace))
	}
	if got.Verified != nil {
		t.Fatalf("a mint carries no verdict, got %+v", got.Verified)
	}

	check := witness
	check.Verify = true
	rr = postCheckpoint(t, l, trace, check)
	if rr.Code != http.StatusOK {
		t.Fatalf("verify status = %d, want 200 (body %s)", rr.Code, rr.Body.String())
	}
	ok := decodeCheckpointResp(t, rr)
	if ok.Verified == nil || !*ok.Verified {
		t.Fatalf("clean verify should report verified=true: %+v", ok)
	}
	if ok.Checkpoint.Hash != got.Checkpoint.Hash {
		t.Fatalf("verify re-derived a different checkpoint: %s vs %s", ok.Checkpoint.Hash, got.Checkpoint.Hash)
	}

	drifted := CheckpointRequest{
		HeadSHA: witness.HeadSHA,
		Dirty:   []sessionledger.DirtyEntry{{Path: "internal/gateway/http.go", Status: " M", SHA256: "11aa-EDITED"}},
		Verify:  true,
	}
	rr = postCheckpoint(t, l, trace, drifted)
	if rr.Code != http.StatusConflict {
		t.Fatalf("drifted verify status = %d, want 409 (body %s)", rr.Code, rr.Body.String())
	}
	bad := decodeCheckpointResp(t, rr)
	if bad.Verified == nil || *bad.Verified {
		t.Fatalf("drifted verify should report verified=false: %+v", bad)
	}
	if bad.Axis != sessionledger.AxisTree {
		t.Fatalf("drifted verify named the %q axis, want %q (detail %s)", bad.Axis, sessionledger.AxisTree, bad.Detail)
	}
}

func TestSessionCheckpointRouteFailsClosed(t *testing.T) {
	l, trace := seedHostA(t)

	rr := postCheckpoint(t, l, trace, CheckpointRequest{})
	if rr.Code != http.StatusBadRequest {
		t.Fatalf("a body with no head_sha should be 400, got %d (%s)", rr.Code, rr.Body.String())
	}
	if head := l.Head(trace); head == "" {
		t.Fatal("the refused mint must not have disturbed the trace")
	}

	rr = postCheckpoint(t, l, "sess:never-checkpointed", CheckpointRequest{HeadSHA: "abc123", Verify: true})
	if rr.Code != http.StatusNotFound {
		t.Fatalf("verifying a trace with no checkpoint should be 404, got %d (%s)", rr.Code, rr.Body.String())
	}
}
