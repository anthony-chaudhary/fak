package gateway

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"
)

func TestEmbeddingsEncoderEnvToggle(t *testing.T) {
	t.Setenv("FAK_GATEWAY_ENCODER_EMBEDDING", "1")
	SetEmbeddingEncoderWorker(nil)

	srv := &Server{}
	body, err := json.Marshal(EmbeddingsRequest{
		Input: json.RawMessage(`"hello world"`),
		Model: "test-encoder",
	})
	if err != nil {
		t.Fatal(err)
	}
	req := httptest.NewRequest(http.MethodPost, "/v1/embeddings", bytes.NewReader(body))
	rec := httptest.NewRecorder()
	srv.handleEmbeddings(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d, want 200: %s", rec.Code, rec.Body.String())
	}
	if got := rec.Header().Get("X-Fak-Embedding-Mode"); got != "encoder-mean" {
		t.Fatalf("X-Fak-Embedding-Mode = %q, want encoder-mean", got)
	}
}

func TestAdmissionSLOEnvToggle(t *testing.T) {
	t.Setenv("FAK_GATEWAY_SLO_ADMIT", "1")

	ctrl := NewAdmissionController(AdmissionPolicy{
		MaxNumSeqs: 1,
		MaxWaiting: 4,
		Mode:       AdmissionModePriority,
	})
	lease, err := ctrl.Acquire(context.Background(), SeqRequest{TraceID: "held", Tokens: 10})
	if err != nil {
		t.Fatal(err)
	}
	now := time.Now()
	ctxA, cancelA := context.WithCancel(context.Background())
	defer cancelA()
	ctxB, cancelB := context.WithCancel(context.Background())
	defer cancelB()

	doneA := make(chan error, 1)
	doneB := make(chan error, 1)
	go func() {
		l, e := ctrl.Acquire(ctxA, SeqRequest{
			TraceID:   "loose",
			Tokens:    10,
			CreatedAt: now,
			Deadline:  now.Add(10 * time.Second),
		})
		if l != nil {
			l.Release()
		}
		doneA <- e
	}()
	for ctrl.Stats().Waiting < 1 {
		time.Sleep(time.Millisecond)
	}
	go func() {
		l, e := ctrl.Acquire(ctxB, SeqRequest{
			TraceID:   "tight",
			Tokens:    10,
			CreatedAt: now,
			Deadline:  now.Add(50 * time.Millisecond),
		})
		if l != nil {
			l.Release()
		}
		doneB <- e
	}()
	for ctrl.Stats().Waiting < 2 {
		time.Sleep(time.Millisecond)
	}

	lease.Release()
	select {
	case err := <-doneB:
		if err != nil {
			t.Fatalf("tight acquire = %v", err)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for tight SLO request")
	}
	select {
	case err := <-doneA:
		if err != nil {
			t.Fatalf("loose acquire = %v", err)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for loose SLO request")
	}
}
