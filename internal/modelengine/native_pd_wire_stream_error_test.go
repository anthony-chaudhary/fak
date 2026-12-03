package modelengine

import (
	"context"
	"errors"
	"math"
	"reflect"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/model"
)

// fak-test:runtime fast est=2s lane=default
func TestPDWireStreamedTerminalErrorFramesPreserved(t *testing.T) {
	m := model.NewSynthetic(SyntheticConfig())
	prefillCluster := NewNativePDCluster(m, 1)
	t.Cleanup(func() { prefillCluster.Close() })
	decodeCluster := NewNativePDCluster(m, 1)
	t.Cleanup(func() { decodeCluster.Close() })

	server := NewPDWireServer(decodeCluster)
	if err := server.Listen("127.0.0.1:0"); err != nil {
		t.Fatalf("Listen: %v", err)
	}
	serveDone := make(chan error, 1)
	go func() {
		serveDone <- server.Serve()
	}()
	t.Cleanup(func() {
		if err := server.Close(); err != nil {
			t.Errorf("server.Close: %v", err)
		}
		select {
		case err := <-serveDone:
			if err != nil {
				t.Errorf("server.Serve: %v", err)
			}
		case <-time.After(5 * time.Second):
			t.Errorf("server.Serve did not exit within 5s after Close")
		}
	})

	client := NewPDWireClient(prefillCluster, server.Addr().String(), time.Second)
	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	t.Cleanup(cancel)

	prompt := []int{3, 7, 11, 5}
	frame, logits, err := prefillCluster.PrefillForWire(ctx, pdWireTestRequest(prompt))
	if err != nil {
		t.Fatalf("PrefillForWire: %v", err)
	}

	const genBudget = 2
	wantTokens := serialGreedyTokens(m, prompt)[:genBudget]

	nanLogits := append([]float32(nil), logits...)
	nanLogits[0] = float32(math.NaN())
	corruptKV := []byte("corrupt-serialized-kv-frame")

	for _, streamed := range []bool{true, false} {
		mode := "buffered"
		if streamed {
			mode = "streamed"
		}
		t.Run(mode, func(t *testing.T) {
			ship := func(req PDShipRequest) (PDShipResult, []int, error) {
				if !streamed {
					res, err := client.Ship(ctx, req)
					return res, nil, err
				}
				var mu sync.Mutex
				var seen []int
				sink := func(tok int) error {
					mu.Lock()
					seen = append(seen, tok)
					mu.Unlock()
					return nil
				}
				res, err := client.ShipStream(ctx, req, sink)
				mu.Lock()
				got := append([]int(nil), seen...)
				mu.Unlock()
				return res, got, err
			}

			t.Run("non_finite_logit", func(t *testing.T) {
				_, seen, err := ship(PDShipRequest{
					KVFrame:   frame,
					Logits:    nanLogits,
					Prompt:    prompt,
					GenBudget: genBudget,
				})
				if len(seen) != 0 {
					t.Fatalf("sink received %v, want zero tokens on terminal error", seen)
				}
				if err == nil {
					t.Fatal("expected error for non-finite prefill logit, got nil")
				}
				if !errors.Is(err, ErrPDWireProtocol) {
					t.Fatalf("err = %v, want errors.Is(_, ErrPDWireProtocol)", err)
				}
				if !strings.Contains(err.Error(), "non-finite prefill logit") {
					t.Fatalf("err = %q, want remote diagnostic containing %q", err.Error(), "non-finite prefill logit")
				}
				if strings.Contains(err.Error(), "unknown stream frame kind") {
					t.Fatalf("err = %q, terminal error frame lost its stream kind", err.Error())
				}
			})

			t.Run("invalid_kv_frame", func(t *testing.T) {
				_, seen, err := ship(PDShipRequest{
					KVFrame:   corruptKV,
					Logits:    logits,
					Prompt:    prompt,
					GenBudget: genBudget,
				})
				if len(seen) != 0 {
					t.Fatalf("sink received %v, want zero tokens on terminal error", seen)
				}
				if err == nil {
					t.Fatal("expected error for invalid serialized KV, got nil")
				}
				if errors.Is(err, ErrPDWireProtocol) || errors.Is(err, ErrPDWireIdentity) {
					t.Fatalf("err = %v, want runtime error classification (not protocol/identity)", err)
				}
				if !strings.Contains(err.Error(), "remote runtime error") || !strings.Contains(err.Error(), "P/D wire ingest") {
					t.Fatalf("err = %q, want remote runtime ingest diagnostic", err.Error())
				}
			})

			t.Run("success_parity", func(t *testing.T) {
				res, seen, err := ship(PDShipRequest{
					KVFrame:   frame,
					Logits:    logits,
					Prompt:    prompt,
					GenBudget: genBudget,
				})
				if err != nil {
					t.Fatalf("unexpected error: %v", err)
				}
				if !reflect.DeepEqual(res.Tokens, wantTokens) {
					t.Fatalf("tokens = %v, want %v", res.Tokens, wantTokens)
				}
				if streamed && !reflect.DeepEqual(seen, wantTokens) {
					t.Fatalf("streamed sink tokens = %v, want %v", seen, wantTokens)
				}
				if res.DecodeWorker == "" || res.SpanDigest == "" || res.BytesMoved <= 0 {
					t.Fatalf("incomplete ship result: %+v", res)
				}
			})
		})
	}
}
