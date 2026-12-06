package modelengine

import (
	"context"
	"encoding/json"
	"errors"
	"net"
	"slices"
	"sync"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/model"
)

func servePDWireFaultReply(t *testing.T, ln net.Listener, handler func(net.Conn, pdWireHeader) error) <-chan error {
	t.Helper()
	done := make(chan error, 1)
	go func() {
		conn, err := ln.Accept()
		if err != nil {
			done <- err
			return
		}
		defer conn.Close()
		if err := conn.SetDeadline(time.Now().Add(5 * time.Second)); err != nil {
			done <- err
			return
		}
		hdrRaw, err := pdWireReadFrame(conn, pdWireMaxHeaderBytes)
		if err != nil {
			done <- err
			return
		}
		var hdr pdWireHeader
		if err := json.Unmarshal(hdrRaw, &hdr); err != nil {
			done <- err
			return
		}
		if err := pdWireWriteFrame(conn, []byte(`{"ok":true}`), pdWireMaxReplyBytes); err != nil {
			done <- err
			return
		}
		if _, err := pdWireReadFrame(conn, pdWireMaxKVFrameBytes); err != nil {
			done <- err
			return
		}
		if _, err := pdWireReadFrame(conn, pdWireMaxLogitsBytes); err != nil {
			done <- err
			return
		}
		done <- handler(conn, hdr)
	}()
	return done
}

func sendPDWireFaultTokens(conn net.Conn, streamed bool, tokens []int) error {
	if streamed {
		for _, tok := range tokens {
			raw, err := json.Marshal(pdWireStreamFrame{Kind: pdWireFrameToken, Token: tok})
			if err != nil {
				return err
			}
			if err := pdWireWriteFrame(conn, raw, pdWireMaxReplyBytes); err != nil {
				return err
			}
		}
		term, err := json.Marshal(pdWireStreamFrame{
			Kind:         pdWireFrameReply,
			Protocol:     PDWireProtocol,
			DecodeWorker: "fault-peer",
			SpanDigest:   "sha256:fault",
			BytesMoved:   1,
		})
		if err != nil {
			return err
		}
		return pdWireWriteFrame(conn, term, pdWireMaxReplyBytes)
	}
	raw, err := json.Marshal(pdWireReply{
		Protocol:     PDWireProtocol,
		DecodeWorker: "fault-peer",
		Tokens:       tokens,
		SpanDigest:   "sha256:fault",
		BytesMoved:   1,
	})
	if err != nil {
		return err
	}
	return pdWireWriteFrame(conn, raw, pdWireMaxReplyBytes)
}

func TestPDWireReplyEnforcesBudgetAndVocabularyBounds(t *testing.T) {
	m := model.NewSynthetic(SyntheticConfig())
	cluster := NewNativePDCluster(m, 1)
	defer cluster.Close()

	vocab := m.Cfg.VocabSize
	prompt := []int{1, 2, 3}
	kv := []byte{1, 2, 3, 4}
	logits := make([]float32, vocab)

	seqTokens := func(n int) []int {
		out := make([]int, n)
		for i := range out {
			out[i] = i % vocab
		}
		return out
	}

	validCases := []struct {
		name   string
		budget int
		tokens []int
	}{
		{name: "positive_exact", budget: 3, tokens: []int{0, 1, vocab - 1}},
		{name: "positive_short", budget: 4, tokens: []int{2, 5}},
		{name: "positive_empty", budget: 3, tokens: nil},
		{name: "default_exact", budget: 0, tokens: seqTokens(PDGenTokens)},
		{name: "default_short", budget: 0, tokens: []int{4, 8}},
		{name: "default_empty", budget: 0, tokens: nil},
	}

	for _, streamed := range []bool{false, true} {
		mode := "legacy"
		if streamed {
			mode = "streamed"
		}
		t.Run(mode, func(t *testing.T) {
			for _, tc := range validCases {
				t.Run("valid_"+tc.name, func(t *testing.T) {
					ln, err := net.Listen("tcp", "127.0.0.1:0")
					if err != nil {
						t.Fatal(err)
					}
					defer ln.Close()
					peerDone := servePDWireFaultReply(t, ln, func(conn net.Conn, hdr pdWireHeader) error {
						return sendPDWireFaultTokens(conn, hdr.StreamTokens, tc.tokens)
					})
					client := NewPDWireClient(cluster, ln.Addr().String(), time.Second)
					ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
					defer cancel()
					req := PDShipRequest{KVFrame: kv, Logits: logits, Prompt: prompt, GenBudget: tc.budget}
					var seen []int
					var res PDShipResult
					if streamed {
						res, err = client.ShipStream(ctx, req, func(tok int) error {
							seen = append(seen, tok)
							return nil
						})
					} else {
						res, err = client.Ship(ctx, req)
					}
					if err != nil {
						t.Fatalf("unexpected error: %v", err)
					}
					if !slices.Equal(res.Tokens, tc.tokens) {
						t.Fatalf("tokens = %v, want %v", res.Tokens, tc.tokens)
					}
					if streamed && !slices.Equal(seen, tc.tokens) {
						t.Fatalf("sink saw %v, want %v", seen, tc.tokens)
					}
					if perr := <-peerDone; perr != nil {
						t.Fatalf("peer: %v", perr)
					}
				})
			}

			rejectCases := []struct {
				name     string
				budget   int
				tokens   []int
				wantSeen []int
			}{
				{name: "positive_budget_excess", budget: 2, tokens: []int{1, 2, 3}, wantSeen: []int{1, 2}},
				{name: "default_budget_excess", budget: 0, tokens: seqTokens(PDGenTokens + 1), wantSeen: seqTokens(PDGenTokens)},
				{name: "negative_first", budget: 3, tokens: []int{-1, 2}, wantSeen: nil},
				{name: "negative_after_valid", budget: 3, tokens: []int{4, -1, 2}, wantSeen: []int{4}},
				{name: "vocab_upper_bound_first", budget: 3, tokens: []int{vocab, 1}, wantSeen: nil},
				{name: "vocab_above_bound_after_valid", budget: 3, tokens: []int{7, vocab + 9}, wantSeen: []int{7}},
			}

			for _, tc := range rejectCases {
				t.Run("reject_"+tc.name, func(t *testing.T) {
					ln, err := net.Listen("tcp", "127.0.0.1:0")
					if err != nil {
						t.Fatal(err)
					}
					defer ln.Close()
					peerDone := servePDWireFaultReply(t, ln, func(conn net.Conn, hdr pdWireHeader) error {
						_ = sendPDWireFaultTokens(conn, hdr.StreamTokens, tc.tokens)
						return nil
					})
					client := NewPDWireClient(cluster, ln.Addr().String(), time.Second)
					ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
					defer cancel()
					req := PDShipRequest{KVFrame: kv, Logits: logits, Prompt: prompt, GenBudget: tc.budget}
					var mu sync.Mutex
					var seen []int
					if streamed {
						_, err = client.ShipStream(ctx, req, func(tok int) error {
							mu.Lock()
							seen = append(seen, tok)
							mu.Unlock()
							return nil
						})
					} else {
						_, err = client.Ship(ctx, req)
					}
					if !errors.Is(err, ErrPDWireProtocol) {
						t.Fatalf("err = %v, want errors.Is(_, ErrPDWireProtocol)", err)
					}
					if streamed {
						mu.Lock()
						got := append([]int(nil), seen...)
						mu.Unlock()
						if !slices.Equal(got, tc.wantSeen) {
							t.Fatalf("sink saw %v, want %v (illegal token must never reach sink)", got, tc.wantSeen)
						}
					}
					select {
					case <-peerDone:
					case <-time.After(5 * time.Second):
						t.Fatal("peer goroutine did not exit")
					}
				})
			}
		})
	}
}

func TestPDWireReplyPreservesCancelAndConsumerStop(t *testing.T) {
	m := model.NewSynthetic(SyntheticConfig())
	cluster := NewNativePDCluster(m, 1)
	defer cluster.Close()
	prompt := []int{1, 2, 3}
	kv := []byte{1, 2, 3, 4}
	logits := make([]float32, m.Cfg.VocabSize)

	t.Run("stream_sink_error", func(t *testing.T) {
		ln, err := net.Listen("tcp", "127.0.0.1:0")
		if err != nil {
			t.Fatal(err)
		}
		defer ln.Close()
		peerDone := servePDWireFaultReply(t, ln, func(conn net.Conn, hdr pdWireHeader) error {
			_ = sendPDWireFaultTokens(conn, true, []int{1, 2, 3})
			return nil
		})
		client := NewPDWireClient(cluster, ln.Addr().String(), time.Second)
		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		stopErr := errors.New("consumer closed")
		_, err = client.ShipStream(ctx, PDShipRequest{KVFrame: kv, Logits: logits, Prompt: prompt, GenBudget: 3}, func(tok int) error {
			return stopErr
		})
		if !errors.Is(err, ErrPDStreamConsumerStopped) {
			t.Fatalf("err = %v, want ErrPDStreamConsumerStopped", err)
		}
		<-peerDone
	})

	for _, streamed := range []bool{false, true} {
		name := "cancel_legacy"
		if streamed {
			name = "cancel_streamed"
		}
		t.Run(name, func(t *testing.T) {
			ln, err := net.Listen("tcp", "127.0.0.1:0")
			if err != nil {
				t.Fatal(err)
			}
			defer ln.Close()
			release := make(chan struct{})
			ready := make(chan struct{})
			peerDone := servePDWireFaultReply(t, ln, func(conn net.Conn, hdr pdWireHeader) error {
				if streamed {
					raw, _ := json.Marshal(pdWireStreamFrame{Kind: pdWireFrameToken, Token: 1})
					_ = pdWireWriteFrame(conn, raw, pdWireMaxReplyBytes)
				}
				close(ready)
				<-release
				return nil
			})
			client := NewPDWireClient(cluster, ln.Addr().String(), time.Second)
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()
			done := make(chan error, 1)
			go func() {
				req := PDShipRequest{KVFrame: kv, Logits: logits, Prompt: prompt, GenBudget: 2}
				if streamed {
					_, rerr := client.ShipStream(ctx, req, func(tok int) error { return nil })
					done <- rerr
					return
				}
				_, rerr := client.Ship(ctx, req)
				done <- rerr
			}()
			<-ready
			cancel()
			select {
			case err := <-done:
				if !errors.Is(err, context.Canceled) {
					t.Fatalf("err = %v, want context.Canceled", err)
				}
			case <-time.After(5 * time.Second):
				t.Fatal("client did not wake on cancel")
			}
			close(release)
			<-peerDone
		})
	}
}

func TestPDWireStreamRetryBarrierPreservedWithReplyBounds(t *testing.T) {
	m := model.NewSynthetic(SyntheticConfig())
	prefill := NewNativePDCluster(m, 1)
	defer prefill.Close()
	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()
	prompt := []int{3, 7, 11, 5}
	frame, logits, err := prefill.PrefillForWire(ctx, pdWireTestRequest(prompt))
	if err != nil {
		t.Fatalf("PrefillForWire: %v", err)
	}
	const budget = 2
	want := serialGreedyTokens(m, prompt)[:budget]
	alt, closeAlt := pdRouterTestServer(t, m)
	defer closeAlt()

	t.Run("retries_when_first_illegal_token_precedes_delivery", func(t *testing.T) {
		first, err := net.Listen("tcp", "127.0.0.1:0")
		if err != nil {
			t.Fatal(err)
		}
		defer first.Close()
		peerDone := servePDWireFaultReply(t, first, func(conn net.Conn, hdr pdWireHeader) error {
			_ = sendPDWireFaultTokens(conn, true, []int{m.Cfg.VocabSize})
			return nil
		})
		router := NewPDPeerRouter(prefill, []PDDecodePeer{{WireAddr: first.Addr().String()}, {WireAddr: alt}}, nil)
		var seen []int
		res, err := router.ShipStream(ctx, PDShipRequest{KVFrame: frame, Logits: logits, Prompt: prompt, GenBudget: budget}, func(tok int) error {
			seen = append(seen, tok)
			return nil
		})
		if perr := <-peerDone; perr != nil {
			t.Fatalf("fault peer: %v", perr)
		}
		if err != nil || !slices.Equal(seen, want) || !slices.Equal(res.Tokens, want) {
			t.Fatalf("got tokens=%v res=%v err=%v, want %v", seen, res.Tokens, err, want)
		}
		ledger := router.RouteLedger()
		if len(ledger) != 1 || ledger[0].RetryTo != 1 || ledger[0].ServedBy != 1 {
			t.Fatalf("ledger = %+v, want retry to peer 1", ledger)
		}
	})

	t.Run("stops_retry_after_first_valid_delivery_then_excess", func(t *testing.T) {
		first, err := net.Listen("tcp", "127.0.0.1:0")
		if err != nil {
			t.Fatal(err)
		}
		defer first.Close()
		peerDone := servePDWireFaultReply(t, first, func(conn net.Conn, hdr pdWireHeader) error {
			_ = sendPDWireFaultTokens(conn, true, []int{want[0], want[1], want[0]})
			return nil
		})
		router := NewPDPeerRouter(prefill, []PDDecodePeer{{WireAddr: first.Addr().String()}, {WireAddr: alt}}, nil)
		var seen []int
		_, err = router.ShipStream(ctx, PDShipRequest{KVFrame: frame, Logits: logits, Prompt: prompt, GenBudget: budget}, func(tok int) error {
			seen = append(seen, tok)
			return nil
		})
		if perr := <-peerDone; perr != nil {
			t.Fatalf("fault peer: %v", perr)
		}
		var failure *PDHandoffFailure
		if !errors.As(err, &failure) || len(failure.Attempts) != 1 || !errors.Is(failure.Attempts[0].Err, ErrPDWireProtocol) {
			t.Fatalf("err = %v, want *PDHandoffFailure(1 attempt) with ErrPDWireProtocol", err)
		}
		if !slices.Equal(seen, want) {
			t.Fatalf("sink saw %v, want %v", seen, want)
		}
	})
}
