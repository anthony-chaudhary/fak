package modelengine

import (
	"context"
	"encoding/json"
	"errors"
	"net"
	"slices"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/model"
)

func TestHotPathPDStreamRetryStopsAfterDelivery(t *testing.T) {
	m := model.NewSynthetic(SyntheticConfig())
	prefill := NewNativePDCluster(m, 1)
	t.Cleanup(prefill.Close)
	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	t.Cleanup(cancel)
	prompt := []int{3, 7, 11, 5}
	frame, logits, err := prefill.PrefillForWire(ctx, pdWireTestRequest(prompt))
	if err != nil {
		t.Fatalf("PrefillForWire: %v", err)
	}
	const budget = 2
	want := serialGreedyTokens(m, prompt)[:budget]
	alt, closeAlt := pdRouterTestServer(t, m)
	t.Cleanup(closeAlt)
	for _, tc := range []struct {
		name    string
		deliver bool
	}{
		{name: "before sink delivery"},
		{name: "after sink delivery", deliver: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			first, err := net.Listen("tcp", "127.0.0.1:0")
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() { _ = first.Close() })
			peerDone := make(chan error, 1)
			go func() {
				peerDone <- dropPDStreamAfterHandshake(first, want[0], tc.deliver)
			}()
			router := NewPDPeerRouter(prefill, []PDDecodePeer{{WireAddr: first.Addr().String()}, {WireAddr: alt}}, nil)
			var seen []int
			res, err := router.ShipStream(ctx, PDShipRequest{KVFrame: frame, Logits: logits, Prompt: prompt, GenBudget: budget}, func(token int) error {
				seen = append(seen, token)
				return nil
			})
			select {
			case peerErr := <-peerDone:
				if peerErr != nil {
					t.Fatalf("first decode peer: %v", peerErr)
				}
			case <-ctx.Done():
				t.Fatal("first decode peer did not complete its handshake")
			}
			ledger := router.RouteLedger()
			if len(ledger) != 1 || ledger[0].Chosen != 0 {
				t.Fatalf("route ledger: %+v", ledger)
			}
			if tc.deliver {
				var failure *PDHandoffFailure
				if !errors.As(err, &failure) || len(failure.Attempts) != 1 || !slices.Equal(seen, want[:1]) || ledger[0].ServedBy != -1 {
					t.Fatalf("after delivery: tokens=%v err=%v receipt=%+v, want exactly the first token and one failed attempt", seen, err, ledger[0])
				}
				return
			}
			if err != nil || !slices.Equal(seen, want) || !slices.Equal(res.Tokens, want) || ledger[0].RetryTo != 1 || ledger[0].ServedBy != 1 {
				t.Fatalf("before delivery: tokens=%v result=%v err=%v receipt=%+v, want peer 1 tokens %v", seen, res.Tokens, err, ledger[0], want)
			}
		})
	}
}

func dropPDStreamAfterHandshake(listener net.Listener, token int, deliver bool) error {
	conn, err := listener.Accept()
	if err != nil {
		return err
	}
	defer conn.Close()
	if err := conn.SetDeadline(time.Now().Add(5 * time.Second)); err != nil {
		return err
	}
	if _, err := pdWireReadFrame(conn, pdWireMaxHeaderBytes); err != nil {
		return err
	}
	if err := pdWireWriteFrame(conn, []byte(`{"ok":true}`), pdWireMaxReplyBytes); err != nil {
		return err
	}
	if _, err := pdWireReadFrame(conn, pdWireMaxKVFrameBytes); err != nil {
		return err
	}
	if _, err := pdWireReadFrame(conn, pdWireMaxLogitsBytes); err != nil {
		return err
	}
	if !deliver {
		return nil
	}
	payload, err := json.Marshal(pdWireStreamFrame{Kind: pdWireFrameToken, Token: token})
	if err != nil {
		return err
	}
	return pdWireWriteFrame(conn, payload, pdWireMaxReplyBytes)
}
