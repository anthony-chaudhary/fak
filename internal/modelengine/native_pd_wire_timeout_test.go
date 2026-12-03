package modelengine

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"io"
	"log"
	"net"
	"reflect"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/model"
)

type pdWireSyncBuffer struct {
	mu  sync.Mutex
	buf bytes.Buffer
}

func (b *pdWireSyncBuffer) Write(p []byte) (int, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.buf.Write(p)
}

func (b *pdWireSyncBuffer) ResetAndRead() string {
	b.mu.Lock()
	defer b.mu.Unlock()
	s := b.buf.String()
	b.buf.Reset()
	return s
}

// fak-test:runtime fast est=1s lane=default
func TestPDWireServerTimeoutDefaultsAndIndependence(t *testing.T) {
	server := NewPDWireServer(&NativePDCluster{m: &model.Model{}})
	if got := server.handoffTimeout(); got != 0 {
		t.Fatalf("default handoffTimeout = %v, want 0", got)
	}
	if got := server.preAdmissionReadTimeout(); got != DefaultPDWireReadTimeout || got <= 0 {
		t.Fatalf("default preAdmissionReadTimeout = %v, want %v (> 0)", got, DefaultPDWireReadTimeout)
	}

	server.SetHandoffTimeout(5 * time.Second)
	if got := server.handoffTimeout(); got != 5*time.Second {
		t.Fatalf("handoffTimeout after SetHandoffTimeout = %v, want 5s", got)
	}
	if got := server.preAdmissionReadTimeout(); got != DefaultPDWireReadTimeout {
		t.Fatalf("SetHandoffTimeout altered preAdmissionReadTimeout to %v, want %v", got, DefaultPDWireReadTimeout)
	}

	server.SetReadTimeout(150 * time.Millisecond)
	if got := server.preAdmissionReadTimeout(); got != 150*time.Millisecond {
		t.Fatalf("preAdmissionReadTimeout after SetReadTimeout = %v, want 150ms", got)
	}
	if got := server.handoffTimeout(); got != 5*time.Second {
		t.Fatalf("SetReadTimeout altered handoffTimeout to %v, want 5s", got)
	}

	server.SetReadTimeout(0)
	if got := server.preAdmissionReadTimeout(); got != 0 {
		t.Fatalf("preAdmissionReadTimeout after SetReadTimeout(0) = %v, want 0", got)
	}
}

// fak-test:runtime fast est=2s lane=default
func TestPDWireServerBoundsStalledPreAdmissionReads(t *testing.T) {
	// Capture the standard logger because handleConn emits closed-vocabulary
	// diagnostics there; keep this test serial.
	var diagnostic pdWireSyncBuffer
	previousLog := log.Writer()
	log.SetOutput(&diagnostic)
	defer log.SetOutput(previousLog)

	m := model.NewSynthetic(SyntheticConfig())
	prefillCluster := NewNativePDCluster(m, 1)
	defer prefillCluster.Close()
	decodeCluster := NewNativePDCluster(m, 1)
	defer decodeCluster.Close()

	server := NewPDWireServer(decodeCluster)
	server.SetReadTimeout(120 * time.Millisecond)
	if err := server.Listen("127.0.0.1:0"); err != nil {
		t.Fatalf("Listen: %v", err)
	}
	serveDone := make(chan error, 1)
	go func() { serveDone <- server.Serve() }()
	closed := false
	defer func() {
		if !closed {
			_ = server.Close()
		}
	}()

	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()
	prompt := []int{3, 7, 11, 5}
	frame, logits, err := prefillCluster.PrefillForWire(ctx, pdWireTestRequest(prompt))
	if err != nil {
		t.Fatalf("PrefillForWire: %v", err)
	}
	if len(frame) < 2 {
		t.Fatalf("expected non-trivial KV frame, got %d bytes", len(frame))
	}

	activeConns := func() int {
		server.mu.Lock()
		defer server.mu.Unlock()
		return len(server.conns)
	}

	// assertRetiredByServer proves the server itself closed the socket and
	// removed its connection-ownership entry without any client deadline,
	// test-initiated EOF, or server.Close().
	assertRetiredByServer := func(t *testing.T, conn net.Conn) {
		t.Helper()
		readErrCh := make(chan error, 1)
		go func() {
			var b [1]byte
			_, rerr := conn.Read(b[:])
			readErrCh <- rerr
		}()
		select {
		case rerr := <-readErrCh:
			if !errors.Is(rerr, io.EOF) {
				var netErr net.Error
				if errors.As(rerr, &netErr) && netErr.Timeout() {
					t.Fatalf("client observed timeout instead of server closure: %v", rerr)
				}
				// On Windows loopback, an aborted socket can surface as
				// WSAECONNRESET after the peer closes with unread/partial data;
				// io.EOF is the common case. Reject nil or timeout.
				if rerr == nil {
					t.Fatal("client read unexpectedly succeeded on stalled peer")
				}
			}
		case <-time.After(2 * time.Second):
			_ = conn.Close()
			t.Fatal("server did not retire stalled pre-admission peer within timeout")
		}

		deadline := time.Now().Add(time.Second)
		for activeConns() != 0 {
			if time.Now().After(deadline) {
				t.Fatalf("server retained %d active connection(s) after retiring peer", activeConns())
			}
			time.Sleep(5 * time.Millisecond)
		}

		gotLog := diagnostic.ResetAndRead()
		if !strings.Contains(gotLog, "code=runtime class=deadline_exceeded") {
			t.Fatalf("server diagnostic = %q, want code=runtime class=deadline_exceeded", gotLog)
		}
	}

	t.Run("silent_accepted_peer", func(t *testing.T) {
		diagnostic.ResetAndRead()
		conn, err := net.DialTimeout("tcp", server.Addr().String(), time.Second)
		if err != nil {
			t.Fatalf("Dial: %v", err)
		}
		defer conn.Close()
		assertRetiredByServer(t, conn)
	})

	t.Run("partial_header_framing", func(t *testing.T) {
		diagnostic.ResetAndRead()
		conn, err := net.DialTimeout("tcp", server.Addr().String(), time.Second)
		if err != nil {
			t.Fatalf("Dial: %v", err)
		}
		defer conn.Close()

		var hdr [8]byte
		binary.BigEndian.PutUint64(hdr[:], 64)
		if _, err := conn.Write(append(hdr[:], []byte(`{"protocol":`)...)); err != nil {
			t.Fatalf("write partial header: %v", err)
		}
		assertRetiredByServer(t, conn)
	})

	t.Run("stalled_acknowledged_payload_body", func(t *testing.T) {
		diagnostic.ResetAndRead()
		conn, err := net.DialTimeout("tcp", server.Addr().String(), time.Second)
		if err != nil {
			t.Fatalf("Dial: %v", err)
		}
		defer conn.Close()

		header := pdWireHeader{
			Protocol:     PDWireProtocol,
			ConfigSHA256: pdWireConfigDigest(m.Cfg),
			VocabSize:    m.Cfg.VocabSize,
			PromptIDs:    append([]int(nil), prompt...),
			PromptSHA256: pdWirePromptDigest(prompt),
			KVFrameBytes: len(frame),
			LogitsBytes:  4 * len(logits),
		}
		headerJSON, err := json.Marshal(header)
		if err != nil {
			t.Fatalf("marshal header: %v", err)
		}
		if err := pdWireWriteFrame(conn, headerJSON, pdWireMaxHeaderBytes); err != nil {
			t.Fatalf("write valid header: %v", err)
		}
		ackRaw, err := pdWireReadFrame(conn, pdWireMaxReplyBytes)
		if err != nil {
			t.Fatalf("read ack: %v", err)
		}
		var ack pdWireAck
		if err := json.Unmarshal(ackRaw, &ack); err != nil {
			t.Fatalf("unmarshal ack: %v", err)
		}
		if !ack.OK {
			t.Fatalf("expected positive ack for valid header, got %+v", ack)
		}

		// Write the exact declared KV length prefix plus an incomplete body,
		// then leave the socket open.
		var kvPrefix [8]byte
		binary.BigEndian.PutUint64(kvPrefix[:], uint64(len(frame)))
		partial := append(kvPrefix[:], frame[:len(frame)/2]...)
		if _, err := conn.Write(partial); err != nil {
			t.Fatalf("write partial KV body: %v", err)
		}
		assertRetiredByServer(t, conn)
	})

	// No stalled peer should have reached decode admission.
	for _, w := range decodeCluster.DecodeWorkers() {
		if stats := w.Stats(); stats.DecodeImports != 0 || stats.SchedulerAdmits != 0 {
			t.Fatalf("decode worker %q admitted stalled peer: %+v", w.name, stats)
		}
	}

	// Healthy handoff control on the exact same live listener after all stalled
	// peers were retired.
	client := NewPDWireClient(prefillCluster, server.Addr().String(), time.Second)
	res, err := client.Ship(ctx, PDShipRequest{KVFrame: frame, Logits: logits, Prompt: prompt})
	if err != nil {
		t.Fatalf("healthy control Ship after stalled peers failed: %v", err)
	}
	want := serialGreedyTokens(m, prompt)
	if !reflect.DeepEqual(res.Tokens, want) {
		t.Fatalf("healthy control tokens = %v, want %v", res.Tokens, want)
	}
	decode, ok := decodeCluster.DecodeWorker(res.DecodeWorker)
	if !ok {
		t.Fatalf("decode worker %q not found", res.DecodeWorker)
	}
	if stats := decode.Stats(); stats.DecodeImports != 1 || stats.SchedulerAdmits != 1 || stats.RePrefillOnDecode != 0 {
		t.Fatalf("healthy control decode stats = %+v, want 1 import/admit and 0 re-prefill", stats)
	}

	// Explicit shutdown and owner cleanup checks.
	closed = true
	if err := server.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	select {
	case err := <-serveDone:
		if err != nil {
			t.Fatalf("Serve returned error after Close: %v", err)
		}
	case <-time.After(time.Second):
		t.Fatal("Serve accept loop did not retire after Close")
	}
	if got := activeConns(); got != 0 {
		t.Fatalf("server retained %d connection(s) after Close", got)
	}
}
