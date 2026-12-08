package modelengine

import (
	"encoding/json"
	"errors"
	"io"
	"net"
	"strings"
	"syscall"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/model"
)

// pdWirePeerClosed reports whether err means the peer closed or reset the
// socket. Windows reports resets as WSAECONNRESET / "forcibly closed" rather
// than the POSIX errno, so the message is matched as well.
func pdWirePeerClosed(err error) bool {
	if errors.Is(err, io.EOF) || errors.Is(err, syscall.EPIPE) ||
		errors.Is(err, syscall.ECONNRESET) || errors.Is(err, syscall.ECONNABORTED) {
		return true
	}
	msg := strings.ToLower(err.Error())
	for _, s := range []string{"broken pipe", "connection reset", "forcibly closed", "connection was aborted", "unexpected eof"} {
		if strings.Contains(msg, s) {
			return true
		}
	}
	return false
}

func TestPDWireRejectsPayloadLengthMismatch(t *testing.T) {
	m := model.NewSynthetic(SyntheticConfig())
	cluster := NewNativePDCluster(m, 1)
	defer cluster.Close()

	server := NewPDWireServer(cluster)
	if err := server.Listen("127.0.0.1:0"); err != nil {
		t.Fatalf("Listen: %v", err)
	}
	go func() { _ = server.Serve() }()
	defer server.Close()

	prompt := []int{1, 2, 3}
	validKV := []byte{1, 2, 3, 4}
	validLogits := pdWireEncodeFloat32(make([]float32, m.Cfg.VocabSize))
	baseHeader := pdWireHeader{
		Protocol:     PDWireProtocol,
		ConfigSHA256: pdWireConfigDigest(m.Cfg),
		VocabSize:    m.Cfg.VocabSize,
		PromptIDs:    prompt,
		PromptSHA256: pdWirePromptDigest(prompt),
		KVFrameBytes: len(validKV),
		LogitsBytes:  len(validLogits),
	}

	cases := []struct {
		name   string
		kv     []byte
		logits []byte
	}{
		{name: "short logits", kv: validKV, logits: pdWireEncodeFloat32(make([]float32, 1))},
		{name: "overlong logits", kv: validKV, logits: pdWireEncodeFloat32(make([]float32, m.Cfg.VocabSize+1))},
		{name: "mismatched kv length", kv: []byte{1, 2}, logits: validLogits},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			conn, err := net.Dial("tcp", server.Addr().String())
			if err != nil {
				t.Fatalf("Dial: %v", err)
			}
			defer conn.Close()
			if err := pdWireWriteFrame(conn, mustJSON(t, baseHeader), pdWireMaxHeaderBytes); err != nil {
				t.Fatalf("write header: %v", err)
			}
			ackRaw, err := pdWireReadFrame(conn, pdWireMaxReplyBytes)
			if err != nil {
				t.Fatalf("read ack: %v", err)
			}
			var ack pdWireAck
			if err := json.Unmarshal(ackRaw, &ack); err != nil || !ack.OK {
				t.Fatalf("unexpected ack: %+v err=%v", ack, err)
			}
			// The server rejects a mismatched frame as soon as it reads the
			// length prefix and closes the socket, so the rest of this
			// client's payload may hit a peer-closed socket. That close is
			// the rejection itself; the assertions below still require a
			// protocol refusal whenever the reply frame reaches us.
			if err := pdWireWriteFrame(conn, tc.kv, pdWireMaxKVFrameBytes); err != nil {
				if !pdWirePeerClosed(err) {
					t.Fatalf("write kv: %v", err)
				}
			} else if err := pdWireWriteFrame(conn, tc.logits, pdWireMaxLogitsBytes); err != nil {
				if !pdWirePeerClosed(err) {
					t.Fatalf("write logits: %v", err)
				}
			}
			replyRaw, err := pdWireReadFrame(conn, pdWireMaxReplyBytes)
			if err != nil {
				if pdWirePeerClosed(err) {
					return // server refused and closed without a readable reply
				}
				t.Fatalf("read reply: %v", err)
			}
			var reply pdWireReply
			if err := json.Unmarshal(replyRaw, &reply); err != nil {
				t.Fatalf("unmarshal reply: %v", err)
			}
			if reply.ErrorCode != pdWireCodeProtocol || reply.Error == "" {
				t.Fatalf("reply = %+v, want protocol refusal code %q", reply, pdWireCodeProtocol)
			}
		})
	}
}
