package modelengine

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"io"
	"net"
	"slices"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/model"
)

type recordingPrefixConn struct {
	input     []byte
	pos       int
	prefixEnd int
	bodyReads int
	out       bytes.Buffer
}

func (c *recordingPrefixConn) Read(p []byte) (int, error) {
	if c.pos >= c.prefixEnd {
		c.bodyReads++
		return 0, io.EOF
	}
	avail := c.prefixEnd - c.pos
	if len(p) > avail {
		p = p[:avail]
	}
	n := copy(p, c.input[c.pos:c.prefixEnd])
	c.pos += n
	return n, nil
}

func (c *recordingPrefixConn) Write(p []byte) (int, error) {
	return c.out.Write(p)
}

func (c *recordingPrefixConn) Close() error                     { return nil }
func (c *recordingPrefixConn) LocalAddr() net.Addr              { return stubAddr("local") }
func (c *recordingPrefixConn) RemoteAddr() net.Addr             { return stubAddr("remote") }
func (c *recordingPrefixConn) SetDeadline(time.Time) error      { return nil }
func (c *recordingPrefixConn) SetReadDeadline(time.Time) error  { return nil }
func (c *recordingPrefixConn) SetWriteDeadline(time.Time) error { return nil }

type stubAddr string

func (a stubAddr) Network() string { return "tcp" }
func (a stubAddr) String() string  { return string(a) }

func encodeRawPrefixFrame(n uint64, body []byte) []byte {
	var buf bytes.Buffer
	var hdr [8]byte
	binary.BigEndian.PutUint64(hdr[:], n)
	buf.Write(hdr[:])
	buf.Write(body)
	return buf.Bytes()
}

func TestPDWireRejectsMismatchedPayloadPrefixBeforeBodyRead(t *testing.T) {
	m := model.NewSynthetic(SyntheticConfig())
	cluster := NewNativePDCluster(m, 1)
	defer cluster.Close()
	server := NewPDWireServer(cluster)

	prompt := []int{1, 2, 3}
	validKV := []byte{1, 2, 3, 4}
	validLogits := pdWireEncodeFloat32(make([]float32, m.Cfg.VocabSize))

	cases := []struct {
		name      string
		streamed  bool
		buildWire func(t *testing.T, hdrBytes []byte) (input []byte, prefixEnd int)
	}{
		{
			name: "kv_oversized_within_global_limit",
			buildWire: func(t *testing.T, hdrBytes []byte) ([]byte, int) {
				var b bytes.Buffer
				b.Write(hdrBytes)
				prefixEnd := b.Len() + 8
				b.Write(encodeRawPrefixFrame(uint64(len(validKV)+1), []byte("excess-body")))
				return b.Bytes(), prefixEnd
			},
		},
		{
			name:     "kv_multi_gigabyte_prefix",
			streamed: true,
			buildWire: func(t *testing.T, hdrBytes []byte) ([]byte, int) {
				var b bytes.Buffer
				b.Write(hdrBytes)
				prefixEnd := b.Len() + 8
				b.Write(encodeRawPrefixFrame(uint64(1)<<40, []byte("never-read")))
				return b.Bytes(), prefixEnd
			},
		},
		{
			name: "kv_undersized_prefix",
			buildWire: func(t *testing.T, hdrBytes []byte) ([]byte, int) {
				var b bytes.Buffer
				b.Write(hdrBytes)
				prefixEnd := b.Len() + 8
				b.Write(encodeRawPrefixFrame(2, []byte("ab")))
				return b.Bytes(), prefixEnd
			},
		},
		{
			name: "logits_oversized_within_global_limit",
			buildWire: func(t *testing.T, hdrBytes []byte) ([]byte, int) {
				var b bytes.Buffer
				b.Write(hdrBytes)
				b.Write(encodeRawPrefixFrame(uint64(len(validKV)), validKV))
				prefixEnd := b.Len() + 8
				b.Write(encodeRawPrefixFrame(uint64(len(validLogits)+4), []byte("never-read")))
				return b.Bytes(), prefixEnd
			},
		},
		{
			name:     "logits_above_global_limit",
			streamed: true,
			buildWire: func(t *testing.T, hdrBytes []byte) ([]byte, int) {
				var b bytes.Buffer
				b.Write(hdrBytes)
				b.Write(encodeRawPrefixFrame(uint64(len(validKV)), validKV))
				prefixEnd := b.Len() + 8
				b.Write(encodeRawPrefixFrame(pdWireMaxLogitsBytes+1, []byte("never-read")))
				return b.Bytes(), prefixEnd
			},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			hdr := pdWireHeader{
				Protocol:     PDWireProtocol,
				ConfigSHA256: pdWireConfigDigest(m.Cfg),
				VocabSize:    m.Cfg.VocabSize,
				PromptIDs:    prompt,
				PromptSHA256: pdWirePromptDigest(prompt),
				KVFrameBytes: len(validKV),
				LogitsBytes:  len(validLogits),
				StreamTokens: tc.streamed,
			}
			hdrJSON := mustJSON(t, hdr)
			hdrFrame := encodeRawPrefixFrame(uint64(len(hdrJSON)), hdrJSON)
			wire, prefixEnd := tc.buildWire(t, hdrFrame)

			conn := &recordingPrefixConn{input: wire, prefixEnd: prefixEnd}
			err := server.serveHandoff(context.Background(), conn)
			if !errors.Is(err, ErrPDWireProtocol) {
				t.Fatalf("serveHandoff err = %v, want errors.Is(_, ErrPDWireProtocol)", err)
			}
			if conn.bodyReads != 0 {
				t.Fatalf("attempted %d body reads after mismatched prefix, want 0", conn.bodyReads)
			}
			if conn.pos != prefixEnd {
				t.Fatalf("read %d bytes, want exact prefix boundary %d", conn.pos, prefixEnd)
			}

			r := bytes.NewReader(conn.out.Bytes())
			ackRaw, err := pdWireReadFrame(r, pdWireMaxReplyBytes)
			if err != nil {
				t.Fatalf("read ack: %v", err)
			}
			var ack pdWireAck
			if err := json.Unmarshal(ackRaw, &ack); err != nil || !ack.OK {
				t.Fatalf("ack = %+v err=%v, want ok=true", ack, err)
			}
			replyRaw, err := pdWireReadFrame(r, pdWireMaxReplyBytes)
			if err != nil {
				t.Fatalf("read refusal reply: %v", err)
			}
			if tc.streamed {
				var fr pdWireStreamFrame
				if err := json.Unmarshal(replyRaw, &fr); err != nil {
					t.Fatalf("unmarshal streamed reply: %v", err)
				}
				if fr.Kind != pdWireFrameReply || fr.ErrorCode != pdWireCodeProtocol || fr.Error == "" {
					t.Fatalf("streamed refusal = %+v, want protocol error", fr)
				}
			} else {
				var rep pdWireReply
				if err := json.Unmarshal(replyRaw, &rep); err != nil {
					t.Fatalf("unmarshal legacy reply: %v", err)
				}
				if rep.ErrorCode != pdWireCodeProtocol || rep.Error == "" {
					t.Fatalf("legacy refusal = %+v, want protocol error", rep)
				}
			}

			for _, dw := range cluster.DecodeWorkers() {
				if st := dw.Stats(); st.DecodeImports != 0 || st.SchedulerAdmits != 0 {
					t.Fatalf("decode worker %q mutated on rejected prefix: %+v", dw.name, st)
				}
			}
		})
	}
}

func TestPDWireGenericFrameControlAndExactLengthParity(t *testing.T) {
	t.Run("generic_frame_rejects_over_limit_before_body_read", func(t *testing.T) {
		wire := encodeRawPrefixFrame(17, []byte("never-read"))
		conn := &recordingPrefixConn{input: wire, prefixEnd: 8}
		if _, err := pdWireReadFrame(conn, 16); !errors.Is(err, ErrPDWireProtocol) {
			t.Fatalf("pdWireReadFrame err = %v, want ErrPDWireProtocol", err)
		}
		if conn.bodyReads != 0 {
			t.Fatalf("bodyReads = %d, want 0", conn.bodyReads)
		}
		exact := encodeRawPrefixFrame(4, []byte("abcd"))
		got, err := pdWireReadFrame(bytes.NewReader(exact), 4)
		if err != nil || string(got) != "abcd" {
			t.Fatalf("pdWireReadFrame exact = %q, %v; want abcd, nil", got, err)
		}
	})

	t.Run("exact_length_real_wire_parity", func(t *testing.T) {
		m := model.NewSynthetic(SyntheticConfig())
		prefill := NewNativePDCluster(m, 1)
		defer prefill.Close()
		decode := NewNativePDCluster(m, 1)
		defer decode.Close()

		server := NewPDWireServer(decode)
		if err := server.Listen("127.0.0.1:0"); err != nil {
			t.Fatalf("Listen: %v", err)
		}
		go func() { _ = server.Serve() }()
		defer server.Close()

		client := NewPDWireClient(prefill, server.Addr().String(), time.Second)
		ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
		defer cancel()

		prompt := []int{3, 7, 11, 5}
		frame, logits, err := prefill.PrefillForWire(ctx, pdWireTestRequest(prompt))
		if err != nil {
			t.Fatalf("PrefillForWire: %v", err)
		}
		res, err := client.Ship(ctx, PDShipRequest{KVFrame: frame, Logits: logits, Prompt: prompt, GenBudget: 3})
		if err != nil {
			t.Fatalf("Ship: %v", err)
		}
		want := serialGreedyTokens(m, prompt)[:3]
		if !slices.Equal(res.Tokens, want) {
			t.Fatalf("tokens = %v, want %v", res.Tokens, want)
		}
	})
}
