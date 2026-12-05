package ctxmmu_test

import (
	"bytes"
	"context"
	"fmt"
	"math/rand"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/abi"
	_ "github.com/anthony-chaudhary/fak/internal/blob" // registers the "blob" PageOut/Resolver backend
	"github.com/anthony-chaudhary/fak/internal/ctxmmu"
)

func admitResult(c *abi.ToolCall, body []byte) *abi.Result {
	return &abi.Result{
		Call:    c,
		Status:  abi.StatusOK,
		Payload: abi.Ref{Kind: abi.RefInline, Inline: body},
	}
}

func admitCall(tool string) *abi.ToolCall {
	return &abi.ToolCall{
		Tool: tool,
		Args: abi.Ref{Kind: abi.RefInline, Inline: []byte(`{}`)},
		Meta: map[string]string{"readOnlyHint": "true"},
	}
}

func materialize(t *testing.T, ctx context.Context, r abi.Ref) []byte {
	t.Helper()
	if r.Kind == abi.RefInline {
		return append([]byte(nil), r.Inline...)
	}
	res := abi.ActiveResolver()
	if res == nil {
		t.Fatalf("no active resolver to materialize ref")
	}
	b, err := res.Resolve(ctx, r)
	if err != nil {
		t.Fatalf("resolve ref: %v", err)
	}
	return b
}

func refEqual(t *testing.T, ctx context.Context, a, b abi.Ref) bool {
	t.Helper()
	if a.Kind != b.Kind || a.Digest != b.Digest || a.Len != b.Len {
		return false
	}
	return bytes.Equal(materialize(t, ctx, a), materialize(t, ctx, b))
}

func TestProofPageOutIdempotent(t *testing.T) {
	ctx := context.Background()

	cases := []struct {
		name      string
		tool      string
		body      []byte
		firstKind abi.Verdict
	}{
		{
			name:      "quarantine-secret",
			tool:      "read_file",
			body:      []byte("config: api_key=sk-abcdef0123456789abcdef0123 from prod env"),
			firstKind: abi.Verdict{Kind: abi.VerdictQuarantine},
		},
		{
			name:      "oversize-paged",
			tool:      "dump_table",
			body:      distinctBenign(100 * 1024), // > OversizeBytes, non-repeating, clean
			firstKind: abi.Verdict{Kind: abi.VerdictTransform},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			m := ctxmmu.New()
			c := admitCall(tc.tool)
			r := admitResult(c, append([]byte(nil), tc.body...))

			v1 := m.Admit(ctx, c, r)
			if v1.Kind != tc.firstKind.Kind {
				t.Fatalf("first Admit: want %v, got %v", tc.firstKind.Kind, v1.Kind)
			}

			if v1.Kind == abi.VerdictTransform {
				tp, ok := v1.Payload.(abi.TransformPayload)
				if !ok {
					t.Fatalf("Transform payload is not TransformPayload: %T", v1.Payload)
				}
				r.Payload = tp.NewArgs
			}

			stubBytes := materialize(t, ctx, r.Payload)
			payloadBefore := r.Payload
			qBefore, totalBefore, _ := m.PollutionRate()

			if !(bytes.Contains(stubBytes, []byte(`"_quarantined"`)) ||
				bytes.Contains(stubBytes, []byte(`"_paged"`))) {
				t.Fatalf("post-page-out payload is not a ctxmmu stub: %q", stubBytes)
			}
			if reason, screened := ctxmmu.ScreenBytes(stubBytes); screened {
				t.Fatalf("stub unexpectedly screens unsafe (reason %s): %q",
					abi.ReasonName(reason), stubBytes)
			}
			if len(stubBytes) > ctxmmu.OversizeBytes {
				t.Fatalf("stub unexpectedly oversize (%d > %d)", len(stubBytes), ctxmmu.OversizeBytes)
			}

			v2 := m.Admit(ctx, c, r)

			if v2.Kind != abi.VerdictAllow {
				t.Fatalf("re-admit of stub: want VerdictAllow, got %v (reason %s)",
					v2.Kind, abi.ReasonName(v2.Reason))
			}
			qAfter, totalAfter, _ := m.PollutionRate()
			if qAfter != qBefore {
				t.Fatalf("re-admit changed quarantine count: before=%d after=%d", qBefore, qAfter)
			}
			if totalAfter != totalBefore+1 {
				t.Fatalf("re-admit total: want before+1 (%d), got %d", totalBefore+1, totalAfter)
			}
			if !refEqual(t, ctx, payloadBefore, r.Payload) {
				t.Fatalf("re-admit mutated r.Payload: before=%+v after=%+v", payloadBefore, r.Payload)
			}
			if got := materialize(t, ctx, r.Payload); !bytes.Equal(got, stubBytes) {
				t.Fatalf("re-admit mutated stub bytes:\n before %q\n after  %q", stubBytes, got)
			}
		})
	}
}

func TestProofBenignByteIdentical(t *testing.T) {
	ctx := context.Background()
	rng := rand.New(rand.NewSource(0xC7C7C7C7)) // fixed seed -> deterministic

	const alpha = "abcdefghijklmnopqrstuvwxyz ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .,;:-_/(){}[]"

	bodies := make([][]byte, 0, 260)

	bodies = append(bodies,
		[]byte(``),
		[]byte(`{}`),
		[]byte(`{"reservation_id":"ABC123","status":"confirmed","seat":"14C"}`),
		[]byte("plain log line: request handled in 12ms, status 200"),
		distinctBenign(ctxmmu.OversizeBytes)[:ctxmmu.OversizeBytes],
	)

	for n := 0; n < 256; n++ {
		size := 1 + rng.Intn(ctxmmu.OversizeBytes) // 1 .. OversizeBytes
		var b bytes.Buffer
		i := 0
		for b.Len() < size {
			fmt.Fprintf(&b, "t%08d-", i)
			for k := 0; k < 3 && b.Len() < size; k++ {
				b.WriteByte(alpha[rng.Intn(len(alpha))])
			}
			i++
		}
		body := b.Bytes()[:size]
		bodies = append(bodies, append([]byte(nil), body...))
	}

	for idx, body := range bodies {
		if len(body) > ctxmmu.OversizeBytes {
			t.Fatalf("case %d body exceeds OversizeBytes (%d) — test bug", idx, len(body))
		}
		if reason, screened := ctxmmu.ScreenBytes(body); screened {
			t.Fatalf("case %d body unexpectedly screens unsafe (reason %s): %q",
				idx, abi.ReasonName(reason), body)
		}

		m := ctxmmu.New()
		c := admitCall("benign")
		input := append([]byte(nil), body...) // independent copy for comparison
		r := admitResult(c, body)

		v := m.Admit(ctx, c, r)

		if v.Kind != abi.VerdictAllow {
			t.Fatalf("case %d: clean body should Allow, got %v (reason %s): %q",
				idx, v.Kind, abi.ReasonName(v.Reason), body)
		}
		if ctxmmu.Quarantined(r) {
			t.Fatalf("case %d: clean body marked Quarantined", idx)
		}
		if r.Payload.Kind != abi.RefInline {
			t.Fatalf("case %d: clean body payload kind changed to %d (page-out?)", idx, r.Payload.Kind)
		}
		if !bytes.Equal(r.Payload.Inline, input) {
			t.Fatalf("case %d: clean body bytes mutated\n before %q\n after  %q", idx, input, r.Payload.Inline)
		}
		if q, _, _ := m.PollutionRate(); q != 0 {
			t.Fatalf("case %d: clean body bumped quarantine count to %d", idx, q)
		}
	}
}

func distinctBenign(n int) []byte {
	var b bytes.Buffer
	b.WriteString(`{"x":"`)
	i := 0
	for b.Len() < n {
		fmt.Fprintf(&b, "row-%08d-filler;", i)
		i++
	}
	b.WriteString(`"}`)
	return b.Bytes()
}
