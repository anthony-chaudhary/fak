package ctxmmu_test

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"image"
	"image/color"
	"image/png"
	"strings"
	"sync"
	"testing"

	"github.com/anthony-chaudhary/fak/internal/abi"
	_ "github.com/anthony-chaudhary/fak/internal/blob" // CAS backend backing the dedup witness
	"github.com/anthony-chaudhary/fak/internal/ctxmmu"
	"github.com/anthony-chaudhary/fak/internal/wirescreen" // PhashScreen: the phash dedup proposer seam
)

var registerPhashOnce sync.Once

func ensurePhashScreen() {
	registerPhashOnce.Do(func() { abi.RegisterSemanticScreen(wirescreen.PhashScreen()) })
}

func oversizedBase64Image(t *testing.T, seed uint64) []byte {
	t.Helper()
	const dim = 128
	img := image.NewGray(image.Rect(0, 0, dim, dim))
	s := seed*2862933555777941757 + 3037000493
	if s == 0 {
		s = 1
	}
	for y := 0; y < dim; y++ {
		for x := 0; x < dim; x++ {
			s = s*6364136223846793005 + 1442695040888963407 // Knuth MMIX LCG
			img.SetGray(x, y, color.Gray{Y: uint8(s>>33) ^ uint8(x*int(seed+1)) ^ uint8(y)})
		}
	}
	var buf bytes.Buffer
	if err := png.Encode(&buf, img); err != nil {
		t.Fatalf("png encode: %v", err)
	}
	body := []byte(base64.StdEncoding.EncodeToString(buf.Bytes()))
	if len(body) <= ctxmmu.OversizeBytes {
		t.Fatalf("test screenshot body %d bytes must exceed OversizeBytes %d", len(body), ctxmmu.OversizeBytes)
	}
	if _, floored := ctxmmu.ScreenBytes(body); floored {
		t.Fatalf("test screenshot body tripped the regex floor — pick different content")
	}
	return body
}

func transformStub(t *testing.T, ctx context.Context, v abi.Verdict) map[string]any {
	t.Helper()
	tp, ok := v.Payload.(abi.TransformPayload)
	if !ok {
		t.Fatalf("verdict payload is not TransformPayload: %T", v.Payload)
	}
	b := resolveBody(t, ctx, tp.NewArgs)
	var stub map[string]any
	if err := json.Unmarshal(b, &stub); err != nil {
		t.Fatalf("transform stub is not valid JSON: %v (%s)", err, b)
	}
	return stub
}

func stubDigest(t *testing.T, ctx context.Context, v abi.Verdict) string {
	t.Helper()
	d, _ := transformStub(t, ctx, v)["digest"].(string)
	return d
}

func TestPhashDedupCollapseAndByteExactRestore(t *testing.T) {
	ensurePhashScreen()
	ctx := context.Background()
	m := ctxmmu.New()
	body := oversizedBase64Image(t, 1)

	c1 := call("screenshot")
	r1 := result(c1, body)
	v1 := m.Admit(ctx, c1, r1)
	if v1.Kind != abi.VerdictTransform {
		t.Fatalf("first sight oversize screenshot: want VerdictTransform (opaque page-out), got %v", v1.Kind)
	}
	if d := stubDigest(t, ctx, v1); d != "" {
		t.Fatalf("first sight must NOT be deduped (one-sided: a new frame is not redundant), got digest %q", d)
	}

	c2 := call("screenshot")
	r2 := result(c2, body)
	digestedBefore := m.Digested()
	v2 := m.Admit(ctx, c2, r2)
	if v2.Kind != abi.VerdictTransform {
		t.Fatalf("duplicate frame: want VerdictTransform (dedup), got %v (reason %s)", v2.Kind, abi.ReasonName(v2.Reason))
	}
	digest := stubDigest(t, ctx, v2)
	if !strings.HasPrefix(digest, "unchanged, see frame#") {
		t.Fatalf("duplicate frame stub digest = %q, want an \"unchanged, see frame#k\" dedup pointer", digest)
	}
	if m.Digested() != digestedBefore+1 {
		t.Fatalf("Digested() = %d, want %d (the dedup collapse must be observed)", m.Digested(), digestedBefore+1)
	}
	tp, ok := v2.Payload.(abi.TransformPayload)
	if !ok {
		t.Fatalf("dedup verdict payload is not TransformPayload: %T", v2.Payload)
	}
	if tp.NewArgs.Len >= ctxmmu.PointerMax {
		t.Fatalf("dedup pointer len %d >= PointerMax %d", tp.NewArgs.Len, ctxmmu.PointerMax)
	}

	id := r2.Meta["pageout_id"]
	if id == "" {
		t.Fatalf("dedup page-out minted no pageout_id (the original is not recoverable)")
	}
	if _, err := m.PageIn(ctx, id); err == nil {
		t.Fatalf("PageIn before Clear must be refused (witness discipline)")
	}
	m.Clear(id)
	restored, err := m.PageIn(ctx, id)
	if err != nil {
		t.Fatalf("PageIn after Clear: unexpected error %v", err)
	}
	if !bytes.Equal(restored, body) {
		t.Fatalf("deduped frame did NOT restore byte-exact — the dedup pointer is lossy display, never the witness")
	}
}

func TestPhashDedupNewAndDifferentFramesFallThrough(t *testing.T) {
	ensurePhashScreen()
	ctx := context.Background()
	m := ctxmmu.New()

	for _, seed := range []uint64{42, 99, 197} { // distinct seeds -> perceptually different frames
		body := oversizedBase64Image(t, seed)
		c := call("screenshot")
		r := result(c, body)
		v := m.Admit(ctx, c, r)
		if v.Kind != abi.VerdictTransform {
			t.Fatalf("seed %d: a non-duplicate oversize frame must fall through to opaque page-out (VerdictTransform), got %v", seed, v.Kind)
		}
		if d := stubDigest(t, ctx, v); d != "" {
			t.Errorf("seed %d: a non-duplicate frame must NOT carry a dedup pointer, got digest %q", seed, d)
		}
		if r.Meta["pageout_id"] != "" {
			t.Errorf("seed %d: opaque page-out must not set pageout_id (no held-ledger witness), got %q", seed, r.Meta["pageout_id"])
		}
	}
}

func TestPhashDedupReSendNamesSamePriorFrame(t *testing.T) {
	ensurePhashScreen()
	ctx := context.Background()
	m := ctxmmu.New()
	body := oversizedBase64Image(t, 5)

	r0 := result(call("screenshot"), body)
	m.Admit(ctx, call("screenshot"), r0)

	var firstDigest string
	for i := 0; i < 2; i++ {
		r := result(call("screenshot"), body)
		v := m.Admit(ctx, call("screenshot"), r)
		if v.Kind != abi.VerdictTransform {
			t.Fatalf("re-send %d: want VerdictTransform (dedup), got %v", i, v.Kind)
		}
		d := stubDigest(t, ctx, v)
		if !strings.HasPrefix(d, "unchanged, see frame#") {
			t.Fatalf("re-send %d: stub digest = %q, want a dedup pointer", i, d)
		}
		if i == 0 {
			firstDigest = d
		} else if d != firstDigest {
			t.Errorf("re-send %d dedup pointer = %q, want %q (the prior frame is stable)", i, d, firstDigest)
		}
		id := r.Meta["pageout_id"]
		if id == "" {
			t.Fatalf("re-send %d: no pageout_id", i)
		}
		m.Clear(id)
		restored, err := m.PageIn(ctx, id)
		if err != nil {
			t.Fatalf("re-send %d PageIn: %v", i, err)
		}
		if !bytes.Equal(restored, body) {
			t.Fatalf("re-send %d: restored bytes differ from the original frame", i)
		}
	}
}
