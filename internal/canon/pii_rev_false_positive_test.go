package canon

import (
	"encoding/base64"
	"testing"
)

func TestScanAdmitsCodeAtRevWithoutBidiControl(t *testing.T) {
	for _, sample := range []string{
		"llama.cpp@29b52d398b (GGUF, src/models/inkling2-loop.cpp)",
		"go.mod@main",
		"pkg.v2@abcdef1234",
	} {
		if f := Scan([]byte(sample)); f.PII {
			t.Errorf("plain code-at-rev %q falsely flagged PII: %+v", sample, f)
		}
	}
	bidi := []byte("\u202e" + reverseRunes("carol@acme.example"))
	if f := Scan(bidi); !f.PII {
		t.Errorf("bidi-reversed email missed by Scan: %+v", f)
	}
	if RawPIIComplete(bidi) {
		t.Error("bidi-reversed email must not report RawPIIComplete")
	}
	if !Scan([]byte("owner alice@acme.example")).PII {
		t.Error("raw email missed by Scan")
	}
	b64 := []byte("decode: " + base64.StdEncoding.EncodeToString([]byte("carol@acme.example")))
	if !Scan(b64).PII {
		t.Error("base64-obfuscated email missed by Scan")
	}
}

func TestHasCanonicalPIIExceptIgnoresReversedCodeAtRev(t *testing.T) {
	if HasCanonicalPIIExcept([]byte("llama.cpp@29b52d398b"), nil) {
		t.Error("plain ASCII body should not report canonical PII")
	}
	if HasCanonicalPIIExcept([]byte("go.mod@main"), nil) {
		t.Error("go.mod@main should not report canonical PII")
	}
	body := []byte("\u202e" + reverseRunes("carol@acme.example"))
	if !HasCanonicalPIIExcept(body, nil) {
		t.Error("bidi-wrapped reversed email should report canonical PII")
	}
}
