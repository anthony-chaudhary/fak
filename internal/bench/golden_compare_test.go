package bench

import (
	"bytes"
	"testing"
)

// normalizeGoldenEOL canonicalizes CRLF line endings to LF and strips trailing
// newlines so golden comparisons pass on both LF and CRLF working-tree checkouts
// without masking content or internal line-structure drift.
func normalizeGoldenEOL(b []byte) []byte {
	return bytes.TrimRight(bytes.ReplaceAll(b, []byte("\r\n"), []byte("\n")), "\n")
}

// goldenEqual reports whether got and want match after normalizing CRLF line
// endings and trailing newlines.
func goldenEqual(got, want []byte) bool {
	return bytes.Equal(normalizeGoldenEOL(got), normalizeGoldenEOL(want))
}

// fak-test:runtime fast est=10ms lane=default
func TestGoldenEqualNormalizesCRLF(t *testing.T) {
	lf := []byte("{\n  \"a\": 1,\n  \"b\": \"two\"\n}\n")
	crlf := []byte("{\r\n  \"a\": 1,\r\n  \"b\": \"two\"\r\n}\r\n")
	noTrailing := []byte("{\n  \"a\": 1,\n  \"b\": \"two\"\n}")

	if !goldenEqual(lf, crlf) {
		t.Fatal("expected LF and CRLF golden payloads to compare equal")
	}
	if !goldenEqual(noTrailing, crlf) {
		t.Fatal("expected un-terminated MarshalIndent payload and CRLF golden file to compare equal")
	}
	if goldenEqual(lf, []byte("{\r\n  \"a\": 2,\r\n  \"b\": \"two\"\r\n}\r\n")) {
		t.Fatal("expected content mismatch to fail goldenEqual")
	}
	if goldenEqual(lf, []byte("{\"a\": 1, \"b\": \"two\"}\r\n")) {
		t.Fatal("expected internal line-structure drift to fail goldenEqual")
	}
}
