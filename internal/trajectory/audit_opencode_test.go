package trajectory

import (
	"encoding/base64"
	"errors"
	"os"
	"path/filepath"
	"testing"
)

// Sanitized fixture: sqlite3 database (page_size 512, no aggregate columns)
// with session/message/part tables as OpenCode creates them. Rows:
// s1: m1 user, m2 assistant (100/20/cache r7 w3, tools c1 ok + c2 error, text,
// unknown part type), m3 assistant with NO usage + unparseable part; s2: m4.
const openCodeSQLiteFixtureB64 = "U1FMaXRlIGZvcm1hdCAzAAIAAQEAQCAgAAAABAAAAAUAAAAAAAAAAAAAAAMAAAAEAAAAAAAAAAAAAAABAAAAAAAAAAAAAAAAAAAA" +
	"AAAAAAAAAAAAAAAAAAAAAAAAAAAEAC6KFAUAAAAAAgAAAAAABQECAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA" +
	"AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA" +
	"AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAABgMGAAAAAACBJAIHFxsbAYIfdGFibGVtZXNzYWdlbWVzc2FnZQNDUkVB" +
	"VEUgVEFCTEUgbWVzc2FnZShpZCB0ZXh0LCBzZXNzaW9uX2lkIHRleHQgbm90IG51bGwsIHRpbWVfY3JlYXRlZCBpbnRlZ2VyIG5v" +
	"dCBudWxsLCB0aW1lX3VwZGF0ZWQgaW50ZWdlciBub3QgbnVsbCwgZGF0YSB0ZXh0IG5vdCBudWxsKU0BBhcbGwFzdGFibGVzZXNz" +
	"aW9uc2Vzc2lvbgJDUkVBVEUgVEFCTEUgc2Vzc2lvbihpZCB0ZXh0LCB0aW1lX2NyZWF0ZWQgaW50ZWdlcikNAAAAAgHuAAH3Ae4A" +
	"AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA" +
	"AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA" +
	"AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA" +
	"AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA" +
	"AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA" +
	"AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA" +
	"AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAcCAxECczILuAcBAxECczED6A0AAAAEAJQAAeABTAEUAJQAAAAAAAAAAAAA" +
	"AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA" +
	"AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAB+BAcREQICgWttNHMyC7gLuHsicm9sZSI6ICJh" +
	"c3Npc3RhbnQiLCAibW9kZWxJRCI6ICJxd2VuIiwgInRva2VucyI6IHsiaW5wdXQiOiAxLCAib3V0cHV0IjogMiwgImNhY2hlIjog" +
	"eyJyZWFkIjogMCwgIndyaXRlIjogMH19fTYDBhERAgJdbTNzMQPqA+p7InJvbGUiOiAiYXNzaXN0YW50IiwgIm1vZGVsSUQiOiAi" +
	"cXdlbiJ9gRECBxERAgKCEW0yczED6QPpeyJyb2xlIjogImFzc2lzdGFudCIsICJtb2RlbElEIjogInF3ZW4iLCAidG9rZW5zIjog" +
	"eyJpbnB1dCI6IDEwMCwgIm91dHB1dCI6IDIwLCAicmVhc29uaW5nIjogNSwgImNhY2hlIjogeyJyZWFkIjogNywgIndyaXRlIjog" +
	"M319fR4BBhERAgItbTFzMQPoA+h7InJvbGUiOiAidXNlciJ9DQAAAAUAxgABmgE4AQcA4QDGAAAAAAAAAAAAAAAAAAAAAAAAAAAA" +
	"AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA" +
	"AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA" +
	"AAAAAAAAAAAAGQUHERERAgIdcDVtM3MxA+oD6m5vdCBqc29uJAQHERERAgIzcDRtMnMxA+kD6XsidHlwZSI6ICJteXN0ZXJ5In0v" +
	"AwcRERECAklwM20yczED6QPpeyJ0eXBlIjogInRleHQiLCAidGV4dCI6ICJoaSJ9YAIIERERAgKBKXAybTJzMQPpA+l7InR5cGUi" +
	"OiAidG9vbCIsICJjYWxsSUQiOiAiYzIiLCAidG9vbCI6ICJyZWFkIiwgInN0YXRlIjogeyJzdGF0dXMiOiAiZXJyb3IifX1kAQgR" +
	"ERECAoExcDFtMnMxA+kD6XsidHlwZSI6ICJ0b29sIiwgImNhbGxJRCI6ICJjMSIsICJ0b29sIjogImJhc2giLCAic3RhdGUiOiB7" +
	"InN0YXR1cyI6ICJjb21wbGV0ZWQifX0NAAAAAwBSAAGxAQoAUgAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA" +
	"AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAgTUDBxcVFQGCTXRhYmxlcGFydHBhcnQEQ1JFQVRFIFRBQkxFIHBhcnQoaWQg" +
	"dGV4dCwgbWVzc2FnZV9pZCB0ZXh0IG5vdCBudWxsLCBzZXNzaW9uX2lkIHRleHQgbm90IG51bGwsIHRpbWVfY3JlYXRlZCBpbnRl" +
	"Z2VyIG5vdCBudWxsLCB0aW1lX3VwZGF0ZWQgaW50ZWdlciBub3QgbnVsbCwgZGF0YSB0ZXh0IG5vdCBudWxsKYEkAgcXGxsBgh90" +
	"YWJsZW1lc3NhZ2VtZXNzYWdlA0NSRUFURSBUQUJMRSBtZXNzYWdlKGlkIHRleHQsIHNlc3Npb25faWQgdGV4dCBub3QgbnVsbCwg" +
	"dGltZV9jcmVhdGVkIGludGVnZXIgbm90IG51bGwsIHRpbWVfdXBkYXRlZCBpbnRlZ2VyIG5vdCBudWxsLCBkYXRhIHRleHQgbm90" +
	"IG51bGwpTQEGFxsbAXN0YWJsZXNlc3Npb25zZXNzaW9uAkNSRUFURSBUQUJMRSBzZXNzaW9uKGlkIHRleHQsIHRpbWVfY3JlYXRl" +
	"ZCBpbnRlZ2VyKQ=="

func writeOpenCodeFixture(t *testing.T) string {
	t.Helper()
	raw, err := base64.StdEncoding.DecodeString(openCodeSQLiteFixtureB64)
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), "opencode.db")
	if err := os.WriteFile(path, raw, 0o600); err != nil {
		t.Fatal(err)
	}
	return path
}

// fak-test:runtime fast est=20ms
func TestAuditOpenCodeSQLiteExactUsageAndTools(t *testing.T) {
	t.Parallel()
	path := writeOpenCodeFixture(t)
	before, _ := os.ReadFile(path)
	res, err := ReadOpenCodeSQLite(path, OpenCodeSQLiteLimits{})
	if err != nil {
		t.Fatal(err)
	}
	after, _ := os.ReadFile(path)
	if string(before) != string(after) {
		t.Fatal("reader mutated the source")
	}
	if res.Truncated || res.SourceSHA256 == "" || res.SchemaVersion != "user_version=0 tables=message,part,session" {
		t.Fatalf("meta: %+v", res)
	}
	if len(res.Usage) != 3 {
		t.Fatalf("usage rows = %d", len(res.Usage))
	}
	u := res.Usage[0]
	want := AuditTokens{InputTokens: 100, OutputTokens: 20, CacheReadTokens: 7, CacheCreateTokens: 3}
	if u.MessageID != "m2" || !u.Exact || u.Tokens == nil || *u.Tokens != want || u.Reasoning == nil || *u.Reasoning != 5 {
		t.Fatalf("m2 usage: %+v", u)
	}
	if m3 := res.Usage[1]; m3.MessageID != "m3" || m3.Exact || m3.Tokens != nil || m3.Source != "missing" {
		t.Fatalf("missing usage must not be a zero: %+v", m3)
	}
	if m4 := res.Usage[2]; m4.Tokens == nil || *m4.Tokens != (AuditTokens{InputTokens: 1, OutputTokens: 2}) {
		t.Fatalf("explicit zero cache must stay exact: %+v", m4)
	}
	if len(res.Tools) != 2 || res.Tools[0].CallID != "c1" || res.Tools[0].Failed ||
		res.Tools[1].CallID != "c2" || !res.Tools[1].Failed || res.Tools[1].Tool != "read" {
		t.Fatalf("tools: %+v", res.Tools)
	}
	if len(res.Sessions) != 2 || res.Sessions[0] != "s1" {
		t.Fatalf("sessions: %v", res.Sessions)
	}
	// 4 messages + 5 parts = 9 examined; 2 unknown (mystery type, bad json).
	if res.Parsed != 7 || res.Unknown != 2 || res.UnknownReasons["part_type_mystery"] != 1 || res.UnknownReasons["part_data_not_json"] != 1 {
		t.Fatalf("accounting: parsed=%d unknown=%d %v", res.Parsed, res.Unknown, res.UnknownReasons)
	}
}

// fak-test:runtime fast est=20ms
func TestAuditOpenCodeSQLiteLimits(t *testing.T) {
	t.Parallel()
	path := writeOpenCodeFixture(t)
	if res, err := ReadOpenCodeSQLite(path, OpenCodeSQLiteLimits{MaxSessions: 1}); err != nil || len(res.Sessions) != 1 || res.LimitHit != "max_sessions" || len(res.Usage) != 2 {
		t.Fatalf("max_sessions: %v %+v", err, res)
	}
	if res, err := ReadOpenCodeSQLite(path, OpenCodeSQLiteLimits{SinceMillis: 2000}); err != nil || len(res.Usage) != 1 || res.Usage[0].MessageID != "m4" || len(res.Tools) != 0 {
		t.Fatalf("since: %v %+v", err, res)
	}
	if res, err := ReadOpenCodeSQLite(path, OpenCodeSQLiteLimits{MaxRecords: 2}); err != nil || res.LimitHit != "max_records" || res.Parsed+res.Unknown != 2 {
		t.Fatalf("max_records: %v %+v", err, res)
	}
	for _, maxBytes := range []int64{512, 1024, 1536} {
		res, err := ReadOpenCodeSQLite(path, OpenCodeSQLiteLimits{MaxBytes: maxBytes})
		if !res.Truncated || res.BytesRead != maxBytes || res.FileBytes != 2560 || res.SourceSHA256 == "" {
			t.Fatalf("max_bytes %d: %+v", maxBytes, res)
		}
		if err == nil && res.Unknown == 0 {
			t.Fatalf("max_bytes %d: truncation silently dropped rows: %+v", maxBytes, res)
		}
		if err != nil && !errors.Is(err, ErrOpenCodeSQLiteSchema) {
			t.Fatalf("max_bytes %d: %v", maxBytes, err)
		}
	}
	if res, err := ReadOpenCodeSQLite(path, OpenCodeSQLiteLimits{MaxBytes: 2048}); err != nil || res.Truncated || res.BytesRead != 2048 || res.Parsed != 7 {
		t.Fatalf("max_bytes 2048 page-on-demand: %v %+v", err, res)
	}
}

// fak-test:runtime fast est=20ms
func TestAuditOpenCodeSQLiteUnknownSchema(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	junk := filepath.Join(dir, "junk.db")
	if err := os.WriteFile(junk, []byte("definitely not sqlite, just text padding padding padding padding padding padding padding padding padding padding"), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := ReadOpenCodeSQLite(junk, OpenCodeSQLiteLimits{}); !errors.Is(err, ErrOpenCodeSQLiteSchema) {
		t.Fatalf("junk: %v", err)
	}
	if _, err := ReadOpenCodeSQLite(filepath.Join(dir, "missing.db"), OpenCodeSQLiteLimits{}); err == nil {
		t.Fatal("missing file must error")
	}
}
