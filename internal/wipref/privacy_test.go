package wipref

import (
	"strings"
	"testing"
)

func TestSyncPrivacyRequiresConfirmationForMultipleSessions(t *testing.T) {
	single := []RefRecord{
		{Ref: "refs/fak/wip/sess-a", Stamp: Stamp{SessionID: "sess-a", Host: "host-a", DeltaBytes: 128}},
	}
	if SyncPrivacyRequired(single) {
		t.Fatal("single session should not require privacy confirmation")
	}

	multi := []RefRecord{
		{Ref: "refs/fak/wip/sess-b", Stamp: Stamp{SessionID: "sess-b", Host: "host-b", DeltaBytes: 2 * DefaultMaxDeltaBytes}},
		{Ref: "refs/fak/wip/sess-a", Stamp: Stamp{SessionID: "sess-a", Host: "host-a", DeltaBytes: 512}},
	}
	if !SyncPrivacyRequired(multi) {
		t.Fatal("two sessions must require privacy confirmation")
	}

	rows := SyncPrivacySummary(multi, DefaultMaxDeltaBytes)
	if len(rows) != 2 {
		t.Fatalf("got %d rows, want 2", len(rows))
	}
	if rows[0].Session != "sess-a" || rows[1].Session != "sess-b" {
		t.Fatalf("unexpected row order: %+v", rows)
	}
	if rows[0].Class != PublishFull || rows[1].Class != PublishMetadataOnly {
		t.Fatalf("unexpected classes: %+v", rows)
	}

	rendered := FormatPrivacySummary(rows)
	for _, want := range []string{"2 session(s)", "sess-a", "host=host-a", "sess-b", "host=host-b"} {
		if !strings.Contains(rendered, want) {
			t.Fatalf("summary missing %q:\n%s", want, rendered)
		}
	}
}
