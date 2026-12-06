package leaseref

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestFoldAnnounceScorecardHealthyMultiNode(t *testing.T) {
	key := []byte("shared-ambient-witness-key")
	var bodies []string
	for _, rec := range []AnnounceRecord{
		{LeaseID: "lane-a", Holder: "node-alpha/sess-1", Generation: 1, Tree: []string{"cmd/fak/**"}, Action: AnnounceAcquire},
		{LeaseID: "lane-a", Holder: "node-alpha/sess-1", Generation: 2, Tree: []string{"cmd/fak/**"}, Action: AnnounceRenew},
		{LeaseID: "lane-b", Holder: "node-beta/sess-2", Generation: 1, Tree: []string{"docs/**"}, Action: AnnounceRelease},
	} {
		proj, err := PublicSafeAnnounce(rec, key)
		if err != nil {
			t.Fatalf("PublicSafeAnnounce: %v", err)
		}
		bodies = append(bodies, RenderAnnounce(proj))
	}

	logLines := strings.Join([]string{
		"fak leaseref: ambient-announcement-outcomes success=1 refusal=0 error=0",
		"fak leaseref: ambient-announcement-outcomes success=1 refusal=0 error=0",
		"fak leaseref: ambient-announcement-outcomes success=1 refusal=1 error=0",
	}, "\n")

	payload := FoldAnnounceScorecard(AnnounceScorecardInput{
		Outcomes:      ParseAnnounceOutcomeLines(logLines),
		CommentBodies: bodies,
	})
	if !payload.OK {
		t.Fatalf("expected OK=true, got false; reason=%s kpis=%+v", payload.Reason, payload.KPIs)
	}
	if grade, _ := payload.Corpus["grade"].(string); grade != "A" {
		t.Fatalf("grade = %q, want A", grade)
	}
	if debt, _ := payload.Corpus[AnnounceScorecardDebtKey].(int); debt != 0 {
		t.Fatalf("debt = %d, want 0", debt)
	}
	if holders, _ := payload.Corpus["distinct_holders"].(int); holders != 2 {
		t.Fatalf("distinct_holders = %d, want 2", holders)
	}
	if transitions, _ := payload.Corpus["transitions_seen"].(int); transitions != 3 {
		t.Fatalf("transitions_seen = %d, want 3", transitions)
	}
}

func TestFoldAnnounceScorecardDefectsAndColdCorpus(t *testing.T) {
	t.Run("DeliveryErrorCausesDebt", func(t *testing.T) {
		p := FoldAnnounceScorecard(AnnounceScorecardInput{
			Outcomes: AnnounceOutcomeCounts{Success: 2, Refusal: 1, Error: 2},
		})
		if p.OK {
			t.Fatalf("expected OK=false when delivery errors occurred")
		}
		if debt, _ := p.Corpus[AnnounceScorecardDebtKey].(int); debt == 0 {
			t.Fatalf("expected non-zero debt on delivery error")
		}
	})

	t.Run("LegacySchemaDriftCausesDebt", func(t *testing.T) {
		key := []byte("shared-ambient-witness-key")
		pub, err := PublicSafeAnnounce(AnnounceRecord{LeaseID: "l1", Holder: "n1", Action: AnnounceAcquire}, key)
		if err != nil {
			t.Fatal(err)
		}
		legacy := AnnounceRecord{LeaseID: "l2", Holder: "raw-node", Action: AnnounceRelease}
		p := FoldAnnounceScorecard(AnnounceScorecardInput{
			CommentBodies: []string{RenderAnnounce(pub), RenderAnnounce(legacy)},
		})
		if p.OK {
			t.Fatalf("expected OK=false when legacy unprojected announcement present")
		}
		if leg, _ := p.Corpus["legacy_announcements"].(int); leg != 1 {
			t.Fatalf("legacy_announcements = %d, want 1", leg)
		}
	})

	t.Run("ColdCorpusIsHonestClean", func(t *testing.T) {
		p := FoldAnnounceScorecard(AnnounceScorecardInput{})
		if !p.OK {
			t.Fatalf("expected empty corpus OK=true, got false: %s", p.Reason)
		}
		if len(p.KPIs) != 3 {
			t.Fatalf("len(KPIs) = %d, want 3", len(p.KPIs))
		}
	})
}

func TestRunAnnounceScorecardCLI(t *testing.T) {
	dir := t.TempDir()
	logFile := filepath.Join(dir, "announce.log")
	if err := os.WriteFile(logFile, []byte("fak leaseref: ambient-announcement-outcomes success=2 refusal=0 error=1\n"), 0644); err != nil {
		t.Fatal(err)
	}
	commentsFile := filepath.Join(dir, "comments.json")
	key := []byte("shared-ambient-witness-key")
	pub, err := PublicSafeAnnounce(AnnounceRecord{LeaseID: "l1", Holder: "h1", Generation: 1, Action: AnnounceAcquire}, key)
	if err != nil {
		t.Fatal(err)
	}
	commentsJSON, _ := json.Marshal(map[string]any{
		"comments": []map[string]string{{"body": RenderAnnounce(pub)}},
	})
	if err := os.WriteFile(commentsFile, commentsJSON, 0644); err != nil {
		t.Fatal(err)
	}

	var stdout, stderr bytes.Buffer
	rc := RunAnnounceScorecard(&stdout, &stderr, []string{"--log", logFile, "--comments-file", commentsFile, "--json", "--check"}, dir)
	if rc != 1 {
		t.Fatalf("rc = %d, want 1 with --check on delivery error; stdout=%s stderr=%s", rc, stdout.String(), stderr.String())
	}
	var decoded map[string]any
	if err := json.Unmarshal(stdout.Bytes(), &decoded); err != nil {
		t.Fatalf("invalid json output: %v; stdout=%s", err, stdout.String())
	}
	if ok, _ := decoded["ok"].(bool); ok {
		t.Fatalf("expected decoded ok=false")
	}

	stdout.Reset()
	stderr.Reset()
	rcBad := RunAnnounceScorecard(&stdout, &stderr, []string{"unexpected-arg"}, dir)
	if rcBad != 2 {
		t.Fatalf("rcBad = %d, want 2", rcBad)
	}
}
