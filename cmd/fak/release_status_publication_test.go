package main

import (
	"strings"
	"testing"
	"time"

	"github.com/anthony-chaudhary/fak/internal/releasestatus"
)

func TestReleaseStatusPublicationLifecycleStates(t *testing.T) {
	origExternal := releaseStatusExternalJSON
	origNow := releaseStatusNow
	t.Cleanup(func() {
		releaseStatusExternalJSON = origExternal
		releaseStatusNow = origNow
	})

	fixedNow := time.Date(2026, 12, 6, 12, 0, 0, 0, time.UTC)
	releaseStatusNow = func() time.Time { return fixedNow }

	t.Run("verified_latest_and_render", func(t *testing.T) {
		assets := make([]any, 11)
		for i := range assets {
			assets[i] = map[string]any{"name": "asset"}
		}
		releaseStatusExternalJSON = func(_ string, _ time.Duration, name string, args ...string) (any, error) {
			joined := name + " " + strings.Join(args, " ")
			switch {
			case strings.Contains(joined, "releases/latest"):
				return map[string]any{"tag_name": "v0.63.0"}, nil
			case strings.Contains(joined, "run list"):
				return []any{
					map[string]any{
						"databaseId": float64(7701),
						"attempt":    float64(1),
						"status":     "completed",
						"conclusion": "success",
						"createdAt":  fixedNow.Add(-10 * time.Minute).Format(time.RFC3339),
						"headSha":    "deadbeef1234",
					},
				}, nil
			case strings.Contains(joined, "run view"):
				return map[string]any{
					"jobs": []any{
						map[string]any{"name": "verify-release", "status": "completed", "conclusion": "success", "runnerName": "ubuntu-24"},
					},
				}, nil
			default:
				return map[string]any{}, nil
			}
		}

		ghRel := map[string]any{
			"status":          "present",
			"tagName":         "v0.63.0",
			"targetCommitish": "deadbeef1234",
			"isDraft":         false,
			"isPrerelease":    false,
			"assets":          assets,
		}
		pub := releaseStatusPublication(t.TempDir(), "v0.63.0", ghRel, false)
		if pub.State != releasestatus.PublicationVerifiedLatest || !pub.ShouldNotifyOK || pub.PresentAssets != 11 || pub.RunID != 7701 {
			t.Fatalf("unexpected publication state: %+v", pub)
		}

		rendered := renderReleaseStatus(map[string]any{
			"rolling":     map[string]any{"decision": map[string]any{"decision": "hold", "reason": "ok"}, "last_tag": "v0.63.0"},
			"publication": pub,
		})
		for _, want := range []string{"VERIFIED_LATEST", "run=7701", "attempt=1", "assets=11/11", "verify=PASS", "latest=latest"} {
			if !strings.Contains(rendered, want) {
				t.Fatalf("renderReleaseStatus missing %q in:\n%s", want, rendered)
			}
		}
	})
}
