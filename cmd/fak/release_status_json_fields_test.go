package main

import (
	"strings"
	"testing"
)

// ghReleaseViewAllowedJSONFields is the set of --json fields `gh release view`
// accepts. gh rejects any other field, which turned github_release into
// status=unknown when isLatest was requested.
var ghReleaseViewAllowedJSONFields = map[string]bool{
	"apiUrl": true, "assets": true, "author": true, "body": true, "createdAt": true,
	"databaseId": true, "id": true, "isDraft": true, "isImmutable": true,
	"isPrerelease": true, "name": true, "publishedAt": true, "tagName": true,
	"tarballUrl": true, "targetCommitish": true, "uploadUrl": true, "url": true,
	"zipballUrl": true,
}

func TestReleaseStatusReleaseViewJSONFieldsAreGHAllowed(t *testing.T) {
	fields := strings.Split(releaseStatusReleaseViewJSONFields, ",")
	if len(fields) == 0 {
		t.Fatal("releaseStatusReleaseViewJSONFields is empty")
	}
	for _, f := range fields {
		if !ghReleaseViewAllowedJSONFields[f] {
			t.Errorf("gh release view --json requests %q, which gh does not allow", f)
		}
	}
	for _, f := range fields {
		if f == "isLatest" {
			t.Errorf("isLatest must not be requested from gh release view; resolve latest via releaseStatusLatestTag")
		}
	}
}
