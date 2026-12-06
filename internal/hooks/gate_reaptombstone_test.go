package hooks

import (
	"strings"
	"testing"
)

func buildReapTombstoneDiff(deleted, index []string, files map[string]string) *StagedDiff {
	cache := make(map[string]fileEntry, len(files))
	for k, v := range files {
		cache[normalizeSlashPath(k)] = fileEntry{data: []byte(v), exists: true}
	}
	return &StagedDiff{
		DeletedPaths: deleted,
		IndexPaths:   index,
		fileCache:    cache,
	}
}

func TestCheckReapTombstone(t *testing.T) {
	tests := []struct {
		name       string
		deleted    []string
		index      []string
		files      map[string]string
		wantCount  int
		wantSubstr []string
	}{
		{
			name:      "no_deletions_passes_and_records_candidates",
			deleted:   nil,
			index:     []string{"cmd/fak/main.go"},
			wantCount: 0,
		},
		{
			name:      "reaped_cmd_without_tombstone_warns",
			deleted:   []string{"cmd/fak-old/main.go", "cmd/fak-old/main_test.go"},
			index:     []string{"cmd/fak/main.go"},
			files:     map[string]string{},
			wantCount: 1,
			wantSubstr: []string{
				"cmd/fak-old/",
				"fak reap tombstone --target cmd/fak-old",
			},
		},
		{
			name:      "partial_package_delete_passes",
			deleted:   []string{"internal/foo/old.go"},
			index:     []string{"internal/foo/keep.go"},
			files:     map[string]string{},
			wantCount: 0,
		},
		{
			name:      "test_only_deletion_passes",
			deleted:   []string{"internal/foo/old_test.go"},
			index:     []string{"cmd/fak/main.go"},
			files:     map[string]string{},
			wantCount: 0,
		},
		{
			name:    "reaped_pkg_with_json_tombstone_passes",
			deleted: []string{"internal/deadpkg/dead.go"},
			index:   []string{"cmd/fak/main.go"},
			files: map[string]string{
				"docs/reap-tombstones.json": `{"schema":"fak.reap.tombstones/v1","entries":[{"id":"2026-12-05-internal-deadpkg","target":"internal/deadpkg","kind":"package","date":"2026-12-05","summary":"Old helper","reason":"0 importers","restore_cmd":"git checkout HEAD~1 -- internal/deadpkg"}]}`,
			},
			wantCount: 0,
		},
		{
			name:    "reaped_pkg_with_incomplete_json_tombstone_warns",
			deleted: []string{"internal/deadpkg/dead.go"},
			index:   []string{"cmd/fak/main.go"},
			files: map[string]string{
				"docs/reap-tombstones.json": `{"schema":"fak.reap.tombstones/v1","entries":[{"id":"1","target":"internal/deadpkg","summary":"","reason":"dead"}]}`,
			},
			wantCount:  1,
			wantSubstr: []string{"internal/deadpkg/"},
		},
		{
			name:    "reaped_pkg_with_markdown_fallback_passes",
			deleted: []string{"cmd/fak-old/main.go"},
			index:   []string{"cmd/fak/main.go"},
			files: map[string]string{
				"docs/REAP-TOMBSTONES.md": "# Reaped Surface Tombstone Ledger\n\n### `cmd/fak-old` (2026-12-05)\n",
			},
			wantCount: 0,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			d := buildReapTombstoneDiff(tc.deleted, tc.index, tc.files)
			got, err := CheckReapTombstone(d)
			if err != nil {
				t.Fatalf("CheckReapTombstone returned error: %v", err)
			}
			if _, _, ok := d.Candidates(reapTombstoneGate); !ok {
				t.Fatalf("expected NoteCandidates to be recorded for %s", reapTombstoneGate)
			}
			if len(got) != tc.wantCount {
				t.Fatalf("got %d findings, want %d: %+v", len(got), tc.wantCount, got)
			}
			for _, sub := range tc.wantSubstr {
				matched := false
				for _, f := range got {
					if strings.Contains(f.File, sub) || strings.Contains(f.Detail, sub) {
						matched = true
						break
					}
				}
				if !matched {
					t.Fatalf("findings %+v missing expected substring %q", got, sub)
				}
			}
		})
	}
}

func TestCheckReapTombstoneNilDiff(t *testing.T) {
	got, err := CheckReapTombstone(nil)
	if err != nil || len(got) != 0 {
		t.Fatalf("CheckReapTombstone(nil) = (%v, %v), want (nil, nil)", got, err)
	}
}
