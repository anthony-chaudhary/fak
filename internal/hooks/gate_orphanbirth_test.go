package hooks

import (
	"strings"
	"testing"
	"time"
)

func buildOrphanBirthDiff(added, staged, index []string, files map[string]string) *StagedDiff {
	cache := make(map[string]fileEntry, len(files))
	for k, v := range files {
		cache[normalizeSlashPath(k)] = fileEntry{data: []byte(v), exists: true}
	}
	return &StagedDiff{
		AddedPaths:  added,
		StagedPaths: staged,
		IndexPaths:  index,
		fileCache:   cache,
	}
}

func TestGateOrphanBirth(t *testing.T) {
	now := time.Date(2026, 12, 4, 12, 0, 0, 0, time.UTC)

	tests := []struct {
		name       string
		added      []string
		staged     []string
		index      []string
		files      map[string]string
		wantCount  int
		wantSubstr []string
	}{
		{
			name:  "stranded_new_internal_pkg_fails",
			added: []string{"internal/orphanpkg/orphan.go"},
			files: map[string]string{
				"internal/orphanpkg/orphan.go": "package orphanpkg\n\nfunc Hello() {}\n",
			},
			wantCount:  1,
			wantSubstr: []string{"internal/orphanpkg/", "no non-test importer"},
		},
		{
			name:  "new_internal_pkg_with_test_only_importer_still_fails",
			added: []string{"internal/orphanpkg/orphan.go", "internal/other/other_test.go"},
			staged: []string{
				"internal/orphanpkg/orphan.go",
				"internal/other/other_test.go",
			},
			index: []string{
				"internal/orphanpkg/orphan.go",
				"internal/other/other_test.go",
				"internal/other/other.go",
			},
			files: map[string]string{
				"internal/orphanpkg/orphan.go": "package orphanpkg\n",
				"internal/other/other_test.go": "package other\n\nimport _ \"github.com/anthony-chaudhary/fak/internal/orphanpkg\"\n",
				"internal/other/other.go":      "package other\n",
			},
			wantCount:  1,
			wantSubstr: []string{"internal/orphanpkg/"},
		},
		{
			name:   "new_internal_pkg_wired_from_cmd_passes",
			added:  []string{"internal/wiredpkg/wired.go"},
			staged: []string{"internal/wiredpkg/wired.go", "cmd/fak/main.go"},
			files: map[string]string{
				"internal/wiredpkg/wired.go": "package wiredpkg\n",
				"cmd/fak/main.go":            "package main\n\nimport _ \"github.com/anthony-chaudhary/fak/internal/wiredpkg\"\n",
			},
			wantCount: 0,
		},
		{
			name:   "new_internal_pkg_wired_from_other_internal_passes",
			added:  []string{"internal/wiredpkg/wired.go"},
			staged: []string{"internal/wiredpkg/wired.go", "internal/caller/caller.go"},
			index:  []string{"internal/wiredpkg/wired.go", "internal/caller/caller.go"},
			files: map[string]string{
				"internal/wiredpkg/wired.go": "package wiredpkg\n",
				"internal/caller/caller.go":  "package caller\n\nimport _ \"github.com/anthony-chaudhary/fak/internal/wiredpkg\"\n",
			},
			wantCount: 0,
		},
		{
			name:  "existing_internal_pkg_new_file_passes",
			added: []string{"internal/existingpkg/extra.go"},
			index: []string{"internal/existingpkg/existing.go", "internal/existingpkg/extra.go"},
			files: map[string]string{
				"internal/existingpkg/extra.go": "package existingpkg\n",
			},
			wantCount: 0,
		},
		{
			name:  "new_internal_pkg_with_valid_wiring_ticket_30d_passes",
			added: []string{"internal/ticketpkg/ticket.go"},
			files: map[string]string{
				"internal/ticketpkg/ticket.go": "// fak:wiring-ticket #9001 expires=2027-01-03\npackage ticketpkg\n",
			},
			wantCount: 0,
		},
		{
			name:  "new_internal_pkg_with_wiring_ticket_over_30d_fails",
			added: []string{"internal/ticketpkg/ticket.go"},
			files: map[string]string{
				"internal/ticketpkg/ticket.go": "// fak:wiring-ticket #9001 expires=2027-01-04\npackage ticketpkg\n",
			},
			wantCount:  1,
			wantSubstr: []string{"> 30d TTL"},
		},
		{
			name:  "new_internal_pkg_with_expired_wiring_ticket_fails",
			added: []string{"internal/ticketpkg/ticket.go"},
			files: map[string]string{
				"internal/ticketpkg/ticket.go": "// fak:wiring-ticket #9001 expires=2026-12-03\npackage ticketpkg\n",
			},
			wantCount:  1,
			wantSubstr: []string{"expired on 2026-12-03"},
		},
		{
			name:  "port_and_delete_without_deleting_python_fails",
			added: []string{"cmd/fak/myport.go"},
			index: []string{"cmd/fak/myport.go", "tools/my_scorecard.py"},
			files: map[string]string{
				"cmd/fak/myport.go": "// Go port of tools/my_scorecard.py\npackage main\n",
			},
			wantCount:  1,
			wantSubstr: []string{"tools/my_scorecard.py", "still present"},
		},
		{
			name:  "port_and_delete_when_python_deleted_passes",
			added: []string{"cmd/fak/myport.go"},
			index: []string{"cmd/fak/myport.go"},
			files: map[string]string{
				"cmd/fak/myport.go": "// Go port of tools/my_scorecard.py\npackage main\n",
			},
			wantCount: 0,
		},
		{
			name:  "port_and_delete_with_inline_sunset_passes",
			added: []string{"cmd/fak/myport.go"},
			index: []string{"cmd/fak/myport.go", "tools/my_scorecard.py"},
			files: map[string]string{
				"cmd/fak/myport.go": "// Go port of tools/my_scorecard.py\n// fak:sunset tools/my_scorecard.py\npackage main\n",
			},
			wantCount: 0,
		},
		{
			name:  "port_and_delete_with_sunset_doc_passes",
			added: []string{"cmd/fak/myport.go"},
			index: []string{"cmd/fak/myport.go", "tools/my_scorecard.py", "tools/SUNSET.md"},
			files: map[string]string{
				"cmd/fak/myport.go": "// Go port of tools/my_scorecard.py\npackage main\n",
				"tools/SUNSET.md":   "- tools/my_scorecard.py: sunset 2027-01-01\n",
			},
			wantCount: 0,
		},
		{
			name:       "tombstone_strix1_rejected",
			added:      []string{"docs/notes/strix1-bringup.md"},
			wantCount:  1,
			wantSubstr: []string{"retired tombstone", "strix1"},
		},
		{
			name:       "tombstone_owned_rtx5090_raider_rejected",
			added:      []string{"configs/owned-rtx5090-raider.json"},
			wantCount:  1,
			wantSubstr: []string{"retired tombstone", "owned-rtx5090-raider"},
		},
		{
			name:       "tombstone_boostrun_rejected",
			added:      []string{"docs/boostrun-plan.md"},
			wantCount:  1,
			wantSubstr: []string{"retired tombstone", "boostrun"},
		},
		{
			name:       "tombstone_qwen25_rejected",
			added:      []string{"models/qwen2.5-7b.yaml"},
			wantCount:  1,
			wantSubstr: []string{"retired tombstone", "qwen2.5"},
		},
		{
			name:      "tombstone_in_guard_allowlist_passes",
			added:     []string{"internal/hooks/gate_strix1_guard.go", "cmd/fak/qwen25_lint.go"},
			index:     []string{"internal/hooks/hooks.go"},
			wantCount: 0,
		},
		{
			name:  "tombstone_in_explicit_allowlist_file_passes",
			added: []string{"docs/archive/strix2-postmortem.md"},
			files: map[string]string{
				"tools/tombstone-allowlist.txt": "docs/archive/strix2-postmortem.md\n",
			},
			wantCount: 0,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			d := buildOrphanBirthDiff(tc.added, tc.staged, tc.index, tc.files)
			got, err := checkOrphanBirthAt(d, now)
			if err != nil {
				t.Fatalf("checkOrphanBirthAt error: %v", err)
			}
			if len(got) != tc.wantCount {
				t.Fatalf("got %d findings, want %d: %+v", len(got), tc.wantCount, got)
			}
			for _, sub := range tc.wantSubstr {
				matched := false
				for _, f := range got {
					if f.Gate != orphanBirthGate {
						t.Errorf("gate = %q, want %q", f.Gate, orphanBirthGate)
					}
					if strings.Contains(f.File, sub) || strings.Contains(f.Detail, sub) {
						matched = true
					}
				}
				if !matched {
					t.Errorf("expected substring %q in findings %+v", sub, got)
				}
			}
		})
	}
}

func TestCheckOrphanBirthNilDiff(t *testing.T) {
	got, err := CheckOrphanBirth(nil)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if len(got) != 0 {
		t.Fatalf("expected 0 findings, got %+v", got)
	}
}
