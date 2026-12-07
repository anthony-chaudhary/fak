// Package committedbuildwitness shares successful immutable-HEAD build evidence
// between repository gates and dispatch preflight.
package committedbuildwitness

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"

	"github.com/anthony-chaudhary/fak/internal/windowgate"
)

const (
	schema          = "fak-committed-build-success/1"
	TTL             = 24 * time.Hour
	maxWitnessFiles = 64
)

type receipt struct {
	Schema      string    `json:"schema"`
	Head        string    `json:"head"`
	Producer    string    `json:"producer"`
	CompletedAt time.Time `json:"completed_at"`
}

// Record persists a successful committed-tree build witness for head. Failures
// are best-effort: an unwritable cache makes the next consumer rebuild.
func Record(root, head, producer string, now time.Time) {
	path := witnessPath(root, head)
	if path == "" || strings.TrimSpace(producer) == "" {
		return
	}
	if os.MkdirAll(filepath.Dir(path), 0o755) != nil {
		return
	}
	body, err := json.Marshal(receipt{Schema: schema, Head: head, Producer: producer, CompletedAt: now.UTC()})
	if err != nil {
		return
	}
	tmp := fmt.Sprintf("%s.%d.tmp", path, os.Getpid())
	if os.WriteFile(tmp, body, 0o644) == nil {
		if os.Rename(tmp, path) == nil {
			ts := now.UTC()
			_ = os.Chtimes(path, ts, ts)
			pruneCommittedBuildWitnesses(filepath.Dir(path), ts, TTL, maxWitnessFiles)
		}
	}
	_ = os.Remove(tmp)
}

func pruneCommittedBuildWitnesses(dir string, now time.Time, ttl time.Duration, maxFiles int) int {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return 0
	}
	type witnessFile struct {
		name    string
		path    string
		modTime time.Time
	}
	var survivors []witnessFile
	removed := 0
	for _, entry := range entries {
		if entry.IsDir() || !strings.HasSuffix(entry.Name(), ".json") {
			continue
		}
		info, err := entry.Info()
		if err != nil {
			continue
		}
		fullPath := filepath.Join(dir, entry.Name())
		if ttl > 0 && now.Sub(info.ModTime()) > ttl {
			if os.Remove(fullPath) == nil {
				removed++
			}
			continue
		}
		survivors = append(survivors, witnessFile{name: entry.Name(), path: fullPath, modTime: info.ModTime()})
	}
	if maxFiles > 0 && len(survivors) > maxFiles {
		sort.Slice(survivors, func(i, j int) bool {
			if !survivors[i].modTime.Equal(survivors[j].modTime) {
				return survivors[i].modTime.After(survivors[j].modTime)
			}
			return survivors[i].name > survivors[j].name
		})
		for _, f := range survivors[maxFiles:] {
			if os.Remove(f.path) == nil {
				removed++
			}
		}
	}
	return removed
}

// Fresh reports whether a successful committed-tree gate witnessed this exact
// immutable HEAD recently enough to reuse.
func Fresh(root, head string, now time.Time) bool {
	path := witnessPath(root, head)
	if path == "" {
		return false
	}
	body, err := os.ReadFile(path)
	if err != nil {
		return false
	}
	var got receipt
	if json.Unmarshal(body, &got) != nil || got.Schema != schema || got.Head != head || strings.TrimSpace(got.Producer) == "" {
		return false
	}
	age := now.Sub(got.CompletedAt)
	return age >= 0 && age <= TTL
}

func witnessPath(root, head string) string {
	head = strings.TrimSpace(head)
	if root == "" || head == "" || strings.ContainsAny(head, `/\\`) {
		return ""
	}
	cmd := windowgate.Command("git", "-C", root, "rev-parse", "--git-common-dir")
	windowgate.ConfigureBackgroundCommand(cmd)
	out, err := cmd.Output()
	if err != nil {
		return ""
	}
	common := strings.TrimSpace(string(out))
	if common == "" {
		return ""
	}
	if !filepath.IsAbs(common) {
		common = filepath.Join(root, common)
	}
	return filepath.Join(filepath.Clean(common), "fak-committed-build-success", head+".json")
}
