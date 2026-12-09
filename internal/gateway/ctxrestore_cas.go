package gateway

import (
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/ctxplan"
	"github.com/anthony-chaudhary/fak/internal/runtimestate"
)

const (
	ctxRestoreCASEnvDir = "FAK_CTXRESTORE_CAS_DIR"

	ctxRestoreCASDirRel = ".fak/ctxrestore/cas"

	maxCtxRestoreCASEntries = 64
)

func ctxRestoreCASDir() string {
	dir := strings.TrimSpace(os.Getenv(ctxRestoreCASEnvDir))
	switch strings.ToLower(dir) {
	case "off", "0", "none":
		return ""
	case "":
		resolved, err := runtimestate.Join(ctxRestoreCASDirRel)
		if err != nil {
			return ""
		}
		return resolved
	}
	return dir
}

func isRestoreDigest(id string) bool {
	if len(id) != 64 {
		return false
	}
	for i := 0; i < len(id); i++ {
		c := id[i]
		if (c < '0' || c > '9') && (c < 'a' || c > 'f') {
			return false
		}
	}
	return true
}

func persistRestoreCAS(id string, taskBytes []byte) {
	dir := ctxRestoreCASDir()
	if dir == "" || !isRestoreDigest(id) || len(taskBytes) == 0 {
		return
	}
	path := filepath.Join(dir, id)
	if _, err := os.Stat(path); err == nil {
		return // already durable: same digest ⇒ same bytes
	}
	if os.MkdirAll(dir, 0o755) != nil {
		return
	}
	tmp := path + ".tmp" + strconv.Itoa(os.Getpid())
	if os.WriteFile(tmp, taskBytes, 0o600) != nil {
		return
	}
	if os.Rename(tmp, path) != nil {
		_ = os.Remove(tmp)
		return
	}
	pruneRestoreCAS(dir)
}

func loadRestoreCAS(id string) ([]byte, bool) {
	dir := ctxRestoreCASDir()
	if dir == "" || !isRestoreDigest(id) {
		return nil, false
	}
	b, err := os.ReadFile(filepath.Join(dir, id))
	if err != nil || len(b) == 0 {
		return nil, false
	}
	if ctxplan.Digest(b) != id {
		return nil, false // digest mismatch: the entry does not prove itself, refuse it
	}
	return b, true
}

func purgeRestoreCAS(id string) {
	dir := ctxRestoreCASDir()
	if dir == "" || !isRestoreDigest(id) {
		return
	}
	_ = os.Remove(filepath.Join(dir, id))
}

func pruneRestoreCAS(dir string) {
	ents, err := os.ReadDir(dir)
	if err != nil {
		return
	}
	type casEnt struct {
		name string
		mod  int64
	}
	var cas []casEnt
	for _, e := range ents {
		if e.IsDir() || !isRestoreDigest(e.Name()) {
			continue
		}
		info, ierr := e.Info()
		if ierr != nil {
			continue
		}
		cas = append(cas, casEnt{name: e.Name(), mod: info.ModTime().UnixNano()})
	}
	if len(cas) <= maxCtxRestoreCASEntries {
		return
	}
	sort.Slice(cas, func(i, j int) bool { return cas[i].mod < cas[j].mod })
	for _, e := range cas[:len(cas)-maxCtxRestoreCASEntries] {
		_ = os.Remove(filepath.Join(dir, e.name))
	}
}
