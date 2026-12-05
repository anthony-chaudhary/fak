package vdso

import (
	"os"
	"path/filepath"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/abi"
)

func (v *VDSO) checkDiskFreshnessLocked(e *entry) bool {
	if e.filePath == "" || e.fileMtime == 0 {
		return true
	}
	if e.isDir {
		st, err := os.Stat(e.filePath)
		if err != nil || !st.IsDir() {
			return false
		}
		return st.ModTime().UnixNano() == e.fileMtime
	}
	st, err := os.Stat(e.filePath)
	if err != nil || st.IsDir() {
		return false
	}
	return st.ModTime().UnixNano() == e.fileMtime && (e.fileSize == 0 || st.Size() == e.fileSize)
}

func (v *VDSO) recordFileWitnessLocked(path, witness string) {
	if path == "" || witness == "" {
		return
	}
	if v.fileWitnesses == nil {
		v.fileWitnesses = make(map[string]map[string]struct{})
	}
	if v.fileWitnesses[path] == nil {
		v.fileWitnesses[path] = make(map[string]struct{})
	}
	v.fileWitnesses[path][witness] = struct{}{}
	if strings.HasPrefix(witness, "dir:") {
		dir := filepath.ToSlash(filepath.Dir(path))
		if dir != "" {
			if v.fileWitnesses[dir] == nil {
				v.fileWitnesses[dir] = make(map[string]struct{})
			}
			v.fileWitnesses[dir][witness] = struct{}{}
		}
		if dir != "." && !filepath.IsAbs(path) {
			if v.fileWitnesses["."] == nil {
				v.fileWitnesses["."] = make(map[string]struct{})
			}
			v.fileWitnesses["."][witness] = struct{}{}
		}
	}
}

func deleteFileWitnessKey(m map[string]map[string]struct{}, key, witness string) {
	if inner := m[key]; inner != nil {
		delete(inner, witness)
		if len(inner) == 0 {
			delete(m, key)
		}
	}
}

func (v *VDSO) untrackFileWitnessLocked(path, witness string) {
	if path == "" || witness == "" || v.fileWitnesses == nil {
		return
	}
	var stillPath, stillDir, stillDot bool
	isDirWitness := strings.HasPrefix(witness, "dir:")
	dir := filepath.ToSlash(filepath.Dir(path))
	checkDot := isDirWitness && dir != "." && !filepath.IsAbs(path)
	if v.lru != nil {
		for el := v.lru.Front(); el != nil; el = el.Next() {
			e := el.Value.(*entry)
			if e.witness != witness {
				continue
			}
			if e.filePath == path {
				stillPath = true
				if !isDirWitness {
					break
				}
			}
			if isDirWitness && e.filePath != "" {
				eDir := filepath.ToSlash(filepath.Dir(e.filePath))
				if eDir == dir {
					stillDir = true
				}
				if checkDot && eDir != "." && !filepath.IsAbs(e.filePath) {
					stillDot = true
				}
			}
		}
	}
	if !stillPath {
		deleteFileWitnessKey(v.fileWitnesses, path, witness)
	}
	if isDirWitness {
		if dir != "" && !stillDir {
			deleteFileWitnessKey(v.fileWitnesses, dir, witness)
		}
		if checkDot && !stillDot {
			deleteFileWitnessKey(v.fileWitnesses, ".", witness)
		}
	}
}

func (v *VDSO) collectPathWitnessesLocked(path string) []string {
	if path == "" || v.fileWitnesses == nil {
		return nil
	}
	var witnesses []string
	seen := make(map[string]bool)
	for w := range v.fileWitnesses[path] {
		if !seen[w] {
			seen[w] = true
			witnesses = append(witnesses, w)
		}
	}
	for _, dir := range []string{filepath.ToSlash(filepath.Dir(path)), "."} {
		for w := range v.fileWitnesses[dir] {
			if strings.HasPrefix(w, "dir:") && !seen[w] {
				seen[w] = true
				witnesses = append(witnesses, w)
			}
		}
	}
	return witnesses
}

func (v *VDSO) revokeOnWrite(c *abi.ToolCall, wargs []byte) int {
	var witnesses []string
	path := ExtractToolPath(wargs)
	v.mu.Lock()
	if path != "" && v.fileWitnesses != nil {
		witnesses = v.collectPathWitnessesLocked(path)
	} else if path == "" && v.fileWitnesses != nil {
		seen := make(map[string]bool)
		for _, set := range v.fileWitnesses {
			for w := range set {
				if !seen[w] {
					seen[w] = true
					witnesses = append(witnesses, w)
				}
			}
		}
	}
	if c != nil && c.Meta != nil {
		if w := c.Meta["witness"]; w != "" {
			witnesses = append(witnesses, w)
		}
	}
	v.mu.Unlock()

	evicted := 0
	for _, w := range witnesses {
		evicted += v.Revoke(w)
	}
	return evicted
}

func (v *VDSO) RevokePath(path string) (evicted int) {
	if v.searchCache != nil {
		evicted += v.searchCache.InvalidatePath(path)
	}
	canon := fileCanonPath(path)
	if canon == "" {
		canon = path
	}
	v.mu.Lock()
	witnesses := v.collectPathWitnessesLocked(canon)
	v.mu.Unlock()
	for _, w := range witnesses {
		evicted += v.Revoke(w)
	}
	return evicted
}

func (v *VDSO) InvalidatePath(path string) int {
	evicted := v.RevokePath(path)

	v.mu.Lock()
	args := []byte(`{"path":"` + path + `"}`)
	tags := v.fileWriteTags(args)
	v.mu.Unlock()
	if len(tags) > 0 {
		v.bumpAndPublish(&abi.ToolCall{Tool: "InvalidatePath"}, tags)
	}
	return evicted
}
