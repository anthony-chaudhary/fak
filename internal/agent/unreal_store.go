package agent

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
)

var ErrCorruptSessionLine = errors.New("agent: corrupt complete session JSONL line")

// UnrealSessionStore provides crash-safe, tail-recovering JSONL append and
// atomic file publication for session durability.
type UnrealSessionStore struct {
	path          string
	committedSize int64
}

// OpenUnrealSessionStore opens or creates a crash-safe JSONL store at path.
// Any incomplete trailing line (bytes after the final '\n') is truncated, while
// any complete-but-invalid JSON line fails closed with ErrCorruptSessionLine.
func OpenUnrealSessionStore(path string) (*UnrealSessionStore, [][]byte, error) {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return nil, nil, err
	}
	data, err := os.ReadFile(path)
	if err != nil {
		if !errors.Is(err, os.ErrNotExist) {
			return nil, nil, err
		}
		if err := publishFileAtomic(path, nil); err != nil {
			return nil, nil, err
		}
		return &UnrealSessionStore{path: path, committedSize: 0}, nil, nil
	}

	lastNL := bytes.LastIndexByte(data, '\n')
	var validData []byte
	if lastNL >= 0 {
		validData = data[:lastNL+1]
	}

	if int64(len(validData)) != int64(len(data)) {
		if err := os.Truncate(path, int64(len(validData))); err != nil {
			return nil, nil, err
		}
	}

	var lines [][]byte
	for _, raw := range bytes.Split(bytes.TrimSuffix(validData, []byte("\n")), []byte("\n")) {
		if len(raw) == 0 {
			continue
		}
		if !json.Valid(raw) {
			return nil, nil, fmt.Errorf("%w: %q", ErrCorruptSessionLine, string(raw))
		}
		cp := make([]byte, len(raw))
		copy(cp, raw)
		lines = append(lines, cp)
	}

	return &UnrealSessionStore{
		path:          path,
		committedSize: int64(len(validData)),
	}, lines, nil
}

// AppendLine truncates any uncommitted tail back to committedSize, writes one
// JSONL record terminated by '\n', fsyncs the file, and advances committedSize.
func (s *UnrealSessionStore) AppendLine(v any) error {
	payload, err := json.Marshal(v)
	if err != nil {
		return err
	}
	payload = append(payload, '\n')

	f, err := os.OpenFile(s.path, os.O_RDWR|os.O_CREATE, 0o600)
	if err != nil {
		return err
	}
	defer f.Close()

	if err := f.Truncate(s.committedSize); err != nil {
		return err
	}
	if _, err := f.Seek(s.committedSize, 0); err != nil {
		return err
	}
	if _, err := f.Write(payload); err != nil {
		return err
	}
	if err := f.Sync(); err != nil {
		return err
	}
	s.committedSize += int64(len(payload))
	return nil
}

func publishFileAtomic(path string, content []byte) error {
	dir := filepath.Dir(path)
	tmp, err := os.CreateTemp(dir, ".session-tmp-*")
	if err != nil {
		return err
	}
	tmpPath := tmp.Name()
	cleanup := true
	defer func() {
		if cleanup {
			_ = os.Remove(tmpPath)
		}
	}()

	if len(content) > 0 {
		if _, err := tmp.Write(content); err != nil {
			_ = tmp.Close()
			return err
		}
	}
	if err := tmp.Sync(); err != nil {
		_ = tmp.Close()
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	if err := os.Rename(tmpPath, path); err != nil {
		return err
	}
	cleanup = false
	return nil
}
