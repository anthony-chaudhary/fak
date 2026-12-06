package sessionjournal

import (
	"bufio"
	"bytes"
	"encoding/json"
	"io"
	"os"
	"sort"
	"strings"
)

const incrementalPrefixBytes = 64

type IncrementalStats struct {
	FullReads  int
	DeltaReads int
	CacheHits  int
	BytesRead  int64
}

type IncrementalFolder struct {
	path     string
	offset   int64
	size     int64
	modUnix  int64
	prefix   []byte
	byID     map[string]*Session
	order    []string
	cached   []Session
	hasState bool
	stats    IncrementalStats
}

func NewIncrementalFolder(path string) *IncrementalFolder {
	return &IncrementalFolder{path: path}
}

func (f *IncrementalFolder) Stats() IncrementalStats {
	return f.stats
}

func (f *IncrementalFolder) Load() ([]Session, error) {
	info, err := os.Stat(f.path)
	if err != nil {
		if os.IsNotExist(err) {
			f.reset()
			f.hasState = true
			return nil, nil
		}
		return nil, err
	}
	size := info.Size()
	modUnix := info.ModTime().UnixNano()
	if f.hasState && size == f.size && modUnix == f.modUnix {
		f.stats.CacheHits++
		return f.cached, nil
	}
	if f.hasState && f.byID != nil && size >= f.offset && f.offset > 0 {
		if ok, err := f.loadDelta(size, modUnix); err == nil && ok {
			return f.cached, nil
		}
	}
	if err := f.loadFull(size, modUnix); err != nil {
		return nil, err
	}
	return f.cached, nil
}

func (f *IncrementalFolder) reset() {
	f.offset = 0
	f.size = 0
	f.modUnix = 0
	f.prefix = nil
	f.byID = nil
	f.order = nil
	f.cached = nil
}

func (f *IncrementalFolder) loadDelta(size, modUnix int64) (bool, error) {
	file, err := os.Open(f.path)
	if err != nil {
		return false, err
	}
	defer file.Close()

	if len(f.prefix) > 0 {
		head := make([]byte, len(f.prefix))
		n, err := io.ReadFull(file, head)
		if err != nil || n != len(f.prefix) || !bytes.Equal(head, f.prefix) {
			return false, nil
		}
	}

	if size == f.offset {
		f.size = size
		f.modUnix = modUnix
		f.stats.CacheHits++
		return true, nil
	}

	if _, err := file.Seek(f.offset, io.SeekStart); err != nil {
		return false, err
	}
	delta, err := io.ReadAll(file)
	if err != nil {
		return false, err
	}
	f.stats.DeltaReads++
	f.stats.BytesRead += int64(len(delta))

	lastNL := bytes.LastIndexByte(delta, '\n')
	if lastNL >= 0 {
		complete := delta[:lastNL+1]
		events := ParseEvents(string(complete))
		f.applyEvents(events)
		f.offset += int64(lastNL + 1)
		f.rebuildCached()
	}
	f.size = size
	f.modUnix = modUnix
	return true, nil
}

func (f *IncrementalFolder) loadFull(size, modUnix int64) error {
	file, err := os.Open(f.path)
	if err != nil {
		return err
	}
	defer file.Close()

	f.reset()
	f.byID = map[string]*Session{}

	var prefixBuf [incrementalPrefixBytes]byte
	prefixLen := 0
	var events []Event
	var consumed int64
	var pos int64

	r := bufio.NewReaderSize(file, 256*1024)
	for {
		line, readErr := r.ReadBytes('\n')
		if len(line) > 0 {
			f.stats.BytesRead += int64(len(line))
			if prefixLen < incrementalPrefixBytes {
				take := min(incrementalPrefixBytes-prefixLen, len(line))
				copy(prefixBuf[prefixLen:], line[:take])
				prefixLen += take
			}
			hasNL := line[len(line)-1] == '\n'
			pos += int64(len(line))
			if hasNL {
				consumed = pos
			}
			trimmed := bytes.TrimSpace(line)
			if len(trimmed) > 0 {
				var ev Event
				if json.Unmarshal(trimmed, &ev) == nil && ev.Schema == Schema && strings.TrimSpace(ev.ID) != "" {
					events = append(events, ev)
				}
			}
		}
		if readErr != nil {
			if readErr == io.EOF {
				break
			}
			return readErr
		}
	}

	f.stats.FullReads++
	f.prefix = append([]byte(nil), prefixBuf[:prefixLen]...)
	f.offset = consumed
	f.size = size
	f.modUnix = modUnix
	f.hasState = true
	f.applyEvents(events)
	f.rebuildCached()
	return nil
}

func (f *IncrementalFolder) applyEvents(events []Event) {
	if len(events) == 0 {
		return
	}
	sorted := append([]Event(nil), events...)
	sort.SliceStable(sorted, func(i, j int) bool { return eventTime(sorted[i]).Before(eventTime(sorted[j])) })

	for _, ev := range sorted {
		if ev.Kind == KindRefuse {
			continue
		}
		t := eventTime(ev)
		s, ok := f.byID[ev.ID]
		if !ok {
			s = &Session{ID: ev.ID}
			f.byID[ev.ID] = s
			f.order = append(f.order, ev.ID)
		}
		switch ev.Kind {
		case KindOpen:
			s.StartedAt = t
			s.Closed = false
			s.CloseReason = ""
			applyProvenance(s, ev)
		case KindBeat:
			applyProvenance(s, ev)
		case KindClose:
			applyProvenance(s, ev)
			s.Closed = true
			s.CloseReason = ev.Reason
		}
		if t.After(s.LastSeen) {
			s.LastSeen = t
		}
	}
}

func (f *IncrementalFolder) rebuildCached() {
	out := make([]Session, 0, len(f.order))
	for _, id := range f.order {
		out = append(out, *f.byID[id])
	}
	sort.SliceStable(out, func(i, j int) bool { return out[i].StartedAt.After(out[j].StartedAt) })
	f.cached = out
}
