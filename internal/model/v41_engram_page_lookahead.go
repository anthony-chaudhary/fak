package model

import (
	"io"
	"math"
	"os"
)

// All Engram addresses depend only on tokens. Issue their page hints as soon
// as the current token's hashes exist, before any layer needs its first row.
// The normal verified gather still reads, validates and publishes every row.
func (e v41StepEngram) adviseEncodedPages() {
	if e.stage == nil || os.Getenv("FAK_V41_ENGRAM_PAGE_LOOKAHEAD") != "1" ||
		len(e.rows) == 0 || len(e.rows) > v41EngramLookAheadMaxRows {
		return
	}
	cols := e.stage.columns
	if cols < 1 || len(e.rows)%cols != 0 || len(e.rows)/cols != len(e.stage.caches) {
		return
	}
	for i, cache := range e.stage.caches {
		if cache == nil {
			continue
		}
		if source, ok := cache.src.(*v41EngramQ2KRowSource); ok {
			source.adviseRows(e.rows[i*cols : (i+1)*cols])
		}
	}
}

func (s *v41EngramQ2KRowSource) readAheadEncoding() bool {
	return s != nil && s.enc != nil && ((s.encoding == V41EngramEncodingIQ4NL && s.rowBytes == v41EngramIQ4NLEncodedRowBytes) ||
		(s.encoding == V41EngramEncodingQ2K && s.rowBytes == v41EngramQ2KEncodedRowBytes))
}

func (s *v41EngramQ2KRowSource) adviseRows(ids []uint32) {
	if s == nil || s.rows <= 0 || s.base < 0 || s.base > math.MaxInt-s.rows {
		return
	}
	// External readers can define their own extent resolution. Query ahead
	// only when the original serving producer admits speculative reads.
	if _, eligible := s.V41EngramLookAheadReadPolicy(s.rowBytes); !eligible {
		return
	}
	for _, id := range ids {
		if uint64(id) >= uint64(s.rows) {
			continue
		}
		reader, offset, size, encoding, err := s.enc.V41EngramEncodedRows(s.base+int(id), 1)
		if err != nil || encoding != s.encoding || size != int64(s.rowBytes) || offset < 0 || offset > math.MaxInt64-size {
			continue
		}
		adviseEngramPage(reader, offset, size)
	}
}

func adviseEngramPage(reader io.ReaderAt, offset, size int64) {
	switch r := reader.(type) {
	case ggufReadAheadRange:
		_ = r.ReadAheadRange(offset, size)
	case *os.File:
		adviseEngramFile(r, offset, size)
	}
}
