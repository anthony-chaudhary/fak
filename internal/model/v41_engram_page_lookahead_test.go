package model

import (
	"bytes"
	"errors"
	"io"
	"reflect"
	"testing"
)

type engramPageProbe struct {
	*bytes.Reader
	rows     []int
	hints    [][2]int64
	encoding string
}

func (p *engramPageProbe) V41EngramEncodedRows(start, count int) (io.ReaderAt, int64, int64, string, error) {
	p.rows = append(p.rows, start)
	return p, int64(start) * 144, int64(count) * 144, p.encoding, nil
}

func (p *engramPageProbe) ReadAheadRange(off, size int64) error {
	p.hints = append(p.hints, [2]int64{off, size})
	return errors.New("advisory unavailable")
}

func (p *engramPageProbe) V41EngramLookAheadReadPolicy(width int) (int, bool) {
	return 144, width == V41EngramF32RowBytes
}

// fak-test:runtime fast est=50ms lane=default
func TestV41EngramPageLookAhead(t *testing.T) {
	data := make([]byte, 80*144)
	for i := range data {
		data[i] = byte(i * 13)
	}
	p := &engramPageProbe{Reader: bytes.NewReader(data), encoding: V41EngramEncodingIQ4NL}
	s := &v41EngramQ2KRowSource{enc: p, encoding: p.encoding, base: 7, rows: 20, rowBytes: 144}
	second := *s
	second.base = 49
	e := v41StepEngram{stage: &v41EngramStage{columns: 2, caches: []*V41EngramRowCache{{src: s}, {src: &second}}}, rows: []uint32{2, 0, 1, 21}}
	t.Setenv("FAK_V41_ENGRAM_PAGE_LOOKAHEAD", "")
	e.adviseEncodedPages()
	if len(p.rows) != 0 {
		t.Fatal("disabled route requested encoded extents")
	}
	t.Setenv("FAK_V41_ENGRAM_PAGE_LOOKAHEAD", "1")
	e.adviseEncodedPages()
	if !reflect.DeepEqual(p.rows, []int{9, 7, 50}) || !reflect.DeepEqual(p.hints, [][2]int64{{9 * 144, 144}, {7 * 144, 144}, {50 * 144, 144}}) {
		t.Fatalf("wrong encoded layer views or out-of-bounds hint: %v %v", p.rows, p.hints)
	}
	got := make([]byte, 144)
	if n, err := s.ReadRows(2, 1, got); n != 144 || err != nil || !bytes.Equal(got, data[9*144:10*144]) {
		t.Fatalf("rejected hint changed demand: n=%d err=%v", n, err)
	}
	if _, ok := s.V41EngramLookAheadReadPolicy(144); !ok {
		t.Fatal("authenticated IQ4_NL producer declined")
	}
	p.encoding = V41EngramEncodingQ4K
	p.hints = nil
	e.adviseEncodedPages()
	if len(p.hints) != 0 {
		t.Fatal("changed source encoding issued page hints")
	}
	s.encoding = p.encoding
	if _, ok := s.V41EngramLookAheadReadPolicy(144); ok {
		t.Fatal("Q4_K cannot borrow the IQ4_NL geometry")
	}
}
