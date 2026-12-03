package kvmmu

import (
	"errors"
	"testing"
)

func TestDescriptorSpanFailClosed(t *testing.T) {
	huge := int64(MaxDescriptorField)*PageTokens + 100
	cases := []struct {
		name          string
		row, leafRows int64
		wantErr       bool
		block, in     int32
	}{
		{"first", 0, 100, false, 0, 0},
		{"mid", 35, 100, false, 2, 3},
		{"last", 99, 100, false, 6, 3},
		{"past-share", 100, 100, true, 0, 0},
		{"negative", -1, 100, true, 0, 0},
		{"zero-share", 0, 0, true, 0, 0},
		{"overflow-blocks", huge - 1, huge, true, 0, 0},
	}
	for _, c := range cases {
		d, err := NewPagedDescriptor("leafA", c.row, c.leafRows)
		if c.wantErr {
			var se *SpanError
			if !errors.As(err, &se) || se.Leaf != "leafA" {
				t.Fatalf("%s: want leaf-attributed SpanError, got %v", c.name, err)
			}
			if d != (PagedDescriptor{}) {
				t.Fatalf("%s: refusal produced a descriptor %+v", c.name, d)
			}
			continue
		}
		if err != nil || d.Block != c.block || d.RowInBlock != c.in {
			t.Fatalf("%s: got %+v err=%v", c.name, d, err)
		}
	}
}
