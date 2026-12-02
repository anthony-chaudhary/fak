package compute

import (
	"bytes"
	"errors"
	"fmt"
	"testing"
)

// v41FakeRowBuf is a host byte store standing in for a device row-log buffer.
type v41FakeRowBuf struct{ data []byte }

func (*v41FakeRowBuf) Ready() bool { return true }

// v41FakeRowLog implements the V41RowLogBackend contract over byte slices. It
// reuses the production validators, so the test pins the refusal rules the CUDA
// and Vulkan implementations must share.
type v41FakeRowLog struct{ enabled bool }

var _ V41RowLogBackend = (*v41FakeRowLog)(nil)

func (f *v41FakeRowLog) V41RowLogAvailable() bool { return f != nil && f.enabled }

func v41FakeTensor(rows, width int, buf Buffer) Tensor {
	return Tensor{Dtype: F32, Layout: RowMajor, Shape: []int{rows, width}, buf: buf}
}

func (f *v41FakeRowLog) V41RowLogAlloc(rows, width int) (Tensor, error) {
	if err := ValidateV41RowLogAlloc(rows, width); err != nil {
		return Tensor{}, err
	}
	return v41FakeTensor(rows, width, &v41FakeRowBuf{data: make([]byte, rows*width*4)}), nil
}

func (f *v41FakeRowLog) V41RowLogCopy(dst Tensor, dstRow int, src Tensor, srcRow, rows int) error {
	rowBytes, err := ValidateV41RowLogCopy(dst, dstRow, src, srcRow, rows)
	if err != nil {
		return err
	}
	d, dOK := dst.buf.(*v41FakeRowBuf)
	s, sOK := src.buf.(*v41FakeRowBuf)
	if !dOK || !sOK {
		return fmt.Errorf("%w: fake operands", ErrV41RowLogGeometry)
	}
	copy(d.data[dstRow*rowBytes:(dstRow+rows)*rowBytes], s.data[srcRow*rowBytes:(srcRow+rows)*rowBytes])
	return nil
}

func (f *v41FakeRowLog) V41RowLogGather(spans []V41RowSpan, width int) (Tensor, error) {
	total, err := ValidateV41RowLogGather(spans, width)
	if err != nil {
		return Tensor{}, err
	}
	rowBytes := width * 4
	out := &v41FakeRowBuf{data: make([]byte, total*rowBytes)}
	at := 0
	for i, span := range spans {
		s, ok := span.Src.buf.(*v41FakeRowBuf)
		if !ok {
			return Tensor{}, fmt.Errorf("%w: fake span %d", ErrV41RowLogGeometry, i)
		}
		copy(out.data[at*rowBytes:(at+span.Rows)*rowBytes], s.data[span.Row*rowBytes:(span.Row+span.Rows)*rowBytes])
		at += span.Rows
	}
	return v41FakeTensor(total, width, out), nil
}

func TestV41RowLogValidateCopyRefusals(t *testing.T) {
	a := v41FakeTensor(4, 2, &v41FakeRowBuf{data: make([]byte, 32)})
	b := v41FakeTensor(4, 2, &v41FakeRowBuf{data: make([]byte, 32)})
	narrow := v41FakeTensor(4, 3, &v41FakeRowBuf{data: make([]byte, 48)})
	cases := map[string]func() error{
		"zero rows":        func() error { _, err := ValidateV41RowLogCopy(a, 0, b, 0, 0); return err },
		"dst past end":     func() error { _, err := ValidateV41RowLogCopy(a, 3, b, 0, 2); return err },
		"src past end":     func() error { _, err := ValidateV41RowLogCopy(a, 0, b, 3, 2); return err },
		"width mismatch":   func() error { _, err := ValidateV41RowLogCopy(a, 0, narrow, 0, 1); return err },
		"negative row":     func() error { _, err := ValidateV41RowLogCopy(a, -1, b, 0, 1); return err },
		"overlapping self": func() error { _, err := ValidateV41RowLogCopy(a, 1, a, 0, 2); return err },
	}
	for name, run := range cases {
		if err := run(); !errors.Is(err, ErrV41RowLogGeometry) {
			t.Fatalf("%s: want ErrV41RowLogGeometry, got %v", name, err)
		}
	}
	if rb, err := ValidateV41RowLogCopy(a, 0, b, 1, 3); err != nil || rb != 8 {
		t.Fatalf("valid copy: rowBytes=%d err=%v", rb, err)
	}
}

func TestV41RowLogValidateGatherRefusals(t *testing.T) {
	src := v41FakeTensor(5, 2, &v41FakeRowBuf{data: make([]byte, 40)})
	if _, err := ValidateV41RowLogGather(nil, 2); !errors.Is(err, ErrV41RowLogGeometry) {
		t.Fatalf("zero spans: %v", err)
	}
	if _, err := ValidateV41RowLogGather([]V41RowSpan{{Src: src, Row: 4, Rows: 2}}, 2); !errors.Is(err, ErrV41RowLogGeometry) {
		t.Fatalf("span past end: %v", err)
	}
	if _, err := ValidateV41RowLogGather([]V41RowSpan{{Src: src, Row: 0, Rows: 0}}, 2); !errors.Is(err, ErrV41RowLogGeometry) {
		t.Fatalf("zero-row span: %v", err)
	}
	total, err := ValidateV41RowLogGather([]V41RowSpan{{Src: src, Row: 1, Rows: 2}, {Src: src, Row: 1, Rows: 2}}, 2)
	if err != nil || total != 4 {
		t.Fatalf("repetitions must count: total=%d err=%v", total, err)
	}
}

func TestV41RowLogFakeByteExactRoundTrip(t *testing.T) {
	f := &v41FakeRowLog{enabled: true}
	src, err := f.V41RowLogAlloc(6, 3)
	if err != nil {
		t.Fatal(err)
	}
	want := src.buf.(*v41FakeRowBuf).data
	for i := range want {
		want[i] = byte(i*7 + 3)
	}
	dst, err := f.V41RowLogAlloc(4, 3)
	if err != nil {
		t.Fatal(err)
	}
	if err := f.V41RowLogCopy(dst, 1, src, 2, 3); err != nil {
		t.Fatal(err)
	}
	rb := 12
	if !bytes.Equal(dst.buf.(*v41FakeRowBuf).data[rb:4*rb], want[2*rb:5*rb]) {
		t.Fatal("copy is not byte-exact")
	}
	panel, err := f.V41RowLogGather([]V41RowSpan{{Src: src, Row: 5, Rows: 1}, {Src: src, Row: 0, Rows: 2}}, 3)
	if err != nil {
		t.Fatal(err)
	}
	wantPanel := append(append([]byte(nil), want[5*rb:6*rb]...), want[:2*rb]...)
	if !bytes.Equal(panel.buf.(*v41FakeRowBuf).data, wantPanel) {
		t.Fatal("gather is not span-ordered and byte-exact")
	}
}

func TestV41RowLogAvailableFakeGate(t *testing.T) {
	var off *v41FakeRowLog
	if off.V41RowLogAvailable() || (&v41FakeRowLog{}).V41RowLogAvailable() {
		t.Fatal("disabled fake must report unavailable so callers use host upload")
	}
	if !(&v41FakeRowLog{enabled: true}).V41RowLogAvailable() {
		t.Fatal("enabled fake must report available")
	}
}
