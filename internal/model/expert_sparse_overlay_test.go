package model

import (
	"bytes"
	"testing"
)

func overlayTestModel(t *testing.T, hidden, experts, topK int, presentExperts []int) (*Model, *ExpertCheckpointTier, int64) {
	t.Helper()
	m, tier, stride := expertCheckpointTestModel(t, hidden, experts, topK, 0)

	resident := expertPrefetchModel(t, hidden, experts, topK)
	overlay, err := NewExpertSparseOverlay("blk.0.ffn_gate_exps.weight", experts)
	if err != nil {
		t.Fatalf("NewExpertSparseOverlay: %v", err)
	}
	for _, e := range presentExperts {
		name := expertName(0, e, "gate_proj.weight")
		raw := resident.q4kw[name].raw
		if err := overlay.SetRow(e, name, raw); err != nil {
			t.Fatalf("SetRow(%d, %s): %v", e, name, err)
		}
	}
	if err := tier.SetExpertSparseOverlay(overlay); err != nil {
		t.Fatalf("SetExpertSparseOverlay: %v", err)
	}
	return m, tier, stride
}

func TestEngramSparseOverlayServesPresentRowsAndFallsThrough(t *testing.T) {
	const H, E, K = 256, 8, 4

	_, plain, stride := expertCheckpointTestModel(t, H, E, K, 0)
	wantPresent, err := plain.fault(expertName(0, 0, "gate_proj.weight"))
	if err != nil {
		t.Fatalf("baseline fault of the overlay-present expert: %v", err)
	}
	wantAbsent, err := plain.fault(expertName(0, 1, "gate_proj.weight"))
	if err != nil {
		t.Fatalf("baseline fault of the fall-through expert: %v", err)
	}

	m, tier, _ := overlayTestModel(t, H, E, K, []int{0})
	_ = m

	present, err := tier.fault(expertName(0, 0, "gate_proj.weight"))
	if err != nil {
		t.Fatalf("overlay fault of a bitmap-present expert: %v", err)
	}
	if !bytes.Equal(present.q4.raw, wantPresent.q4.raw) {
		t.Fatalf("the overlay-served rows differ from the dense-stride read; the rank was served " +
			"bytes the shared shard does not hold")
	}

	absent, err := tier.fault(expertName(0, 1, "gate_proj.weight"))
	if err != nil {
		t.Fatalf("fall-through fault of an expert outside the overlay: %v", err)
	}
	if !bytes.Equal(absent.q4.raw, wantAbsent.q4.raw) {
		t.Fatalf("an expert OUTSIDE the overlay did not fall through to the dense stride byte-for-byte")
	}

	st := tier.Stats()
	if st.OverlayTensors != 1 || st.OverlayPresent != 1 {
		t.Fatalf("overlay ledger = %d tensors / %d present rows, want 1 / 1", st.OverlayTensors, st.OverlayPresent)
	}
	if st.OverlayRows != 1 {
		t.Fatalf("OverlayRows=%d, want 1 (only the bitmap-present expert was overlay-served)", st.OverlayRows)
	}
	if st.OverlayBytesRead != stride {
		t.Fatalf("OverlayBytesRead=%d, want the %d-byte stride the overlay row moved", st.OverlayBytesRead, stride)
	}
	if st.BytesRead != stride {
		t.Fatalf("BytesRead=%d, want %d — exactly the one fall-through expert's stride", st.BytesRead, stride)
	}
	if st.Reads != 1 {
		t.Fatalf("Reads=%d, want 1 — the overlay-served expert must not issue a device read", st.Reads)
	}
}

func TestEngramSparseOverlayDefaultOffIsByteIdentical(t *testing.T) {
	const H, E, K = 256, 8, 4

	_, tier, stride := expertCheckpointTestModel(t, H, E, K, 0)
	names := []string{
		expertName(0, 0, "gate_proj.weight"),
		expertName(0, 3, "up_proj.weight"),
		expertName(0, 5, "down_proj.weight"),
	}
	for _, name := range names {
		if _, err := tier.fault(name); err != nil {
			t.Fatalf("fault %s on an overlay-free tier: %v", name, err)
		}
	}
	st := tier.Stats()
	if st.OverlayTensors != 0 || st.OverlayPresent != 0 || st.OverlayRows != 0 || st.OverlayBytesRead != 0 {
		t.Fatalf("an overlay-free tier reported overlay activity: %+v", st)
	}
	if st.Reads != len(names) || st.BytesRead != int64(len(names))*stride {
		t.Fatalf("dense ledger reads=%d bytes=%d, want %d reads / %d bytes — the historical path",
			st.Reads, st.BytesRead, len(names), int64(len(names))*stride)
	}
}

func TestEngramSparseOverlayBitmapRefusesMalformed(t *testing.T) {
	const H, E = 256, 4

	o, err := NewExpertSparseOverlay("blk.0.ffn_gate_exps.weight", E)
	if err != nil {
		t.Fatalf("NewExpertSparseOverlay: %v", err)
	}
	if err := o.SetRow(E, expertName(0, 0, "gate_proj.weight"), []byte{1, 2}); err == nil {
		t.Fatal("SetRow accepted a row index outside the bitmap")
	}
	if err := o.SetRow(0, "", []byte{1, 2}); err == nil {
		t.Fatal("SetRow accepted an unnamed row")
	}
	if err := o.SetRow(0, expertName(0, 0, "gate_proj.weight"), nil); err == nil {
		t.Fatal("SetRow accepted an empty row")
	}
	if o.PresentRows() != 0 {
		t.Fatalf("a malformed overlay marked %d rows present, want 0", o.PresentRows())
	}
	if _, err := NewExpertSparseOverlay("", E); err == nil {
		t.Fatal("NewExpertSparseOverlay accepted an empty fused-tensor name")
	}
	if _, err := NewExpertSparseOverlay("blk.0.ffn_gate_exps.weight", 0); err == nil {
		t.Fatal("NewExpertSparseOverlay accepted a zero row count")
	}

	_, tier, _ := expertCheckpointTestModel(t, H, E, 2, 0)
	bad, err := NewExpertSparseOverlay("blk.9.ffn_absent_exps.weight", E)
	if err != nil {
		t.Fatalf("NewExpertSparseOverlay: %v", err)
	}
	if err := tier.SetExpertSparseOverlay(bad); err == nil {
		t.Fatal("the tier registered an overlay banding a fused tensor no shard carries")
	}
}

func TestEngramSparseOverlayDiskBackedRowsAreNotResident(t *testing.T) {
	const H, E, K = 256, 8, 4

	_, plain, _ := expertCheckpointTestModel(t, H, E, K, 0)
	want, err := plain.fault(expertName(0, 0, "gate_proj.weight"))
	if err != nil {
		t.Fatalf("baseline fault: %v", err)
	}
	name := expertName(0, 0, "gate_proj.weight")

	resident := expertPrefetchModel(t, H, E, K)
	row := resident.q4kw[name].raw
	shard := append([]byte("PREAMBLE"), row...)
	off := int64(len("PREAMBLE"))

	_, tier, stride := expertCheckpointTestModel(t, H, E, K, 0)
	overlay, err := NewExpertSparseOverlay("blk.0.ffn_gate_exps.weight", E)
	if err != nil {
		t.Fatalf("NewExpertSparseOverlay: %v", err)
	}
	if err := overlay.SetRowBacked(0, name, bytes.NewReader(shard), off, int64(len(row))); err != nil {
		t.Fatalf("SetRowBacked: %v", err)
	}
	if err := tier.SetExpertSparseOverlay(overlay); err != nil {
		t.Fatalf("SetExpertSparseOverlay: %v", err)
	}

	if got := overlay.BackedRows(); got != 1 {
		t.Fatalf("BackedRows=%d, want 1 — the disk-backed row was not registered", got)
	}

	got, err := tier.fault(name)
	if err != nil {
		t.Fatalf("fault of a disk-backed overlay row: %v", err)
	}
	if !bytes.Equal(got.q4.raw, want.q4.raw) {
		t.Fatalf("the disk-backed overlay served bytes the shared shard does not hold")
	}

	st := tier.Stats()
	if st.OverlayRows != 1 {
		t.Fatalf("OverlayRows=%d, want 1 (the disk-backed row was overlay-served)", st.OverlayRows)
	}
	if st.OverlayBytesRead != stride {
		t.Fatalf("OverlayBytesRead=%d, want the %d-byte stride the disk-backed row moved", st.OverlayBytesRead, stride)
	}
}

func TestEngramSparseOverlayDiskBackedFailsClosed(t *testing.T) {
	const H, E = 256, 4
	name := expertName(0, 0, "gate_proj.weight")

	o, err := NewExpertSparseOverlay("blk.0.ffn_gate_exps.weight", E)
	if err != nil {
		t.Fatalf("NewExpertSparseOverlay: %v", err)
	}
	if err := o.SetRowBacked(0, name, nil, 0, 4); err == nil {
		t.Fatal("SetRowBacked accepted a nil reader")
	}
	if err := o.SetRowBacked(0, name, bytes.NewReader([]byte{1, 2, 3, 4}), -1, 4); err == nil {
		t.Fatal("SetRowBacked accepted a negative extent offset")
	}
	if err := o.SetRowBacked(0, name, bytes.NewReader([]byte{1, 2, 3, 4}), 0, 0); err == nil {
		t.Fatal("SetRowBacked accepted a zero-size extent")
	}
	if o.PresentRows() != 0 {
		t.Fatalf("a malformed backed overlay marked %d rows present, want 0", o.PresentRows())
	}

	if err := o.SetRow(0, name, []byte{9, 9}); err != nil {
		t.Fatalf("SetRow: %v", err)
	}
	if err := o.SetRowBacked(0, name, bytes.NewReader([]byte{1, 2}), 0, 2); err == nil {
		t.Fatal("SetRowBacked shadowed an already-resident row")
	}

	short, err := NewExpertSparseOverlay("blk.0.ffn_gate_exps.weight", E)
	if err != nil {
		t.Fatalf("NewExpertSparseOverlay: %v", err)
	}
	if err := short.SetRowBacked(1, expertName(0, 1, "gate_proj.weight"),
		bytes.NewReader([]byte{1, 2, 3}), 0, 8); err != nil {
		t.Fatalf("SetRowBacked: %v", err)
	}
	_, tier, _ := expertCheckpointTestModel(t, H, E, 2, 0)
	if err := tier.SetExpertSparseOverlay(short); err != nil {
		t.Fatalf("SetExpertSparseOverlay: %v", err)
	}
	got, err := tier.fault(expertName(0, 1, "gate_proj.weight"))
	if err != nil {
		t.Fatalf("fault after a short backed read: %v", err)
	}
	if len(got.q4.raw) == 0 || len(got.q4.raw) == 3 {
		t.Fatalf("a short backed read served %d bytes; it must fall through, not serve a partial row", len(got.q4.raw))
	}
	if st := tier.Stats(); st.OverlayRows != 0 {
		t.Fatalf("OverlayRows=%d, want 0 — the short read must not be booked as an overlay hit", st.OverlayRows)
	}

	loose, err := NewExpertSparseOverlay("blk.0.ffn_gate_exps.weight", E)
	if err != nil {
		t.Fatalf("NewExpertSparseOverlay: %v", err)
	}
	if err := loose.SetRowBacked(2, expertName(0, 2, "gate_proj.weight"),
		shortReaderAt{data: []byte{1, 2, 3}}, 0, 8); err != nil {
		t.Fatalf("SetRowBacked: %v", err)
	}
	if _, ok := loose.row(expertName(0, 2, "gate_proj.weight")); ok {
		t.Fatal("row() served a zero-padded row from a ReaderAt that returned fewer bytes with no error")
	}
}

type shortReaderAt struct{ data []byte }

func (s shortReaderAt) ReadAt(p []byte, off int64) (int, error) {
	if off >= int64(len(s.data)) {
		return 0, nil
	}
	n := copy(p, s.data[off:])
	return n, nil
}
