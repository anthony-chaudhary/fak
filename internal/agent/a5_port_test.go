package agent

import (
	"bytes"
	"testing"
)

func TestA5PlanPagedKVLayout(t *testing.T) {
	// 128 head_dim * 1 byte (FP8) = 128 bytes -> already 128-byte aligned.
	aligned, err := PlanA5PagedKVLayout(A5PagedKVConfig{
		PageTokens:       16,
		HeadDim:          128,
		BytesPerElem:     1,
		TransactionBytes: A5TransactionBytes128,
	})
	if err != nil {
		t.Fatalf("PlanA5PagedKVLayout aligned: %v", err)
	}
	if !aligned.Aligned || aligned.PaddingBytesPerRow != 0 || aligned.TransactionsPerRow != 1 {
		t.Fatalf("unexpected aligned layout: %+v", aligned)
	}
	if aligned.AlignedPageBytes != 16*128 {
		t.Fatalf("AlignedPageBytes = %d, want %d", aligned.AlignedPageBytes, 16*128)
	}

	// 80 head_dim * 2 bytes (BF16) = 160 bytes -> pads to 192 for 64B tx.
	padded, err := PlanA5PagedKVLayout(A5PagedKVConfig{
		PageTokens:       8,
		HeadDim:          80,
		BytesPerElem:     2,
		TransactionBytes: A5TransactionBytes64,
	})
	if err != nil {
		t.Fatalf("PlanA5PagedKVLayout padded: %v", err)
	}
	if padded.Aligned || padded.AlignedRowBytes != 192 || padded.PaddingBytesPerRow != 32 {
		t.Fatalf("unexpected padded layout: %+v", padded)
	}
	if padded.TransactionsPerRow != 3 || padded.ElemsPerTransaction != 32 {
		t.Fatalf("unexpected transaction counts: %+v", padded)
	}
}

func TestA5AlignBlockLoadAndPack(t *testing.T) {
	rng, err := AlignA5BlockLoad(70, 100, A5TransactionBytes64)
	if err != nil {
		t.Fatalf("AlignA5BlockLoad: %v", err)
	}
	if rng.StartByte != 64 || rng.EndByte != 192 || rng.TransactionCount != 2 || rng.Aligned {
		t.Fatalf("unexpected range: %+v", rng)
	}

	exact, err := AlignA5BlockLoad(128, 256, A5TransactionBytes128)
	if err != nil {
		t.Fatalf("AlignA5BlockLoad exact: %v", err)
	}
	if !exact.Aligned || exact.StartByte != 128 || exact.EndByte != 384 || exact.TransactionCount != 2 {
		t.Fatalf("unexpected exact range: %+v", exact)
	}

	src := []byte{1, 2, 3, 4, 5, 6}
	packed, stride, err := PackA5PagedKVRows(src, 2, 3, A5TransactionBytes64)
	if err != nil {
		t.Fatalf("PackA5PagedKVRows: %v", err)
	}
	if stride != 64 || len(packed) != 128 {
		t.Fatalf("got stride=%d len=%d, want 64 and 128", stride, len(packed))
	}
	if !bytes.Equal(packed[:3], []byte{1, 2, 3}) || !bytes.Equal(packed[64:67], []byte{4, 5, 6}) {
		t.Fatalf("unexpected packed row contents")
	}
	if packed[3] != 0 || packed[67] != 0 {
		t.Fatalf("expected zero padding in packed rows")
	}
}

func TestA5ValidationErrors(t *testing.T) {
	if _, err := PlanA5PagedKVLayout(A5PagedKVConfig{PageTokens: 0, HeadDim: 64, BytesPerElem: 2}); err == nil {
		t.Fatal("expected error for PageTokens <= 0")
	}
	if _, err := AlignA5BlockLoad(0, 64, 32); err == nil {
		t.Fatal("expected error for unsupported transaction size")
	}
	if _, _, err := PackA5PagedKVRows([]byte{1, 2}, 2, 3, 64); err == nil {
		t.Fatal("expected error for mismatched src length")
	}
}
