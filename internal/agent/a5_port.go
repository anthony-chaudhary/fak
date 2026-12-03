package agent

import "fmt"

const (
	// A5TransactionBytes64 is the 64-byte paged-KV memory transaction boundary.
	A5TransactionBytes64 = 64
	// A5TransactionBytes128 is the 128-byte paged-KV memory transaction boundary.
	A5TransactionBytes128 = 128
)

// A5PagedKVConfig describes a paged-KV cache page and target transaction alignment.
type A5PagedKVConfig struct {
	PageTokens       int
	HeadDim          int
	BytesPerElem     int
	TransactionBytes int
}

// A5PagedKVLayout holds the transaction-aligned row and page byte geometry.
type A5PagedKVLayout struct {
	TransactionBytes    int
	RowBytes            int
	AlignedRowBytes     int
	PaddingBytesPerRow  int
	PageBytes           int
	AlignedPageBytes    int
	ElemsPerTransaction int
	TransactionsPerRow  int
	Aligned             bool
}

// A5BlockLoadRange describes a byte range expanded to transaction boundaries.
type A5BlockLoadRange struct {
	StartByte        int
	EndByte          int
	TransactionCount int
	Aligned          bool
}

func validateA5TransactionBytes(tx int) (int, error) {
	if tx == 0 {
		return A5TransactionBytes128, nil
	}
	if tx != A5TransactionBytes64 && tx != A5TransactionBytes128 {
		return 0, fmt.Errorf("a5 paged-kv: TransactionBytes must be 64 or 128, got %d", tx)
	}
	return tx, nil
}

// PlanA5PagedKVLayout computes the 64/128-byte transaction-aligned layout for a
// paged-KV block.
func PlanA5PagedKVLayout(cfg A5PagedKVConfig) (A5PagedKVLayout, error) {
	if cfg.PageTokens <= 0 {
		return A5PagedKVLayout{}, fmt.Errorf("a5 paged-kv: PageTokens must be > 0, got %d", cfg.PageTokens)
	}
	if cfg.HeadDim <= 0 {
		return A5PagedKVLayout{}, fmt.Errorf("a5 paged-kv: HeadDim must be > 0, got %d", cfg.HeadDim)
	}
	if cfg.BytesPerElem <= 0 {
		return A5PagedKVLayout{}, fmt.Errorf("a5 paged-kv: BytesPerElem must be > 0, got %d", cfg.BytesPerElem)
	}
	tx, err := validateA5TransactionBytes(cfg.TransactionBytes)
	if err != nil {
		return A5PagedKVLayout{}, err
	}

	rowBytes := cfg.HeadDim * cfg.BytesPerElem
	alignedRowBytes := ((rowBytes + tx - 1) / tx) * tx
	paddingPerRow := alignedRowBytes - rowBytes

	return A5PagedKVLayout{
		TransactionBytes:    tx,
		RowBytes:            rowBytes,
		AlignedRowBytes:     alignedRowBytes,
		PaddingBytesPerRow:  paddingPerRow,
		PageBytes:           cfg.PageTokens * rowBytes,
		AlignedPageBytes:    cfg.PageTokens * alignedRowBytes,
		ElemsPerTransaction: tx / cfg.BytesPerElem,
		TransactionsPerRow:  alignedRowBytes / tx,
		Aligned:             paddingPerRow == 0,
	}, nil
}

// AlignA5BlockLoad aligns a [offsetBytes, offsetBytes+lengthBytes) load to
// 64/128-byte transaction boundaries.
func AlignA5BlockLoad(offsetBytes, lengthBytes, transactionBytes int) (A5BlockLoadRange, error) {
	if offsetBytes < 0 {
		return A5BlockLoadRange{}, fmt.Errorf("a5 paged-kv: offsetBytes must be >= 0, got %d", offsetBytes)
	}
	if lengthBytes < 0 {
		return A5BlockLoadRange{}, fmt.Errorf("a5 paged-kv: lengthBytes must be >= 0, got %d", lengthBytes)
	}
	tx, err := validateA5TransactionBytes(transactionBytes)
	if err != nil {
		return A5BlockLoadRange{}, err
	}

	start := (offsetBytes / tx) * tx
	end := ((offsetBytes + lengthBytes + tx - 1) / tx) * tx
	return A5BlockLoadRange{
		StartByte:        start,
		EndByte:          end,
		TransactionCount: (end - start) / tx,
		Aligned:          offsetBytes%tx == 0 && lengthBytes%tx == 0,
	}, nil
}

// PackA5PagedKVRows packs pageTokens rows of rowBytes into a zero-padded buffer
// where each row begins and ends on a 64/128-byte transaction boundary.
func PackA5PagedKVRows(src []byte, pageTokens, rowBytes, transactionBytes int) ([]byte, int, error) {
	if pageTokens <= 0 {
		return nil, 0, fmt.Errorf("a5 paged-kv: pageTokens must be > 0, got %d", pageTokens)
	}
	if rowBytes <= 0 {
		return nil, 0, fmt.Errorf("a5 paged-kv: rowBytes must be > 0, got %d", rowBytes)
	}
	tx, err := validateA5TransactionBytes(transactionBytes)
	if err != nil {
		return nil, 0, err
	}
	if len(src) != pageTokens*rowBytes {
		return nil, 0, fmt.Errorf("a5 paged-kv: src len %d != pageTokens*rowBytes %d", len(src), pageTokens*rowBytes)
	}

	alignedRowBytes := ((rowBytes + tx - 1) / tx) * tx
	dst := make([]byte, pageTokens*alignedRowBytes)
	for r := 0; r < pageTokens; r++ {
		copy(dst[r*alignedRowBytes:r*alignedRowBytes+rowBytes], src[r*rowBytes:(r+1)*rowBytes])
	}
	return dst, alignedRowBytes, nil
}
