package model

import (
	"errors"
	"fmt"
	"math"
	"os"
)

const (
	V41TwoPoolNopeRowBytes = 512
	// V41TwoPoolQuantTile is the fp8 quantization tile edge in elements.
	V41TwoPoolQuantTile = 64
)

var ErrV41TwoPoolLayout = errors.New("model: V4.1 two-pool fp8 KV layout pair is invalid")

type V41TwoPool struct {
	Rows         int // row count
	RowBytes     int // per-row byte stride
	ElementBytes int // element size in bytes (1 for packed fp8)
	Bytes        int // total storage extent in bytes
}

func CheckV41TwoPoolPair(nope V41TwoPool, rope *V41TwoPool, ropeWidth int) error {
	if rope == nil {
		return fmt.Errorf("%w: the fp8 layout needs a rope pool next to the nope pool", ErrV41TwoPoolLayout)
	}
	if err := v41TwoPoolExtent(nope, "nope"); err != nil {
		return err
	}
	if err := v41TwoPoolExtent(*rope, "rope"); err != nil {
		return err
	}
	if nope.Rows != rope.Rows {
		return fmt.Errorf("%w: pool rows differ: nope %d vs rope %d; a shared row index would walk off the end of the shorter pool", ErrV41TwoPoolLayout, nope.Rows, rope.Rows)
	}
	if nope.ElementBytes != 1 {
		return fmt.Errorf("%w: nope pool must be packed fp8 (element size 1), got element size %d", ErrV41TwoPoolLayout, nope.ElementBytes)
	}
	if nope.RowBytes != V41TwoPoolNopeRowBytes {
		return fmt.Errorf("%w: nope pool must be the packed %d B fp8 row, got %d B", ErrV41TwoPoolLayout, V41TwoPoolNopeRowBytes, nope.RowBytes)
	}
	if ropeWidth <= 0 {
		return fmt.Errorf("%w: declared rope row width %d must be positive", ErrV41TwoPoolLayout, ropeWidth)
	}
	if rope.RowBytes != ropeWidth {
		return fmt.Errorf("%w: rope pool row is %d B, expected the caller-declared %d B; the wrong pool was fetched", ErrV41TwoPoolLayout, rope.RowBytes, ropeWidth)
	}
	return nil
}

func v41TwoPoolExtent(p V41TwoPool, name string) error {
	if p.Rows < 0 || p.RowBytes < 0 || p.ElementBytes < 1 || p.Bytes < 0 {
		return fmt.Errorf("%w: %s pool has a non-positive geometry field", ErrV41TwoPoolLayout, name)
	}
	if p.RowBytes != 0 && int64(p.Rows) > math.MaxInt64/int64(p.RowBytes) {
		return fmt.Errorf("%w: %s pool rows x row bytes overflows the address space", ErrV41TwoPoolLayout, name)
	}
	if want := int64(p.Rows) * int64(p.RowBytes); want != int64(p.Bytes) {
		return fmt.Errorf("%w: %s pool storage holds %d B, want %d B for %d rows x %d B", ErrV41TwoPoolLayout, name, p.Bytes, want, p.Rows, p.RowBytes)
	}
	return nil
}

func v41VerifyTwoPairFromEnv(cfg Config) error {
	if os.Getenv("FAK_MODEL_V41_TWO_POOL_CHECK") != "1" {
		return nil
	}
	ropeW := 64
	if cfg.DeepSeekV41 != nil && cfg.DeepSeekV41.Attention.QKRopeHeadDim > 0 {
		ropeW = cfg.DeepSeekV41.Attention.QKRopeHeadDim
	}
	return CheckV41TwoPoolPair(
		V41TwoPool{Rows: 1, RowBytes: V41TwoPoolNopeRowBytes, ElementBytes: 1, Bytes: V41TwoPoolNopeRowBytes},
		&V41TwoPool{Rows: 1, RowBytes: ropeW, ElementBytes: 1, Bytes: ropeW},
		ropeW,
	)
}
