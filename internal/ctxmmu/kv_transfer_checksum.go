package ctxmmu

import (
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"hash/adler32"
)

var (
	ErrKVTransferChecksumMismatch = errors.New("ctxmmu: kv transfer page-index checksum mismatch")

	ErrKVTransferChecksumMalformed = errors.New("ctxmmu: kv transfer checksum record malformed")
)

func encodePageIndices(pages []uint64) []byte {
	buf := make([]byte, 8+8*len(pages))
	binary.LittleEndian.PutUint64(buf[:8], uint64(len(pages)))
	for i, p := range pages {
		binary.LittleEndian.PutUint64(buf[8+i*8:], p)
	}
	return buf
}

func PageIndexAdler32(pages []uint64) uint32 {
	return adler32.Checksum(encodePageIndices(pages))
}

type KVTransferChecksum struct {
	enabled bool
	sum     uint32
	pages   int
}

func NewKVTransferChecksum(pages []uint64) KVTransferChecksum {
	return KVTransferChecksum{enabled: true, sum: PageIndexAdler32(pages), pages: len(pages)}
}

func (c KVTransferChecksum) Enabled() bool { return c.enabled }

// Sum returns the source-computed adler32 (meaningful only when Enabled).
func (c KVTransferChecksum) Sum() uint32 { return c.sum }

func (c KVTransferChecksum) PageCount() int { return c.pages }

func (c KVTransferChecksum) Verify(pages []uint64) error {
	if !c.enabled {
		return nil
	}
	if len(pages) != c.pages {
		return fmt.Errorf("%w: received %d pages, source recorded %d", ErrKVTransferChecksumMismatch, len(pages), c.pages)
	}
	if got := PageIndexAdler32(pages); got != c.sum {
		return fmt.Errorf("%w: source adler32 %#010x, recomputed %#010x over %d pages", ErrKVTransferChecksumMismatch, c.sum, got, len(pages))
	}
	return nil
}

func (c KVTransferChecksum) MarshalJSON() ([]byte, error) {
	if !c.enabled {
		return []byte("{}"), nil
	}
	return []byte(fmt.Sprintf(`{"adler32":%d,"pages":%d}`, c.sum, c.pages)), nil
}

func (c *KVTransferChecksum) UnmarshalJSON(b []byte) error {
	var raw struct {
		Adler32 *uint32 `json:"adler32"`
		Pages   *int    `json:"pages"`
	}
	if err := json.Unmarshal(b, &raw); err != nil {
		return err
	}
	if raw.Adler32 == nil && raw.Pages == nil {
		*c = KVTransferChecksum{}
		return nil
	}
	if raw.Adler32 == nil || raw.Pages == nil || *raw.Pages < 0 {
		return ErrKVTransferChecksumMalformed
	}
	*c = KVTransferChecksum{enabled: true, sum: *raw.Adler32, pages: *raw.Pages}
	return nil
}
