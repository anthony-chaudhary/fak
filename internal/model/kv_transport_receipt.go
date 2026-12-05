package model

import "fmt"

func ReceiptsEquivalent(a, b PagedKVTransferReceipt) error {
	if a.Transfer.SpanDigest == "" || b.Transfer.SpanDigest == "" {
		return fmt.Errorf("model: KV transfer receipt has empty span digest (a=%q b=%q)", a.Transfer.SpanDigest, b.Transfer.SpanDigest)
	}
	if a.Transfer.SpanDigest != b.Transfer.SpanDigest {
		return fmt.Errorf("model: KV transfer receipt span digest mismatch: %q != %q", a.Transfer.SpanDigest, b.Transfer.SpanDigest)
	}
	if a.Transfer.BytesMoved != b.Transfer.BytesMoved {
		return fmt.Errorf("model: KV transfer receipt moved-bytes mismatch: %d != %d", a.Transfer.BytesMoved, b.Transfer.BytesMoved)
	}
	if a.Transfer.SerializerID != b.Transfer.SerializerID {
		return fmt.Errorf("model: KV transfer receipt serializer mismatch: %q != %q", a.Transfer.SerializerID, b.Transfer.SerializerID)
	}
	if len(a.Positions) != len(b.Positions) {
		return fmt.Errorf("model: KV transfer receipt position count mismatch: %d != %d", len(a.Positions), len(b.Positions))
	}
	for i := range a.Positions {
		if a.Positions[i] != b.Positions[i] {
			return fmt.Errorf("model: KV transfer receipt position[%d] mismatch: %d != %d", i, a.Positions[i], b.Positions[i])
		}
	}
	return nil
}
