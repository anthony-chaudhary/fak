package ctxmmu

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/blobfs"
)

var (
	ErrCorruptSpillover = errors.New("ctxmmu: spillover payload corrupt or checksum mismatch")

	ErrSpilloverDiskUnavailable = errors.New("ctxmmu: durable blobfs store unavailable")
)

func verifyPayloadSHA256(expectedDigest string, body []byte) error {
	clean := cleanDigest(expectedDigest)
	if !isHex64(clean) {
		return fmt.Errorf("%w: invalid sha256 digest %q", ErrCorruptSpillover, expectedDigest)
	}
	sum := sha256.Sum256(body)
	actual := hex.EncodeToString(sum[:])
	if actual != clean {
		return fmt.Errorf("%w: expected sha256 %s, got %s", ErrCorruptSpillover, clean, actual)
	}
	return nil
}

// verifyTombstoneDigest verifies tombstone payload bytes against digest or ref.
func verifyTombstoneDigest(ref string, digest [32]byte, body []byte) error {
	if digest != [32]byte{} {
		sum := sha256.Sum256(body)
		if sum != digest {
			return fmt.Errorf("%w: tombstone sha256 mismatch", ErrCorruptSpillover)
		}
		return nil
	}
	if clean := extractSHA256(ref); clean != "" {
		return verifyPayloadSHA256(clean, body)
	}
	return nil
}

func isCorruptionError(err error) bool {
	if err == nil {
		return false
	}
	if errors.Is(err, ErrCorruptSpillover) ||
		errors.Is(err, ErrKVTransferChecksumMismatch) ||
		errors.Is(err, ErrKVTransferChecksumMalformed) ||
		errors.Is(err, ErrPagedRefTampered) {
		return true
	}
	msg := strings.ToLower(err.Error())
	return strings.Contains(msg, "digest mismatch") ||
		strings.Contains(msg, "corrupt") ||
		strings.Contains(msg, "tamper") ||
		strings.Contains(msg, "checksum mismatch")
}

func spillToBlobfs(ctx context.Context, store *blobfs.Store, body []byte, pin bool) (string, error) {
	if store == nil {
		return "", ErrSpilloverDiskUnavailable
	}
	if ctx == nil {
		ctx = context.Background()
	}
	sum := sha256.Sum256(body)
	wantDigest := hex.EncodeToString(sum[:])
	ref, err := store.PageOut(ctx, abi.Ref{
		Kind:   abi.RefInline,
		Inline: body,
		Len:    int64(len(body)),
	})
	if err != nil {
		return "", err
	}
	gotDigest := cleanDigest(ref.Digest)
	if gotDigest != wantDigest {
		return "", fmt.Errorf("%w: blobfs returned digest %q, want %q", ErrCorruptSpillover, gotDigest, wantDigest)
	}
	if pin {
		store.Pin(gotDigest)
	}
	return gotDigest, nil
}

func recoverFromBlobfs(ctx context.Context, store *blobfs.Store, digest string) ([]byte, error) {
	if store == nil {
		return nil, ErrSpilloverDiskUnavailable
	}
	if ctx == nil {
		ctx = context.Background()
	}
	clean := cleanDigest(digest)
	if !isHex64(clean) {
		return nil, fmt.Errorf("%w: invalid sha256 digest %q", ErrCorruptSpillover, digest)
	}
	data, err := store.Resolve(ctx, abi.Ref{
		Kind:   abi.RefBlob,
		Digest: clean,
	})
	if err != nil {
		if isCorruptionError(err) {
			return nil, fmt.Errorf("%w: %v", ErrCorruptSpillover, err)
		}
		return nil, err
	}
	if err := verifyPayloadSHA256(clean, data); err != nil {
		return nil, err
	}
	return data, nil
}

// encodeJSONToBlobfs marshals v and persists it to store via spillToBlobfs.
func encodeJSONToBlobfs(ctx context.Context, store *blobfs.Store, v any, pin bool) (string, error) {
	raw, err := json.Marshal(v)
	if err != nil {
		return "", err
	}
	return spillToBlobfs(ctx, store, raw, pin)
}

// decodeJSONFromBlobfs recovers raw JSON bytes from store, verifies SHA-256, and unmarshals into dst.
func decodeJSONFromBlobfs(ctx context.Context, store *blobfs.Store, digest string, dst any) error {
	raw, err := recoverFromBlobfs(ctx, store, digest)
	if err != nil {
		return err
	}
	if err := json.Unmarshal(raw, dst); err != nil {
		return fmt.Errorf("%w: decode json blob %s: %v", ErrCorruptSpillover, cleanDigest(digest), err)
	}
	return nil
}
