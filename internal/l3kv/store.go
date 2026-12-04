package l3kv

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/anthony-chaudhary/fak/internal/compute"
)

// Store is the durable residency tier a demoted KV span lands in. It is keyed by
// the span's residency DIGEST — the identity the KV-MMU stages and later restores a
// span by — NOT by a hash of the payload. That distinction is load-bearing: a
// content-addressed CAS (internal/blobfs) keys bytes by SHA256(bytes), but a
// RestoreSpan arrives with the span digest and no payload, so the residency store
// must look up by that digest. Hence a span-keyed durable K/V rather than a bare
// blobfs Resolve. The interface is small on purpose so implementations slot in
// behind it without touching the backend: routerStore (routerstore.go) is the
// registered default — the storedrv router with a durable span→content manifest —
// and diskStore below is the self-contained flat-file stand-in the witness suite
// also exercises.
type Store interface {
	// Put durably records payload under key (the span residency digest). It is
	// atomic and crash-safe: after Put returns nil, a Get(key) — in this process or
	// a later one after a restart — yields the same payload or a typed fault, never
	// a torn prefix.
	Put(ctx context.Context, key string, payload []byte) error
	// Get returns the payload staged under key. found=false is a clean MISS (the
	// span was never staged, or the tier reaped it) — the caller recomputes but is
	// TOLD. A non-nil error is a FAULT: an I/O failure, or an integrity failure
	// (the bytes no longer hash to what was written — corrupt or tampered), which is
	// refused rather than returned.
	Get(ctx context.Context, key string) (payload []byte, found bool, err error)
}

// Durable record envelope (v1). A self-describing header lets a reader detect the
// on-disk format instead of inferring it from length, so a future format change is
// a refused unknown-version FAULT rather than a silently mis-parsed payload (#3395).
// Layout:
//
//	magic(4) || version(uint16 BE) || SHA256(payload)(32) || payload
//
// The sha256 keeps its integrity role (the CRC slot the sessionimage bundle already
// has); the magic+version add the forward-compat discriminant the raw KV record
// lacked. Get refuses a record whose magic or version it does not recognize with a
// typed fault (errBadMagic / errUnsupportedVersion), fail-closed — never a wrong hit
// nor a torn read masquerading as a clean miss.
const (
	recordMagic   = "L3KV"    // 4-byte readable magic prefix identifying an l3kv record
	recordVersion = uint16(1) // on-disk record format version
)

// recordHeaderLen is the fixed prefix ahead of the payload: magic + uint16 version +
// the sha256 integrity sum. len of a string constant and sha256.Size are both
// constants, so this folds at compile time.
const recordHeaderLen = len(recordMagic) + 2 + sha256.Size

var (
	// errBadMagic is the fault for bytes that do not begin with recordMagic — an old
	// headerless record, a foreign file dropped under a valid-looking key, or bit-rot
	// in the prefix. Refused, never parsed.
	errBadMagic = errors.New("unrecognized record magic — not an l3kv record (corrupt or foreign format)")
	// errUnsupportedVersion is the fault for a well-formed l3kv record whose version
	// this build does not read — the forward-compat gate itself.
	errUnsupportedVersion = errors.New("unsupported record version")
)

// diskStore is a crash-safe, restart-surviving durable K/V rooted at a directory,
// keyed by span digest — the self-contained flat-file Store (no router, no
// manifest; one record file per span). The registered backend now composes
// routerStore instead, but this implementation stays as the zero-composition
// stand-in and the on-disk witness for the versioned record envelope above: a
// read re-verifies the payload against its own hash and refuses corrupt/tampered
// or unknown-format bytes (the "verify, don't trust" admission guard, fail-closed).
// Writes commit via a temp file + fsync + atomic rename, the same durability point
// internal/blobfs uses — an interrupted write leaves only a temp file, never a half
// record under a valid key.
type DiskStore struct {
	dir         string
	mu          sync.Mutex
	lastModNano int64
	directRead  bool
}

type diskStore = DiskStore

// RecordBytes returns the exact on-disk bytes needed for a payload.
func RecordBytes(payloadBytes int64) int64 { return payloadBytes + int64(recordHeaderLen) }

// NewDiskStore opens the crash-safe local disk store rooted at dir. The returned
// store is safe to reopen after process restart and supports bounded pruning of
// completed records through Prune.
func NewDiskStore(dir string) (*DiskStore, error) { return newDiskStore(dir) }

func newDiskStore(dir string) (*diskStore, error) {
	if dir == "" {
		return nil, fmt.Errorf("l3kv: empty store directory")
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return nil, fmt.Errorf("l3kv: create store dir %s: %w", dir, err)
	}
	ds := &DiskStore{dir: dir}
	if os.Getenv("FAK_KV_DIRECT_READ") == "1" {
		if ok, perr := ds.ProbeDirectRead(); perr == nil && ok {
			ds.directRead = true
		}
	}
	return ds, nil
}

// validKey guards the on-disk filename: a span digest is a lowercase/uppercase hex
// SHA256 string, so anything else — a path separator, a "..", an empty key — is
// rejected before it can escape the store directory.
func validKey(key string) bool {
	if key == "" || len(key) > 128 {
		return false
	}
	for i := 0; i < len(key); i++ {
		c := key[i]
		isHex := (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F')
		if !isHex {
			return false
		}
	}
	return true
}

func (s *diskStore) path(key string) string { return filepath.Join(s.dir, key) }

func (s *diskStore) Put(ctx context.Context, key string, payload []byte) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := ctx.Err(); err != nil {
		return err
	}
	if !validKey(key) {
		return fmt.Errorf("l3kv: invalid span key %q", key)
	}
	sum := sha256.Sum256(payload)
	buf := make([]byte, 0, recordHeaderLen+len(payload))
	buf = append(buf, recordMagic...)
	var ver [2]byte
	binary.BigEndian.PutUint16(ver[:], recordVersion)
	buf = append(buf, ver[:]...)
	buf = append(buf, sum[:]...)
	buf = append(buf, payload...)
	if err := atomicWrite(s.path(key), buf); err != nil {
		return err
	}
	if now := time.Now().UnixNano(); now > s.lastModNano {
		s.lastModNano = now
	}
	return nil
}

// Touch renews the recency (modification time) of each valid, present record in
// keys without reading or rewriting payload bytes, so PruneContext keeps hot
// entries ahead of cold ones. Missing keys are ignored as benign misses.
func (s *DiskStore) Touch(ctx context.Context, keys []string) error {
	if ctx == nil {
		ctx = context.Background()
	}
	if s == nil {
		return fmt.Errorf("l3kv: touch nil disk store")
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if len(keys) == 0 {
		return nil
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	nowNano := time.Now().UnixNano()
	if nowNano <= s.lastModNano {
		nowNano = s.lastModNano + 1000
	}
	for _, key := range keys {
		if err := ctx.Err(); err != nil {
			return err
		}
		if !validKey(key) {
			return fmt.Errorf("l3kv: invalid span key %q", key)
		}
		ts := time.Unix(0, nowNano)
		if err := os.Chtimes(s.path(key), ts, ts); err != nil {
			if os.IsNotExist(err) {
				continue
			}
			return fmt.Errorf("l3kv: touch record %s: %w", key, err)
		}
		s.lastModNano = nowNano
		nowNano += 1000
	}
	return nil
}

// Delete removes each valid record in keys from disk. Missing keys are ignored.
func (s *DiskStore) Delete(ctx context.Context, keys []string) error {
	if ctx == nil {
		ctx = context.Background()
	}
	if s == nil {
		return fmt.Errorf("l3kv: delete nil disk store")
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if len(keys) == 0 {
		return nil
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	for _, key := range keys {
		if err := ctx.Err(); err != nil {
			return err
		}
		if !validKey(key) {
			return fmt.Errorf("l3kv: invalid span key %q", key)
		}
		if err := os.Remove(s.path(key)); err != nil && !os.IsNotExist(err) {
			return fmt.Errorf("l3kv: delete record %s: %w", key, err)
		}
	}
	return nil
}

func (s *diskStore) Get(ctx context.Context, key string) ([]byte, bool, error) {
	return s.get(ctx, key, 0)
}

// ProbeDirectRead tests whether O_DIRECT / unbuffered reads succeed in s.dir,
// returning direct=false when the filesystem or OS refuses direct I/O so callers
// fall back to buffered reads cleanly.
func (s *DiskStore) ProbeDirectRead() (direct bool, err error) {
	if s == nil {
		return false, fmt.Errorf("l3kv: probe nil disk store")
	}
	tmp, err := os.CreateTemp(s.dir, ".l3kv-direct-probe-*")
	if err != nil {
		return false, err
	}
	probePath := tmp.Name()
	defer os.Remove(probePath)
	buf := compute.NewAlignedBlockBuffer(compute.DirectIOAlignment)
	_, werr := tmp.Write(buf.Bytes())
	cerr := tmp.Close()
	if werr != nil {
		return false, werr
	}
	if cerr != nil {
		return false, cerr
	}
	f, ok, oerr := compute.OpenDirectOrBuffered(probePath)
	if oerr != nil {
		return false, oerr
	}
	_ = f.Close()
	return ok, nil
}

// readRecordWithBounce opens path with openFn (O_DIRECT probe + buffered fallback)
// and reads using a DirectIOAlignment-aligned bounce buffer.
func readRecordWithBounce(path string, openFn func(string) (*os.File, bool, error)) ([]byte, bool, error) {
	if openFn == nil {
		openFn = compute.OpenDirectOrBuffered
	}
	f, direct, err := openFn(path)
	if err != nil {
		return nil, false, err
	}
	defer f.Close()

	bounce := compute.NewAlignedBlockBuffer(compute.DirectIOAlignment)
	var out bytes.Buffer
	var off int64
	for {
		n, rerr := f.ReadAt(bounce.Bytes(), off)
		if n > 0 {
			out.Write(bounce.Bytes()[:n])
			off += int64(n)
		}
		if rerr == io.EOF {
			return out.Bytes(), direct, nil
		}
		if rerr != nil {
			if direct {
				// Direct read failed (e.g. unaligned size/EOF); fall back to buffered read.
				b, berr := os.ReadFile(path)
				return b, false, berr
			}
			return nil, false, rerr
		}
		if n == 0 {
			return out.Bytes(), direct, nil
		}
	}
}

// GetBounded is Get with a hard payload allocation ceiling. It rejects an
// oversized record before allocation and uses a limited reader so a concurrent
// file growth cannot bypass the stat check.
func (s *DiskStore) GetBounded(ctx context.Context, key string, maxPayloadBytes int64) ([]byte, bool, error) {
	return s.get(ctx, key, maxPayloadBytes)
}

func (s *DiskStore) get(ctx context.Context, key string, maxPayloadBytes int64) ([]byte, bool, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := ctx.Err(); err != nil {
		return nil, false, err
	}
	if !validKey(key) {
		return nil, false, fmt.Errorf("l3kv: invalid span key %q", key)
	}
	var b []byte
	if s.directRead && maxPayloadBytes == 0 {
		var rerr error
		b, _, rerr = readRecordWithBounce(s.path(key), nil)
		if rerr != nil {
			if os.IsNotExist(rerr) {
				return nil, false, nil
			}
			return nil, false, rerr
		}
	} else {
		f, err := os.Open(s.path(key))
		if err != nil {
			if os.IsNotExist(err) {
				return nil, false, nil // clean MISS: never staged / reaped
			}
			return nil, false, err // FAULT: I/O error
		}
		defer f.Close()
		if maxPayloadBytes > 0 {
			info, statErr := f.Stat()
			if statErr != nil {
				return nil, false, statErr
			}
			if info.Size() > maxPayloadBytes+int64(recordHeaderLen) {
				return nil, false, fmt.Errorf("l3kv: record for %s exceeds %d-byte payload limit", key, maxPayloadBytes)
			}
		}
		limit := int64(-1)
		if maxPayloadBytes > 0 {
			limit = maxPayloadBytes + int64(recordHeaderLen) + 1
		}
		var reader io.Reader = f
		if limit > 0 {
			reader = io.LimitReader(f, limit)
		}
		var rerr error
		b, rerr = io.ReadAll(reader)
		if rerr != nil {
			return nil, false, rerr
		}
		if maxPayloadBytes > 0 && int64(len(b)) > maxPayloadBytes+int64(recordHeaderLen) {
			return nil, false, fmt.Errorf("l3kv: record for %s grew beyond %d-byte payload limit", key, maxPayloadBytes)
		}
	}
	if err := ctx.Err(); err != nil {
		return nil, false, err
	}
	if len(b) < recordHeaderLen {
		return nil, false, fmt.Errorf("l3kv: truncated record for %s (%d bytes < %d-byte header)", key, len(b), recordHeaderLen)
	}
	if string(b[:len(recordMagic)]) != recordMagic {
		return nil, false, fmt.Errorf("l3kv: %w for %s", errBadMagic, key)
	}
	if ver := binary.BigEndian.Uint16(b[len(recordMagic) : len(recordMagic)+2]); ver != recordVersion {
		return nil, false, fmt.Errorf("l3kv: %w %d for %s (this build reads v%d)", errUnsupportedVersion, ver, key, recordVersion)
	}
	sum, payload := b[len(recordMagic)+2:recordHeaderLen], b[recordHeaderLen:]
	got := sha256.Sum256(payload)
	if !bytes.Equal(sum, got[:]) {
		return nil, false, fmt.Errorf("l3kv: integrity check failed for %s (corrupt or tampered)", key)
	}
	return payload, true, nil
}

// Prune removes the oldest valid record files until both positive bounds are
// satisfied. A zero bound disables that axis. keepKey, when valid, is never
// removed by this pass so a just-committed warm remains available for restart.
func (s *DiskStore) Prune(maxEntries int, maxBytes int64, keepKey string) error {
	return s.PruneContext(context.Background(), maxEntries, maxBytes, keepKey)
}

// PruneContext bounds retained records oldest-first and observes cancellation.
func (s *DiskStore) PruneContext(ctx context.Context, maxEntries int, maxBytes int64, keepKey string) error {
	if ctx == nil {
		ctx = context.Background()
	}
	if s == nil {
		return fmt.Errorf("l3kv: prune nil disk store")
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	entries, err := os.ReadDir(s.dir)
	if err != nil {
		return fmt.Errorf("l3kv: read store dir %s: %w", s.dir, err)
	}
	type record struct {
		name string
		size int64
		mod  int64
	}
	var records []record
	var total int64
	for _, entry := range entries {
		if err := ctx.Err(); err != nil {
			return err
		}
		if strings.HasPrefix(entry.Name(), ".l3kv-") && !entry.IsDir() {
			if info, infoErr := entry.Info(); infoErr == nil && time.Since(info.ModTime()) > 24*time.Hour {
				if removeErr := os.Remove(s.path(entry.Name())); removeErr != nil && !os.IsNotExist(removeErr) {
					return fmt.Errorf("l3kv: prune stale temp %s: %w", entry.Name(), removeErr)
				}
			}
			continue
		}
		if entry.IsDir() || !validKey(entry.Name()) {
			continue
		}
		info, infoErr := entry.Info()
		if infoErr != nil {
			return fmt.Errorf("l3kv: stat record %s: %w", entry.Name(), infoErr)
		}
		if !info.Mode().IsRegular() {
			continue
		}
		records = append(records, record{name: entry.Name(), size: info.Size(), mod: info.ModTime().UnixNano()})
		total += info.Size()
	}
	sort.Slice(records, func(i, j int) bool {
		if records[i].mod == records[j].mod {
			return records[i].name < records[j].name
		}
		return records[i].mod < records[j].mod
	})
	remaining := len(records)
	for _, record := range records {
		if err := ctx.Err(); err != nil {
			return err
		}
		overEntries := maxEntries > 0 && remaining > maxEntries
		overBytes := maxBytes > 0 && total > maxBytes
		if !overEntries && !overBytes {
			break
		}
		if record.name == keepKey {
			continue
		}
		if err := os.Remove(s.path(record.name)); err != nil && !os.IsNotExist(err) {
			return fmt.Errorf("l3kv: prune record %s: %w", record.name, err)
		}
		total -= record.size
		remaining--
	}
	return nil
}

// atomicWrite writes b to final via a temp file that is fsync'd and atomically
// renamed into place — the rename is the durability commit. Mirrors
// internal/blobfs writeBlob's crash-safe shape.
func atomicWrite(final string, b []byte) error {
	dir := filepath.Dir(final)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return fmt.Errorf("l3kv: shard dir %s: %w", dir, err)
	}
	tmp, err := os.CreateTemp(dir, ".l3kv-*")
	if err != nil {
		return fmt.Errorf("l3kv: temp file in %s: %w", dir, err)
	}
	name := tmp.Name()
	if _, err := tmp.Write(b); err != nil {
		return abortTmp(tmp, name, "write", err)
	}
	if err := tmp.Sync(); err != nil {
		return abortTmp(tmp, name, "fsync", err)
	}
	if err := tmp.Close(); err != nil {
		os.Remove(name)
		return fmt.Errorf("l3kv: close %s: %w", name, err)
	}
	if err := os.Rename(name, final); err != nil {
		os.Remove(name)
		return fmt.Errorf("l3kv: commit %s: %w", final, err)
	}
	return nil
}

// abortTmp discards the half-written temp file — close it, unlink it — and wraps err
// with the step that failed. Shared by atomicWrite's Write and Sync failure paths,
// which differ only in the verb they name; `verb` carries each site's own wording
// ("write" / "fsync") so the returned messages stay byte-identical to before.
func abortTmp(tmp *os.File, name, verb string, err error) error {
	tmp.Close()
	os.Remove(name)
	return fmt.Errorf("l3kv: %s %s: %w", verb, name, err)
}

// memStore is a process-lifetime, in-memory Store — the S0 stand-in the seam study
// calls for. It is durable only within a process (no restart survival); the
// witness suite uses diskStore for the restart-survival and tamper cases.
type memStore struct {
	mu sync.Mutex
	m  map[string][]byte
}

func newMemStore() *memStore { return &memStore{m: map[string][]byte{}} }

func (s *memStore) Put(_ context.Context, key string, payload []byte) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.m[key] = append([]byte(nil), payload...)
	return nil
}

func (s *memStore) Get(_ context.Context, key string) ([]byte, bool, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	b, ok := s.m[key]
	if !ok {
		return nil, false, nil
	}
	return append([]byte(nil), b...), true, nil
}
