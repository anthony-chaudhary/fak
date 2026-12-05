package model

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"io"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
)

const V41EngramEncodingQ2K = "q2_k"

const V41EngramEncodingQ4K = "q4_k"

const V41EngramEncodingIQ4NL = "iq4_nl"

const (
	v41EngramDigestFlat       = "sha256"
	v41EngramDigestTreePrefix = "sha256t1-"
	v41EngramEncodingRows     = "rows"

	v41EngramTreeDomain     = "fak.v41.engram.tree1\x00"
	v41EngramTreeLeaf       = 1 << 20
	v41EngramTreeMaxWorkers = 16

	v41EngramQ2KEncodedRowBytes = 84
)

var v41EngramEncodedRowBytes = map[string]int{
	V41EngramEncodingQ2K:   v41EngramQ2KEncodedRowBytes,
	V41EngramEncodingQ4K:   144,
	V41EngramEncodingIQ4NL: 144,
}

type V41EngramEncodedRows interface {
	V41EngramEncodedRows(start, count int) (r io.ReaderAt, offset, size int64, encoding string, err error)
}

func v41EngramParseDigest(digest string) (string, string, error) {
	d := strings.ToLower(strings.TrimSpace(digest))
	i := strings.LastIndexByte(d, ':')
	if i < 0 {
		return "", "", fmt.Errorf("binding digest %q names no scheme", digest)
	}
	scheme, sum := d[:i], d[i+1:]
	if scheme != v41EngramDigestFlat {
		enc, ok := strings.CutPrefix(scheme, v41EngramDigestTreePrefix)
		if _, known := v41EngramEncodedRowBytes[enc]; !ok || (enc != v41EngramEncodingRows && !known) {
			return "", "", fmt.Errorf("binding digest %q names no known scheme", digest)
		}
	}
	if len(sum) != sha256.Size*2 {
		return "", "", fmt.Errorf("binding digest %q is not a sha256 content address", digest)
	}
	if _, err := hex.DecodeString(sum); err != nil {
		return "", "", fmt.Errorf("binding digest %q is not hex", digest)
	}
	return d, scheme, nil
}

func v41EngramEncodedExtent(reader io.ReaderAt, binding V41EngramArtifactBinding, rowBytes int) (r io.ReaderAt, offset, size int64, encoding string, ok bool, err error) {
	enc, ok := reader.(V41EngramEncodedRows)
	if !ok {
		return nil, 0, 0, "", false, nil
	}
	if binding.Offset%int64(rowBytes) != 0 {
		return nil, 0, 0, "", true, fmt.Errorf("binding offset %d is not row-aligned (%d bytes)", binding.Offset, rowBytes)
	}
	r, offset, size, encoding, err = enc.V41EngramEncodedRows(int(binding.Offset/int64(rowBytes)), binding.Rows)
	if err != nil {
		return nil, 0, 0, "", true, err
	}
	per, known := v41EngramEncodedRowBytes[encoding]
	if !known {
		return nil, 0, 0, "", true, fmt.Errorf("encoded rows name unknown encoding %q", encoding)
	}
	if r == nil || offset < 0 || size != int64(binding.Rows)*int64(per) {
		return nil, 0, 0, "", true, fmt.Errorf("encoded %s extent offset=%d size=%d is not %d rows * %d bytes", encoding, offset, size, binding.Rows, per)
	}
	return r, offset, size, encoding, true, nil
}

func v41EngramAcquireDigest(reader io.ReaderAt, binding V41EngramArtifactBinding, rowBytes int) (string, error) {
	r, off, size, encoding, ok, err := v41EngramEncodedExtent(reader, binding, rowBytes)
	if err != nil {
		return "", err
	}
	if !ok {
		r, off, size, encoding = reader, binding.Offset, binding.Size, v41EngramEncodingRows
	}
	return v41EngramTreeDigest(r, off, size, encoding, v41EngramTreeWorkers(size))
}

func v41EngramBindingDigest(reader io.ReaderAt, binding V41EngramArtifactBinding, scheme string, rowBytes int) (string, error) {
	if scheme == v41EngramDigestFlat {
		return v41EngramDigestExtent(reader, binding.Offset, binding.Size)
	}
	want := strings.TrimPrefix(scheme, v41EngramDigestTreePrefix)
	if want == v41EngramEncodingRows {
		return v41EngramTreeDigest(reader, binding.Offset, binding.Size, want, v41EngramTreeWorkers(binding.Size))
	}
	r, off, size, encoding, ok, err := v41EngramEncodedExtent(reader, binding, rowBytes)
	if err != nil {
		return "", err
	}
	if !ok || encoding != want {
		return "", fmt.Errorf("binding digest scheme %s needs %s-encoded rows; reader names %q", scheme, want, encoding)
	}
	return v41EngramTreeDigest(r, off, size, encoding, v41EngramTreeWorkers(size))
}

func v41EngramTreeWorkers(size int64) int {
	leaves := (size + v41EngramTreeLeaf - 1) / v41EngramTreeLeaf
	w := runtime.GOMAXPROCS(0)
	if w > v41EngramTreeMaxWorkers {
		w = v41EngramTreeMaxWorkers
	}
	if int64(w) > leaves {
		w = int(leaves)
	}
	if w < 1 {
		w = 1
	}
	return w
}

func v41EngramTreeDigest(reader io.ReaderAt, offset, size int64, encoding string, workers int) (string, error) {
	if size <= 0 {
		return "", fmt.Errorf("extent size %d must be positive", size)
	}
	leaves := (size + v41EngramTreeLeaf - 1) / v41EngramTreeLeaf
	if workers < 1 {
		workers = 1
	}
	if int64(workers) > leaves {
		workers = int(leaves)
	}
	sums := make([][sha256.Size]byte, leaves)
	var (
		next    atomic.Int64
		failed  atomic.Bool
		mu      sync.Mutex
		errLeaf int64 = -1
		leafErr error
		wg      sync.WaitGroup
	)
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			buf := make([]byte, v41EngramTreeLeaf)
			for !failed.Load() {
				k := next.Add(1) - 1
				if k >= leaves {
					return
				}
				at := offset + k*v41EngramTreeLeaf
				n := size - k*v41EngramTreeLeaf
				if n > v41EngramTreeLeaf {
					n = v41EngramTreeLeaf
				}
				got, err := reader.ReadAt(buf[:n], at)
				if int64(got) != n {
					if err == nil {
						err = io.ErrUnexpectedEOF
					}
					mu.Lock()
					if errLeaf < 0 || k < errLeaf {
						errLeaf, leafErr = k, fmt.Errorf("hashing extent at offset %d: read %d want %d: %w", at, got, n, err)
					}
					mu.Unlock()
					failed.Store(true)
					return
				}
				sums[k] = sha256.Sum256(buf[:n])
			}
		}()
	}
	wg.Wait()
	if leafErr != nil {
		return "", leafErr
	}
	root := sha256.New()
	root.Write([]byte(v41EngramTreeDomain))
	root.Write([]byte(encoding))
	var hdr [17]byte
	binary.LittleEndian.PutUint64(hdr[1:9], uint64(size))
	binary.LittleEndian.PutUint64(hdr[9:], uint64(v41EngramTreeLeaf))
	root.Write(hdr[:])
	for i := range sums {
		root.Write(sums[i][:])
	}
	return v41EngramDigestTreePrefix + encoding + ":" + hex.EncodeToString(root.Sum(nil)), nil
}
