package model

import (
	"fmt"
	"io"
	"strings"
)

type V41EngramArtifactBinding struct {
	Shard    string
	Offset   int64
	Size     int64
	Rows     int
	Digest   string
	RowBytes int
}

func (b V41EngramArtifactBinding) rowWidth() (int, error) {
	rb := b.RowBytes
	if rb == 0 {
		rb = V41EngramPackedRowBytes
	}
	if rb != V41EngramPackedRowBytes && rb != V41EngramF32RowBytes {
		return 0, fmt.Errorf("binding row width %d is not a supported Engram row width (%d packed, %d f32)",
			b.RowBytes, V41EngramPackedRowBytes, V41EngramF32RowBytes)
	}
	return rb, nil
}

func (b V41EngramArtifactBinding) validate() (digest, scheme string, err error) {
	if err := b.validateExtent(); err != nil {
		return "", "", err
	}
	return v41EngramParseDigest(b.Digest)
}

func (b V41EngramArtifactBinding) validateExtent() error {
	if strings.TrimSpace(b.Shard) == "" {
		return fmt.Errorf("binding declares no shard name")
	}
	rowBytes, err := b.rowWidth()
	if err != nil {
		return err
	}
	if b.Offset < 0 || b.Size <= 0 || b.Rows <= 0 {
		return fmt.Errorf("binding extent offset=%d size=%d rows=%d", b.Offset, b.Size, b.Rows)
	}
	if b.Size != int64(b.Rows)*int64(rowBytes) {
		return fmt.Errorf("binding size=%d is not rows=%d * %d bytes", b.Size, b.Rows, rowBytes)
	}
	return nil
}

func (b V41EngramArtifactBinding) HostTableExtent() (int64, error) {
	if err := b.validateExtent(); err != nil {
		return 0, err
	}
	return b.Size, nil
}

func v41EngramDigestExtent(reader io.ReaderAt, offset, size int64) (string, error) {
	return v41EngramDigestExtentWorkers(reader, offset, size, v41EngramDigestWorkers(size))
}

func NewV41VerifiedEngramRowSource(reader io.ReaderAt, shard V41EngramShard, binding V41EngramArtifactBinding) (V41EngramRowSource, error) {
	want, scheme, err := binding.validate()
	if err != nil {
		return nil, &V41EngramStreamError{Kind: V41EngramStreamGeometry, Row: -1, Shard: shard.ID,
			Err: fmt.Errorf("invalid artifact binding: %w", err)}
	}
	base, rowBytes, err := v41BoundEngramBase(reader, shard, binding)
	if err != nil {
		return nil, err
	}
	observed, err := v41EngramBindingDigest(reader, binding, scheme, rowBytes)
	if err != nil {
		return nil, &V41EngramStreamError{Kind: V41EngramStreamBindingMismatch, Row: -1, Shard: shard.ID,
			Err: fmt.Errorf("cannot verify shard bytes: %w", err)}
	}
	if observed != want {
		return nil, &V41EngramStreamError{Kind: V41EngramStreamBindingMismatch, Row: -1, Shard: shard.ID,
			Err: fmt.Errorf("shard bytes digest %s does not match bound artifact %s", observed, binding.Digest)}
	}
	return &v41VerifiedEngramRowSource{inner: base, binding: binding, rowBytes: rowBytes, encoded: v41EngramBoundEncoded(reader, want)}, nil
}

func v41BoundEngramBase(reader io.ReaderAt, shard V41EngramShard, binding V41EngramArtifactBinding) (V41EngramRowSource, int, error) {
	rowBytes, _ := binding.rowWidth()
	base, err := newV41PreparedEngramRowSource(reader, shard, rowBytes)
	if err != nil {
		return nil, 0, err
	}
	if shard.ID != binding.Shard || shard.Offset != binding.Offset || shard.Size != binding.Size || shard.Rows != binding.Rows {
		return nil, 0, &V41EngramStreamError{Kind: V41EngramStreamShardMismatch, Row: -1, Shard: shard.ID,
			Err: fmt.Errorf("observed extent name=%q offset=%d size=%d rows=%d does not match binding name=%q offset=%d size=%d rows=%d",
				shard.ID, shard.Offset, shard.Size, shard.Rows, binding.Shard, binding.Offset, binding.Size, binding.Rows)}
	}
	return base, rowBytes, nil
}

func NewV41VerifiedPackedEngramRowSource(reader io.ReaderAt, shard V41EngramShard, binding V41EngramArtifactBinding) (V41EngramRowSource, error) {
	return NewV41VerifiedEngramRowSource(reader, shard, binding)
}

type v41VerifiedEngramRowSource struct {
	inner    V41EngramRowSource
	binding  V41EngramArtifactBinding
	rowBytes int
	encoded  V41EngramEncodedRows
}

func (s *v41VerifiedEngramRowSource) RowBytes() int { return s.rowBytes }

func (s *v41VerifiedEngramRowSource) ReadRows(start, count int, dst []byte) (int, error) {
	return s.inner.ReadRows(start, count, dst)
}

func V41EngramBinding(src V41EngramRowSource) (V41EngramArtifactBinding, bool) {
	if v, ok := src.(*v41VerifiedEngramRowSource); ok {
		return v.binding, true
	}
	return V41EngramArtifactBinding{}, false
}
