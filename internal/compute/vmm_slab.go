package compute

import (
	"net"
	"unsafe"
)

type VMMSlabBackend interface {
	VMMAvailable() bool
	VMMGranularity() int64
	CreateVMMSlab(bytes int64) (base unsafe.Pointer, alignedBytes int64, exportFD int, err error)
	ImportVMMSlab(exportFD int, alignedBytes int64) (base unsafe.Pointer, err error)
	ReleaseVMMSlab(base unsafe.Pointer, alignedBytes int64) error
	CopyToVMMSlab(dst unsafe.Pointer, src []byte) error
	NewSlabTensor(ptr unsafe.Pointer, n int, scales unsafe.Pointer, scalesN int, shape []int, dt Dtype, lo Layout, q *QuantSpec) Tensor
}

type SlabDMABackend interface {
	AllocPinnedSlab(bytes int64) (unsafe.Pointer, error)
	FreePinnedSlab(ptr unsafe.Pointer)
	H2DSlabMultiStream(dstSlab, pinnedHostSlab unsafe.Pointer, bytes int64, streams int) error
}

func SendVMMSlabFD(conn *net.UnixConn, fd int, meta []byte) error {
	return sendVMMSlabFD(conn, fd, meta)
}

func RecvVMMSlabFD(conn *net.UnixConn) (fd int, meta []byte, err error) {
	return recvVMMSlabFD(conn)
}
