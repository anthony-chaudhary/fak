//go:build linux

package compute

import (
	"encoding/binary"
	"fmt"
	"io"
	"net"
	"syscall"
)

func sendVMMSlabFD(conn *net.UnixConn, fd int, meta []byte) error {
	var hdr [4]byte
	binary.LittleEndian.PutUint32(hdr[:], uint32(len(meta)))
	rights := syscall.UnixRights(fd)
	n, oobn, err := conn.WriteMsgUnix(hdr[:], rights, nil)
	if err != nil {
		return err
	}
	if n != 4 || oobn != len(rights) {
		return fmt.Errorf("sendVMMSlabFD: short write (%d/%d)", n, oobn)
	}
	if len(meta) > 0 {
		if _, err := conn.Write(meta); err != nil {
			return err
		}
	}
	return nil
}

func recvVMMSlabFD(conn *net.UnixConn) (int, []byte, error) {
	var hdr [4]byte
	oob := make([]byte, syscall.CmsgSpace(4))
	n, oobn, _, _, err := conn.ReadMsgUnix(hdr[:], oob)
	if err != nil {
		return -1, nil, err
	}
	if n != 4 {
		return -1, nil, fmt.Errorf("recvVMMSlabFD: short header %d", n)
	}
	scms, err := syscall.ParseSocketControlMessage(oob[:oobn])
	if err != nil {
		return -1, nil, err
	}
	var fd = -1
	for _, scm := range scms {
		fds, err := syscall.ParseUnixRights(&scm)
		if err == nil && len(fds) > 0 {
			fd = fds[0]
			break
		}
	}
	if fd < 0 {
		return -1, nil, fmt.Errorf("recvVMMSlabFD: missing SCM_RIGHTS fd")
	}
	metaLen := int(binary.LittleEndian.Uint32(hdr[:]))
	meta := make([]byte, metaLen)
	if metaLen > 0 {
		if _, err := io.ReadFull(conn, meta); err != nil {
			syscall.Close(fd)
			return -1, nil, err
		}
	}
	return fd, meta, nil
}
