//go:build !linux

package compute

import (
	"fmt"
	"net"
)

func sendVMMSlabFD(_ *net.UnixConn, _ int, _ []byte) error {
	return fmt.Errorf("vmm slab fd passing requires linux")
}

func recvVMMSlabFD(_ *net.UnixConn) (int, []byte, error) {
	return -1, nil, fmt.Errorf("vmm slab fd passing requires linux")
}
