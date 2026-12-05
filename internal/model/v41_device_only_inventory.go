package model

import (
	"errors"
	"fmt"
	"strings"
)

var errV41DeviceOnlyHostOp = errors.New("model: V4.1 forward op runs on host under device-only policy")

type v41HostOp struct {
	name string
	site string
}

type v41DeviceOnlyHostOpError struct {
	ops []v41HostOp
}

func (e *v41DeviceOnlyHostOpError) Error() string {
	if e == nil || len(e.ops) == 0 {
		return errV41DeviceOnlyHostOp.Error()
	}
	names := make([]string, len(e.ops))
	for i, op := range e.ops {
		names[i] = op.name + " (" + op.site + ")"
	}
	return fmt.Sprintf("%v: %s", errV41DeviceOnlyHostOp, strings.Join(names, ", "))
}

func (e *v41DeviceOnlyHostOpError) Is(target error) bool { return target == errV41DeviceOnlyHostOp }

var v41DeviceOnlyHostOps = []v41HostOp{}

func v41DeviceOnlyRefusal() error {
	if len(v41DeviceOnlyHostOps) == 0 {
		return nil
	}
	return &v41DeviceOnlyHostOpError{ops: append([]v41HostOp(nil), v41DeviceOnlyHostOps...)}
}
