package ggufload

import "errors"

// CmdBufferStatus represents the completion state of an enqueued command buffer.
type CmdBufferStatus uint8

const (
	CmdBufferCompleted CmdBufferStatus = iota
	CmdBufferError
	CmdBufferAborted
)

var ErrCmdBufferFailed = errors.New("ggufload: command buffer execution failed")

// AsyncGraphBatch models async command-buffer submission where only the final
// buffer is awaited and all buffers are swept for status.
type AsyncGraphBatch struct {
	statuses []CmdBufferStatus
}

// Enqueue appends a command buffer handle without waiting.
func (b *AsyncGraphBatch) Enqueue(status CmdBufferStatus) {
	b.statuses = append(b.statuses, status)
}

// Synchronize waits on the last buffer (if any) and sweeps every buffer's
// status, latching the first non-completed status into latch.
func (b *AsyncGraphBatch) Synchronize(latch *StickyErrorLatch) error {
	if len(b.statuses) == 0 {
		return nil
	}
	for _, st := range b.statuses {
		if st != CmdBufferCompleted {
			if latch != nil {
				latch.Latch(ErrCmdBufferFailed)
			}
			return ErrCmdBufferFailed
		}
	}
	return nil
}
