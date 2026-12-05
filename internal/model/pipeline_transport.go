package model

import (
	"encoding/binary"
	"fmt"
	"io"
	"net"
)

type TCPTransport struct {
	conn net.Conn
}

// NewTCPTransport wraps an established connection as a StageTransport.
func NewTCPTransport(conn net.Conn) *TCPTransport {
	return &TCPTransport{conn: conn}
}

func (t *TCPTransport) Send(hidden [][]float32, nextLo, dstStage int) ([][]float32, int, error) {
	if t.conn == nil {
		return nil, 0, fmt.Errorf("model: TCPTransport stage %d has no connection", dstStage)
	}
	payload, err := MarshalHidden(hidden, nextLo)
	if err != nil {
		return nil, 0, fmt.Errorf("model: TCPTransport marshal into stage %d: %w", dstStage, err)
	}
	if err := writeFrame(t.conn, payload); err != nil {
		return nil, 0, fmt.Errorf("model: TCPTransport send into stage %d: %w", dstStage, err)
	}
	reply, err := readFrame(t.conn)
	if err != nil {
		return nil, 0, fmt.Errorf("model: TCPTransport recv into stage %d: %w", dstStage, err)
	}
	recv, gotLo, err := UnmarshalHidden(reply)
	if err != nil {
		return nil, 0, fmt.Errorf("model: TCPTransport unmarshal into stage %d: %w", dstStage, err)
	}
	return recv, gotLo, nil
}

func writeFrame(w io.Writer, payload []byte) error {
	var hdr [4]byte
	binary.LittleEndian.PutUint32(hdr[:], uint32(len(payload)))
	if _, err := w.Write(hdr[:]); err != nil {
		return err
	}
	if len(payload) > 0 {
		if _, err := w.Write(payload); err != nil {
			return err
		}
	}
	return nil
}

func readFrame(r io.Reader) ([]byte, error) {
	var hdr [4]byte
	if _, err := io.ReadFull(r, hdr[:]); err != nil {
		return nil, err
	}
	n := binary.LittleEndian.Uint32(hdr[:])
	buf := make([]byte, n)
	if n > 0 {
		if _, err := io.ReadFull(r, buf); err != nil {
			return nil, err
		}
	}
	return buf, nil
}

func EchoFrames(conn net.Conn) error {
	for {
		frame, err := readFrame(conn)
		if err != nil {
			if err == io.EOF {
				return nil
			}
			return err
		}
		if err := writeFrame(conn, frame); err != nil {
			return err
		}
	}
}

const replyResumeLayer = -1

func ServeBand(conn net.Conn, stage PipelineStage, downstream StageTransport) error {
	if conn == nil {
		return fmt.Errorf("model: ServeBand stage [%d,%d) has no connection", stage.Spec.Lo, stage.Spec.Hi)
	}
	if stage.Model == nil {
		return fmt.Errorf("model: ServeBand stage [%d,%d) has nil model", stage.Spec.Lo, stage.Spec.Hi)
	}
	for {
		frame, err := readFrame(conn)
		if err != nil {
			if err == io.EOF {
				return nil
			}
			return fmt.Errorf("model: ServeBand stage [%d,%d) recv: %w", stage.Spec.Lo, stage.Spec.Hi, err)
		}
		hidden, lo, err := UnmarshalHidden(frame)
		if err != nil {
			return fmt.Errorf("model: ServeBand stage [%d,%d) unmarshal: %w", stage.Spec.Lo, stage.Spec.Hi, err)
		}
		if lo != stage.Spec.Lo {
			return fmt.Errorf("model: ServeBand frame resumes at layer %d but stage band starts at %d", lo, stage.Spec.Lo)
		}
		out, logits, err := stage.Model.ForwardBand(hidden, stage.Spec.Lo, stage.Spec.Hi, stage.Spec.Last)
		if err != nil {
			return fmt.Errorf("model: ServeBand stage [%d,%d) ForwardBand: %w", stage.Spec.Lo, stage.Spec.Hi, err)
		}
		var reply []byte
		if stage.Spec.Last {
			reply, err = MarshalHidden(logits, replyResumeLayer)
			if err != nil {
				return fmt.Errorf("model: ServeBand stage [%d,%d) marshal logits: %w", stage.Spec.Lo, stage.Spec.Hi, err)
			}
		} else {
			if downstream == nil {
				return fmt.Errorf("model: ServeBand interior stage [%d,%d) has no downstream transport", stage.Spec.Lo, stage.Spec.Hi)
			}
			recv, gotLo, derr := downstream.Send(out, stage.Spec.Hi, stage.Spec.Hi)
			if derr != nil {
				return fmt.Errorf("model: ServeBand stage [%d,%d) downstream: %w", stage.Spec.Lo, stage.Spec.Hi, derr)
			}
			reply, err = MarshalHidden(recv, gotLo)
			if err != nil {
				return fmt.Errorf("model: ServeBand stage [%d,%d) relay marshal: %w", stage.Spec.Lo, stage.Spec.Hi, err)
			}
		}
		if err := writeFrame(conn, reply); err != nil {
			return fmt.Errorf("model: ServeBand stage [%d,%d) reply: %w", stage.Spec.Lo, stage.Spec.Hi, err)
		}
	}
}

func RunPipelineAcrossWorkers(ids []int, first PipelineStage, downstream StageTransport) ([][]float32, error) {
	if first.Model == nil {
		return nil, fmt.Errorf("model: RunPipelineAcrossWorkers first stage has nil model")
	}
	if !first.Spec.First {
		return nil, fmt.Errorf("model: RunPipelineAcrossWorkers first stage band [%d,%d) is not marked First", first.Spec.Lo, first.Spec.Hi)
	}
	x := first.Model.embedBand(ids)
	hidden, logits, err := first.Model.ForwardBand(x, first.Spec.Lo, first.Spec.Hi, first.Spec.Last)
	if err != nil {
		return nil, fmt.Errorf("model: RunPipelineAcrossWorkers first band [%d,%d): %w", first.Spec.Lo, first.Spec.Hi, err)
	}
	if first.Spec.Last {
		return logits, nil // degenerate single-stage pipeline: nothing crosses the wire
	}
	if downstream == nil {
		return nil, fmt.Errorf("model: RunPipelineAcrossWorkers multi-stage run needs a downstream transport")
	}
	recv, _, err := downstream.Send(hidden, first.Spec.Hi, 1)
	if err != nil {
		return nil, fmt.Errorf("model: RunPipelineAcrossWorkers handoff to stage 1: %w", err)
	}
	return recv, nil // recv is the last stage's logits, relayed up the worker chain
}
