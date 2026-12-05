package model

import (
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"net"
	"os"
	"sync"
)

type distOp byte

const (
	opAllReduceSum  distOp = 1
	opAllGather     distOp = 2
	opBroadcast     distOp = 3
	opTransportCtrl distOp = 6
)

func (o distOp) String() string {
	switch o {
	case opAllReduceSum:
		return "AllReduceSum"
	case opAllGather:
		return "AllGather"
	case opBroadcast:
		return "Broadcast"
	case opTransportCtrl:
		return "TransportCtrl"
	default:
		return fmt.Sprintf("distOp(%d)", byte(o))
	}
}

type DistComm struct {
	rank    int
	size    int
	workers []net.Conn // rank 0 only: len==size, workers[0]==nil (self), workers[r] for r>=1
	coord   net.Conn   // rank r>0 only: the connection to the coordinator

	// pendingMu guards pending: frames a DistTransport link reader already claimed
	// off the wire, held here so the collective read paths observe them in arrival
	// order before touching the wire again. Empty when no transport wraps the group.
	pendingMu   sync.Mutex
	pendingCond *sync.Cond
	pending     map[net.Conn]*connPending
}

type connPending struct {
	frames [][]byte
	pumped bool
	closed bool
	err    error
}

// Rank returns this handle's rank in [0,Size).
func (g *DistComm) Rank() int { return g.rank }

// Size returns the number of ranks in the group.
func (g *DistComm) Size() int { return g.size }

func Coordinate(ln net.Listener, size int) (*DistComm, error) {
	if size < 1 {
		return nil, fmt.Errorf("model: Coordinate size = %d, want >= 1", size)
	}
	g := &DistComm{rank: 0, size: size, workers: make([]net.Conn, size)}
	for i := 1; i < size; i++ {
		conn, err := ln.Accept()
		if err != nil {
			g.Close()
			return nil, fmt.Errorf("model: Coordinate accept worker %d/%d: %w", i, size-1, err)
		}
		var hb [4]byte
		if _, err := io.ReadFull(conn, hb[:]); err != nil {
			conn.Close()
			g.Close()
			return nil, fmt.Errorf("model: Coordinate read rank announce: %w", err)
		}
		r := int(binary.LittleEndian.Uint32(hb[:]))
		if r < 1 || r >= size {
			conn.Close()
			g.Close()
			return nil, fmt.Errorf("model: Coordinate worker announced rank %d, want [1,%d)", r, size)
		}
		if g.workers[r] != nil {
			conn.Close()
			g.Close()
			return nil, fmt.Errorf("model: Coordinate rank %d announced twice", r)
		}
		g.workers[r] = conn
	}
	return g, nil
}

func Join(conn net.Conn, rank, size int) (*DistComm, error) {
	if size < 2 {
		return nil, fmt.Errorf("model: Join size = %d, want >= 2 (rank 0 coordinates)", size)
	}
	if rank < 1 || rank >= size {
		return nil, fmt.Errorf("model: Join rank = %d, want [1,%d)", rank, size)
	}
	if conn == nil {
		return nil, fmt.Errorf("model: Join got a nil connection")
	}
	var hb [4]byte
	binary.LittleEndian.PutUint32(hb[:], uint32(rank))
	if _, err := conn.Write(hb[:]); err != nil {
		return nil, fmt.Errorf("model: Join announce rank %d: %w", rank, err)
	}
	return &DistComm{rank: rank, size: size, coord: conn}, nil
}

func (g *DistComm) linkConn(peer int) net.Conn {
	if peer < 0 || peer >= g.size || peer == g.rank {
		return nil
	}
	if g.rank == 0 {
		return g.workers[peer]
	}
	if peer == 0 {
		return g.coord
	}
	return nil
}

func (g *DistComm) ensurePendingLocked(conn net.Conn) *connPending {
	if g.pendingCond == nil {
		g.pendingCond = sync.NewCond(&g.pendingMu)
	}
	if g.pending == nil {
		g.pending = make(map[net.Conn]*connPending)
	}
	cp := g.pending[conn]
	if cp == nil {
		cp = &connPending{}
		g.pending[conn] = cp
	}
	return cp
}

func (g *DistComm) attachPump(conn net.Conn) {
	g.pendingMu.Lock()
	cp := g.ensurePendingLocked(conn)
	cp.pumped = true
	cp.closed = false
	cp.err = nil
	g.pendingMu.Unlock()
}

func (g *DistComm) enqueuePending(conn net.Conn, frame []byte) {
	g.pendingMu.Lock()
	cp := g.ensurePendingLocked(conn)
	cp.frames = append(cp.frames, frame)
	g.pendingCond.Broadcast()
	g.pendingMu.Unlock()
}

func (g *DistComm) failPending(conn net.Conn, err error) {
	g.pendingMu.Lock()
	cp := g.ensurePendingLocked(conn)
	cp.closed = true
	cp.err = err
	g.pendingCond.Broadcast()
	g.pendingMu.Unlock()
}

func (g *DistComm) readFrameAny(conn net.Conn) ([]byte, error) {
	g.pendingMu.Lock()
	cp := g.pending[conn]
	if cp != nil {
		for len(cp.frames) == 0 && cp.pumped && !cp.closed {
			g.pendingCond.Wait()
		}
		if len(cp.frames) > 0 {
			frame := cp.frames[0]
			cp.frames = cp.frames[1:]
			g.pendingMu.Unlock()
			return frame, nil
		}
		if cp.closed {
			err := cp.err
			if err == nil {
				err = io.EOF
			}
			g.pendingMu.Unlock()
			return nil, err
		}
	}
	g.pendingMu.Unlock()
	return readFrame(conn)
}

func (g *DistComm) Close() error {
	var first error
	if g.rank == 0 {
		for r, c := range g.workers {
			if c == nil {
				continue
			}
			if err := c.Close(); err != nil && first == nil {
				first = err
			}
			g.workers[r] = nil
		}
	} else if g.coord != nil {
		first = g.coord.Close()
		g.coord = nil
	}
	return first
}

func (g *DistComm) AllReduceSum(myPart []float32) ([]float32, error) {
	if g.size == 1 {
		return LocalCollective{}.AllReduceSum([][]float32{myPart})
	}
	if g.rank == 0 {
		return g.coordinate(opAllReduceSum, myPart, TPPlan{})
	}
	return g.worker(opAllReduceSum, myPart)
}

func (g *DistComm) AllGather(myPart []float32, plan TPPlan) ([]float32, error) {
	if g.size == 1 {
		return LocalCollective{}.AllGather([][]float32{myPart}, plan)
	}
	if g.rank == 0 {
		return g.coordinate(opAllGather, myPart, plan)
	}
	return g.worker(opAllGather, myPart)
}

func (g *DistComm) BroadcastFromRoot(payload []byte) ([]byte, error) {
	if g.size == 1 {
		return payload, nil
	}
	if g.rank == 0 {
		return g.broadcastCoordinate(payload)
	}
	return g.broadcastWorker()
}

func (g *DistComm) broadcastCoordinate(payload []byte) ([]byte, error) {
	var gatherErr error
	for r := 1; r < g.size; r++ {
		gotOp, _, err := readRequestRaw(g, g.workers[r])
		if err != nil {
			if gatherErr == nil {
				gatherErr = fmt.Errorf("model: Broadcast read rank %d announce: %w", r, err)
			}
			continue
		}
		if gotOp != opBroadcast && gatherErr == nil {
			gatherErr = fmt.Errorf("model: rank %d called %s but coordinator is running %s (process-group desync)", r, gotOp, opBroadcast)
		}
	}
	err := gatherErr
	for r := 1; r < g.size; r++ {
		if g.workers[r] == nil {
			continue
		}
		if werr := writeResponseRaw(g.workers[r], payload, err); werr != nil && err == nil {
			err = fmt.Errorf("model: write broadcast response to rank %d: %w", r, werr)
		}
	}
	if err != nil {
		return nil, err
	}
	return payload, nil
}

func (g *DistComm) broadcastWorker() ([]byte, error) {
	if err := writeRequestRaw(g.coord, opBroadcast, nil); err != nil {
		return nil, fmt.Errorf("model: rank %d send %s announce: %w", g.rank, opBroadcast, err)
	}
	out, err := readResponseRaw(g, g.coord)
	if err != nil {
		return nil, fmt.Errorf("model: rank %d recv %s response: %w", g.rank, opBroadcast, err)
	}
	return out, nil
}

func (g *DistComm) coordinate(op distOp, myPart []float32, plan TPPlan) ([]float32, error) {
	parts := make([][]float32, g.size)
	parts[0] = myPart
	var gatherErr error
	for r := 1; r < g.size; r++ {
		gotOp, part, err := readRequest(g, g.workers[r])
		if err != nil {
			if gatherErr == nil {
				gatherErr = fmt.Errorf("model: AllReduce/AllGather read rank %d request: %w", r, err)
			}
			continue
		}
		if gotOp != op {
			if gatherErr == nil {
				gatherErr = fmt.Errorf("model: rank %d called %s but coordinator is running %s (process-group desync)", r, gotOp, op)
			}
			continue
		}
		parts[r] = part
	}

	var result []float32
	err := gatherErr
	if err == nil {
		switch op {
		case opAllReduceSum:
			result, err = LocalCollective{}.AllReduceSum(parts)
		case opAllGather:
			result, err = LocalCollective{}.AllGather(parts, plan)
		default:
			err = fmt.Errorf("model: coordinator got unknown op %s", op)
		}
	}

	for r := 1; r < g.size; r++ {
		if g.workers[r] == nil {
			continue
		}
		if werr := writeResponse(g.workers[r], result, err); werr != nil && err == nil {
			err = fmt.Errorf("model: write response to rank %d: %w", r, werr)
		}
	}
	if err != nil {
		return nil, err
	}
	return result, nil
}

func (g *DistComm) worker(op distOp, myPart []float32) ([]float32, error) {
	if err := writeRequest(g.coord, op, myPart); err != nil {
		return nil, fmt.Errorf("model: rank %d send %s request: %w", g.rank, op, err)
	}
	out, err := readResponse(g, g.coord)
	if err != nil {
		return nil, fmt.Errorf("model: rank %d recv %s response: %w", g.rank, op, err)
	}
	return out, nil
}

const (
	statusOK  byte = 0
	statusErr byte = 1
)

// encodeF32 serializes a float32 vector as [count:4 LE][count words via Float32bits].
func encodeF32(v []float32) []byte {
	buf := make([]byte, 4+len(v)*4)
	binary.LittleEndian.PutUint32(buf[0:4], uint32(len(v)))
	off := 4
	for _, f := range v {
		binary.LittleEndian.PutUint32(buf[off:off+4], math.Float32bits(f))
		off += 4
	}
	return buf
}

func decodeF32(b []byte) ([]float32, int, error) {
	if len(b) < 4 {
		return nil, 0, fmt.Errorf("model: dist vector header %d bytes, want >= 4", len(b))
	}
	n := int(binary.LittleEndian.Uint32(b[0:4]))
	if n < 0 || n > (len(b)-4)/4 {
		return nil, 0, fmt.Errorf("model: dist vector claims %d words but only %d bytes after header", n, len(b)-4)
	}
	v := make([]float32, n)
	off := 4
	for i := 0; i < n; i++ {
		v[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[off : off+4]))
		off += 4
	}
	return v, 4 + n*4, nil
}

// writeRequest frames an op-tagged request carrying the rank's part.
func writeRequest(conn net.Conn, op distOp, v []float32) error {
	payload := append([]byte{byte(op)}, encodeF32(v)...)
	return writeFrame(conn, payload)
}

// readRequest decodes a frame written by writeRequest.
func readRequest(g *DistComm, conn net.Conn) (distOp, []float32, error) {
	payload, err := g.readFrameAny(conn)
	if err != nil {
		return 0, nil, err
	}
	if len(payload) < 1 {
		return 0, nil, fmt.Errorf("model: dist request frame is empty")
	}
	v, _, err := decodeF32(payload[1:])
	if err != nil {
		return 0, nil, err
	}
	return distOp(payload[0]), v, nil
}

func writeResponse(conn net.Conn, result []float32, opErr error) error {
	if opErr != nil {
		return writeFrame(conn, append([]byte{statusErr}, []byte(opErr.Error())...))
	}
	return writeFrame(conn, append([]byte{statusOK}, encodeF32(result)...))
}

func readResponse(g *DistComm, conn net.Conn) ([]float32, error) {
	payload, err := g.readFrameAny(conn)
	if err != nil {
		return nil, err
	}
	if len(payload) < 1 {
		return nil, fmt.Errorf("model: dist response frame is empty")
	}
	switch payload[0] {
	case statusErr:
		return nil, fmt.Errorf("model: coordinator refused the collective: %s", string(payload[1:]))
	case statusOK:
		v, _, err := decodeF32(payload[1:])
		return v, err
	default:
		return nil, fmt.Errorf("model: dist response status byte = %d, want 0(ok)/1(err)", payload[0])
	}
}

func writeRequestRaw(conn net.Conn, op distOp, payload []byte) error {
	return writeFrame(conn, append([]byte{byte(op)}, payload...))
}

// readRequestRaw decodes a frame written by writeRequestRaw.
func readRequestRaw(g *DistComm, conn net.Conn) (distOp, []byte, error) {
	payload, err := g.readFrameAny(conn)
	if err != nil {
		return 0, nil, err
	}
	if len(payload) < 1 {
		return 0, nil, fmt.Errorf("model: dist request frame is empty")
	}
	return distOp(payload[0]), payload[1:], nil
}

func writeResponseRaw(conn net.Conn, result []byte, opErr error) error {
	if opErr != nil {
		return writeFrame(conn, append([]byte{statusErr}, []byte(opErr.Error())...))
	}
	return writeFrame(conn, append([]byte{statusOK}, result...))
}

func readResponseRaw(g *DistComm, conn net.Conn) ([]byte, error) {
	payload, err := g.readFrameAny(conn)
	if err != nil {
		return nil, err
	}
	if len(payload) < 1 {
		return nil, fmt.Errorf("model: dist response frame is empty")
	}
	switch payload[0] {
	case statusErr:
		return nil, fmt.Errorf("model: coordinator refused the collective: %s", string(payload[1:]))
	case statusOK:
		return payload[1:], nil
	default:
		return nil, fmt.Errorf("model: dist response status byte = %d, want 0(ok)/1(err)", payload[0])
	}
}

type distCommCollective struct{ g *DistComm }

func NewDistCommCollective(g *DistComm) Collective {
	if os.Getenv("FAK_MODEL_DIST_TRANSPORT") == "1" && g != nil {
		if t := NewDistTransport(g); t != nil {
			_ = t.Close()
		}
	}
	return distCommCollective{g: g}
}

func (d distCommCollective) AllReduceSum(parts [][]float32) ([]float32, error) {
	if len(parts) != 1 {
		return nil, fmt.Errorf("model: distCommCollective.AllReduceSum expects this rank's single part, got %d (a distributed collective holds only its own part)", len(parts))
	}
	return d.g.AllReduceSum(parts[0])
}

func (d distCommCollective) AllGather(parts [][]float32, p TPPlan) ([]float32, error) {
	return nil, fmt.Errorf("model: distCommCollective does not implement AllGather (expert-parallel reduces [H] partials through AllReduceSum, it never gathers expert bands)")
}

// distCommCollective is a drop-in for the model Collective seam.
var _ Collective = distCommCollective{}
