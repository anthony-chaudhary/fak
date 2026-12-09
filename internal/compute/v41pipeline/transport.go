package v41pipeline

import (
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"net"
	"sync"
	"time"
)

const (
	ProtocolVersion    uint16 = 1
	maxFrameBytes             = 64 << 20
	actHeaderBytes            = 32
	handshakeFixedSize        = 2 + 32 + 1 + 4*8 + 32 + 32 + 2
)

type frameOp byte

const (
	opHandshake       frameOp = 1
	opHandshakeAck    frameOp = 2
	opHandshakeReject frameOp = 3
	opActivation      frameOp = 4
	opShutdown        frameOp = 5
	opError           frameOp = 6
)

var (
	ErrHandshakeMismatch = errors.New("v41pipeline: peer handshake mismatch")
	ErrPipelineShutdown  = errors.New("v41pipeline: pipeline shutdown")
	ErrStageFailed       = errors.New("v41pipeline: remote stage failed")
	ErrCorruptFrame      = errors.New("v41pipeline: corrupt wire frame")
)

type HandshakeSpec struct {
	Version            uint16
	ModelSHA256        [32]byte
	QuantID            string
	WireDType          WireDType
	TotalStages        int
	SenderStage        int
	ReceiverStage      int
	SenderStartLayer   int
	SenderEndLayer     int
	ReceiverStartLayer int
	ReceiverEndLayer   int
	HiddenDim          int
	MHCStreams         int
	EngramDigest       [32]byte
	PlanDigest         [32]byte
	RequireEngram      bool
}

func LinkHandshakeSpec(plan PipelineStagePlan, senderStage, receiverStage int, requireEngram bool) (HandshakeSpec, error) {
	pp := len(plan.Stages)
	if pp < 1 {
		return HandshakeSpec{}, fmt.Errorf("%w: empty plan", ErrInvalidStageConfig)
	}
	if !plan.WireDType.Valid() {
		return HandshakeSpec{}, fmt.Errorf("%w: %d", ErrUnsupportedDType, plan.WireDType)
	}
	if requireEngram && plan.EngramDigest == ([32]byte{}) {
		return HandshakeSpec{}, fmt.Errorf("%w: empty engram digest", ErrMissingEngramShard)
	}
	spec := HandshakeSpec{
		Version:       ProtocolVersion,
		ModelSHA256:   plan.ModelSHA256,
		QuantID:       plan.QuantID,
		WireDType:     plan.WireDType,
		TotalStages:   pp,
		SenderStage:   senderStage,
		ReceiverStage: receiverStage,
		HiddenDim:     plan.HiddenDim,
		MHCStreams:    plan.MHCStreams,
		EngramDigest:  plan.EngramDigest,
		PlanDigest:    plan.PlanDigest,
		RequireEngram: requireEngram,
	}
	switch {
	case senderStage == -1 && receiverStage == 0:
		spec.SenderStartLayer = 0
		spec.SenderEndLayer = 0
		spec.ReceiverStartLayer = plan.Stages[0].StartLayer
		spec.ReceiverEndLayer = plan.Stages[0].EndLayer
	case senderStage == pp-1 && receiverStage == pp:
		spec.SenderStartLayer = plan.Stages[pp-1].StartLayer
		spec.SenderEndLayer = plan.Stages[pp-1].EndLayer
		spec.ReceiverStartLayer = plan.NumLayers
		spec.ReceiverEndLayer = plan.NumLayers
	case senderStage >= 0 && receiverStage == senderStage+1 && receiverStage < pp:
		spec.SenderStartLayer = plan.Stages[senderStage].StartLayer
		spec.SenderEndLayer = plan.Stages[senderStage].EndLayer
		spec.ReceiverStartLayer = plan.Stages[receiverStage].StartLayer
		spec.ReceiverEndLayer = plan.Stages[receiverStage].EndLayer
	default:
		return HandshakeSpec{}, fmt.Errorf("%w: non-adjacent link %d -> %d for pp=%d", ErrHandshakeMismatch, senderStage, receiverStage, pp)
	}
	if spec.SenderEndLayer != spec.ReceiverStartLayer {
		return HandshakeSpec{}, fmt.Errorf("%w: layer discontinuity sender_end=%d receiver_start=%d", ErrHandshakeMismatch, spec.SenderEndLayer, spec.ReceiverStartLayer)
	}
	return spec, nil
}

func (h HandshakeSpec) ValidateAgainst(expected HandshakeSpec) error {
	if h.Version != ProtocolVersion || h.Version != expected.Version {
		return fmt.Errorf("%w: protocol version %d != %d", ErrHandshakeMismatch, h.Version, expected.Version)
	}
	if !h.WireDType.Valid() {
		return fmt.Errorf("%w: %d", ErrUnsupportedDType, h.WireDType)
	}
	if expected.RequireEngram && h.EngramDigest == ([32]byte{}) {
		return fmt.Errorf("%w: peer reported empty engram digest", ErrMissingEngramShard)
	}
	if h.ModelSHA256 != expected.ModelSHA256 {
		return fmt.Errorf("%w: model sha256 mismatch", ErrHandshakeMismatch)
	}
	if h.QuantID != expected.QuantID {
		return fmt.Errorf("%w: quant %q != %q", ErrHandshakeMismatch, h.QuantID, expected.QuantID)
	}
	if h.WireDType != expected.WireDType {
		return fmt.Errorf("%w: dtype %s != %s", ErrHandshakeMismatch, h.WireDType, expected.WireDType)
	}
	if h.TotalStages != expected.TotalStages || h.SenderStage != expected.SenderStage || h.ReceiverStage != expected.ReceiverStage {
		return fmt.Errorf("%w: stage topology (%d->%d/%d) != (%d->%d/%d)",
			ErrHandshakeMismatch, h.SenderStage, h.ReceiverStage, h.TotalStages,
			expected.SenderStage, expected.ReceiverStage, expected.TotalStages)
	}
	if h.SenderStartLayer != expected.SenderStartLayer || h.SenderEndLayer != expected.SenderEndLayer ||
		h.ReceiverStartLayer != expected.ReceiverStartLayer || h.ReceiverEndLayer != expected.ReceiverEndLayer {
		return fmt.Errorf("%w: layer range ([%d,%d)->[%d,%d)) != ([%d,%d)->[%d,%d))",
			ErrHandshakeMismatch, h.SenderStartLayer, h.SenderEndLayer, h.ReceiverStartLayer, h.ReceiverEndLayer,
			expected.SenderStartLayer, expected.SenderEndLayer, expected.ReceiverStartLayer, expected.ReceiverEndLayer)
	}
	if h.HiddenDim != expected.HiddenDim || h.MHCStreams != expected.MHCStreams {
		return fmt.Errorf("%w: shape (%dx%d) != (%dx%d)",
			ErrHandshakeMismatch, h.HiddenDim, h.MHCStreams, expected.HiddenDim, expected.MHCStreams)
	}
	if h.EngramDigest != expected.EngramDigest {
		return fmt.Errorf("%w: engram digest mismatch", ErrHandshakeMismatch)
	}
	if h.PlanDigest != expected.PlanDigest {
		return fmt.Errorf("%w: plan digest mismatch", ErrHandshakeMismatch)
	}
	return nil
}

func encodeHandshake(h HandshakeSpec) []byte {
	qBytes := []byte(h.QuantID)
	buf := make([]byte, handshakeFixedSize+len(qBytes))
	off := 0
	binary.LittleEndian.PutUint16(buf[off:off+2], h.Version)
	off += 2
	copy(buf[off:off+32], h.ModelSHA256[:])
	off += 32
	buf[off] = byte(h.WireDType)
	off++
	binary.LittleEndian.PutUint32(buf[off:off+4], uint32(h.TotalStages))
	off += 4
	binary.LittleEndian.PutUint32(buf[off:off+4], uint32(int32(h.SenderStage)))
	off += 4
	binary.LittleEndian.PutUint32(buf[off:off+4], uint32(int32(h.ReceiverStage)))
	off += 4
	binary.LittleEndian.PutUint32(buf[off:off+4], uint32(h.SenderStartLayer))
	off += 4
	binary.LittleEndian.PutUint32(buf[off:off+4], uint32(h.SenderEndLayer))
	off += 4
	binary.LittleEndian.PutUint32(buf[off:off+4], uint32(h.ReceiverStartLayer))
	off += 4
	binary.LittleEndian.PutUint32(buf[off:off+4], uint32(h.ReceiverEndLayer))
	off += 4
	binary.LittleEndian.PutUint32(buf[off:off+4], uint32(h.HiddenDim))
	off += 4
	binary.LittleEndian.PutUint16(buf[off:off+2], uint16(h.MHCStreams))
	off += 2
	copy(buf[off:off+32], h.EngramDigest[:])
	off += 32
	copy(buf[off:off+32], h.PlanDigest[:])
	off += 32
	copy(buf[off:], qBytes)
	return buf
}

func decodeHandshake(b []byte) (HandshakeSpec, error) {
	if len(b) < handshakeFixedSize {
		return HandshakeSpec{}, fmt.Errorf("%w: short handshake %d", ErrCorruptFrame, len(b))
	}
	var h HandshakeSpec
	off := 0
	h.Version = binary.LittleEndian.Uint16(b[off : off+2])
	off += 2
	copy(h.ModelSHA256[:], b[off:off+32])
	off += 32
	h.WireDType = WireDType(b[off])
	off++
	h.TotalStages = int(int32(binary.LittleEndian.Uint32(b[off : off+4])))
	off += 4
	h.SenderStage = int(int32(binary.LittleEndian.Uint32(b[off : off+4])))
	off += 4
	h.ReceiverStage = int(int32(binary.LittleEndian.Uint32(b[off : off+4])))
	off += 4
	h.SenderStartLayer = int(binary.LittleEndian.Uint32(b[off : off+4]))
	off += 4
	h.SenderEndLayer = int(binary.LittleEndian.Uint32(b[off : off+4]))
	off += 4
	h.ReceiverStartLayer = int(binary.LittleEndian.Uint32(b[off : off+4]))
	off += 4
	h.ReceiverEndLayer = int(binary.LittleEndian.Uint32(b[off : off+4]))
	off += 4
	h.HiddenDim = int(binary.LittleEndian.Uint32(b[off : off+4]))
	off += 4
	h.MHCStreams = int(binary.LittleEndian.Uint16(b[off : off+2]))
	off += 2
	copy(h.EngramDigest[:], b[off:off+32])
	off += 32
	copy(h.PlanDigest[:], b[off:off+32])
	off += 32
	h.QuantID = string(bytes.Clone(b[off:]))
	return h, nil
}

type ActivationPacket struct {
	SeqID        uint64
	MicroBatchID uint32
	TokenPos     uint32
	NumTokens    uint32
	HiddenDim    uint32
	MHCStreams   uint16
	DType        WireDType
	Flags        uint8
	Data         []float32
}

func (p *ActivationPacket) ElemCount() int {
	return int(p.NumTokens) * int(p.HiddenDim) * int(p.MHCStreams)
}

type PacketPool struct {
	elemCap int
	pool    sync.Pool
}

func NewPacketPool(elemCap int) *PacketPool {
	pp := &PacketPool{elemCap: elemCap}
	pp.pool.New = func() any {
		return &ActivationPacket{Data: make([]float32, elemCap)}
	}
	return pp
}

func (p *PacketPool) Get(elemCount int) *ActivationPacket {
	pkt := p.pool.Get().(*ActivationPacket)
	if cap(pkt.Data) < elemCount {
		pkt.Data = make([]float32, elemCount)
	} else {
		pkt.Data = pkt.Data[:elemCount]
	}
	return pkt
}

func (p *PacketPool) Put(pkt *ActivationPacket) {
	if pkt == nil {
		return
	}
	pkt.SeqID = 0
	pkt.MicroBatchID = 0
	pkt.TokenPos = 0
	pkt.NumTokens = 0
	pkt.Flags = 0
	p.pool.Put(pkt)
}

type StageTransport struct {
	conn net.Conn
	spec HandshakeSpec

	sendMu  sync.Mutex
	sendBuf []byte

	recvMu  sync.Mutex
	recvHdr [5]byte
	recvBuf []byte
}

func setTCPNoDelay(conn net.Conn) {
	if tc, ok := conn.(*net.TCPConn); ok {
		_ = tc.SetNoDelay(true)
		_ = tc.SetKeepAlive(true)
	}
}

func DialStageTransport(ctx context.Context, addr string, localSpec HandshakeSpec) (*StageTransport, error) {
	if !localSpec.WireDType.Valid() {
		return nil, fmt.Errorf("%w: %d", ErrUnsupportedDType, localSpec.WireDType)
	}
	if localSpec.RequireEngram && localSpec.EngramDigest == ([32]byte{}) {
		return nil, fmt.Errorf("%w: missing engram digest on dial", ErrMissingEngramShard)
	}
	var dialer net.Dialer
	conn, err := dialer.DialContext(ctx, "tcp", addr)
	if err != nil {
		return nil, err
	}
	setTCPNoDelay(conn)
	t, err := clientHandshake(conn, localSpec)
	if err != nil {
		_ = conn.Close()
		return nil, err
	}
	return t, nil
}

func AcceptStageTransport(ln net.Listener, expectedSpec HandshakeSpec, timeout time.Duration) (*StageTransport, error) {
	if !expectedSpec.WireDType.Valid() {
		return nil, fmt.Errorf("%w: %d", ErrUnsupportedDType, expectedSpec.WireDType)
	}
	if expectedSpec.RequireEngram && expectedSpec.EngramDigest == ([32]byte{}) {
		return nil, fmt.Errorf("%w: missing engram digest on accept", ErrMissingEngramShard)
	}
	conn, err := ln.Accept()
	if err != nil {
		return nil, err
	}
	setTCPNoDelay(conn)
	if timeout > 0 {
		_ = conn.SetDeadline(time.Now().Add(timeout))
	}
	t, err := serverHandshake(conn, expectedSpec)
	if err != nil {
		_ = conn.Close()
		return nil, err
	}
	if timeout > 0 {
		_ = conn.SetDeadline(time.Time{})
	}
	return t, nil
}

func clientHandshake(conn net.Conn, spec HandshakeSpec) (*StageTransport, error) {
	body := encodeHandshake(spec)
	if err := writeControlFrame(conn, opHandshake, body); err != nil {
		return nil, err
	}
	op, resp, err := readControlFrame(conn)
	if err != nil {
		return nil, err
	}
	switch op {
	case opHandshakeAck:
		peerSpec, err := decodeHandshake(resp)
		if err != nil {
			return nil, err
		}
		if err := peerSpec.ValidateAgainst(spec); err != nil {
			return nil, err
		}
		return newStageTransport(conn, spec), nil
	case opHandshakeReject:
		return nil, fmt.Errorf("%w: peer rejected handshake: %s", ErrHandshakeMismatch, string(resp))
	default:
		return nil, fmt.Errorf("%w: unexpected handshake reply op %d", ErrCorruptFrame, op)
	}
}

func serverHandshake(conn net.Conn, expected HandshakeSpec) (*StageTransport, error) {
	op, req, err := readControlFrame(conn)
	if err != nil {
		return nil, err
	}
	if op != opHandshake {
		_ = writeControlFrame(conn, opHandshakeReject, []byte("expected handshake frame"))
		return nil, fmt.Errorf("%w: expected handshake op, got %d", ErrCorruptFrame, op)
	}
	peerSpec, err := decodeHandshake(req)
	if err != nil {
		_ = writeControlFrame(conn, opHandshakeReject, []byte(err.Error()))
		return nil, err
	}
	if err := peerSpec.ValidateAgainst(expected); err != nil {
		_ = writeControlFrame(conn, opHandshakeReject, []byte(err.Error()))
		return nil, err
	}
	if err := writeControlFrame(conn, opHandshakeAck, encodeHandshake(expected)); err != nil {
		return nil, err
	}
	return newStageTransport(conn, expected), nil
}

func newStageTransport(conn net.Conn, spec HandshakeSpec) *StageTransport {
	elemCount := spec.HiddenDim * spec.MHCStreams
	if elemCount < 1 {
		elemCount = 1
	}
	payloadBytes, err := EncodedActivationBytes(spec.WireDType, elemCount)
	if err != nil || payloadBytes < 1024 {
		payloadBytes = 1024
	}
	bufCap := 5 + actHeaderBytes + payloadBytes
	return &StageTransport{
		conn:    conn,
		spec:    spec,
		sendBuf: make([]byte, bufCap),
		recvBuf: make([]byte, actHeaderBytes+payloadBytes),
	}
}

func (t *StageTransport) Spec() HandshakeSpec {
	return t.spec
}

func (t *StageTransport) SendActivation(pkt *ActivationPacket) error {
	dtype := pkt.DType
	if dtype == 0 {
		dtype = t.spec.WireDType
	}
	if dtype != t.spec.WireDType {
		return fmt.Errorf("%w: packet dtype %s != link dtype %s", ErrUnsupportedDType, dtype, t.spec.WireDType)
	}
	elemCount := pkt.ElemCount()
	if elemCount < 0 || elemCount > len(pkt.Data) {
		return fmt.Errorf("%w: elemCount=%d data=%d", ErrCorruptFrame, elemCount, len(pkt.Data))
	}
	payloadLen, err := EncodedActivationBytes(dtype, elemCount)
	if err != nil {
		return err
	}
	frameLen := 1 + actHeaderBytes + payloadLen
	if frameLen > maxFrameBytes {
		return fmt.Errorf("%w: frame length %d exceeds max %d", ErrCorruptFrame, frameLen, maxFrameBytes)
	}

	t.sendMu.Lock()
	defer t.sendMu.Unlock()

	totalLen := 4 + frameLen
	if cap(t.sendBuf) < totalLen {
		t.sendBuf = make([]byte, totalLen)
	}
	buf := t.sendBuf[:totalLen]
	binary.LittleEndian.PutUint32(buf[0:4], uint32(frameLen))
	buf[4] = byte(opActivation)
	hdr := buf[5 : 5+actHeaderBytes]
	binary.LittleEndian.PutUint64(hdr[0:8], pkt.SeqID)
	binary.LittleEndian.PutUint32(hdr[8:12], pkt.MicroBatchID)
	binary.LittleEndian.PutUint32(hdr[12:16], pkt.TokenPos)
	binary.LittleEndian.PutUint32(hdr[16:20], pkt.NumTokens)
	binary.LittleEndian.PutUint32(hdr[20:24], pkt.HiddenDim)
	binary.LittleEndian.PutUint16(hdr[24:26], pkt.MHCStreams)
	hdr[26] = byte(dtype)
	hdr[27] = pkt.Flags
	binary.LittleEndian.PutUint32(hdr[28:32], uint32(payloadLen))

	if _, err := EncodeActivationsInto(buf[5+actHeaderBytes:totalLen], pkt.Data[:elemCount], dtype); err != nil {
		return err
	}
	return writeFull(t.conn, buf)
}

func (t *StageTransport) RecvActivationInto(pkt *ActivationPacket) error {
	t.recvMu.Lock()
	defer t.recvMu.Unlock()

	if _, err := io.ReadFull(t.conn, t.recvHdr[:]); err != nil {
		return err
	}
	frameLen := int(binary.LittleEndian.Uint32(t.recvHdr[0:4]))
	if frameLen < 1 || frameLen > maxFrameBytes {
		return fmt.Errorf("%w: invalid frame len %d", ErrCorruptFrame, frameLen)
	}
	op := frameOp(t.recvHdr[4])
	bodyLen := frameLen - 1

	if cap(t.recvBuf) < bodyLen {
		t.recvBuf = make([]byte, bodyLen)
	}
	body := t.recvBuf[:bodyLen]
	if bodyLen > 0 {
		if _, err := io.ReadFull(t.conn, body); err != nil {
			return err
		}
	}

	switch op {
	case opActivation:
		if bodyLen < actHeaderBytes {
			return fmt.Errorf("%w: short activation header %d", ErrCorruptFrame, bodyLen)
		}
		pkt.SeqID = binary.LittleEndian.Uint64(body[0:8])
		pkt.MicroBatchID = binary.LittleEndian.Uint32(body[8:12])
		pkt.TokenPos = binary.LittleEndian.Uint32(body[12:16])
		pkt.NumTokens = binary.LittleEndian.Uint32(body[16:20])
		pkt.HiddenDim = binary.LittleEndian.Uint32(body[20:24])
		pkt.MHCStreams = binary.LittleEndian.Uint16(body[24:26])
		pkt.DType = WireDType(body[26])
		pkt.Flags = body[27]
		payloadLen := int(binary.LittleEndian.Uint32(body[28:32]))
		if pkt.DType != t.spec.WireDType {
			return fmt.Errorf("%w: wire dtype %s != link dtype %s", ErrUnsupportedDType, pkt.DType, t.spec.WireDType)
		}
		if payloadLen != bodyLen-actHeaderBytes {
			return fmt.Errorf("%w: payloadLen %d != body %d", ErrCorruptFrame, payloadLen, bodyLen-actHeaderBytes)
		}
		elemCount := pkt.ElemCount()
		if cap(pkt.Data) < elemCount {
			pkt.Data = make([]float32, elemCount)
		}
		pkt.Data = pkt.Data[:elemCount]
		return DecodeActivationsInto(pkt.Data, body[actHeaderBytes:actHeaderBytes+payloadLen], pkt.DType, elemCount)
	case opShutdown:
		return ErrPipelineShutdown
	case opError:
		return fmt.Errorf("%w: %s", ErrStageFailed, string(body))
	default:
		return fmt.Errorf("%w: unexpected frame op %d", ErrCorruptFrame, op)
	}
}

func (t *StageTransport) SendShutdown() error {
	t.sendMu.Lock()
	defer t.sendMu.Unlock()
	var hdr [5]byte
	binary.LittleEndian.PutUint32(hdr[0:4], 1)
	hdr[4] = byte(opShutdown)
	return writeFull(t.conn, hdr[:])
}

func (t *StageTransport) SendError(msg string) error {
	t.sendMu.Lock()
	defer t.sendMu.Unlock()
	return writeControlFrame(t.conn, opError, []byte(msg))
}

func (t *StageTransport) Close() error {
	if t == nil || t.conn == nil {
		return nil
	}
	return t.conn.Close()
}

func writeControlFrame(conn net.Conn, op frameOp, body []byte) error {
	frameLen := 1 + len(body)
	if frameLen > maxFrameBytes {
		return fmt.Errorf("%w: control frame %d exceeds max", ErrCorruptFrame, frameLen)
	}
	buf := make([]byte, 4+frameLen)
	binary.LittleEndian.PutUint32(buf[0:4], uint32(frameLen))
	buf[4] = byte(op)
	copy(buf[5:], body)
	return writeFull(conn, buf)
}

func readControlFrame(conn net.Conn) (frameOp, []byte, error) {
	var hdr [5]byte
	if _, err := io.ReadFull(conn, hdr[:]); err != nil {
		return 0, nil, err
	}
	frameLen := int(binary.LittleEndian.Uint32(hdr[0:4]))
	if frameLen < 1 || frameLen > maxFrameBytes {
		return 0, nil, fmt.Errorf("%w: control frame len %d", ErrCorruptFrame, frameLen)
	}
	op := frameOp(hdr[4])
	body := make([]byte, frameLen-1)
	if len(body) > 0 {
		if _, err := io.ReadFull(conn, body); err != nil {
			return 0, nil, err
		}
	}
	return op, body, nil
}

func writeFull(w io.Writer, buf []byte) error {
	for len(buf) > 0 {
		n, err := w.Write(buf)
		if err != nil {
			return err
		}
		buf = buf[n:]
	}
	return nil
}
