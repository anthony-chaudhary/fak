package v41pipeline

import (
	"context"
	"errors"
	"fmt"
	"net"
	"sync"
	"time"
)

type StageFunc func(ctx context.Context, slice StageSlice, in *ActivationPacket, out []float32) error

type MicroBatchInput struct {
	SeqID        uint64
	MicroBatchID uint32
	TokenPos     uint32
	NumTokens    uint32
	Data         []float32
}

type MicroBatchOutput struct {
	SeqID        uint64
	MicroBatchID uint32
	TokenPos     uint32
	NumTokens    uint32
	Data         []float32
}

type StageWorker struct {
	slice      StageSlice
	upstream   *StageTransport
	downstream *StageTransport
	pool       *PacketPool
	fn         StageFunc
	queueDepth int
}

func NewStageWorker(slice StageSlice, upstream, downstream *StageTransport, pool *PacketPool, fn StageFunc, queueDepth int) *StageWorker {
	if queueDepth < 1 {
		queueDepth = 4
	}
	if pool == nil {
		elemCap := upstream.Spec().HiddenDim * upstream.Spec().MHCStreams
		if elemCap < 1 {
			elemCap = 1
		}
		pool = NewPacketPool(elemCap)
	}
	return &StageWorker{
		slice:      slice,
		upstream:   upstream,
		downstream: downstream,
		pool:       pool,
		fn:         fn,
		queueDepth: queueDepth,
	}
}

func (w *StageWorker) Run(ctx context.Context) error {
	runCtx, cancel := context.WithCancel(ctx)
	defer cancel()

	computeCh := make(chan *ActivationPacket, w.queueDepth)
	sendCh := make(chan *ActivationPacket, w.queueDepth)

	var (
		errMu    sync.Mutex
		firstErr error
	)
	recordErr := func(err error) {
		if err == nil {
			return
		}
		errMu.Lock()
		if firstErr == nil {
			firstErr = err
			cancel()
			_ = w.upstream.Close()
		}
		errMu.Unlock()
	}

	var wg sync.WaitGroup
	wg.Add(3)

	go func() {
		defer wg.Done()
		defer close(computeCh)
		elemCap := w.upstream.Spec().HiddenDim * w.upstream.Spec().MHCStreams
		for {
			pkt := w.pool.Get(elemCap)
			err := w.upstream.RecvActivationInto(pkt)
			if err != nil {
				w.pool.Put(pkt)
				if errors.Is(err, ErrPipelineShutdown) {
					return
				}
				recordErr(err)
				_ = w.downstream.SendError(fmt.Sprintf("stage %d recv: %v", w.slice.StageIndex, err))
				return
			}
			select {
			case computeCh <- pkt:
			case <-runCtx.Done():
				w.pool.Put(pkt)
				return
			}
		}
	}()

	go func() {
		defer wg.Done()
		defer close(sendCh)
		for inPkt := range computeCh {
			if runCtx.Err() != nil {
				w.pool.Put(inPkt)
				continue
			}
			elemCount := inPkt.ElemCount()
			outPkt := w.pool.Get(elemCount)
			outPkt.SeqID = inPkt.SeqID
			outPkt.MicroBatchID = inPkt.MicroBatchID
			outPkt.TokenPos = inPkt.TokenPos
			outPkt.NumTokens = inPkt.NumTokens
			outPkt.HiddenDim = inPkt.HiddenDim
			outPkt.MHCStreams = inPkt.MHCStreams
			outPkt.DType = inPkt.DType
			outPkt.Flags = inPkt.Flags

			err := w.fn(runCtx, w.slice, inPkt, outPkt.Data[:elemCount])
			w.pool.Put(inPkt)
			if err != nil {
				w.pool.Put(outPkt)
				recordErr(err)
				_ = w.downstream.SendError(fmt.Sprintf("stage %d compute: %v", w.slice.StageIndex, err))
				return
			}
			select {
			case sendCh <- outPkt:
			case <-runCtx.Done():
				w.pool.Put(outPkt)
				return
			}
		}
	}()

	go func() {
		defer wg.Done()
		for outPkt := range sendCh {
			if runCtx.Err() != nil {
				w.pool.Put(outPkt)
				continue
			}
			err := w.downstream.SendActivation(outPkt)
			w.pool.Put(outPkt)
			if err != nil {
				recordErr(err)
				return
			}
		}
		errMu.Lock()
		hadErr := firstErr != nil
		errMu.Unlock()
		if !hadErr {
			_ = w.downstream.SendShutdown()
		} else {
			_ = w.downstream.Close()
		}
	}()

	wg.Wait()
	return firstErr
}

type PipelineCoordinator struct {
	plan     PipelineStagePlan
	toFirst  *StageTransport
	fromLast *StageTransport
	pool     *PacketPool
	mu       sync.Mutex
	closed   bool
	faulted  bool
}

func NewPipelineCoordinator(plan PipelineStagePlan, toFirst, fromLast *StageTransport) *PipelineCoordinator {
	elemCap := plan.HiddenDim * plan.MHCStreams
	if elemCap < 1 {
		elemCap = 1
	}
	return &PipelineCoordinator{
		plan:     plan,
		toFirst:  toFirst,
		fromLast: fromLast,
		pool:     NewPacketPool(elemCap),
	}
}

func (c *PipelineCoordinator) RunSingleInto(ctx context.Context, in *ActivationPacket, out *ActivationPacket) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed {
		return ErrPipelineShutdown
	}
	if err := c.toFirst.SendActivation(in); err != nil {
		c.faulted = true
		return err
	}
	if err := c.fromLast.RecvActivationInto(out); err != nil {
		c.faulted = true
		return err
	}
	return nil
}

func (c *PipelineCoordinator) RunSingle(ctx context.Context, in MicroBatchInput) (MicroBatchOutput, error) {
	outs, err := c.RunBatch(ctx, []MicroBatchInput{in})
	if err != nil {
		return MicroBatchOutput{}, err
	}
	return outs[0], nil
}

func (c *PipelineCoordinator) RunBatch(ctx context.Context, inputs []MicroBatchInput) ([]MicroBatchOutput, error) {
	if len(inputs) == 0 {
		return nil, nil
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed {
		return nil, ErrPipelineShutdown
	}

	bCount := len(inputs)
	indexByID := make(map[uint32]int, bCount)
	for i, in := range inputs {
		if in.NumTokens < 1 {
			return nil, fmt.Errorf("%w: micro-batch %d has num_tokens=%d", ErrInvalidStageConfig, i, in.NumTokens)
		}
		need := int(in.NumTokens) * c.plan.HiddenDim * c.plan.MHCStreams
		if len(in.Data) != need {
			return nil, fmt.Errorf("%w: micro-batch %d data len %d != expected %d", ErrInvalidStageConfig, i, len(in.Data), need)
		}
		if _, dup := indexByID[in.MicroBatchID]; dup {
			return nil, fmt.Errorf("%w: duplicate micro_batch_id %d", ErrInvalidStageConfig, in.MicroBatchID)
		}
		indexByID[in.MicroBatchID] = i
	}

	sendErrCh := make(chan error, 1)
	go func() {
		var pkt ActivationPacket
		pkt.HiddenDim = uint32(c.plan.HiddenDim)
		pkt.MHCStreams = uint16(c.plan.MHCStreams)
		pkt.DType = c.plan.WireDType
		for _, in := range inputs {
			if err := ctx.Err(); err != nil {
				sendErrCh <- err
				return
			}
			pkt.SeqID = in.SeqID
			pkt.MicroBatchID = in.MicroBatchID
			pkt.TokenPos = in.TokenPos
			pkt.NumTokens = in.NumTokens
			pkt.Data = in.Data
			if err := c.toFirst.SendActivation(&pkt); err != nil {
				sendErrCh <- err
				return
			}
		}
		sendErrCh <- nil
	}()

	outputs := make([]MicroBatchOutput, bCount)
	seen := make([]bool, bCount)
	elemCap := c.plan.HiddenDim * c.plan.MHCStreams
	recvPkt := c.pool.Get(elemCap)
	defer c.pool.Put(recvPkt)

	var recvErr error
	for received := 0; received < bCount; received++ {
		if err := c.fromLast.RecvActivationInto(recvPkt); err != nil {
			recvErr = err
			break
		}
		idx, ok := indexByID[recvPkt.MicroBatchID]
		if !ok {
			recvErr = fmt.Errorf("%w: unexpected micro_batch_id %d", ErrCorruptFrame, recvPkt.MicroBatchID)
			break
		}
		if seen[idx] {
			recvErr = fmt.Errorf("%w: duplicate micro_batch_id %d in response", ErrCorruptFrame, recvPkt.MicroBatchID)
			break
		}
		if recvPkt.SeqID != inputs[idx].SeqID {
			recvErr = fmt.Errorf("%w: seq_id mismatch got %d want %d", ErrCorruptFrame, recvPkt.SeqID, inputs[idx].SeqID)
			break
		}
		seen[idx] = true
		outData := make([]float32, len(recvPkt.Data))
		copy(outData, recvPkt.Data)
		outputs[idx] = MicroBatchOutput{
			SeqID:        recvPkt.SeqID,
			MicroBatchID: recvPkt.MicroBatchID,
			TokenPos:     recvPkt.TokenPos,
			NumTokens:    recvPkt.NumTokens,
			Data:         outData,
		}
	}

	sendErr := <-sendErrCh
	if recvErr != nil {
		c.faulted = true
		return nil, recvErr
	}
	if sendErr != nil {
		c.faulted = true
		return nil, sendErr
	}
	return outputs, nil
}

func (c *PipelineCoordinator) Shutdown() error {
	c.mu.Lock()
	if c.closed {
		c.mu.Unlock()
		return nil
	}
	c.closed = true
	faulted := c.faulted
	c.mu.Unlock()

	if faulted {
		closeErr1 := c.toFirst.Close()
		closeErr2 := c.fromLast.Close()
		if closeErr1 != nil {
			return closeErr1
		}
		return closeErr2
	}

	sendErr := c.toFirst.SendShutdown()
	var sink ActivationPacket
	recvErr := c.fromLast.RecvActivationInto(&sink)
	if errors.Is(recvErr, ErrPipelineShutdown) {
		recvErr = nil
	}
	closeErr1 := c.toFirst.Close()
	closeErr2 := c.fromLast.Close()
	if sendErr != nil {
		return sendErr
	}
	if recvErr != nil {
		return recvErr
	}
	if closeErr1 != nil {
		return closeErr1
	}
	return closeErr2
}

type LoopbackCluster struct {
	Coordinator *PipelineCoordinator
	Plan        PipelineStagePlan
	listeners   []net.Listener
	transports  []*StageTransport
	workerWG    sync.WaitGroup
	workerErrs  []error
	closeOnce   sync.Once
}

func StartLoopbackCluster(ctx context.Context, plan PipelineStagePlan, requireEngram bool, queueDepth int, fn StageFunc) (*LoopbackCluster, error) {
	pp := len(plan.Stages)
	if pp < 1 {
		return nil, fmt.Errorf("%w: empty plan", ErrInvalidStageConfig)
	}

	listeners := make([]net.Listener, pp+1)
	for i := 0; i <= pp; i++ {
		ln, err := net.Listen("tcp", "127.0.0.1:0")
		if err != nil {
			for j := 0; j < i; j++ {
				_ = listeners[j].Close()
			}
			return nil, err
		}
		listeners[i] = ln
	}

	upstreams := make([]*StageTransport, pp+1)
	downstreams := make([]*StageTransport, pp+1)
	acceptErrs := make([]error, pp+1)
	dialErrs := make([]error, pp+1)

	var linkWG sync.WaitGroup
	for i := 0; i <= pp; i++ {
		linkIdx := i
		senderStage := linkIdx - 1
		receiverStage := linkIdx
		spec, err := LinkHandshakeSpec(plan, senderStage, receiverStage, requireEngram)
		if err != nil {
			for _, ln := range listeners {
				_ = ln.Close()
			}
			return nil, err
		}
		linkWG.Add(2)
		go func() {
			defer linkWG.Done()
			t, err := AcceptStageTransport(listeners[linkIdx], spec, 5*time.Second)
			if err != nil {
				acceptErrs[linkIdx] = err
				return
			}
			upstreams[linkIdx] = t
		}()
		go func() {
			defer linkWG.Done()
			t, err := DialStageTransport(ctx, listeners[linkIdx].Addr().String(), spec)
			if err != nil {
				dialErrs[linkIdx] = err
				return
			}
			downstreams[linkIdx] = t
		}()
	}
	linkWG.Wait()

	for i := 0; i <= pp; i++ {
		var linkErr error
		if acceptErrs[i] != nil {
			linkErr = acceptErrs[i]
		} else if dialErrs[i] != nil {
			linkErr = dialErrs[i]
		}
		if linkErr != nil {
			for _, t := range upstreams {
				_ = t.Close()
			}
			for _, t := range downstreams {
				_ = t.Close()
			}
			for _, ln := range listeners {
				_ = ln.Close()
			}
			return nil, linkErr
		}
	}

	cluster := &LoopbackCluster{
		Coordinator: NewPipelineCoordinator(plan, downstreams[0], upstreams[pp]),
		Plan:        plan,
		listeners:   listeners,
		workerErrs:  make([]error, pp),
	}
	for i := 0; i <= pp; i++ {
		cluster.transports = append(cluster.transports, upstreams[i], downstreams[i])
	}

	elemCap := plan.HiddenDim * plan.MHCStreams
	for s := 0; s < pp; s++ {
		stageIdx := s
		worker := NewStageWorker(plan.Stages[s], upstreams[s], downstreams[s+1], NewPacketPool(elemCap), fn, queueDepth)
		cluster.workerWG.Add(1)
		go func() {
			defer cluster.workerWG.Done()
			cluster.workerErrs[stageIdx] = worker.Run(ctx)
		}()
	}

	return cluster, nil
}

func (lc *LoopbackCluster) Close() error {
	var firstErr error
	lc.closeOnce.Do(func() {
		if err := lc.Coordinator.Shutdown(); err != nil && firstErr == nil {
			firstErr = err
		}
		lc.workerWG.Wait()
		for _, err := range lc.workerErrs {
			if err != nil && firstErr == nil {
				firstErr = err
			}
		}
		for _, t := range lc.transports {
			_ = t.Close()
		}
		for _, ln := range lc.listeners {
			_ = ln.Close()
		}
	})
	return firstErr
}
