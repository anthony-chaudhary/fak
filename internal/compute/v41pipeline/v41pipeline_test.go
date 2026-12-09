package v41pipeline

import (
	"context"
	"crypto/sha256"
	"errors"
	"math"
	"net"
	"runtime"
	"sync/atomic"
	"testing"
	"time"
)

func testModelSHA() [32]byte {
	return sha256.Sum256([]byte("deepseek-v4.1-flash-test-checkpoint"))
}

func syntheticLayerStep(layer int, hasEngram bool, x []float32, out []float32) {
	scale := float32(1.0) + float32(layer+1)*0.001
	bias := float32(layer) * 0.015625
	if hasEngram {
		bias += 0.125
	}
	for i := range x {
		out[i] = x[i]*scale + bias
	}
}

func syntheticStageExec(slice StageSlice, in []float32, out []float32) {
	engramMap := make(map[int]bool, len(slice.EngramLayers))
	for _, l := range slice.EngramLayers {
		engramMap[l] = true
	}
	cur := make([]float32, len(in))
	copy(cur, in)
	if slice.HasEmbed {
		for i := range cur {
			cur[i] += 0.0625
		}
	}
	next := make([]float32, len(in))
	for l := slice.StartLayer; l < slice.EndLayer; l++ {
		syntheticLayerStep(l, engramMap[l], cur, next)
		cur, next = next, cur
	}
	if slice.HasHead {
		for i := range cur {
			cur[i] *= 0.5
		}
	}
	copy(out, cur)
}

func TestV41PipelineStagePartition(t *testing.T) {
	cfg := DefaultAegisPP3Config(testModelSHA(), "IQ2_XXS")
	plan, err := PlanV41PipelineStages(cfg)
	if err != nil {
		t.Fatalf("PlanV41PipelineStages failed: %v", err)
	}
	if len(plan.Stages) != 3 {
		t.Fatalf("stages = %d, want 3", len(plan.Stages))
	}
	if plan.TotalVRAMBytes != 48*GiB {
		t.Fatalf("total VRAM = %d, want %d", plan.TotalVRAMBytes, 48*GiB)
	}
	if plan.TotalRAMBytes != 90*GiB {
		t.Fatalf("total RAM = %d, want %d", plan.TotalRAMBytes, 90*GiB)
	}
	if plan.AggregateExpertFitRatio < 0.67 || plan.AggregateExpertFitRatio > 0.79 {
		t.Fatalf("aggregate expert fit ratio = %.4f, want in [0.67, 0.79]", plan.AggregateExpertFitRatio)
	}

	prevEnd := 0
	foundEngram := map[int]int{}
	for i, st := range plan.Stages {
		if st.StageIndex != i {
			t.Fatalf("stage %d index = %d", i, st.StageIndex)
		}
		if st.StartLayer != prevEnd {
			t.Fatalf("stage %d start %d != prevEnd %d", i, st.StartLayer, prevEnd)
		}
		if st.EndLayer <= st.StartLayer {
			t.Fatalf("stage %d empty layer range [%d,%d)", i, st.StartLayer, st.EndLayer)
		}
		if (i == 0) != st.HasEmbed {
			t.Fatalf("stage %d HasEmbed=%v", i, st.HasEmbed)
		}
		if (i == len(plan.Stages)-1) != st.HasHead {
			t.Fatalf("stage %d HasHead=%v", i, st.HasHead)
		}
		for _, el := range st.EngramLayers {
			foundEngram[el] = i
		}
		prevEnd = st.EndLayer
	}
	if prevEnd != DefaultV41NumLayers {
		t.Fatalf("final end layer = %d, want %d", prevEnd, DefaultV41NumLayers)
	}
	if _, ok := foundEngram[1]; !ok {
		t.Fatalf("engram layer 1 not assigned to any stage")
	}
	if _, ok := foundEngram[15]; !ok {
		t.Fatalf("engram layer 15 not assigned to any stage")
	}

	plan2, err := PlanV41PipelineStages(cfg)
	if err != nil {
		t.Fatalf("second PlanV41PipelineStages failed: %v", err)
	}
	if plan.PlanDigest != plan2.PlanDigest {
		t.Fatalf("PlanDigest not deterministic")
	}

	for _, pp := range []int{1, 2, 4, 5} {
		ncfg := DefaultAegisPP3Config(testModelSHA(), "IQ2_XXS")
		ncfg.Nodes = make([]NodeBudget, pp)
		for i := 0; i < pp; i++ {
			ncfg.Nodes[i] = NodeBudget{Name: "node", VRAMBytes: 16 * GiB, RAMBytes: 30 * GiB}
		}
		if pp == 1 {
			ncfg.Nodes[0].VRAMBytes = 24 * GiB
		}
		np, err := PlanV41PipelineStages(ncfg)
		if err != nil {
			t.Fatalf("PP=%d failed: %v", pp, err)
		}
		if len(np.Stages) != pp || np.Stages[pp-1].EndLayer != DefaultV41NumLayers {
			t.Fatalf("PP=%d invalid stages %+v", pp, np.Stages)
		}
	}
}

func TestV41PipelineStagePartitionFailClosed(t *testing.T) {
	cfg := DefaultAegisPP3Config(testModelSHA(), "IQ2_XXS")
	delete(cfg.EngramShardBytes, 15)
	if _, err := PlanV41PipelineStages(cfg); !errors.Is(err, ErrMissingEngramShard) {
		t.Fatalf("missing engram shard err = %v, want ErrMissingEngramShard", err)
	}

	cfg2 := DefaultAegisPP3Config(testModelSHA(), "IQ2_XXS")
	cfg2.WireDType = WireDType(99)
	if _, err := PlanV41PipelineStages(cfg2); !errors.Is(err, ErrUnsupportedDType) {
		t.Fatalf("bad dtype err = %v, want ErrUnsupportedDType", err)
	}

	cfg3 := DefaultAegisPP3Config(testModelSHA(), "IQ2_XXS")
	cfg3.Nodes[0].VRAMBytes = 512 * MiB
	if _, err := PlanV41PipelineStages(cfg3); !errors.Is(err, ErrStageMemoryUnfit) {
		t.Fatalf("tiny VRAM err = %v, want ErrStageMemoryUnfit", err)
	}
}

func TestV41PipelineWireEncoding(t *testing.T) {
	elemCount := DefaultV41HiddenDim * DefaultV41MHCStreams
	bf16Bytes, err := EncodedActivationBytes(DTypeBF16, elemCount)
	if err != nil || bf16Bytes != 40960 {
		t.Fatalf("BF16 bytes = %d, err = %v, want 40960", bf16Bytes, err)
	}
	fp16Bytes, err := EncodedActivationBytes(DTypeFP16, elemCount)
	if err != nil || fp16Bytes != 40960 {
		t.Fatalf("FP16 bytes = %d, err = %v, want 40960", fp16Bytes, err)
	}

	src := make([]float32, 256)
	for i := range src {
		src[i] = float32(i-128) * 0.03125
	}
	dst := make([]float32, len(src))

	for _, tc := range []struct {
		dtype WireDType
		tol   float64
	}{
		{DTypeFP32, 0},
		{DTypeBF16, 0.04},
		{DTypeFP16, 0.01},
		{DTypeQ8, 0.05},
	} {
		sz, err := EncodedActivationBytes(tc.dtype, len(src))
		if err != nil {
			t.Fatalf("%s size err: %v", tc.dtype, err)
		}
		buf := make([]byte, sz)
		n, err := EncodeActivationsInto(buf, src, tc.dtype)
		if err != nil || n != sz {
			t.Fatalf("%s encode n=%d want=%d err=%v", tc.dtype, n, sz, err)
		}
		if err := DecodeActivationsInto(dst, buf, tc.dtype, len(src)); err != nil {
			t.Fatalf("%s decode err: %v", tc.dtype, err)
		}
		for i := range src {
			if tc.tol == 0 {
				if math.Float32bits(dst[i]) != math.Float32bits(src[i]) {
					t.Fatalf("FP32 mismatch at %d: got %g want %g", i, dst[i], src[i])
				}
			} else if math.Abs(float64(dst[i]-src[i])) > tc.tol {
				t.Fatalf("%s mismatch at %d: got %g want %g (tol %g)", tc.dtype, i, dst[i], src[i], tc.tol)
			}
		}
	}

	if _, err := EncodedActivationBytes(WireDType(0), 16); !errors.Is(err, ErrUnsupportedDType) {
		t.Fatalf("unsupported dtype err = %v, want ErrUnsupportedDType", err)
	}
}

func TestV41PipelineLoopbackPP3BitExact(t *testing.T) {
	cfg := DefaultAegisPP3Config(testModelSHA(), "IQ2_XXS")
	cfg.WireDType = DTypeFP32
	cfg.HiddenDim = 256
	cfg.MHCStreams = 4
	plan, err := PlanV41PipelineStages(cfg)
	if err != nil {
		t.Fatalf("plan err: %v", err)
	}

	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()

	cluster, err := StartLoopbackCluster(ctx, plan, true, 4, func(ctx context.Context, slice StageSlice, in *ActivationPacket, out []float32) error {
		syntheticStageExec(slice, in.Data, out)
		return nil
	})
	if err != nil {
		t.Fatalf("StartLoopbackCluster err: %v", err)
	}
	defer func() {
		if err := cluster.Close(); err != nil {
			t.Fatalf("cluster.Close err: %v", err)
		}
	}()

	elemCount := plan.HiddenDim * plan.MHCStreams
	input := make([]float32, elemCount)
	for i := range input {
		input[i] = float32((i%37)-18) * 0.0625
	}

	seqBuf := make([]float32, elemCount)
	copy(seqBuf, input)
	seqOut := make([]float32, elemCount)
	for _, st := range plan.Stages {
		syntheticStageExec(st, seqBuf, seqOut)
		seqBuf, seqOut = seqOut, seqBuf
	}

	got, err := cluster.Coordinator.RunSingle(ctx, MicroBatchInput{
		SeqID:        42,
		MicroBatchID: 0,
		TokenPos:     7,
		NumTokens:    1,
		Data:         input,
	})
	if err != nil {
		t.Fatalf("RunSingle err: %v", err)
	}
	if got.SeqID != 42 || got.MicroBatchID != 0 || got.TokenPos != 7 || got.NumTokens != 1 {
		t.Fatalf("metadata mismatch: %+v", got)
	}
	for i := range seqBuf {
		if math.Float32bits(got.Data[i]) != math.Float32bits(seqBuf[i]) {
			t.Fatalf("bit mismatch at %d: got 0x%08x (%g) want 0x%08x (%g)",
				i, math.Float32bits(got.Data[i]), got.Data[i], math.Float32bits(seqBuf[i]), seqBuf[i])
		}
	}
}

func TestV41PipelineMicroBatchPipelining(t *testing.T) {
	cfg := DefaultAegisPP3Config(testModelSHA(), "IQ2_XXS")
	cfg.WireDType = DTypeFP32
	cfg.HiddenDim = 128
	cfg.MHCStreams = 4
	plan, err := PlanV41PipelineStages(cfg)
	if err != nil {
		t.Fatalf("plan err: %v", err)
	}

	stageDelay := 4 * time.Millisecond
	var maxConcurrent atomic.Int32
	var curConcurrent atomic.Int32

	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()

	cluster, err := StartLoopbackCluster(ctx, plan, true, 16, func(ctx context.Context, slice StageSlice, in *ActivationPacket, out []float32) error {
		cur := curConcurrent.Add(1)
		for {
			prev := maxConcurrent.Load()
			if cur <= prev || maxConcurrent.CompareAndSwap(prev, cur) {
				break
			}
		}
		time.Sleep(stageDelay)
		syntheticStageExec(slice, in.Data, out)
		curConcurrent.Add(-1)
		return nil
	})
	if err != nil {
		t.Fatalf("StartLoopbackCluster err: %v", err)
	}
	defer func() {
		if err := cluster.Close(); err != nil {
			t.Fatalf("cluster.Close err: %v", err)
		}
	}()

	elemCount := plan.HiddenDim * plan.MHCStreams
	for _, batchSize := range []int{4, 16} {
		inputs := make([]MicroBatchInput, batchSize)
		expected := make([][]float32, batchSize)
		for b := 0; b < batchSize; b++ {
			data := make([]float32, elemCount)
			for i := range data {
				data[i] = float32(b+1)*0.125 + float32(i%19)*0.03125
			}
			inputs[b] = MicroBatchInput{
				SeqID:        uint64(1000 + b),
				MicroBatchID: uint32(b),
				TokenPos:     uint32(b * 2),
				NumTokens:    1,
				Data:         data,
			}
			seqCur := make([]float32, elemCount)
			copy(seqCur, data)
			seqNext := make([]float32, elemCount)
			for _, st := range plan.Stages {
				syntheticStageExec(st, seqCur, seqNext)
				seqCur, seqNext = seqNext, seqCur
			}
			expected[b] = seqCur
		}

		start := time.Now()
		outputs, err := cluster.Coordinator.RunBatch(ctx, inputs)
		elapsed := time.Since(start)
		if err != nil {
			t.Fatalf("RunBatch(B=%d) err: %v", batchSize, err)
		}
		if len(outputs) != batchSize {
			t.Fatalf("RunBatch(B=%d) len=%d", batchSize, len(outputs))
		}
		for b := 0; b < batchSize; b++ {
			if outputs[b].SeqID != inputs[b].SeqID || outputs[b].MicroBatchID != inputs[b].MicroBatchID || outputs[b].TokenPos != inputs[b].TokenPos {
				t.Fatalf("B=%d item %d metadata mismatch: got %+v", batchSize, b, outputs[b])
			}
			for i := range expected[b] {
				if math.Float32bits(outputs[b].Data[i]) != math.Float32bits(expected[b][i]) {
					t.Fatalf("B=%d item %d elem %d mismatch", batchSize, b, i)
				}
			}
		}
		if batchSize == 16 {
			serialLowerBound := time.Duration(batchSize*len(plan.Stages)) * stageDelay
			if elapsed >= serialLowerBound {
				t.Fatalf("B=16 elapsed %v did not beat serial lower bound %v (no pipeline overlap)", elapsed, serialLowerBound)
			}
		}
	}

	if maxConcurrent.Load() < 2 {
		t.Fatalf("max concurrent stages = %d, want >= 2 for pipeline overlap", maxConcurrent.Load())
	}
}

func TestV41PipelineHandshakeFailClosed(t *testing.T) {
	cfg := DefaultAegisPP3Config(testModelSHA(), "IQ2_XXS")
	plan, err := PlanV41PipelineStages(cfg)
	if err != nil {
		t.Fatalf("plan err: %v", err)
	}
	baseSpec, err := LinkHandshakeSpec(plan, 0, 1, true)
	if err != nil {
		t.Fatalf("LinkHandshakeSpec err: %v", err)
	}

	mutations := []struct {
		name   string
		mutate func(*HandshakeSpec)
		want   error
	}{
		{
			name:   "model_sha256",
			mutate: func(s *HandshakeSpec) { s.ModelSHA256[0] ^= 0xff },
			want:   ErrHandshakeMismatch,
		},
		{
			name:   "quant_id",
			mutate: func(s *HandshakeSpec) { s.QuantID = "IQ2_XS" },
			want:   ErrHandshakeMismatch,
		},
		{
			name:   "wire_dtype",
			mutate: func(s *HandshakeSpec) { s.WireDType = DTypeFP16 },
			want:   ErrHandshakeMismatch,
		},
		{
			name:   "stage_index",
			mutate: func(s *HandshakeSpec) { s.ReceiverStage = 2 },
			want:   ErrHandshakeMismatch,
		},
		{
			name:   "layer_range",
			mutate: func(s *HandshakeSpec) { s.SenderEndLayer++ },
			want:   ErrHandshakeMismatch,
		},
		{
			name:   "engram_digest",
			mutate: func(s *HandshakeSpec) { s.EngramDigest[0] ^= 0x01 },
			want:   ErrHandshakeMismatch,
		},
		{
			name:   "plan_digest",
			mutate: func(s *HandshakeSpec) { s.PlanDigest[31] ^= 0x80 },
			want:   ErrHandshakeMismatch,
		},
	}

	for _, tc := range mutations {
		t.Run(tc.name, func(t *testing.T) {
			ln, err := net.Listen("tcp", "127.0.0.1:0")
			if err != nil {
				t.Fatalf("listen err: %v", err)
			}
			defer ln.Close()

			serverErrCh := make(chan error, 1)
			go func() {
				st, err := AcceptStageTransport(ln, baseSpec, 3*time.Second)
				if st != nil {
					_ = st.Close()
				}
				serverErrCh <- err
			}()

			badSpec := baseSpec
			tc.mutate(&badSpec)
			ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
			defer cancel()

			clientSt, clientErr := DialStageTransport(ctx, ln.Addr().String(), badSpec)
			if clientSt != nil {
				_ = clientSt.Close()
			}
			serverErr := <-serverErrCh

			if !errors.Is(clientErr, tc.want) {
				t.Fatalf("client err = %v, want %v", clientErr, tc.want)
			}
			if !errors.Is(serverErr, tc.want) {
				t.Fatalf("server err = %v, want %v", serverErr, tc.want)
			}
		})
	}
}

func TestV41PipelineStageErrorPropagation(t *testing.T) {
	cfg := DefaultAegisPP3Config(testModelSHA(), "IQ2_XXS")
	cfg.WireDType = DTypeBF16
	cfg.HiddenDim = 64
	cfg.MHCStreams = 4
	plan, err := PlanV41PipelineStages(cfg)
	if err != nil {
		t.Fatalf("plan err: %v", err)
	}

	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()

	sentinel := errors.New("synthetic stage 1 fault")
	cluster, err := StartLoopbackCluster(ctx, plan, true, 4, func(ctx context.Context, slice StageSlice, in *ActivationPacket, out []float32) error {
		if slice.StageIndex == 1 {
			return sentinel
		}
		copy(out, in.Data)
		return nil
	})
	if err != nil {
		t.Fatalf("StartLoopbackCluster err: %v", err)
	}

	elemCount := plan.HiddenDim * plan.MHCStreams
	_, runErr := cluster.Coordinator.RunSingle(ctx, MicroBatchInput{
		SeqID:        1,
		MicroBatchID: 0,
		TokenPos:     0,
		NumTokens:    1,
		Data:         make([]float32, elemCount),
	})
	if !errors.Is(runErr, ErrStageFailed) {
		t.Fatalf("RunSingle err = %v, want ErrStageFailed", runErr)
	}
	_ = cluster.Close()
}

func TestV41PipelineZeroAllocHotPath(t *testing.T) {
	elemCount := DefaultV41HiddenDim * DefaultV41MHCStreams
	src := make([]float32, elemCount)
	dst := make([]float32, elemCount)
	for i := range src {
		src[i] = float32(i%127) * 0.015625
	}

	for _, dtype := range []WireDType{DTypeBF16, DTypeFP16, DTypeQ8, DTypeFP32} {
		sz, err := EncodedActivationBytes(dtype, elemCount)
		if err != nil {
			t.Fatalf("size err: %v", err)
		}
		wireBuf := make([]byte, sz)
		allocs := testing.AllocsPerRun(20, func() {
			if _, err := EncodeActivationsInto(wireBuf, src, dtype); err != nil {
				t.Fatalf("encode err: %v", err)
			}
			if err := DecodeActivationsInto(dst, wireBuf, dtype, elemCount); err != nil {
				t.Fatalf("decode err: %v", err)
			}
		})
		if allocs != 0 {
			t.Fatalf("%s encode+decode allocs = %v, want 0", dtype, allocs)
		}
	}

	cfg := DefaultAegisPP3Config(testModelSHA(), "IQ2_XXS")
	cfg.WireDType = DTypeBF16
	plan, err := PlanV41PipelineStages(cfg)
	if err != nil {
		t.Fatalf("plan err: %v", err)
	}
	spec, err := LinkHandshakeSpec(plan, 0, 1, true)
	if err != nil {
		t.Fatalf("spec err: %v", err)
	}

	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("listen err: %v", err)
	}
	defer ln.Close()

	srvCh := make(chan *StageTransport, 1)
	go func() {
		st, err := AcceptStageTransport(ln, spec, 5*time.Second)
		if err != nil {
			srvCh <- nil
			return
		}
		srvCh <- st
	}()

	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()

	client, err := DialStageTransport(ctx, ln.Addr().String(), spec)
	if err != nil {
		t.Fatalf("dial err: %v", err)
	}
	defer client.Close()

	server := <-srvCh
	if server == nil {
		t.Fatalf("accept failed")
	}
	defer server.Close()

	sendPkt := &ActivationPacket{
		SeqID:        7,
		MicroBatchID: 1,
		TokenPos:     0,
		NumTokens:    1,
		HiddenDim:    DefaultV41HiddenDim,
		MHCStreams:   DefaultV41MHCStreams,
		DType:        DTypeBF16,
		Data:         src,
	}
	recvPkt := &ActivationPacket{
		Data: make([]float32, elemCount),
	}

	if err := client.SendActivation(sendPkt); err != nil {
		t.Fatalf("warmup send err: %v", err)
	}
	if err := server.RecvActivationInto(recvPkt); err != nil {
		t.Fatalf("warmup recv err: %v", err)
	}

	allocs := testing.AllocsPerRun(50, func() {
		if err := client.SendActivation(sendPkt); err != nil {
			t.Fatalf("send err: %v", err)
		}
		if err := server.RecvActivationInto(recvPkt); err != nil {
			t.Fatalf("recv err: %v", err)
		}
	})
	if allocs != 0 {
		t.Fatalf("StageTransport send+recv allocs = %v, want 0", allocs)
	}

	cluster, err := StartLoopbackCluster(ctx, plan, true, 4, func(ctx context.Context, slice StageSlice, in *ActivationPacket, out []float32) error {
		copy(out, in.Data)
		return nil
	})
	if err != nil {
		t.Fatalf("StartLoopbackCluster err: %v", err)
	}
	defer cluster.Close()

	for i := 0; i < 8; i++ {
		if err := cluster.Coordinator.RunSingleInto(ctx, sendPkt, recvPkt); err != nil {
			t.Fatalf("warmup RunSingleInto err: %v", err)
		}
	}
	runtime.GC()
	var before, after runtime.MemStats
	runtime.ReadMemStats(&before)
	for i := 0; i < 64; i++ {
		sendPkt.TokenPos = uint32(i)
		if err := cluster.Coordinator.RunSingleInto(ctx, sendPkt, recvPkt); err != nil {
			t.Fatalf("RunSingleInto[%d] err: %v", i, err)
		}
	}
	runtime.GC()
	runtime.ReadMemStats(&after)
	if after.HeapAlloc > before.HeapAlloc+256*1024 {
		t.Fatalf("retained heap grew by %d bytes across 64 40KB tokens", after.HeapAlloc-before.HeapAlloc)
	}
}
