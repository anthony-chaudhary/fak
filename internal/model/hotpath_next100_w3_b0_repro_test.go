package model

import (
	"math"
	"net"
	"sync"
	"testing"
)

func TestHotPathNext100Bug21_DistCommReadFrameAnyPerConn(t *testing.T) {
	c01, c10 := net.Pipe()
	c02, c20 := net.Pipe()
	defer c01.Close()
	defer c10.Close()
	defer c02.Close()
	defer c20.Close()

	g0 := &DistComm{rank: 0, size: 3, workers: []net.Conn{nil, c01, c02}}
	g1 := &DistComm{rank: 1, size: 3, coord: c10}
	g2 := &DistComm{rank: 2, size: 3, coord: c20}

	tr := NewDistTransport(g0)
	defer tr.Close()

	if err := writeRequest(g2.coord, opAllGather, []float32{22}); err != nil {
		t.Fatalf("rank 2 writeRequest: %v", err)
	}
	if err := writeRequestRaw(g2.coord, opTransportCtrl, []byte("sync")); err != nil {
		t.Fatalf("rank 2 ctrl write: %v", err)
	}

	ctrlBuf := make([]byte, 16)
	for {
		peer, n, ok := tr.Recv(ctrlBuf)
		if ok {
			if peer != 2 || string(ctrlBuf[:n]) != "sync" {
				t.Fatalf("unexpected ctrl frame: peer=%d data=%q", peer, ctrlBuf[:n])
			}
			break
		}
	}

	var wg sync.WaitGroup
	wg.Add(1)
	go func() {
		defer wg.Done()
		_ = writeRequest(g1.coord, opAllGather, []float32{11})
	}()

	op1, part1, err := readRequest(g0, g0.workers[1])
	if err != nil {
		t.Fatalf("readRequest rank 1: %v", err)
	}
	if op1 != opAllGather || len(part1) != 1 || part1[0] != 11 {
		t.Fatalf("rank 1 got op=%v part=%v, want opAllGather [11]", op1, part1)
	}

	op2, part2, err := readRequest(g0, g0.workers[2])
	if err != nil {
		t.Fatalf("readRequest rank 2: %v", err)
	}
	if op2 != opAllGather || len(part2) != 1 || part2[0] != 22 {
		t.Fatalf("rank 2 got op=%v part=%v, want opAllGather [22]", op2, part2)
	}
	wg.Wait()
}

func TestHotPathNext100Bug22_Gemma4QuantizedVProj(t *testing.T) {
	cfg := tinyGemma4ReuseCfg()
	m := NewSyntheticGemma4(cfg)
	H := cfg.HiddenSize
	hd := cfg.headDimForLayer(0)
	nKV := cfg.numKVHeadsForLayer(0)

	kName := layerName(0, "self_attn.k_proj.weight")
	vName := layerName(0, "self_attn.v_proj.weight")
	kw := m.tensor(kName)
	vw := make([]float32, len(kw))
	for i := range vw {
		vw[i] = -kw[i] * 2.0
		if i%2 == 0 {
			vw[i] += 0.5
		}
	}
	copy(m.tensor(vName), vw)

	xn := [][]float32{make([]float32, H)}
	for i := range xn[0] {
		xn[0][i] = float32(i+1) * 0.1
	}

	_, _, vF32 := m.gemma4ProjectQKV(0, xn, nil, 0)

	if m.q8w == nil {
		m.q8w = make(map[string]*q8Tensor)
	}
	m.q8w[vName] = quantizeQ8(vw, nKV*hd, H)
	delete(m.manifest, vName)

	_, _, vQ8 := m.gemma4ProjectQKV(0, xn, nil, 0)

	var maxDiff float64
	for i := range vF32[0] {
		d := math.Abs(float64(vQ8[0][i] - vF32[0][i]))
		if d > maxDiff {
			maxDiff = d
		}
	}
	if maxDiff > 0.15 {
		t.Fatalf("quantized v_proj diverged from f32 reference: maxDiff=%v (vF32=%v, vQ8=%v)", maxDiff, vF32[0], vQ8[0])
	}
}

func TestHotPathNext100Bug23_GLM5NextKDAGateLowerBoundZero(t *testing.T) {
	m := glm5NextTestModel(t, 4)
	m.Cfg.LinearGateLowerBound = 0
	s, err := NewGLM5NextSession(m)
	if err != nil {
		t.Fatalf("NewGLM5NextSession: %v", err)
	}
	s.d.gateLowerBound = 0

	const lp = "layers.0.self_attn."
	aLog := glm5NextTensor(m, lp+"A_log")
	for i := range aLog {
		aLog[i] = 1.0
	}
	dtBias := glm5NextTensor(m, lp+"dt_bias")
	for i := range dtBias {
		dtBias[i] = 2.0
	}
	for _, wname := range []string{"q_proj.weight", "k_proj.weight", "v_proj.weight", "f_a_proj.weight", "f_b_proj.weight"} {
		w := glm5NextTensor(m, lp+wname)
		for i := range w {
			w[i] = 0
		}
	}

	s.kda[0].S = make([][]float32, s.d.linearHeads)
	dk := s.d.linearDim
	s.kda[0].S[0] = make([]float32, dk*dk)
	s.kda[0].S[0][0] = 1.0

	zeros := make([]float32, s.d.hidden)
	s.kdaLayer(0, zeros)

	got := s.kda[0].S[0][0]
	if got <= 0 || got > 1 {
		t.Fatalf("kdaLayer decay state S[0][0] = %v, want in (0, 1]", got)
	}
}
