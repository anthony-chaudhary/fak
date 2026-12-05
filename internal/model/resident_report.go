package model

import "strings"

// ResidentReport is a point-in-time tally of a loaded Model's resident weight stores.
type ResidentReport struct {
	Q2Tensors     int   `json:"q2_tensors"` // matmul weights held as raw PQ2_0 blocks
	Q2Bytes       int64 `json:"q2_bytes"`
	Q2Params      int64 `json:"q2_params"`
	Q4KTensors    int   `json:"q4k_tensors"` // matmul weights held as raw Q4_K blocks
	Q4KBytes      int64 `json:"q4k_bytes"`   // their resident bytes (the q4_k_m majority)
	Q4KParams     int64 `json:"q4k_params"`  // weight elements those bytes encode
	Q8Tensors     int   `json:"q8_tensors"`  // matmul weights held as Q8_0 (normalize-sensitive + Q6_K)
	Q8Bytes       int64 `json:"q8_bytes"`    // their resident bytes
	Q8Params      int64 `json:"q8_params"`
	KQuantTensors int   `json:"kquant_tensors"`
	KQuantBytes   int64 `json:"kquant_bytes"`
	KQuantParams  int64 `json:"kquant_params"`
	// Q2KEmbedTensors is the packed Q2_K embedding table (TICKET-15).
	Q2KEmbedTensors int   `json:"q2k_embed_tensors"`
	Q2KEmbedBytes   int64 `json:"q2k_embed_bytes"`
	Q2KEmbedParams  int64 `json:"q2k_embed_params"`
	// PQ2Embed* is the packed GGUF group-128 ternary embedding table.
	PQ2EmbedTensors   int   `json:"pq2_embed_tensors"`
	PQ2EmbedBytes     int64 `json:"pq2_embed_bytes"`
	PQ2EmbedParams    int64 `json:"pq2_embed_params"`
	Q4KEmbedTensors   int   `json:"q4k_embed_tensors"`
	Q4KEmbedBytes     int64 `json:"q4k_embed_bytes"`
	Q4KEmbedParams    int64 `json:"q4k_embed_params"`
	Q6KEmbedTensors   int   `json:"q6k_embed_tensors"`
	Q6KEmbedBytes     int64 `json:"q6k_embed_bytes"`
	Q6KEmbedParams    int64 `json:"q6k_embed_params"`
	TiedEmbedF32Bytes int64 `json:"tied_embed_f32_bytes"`
	TiedHeadQ8Bytes   int64 `json:"tied_head_q8_bytes"`
	// LMHead is the head route (LMHeadRoute): e.g. metal-q6k, cpu-q6k, cpu-q8.
	LMHead     string `json:"lm_head"`
	F32Tensors int    `json:"f32_tensors"` // small f32 manifest tensors (norms, embed, biases)
	F32Bytes   int64  `json:"f32_bytes"`   // their resident bytes

	TotalResidentBytes  int64 `json:"total_resident_bytes"` // q2 + q4k + q8 + kquant + packed embeds + f32
	DecodeBytesPerToken int64 `json:"decode_bytes_per_token"`
	// DecodeGBPerToken is DecodeBytesPerToken in GiB for a human-readable ceiling.
	DecodeGiBPerToken float64 `json:"decode_gib_per_token"`
}

func (m *Model) ResidentReport() *ResidentReport {
	r := m.residentStoreReport()
	r.LMHead = m.LMHeadRoute()
	return r
}

func (m *Model) residentStoreReport() *ResidentReport {
	r := &ResidentReport{}
	for _, qt := range m.q2w {
		r.Q2Tensors++
		r.Q2Bytes += int64(len(qt.raw)) + int64(len(qt.q)) + int64(len(qt.d))*4
		r.Q2Params += int64(qt.out) * int64(qt.in)
	}
	for _, qt := range m.q4kw {
		r.Q4KTensors++
		bytes := len(qt.raw)
		if qt.lazy != nil {
			bytes = qt.lazy.Bytes
		}
		r.Q4KBytes += int64(len(qt.raw))
		// Params count logical weights even when the checkpoint payload is lazy.
		r.Q4KParams += int64(bytes / q4kBlockBytes * qkK)
	}
	tiedQ6K := m.tiedQ6KHead()
	// q8w is filled lazily by decode (quantizeOnDemand, under q8Mu): never iterate it unlocked.
	q8Mu.RLock()
	defer q8Mu.RUnlock()
	for name, qt := range m.q8w {
		if name == tiedEmbeddingName && m.Cfg.TieWordEmbeddings {
			r.TiedHeadQ8Bytes = int64(len(qt.q)) + int64(len(qt.d))*4
		}
		r.Q8Tensors++
		// q8Tensor resident bytes: out*in int8 codes + out*nblk f32 scales.
		r.Q8Bytes += int64(len(qt.q)) + int64(len(qt.d))*4
		r.Q8Params += int64(qt.out) * int64(qt.in)
	}
	for _, qt := range m.kqw {
		if qt == tiedQ6K {
			continue // counted once as Q6KEmbed*
		}
		r.KQuantTensors++
		rawBytes := len(qt.residentRawSnapshot())
		r.KQuantBytes += int64(rawBytes)
		r.KQuantParams += int64(rawBytes / qt.kind.blockBytes() * qt.kind.blockWeights())
	}
	if m.Q2KEmbedding != nil {
		switch m.Q2KEmbedding.Format() {
		case "Q4_K":
			r.Q4KEmbedTensors = 1
			r.Q4KEmbedBytes = int64(m.Q2KEmbedding.Bytes())
			r.Q4KEmbedParams = int64(m.Q2KEmbedding.Vocab()) * int64(m.Q2KEmbedding.Hidden())
		case "Q6_K":
			r.Q6KEmbedTensors = 1
			r.Q6KEmbedBytes = int64(m.Q2KEmbedding.Bytes())
			r.Q6KEmbedParams = int64(m.Q2KEmbedding.Vocab()) * int64(m.Q2KEmbedding.Hidden())
		case "PQ2_0":
			r.PQ2EmbedTensors = 1
			r.PQ2EmbedBytes = int64(m.Q2KEmbedding.Bytes())
			r.PQ2EmbedParams = int64(m.Q2KEmbedding.Vocab()) * int64(m.Q2KEmbedding.Hidden())
		default:
			r.Q2KEmbedTensors = 1
			r.Q2KEmbedBytes = int64(m.Q2KEmbedding.Bytes())
			r.Q2KEmbedParams = int64(m.Q2KEmbedding.Vocab()) * int64(m.Q2KEmbedding.Hidden())
		}
	}
	for name, meta := range m.manifest {
		if name == tiedEmbeddingName && m.Cfg.TieWordEmbeddings {
			r.TiedEmbedF32Bytes = int64(meta.Nbytes)
		}
		r.F32Tensors++
		r.F32Bytes += int64(meta.Nbytes)
	}
	r.TotalResidentBytes = r.Q2Bytes + r.Q4KBytes + r.Q8Bytes + r.KQuantBytes + r.Q2KEmbedBytes + r.PQ2EmbedBytes + r.Q4KEmbedBytes + r.Q6KEmbedBytes + r.F32Bytes
	r.DecodeBytesPerToken = r.Q2Bytes + r.Q4KBytes + r.Q8Bytes + r.KQuantBytes + r.Q6KEmbedBytes
	r.DecodeGiBPerToken = float64(r.DecodeBytesPerToken) / (1 << 30)
	return r
}

func isRoutedExpertTensor(name string) bool {
	return strings.Contains(name, ".mlp.experts.") || strings.Contains(name, ".ffn.experts.")
}

func (m *Model) MoEResidentWeightBytes() (replicated, expert int64, ok bool) {
	add := func(name string, bytes int64) {
		if bytes <= 0 {
			return
		}
		if isRoutedExpertTensor(name) {
			expert += bytes
		} else {
			replicated += bytes
		}
	}
	for name, qt := range m.q4kw {
		add(name, int64(len(qt.raw)))
	}
	for name, qt := range m.q2w {
		add(name, int64(len(qt.raw))+int64(len(qt.q))+int64(len(qt.d))*4)
	}
	q8Mu.RLock()
	for name, qt := range m.q8w {
		add(name, int64(len(qt.q))+int64(len(qt.d))*4)
	}
	q8Mu.RUnlock()
	tiedQ6K := m.tiedQ6KHead()
	for name, qt := range m.kqw {
		if qt == tiedQ6K {
			continue // shared with Q2KEmbedding below; count once
		}
		add(name, int64(len(qt.residentRawSnapshot())))
	}
	if m.Q2KEmbedding != nil {
		add("model.embed_tokens.weight", int64(m.Q2KEmbedding.Bytes()))
	}
	for name, meta := range m.manifest {
		add(name, int64(meta.Nbytes))
	}
	return replicated, expert, replicated+expert > 0
}

func (r *ResidentReport) DecodeTokSCeiling(memBWGBps float64) float64 {
	if r.DecodeGiBPerToken <= 0 || memBWGBps <= 0 {
		return 0
	}
	// decodeGiBPerToken is in GiB (2^30); memBW in GB/s (10^9). Convert GiB→GB.
	return memBWGBps / (r.DecodeGiBPerToken * 1.073741824)
}

func FormatResidentReport(r *ResidentReport) string {
	mib := func(b int64) float64 { return float64(b) / (1 << 20) }
	embedStr := ""
	if r.Q2KEmbedTensors > 0 {
		embedStr = "  Q2_K_embed=" + itoa(r.Q2KEmbedTensors) + "/" + fmtFloat(mib(r.Q2KEmbedBytes)) + "MiB"
	} else if r.PQ2EmbedTensors > 0 {
		embedStr = "  PQ2_0_embed=" + itoa(r.PQ2EmbedTensors) + "/" + fmtFloat(mib(r.PQ2EmbedBytes)) + "MiB"
	} else if r.Q4KEmbedTensors > 0 {
		embedStr = "  Q4_K_embed=" + itoa(r.Q4KEmbedTensors) + "/" + fmtFloat(mib(r.Q4KEmbedBytes)) + "MiB"
	} else if r.Q6KEmbedTensors > 0 {
		embedStr = "  Q6_K_tied_embed=" + itoa(r.Q6KEmbedTensors) + "/" + fmtFloat(mib(r.Q6KEmbedBytes)) + "MiB"
	}
	if r.LMHead != "" {
		embedStr += "  lm_head=" + r.LMHead
	}
	return "resident: Q2_0=" + itoa(r.Q2Tensors) + " tensors/" + fmtFloat(mib(r.Q2Bytes)) + "MiB" +
		"  Q4_K=" + itoa(r.Q4KTensors) + " tensors/" + fmtFloat(mib(r.Q4KBytes)) + "MiB" +
		"  rawExpertQuant=" + itoa(r.KQuantTensors) + "/" + fmtFloat(mib(r.KQuantBytes)) + "MiB" +
		"  Q8=" + itoa(r.Q8Tensors) + "/" + fmtFloat(mib(r.Q8Bytes)) + "MiB" +
		embedStr +
		"  f32=" + itoa(r.F32Tensors) + "/" + fmtFloat(mib(r.F32Bytes)) + "MiB" +
		"  total=" + fmtFloat(mib(r.TotalResidentBytes)) + "MiB" +
		"  decode=" + fmtFloat(r.DecodeGiBPerToken) + "GiB/tok"
}

func fmtFloat(f float64) string {
	whole := int(f)
	frac := int((f - float64(whole)) * 100)
	if frac < 0 {
		frac = -frac
	}
	return itoa(whole) + "." + fracDigits(frac)
}

func fracDigits(n int) string {
	if n < 10 {
		return "0" + itoa(n)
	}
	return itoa(n)
}
