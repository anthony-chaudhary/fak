// Package mcpfootprint prices the always-sent MCP tool-schema floor — the fixed
// per-turn token tax every registered tool adds to every API call, whether or not
// the tool is ever selected.
//
// It is the consumer #3230 (epic #3229) wires onto the shipped-but-unwired
// agent.RequestFootprint primitive: the SAME char-walk and the SAME ~4-char/token
// divisor, so this number can never drift from EstimateAnthropicTokens. Pricing is
// deterministic and offline — no live model call — so it is a stable scorecard the
// epic can ratchet down as cold schemas are deferred (#3231/#3232).
package mcpfootprint

import (
	"crypto/hmac"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"math/bits"
	"sort"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/agent"
)

// Price decomposes a tool set into an agent.Footprint whose Tools (== Floor here,
// since there is no System/History) bucket is the always-sent MCP floor and whose
// PerTool slice is each tool's per-call byte/token cost. It reuses
// agent.RequestFootprint verbatim — an otherwise-empty request whose only cost is
// the tool schemas — so there is exactly ONE estimator in the tree.
func Price(tools []agent.ToolDef) agent.Footprint {
	return agent.RequestFootprint(&agent.AnthropicMessagesRequest{Tools: tools})
}

// PerToolSorted returns the footprint's per-tool costs largest-first, ties broken by
// name so the order is deterministic — the "where the bytes went" ranking a distiller
// reads first.
func PerToolSorted(fp agent.Footprint) []agent.ToolFootprint {
	out := append([]agent.ToolFootprint(nil), fp.PerTool...)
	sort.Slice(out, func(i, j int) bool {
		if out[i].Bytes != out[j].Bytes {
			return out[i].Bytes > out[j].Bytes
		}
		return out[i].Name < out[j].Name
	})
	return out
}

// Render is a compact human table: the total floor (est. tokens + exact bytes +
// provenance) then each tool largest-first. Deterministic for a given tool set.
func Render(fp agent.Footprint) string {
	var b strings.Builder
	fmt.Fprintf(&b, "mcp-footprint: %d tools · floor %d est. tokens (%d bytes, %s)\n",
		fp.ToolCount, fp.Tools.Tokens, fp.Tools.Bytes, fp.Provenance)
	for _, t := range PerToolSorted(fp) {
		fmt.Fprintf(&b, "  %6d tok  %7d B  %s\n", t.Tokens, t.Bytes, t.Name)
	}
	return b.String()
}

// SimHash256 is a 256-bit deterministic locality-sensitive fingerprint.
type SimHash256 [32]byte

// Hex returns the lowercase hex encoding of the 256-bit SimHash.
func (s SimHash256) Hex() string {
	return hex.EncodeToString(s[:])
}

// ComputeSimHash256 computes a deterministic 256-bit SimHash over features using
// HMAC-SHA-256 when key is non-empty (or domain-separated SHA-256 when key is empty).
// Accumulation and bit thresholding are strictly integer-only.
func ComputeSimHash256(key []byte, features []string) SimHash256 {
	var out SimHash256
	if len(features) == 0 {
		return out
	}
	var weights [256]int
	for _, feat := range features {
		if feat == "" {
			continue
		}
		var sum [32]byte
		if len(key) > 0 {
			mac := hmac.New(sha256.New, key)
			_, _ = mac.Write([]byte("fak.simhash256.v1\x00"))
			_, _ = mac.Write([]byte(feat))
			copy(sum[:], mac.Sum(nil))
		} else {
			h := sha256.New()
			_, _ = h.Write([]byte("fak.simhash256.v1\x00"))
			_, _ = h.Write([]byte(feat))
			copy(sum[:], h.Sum(nil))
		}
		for byteIdx := 0; byteIdx < 32; byteIdx++ {
			b := sum[byteIdx]
			for bitIdx := 0; bitIdx < 8; bitIdx++ {
				pos := byteIdx*8 + bitIdx
				if (b>>uint(bitIdx))&1 == 1 {
					weights[pos]++
				} else {
					weights[pos]--
				}
			}
		}
	}
	for byteIdx := 0; byteIdx < 32; byteIdx++ {
		var b byte
		for bitIdx := 0; bitIdx < 8; bitIdx++ {
			if weights[byteIdx*8+bitIdx] > 0 {
				b |= 1 << uint(bitIdx)
			}
		}
		out[byteIdx] = b
	}
	return out
}

// HammingDistance returns the integer Hamming distance (0..256) between two 256-bit SimHashes.
func HammingDistance(a, b SimHash256) int {
	dist := 0
	for i := 0; i < 32; i++ {
		dist += bits.OnesCount8(a[i] ^ b[i])
	}
	return dist
}

// SimilarityPermille returns the integer-only similarity score in [0, 1000].
func SimilarityPermille(a, b SimHash256) int {
	return ((256 - HammingDistance(a, b)) * 1000) / 256
}

// ToolShapeFeatures extracts deterministic shape tokens from a ToolDef.
func ToolShapeFeatures(tool agent.ToolDef) []string {
	var feats []string
	if tool.Type != "" {
		feats = append(feats, "type:"+strings.ToLower(tool.Type))
	}
	if tool.Function.Name != "" {
		feats = append(feats, "name:"+strings.ToLower(tool.Function.Name))
	}
	if tool.Function.Description != "" {
		for _, tok := range strings.Fields(strings.ToLower(tool.Function.Description)) {
			feats = append(feats, "desc:"+tok)
		}
	}
	if len(tool.Function.Parameters) > 0 {
		feats = append(feats, "params:"+string(tool.Function.Parameters))
	}
	return feats
}

// ToolShapeSimHash computes a keyed 256-bit SimHash for a single ToolDef.
func ToolShapeSimHash(key []byte, tool agent.ToolDef) SimHash256 {
	return ComputeSimHash256(key, ToolShapeFeatures(tool))
}

// ToolSetSimHash computes a keyed 256-bit SimHash across a slice of ToolDefs.
func ToolSetSimHash(key []byte, tools []agent.ToolDef) SimHash256 {
	var all []string
	for _, tool := range tools {
		all = append(all, ToolShapeFeatures(tool)...)
	}
	return ComputeSimHash256(key, all)
}
