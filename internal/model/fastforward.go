package model

import (
	"bytes"

	"github.com/anthony-chaudhary/fak/internal/guideddecode"
)

func FastForwardSpan(prefix []byte, schema guideddecode.ToolSchema) []byte {
	var span []byte
	cur := append([]byte(nil), prefix...)
	for {
		allowed := guideddecode.AllowedNextBytes(cur, schema)
		if len(allowed) != 1 {
			return span // branch (>=2), unconstrained (nil), or dead end (empty): stop
		}
		var b byte
		for k := range allowed {
			b = k
		}
		span = append(span, b)
		cur = append(cur, b)
	}
}

type FastForwardDrafter struct {
	Schema     guideddecode.ToolSchema
	TokenBytes func(id int) []byte
	Encode     func([]byte) []int
}

func (d *FastForwardDrafter) Draft(history []int) []int {
	if d == nil || d.TokenBytes == nil || d.Encode == nil || !GuidedDecodeEnabled() {
		return nil
	}
	span := FastForwardSpan(d.decodePrefix(history), d.Schema)
	if len(span) == 0 {
		return nil
	}
	ids := d.Encode(span)
	kept := make([]int, 0, len(ids))
	used := 0
	for _, id := range ids {
		tb := d.TokenBytes(id)
		if len(tb) == 0 || used+len(tb) > len(span) || !bytes.Equal(tb, span[used:used+len(tb)]) {
			break // a boundary-crossing or non-matching token: stop before it (stay schema-forced)
		}
		kept = append(kept, id)
		used += len(tb)
	}
	if len(kept) == 0 {
		return nil
	}
	return kept
}

func (d *FastForwardDrafter) decodePrefix(history []int) []byte {
	var prefix []byte
	for _, id := range history {
		prefix = append(prefix, d.TokenBytes(id)...)
	}
	return prefix
}
