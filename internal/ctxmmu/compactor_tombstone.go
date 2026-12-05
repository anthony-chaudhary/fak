package ctxmmu

import (
	"bytes"
	"encoding/hex"
	"encoding/json"
	"strconv"
)

const hextable = "0123456789abcdef"

func appendHex(dst []byte, src []byte) []byte {
	for _, v := range src {
		dst = append(dst, hextable[v>>4], hextable[v&0x0f])
	}
	return dst
}

func appendEscapedJSONBytes(dst []byte, src []byte) []byte {
	for _, b := range src {
		switch b {
		case '"':
			dst = append(dst, '\\', '"')
		case '\\':
			dst = append(dst, '\\', '\\')
		case '\n':
			dst = append(dst, '\\', 'n')
		case '\r':
			dst = append(dst, '\\', 'r')
		case '\t':
			dst = append(dst, '\\', 't')
		default:
			if b < 0x20 {
				dst = append(dst, '\\', 'u', '0', '0', hextable[b>>4], hextable[b&0x0f])
			} else {
				dst = append(dst, b)
			}
		}
	}
	return dst
}

func FormatTombstone(t Tombstone, dst []byte) []byte {
	dst = append(dst, `{"_tombstone":true,"ref":"`...)
	if t.Ref != "" {
		dst = append(dst, t.Ref...)
	} else if t.Digest != [32]byte{} {
		dst = appendHex(dst, t.Digest[:])
	}
	dst = append(dst, '"')
	if t.Tool != "" {
		dst = append(dst, `,"tool":"`...)
		dst = appendEscapedJSONBytes(dst, []byte(t.Tool))
		dst = append(dst, '"')
	}
	dst = append(dst, `,"len":`...)
	dst = strconv.AppendInt(dst, int64(t.OriginalBytes), 10)
	dst = append(dst, `,"tokens":`...)
	dst = strconv.AppendInt(dst, int64(t.OriginalTokens), 10)
	if t.Summary != "" {
		dst = append(dst, `,"summary":"`...)
		dst = appendEscapedJSONBytes(dst, []byte(t.Summary))
		dst = append(dst, '"')
	}
	dst = append(dst, '}')
	return dst
}

func AppendFastSummary(dst []byte, b []byte) []byte {
	if len(b) == 0 {
		return dst
	}
	lines := 1
	var firstLine []byte
	for i := 0; i < len(b); i++ {
		if b[i] == '\n' {
			lines++
			if firstLine == nil && i > 0 {
				firstLine = b[:i]
			}
		}
	}
	if firstLine == nil {
		firstLine = b
	}
	firstLine = bytes.TrimSpace(firstLine)
	if len(firstLine) > 48 {
		firstLine = firstLine[:48]
	}
	dst = strconv.AppendInt(dst, int64(lines), 10)
	dst = append(dst, " lines, "...)
	dst = strconv.AppendInt(dst, int64(len(b)), 10)
	dst = append(dst, " bytes; head: "...)
	dst = appendEscapedJSONBytes(dst, firstLine)
	return dst
}

func FastSummary(b []byte) string {
	var buf [96]byte
	res := AppendFastSummary(buf[:0], b)
	return string(res)
}

func IsTombstone(b []byte) bool {
	return bytes.Contains(b, []byte(`"_tombstone":true`)) || bytes.Contains(b, []byte(`"_tombstone": true`))
}

type tombstoneJSON struct {
	Tombstone bool   `json:"_tombstone"`
	Ref       string `json:"ref"`
	Tool      string `json:"tool"`
	Len       int    `json:"len"`
	Tokens    int    `json:"tokens"`
	Summary   string `json:"summary"`
}

func ParseTombstone(b []byte) (Tombstone, bool) {
	if !IsTombstone(b) {
		return Tombstone{}, false
	}
	var raw tombstoneJSON
	if err := json.Unmarshal(b, &raw); err != nil || !raw.Tombstone {
		return Tombstone{}, false
	}
	t := Tombstone{
		Active:         true,
		Ref:            raw.Ref,
		OriginalBytes:  raw.Len,
		OriginalTokens: raw.Tokens,
		Tool:           raw.Tool,
		Summary:        raw.Summary,
	}
	if len(raw.Ref) == 64 {
		if decoded, err := hex.DecodeString(raw.Ref); err == nil && len(decoded) == 32 {
			copy(t.Digest[:], decoded)
		}
	}
	return t, true
}

func EstimateTokens(b []byte) int {
	if len(b) == 0 {
		return 0
	}
	n := (len(b) + 3) / 4
	if n < 1 {
		return 1
	}
	return n
}
