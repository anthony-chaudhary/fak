package tokenizer

import (
	"unicode"
	"unicode/utf8"
)

type hfByteLevelMode uint8

const (
	legacyByteLevel hfByteLevelMode = iota
	hfByteLevelRegex
	hfByteLevelWhole
)

func (c preTokConfig) hfByteLevelOptions() (hfByteLevelMode, bool) {
	if c.Type != "ByteLevel" || (c.AddPrefixSpace == nil && c.UseRegex == nil) {
		return legacyByteLevel, false
	}
	prefix := c.AddPrefixSpace != nil && *c.AddPrefixSpace
	if c.UseRegex != nil && !*c.UseRegex {
		return hfByteLevelWhole, prefix
	}
	return hfByteLevelRegex, prefix
}

func (t *Tokenizer) ordinaryPieces(chunk string) []string {
	if chunk == "" {
		return nil
	}
	if t.metaspace {
		return []string{chunk}
	}
	if t.prefixSpace && chunk[0] != ' ' {
		chunk = " " + chunk
	}
	switch t.hfByteLevel {
	case hfByteLevelWhole:
		return []string{chunk}
	case hfByteLevelRegex:
		return preTokenizeHFByteLevel(chunk)
	default:
		if t.split != nil {
			return t.split(chunk)
		}
		return preTokenizeByteLevel(chunk)
	}
}

func preTokenizeHFByteLevel(text string) []string {
	var out []string
	for text != "" {
		if piece, n, ok := consumeContraction(text); ok {
			out = append(out, piece)
			text = text[n:]
			continue
		}
		r, size := utf8.DecodeRuneInString(text)
		start := 0
		if r == ' ' && size < len(text) {
			next, _ := utf8.DecodeRuneInString(text[size:])
			if !unicode.IsSpace(next) {
				start, r = size, next
			}
		}
		var end int
		switch {
		case unicode.IsLetter(r):
			end = start + consumeRun(text[start:], unicode.IsLetter)
		case unicode.IsNumber(r):
			end = start + consumeRun(text[start:], unicode.IsNumber)
		case unicode.IsSpace(r):
			end = consumeRun(text, unicode.IsSpace)
			if end < len(text) && end > size {
				_, lastSize := utf8.DecodeLastRuneInString(text[:end])
				end -= lastSize
			}
		default:
			end = start + consumeRun(text[start:], func(r rune) bool {
				return !unicode.IsSpace(r) && !unicode.IsLetter(r) && !unicode.IsNumber(r)
			})
		}
		out = append(out, text[:end])
		text = text[end:]
	}
	return out
}
