package tokenizer

import (
	"strings"
	"unicode/utf8"
)

var (
	byteLevelDecodeTable [324]int16
	byteLevelEncodeTable [256]rune
	byteLevelEncodeUTF8  [256][2]byte
	byteLevelEncodeLen   [256]uint8
)

func init() {
	for i := range byteLevelDecodeTable {
		byteLevelDecodeTable[i] = -1
	}
	var seen [256]bool
	for b := int('!'); b <= int('~'); b++ {
		seen[b] = true
		byteLevelDecodeTable[b] = int16(b)
	}
	for b := 0xA1; b <= 0xAC; b++ {
		seen[b] = true
		byteLevelDecodeTable[b] = int16(b)
	}
	for b := 0xAE; b <= 0xFF; b++ {
		seen[b] = true
		byteLevelDecodeTable[b] = int16(b)
	}
	n := 0
	for b := 0; b < 256; b++ {
		if seen[b] {
			continue
		}
		byteLevelDecodeTable[256+n] = int16(b)
		n++
	}
	for r, b := range byteLevelDecodeTable {
		if b < 0 {
			continue
		}
		byteLevelEncodeTable[b] = rune(r)
		var buf [utf8.UTFMax]byte
		l := utf8.EncodeRune(buf[:], rune(r))
		byteLevelEncodeUTF8[b][0] = buf[0]
		if l > 1 {
			byteLevelEncodeUTF8[b][1] = buf[1]
		}
		byteLevelEncodeLen[b] = uint8(l)
	}
}

func byteLevelEncodeFast(s string) string {
	if len(s) == 0 {
		return ""
	}
	i := 0
	for i < len(s) && s[i] >= '!' && s[i] <= '~' {
		i++
	}
	if i == len(s) {
		return s
	}
	total := i
	for j := i; j < len(s); j++ {
		total += int(byteLevelEncodeLen[s[j]])
	}
	var b strings.Builder
	b.Grow(total)
	b.WriteString(s[:i])
	for j := i; j < len(s); j++ {
		c := s[j]
		u := byteLevelEncodeUTF8[c]
		b.WriteByte(u[0])
		if byteLevelEncodeLen[c] == 2 {
			b.WriteByte(u[1])
		}
	}
	return b.String()
}

func byteLevelEncodeAppend(dst []byte, in string) []byte {
	for i := 0; i < len(in); i++ {
		c := in[i]
		u := byteLevelEncodeUTF8[c]
		if byteLevelEncodeLen[c] == 1 {
			dst = append(dst, u[0])
		} else {
			dst = append(dst, u[0], u[1])
		}
	}
	return dst
}

const (
	decodedFlagValid   uint8 = 1 << 0
	decodedFlagSpecial uint8 = 1 << 1
)

type decodedEntry struct {
	off    uint32
	length uint32
	flags  uint8
}

type decodedVocab struct {
	arena   []byte
	entries []decodedEntry
}

func compileDecodedVocab(t *Tokenizer) *decodedVocab {
	if t == nil || len(t.idToToken) == 0 {
		return &decodedVocab{}
	}
	n := len(t.idToToken)
	arenaCap := 0
	for _, piece := range t.idToToken {
		arenaCap += len(piece)
	}
	arena := make([]byte, 0, arenaCap)
	entries := make([]decodedEntry, n)

	if t.spm != nil {
		types := t.spm.types
		for id, piece := range t.idToToken {
			if id >= len(types) {
				continue
			}
			start := len(arena)
			switch types[id] {
			case spmUnknown, spmControl, spmUserDefined:
				arena = append(arena, piece...)
				entries[id] = decodedEntry{
					off:    uint32(start),
					length: uint32(len(arena) - start),
					flags:  decodedFlagValid | decodedFlagSpecial,
				}
			case spmNormal:
				arena = appendMetaspaceDecoded(arena, piece)
				entries[id] = decodedEntry{
					off:    uint32(start),
					length: uint32(len(arena) - start),
					flags:  decodedFlagValid,
				}
			case spmByte:
				b, _ := byteFallback(piece)
				arena = append(arena, b)
				entries[id] = decodedEntry{
					off:    uint32(start),
					length: 1,
					flags:  decodedFlagValid,
				}
			}
		}
		return &decodedVocab{arena: arena, entries: entries}
	}

	for id, piece := range t.idToToken {
		if piece == "" {
			continue
		}
		start := len(arena)
		if special, ok := t.special[id]; ok {
			arena = append(arena, special...)
			entries[id] = decodedEntry{
				off:    uint32(start),
				length: uint32(len(arena) - start),
				flags:  decodedFlagValid | decodedFlagSpecial,
			}
			continue
		}
		if lit, ok := t.addedLiteral[id]; ok {
			arena = append(arena, lit...)
			entries[id] = decodedEntry{
				off:    uint32(start),
				length: uint32(len(arena) - start),
				flags:  decodedFlagValid,
			}
			continue
		}
		if t.metaspace {
			if b, ok := byteFallback(piece); ok {
				arena = append(arena, b)
			} else {
				arena = appendMetaspaceDecoded(arena, piece)
			}
			entries[id] = decodedEntry{
				off:    uint32(start),
				length: uint32(len(arena) - start),
				flags:  decodedFlagValid,
			}
			continue
		}
		valid := true
		for _, r := range piece {
			if r < 0 || int(r) >= len(byteLevelDecodeTable) {
				valid = false
				break
			}
			b := byteLevelDecodeTable[r]
			if b < 0 {
				valid = false
				break
			}
			arena = append(arena, byte(b))
		}
		if !valid {
			arena = arena[:start]
			continue
		}
		entries[id] = decodedEntry{
			off:    uint32(start),
			length: uint32(len(arena) - start),
			flags:  decodedFlagValid,
		}
	}
	return &decodedVocab{arena: arena, entries: entries}
}

func (v *decodedVocab) decodeFast(t *Tokenizer, ids []int) (string, error) {
	if len(ids) == 0 {
		return "", nil
	}
	if v == nil {
		var b strings.Builder
		for _, id := range ids {
			decoded, err := t.decodeToken(id)
			if err != nil {
				return "", err
			}
			if decoded.isSpecial {
				b.WriteString(decoded.special)
			} else {
				b.Write(decoded.bytes)
			}
		}
		return b.String(), nil
	}
	entries := v.entries
	nEntries := len(entries)
	total := 0
	for _, id := range ids {
		if uint(id) >= uint(nEntries) {
			_, err := t.decodeToken(id)
			return "", err
		}
		e := entries[id]
		if e.flags&decodedFlagValid == 0 {
			_, err := t.decodeToken(id)
			return "", err
		}
		total += int(e.length)
	}
	if total == 0 {
		return "", nil
	}
	var b strings.Builder
	b.Grow(total)
	arena := v.arena
	for _, id := range ids {
		e := entries[id]
		b.Write(arena[e.off : e.off+e.length])
	}
	return b.String(), nil
}

func (v *decodedVocab) tokenBytesFast(id int) []byte {
	if v == nil || uint(id) >= uint(len(v.entries)) {
		return nil
	}
	e := v.entries[id]
	if e.flags&decodedFlagValid == 0 {
		return nil
	}
	return append([]byte(nil), v.arena[e.off:e.off+e.length]...)
}

func (v *decodedVocab) decodeTokenIntoFast(t *Tokenizer, dst []byte, id int) (decodedToken, error) {
	if v == nil {
		return t.decodeTokenInto(dst, id)
	}
	if uint(id) >= uint(len(v.entries)) {
		return t.decodeToken(id)
	}
	e := v.entries[id]
	if e.flags&decodedFlagValid == 0 {
		return t.decodeToken(id)
	}
	if e.flags&decodedFlagSpecial != 0 {
		if t != nil && t.spm != nil {
			return decodedToken{special: t.idToToken[id], isSpecial: true}, nil
		}
		if t != nil {
			return decodedToken{special: t.special[id], isSpecial: true}, nil
		}
		return decodedToken{special: string(v.arena[e.off : e.off+e.length]), isSpecial: true}, nil
	}
	b := v.arena[e.off : e.off+e.length]
	reserve := len(b)
	if t != nil && id < len(t.idToToken) && len(t.idToToken[id]) > reserve {
		reserve = len(t.idToToken[id])
	}
	out := reserveDecodedBytes(dst, reserve)
	out = append(out, b...)
	return decodedToken{bytes: out}, nil
}
