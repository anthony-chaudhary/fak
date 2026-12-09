package tokenizer

import (
	"encoding/binary"
	"math/bits"
	"strings"
	"unicode"
	"unicode/utf8"
)

const (
	asciiLetter uint8 = 1 << iota
	asciiUpper
	asciiLower
	asciiDigit
	asciiSpace
	asciiPunct
	asciiNL
)

const (
	swarLoBit uint64 = 0x0101010101010101
	swarHiBit uint64 = 0x8080808080808080
	swarASCII uint64 = 0x7F7F7F7F7F7F7F7F
)

var asciiClass = func() [128]uint8 {
	var t [128]uint8
	for c := 'A'; c <= 'Z'; c++ {
		t[c] = asciiLetter | asciiUpper
	}
	for c := 'a'; c <= 'z'; c++ {
		t[c] = asciiLetter | asciiLower
	}
	for c := '0'; c <= '9'; c++ {
		t[c] = asciiDigit
	}
	t['\t'] = asciiSpace
	t['\v'] = asciiSpace
	t['\f'] = asciiSpace
	t[' '] = asciiSpace
	t['\r'] = asciiSpace | asciiNL
	t['\n'] = asciiSpace | asciiNL
	for c := 0x21; c <= 0x7E; c++ {
		if t[c] == 0 {
			t[c] = asciiPunct
		}
	}
	return t
}()

func loadUint64LE(s string, i int) uint64 {
	var buf [8]byte
	copy(buf[:], s[i:i+8])
	return binary.LittleEndian.Uint64(buf[:])
}

func swarIsRange(a uint64, lo, hi byte) uint64 {
	ge := (a + uint64(128-lo)*swarLoBit) & swarHiBit
	gt := (a + uint64(127-hi)*swarLoBit) & swarHiBit
	return ge &^ gt
}

func swarIsEq(a uint64, c byte) uint64 {
	z := a ^ (uint64(c) * swarLoBit)
	return ((z + swarASCII) & swarHiBit) ^ swarHiBit
}

func swarASCIILetterMask(a uint64) uint64 {
	return swarIsRange(a|0x2020202020202020, 'a', 'z')
}

func swarASCIIDigitMask(a uint64) uint64 {
	return swarIsRange(a, '0', '9')
}

func swarASCIISpaceMask(a uint64) uint64 {
	return swarIsEq(a, ' ') | swarIsRange(a, '\t', '\r')
}

func scanASCIILetterRun(s string, i, end int) int {
	for i+8 <= end {
		w := loadUint64LE(s, i)
		nonASCII := w & swarHiBit
		notLetter := (swarASCIILetterMask(w&swarASCII) ^ swarHiBit) | nonASCII
		if notLetter != 0 {
			return i + (bits.TrailingZeros64(notLetter) >> 3)
		}
		i += 8
	}
	for i < end && s[i] < utf8.RuneSelf && asciiClass[s[i]]&asciiLetter != 0 {
		i++
	}
	return i
}

func scanASCIIDigitRun(s string, i, end int) int {
	for i+8 <= end {
		w := loadUint64LE(s, i)
		nonASCII := w & swarHiBit
		notDigit := (swarASCIIDigitMask(w&swarASCII) ^ swarHiBit) | nonASCII
		if notDigit != 0 {
			return i + (bits.TrailingZeros64(notDigit) >> 3)
		}
		i += 8
	}
	for i < end && s[i] < utf8.RuneSelf && asciiClass[s[i]]&asciiDigit != 0 {
		i++
	}
	return i
}

func scanASCIISpaceRun(s string, i, end int) int {
	for i+8 <= end {
		w := loadUint64LE(s, i)
		nonASCII := w & swarHiBit
		notSpace := (swarASCIISpaceMask(w&swarASCII) ^ swarHiBit) | nonASCII
		if notSpace != 0 {
			return i + (bits.TrailingZeros64(notSpace) >> 3)
		}
		i += 8
	}
	for i < end && s[i] < utf8.RuneSelf && asciiClass[s[i]]&asciiSpace != 0 {
		i++
	}
	return i
}

func scanASCIINonSpaceAlnumRun(s string, i, end int) int {
	for i+8 <= end {
		w := loadUint64LE(s, i)
		nonASCII := w & swarHiBit
		a := w & swarASCII
		stop := swarASCIILetterMask(a) | swarASCIIDigitMask(a) | swarASCIISpaceMask(a) | nonASCII
		if stop != 0 {
			return i + (bits.TrailingZeros64(stop) >> 3)
		}
		i += 8
	}
	for i < end && s[i] < utf8.RuneSelf && asciiClass[s[i]]&(asciiSpace|asciiLetter|asciiDigit) == 0 {
		i++
	}
	return i
}

func scanASCIIUpperRun(s string, i, end int) int {
	for i+8 <= end {
		w := loadUint64LE(s, i)
		nonASCII := w & swarHiBit
		notUpper := (swarIsRange(w&swarASCII, 'A', 'Z') ^ swarHiBit) | nonASCII
		if notUpper != 0 {
			return i + (bits.TrailingZeros64(notUpper) >> 3)
		}
		i += 8
	}
	for i < end && s[i] < utf8.RuneSelf && asciiClass[s[i]]&asciiUpper != 0 {
		i++
	}
	return i
}

func scanASCIILowerRun(s string, i, end int) int {
	for i+8 <= end {
		w := loadUint64LE(s, i)
		nonASCII := w & swarHiBit
		notLower := (swarIsRange(w&swarASCII, 'a', 'z') ^ swarHiBit) | nonASCII
		if notLower != 0 {
			return i + (bits.TrailingZeros64(notLower) >> 3)
		}
		i += 8
	}
	for i < end && s[i] < utf8.RuneSelf && asciiClass[s[i]]&asciiLower != 0 {
		i++
	}
	return i
}

func scanASCIIPunctRun(s string, i, end int) int {
	for i+8 <= end {
		w := loadUint64LE(s, i)
		nonASCII := w & swarHiBit
		a := w & swarASCII
		inPrint := swarIsRange(a, 0x21, 0x7E)
		stop := (inPrint ^ swarHiBit) | swarASCIILetterMask(a) | swarASCIIDigitMask(a) | nonASCII
		if stop != 0 {
			return i + (bits.TrailingZeros64(stop) >> 3)
		}
		i += 8
	}
	for i < end && s[i] < utf8.RuneSelf && asciiClass[s[i]]&asciiPunct != 0 {
		i++
	}
	return i
}

func scanDS3NonDigitASCII(s string, i, end int) int {
	for i+8 <= end {
		w := loadUint64LE(s, i)
		nonASCII := w & swarHiBit
		stop := swarASCIIDigitMask(w&swarASCII) | nonASCII
		if stop != 0 {
			return i + (bits.TrailingZeros64(stop) >> 3)
		}
		i += 8
	}
	return i
}

func scanASCIIOnly(s string, i, end int) int {
	for i+8 <= end {
		w := loadUint64LE(s, i)
		if nonASCII := w & swarHiBit; nonASCII != 0 {
			return i + (bits.TrailingZeros64(nonASCII) >> 3)
		}
		i += 8
	}
	return i
}

func scanASCIISpaceRunWithNL(s string, i, end int) (int, int, int, int) {
	j := i
	lastNLEnd := -1
	lastRuneStart := i
	runeCount := 0
	for j+8 <= end {
		w := loadUint64LE(s, j)
		nonASCII := w & swarHiBit
		a := w & swarASCII
		notSpace := (swarASCIISpaceMask(a) ^ swarHiBit) | nonASCII
		if notSpace != 0 {
			break
		}
		if hasNL := swarIsEq(a, '\n') | swarIsEq(a, '\r'); hasNL != 0 {
			lastNLEnd = j + ((63 - bits.LeadingZeros64(hasNL)) >> 3) + 1
		}
		lastRuneStart = j + 7
		j += 8
		runeCount += 8
	}
	return j, lastNLEnd, lastRuneStart, runeCount
}

func replaceInvalidUTF8(s string) string {
	var b strings.Builder
	b.Grow(len(s) + 2)
	for i := 0; i < len(s); {
		r, size := utf8.DecodeRuneInString(s[i:])
		b.WriteRune(r)
		i += size
	}
	return b.String()
}

func emitNormalizedPiece(piece string, invalid bool, emit func(string) error) error {
	if invalid && !utf8.ValidString(piece) {
		return emit(replaceInvalidUTF8(piece))
	}
	return emit(piece)
}

func decodeRuneAt(s string, i int) (rune, int) {
	if b := s[i]; b < utf8.RuneSelf {
		return rune(b), 1
	}
	return utf8.DecodeRuneInString(s[i:])
}

func decodeRuneAtTrack(s string, i int, invalid *bool) (rune, int) {
	if b := s[i]; b < utf8.RuneSelf {
		return rune(b), 1
	}
	r, sz := utf8.DecodeRuneInString(s[i:])
	if r == utf8.RuneError && sz == 1 {
		*invalid = true
	}
	return r, sz
}

func asciiLowerByte(b byte) byte {
	if b >= 'A' && b <= 'Z' {
		return b + ('a' - 'A')
	}
	return b
}

func isLRune(r rune) bool {
	if r < utf8.RuneSelf {
		return asciiClass[r]&asciiLetter != 0
	}
	return unicode.IsLetter(r)
}

func isNRune(r rune) bool {
	if r < utf8.RuneSelf {
		return asciiClass[r]&asciiDigit != 0
	}
	return unicode.IsNumber(r)
}

func isWSRune(r rune) bool {
	if r < utf8.RuneSelf {
		return asciiClass[r]&asciiSpace != 0
	}
	return unicode.IsSpace(r)
}

func isQwenLRune(r rune) bool {
	if r < utf8.RuneSelf {
		return asciiClass[r]&asciiLetter != 0
	}
	return unicode.IsLetter(r) || unicode.IsMark(r)
}

func isQwenLByte(s string, i int) (bool, int) {
	if b := s[i]; b < utf8.RuneSelf {
		return asciiClass[b]&asciiLetter != 0, 1
	}
	r, sz := utf8.DecodeRuneInString(s[i:])
	return unicode.IsLetter(r) || unicode.IsMark(r), sz
}

func isQwenNonSpaceAlnumByteTrack(s string, i int, invalid *bool) (bool, int) {
	if b := s[i]; b < utf8.RuneSelf {
		return asciiClass[b]&(asciiSpace|asciiLetter|asciiDigit) == 0, 1
	}
	r, sz := utf8.DecodeRuneInString(s[i:])
	if r == utf8.RuneError && sz == 1 {
		*invalid = true
	}
	return !unicode.IsSpace(r) && !unicode.IsLetter(r) && !unicode.IsMark(r) && !unicode.IsNumber(r), sz
}

func isLByte(s string, i int) (bool, int) {
	if b := s[i]; b < utf8.RuneSelf {
		return asciiClass[b]&asciiLetter != 0, 1
	}
	r, sz := utf8.DecodeRuneInString(s[i:])
	return unicode.IsLetter(r), sz
}

func isNByte(s string, i int) (bool, int) {
	if b := s[i]; b < utf8.RuneSelf {
		return asciiClass[b]&asciiDigit != 0, 1
	}
	r, sz := utf8.DecodeRuneInString(s[i:])
	return unicode.IsNumber(r), sz
}

func isWSByte(s string, i int) (bool, int) {
	if b := s[i]; b < utf8.RuneSelf {
		return asciiClass[b]&asciiSpace != 0, 1
	}
	r, sz := utf8.DecodeRuneInString(s[i:])
	return unicode.IsSpace(r), sz
}

func isNonSpaceAlnumByte(s string, i int) (bool, int) {
	if b := s[i]; b < utf8.RuneSelf {
		return asciiClass[b]&(asciiSpace|asciiLetter|asciiDigit) == 0, 1
	}
	r, sz := utf8.DecodeRuneInString(s[i:])
	return !unicode.IsSpace(r) && !unicode.IsLetter(r) && !unicode.IsNumber(r), sz
}

func isNonSpaceAlnumByteTrack(s string, i int, invalid *bool) (bool, int) {
	if b := s[i]; b < utf8.RuneSelf {
		return asciiClass[b]&(asciiSpace|asciiLetter|asciiDigit) == 0, 1
	}
	r, sz := utf8.DecodeRuneInString(s[i:])
	if r == utf8.RuneError && sz == 1 {
		*invalid = true
	}
	return !unicode.IsSpace(r) && !unicode.IsLetter(r) && !unicode.IsNumber(r), sz
}

func isO200kUpperByte(s string, i int) (bool, int) {
	if b := s[i]; b < utf8.RuneSelf {
		return asciiClass[b]&asciiUpper != 0, 1
	}
	r, sz := utf8.DecodeRuneInString(s[i:])
	return unicode.IsOneOf(o200kUpper, r), sz
}

func isO200kLowerByte(s string, i int) (bool, int) {
	if b := s[i]; b < utf8.RuneSelf {
		return asciiClass[b]&asciiLower != 0, 1
	}
	r, sz := utf8.DecodeRuneInString(s[i:])
	return unicode.IsOneOf(o200kLower, r), sz
}

func isO200kPrefixRune(r rune) bool {
	if r < utf8.RuneSelf {
		return asciiClass[r]&(asciiNL|asciiLetter|asciiDigit) == 0
	}
	return !unicode.IsLetter(r) && !unicode.IsNumber(r)
}

func ds3SpaceRune(r rune) bool {
	if r < utf8.RuneSelf {
		return asciiClass[r]&asciiSpace != 0
	}
	return unicode.IsSpace(r)
}

func ds3SpaceByte(s string, i int) (bool, int) {
	if b := s[i]; b < utf8.RuneSelf {
		return asciiClass[b]&asciiSpace != 0, 1
	}
	r, sz := utf8.DecodeRuneInString(s[i:])
	return unicode.IsSpace(r), sz
}

func ds3NumberByte(s string, i int) (bool, int) {
	if b := s[i]; b < utf8.RuneSelf {
		return asciiClass[b]&asciiDigit != 0, 1
	}
	r, sz := utf8.DecodeRuneInString(s[i:])
	return !unicode.IsSpace(r) && unicode.IsNumber(r), sz
}

func ds3LetterRune(r rune) bool {
	if r < utf8.RuneSelf {
		return asciiClass[r]&asciiLetter != 0
	}
	return !unicode.IsSpace(r) && (unicode.IsLetter(r) || (r >= 0x2EBF0 && r <= 0x2EE5D))
}

func ds3LetterOrMarkRune(r rune) bool {
	if r < utf8.RuneSelf {
		return asciiClass[r]&asciiLetter != 0
	}
	return !unicode.IsSpace(r) && (unicode.IsLetter(r) || (r >= 0x2EBF0 && r <= 0x2EE5D) || unicode.Is(unicode.M, r))
}

func ds3LetterOrMarkByte(s string, i int) (bool, int) {
	if b := s[i]; b < utf8.RuneSelf {
		return asciiClass[b]&asciiLetter != 0, 1
	}
	r, sz := utf8.DecodeRuneInString(s[i:])
	return !unicode.IsSpace(r) && (unicode.IsLetter(r) || (r >= 0x2EBF0 && r <= 0x2EE5D) || unicode.Is(unicode.M, r)), sz
}

func ds3PunctOrSymbolRune(r rune) bool {
	if r < utf8.RuneSelf {
		return asciiClass[r]&asciiPunct != 0
	}
	return !unicode.IsSpace(r) && (unicode.IsPunct(r) || unicode.IsSymbol(r) ||
		(r >= 0x2FFC && r <= 0x2FFF) || r == 0x31EF)
}

func ds3PunctOrSymbolByte(s string, i int) (bool, int) {
	if b := s[i]; b < utf8.RuneSelf {
		return asciiClass[b]&asciiPunct != 0, 1
	}
	r, sz := utf8.DecodeRuneInString(s[i:])
	return !unicode.IsSpace(r) && (unicode.IsPunct(r) || unicode.IsSymbol(r) ||
		(r >= 0x2FFC && r <= 0x2FFF) || r == 0x31EF), sz
}

func forEachPieceQwen(text string, emit func(string) error) error {
	n := len(text)
	for i := 0; i < n; {
		invalid := false
		m := matchQwenAtBytes(text, i, &invalid)
		if m <= 0 {
			_, m = decodeRuneAtTrack(text, i, &invalid)
		}
		if err := emitNormalizedPiece(text[i:i+m], invalid, emit); err != nil {
			return err
		}
		i += m
	}
	return nil
}

func forEachPieceGLM4(text string, emit func(string) error) error {
	n := len(text)
	for i := 0; i < n; {
		invalid := false
		m := matchGLM4AtBytes(text, i, &invalid)
		if m <= 0 {
			_, m = decodeRuneAtTrack(text, i, &invalid)
		}
		if err := emitNormalizedPiece(text[i:i+m], invalid, emit); err != nil {
			return err
		}
		i += m
	}
	return nil
}

func matchGLM4AtBytes(s string, i int, invalid *bool) int {
	if ok, sz := isNByte(s, i); ok {
		j := i + sz
		for count := 1; j < len(s) && count < 3; count++ {
			ok2, sz2 := isNByte(s, j)
			if !ok2 {
				break
			}
			j += sz2
		}
		return j - i
	}
	return matchQwenAtBytes(s, i, invalid)
}

func matchQwenAtBytes(s string, i int, invalid *bool) int {
	n := len(s)
	r, sz := decodeRuneAtTrack(s, i, invalid)

	if r == '\'' && i+1 < n {
		c1 := asciiLowerByte(s[i+1])
		if i+2 < n {
			c2 := asciiLowerByte(s[i+2])
			if (c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l') {
				return 3
			}
		}
		if c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd' {
			return 2
		}
	}

	{
		j := i
		if r != '\r' && r != '\n' && !isQwenLRune(r) && !isNRune(r) {
			j += sz
		}
		k := scanASCIILetterRun(s, j, n)
		for k < n {
			if s[k] < utf8.RuneSelf {
				if asciiClass[s[k]]&asciiLetter == 0 {
					break
				}
				k = scanASCIILetterRun(s, k, n)
				continue
			}
			ok, csz := isQwenLByte(s, k)
			if !ok {
				break
			}
			k += csz
		}
		if k > j {
			return k - i
		}
	}

	if isNRune(r) {
		return sz
	}

	{
		j := i
		if r == ' ' {
			j++
		}
		start := j
		j = scanASCIINonSpaceAlnumRun(s, j, n)
		for j < n {
			if s[j] < utf8.RuneSelf {
				if asciiClass[s[j]]&(asciiSpace|asciiLetter|asciiDigit) != 0 {
					break
				}
				j = scanASCIINonSpaceAlnumRun(s, j, n)
				continue
			}
			ok, csz := isQwenNonSpaceAlnumByteTrack(s, j, invalid)
			if !ok {
				break
			}
			j += csz
		}
		if j > start {
			for j < n && (s[j] == '\r' || s[j] == '\n') {
				j++
			}
			return j - i
		}
	}

	if isWSRune(r) {
		j, lastNLEnd, lastRuneStart, runeCount := scanASCIISpaceRunWithNL(s, i, n)
		for j < n {
			ok, csz := isWSByte(s, j)
			if !ok {
				break
			}
			if s[j] == '\r' || s[j] == '\n' {
				lastNLEnd = j + 1
			}
			lastRuneStart = j
			j += csz
			runeCount++
		}
		if lastNLEnd >= 0 {
			return lastNLEnd - i
		}
		if j == n || runeCount < 2 {
			return j - i
		}
		return lastRuneStart - i
	}

	return 0
}

func forEachPieceO200k(text string, emit func(string) error) error {
	n := len(text)
	for i := 0; i < n; {
		invalid := false
		m := matchO200kAtBytes(text, i, &invalid)
		if m <= 0 {
			_, m = decodeRuneAtTrack(text, i, &invalid)
		}
		if err := emitNormalizedPiece(text[i:i+m], invalid, emit); err != nil {
			return err
		}
		i += m
	}
	return nil
}

func matchO200kAtBytes(s string, i int, invalid *bool) int {
	n := len(s)
	r, sz := decodeRuneAtTrack(s, i, invalid)
	prefixedOK := isO200kPrefixRune(r) && i+sz < n

	if prefixedOK {
		if end := o200kWordLowerTailBytes(s, i+sz); end > i+sz {
			return end + o200kContractionBytes(s, end) - i
		}
	}
	if end := o200kWordLowerTailBytes(s, i); end > i {
		return end + o200kContractionBytes(s, end) - i
	}
	if prefixedOK {
		if end := o200kWordUpperHeadBytes(s, i+sz); end > i+sz {
			return end + o200kContractionBytes(s, end) - i
		}
	}
	if end := o200kWordUpperHeadBytes(s, i); end > i {
		return end + o200kContractionBytes(s, end) - i
	}

	if isNRune(r) {
		j := i + sz
		for count := 1; j < n && count < 3; count++ {
			ok, csz := isNByte(s, j)
			if !ok {
				break
			}
			j += csz
		}
		return j - i
	}

	{
		j := i
		if r == ' ' && j+1 < n {
			if ok, _ := isNonSpaceAlnumByteTrack(s, j+1, invalid); ok {
				j++
			}
		}
		start := j
		j = scanASCIINonSpaceAlnumRun(s, j, n)
		for j < n {
			if s[j] < utf8.RuneSelf {
				if asciiClass[s[j]]&(asciiSpace|asciiLetter|asciiDigit) != 0 {
					break
				}
				j = scanASCIINonSpaceAlnumRun(s, j, n)
				continue
			}
			ok, csz := isNonSpaceAlnumByteTrack(s, j, invalid)
			if !ok {
				break
			}
			j += csz
		}
		if j > start {
			for j < n && (s[j] == '\r' || s[j] == '\n' || s[j] == '/') {
				j++
			}
			return j - i
		}
	}

	if !isWSRune(r) {
		return 0
	}
	j, lastNLEnd, lastRuneStart, runeCount := scanASCIISpaceRunWithNL(s, i, n)
	for j < n {
		ok, csz := isWSByte(s, j)
		if !ok {
			break
		}
		if s[j] == '\r' || s[j] == '\n' {
			lastNLEnd = j + 1
		}
		lastRuneStart = j
		j += csz
		runeCount++
	}
	if lastNLEnd >= 0 {
		return lastNLEnd - i
	}
	if j < n && runeCount >= 2 {
		return lastRuneStart - i
	}
	return j - i
}

func o200kWordLowerTailBytes(s string, j int) int {
	n := len(s)
	a := scanASCIIUpperRun(s, j, n)
	for a < n {
		if s[a] < utf8.RuneSelf {
			if asciiClass[s[a]]&asciiUpper == 0 {
				break
			}
			a = scanASCIIUpperRun(s, a, n)
			continue
		}
		ok, sz := isO200kUpperByte(s, a)
		if !ok {
			break
		}
		a += sz
	}
	for x := a; ; {
		y := scanASCIILowerRun(s, x, n)
		for y < n {
			if s[y] < utf8.RuneSelf {
				if asciiClass[s[y]]&asciiLower == 0 {
					break
				}
				y = scanASCIILowerRun(s, y, n)
				continue
			}
			ok, sz := isO200kLowerByte(s, y)
			if !ok {
				break
			}
			y += sz
		}
		if y > x {
			return y
		}
		if x == j {
			break
		}
		if s[x-1] < utf8.RuneSelf {
			x--
		} else {
			_, sz := utf8.DecodeLastRuneInString(s[j:x])
			x -= sz
		}
	}
	return j
}

func o200kWordUpperHeadBytes(s string, j int) int {
	n := len(s)
	a := scanASCIIUpperRun(s, j, n)
	for a < n {
		if s[a] < utf8.RuneSelf {
			if asciiClass[s[a]]&asciiUpper == 0 {
				break
			}
			a = scanASCIIUpperRun(s, a, n)
			continue
		}
		ok, sz := isO200kUpperByte(s, a)
		if !ok {
			break
		}
		a += sz
	}
	if a == j {
		return j
	}
	a = scanASCIILowerRun(s, a, n)
	for a < n {
		if s[a] < utf8.RuneSelf {
			if asciiClass[s[a]]&asciiLower == 0 {
				break
			}
			a = scanASCIILowerRun(s, a, n)
			continue
		}
		ok, sz := isO200kLowerByte(s, a)
		if !ok {
			break
		}
		a += sz
	}
	return a
}

func o200kContractionBytes(s string, k int) int {
	n := len(s)
	if k+1 >= n || s[k] != '\'' {
		return 0
	}
	c1 := asciiLowerByte(s[k+1])
	switch c1 {
	case 's', 't', 'm', 'd':
		return 2
	case 'r', 'v', 'l':
		if k+2 < n {
			c2 := asciiLowerByte(s[k+2])
			if (c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l') {
				return 3
			}
		}
	}
	return 0
}

func forEachPieceDeepSeek3(text string, emit func(string) error) error {
	if text == "" {
		return nil
	}
	sawInvalid := false
	return ds3Stage1(text, 0, len(text), &sawInvalid, emit)
}

func ds3Stage1(s string, start, end int, sawInvalid *bool, emit func(string) error) error {
	gap := start
	for i := start; i < end; {
		i = scanDS3NonDigitASCII(s, i, end)
		if i >= end {
			break
		}
		m := matchDeepSeek3DigitsBytes(s, i, end)
		if m == 0 {
			_, sz := decodeRuneAtTrack(s, i, sawInvalid)
			i += sz
			continue
		}
		if i > gap {
			if err := ds3Stage2(s, gap, i, sawInvalid, emit); err != nil {
				return err
			}
		}
		if err := ds3Stage2(s, i, i+m, sawInvalid, emit); err != nil {
			return err
		}
		i += m
		gap = i
	}
	if gap < end {
		return ds3Stage2(s, gap, end, sawInvalid, emit)
	}
	return nil
}

func ds3Stage2(s string, start, end int, sawInvalid *bool, emit func(string) error) error {
	gap := start
	for i := start; i < end; {
		i = scanASCIIOnly(s, i, end)
		if i >= end {
			break
		}
		m := matchDeepSeek3CJKBytes(s, i, end)
		if m == 0 {
			_, sz := decodeRuneAtTrack(s, i, sawInvalid)
			i += sz
			continue
		}
		if i > gap {
			if err := ds3Stage3(s, gap, i, sawInvalid, emit); err != nil {
				return err
			}
		}
		if err := ds3Stage3(s, i, i+m, sawInvalid, emit); err != nil {
			return err
		}
		i += m
		gap = i
	}
	if gap < end {
		return ds3Stage3(s, gap, end, sawInvalid, emit)
	}
	return nil
}

func ds3Stage3(s string, start, end int, sawInvalid *bool, emit func(string) error) error {
	gap := start
	for i := start; i < end; {
		m := matchDeepSeek3MainBytes(s, i, end, sawInvalid)
		if m == 0 {
			_, sz := decodeRuneAtTrack(s, i, sawInvalid)
			i += sz
			continue
		}
		if i > gap {
			if err := emitNormalizedPiece(s[gap:i], *sawInvalid, emit); err != nil {
				return err
			}
		}
		if err := emitNormalizedPiece(s[i:i+m], *sawInvalid, emit); err != nil {
			return err
		}
		i += m
		gap = i
	}
	if gap < end {
		return emitNormalizedPiece(s[gap:end], *sawInvalid, emit)
	}
	return nil
}

func matchDeepSeek3DigitsBytes(s string, i, end int) int {
	j := i
	for count := 0; j < end && count < 3; count++ {
		ok, sz := ds3NumberByte(s, j)
		if !ok {
			break
		}
		j += sz
	}
	return j - i
}

func matchDeepSeek3CJKBytes(s string, i, end int) int {
	j := i
	for j < end {
		if s[j] < utf8.RuneSelf {
			break
		}
		r, sz := utf8.DecodeRuneInString(s[j:])
		if !((r >= 0x4E00 && r <= 0x9FA5) || (r >= 0x3040 && r <= 0x30FF)) {
			break
		}
		j += sz
	}
	return j - i
}

func matchDeepSeek3MainBytes(s string, i, end int, sawInvalid *bool) int {
	r, sz := decodeRuneAtTrack(s, i, sawInvalid)

	if r < utf8.RuneSelf && asciiClass[r]&asciiPunct != 0 {
		j := scanASCIILetterRun(s, i+1, end)
		if j > i+1 {
			return j - i
		}
	}

	if r != '\r' && r != '\n' && !ds3LetterRune(r) && !ds3PunctOrSymbolRune(r) {
		j := scanASCIILetterRun(s, i+sz, end)
		for j < end {
			if s[j] < utf8.RuneSelf {
				if asciiClass[s[j]]&asciiLetter == 0 {
					break
				}
				j = scanASCIILetterRun(s, j, end)
				continue
			}
			ok, csz := ds3LetterOrMarkByte(s, j)
			if !ok {
				break
			}
			j += csz
		}
		if j > i+sz {
			return j - i
		}
	}
	if ds3LetterOrMarkRune(r) {
		j := scanASCIILetterRun(s, i+sz, end)
		for j < end {
			if s[j] < utf8.RuneSelf {
				if asciiClass[s[j]]&asciiLetter == 0 {
					break
				}
				j = scanASCIILetterRun(s, j, end)
				continue
			}
			ok, csz := ds3LetterOrMarkByte(s, j)
			if !ok {
				break
			}
			j += csz
		}
		return j - i
	}

	{
		j := i
		if r == ' ' {
			j++
		}
		start := j
		j = scanASCIIPunctRun(s, j, end)
		for j < end {
			if s[j] < utf8.RuneSelf {
				if asciiClass[s[j]]&asciiPunct == 0 {
					break
				}
				j = scanASCIIPunctRun(s, j, end)
				continue
			}
			ok, csz := ds3PunctOrSymbolByte(s, j)
			if !ok {
				break
			}
			j += csz
		}
		if j > start {
			for j < end && (s[j] == '\r' || s[j] == '\n') {
				j++
			}
			return j - i
		}
	}

	if !ds3SpaceRune(r) {
		return 0
	}
	j, lastNLEnd, lastRuneStart, runeCount := scanASCIISpaceRunWithNL(s, i, end)
	for j < end {
		ok, csz := ds3SpaceByte(s, j)
		if !ok {
			break
		}
		if s[j] == '\r' || s[j] == '\n' {
			lastNLEnd = j + 1
		}
		lastRuneStart = j
		j += csz
		runeCount++
	}
	if lastNLEnd >= 0 {
		return lastNLEnd - i
	}
	if j == end || runeCount == 1 {
		return j - i
	}
	return lastRuneStart - i
}

func matchByteLevelContraction(s string) int {
	if len(s) < 2 || s[0] != '\'' {
		return 0
	}
	switch s[1] {
	case 's', 't', 'm', 'd':
		return 2
	case 'r', 'v':
		if len(s) >= 3 && s[2] == 'e' {
			return 3
		}
	case 'l':
		if len(s) >= 3 && s[2] == 'l' {
			return 3
		}
	}
	return 0
}

func consumeLetterRunBytes(s string) int {
	n := scanASCIILetterRun(s, 0, len(s))
	for n < len(s) {
		if s[n] < utf8.RuneSelf {
			if asciiClass[s[n]]&asciiLetter == 0 {
				break
			}
			n = scanASCIILetterRun(s, n, len(s))
			continue
		}
		ok, sz := isLByte(s, n)
		if !ok {
			break
		}
		n += sz
	}
	return n
}

func consumeNumberRunBytes(s string) int {
	n := scanASCIIDigitRun(s, 0, len(s))
	for n < len(s) {
		if s[n] < utf8.RuneSelf {
			if asciiClass[s[n]]&asciiDigit == 0 {
				break
			}
			n = scanASCIIDigitRun(s, n, len(s))
			continue
		}
		ok, sz := isNByte(s, n)
		if !ok {
			break
		}
		n += sz
	}
	return n
}

func consumeSpaceRunBytes(s string) int {
	n := scanASCIISpaceRun(s, 0, len(s))
	for n < len(s) {
		if s[n] < utf8.RuneSelf {
			if asciiClass[s[n]]&asciiSpace == 0 {
				break
			}
			n = scanASCIISpaceRun(s, n, len(s))
			continue
		}
		ok, sz := isWSByte(s, n)
		if !ok {
			break
		}
		n += sz
	}
	return n
}

func consumeNonSpaceAlnumRunBytes(s string) int {
	n := scanASCIINonSpaceAlnumRun(s, 0, len(s))
	for n < len(s) {
		if s[n] < utf8.RuneSelf {
			if asciiClass[s[n]]&(asciiSpace|asciiLetter|asciiDigit) != 0 {
				break
			}
			n = scanASCIINonSpaceAlnumRun(s, n, len(s))
			continue
		}
		ok, sz := isNonSpaceAlnumByte(s, n)
		if !ok {
			break
		}
		n += sz
	}
	return n
}

func consumeNonSpaceWithOptionalSpaceBytes(s string) int {
	if len(s) <= 1 || s[0] != ' ' {
		return len(s)
	}
	r, size := decodeRuneAt(s, 1)
	if isLRune(r) {
		return 1 + size + consumeLetterRunBytes(s[1+size:])
	}
	if !isWSRune(r) && !isLRune(r) && !isNRune(r) {
		return 1 + size + consumeNonSpaceAlnumRunBytes(s[1+size:])
	}
	return 1
}

func forEachPieceByteLevel(text string, emit func(string) error) error {
	s := text
	for len(s) > 0 {
		if spaces := consumeSpaceRunBytes(s); spaces > 0 {
			if spaces == len(s) {
				return emit(s)
			}
			nextRune, _ := decodeRuneAt(s, spaces)
			if isNRune(nextRune) {
				if err := emit(s[:spaces]); err != nil {
					return err
				}
				s = s[spaces:]
				continue
			}
			lastSize := 1
			if s[spaces-1] >= utf8.RuneSelf {
				_, lastSize = utf8.DecodeLastRuneInString(s[:spaces])
			}
			if spaces > lastSize {
				emitN := spaces - lastSize
				if err := emit(s[:emitN]); err != nil {
					return err
				}
				s = s[emitN:]
				continue
			}
			if s[0] == ' ' {
				n := consumeNonSpaceWithOptionalSpaceBytes(s)
				if err := emit(s[:n]); err != nil {
					return err
				}
				s = s[n:]
				continue
			}
			if err := emit(s[:spaces]); err != nil {
				return err
			}
			s = s[spaces:]
			continue
		}
		if n := matchByteLevelContraction(s); n > 0 {
			if err := emit(s[:n]); err != nil {
				return err
			}
			s = s[n:]
			continue
		}
		r, size := decodeRuneAt(s, 0)
		if isNRune(r) {
			if err := emit(s[:size]); err != nil {
				return err
			}
			s = s[size:]
			continue
		}
		if isLRune(r) {
			n := size + consumeLetterRunBytes(s[size:])
			if err := emit(s[:n]); err != nil {
				return err
			}
			s = s[n:]
			continue
		}
		if !isWSRune(r) && !isLRune(r) && !isNRune(r) {
			n := size + consumeNonSpaceAlnumRunBytes(s[size:])
			if err := emit(s[:n]); err != nil {
				return err
			}
			s = s[n:]
			continue
		}
		if err := emit(s[:size]); err != nil {
			return err
		}
		s = s[size:]
	}
	return nil
}

func forEachPieceHFByteLevel(text string, emit func(string) error) error {
	for text != "" {
		if n := matchByteLevelContraction(text); n > 0 {
			if err := emit(text[:n]); err != nil {
				return err
			}
			text = text[n:]
			continue
		}
		r, size := decodeRuneAt(text, 0)
		start := 0
		if r == ' ' && size < len(text) {
			next, nextSize := decodeRuneAt(text, size)
			if !isWSRune(next) {
				start, r, size = size, next, nextSize
			}
		}
		var end int
		switch {
		case isLRune(r):
			end = start + size + consumeLetterRunBytes(text[start+size:])
		case isNRune(r):
			end = start + size + consumeNumberRunBytes(text[start+size:])
		case isWSRune(r):
			end = size + consumeSpaceRunBytes(text[size:])
			if end < len(text) && end > size {
				if text[end-1] < utf8.RuneSelf {
					end--
				} else {
					_, lastSize := utf8.DecodeLastRuneInString(text[:end])
					end -= lastSize
				}
			}
		default:
			end = start + size + consumeNonSpaceAlnumRunBytes(text[start+size:])
		}
		if err := emit(text[:end]); err != nil {
			return err
		}
		text = text[end:]
	}
	return nil
}

func (t *Tokenizer) forEachOrdinaryPiece(chunk string, emit func(string) error) error {
	if chunk == "" {
		return nil
	}
	if t.metaspace {
		return emit(chunk)
	}
	if t.prefixSpace && chunk[0] != ' ' {
		chunk = " " + chunk
	}
	switch t.hfByteLevel {
	case hfByteLevelWhole:
		return emit(chunk)
	case hfByteLevelRegex:
		return forEachPieceHFByteLevel(chunk, emit)
	default:
		if t.customSplit && t.split != nil {
			for _, p := range t.split(chunk) {
				if err := emit(p); err != nil {
					return err
				}
			}
			return nil
		}
		return forEachPieceByKind(t.preTokKind, chunk, emit)
	}
}
