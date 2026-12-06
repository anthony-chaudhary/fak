package tokenizer

import (
	"reflect"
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

var (
	ptrPreTokByteLevel = reflect.ValueOf(preTokenizeByteLevel).Pointer()
	ptrPreTokQwen      = reflect.ValueOf(preTokenizeQwen).Pointer()
	ptrPreTokGLM4      = reflect.ValueOf(preTokenizeGLM4).Pointer()
	ptrPreTokDeepSeek3 = reflect.ValueOf(preTokenizeDeepSeek3).Pointer()
	ptrPreTokO200k     = reflect.ValueOf(preTokenizeO200k).Pointer()
)

func normalizeInvalidUTF8(s string) string {
	if utf8.ValidString(s) {
		return s
	}
	var b strings.Builder
	b.Grow(len(s))
	for i := 0; i < len(s); {
		r, size := utf8.DecodeRuneInString(s[i:])
		b.WriteRune(r)
		i += size
	}
	return b.String()
}

func decodeRuneAt(s string, i int) (rune, int) {
	if b := s[i]; b < utf8.RuneSelf {
		return rune(b), 1
	}
	return utf8.DecodeRuneInString(s[i:])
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

func isDigitRune(r rune) bool {
	if r < utf8.RuneSelf {
		return asciiClass[r]&asciiDigit != 0
	}
	return unicode.IsDigit(r)
}

func isWSRune(r rune) bool {
	if r < utf8.RuneSelf {
		return asciiClass[r]&asciiSpace != 0
	}
	return unicode.IsSpace(r)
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
	text = normalizeInvalidUTF8(text)
	n := len(text)
	for i := 0; i < n; {
		m := matchQwenAtBytes(text, i)
		if m <= 0 {
			_, m = decodeRuneAt(text, i)
		}
		if err := emit(text[i : i+m]); err != nil {
			return err
		}
		i += m
	}
	return nil
}

func forEachPieceGLM4(text string, emit func(string) error) error {
	text = normalizeInvalidUTF8(text)
	n := len(text)
	for i := 0; i < n; {
		m := matchGLM4AtBytes(text, i)
		if m <= 0 {
			_, m = decodeRuneAt(text, i)
		}
		if err := emit(text[i : i+m]); err != nil {
			return err
		}
		i += m
	}
	return nil
}

func matchGLM4AtBytes(s string, i int) int {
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
	return matchQwenAtBytes(s, i)
}

func matchQwenAtBytes(s string, i int) int {
	n := len(s)
	r, sz := decodeRuneAt(s, i)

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
		if r != '\r' && r != '\n' && !isLRune(r) && !isNRune(r) {
			j += sz
		}
		k := j
		for k < n {
			ok, csz := isLByte(s, k)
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
		for j < n {
			ok, csz := isNonSpaceAlnumByte(s, j)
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
		j := i
		lastNLEnd := -1
		lastRuneStart := i
		runeCount := 0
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
	text = normalizeInvalidUTF8(text)
	n := len(text)
	for i := 0; i < n; {
		m := matchO200kAtBytes(text, i)
		if m <= 0 {
			_, m = decodeRuneAt(text, i)
		}
		if err := emit(text[i : i+m]); err != nil {
			return err
		}
		i += m
	}
	return nil
}

func matchO200kAtBytes(s string, i int) int {
	n := len(s)
	r, sz := decodeRuneAt(s, i)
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
			if ok, _ := isNonSpaceAlnumByte(s, j+1); ok {
				j++
			}
		}
		start := j
		for j < n {
			ok, csz := isNonSpaceAlnumByte(s, j)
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
	j := i
	lastNLEnd := -1
	lastRuneStart := i
	runeCount := 0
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
	a := j
	for a < n {
		ok, sz := isO200kUpperByte(s, a)
		if !ok {
			break
		}
		a += sz
	}
	for x := a; ; {
		y := x
		for y < n {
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
	a := j
	for a < n {
		ok, sz := isO200kUpperByte(s, a)
		if !ok {
			break
		}
		a += sz
	}
	if a == j {
		return j
	}
	for a < n {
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
	text = normalizeInvalidUTF8(text)
	if text == "" {
		return nil
	}
	return ds3Stage1(text, 0, len(text), emit)
}

func ds3Stage1(s string, start, end int, emit func(string) error) error {
	gap := start
	for i := start; i < end; {
		m := matchDeepSeek3DigitsBytes(s, i, end)
		if m == 0 {
			_, sz := decodeRuneAt(s, i)
			i += sz
			continue
		}
		if i > gap {
			if err := ds3Stage2(s, gap, i, emit); err != nil {
				return err
			}
		}
		if err := ds3Stage2(s, i, i+m, emit); err != nil {
			return err
		}
		i += m
		gap = i
	}
	if gap < end {
		return ds3Stage2(s, gap, end, emit)
	}
	return nil
}

func ds3Stage2(s string, start, end int, emit func(string) error) error {
	gap := start
	for i := start; i < end; {
		m := matchDeepSeek3CJKBytes(s, i, end)
		if m == 0 {
			_, sz := decodeRuneAt(s, i)
			i += sz
			continue
		}
		if i > gap {
			if err := ds3Stage3(s, gap, i, emit); err != nil {
				return err
			}
		}
		if err := ds3Stage3(s, i, i+m, emit); err != nil {
			return err
		}
		i += m
		gap = i
	}
	if gap < end {
		return ds3Stage3(s, gap, end, emit)
	}
	return nil
}

func ds3Stage3(s string, start, end int, emit func(string) error) error {
	gap := start
	for i := start; i < end; {
		m := matchDeepSeek3MainBytes(s, i, end)
		if m == 0 {
			_, sz := decodeRuneAt(s, i)
			i += sz
			continue
		}
		if i > gap {
			if err := emit(s[gap:i]); err != nil {
				return err
			}
		}
		if err := emit(s[i : i+m]); err != nil {
			return err
		}
		i += m
		gap = i
	}
	if gap < end {
		return emit(s[gap:end])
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

func matchDeepSeek3MainBytes(s string, i, end int) int {
	r, sz := decodeRuneAt(s, i)

	if r < utf8.RuneSelf && asciiClass[r]&asciiPunct != 0 {
		j := i + 1
		for j < end && s[j] < utf8.RuneSelf && asciiClass[s[j]]&asciiLetter != 0 {
			j++
		}
		if j > i+1 {
			return j - i
		}
	}

	if r != '\r' && r != '\n' && !ds3LetterRune(r) && !ds3PunctOrSymbolRune(r) {
		j := i + sz
		for j < end {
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
		j := i + sz
		for j < end {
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
		for j < end {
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
	j := i
	lastNLEnd := -1
	lastRuneStart := i
	runeCount := 0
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
	n := 0
	for n < len(s) {
		ok, sz := isLByte(s, n)
		if !ok {
			break
		}
		n += sz
	}
	return n
}

func consumeNumberRunBytes(s string) int {
	n := 0
	for n < len(s) {
		ok, sz := isNByte(s, n)
		if !ok {
			break
		}
		n += sz
	}
	return n
}

func consumeSpaceRunBytes(s string) int {
	n := 0
	for n < len(s) {
		ok, sz := isWSByte(s, n)
		if !ok {
			break
		}
		n += sz
	}
	return n
}

func consumeNonSpaceAlnumRunBytes(s string) int {
	n := 0
	for n < len(s) {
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
		if spaces := leadingSpaces(s); spaces > 0 {
			if spaces == len(s) {
				return emit(s)
			}
			nextRune, _ := decodeRuneAt(s, spaces)
			nextIsDigit := isDigitRune(nextRune)
			if spaces > 1 || nextIsDigit {
				emitN := spaces
				if !nextIsDigit && s[spaces-1] == ' ' {
					emitN--
				}
				if emitN > 0 {
					if err := emit(s[:emitN]); err != nil {
						return err
					}
					s = s[emitN:]
					continue
				}
			}
			if s[0] == ' ' && !nextIsDigit {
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
		if isDigitRune(r) {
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
		if t.split == nil {
			return forEachPieceByteLevel(chunk, emit)
		}
		switch reflect.ValueOf(t.split).Pointer() {
		case ptrPreTokByteLevel:
			return forEachPieceByteLevel(chunk, emit)
		case ptrPreTokQwen:
			return forEachPieceQwen(chunk, emit)
		case ptrPreTokGLM4:
			return forEachPieceGLM4(chunk, emit)
		case ptrPreTokDeepSeek3:
			return forEachPieceDeepSeek3(chunk, emit)
		case ptrPreTokO200k:
			return forEachPieceO200k(chunk, emit)
		default:
			for _, p := range t.split(chunk) {
				if err := emit(p); err != nil {
					return err
				}
			}
			return nil
		}
	}
}
