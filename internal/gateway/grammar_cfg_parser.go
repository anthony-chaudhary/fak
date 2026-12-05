package gateway

import (
	"encoding/hex"
	"fmt"
	"slices"
	"strconv"
	"strings"
	"unicode/utf8"
)

type cfgTokKind int

const (
	cfgTokEOF cfgTokKind = iota
	cfgTokIdent
	cfgTokDef
	cfgTokPipe
	cfgTokLParen
	cfgTokRParen
	cfgTokStar
	cfgTokPlus
	cfgTokQuest
	cfgTokLiteral
	cfgTokCharClass
)

type cfgToken struct {
	kind   cfgTokKind
	text   string
	negate bool
	ranges []runeRange
	pos    int
}

func CompileCFGGrammar(source string) (*CompiledGrammar, error) {
	if len(source) > maxGrammarSchemaBytes {
		return nil, fmt.Errorf("%w: CFG source exceeds %d bytes", ErrUnsupportedGrammar, maxGrammarSchemaBytes)
	}
	toks, err := lexCFGGrammar(source)
	if err != nil {
		return nil, err
	}
	if len(toks) == 0 || (len(toks) == 1 && toks[0].kind == cfgTokEOF) {
		return nil, fmt.Errorf("%w: empty CFG grammar", ErrInvalidGrammar)
	}
	p := &cfgTextParser{
		toks: toks,
		b:    newCFGBuilder(),
	}
	if err := p.parseAll(); err != nil {
		return nil, err
	}
	startRule := -1
	if id, ok := p.b.ruleMap["root"]; ok {
		startRule = id
	} else if id, ok := p.b.ruleMap["start"]; ok {
		startRule = id
	} else if p.firstRule >= 0 {
		startRule = p.firstRule
	}
	if startRule < 0 {
		return nil, fmt.Errorf("%w: no rules declared", ErrInvalidGrammar)
	}
	for name, id := range p.b.ruleMap {
		if len(p.b.rules[id].prods) == 0 {
			return nil, fmt.Errorf("%w: undefined rule %q", ErrInvalidGrammar, name)
		}
	}
	return p.b.finalize(startRule)
}

func lexCFGGrammar(src string) ([]cfgToken, error) {
	var toks []cfgToken
	i := 0
	for i < len(src) {
		ch := src[i]
		if ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n' {
			i++
			continue
		}
		if ch == '#' {
			for i < len(src) && src[i] != '\n' {
				i++
			}
			continue
		}
		if ch == '/' && i+1 < len(src) && src[i+1] == '/' {
			for i < len(src) && src[i] != '\n' {
				i++
			}
			continue
		}
		if strings.HasPrefix(src[i:], "::=") {
			toks = append(toks, cfgToken{kind: cfgTokDef, pos: i})
			i += 3
			continue
		}
		switch ch {
		case ':':
			toks = append(toks, cfgToken{kind: cfgTokDef, pos: i})
			i++
		case '|':
			toks = append(toks, cfgToken{kind: cfgTokPipe, pos: i})
			i++
		case '(':
			toks = append(toks, cfgToken{kind: cfgTokLParen, pos: i})
			i++
		case ')':
			toks = append(toks, cfgToken{kind: cfgTokRParen, pos: i})
			i++
		case '*':
			toks = append(toks, cfgToken{kind: cfgTokStar, pos: i})
			i++
		case '+':
			toks = append(toks, cfgToken{kind: cfgTokPlus, pos: i})
			i++
		case '?':
			toks = append(toks, cfgToken{kind: cfgTokQuest, pos: i})
			i++
		case '"', '\'':
			lit, next, err := lexCFGLiteral(src, i)
			if err != nil {
				return nil, err
			}
			toks = append(toks, cfgToken{kind: cfgTokLiteral, text: lit, pos: i})
			i = next
		case '[':
			neg, ranges, next, err := lexCFGCharClass(src, i)
			if err != nil {
				return nil, err
			}
			toks = append(toks, cfgToken{kind: cfgTokCharClass, negate: neg, ranges: ranges, pos: i})
			i = next
		default:
			if isCFGIdentStart(ch) {
				start := i
				i++
				for i < len(src) && isCFGIdentCont(src[i]) {
					i++
				}
				toks = append(toks, cfgToken{kind: cfgTokIdent, text: src[start:i], pos: start})
				continue
			}
			return nil, fmt.Errorf("%w: unexpected character %q at offset %d", ErrInvalidGrammar, ch, i)
		}
	}
	toks = append(toks, cfgToken{kind: cfgTokEOF, pos: len(src)})
	return toks, nil
}

func isCFGIdentStart(b byte) bool {
	return (b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z') || b == '_'
}

func isCFGIdentCont(b byte) bool {
	return isCFGIdentStart(b) || (b >= '0' && b <= '9') || b == '-'
}

func lexCFGEscape(src string, i int) (rune, int, error) {
	if i >= len(src) {
		return 0, i, fmt.Errorf("%w: unterminated escape at offset %d", ErrInvalidGrammar, i)
	}
	switch src[i] {
	case 'n':
		return '\n', i + 1, nil
	case 'r':
		return '\r', i + 1, nil
	case 't':
		return '\t', i + 1, nil
	case '\\':
		return '\\', i + 1, nil
	case '"':
		return '"', i + 1, nil
	case '\'':
		return '\'', i + 1, nil
	case ']':
		return ']', i + 1, nil
	case '[':
		return '[', i + 1, nil
	case '-':
		return '-', i + 1, nil
	case 'x':
		if i+3 > len(src) {
			return 0, i, fmt.Errorf("%w: short \\x escape at offset %d", ErrInvalidGrammar, i)
		}
		b, err := hex.DecodeString(src[i+1 : i+3])
		if err != nil {
			return 0, i, fmt.Errorf("%w: invalid \\x escape at offset %d", ErrInvalidGrammar, i)
		}
		return rune(b[0]), i + 3, nil
	case 'u':
		if i+5 > len(src) {
			return 0, i, fmt.Errorf("%w: short \\u escape at offset %d", ErrInvalidGrammar, i)
		}
		v, err := strconv.ParseUint(src[i+1:i+5], 16, 32)
		if err != nil {
			return 0, i, fmt.Errorf("%w: invalid \\u escape at offset %d", ErrInvalidGrammar, i)
		}
		return rune(v), i + 5, nil
	default:
		r, w := utf8.DecodeRuneInString(src[i:])
		return r, i + w, nil
	}
}

func lexCFGLiteral(src string, start int) (string, int, error) {
	quote := src[start]
	i := start + 1
	var buf strings.Builder
	for i < len(src) {
		if src[i] == quote {
			return buf.String(), i + 1, nil
		}
		if src[i] == '\\' {
			if i+2 <= len(src) && src[i+1] == 'x' {
				if i+4 > len(src) {
					return "", i, fmt.Errorf("%w: short \\x escape at offset %d", ErrInvalidGrammar, i)
				}
				b, err := hex.DecodeString(src[i+2 : i+4])
				if err != nil {
					return "", i, fmt.Errorf("%w: invalid \\x escape at offset %d", ErrInvalidGrammar, i)
				}
				buf.WriteByte(b[0])
				i += 4
				continue
			}
			r, next, err := lexCFGEscape(src, i+1)
			if err != nil {
				return "", i, err
			}
			buf.WriteRune(r)
			i = next
			continue
		}
		r, w := utf8.DecodeRuneInString(src[i:])
		buf.WriteRune(r)
		i += w
	}
	return "", start, fmt.Errorf("%w: unterminated string literal at offset %d", ErrInvalidGrammar, start)
}

func lexCFGCharClass(src string, start int) (bool, []runeRange, int, error) {
	i := start + 1
	negate := false
	if i < len(src) && src[i] == '^' {
		negate = true
		i++
	}
	var ranges []runeRange
	first := true
	for i < len(src) {
		if src[i] == ']' && !first {
			return negate, mergeRuneRanges(ranges), i + 1, nil
		}
		first = false
		var lo rune
		if src[i] == '\\' {
			if i+1 < len(src) {
				switch src[i+1] {
				case 'd':
					ranges = append(ranges, runeRange{lo: '0', hi: '9'})
					i += 2
					continue
				case 's':
					ranges = append(ranges,
						runeRange{lo: '\t', hi: '\n'},
						runeRange{lo: '\r', hi: '\r'},
						runeRange{lo: ' ', hi: ' '},
					)
					i += 2
					continue
				case 'w':
					ranges = append(ranges,
						runeRange{lo: '0', hi: '9'},
						runeRange{lo: 'A', hi: 'Z'},
						runeRange{lo: '_', hi: '_'},
						runeRange{lo: 'a', hi: 'z'},
					)
					i += 2
					continue
				}
			}
			r, next, err := lexCFGEscape(src, i+1)
			if err != nil {
				return false, nil, i, err
			}
			lo = r
			i = next
		} else {
			r, w := utf8.DecodeRuneInString(src[i:])
			lo = r
			i += w
		}

		if i+1 < len(src) && src[i] == '-' && src[i+1] != ']' {
			i++
			var hi rune
			if src[i] == '\\' {
				r, next, err := lexCFGEscape(src, i+1)
				if err != nil {
					return false, nil, i, err
				}
				hi = r
				i = next
			} else {
				r, w := utf8.DecodeRuneInString(src[i:])
				hi = r
				i += w
			}
			if hi < lo {
				return false, nil, i, fmt.Errorf("%w: descending range in character class at offset %d", ErrInvalidGrammar, start)
			}
			ranges = append(ranges, runeRange{lo: lo, hi: hi})
		} else {
			ranges = append(ranges, runeRange{lo: lo, hi: lo})
		}
	}
	return false, nil, start, fmt.Errorf("%w: unterminated character class at offset %d", ErrInvalidGrammar, start)
}

func mergeRuneRanges(in []runeRange) []runeRange {
	if len(in) == 0 {
		return nil
	}
	cp := append([]runeRange(nil), in...)
	slices.SortFunc(cp, func(a, b runeRange) int {
		if a.lo != b.lo {
			return int(a.lo - b.lo)
		}
		return int(a.hi - b.hi)
	})
	out := cp[:1]
	for _, r := range cp[1:] {
		last := &out[len(out)-1]
		if r.lo <= last.hi+1 {
			if r.hi > last.hi {
				last.hi = r.hi
			}
		} else {
			out = append(out, r)
		}
	}
	return out
}

func complementRuneRanges(in []runeRange) []runeRange {
	var out []runeRange
	cur := rune(0)
	for _, r := range in {
		if r.lo > cur {
			out = append(out, runeRange{lo: cur, hi: r.lo - 1})
		}
		if r.hi+1 > cur {
			cur = r.hi + 1
		}
	}
	if cur <= utf8.MaxRune {
		out = append(out, runeRange{lo: cur, hi: utf8.MaxRune})
	}
	var clean []runeRange
	for _, r := range out {
		if r.lo <= 0xDFFF && r.hi >= 0xD800 {
			if r.lo < 0xD800 {
				clean = append(clean, runeRange{lo: r.lo, hi: 0xD7FF})
			}
			if r.hi > 0xDFFF {
				clean = append(clean, runeRange{lo: 0xE000, hi: r.hi})
			}
			continue
		}
		clean = append(clean, r)
	}
	return clean
}

type cfgTextParser struct {
	toks      []cfgToken
	pos       int
	b         *cfgBuilder
	firstRule int
	synthSeq  int
}

func (p *cfgTextParser) peek(off int) cfgToken {
	if p.pos+off >= len(p.toks) {
		return p.toks[len(p.toks)-1]
	}
	return p.toks[p.pos+off]
}

func (p *cfgTextParser) parseAll() error {
	p.firstRule = -1
	for p.peek(0).kind != cfgTokEOF {
		if p.peek(0).kind != cfgTokIdent || p.peek(1).kind != cfgTokDef {
			return fmt.Errorf("%w: expected rule definition at offset %d", ErrInvalidGrammar, p.peek(0).pos)
		}
		name := p.peek(0).text
		p.pos += 2
		lhs, err := p.b.namedRule(name)
		if err != nil {
			return err
		}
		if p.firstRule < 0 {
			p.firstRule = lhs
		}
		if err := p.parseAlternatives(lhs, false); err != nil {
			return err
		}
	}
	return nil
}

func (p *cfgTextParser) parseAlternatives(lhs int, insideGroup bool) error {
	for {
		seq, err := p.parseSequence(insideGroup)
		if err != nil {
			return err
		}
		if err := p.b.addProd(lhs, seq...); err != nil {
			return err
		}
		if p.peek(0).kind != cfgTokPipe {
			break
		}
		p.pos++
	}
	return nil
}

func (p *cfgTextParser) parseSequence(insideGroup bool) ([]cfgSym, error) {
	var seq []cfgSym
	for {
		tok := p.peek(0)
		if tok.kind == cfgTokEOF || tok.kind == cfgTokPipe {
			break
		}
		if tok.kind == cfgTokRParen {
			if !insideGroup {
				return nil, fmt.Errorf("%w: unmatched ')' at offset %d", ErrInvalidGrammar, tok.pos)
			}
			break
		}
		if !insideGroup && tok.kind == cfgTokIdent && p.peek(1).kind == cfgTokDef {
			break
		}
		sym, hasAtom, err := p.parseFactor()
		if err != nil {
			return nil, err
		}
		if !hasAtom {
			break
		}
		seq = append(seq, sym...)
	}
	return seq, nil
}

func (p *cfgTextParser) parseFactor() ([]cfgSym, bool, error) {
	atom, ok, err := p.parseAtom()
	if err != nil || !ok {
		return nil, ok, err
	}
	for {
		switch p.peek(0).kind {
		case cfgTokStar:
			p.pos++
			p.synthSeq++
			r, err := p.b.newRule(fmt.Sprintf("__star_%d", p.synthSeq))
			if err != nil {
				return nil, false, err
			}
			if err := p.b.addProd(r); err != nil {
				return nil, false, err
			}
			rhs := append([]cfgSym{{rule: r}}, atom...)
			if err := p.b.addProd(r, rhs...); err != nil {
				return nil, false, err
			}
			atom = []cfgSym{{rule: r}}
		case cfgTokPlus:
			p.pos++
			p.synthSeq++
			r, err := p.b.newRule(fmt.Sprintf("__plus_%d", p.synthSeq))
			if err != nil {
				return nil, false, err
			}
			if err := p.b.addProd(r, atom...); err != nil {
				return nil, false, err
			}
			rhs := append([]cfgSym{{rule: r}}, atom...)
			if err := p.b.addProd(r, rhs...); err != nil {
				return nil, false, err
			}
			atom = []cfgSym{{rule: r}}
		case cfgTokQuest:
			p.pos++
			p.synthSeq++
			r, err := p.b.newRule(fmt.Sprintf("__opt_%d", p.synthSeq))
			if err != nil {
				return nil, false, err
			}
			if err := p.b.addProd(r); err != nil {
				return nil, false, err
			}
			if err := p.b.addProd(r, atom...); err != nil {
				return nil, false, err
			}
			atom = []cfgSym{{rule: r}}
		default:
			return atom, true, nil
		}
	}
}

func (p *cfgTextParser) parseAtom() ([]cfgSym, bool, error) {
	tok := p.peek(0)
	switch tok.kind {
	case cfgTokIdent:
		if p.peek(1).kind == cfgTokDef {
			return nil, false, nil
		}
		p.pos++
		rid, err := p.b.namedRule(tok.text)
		if err != nil {
			return nil, false, err
		}
		return []cfgSym{{rule: rid}}, true, nil
	case cfgTokLiteral:
		p.pos++
		raw := []byte(tok.text)
		syms := make([]cfgSym, len(raw))
		for i, ch := range raw {
			syms[i] = cfgSym{isTerm: true, term: singleByteSet(ch)}
		}
		return syms, true, nil
	case cfgTokCharClass:
		p.pos++
		ranges := tok.ranges
		if tok.negate {
			ranges = complementRuneRanges(ranges)
		}
		if len(ranges) == 0 {
			return nil, false, fmt.Errorf("%w: empty character class at offset %d", ErrInvalidGrammar, tok.pos)
		}
		var asciiSet byteSet
		var multiSeqs [][]byteRange
		for _, rr := range ranges {
			for _, seq := range appendUTF8Sequences(nil, rr.lo, rr.hi) {
				if len(seq) == 1 {
					asciiSet.addRange(seq[0].lo, seq[0].hi)
				} else {
					multiSeqs = append(multiSeqs, seq)
				}
			}
		}
		if len(multiSeqs) == 0 {
			return []cfgSym{{isTerm: true, term: asciiSet}}, true, nil
		}
		p.synthSeq++
		r, err := p.b.newRule(fmt.Sprintf("__cls_%d", p.synthSeq))
		if err != nil {
			return nil, false, err
		}
		if !asciiSet.empty() {
			if err := p.b.addProd(r, cfgSym{isTerm: true, term: asciiSet}); err != nil {
				return nil, false, err
			}
		}
		for _, seq := range multiSeqs {
			rhs := make([]cfgSym, len(seq))
			for i, br := range seq {
				var bs byteSet
				bs.addRange(br.lo, br.hi)
				rhs[i] = cfgSym{isTerm: true, term: bs}
			}
			if err := p.b.addProd(r, rhs...); err != nil {
				return nil, false, err
			}
		}
		return []cfgSym{{rule: r}}, true, nil
	case cfgTokLParen:
		p.pos++
		p.synthSeq++
		grp, err := p.b.newRule(fmt.Sprintf("__grp_%d", p.synthSeq))
		if err != nil {
			return nil, false, err
		}
		if err := p.parseAlternatives(grp, true); err != nil {
			return nil, false, err
		}
		if p.peek(0).kind != cfgTokRParen {
			return nil, false, fmt.Errorf("%w: expected ')' matching '(' at offset %d", ErrInvalidGrammar, tok.pos)
		}
		p.pos++
		return []cfgSym{{rule: grp}}, true, nil
	default:
		return nil, false, fmt.Errorf("%w: unexpected token at offset %d", ErrInvalidGrammar, tok.pos)
	}
}
