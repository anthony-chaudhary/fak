package tokenizer

import (
	"strings"
	"unicode"
	"unicode/utf8"
)

type addedMatch struct {
	start int
	end   int
	next  int
	id    int
}

func (t *Tokenizer) nextAddedMatch(text string, bound, search, end int) (addedMatch, bool) {
	if len(t.addedByContent) == 0 {
		return addedMatch{}, false
	}
	matcher := t.getAddedMatcher()
	for search < end {
		at, chosen := matcher.find(text[search:end])
		at += search
		if at == end {
			break
		}
		next := at + len(chosen.content)
		if chosen.singleWord && addedMatchTouchesWord(text, at, next) {
			matched := false
			rest := text[at:end]
			for _, tok := range t.addedByContent {
				if len(tok.content) == 0 || len(tok.content) > len(chosen.content) {
					continue
				}
				if !strings.HasPrefix(rest, tok.content) {
					continue
				}
				candNext := at + len(tok.content)
				if tok.singleWord && addedMatchTouchesWord(text, at, candNext) {
					continue
				}
				chosen = tok
				next = candNext
				matched = true
				break
			}
			if !matched {
				search = at + 1
				continue
			}
		}
		search = next
		// HF may resume ordinary text inside whitespace covered by an earlier rstrip.
		start, stop := max(at, bound), next
		if chosen.lstrip {
			for start > bound {
				r, size := utf8.DecodeLastRuneInString(text[bound:start])
				if !unicode.IsSpace(r) {
					break
				}
				start -= size
			}
		}
		if chosen.rstrip {
			stop += consumeRun(text[stop:end], unicode.IsSpace)
		}
		if chosen.lstrip && start >= stop {
			continue
		}
		return addedMatch{start: start, end: stop, next: next, id: chosen.id}, true
	}
	return addedMatch{}, false
}

func (t *Tokenizer) findAddedLiteral(text string) (int, specialToken) {
	for _, tok := range t.addedByContent {
		if strings.HasPrefix(text, tok.content) {
			return 0, tok
		}
	}
	at := len(text)
	var chosen specialToken
	for _, tok := range t.addedByContent {
		window := text
		if n := len(tok.content); at < len(text) && n > 0 && n-1 < len(text)-at {
			window = text[:at+n-1]
		}
		if i := strings.Index(window, tok.content); i >= 0 && i < at {
			at, chosen = i, tok
		}
	}
	return at, chosen
}

func addedMatchTouchesWord(text string, start, end int) bool {
	left, _ := utf8.DecodeLastRuneInString(text[:start])
	right, _ := utf8.DecodeRuneInString(text[end:])
	return addedWordRune(left) || addedWordRune(right)
}

func addedWordRune(r rune) bool {
	return unicode.IsLetter(r) || unicode.IsMark(r) || unicode.IsDigit(r) ||
		unicode.Is(unicode.Pc, r) || unicode.Is(unicode.Other_Alphabetic, r) || unicode.Is(unicode.Join_Control, r)
}
