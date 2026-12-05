package model

import (
	"errors"
	"fmt"
	"sort"
)

var ErrRaggedVerifyScatter = errors.New("model: ragged verify scatter refused")

type RaggedVerifyPack struct {
	indptr []int
}

type RaggedVerifyOwner struct {
	Request  int
	Position int
}

type RaggedVerifyCommit struct {
	Request     int
	Accepted    int
	PackedStart int
	PackedEnd   int
}

func NewRaggedVerifyPack(draftLens []int) (*RaggedVerifyPack, error) {
	if len(draftLens) == 0 {
		return nil, fmt.Errorf("%w: no requests", ErrRaggedVerifyScatter)
	}
	indptr := make([]int, len(draftLens)+1)
	for r, n := range draftLens {
		if n < 0 {
			return nil, fmt.Errorf("%w: request %d has %d draft tokens", ErrRaggedVerifyScatter, r, n)
		}
		indptr[r+1] = indptr[r] + n
	}
	return &RaggedVerifyPack{indptr: indptr}, nil
}

// Requests is the number of requests in the batch, including empty ones.
func (p *RaggedVerifyPack) Requests() int {
	if p == nil || len(p.indptr) == 0 {
		return 0
	}
	return len(p.indptr) - 1
}

// Tokens is the number of real packed draft tokens.
func (p *RaggedVerifyPack) Tokens() int {
	if p.Requests() == 0 {
		return 0
	}
	return p.indptr[len(p.indptr)-1]
}

// Span returns request r's packed range [start, end).
func (p *RaggedVerifyPack) Span(r int) (start, end int, ok bool) {
	if r < 0 || r >= p.Requests() {
		return 0, 0, false
	}
	return p.indptr[r], p.indptr[r+1], true
}

func (p *RaggedVerifyPack) Owner(token int) (RaggedVerifyOwner, bool) {
	if token < 0 || token >= p.Tokens() {
		return RaggedVerifyOwner{}, false
	}
	r := sort.Search(p.Requests(), func(i int) bool { return p.indptr[i+1] > token })
	return RaggedVerifyOwner{Request: r, Position: token - p.indptr[r]}, true
}

func (p *RaggedVerifyPack) TokenRows(numTokens int) ([]int, error) {
	if p.Requests() == 0 {
		return nil, fmt.Errorf("%w: empty pack", ErrRaggedVerifyScatter)
	}
	if numTokens < p.Tokens() {
		return nil, fmt.Errorf("%w: %d slots cannot hold %d packed tokens", ErrRaggedVerifyScatter, numTokens, p.Tokens())
	}
	rows := make([]int, numTokens)
	for t := range rows {
		rows[t] = p.Requests()
	}
	for r := 0; r < p.Requests(); r++ {
		for t := p.indptr[r]; t < p.indptr[r+1]; t++ {
			rows[t] = r
		}
	}
	return rows, nil
}

func ScatterRaggedVerify[T any](p *RaggedVerifyPack, packed []T) ([][]T, error) {
	if p.Requests() == 0 {
		return nil, fmt.Errorf("%w: empty pack", ErrRaggedVerifyScatter)
	}
	if len(packed) < p.Tokens() {
		return nil, fmt.Errorf("%w: %d packed results for %d packed tokens", ErrRaggedVerifyScatter, len(packed), p.Tokens())
	}
	out := make([][]T, p.Requests())
	for r := range out {
		out[r] = append([]T{}, packed[p.indptr[r]:p.indptr[r+1]]...)
	}
	return out, nil
}

func (p *RaggedVerifyPack) CommitAcceptances(accepted []bool) ([]RaggedVerifyCommit, error) {
	if p.Requests() == 0 {
		return nil, fmt.Errorf("%w: empty pack", ErrRaggedVerifyScatter)
	}
	if len(accepted) < p.Tokens() {
		return nil, fmt.Errorf("%w: %d verdicts for %d packed tokens", ErrRaggedVerifyScatter, len(accepted), p.Tokens())
	}
	commits := make([]RaggedVerifyCommit, p.Requests())
	for r := range commits {
		start, end := p.indptr[r], p.indptr[r+1]
		n := 0
		for start+n < end && accepted[start+n] {
			n++
		}
		commits[r] = RaggedVerifyCommit{Request: r, Accepted: n, PackedStart: start, PackedEnd: start + n}
	}
	return commits, nil
}
