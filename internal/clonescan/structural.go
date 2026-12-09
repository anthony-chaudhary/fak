package clonescan

import (
	"sort"
	"strconv"
	"strings"
)

type StructuralOptions struct {
	WindowTokens   int
	MinLogicTokens int
	IncludeTests   bool
	MaxResults     int
}

var goOpSet = func() map[string]bool {
	m := make(map[string]bool, len(goOps))
	for _, op := range goOps {
		m[op] = true
	}
	return m
}()

func isAlphaIdent(sym string) bool {
	return sym != "" && sym != "L" && !goKeywords[sym] && !goOpSet[sym]
}

func alphaWindowKey(toks []token, start, windowLen int) string {
	if start < 0 || windowLen <= 0 || start+windowLen > len(toks) {
		return ""
	}
	identIDs := make(map[string]int, windowLen)
	total := 0
	for j := start; j < start+windowLen; j++ {
		total += len(toks[j].sym) + 2
	}
	buf := make([]byte, 0, total)
	for j := start; j < start+windowLen; j++ {
		sym := toks[j].sym
		if isAlphaIdent(sym) {
			id, ok := identIDs[sym]
			if !ok {
				id = len(identIDs)
				identIDs[sym] = id
			}
			buf = append(buf, 'I')
			buf = strconv.AppendInt(buf, int64(id), 10)
		} else {
			buf = append(buf, sym...)
		}
		buf = append(buf, '\x1f')
	}
	return string(buf)
}

func normalizeStructuralOptions(opts StructuralOptions) StructuralOptions {
	if opts.WindowTokens <= 0 {
		opts.WindowTokens = WindowTokens
	}
	if opts.MinLogicTokens <= 0 {
		opts.MinLogicTokens = MinLogicTokens
	}
	return opts
}

func qualifyingAlphaWindows(toks []token, windowTokens, minLogicTokens int) (keys []string, spans []span) {
	if windowTokens <= 0 {
		windowTokens = WindowTokens
	}
	if minLogicTokens <= 0 {
		minLogicTokens = MinLogicTokens
	}
	m := len(toks)
	if m < windowTokens {
		return nil, nil
	}
	logic := make([]int, m)
	nonassign := make([]int, m)
	for i, t := range toks {
		if t.isLogic {
			logic[i] = 1
			if !assignOps[t.sym] {
				nonassign[i] = 1
			}
		}
	}
	running, runningNA := 0, 0
	for j := 0; j < windowTokens; j++ {
		running += logic[j]
		runningNA += nonassign[j]
	}
	for start := 0; start <= m-windowTokens; start++ {
		if start > 0 {
			running += logic[start+windowTokens-1] - logic[start-1]
			runningNA += nonassign[start+windowTokens-1] - nonassign[start-1]
		}
		effective := running
		if runningNA < 1 {
			effective = 0
		}
		if effective < minLogicTokens {
			continue
		}
		keys = append(keys, alphaWindowKey(toks, start, windowTokens))
		spans = append(spans, span{toks[start].line, toks[start+windowTokens-1].line})
	}
	return keys, spans
}

func StructuralCandidateKeys(src string, opts StructuralOptions) map[string]bool {
	opts = normalizeStructuralOptions(opts)
	keys, _ := qualifyingAlphaWindows(goTokens(src, false), opts.WindowTokens, opts.MinLogicTokens)
	set := make(map[string]bool, len(keys))
	for _, k := range keys {
		set[k] = true
	}
	return set
}

func isTestGoFile(path string) bool {
	return strings.HasSuffix(path, "_test.go")
}

func orderedUniqueFiles(files []string, includeTests bool) []string {
	unique := make(map[string]bool, len(files))
	for _, rel := range files {
		if !includeTests && isTestGoFile(rel) {
			continue
		}
		unique[rel] = true
	}
	ordered := make([]string, 0, len(unique))
	for rel := range unique {
		ordered = append(ordered, rel)
	}
	sort.Strings(ordered)
	return ordered
}

func QueryStructuralFiles(candidates map[string]string, files []string, readFile func(string) (string, bool), opts StructuralOptions) map[string][]Match {
	opts = normalizeStructuralOptions(opts)
	wants := make(map[string]map[string]bool, len(candidates))
	for rel, candidate := range candidates {
		if want := StructuralCandidateKeys(candidate, opts); len(want) != 0 {
			wants[rel] = want
		}
	}
	matches := make(map[string][]Match, len(candidates))
	if len(wants) == 0 {
		return matches
	}
	ordered := orderedUniqueFiles(files, opts.IncludeTests)
	for _, rel := range ordered {
		src, ok := readFile(rel)
		if !ok {
			continue
		}
		keys, spans := qualifyingAlphaWindows(goTokens(src, false), opts.WindowTokens, opts.MinLogicTokens)
		if len(keys) == 0 {
			continue
		}
		fi := make(map[string][]span, len(keys))
		for i, k := range keys {
			fi[k] = append(fi[k], spans[i])
		}
		for self, want := range wants {
			if rel == self {
				continue
			}
			var lo, hi, windows int
			for k := range want {
				for _, s := range fi[k] {
					if windows == 0 {
						lo, hi = s[0], s[1]
					} else {
						if s[0] < lo {
							lo = s[0]
						}
						if s[1] > hi {
							hi = s[1]
						}
					}
					windows++
				}
			}
			if windows > 0 {
				matches[self] = rankMatches(append(matches[self], Match{
					File:      rel,
					StartLine: lo,
					EndLine:   hi,
					Windows:   windows,
				}), opts.MaxResults)
			}
		}
	}
	return matches
}
