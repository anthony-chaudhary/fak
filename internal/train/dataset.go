package train

import (
	"bufio"
	"encoding/json"
	"io"
	"strings"
)

type PackedExample struct {
	InputIDs []int `json:"input_ids"`
	Labels   []int `json:"labels"`
}

type jsonlRecord struct {
	Text     string         `json:"text"`
	Prompt   string         `json:"prompt"`
	Response string         `json:"response"`
	Messages []jsonlMessage `json:"messages"`
	Steps    []jsonlMessage `json:"steps"`
}

type jsonlMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

// PackJSONL reads ATIF/chat/text JSONL records and packs them into fixed maxSeqLen examples.
func PackJSONL(r io.Reader, maxSeqLen int, tokenize func(string) []int) ([]PackedExample, error) {
	if maxSeqLen <= 0 {
		maxSeqLen = 128
	}
	scanner := bufio.NewScanner(r)
	var curInputs, curLabels []int
	var out []PackedExample

	flush := func() {
		if len(curInputs) == 0 {
			return
		}
		for len(curInputs) < maxSeqLen {
			curInputs = append(curInputs, 0)
			curLabels = append(curLabels, -100)
		}
		out = append(out, PackedExample{
			InputIDs: curInputs[:maxSeqLen],
			Labels:   curLabels[:maxSeqLen],
		})
		curInputs, curLabels = nil, nil
	}

	appendTokens := func(toks, labels []int) {
		for i, tok := range toks {
			curInputs = append(curInputs, tok)
			curLabels = append(curLabels, labels[i])
			if len(curInputs) == maxSeqLen {
				flush()
			}
		}
	}

	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if line == "" {
			continue
		}
		var rec jsonlRecord
		if err := json.Unmarshal([]byte(line), &rec); err != nil {
			return nil, err
		}
		toks, labels := encodeRecord(rec, tokenize)
		if len(toks) == 0 {
			continue
		}
		if len(toks) > maxSeqLen {
			toks = toks[:maxSeqLen]
			labels = labels[:maxSeqLen]
		}
		if len(curInputs)+len(toks) > maxSeqLen {
			flush()
		}
		appendTokens(toks, labels)
	}
	if err := scanner.Err(); err != nil {
		return nil, err
	}
	flush()
	return out, nil
}

func encodeRecord(rec jsonlRecord, tokenize func(string) []int) ([]int, []int) {
	if rec.Prompt != "" || rec.Response != "" {
		pToks := tokenize(rec.Prompt)
		rToks := tokenize(rec.Response)
		toks := append(append([]int(nil), pToks...), rToks...)
		labels := make([]int, len(toks))
		for i := range pToks {
			labels[i] = -100
		}
		copy(labels[len(pToks):], rToks)
		return toks, labels
	}
	msgs := rec.Messages
	if len(msgs) == 0 {
		msgs = rec.Steps
	}
	if len(msgs) > 0 {
		var toks, labels []int
		for _, m := range msgs {
			t := tokenize(m.Content)
			toks = append(toks, t...)
			if m.Role == "assistant" || m.Role == "agent" {
				labels = append(labels, t...)
			} else {
				for range t {
					labels = append(labels, -100)
				}
			}
		}
		return toks, labels
	}
	t := tokenize(rec.Text)
	labels := append([]int(nil), t...)
	return t, labels
}

func ByteTokenize(s string) []int {
	out := make([]int, len(s))
	for i := 0; i < len(s); i++ {
		out[i] = int(s[i]) + 1
	}
	return out
}
