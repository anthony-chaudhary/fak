package docappeal

import (
	"regexp"
	"strings"
	"unicode"
)

type Line struct {
	Number int
	Raw    string
	Kind   string
}

type Heading struct {
	Level  int
	Text   string
	LineNo int
}

type ProseBlock struct {
	StartLine int
	Text      string
}

type ImageRef struct {
	Alt string
	Src string
}

type Doc struct {
	Text        string
	Lines       []Line
	Headings    []Heading
	Content     []Line
	ProseBlocks []ProseBlock
	ListBlocks  map[int]bool
	Images      []ImageRef
	ProseText   string
	Sentences   []string
	ProseWords  int
}

var (
	reHeading     = regexp.MustCompile(`^(#{1,6})\s+(.*\S)\s*$`)
	reLink        = regexp.MustCompile(`\[([^\]]+)\]\(([^)]+)\)`)
	reImage       = regexp.MustCompile(`!\[([^\]]*)\]\(([^)]+)\)`)
	reHR          = regexp.MustCompile(`^(?:-{3,}|\*{3,}|_{3,})$`)
	reBadgePrefix = regexp.MustCompile(`^\[?!\[`)
	reOrderedList = regexp.MustCompile(`^\d+\.\s`)
	reInlineCode  = regexp.MustCompile("`[^`]*`")
	reEmphasis    = regexp.MustCompile(`[*_]{1,3}`)
	reQuotePrefix = regexp.MustCompile(`^\s*>+\s*`)
	reListPrefix  = regexp.MustCompile(`^\s*(?:[-*+]\s+|\d+\.\s+)`)
	reWordToken   = regexp.MustCompile(`[A-Za-z0-9][A-Za-z0-9'×%/-]*`)
)

func Parse(text string) *Doc {
	d := &Doc{
		Text:       text,
		Lines:      classifyLines(text),
		ListBlocks: make(map[int]bool),
	}
	var blockStart int
	var blockBuf []string
	var blockListItems int
	flushBlock := func() {
		if len(blockBuf) == 0 {
			return
		}
		d.ProseBlocks = append(d.ProseBlocks, ProseBlock{
			StartLine: blockStart,
			Text:      strings.TrimSpace(strings.Join(blockBuf, " ")),
		})
		if blockListItems >= 2 {
			d.ListBlocks[blockStart] = true
		}
		blockBuf = nil
		blockListItems = 0
	}

	for _, ln := range d.Lines {
		if ln.Kind != "code" && ln.Kind != "comment" && ln.Kind != "frontmatter" && ln.Kind != "script" {
			for _, m := range reImage.FindAllStringSubmatch(ln.Raw, -1) {
				fields := strings.Fields(strings.TrimSpace(m[2]))
				src := ""
				if len(fields) > 0 {
					src = strings.Trim(fields[0], "<>")
				}
				d.Images = append(d.Images, ImageRef{Alt: m[1], Src: src})
			}
		}
		if ln.Kind == "heading" {
			if m := reHeading.FindStringSubmatch(strings.TrimSpace(ln.Raw)); m != nil {
				d.Headings = append(d.Headings, Heading{
					Level:  len(m[1]),
					Text:   strings.TrimSpace(m[2]),
					LineNo: ln.Number,
				})
			}
		}
		switch ln.Kind {
		case "prose", "list", "quote", "heading", "table":
			d.Content = append(d.Content, ln)
		}
		if ln.Kind == "prose" || ln.Kind == "list" || ln.Kind == "quote" {
			if len(blockBuf) == 0 {
				blockStart = ln.Number
				blockListItems = 0
			}
			blockBuf = append(blockBuf, stripInline(ln.Raw))
			if ln.Kind == "list" {
				blockListItems++
			}
		} else {
			flushBlock()
		}
	}
	flushBlock()

	proseParts := make([]string, len(d.ProseBlocks))
	for i, b := range d.ProseBlocks {
		proseParts[i] = b.Text
		d.Sentences = append(d.Sentences, splitSentences(b.Text)...)
	}
	d.ProseText = strings.Join(proseParts, " ")
	d.ProseWords = wordCount(d.ProseText)
	return d
}

func classifyLines(text string) []Line {
	rawLines := strings.Split(text, "\n")
	out := make([]Line, 0, len(rawLines))
	fmLast := 0
	if len(rawLines) > 0 && strings.TrimSpace(rawLines[0]) == "---" {
		for j := 1; j < len(rawLines); j++ {
			if strings.TrimSpace(rawLines[j]) == "---" {
				fmLast = j + 1
				break
			}
		}
	}
	inFence := false
	inComment := false
	inScript := false
	for idx, raw := range rawLines {
		i := idx + 1
		if i <= fmLast {
			out = append(out, Line{Number: i, Raw: raw, Kind: "frontmatter"})
			continue
		}
		s := strings.TrimSpace(raw)
		if inComment {
			if strings.Contains(s, "-->") {
				inComment = false
			}
			out = append(out, Line{Number: i, Raw: raw, Kind: "comment"})
			continue
		}
		if strings.HasPrefix(s, "<!--") {
			if !strings.Contains(s, "-->") {
				inComment = true
			}
			out = append(out, Line{Number: i, Raw: raw, Kind: "comment"})
			continue
		}
		low := strings.ToLower(s)
		if inScript {
			if strings.Contains(low, "</script>") || strings.Contains(low, "</style>") {
				inScript = false
			}
			out = append(out, Line{Number: i, Raw: raw, Kind: "script"})
			continue
		}
		if strings.HasPrefix(low, "<script") || strings.HasPrefix(low, "<style") {
			if !strings.Contains(low, "</script>") && !strings.Contains(low, "</style>") {
				inScript = true
			}
			out = append(out, Line{Number: i, Raw: raw, Kind: "script"})
			continue
		}
		if strings.HasPrefix(s, "```") || strings.HasPrefix(s, "~~~") {
			inFence = !inFence
			out = append(out, Line{Number: i, Raw: raw, Kind: "code"})
			continue
		}
		if inFence {
			out = append(out, Line{Number: i, Raw: raw, Kind: "code"})
			continue
		}
		if s == "" {
			out = append(out, Line{Number: i, Raw: raw, Kind: "blank"})
			continue
		}
		if reHeading.MatchString(s) {
			out = append(out, Line{Number: i, Raw: raw, Kind: "heading"})
			continue
		}
		if reHR.MatchString(s) {
			out = append(out, Line{Number: i, Raw: raw, Kind: "hr"})
			continue
		}
		if strings.HasPrefix(s, "|") {
			out = append(out, Line{Number: i, Raw: raw, Kind: "table"})
			continue
		}
		if strings.HasPrefix(s, ">") {
			out = append(out, Line{Number: i, Raw: raw, Kind: "quote"})
			continue
		}
		if isBadgeOrHTML(s) {
			out = append(out, Line{Number: i, Raw: raw, Kind: "badge"})
			continue
		}
		if strings.HasPrefix(s, "- ") || strings.HasPrefix(s, "* ") || strings.HasPrefix(s, "+ ") || reOrderedList.MatchString(s) {
			out = append(out, Line{Number: i, Raw: raw, Kind: "list"})
			continue
		}
		out = append(out, Line{Number: i, Raw: raw, Kind: "prose"})
	}
	return out
}

func isBadgeOrHTML(s string) bool {
	if reBadgePrefix.MatchString(s) {
		return true
	}
	for _, p := range []string{"<sub>", "<img", "<picture", "<div", "<a ", "</"} {
		if strings.HasPrefix(s, p) {
			return true
		}
	}
	return false
}

func stripInline(s string) string {
	s = reImage.ReplaceAllString(s, "")
	s = reLink.ReplaceAllString(s, "$1")
	s = reInlineCode.ReplaceAllString(s, "")
	s = reEmphasis.ReplaceAllString(s, "")
	s = reQuotePrefix.ReplaceAllString(s, "")
	s = reListPrefix.ReplaceAllString(s, "")
	return strings.TrimSpace(s)
}

func splitSentences(text string) []string {
	if strings.TrimSpace(text) == "" {
		return nil
	}
	var parts []string
	start := 0
	n := len(text)
	for i := 0; i < n; {
		if text[i] == '.' || text[i] == '!' || text[i] == '?' {
			j := i + 1
			wsEnd := j
			for wsEnd < n && isSpaceByte(text[wsEnd]) {
				wsEnd++
			}
			if wsEnd > j && isSentenceStart(text[wsEnd:]) {
				if seg := strings.TrimSpace(text[start:j]); seg != "" {
					parts = append(parts, seg)
				}
				start = wsEnd
				i = wsEnd
				continue
			}
		}
		if strings.HasPrefix(text[i:], "→") || strings.HasPrefix(text[i:], "·") {
			sepLen := len("→")
			if strings.HasPrefix(text[i:], "·") {
				sepLen = len("·")
			}
			left := i
			for left > start && isSpaceByte(text[left-1]) {
				left--
			}
			right := i + sepLen
			for right < n && isSpaceByte(text[right]) {
				right++
			}
			if seg := strings.TrimSpace(text[start:left]); seg != "" {
				parts = append(parts, seg)
			}
			start = right
			i = right
			continue
		}
		i++
	}
	if seg := strings.TrimSpace(text[start:]); seg != "" {
		parts = append(parts, seg)
	}
	return parts
}

func isSpaceByte(b byte) bool {
	return b == ' ' || b == '\t' || b == '\n' || b == '\r' || b == '\v' || b == '\f'
}

func isSentenceStart(s string) bool {
	if s == "" {
		return false
	}
	b := s[0]
	if (b >= 'A' && b <= 'Z') || (b >= '0' && b <= '9') || b == '"' || b == '(' {
		return true
	}
	if strings.HasPrefix(s, "“") {
		return true
	}
	if strings.HasPrefix(s, "fak") {
		if len(s) == 3 {
			return true
		}
		r := rune(s[3])
		if !unicode.IsLetter(r) && !unicode.IsDigit(r) && r != '_' {
			return true
		}
	}
	return false
}

func wordCount(text string) int {
	return len(reWordToken.FindAllString(text, -1))
}
