package pagespublish

import (
	"fmt"
	"os"
	"path"
	"path/filepath"
	"regexp"
	"strings"
)

// liquidTags is every block/tag name the GitHub Pages Jekyll build (Jekyll 3 +
// Liquid 4 + the allow-listed plugins this site uses) knows. A `{% name ... %}`
// whose name is not here aborts the build with "Unknown tag".
var liquidTags = map[string]bool{
	// Liquid 4 core.
	"assign": true, "break": true, "capture": true, "endcapture": true,
	"case": true, "when": true, "endcase": true, "comment": true, "endcomment": true,
	"continue": true, "cycle": true, "decrement": true, "increment": true,
	"for": true, "endfor": true, "if": true, "elsif": true, "else": true, "endif": true,
	"ifchanged": true, "endifchanged": true, "include": true, "raw": true, "endraw": true,
	"tablerow": true, "endtablerow": true, "unless": true, "endunless": true,
	// Jekyll 3 tags.
	"highlight": true, "endhighlight": true, "include_relative": true,
	"link": true, "post_url": true,
	// GitHub Pages plugins (jekyll-seo-tag, jekyll-feed, jekyll-github-metadata).
	"seo": true, "feed_meta": true, "github_edit_link": true,
}

var (
	liquidTagName = regexp.MustCompile(`^-?\s*(\w+)`)
	liquidEndRaw  = regexp.MustCompile(`\{%-?\s*endraw\s*-?%\}`)
	goFieldLine   = regexp.MustCompile(`(?m)^\s*[A-Za-z_]\w*:\s`)
)

// liquidSourceSkipper decides which published source files Jekyll renders
// through Liquid, mirroring the Pages build: `_config.yml` excludes, hidden
// entries, and underscore directories other than the template ones are not
// rendered; `.html` is only rendered when it carries front matter.
type liquidSourceSkipper struct {
	root     string
	excludes []string
}

func newLiquidSourceSkipper(root string) liquidSourceSkipper {
	return liquidSourceSkipper{root: root, excludes: readJekyllExcludes(filepath.Join(root, "_config.yml"))}
}

// readJekyllExcludes returns the `exclude:` list of a Jekyll `_config.yml`;
// a missing or unreadable config means nothing is excluded.
func readJekyllExcludes(configPath string) []string {
	b, err := os.ReadFile(configPath)
	if err != nil {
		return nil
	}
	var out []string
	inExclude := false
	for _, line := range strings.Split(strings.ReplaceAll(string(b), "\r\n", "\n"), "\n") {
		trimmed := strings.TrimSpace(line)
		if trimmed == "" || strings.HasPrefix(trimmed, "#") {
			continue
		}
		if !strings.HasPrefix(line, " ") && !strings.HasPrefix(line, "-") {
			inExclude = strings.HasPrefix(trimmed, "exclude:")
			continue
		}
		if inExclude && strings.HasPrefix(trimmed, "- ") {
			item := strings.TrimSpace(strings.TrimPrefix(trimmed, "- "))
			out = append(out, strings.Trim(item, `"'`))
		}
	}
	return out
}

// rendered reports whether Jekyll would run the file at path through Liquid.
func (k liquidSourceSkipper) rendered(p string, b []byte) bool {
	rel, err := filepath.Rel(k.root, p)
	if err != nil {
		return true
	}
	rel = filepath.ToSlash(rel)
	template := false
	for _, part := range strings.Split(rel, "/") {
		switch {
		case part == "_layouts" || part == "_includes" || part == "_posts":
			template = true
		case strings.HasPrefix(part, ".") || strings.HasPrefix(part, "#") || strings.HasPrefix(part, "~"):
			return false
		case strings.HasPrefix(part, "_"):
			return false
		}
	}
	for _, pattern := range k.excludes {
		if jekyllExcludeMatch(pattern, rel) {
			return false
		}
	}
	if strings.EqualFold(path.Ext(rel), ".html") && !template {
		return frontMatterEnd(string(b)) > 0
	}
	return true
}

// jekyllExcludeMatch mirrors Jekyll's EntryFilter: a prefix match, or a
// File.fnmatch without FNM_PATHNAME (so `*` also matches `/`).
func jekyllExcludeMatch(pattern, rel string) bool {
	if pattern == "" {
		return false
	}
	if strings.HasPrefix(rel, pattern) {
		return true
	}
	var re strings.Builder
	re.WriteString("^")
	for _, r := range pattern {
		switch r {
		case '*':
			re.WriteString(".*")
		case '?':
			re.WriteString(".")
		default:
			re.WriteString(regexp.QuoteMeta(string(r)))
		}
	}
	re.WriteString("$")
	ok, _ := regexp.MatchString(re.String(), rel)
	return ok
}

// frontMatterEnd returns the byte offset just past a leading YAML front-matter
// block, or 0 when the file has none.
func frontMatterEnd(s string) int {
	if !strings.HasPrefix(s, "---\n") && !strings.HasPrefix(s, "---\r\n") {
		return 0
	}
	i := strings.IndexByte(s, '\n') + 1
	for i < len(s) {
		j := strings.IndexByte(s[i:], '\n')
		line := s[i:]
		next := len(s)
		if j >= 0 {
			line = s[i : i+j]
			next = i + j + 1
		}
		if t := strings.TrimRight(line, "\r "); t == "---" || t == "..." {
			return next
		}
		i = next
	}
	return 0
}

// checkLiquidSyntax rejects page bodies that the GitHub Pages Liquid 4 parse
// would abort on (or silently swallow): it walks the same token stream as
// Liquid's tokenizer, `(\{%.*?%\}|\{\{.*?\}\}?|\{%|\{\{)`, skipping
// `{% raw %}` bodies, and reports the first bad token with its line.
func checkLiquidSyntax(p string, b []byte) error {
	s := string(b)
	start := frontMatterEnd(s)
	if off, msg := findLiquidIssue(s[start:]); msg != "" {
		line := 1 + strings.Count(s[:start+off], "\n")
		return fmt.Errorf("%s:%d: %s; wrap literal braces in {%% raw %%}...{%% endraw %%}", filepath.ToSlash(p), line, msg)
	}
	return nil
}

// findLiquidIssue returns the offset and description of the first Liquid
// token in s that breaks the Pages build, or "" when the body is clean.
func findLiquidIssue(s string) (int, string) {
	inComment := false
	for i := 0; ; {
		tag := strings.Index(s[i:], "{%")
		variable := strings.Index(s[i:], "{{")
		if tag < 0 && variable < 0 {
			return 0, ""
		}
		if variable < 0 || (tag >= 0 && tag < variable) {
			at := i + tag
			end := strings.Index(s[at+2:], "%}")
			if end < 0 {
				return at, "unterminated Liquid tag '{%' (no closing %})"
			}
			body := s[at+2 : at+2+end]
			i = at + 2 + end + 2
			m := liquidTagName.FindStringSubmatch(body)
			if m == nil {
				return at, fmt.Sprintf("Liquid tag '{%%%s%%}' is not followed by a tag name", firstLine(body))
			}
			name := m[1]
			switch {
			case name == "endcomment":
				inComment = false
			case inComment:
				// Liquid 4 comment blocks ignore unknown tags.
			case name == "comment":
				inComment = true
			case !liquidTags[name]:
				return at, fmt.Sprintf("unknown Liquid tag %q in '{%%%s%%}'", name, firstLine(body))
			case name == "raw":
				loc := liquidEndRaw.FindStringIndex(s[i:])
				if loc == nil {
					return at, "unterminated Liquid {% raw %} block (no {% endraw %})"
				}
				i += loc[1]
			}
			continue
		}
		at := i + variable
		end := strings.IndexByte(s[at+2:], '}')
		if end < 0 {
			return at, "unterminated Liquid tag '{{' (no closing }})"
		}
		closeAt := at + 2 + end
		if closeAt+1 >= len(s) || s[closeAt+1] != '}' {
			return at, "unterminated Liquid tag '{{' (closed by a single '}', not }})"
		}
		body := s[at+2 : closeAt]
		if strings.Contains(body, "\n") && looksLikeGoLiteral(body) {
			return at, "multi-line Liquid variable '{{ ... }}' spans a Go composite literal and would be swallowed"
		}
		i = closeAt + 2
	}
}

// looksLikeGoLiteral reports whether a multi-line `{{ ... }}` body is code
// (struct fields, braces, statement or element separators), not a Liquid
// expression.
func looksLikeGoLiteral(body string) bool {
	if strings.ContainsAny(body, "{};") || goFieldLine.MatchString(body) {
		return true
	}
	for _, line := range strings.Split(body, "\n") {
		if t := strings.TrimSpace(line); strings.HasSuffix(t, ",") || strings.HasSuffix(t, "(") {
			return true
		}
	}
	return false
}

func firstLine(s string) string {
	if i := strings.IndexByte(s, '\n'); i >= 0 {
		return s[:i] + "..."
	}
	return s
}
