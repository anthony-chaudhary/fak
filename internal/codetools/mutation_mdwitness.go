package codetools

import (
	"path/filepath"
	"strings"

	"github.com/anthony-chaudhary/fak/internal/mddoc"
)

func isMarkdownPath(rel string) bool {
	ext := strings.ToLower(filepath.Ext(rel))
	return ext == ".md" || ext == ".markdown"
}

func markdownWarnings(rel string, src []byte, root string) []string {
	if !isMarkdownPath(rel) || len(src) > maxGoWitnessBytes {
		return nil
	}
	return mddoc.LintMarkdown(rel, src, root)
}
