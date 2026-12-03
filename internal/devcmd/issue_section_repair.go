package devcmd

import (
	"fmt"

	"github.com/anthony-chaudhary/fak/internal/issuepolicy"
)

// exactSectionRepairs names, for each missing section field, the EXACT heading
// string to add (the first accepted heading of the canonical contract) plus the
// contract's repair hint, so a checker error is directly actionable (#13118).
func exactSectionRepairs(missing []string) []string {
	contract := issuepolicy.RequiredSections()
	var out []string
	for _, m := range missing {
		for _, s := range contract.Sections {
			if s.Field != m || len(s.Headings) == 0 {
				continue
			}
			out = append(out, fmt.Sprintf("%s: add heading %q (%s)", m, "## "+s.Headings[0], s.Repair))
		}
	}
	return out
}
