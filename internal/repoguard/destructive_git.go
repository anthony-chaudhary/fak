package repoguard

import "strings"

const ReasonDestructiveGit = "DESTRUCTIVE_GIT"

func ClassifyDestructiveGit(command string) []Violation {
	var out []Violation
	for _, seg := range splitSegments(command) {
		verb, operands, _ := tokenizeSegment(seg)
		if verb != "git" {
			continue
		}
		sub, args := gitSubcommand(operands)
		if fix, bad := destructiveGitFix(sub, args, flagsBeforeDashDash(args)); bad {
			out = append(out, Violation{
				Reason:   ReasonDestructiveGit,
				Op:       "git " + sub,
				Target:   strings.TrimSpace(seg),
				Resolved: "<git-repo>",
				Why:      "discards uncommitted or shared history work; a peer lane's WIP in the shared root can be lost",
				Fix:      fix,
			})
		}
	}
	return out
}

func destructiveGitFix(sub string, args, flags []string) (string, bool) {
	switch sub {
	case "reset":
		if hasAnyToken(args, "--hard", "--merge") {
			return "keep the work: commit or copy the diff first, then use git reset --soft or --mixed", true
		}
	case "clean":
		if hasAnyToken(args, "-n", "--dry-run") || clusterHas(flags, 'n') {
			return "", false
		}
		if hasLongFlag(flags, "--force") || clusterHas(flags, 'f') {
			return "preview first: git clean -n <paths>, then remove only the reviewed paths", true
		}
	case "stash":
		if len(args) > 0 && (args[0] == "list" || args[0] == "show") {
			return "", false
		}
		return "record the diff without discarding it: git diff -- <paths> > <file>", true
	case "checkout":
		if hasAnyToken(args, "--") {
			return "restore one file from a known commit by name only after reviewing git diff -- <path>; prefer git switch for branches", true
		}
	case "restore":
		staged := hasAnyToken(args, "--staged", "-S")
		worktree := hasAnyToken(args, "--worktree", "-W")
		if staged && !worktree {
			return "", false
		}
		return "review git diff -- <path> first; git restore --staged only unstages", true
	case "worktree":
		if len(args) > 0 && args[0] == "add" {
			return "use the fak-native verb: fak worktree worker prepare (or fak-run fak-flow start in fak-private)", true
		}
	case "branch":
		if clusterHas(flags, 'D') || (hasLongFlag(flags, "--delete") && hasLongFlag(flags, "--force")) {
			return "use git branch -d, which refuses unmerged branches", true
		}
	case "push":
		if hasLongFlag(flags, "--force") || clusterHas(flags, 'f') {
			return "use git push --force-with-lease after checking the remote tip", true
		}
	}
	return "", false
}
