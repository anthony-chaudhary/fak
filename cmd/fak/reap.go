package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"strings"
	"time"

	"github.com/anthony-chaudhary/fak/internal/reap"
)

func runReap(stdout, stderr io.Writer, args []string) int {
	if len(args) == 0 {
		printReapUsage(stdout)
		return 0
	}
	sub := args[0]
	rest := args[1:]
	switch sub {
	case "census":
		return runReapCensus(stdout, stderr, rest)
	case "check":
		return runReapCheck(stdout, stderr, rest)
	case "plan":
		return runReapPlan(stdout, stderr, rest)
	case "apply":
		return runReapApply(stdout, stderr, rest)
	case "archive":
		return runReapArchive(stdout, stderr, rest)
	case "restore":
		return runReapRestore(stdout, stderr, rest)
	case "sunset":
		return runReapSunset(stdout, stderr, rest)
	case "tombstone":
		return runReapTombstone(stdout, stderr, rest)
	case "help", "-h", "--help":
		printReapUsage(stdout)
		return 0
	default:
		fmt.Fprintf(stderr, "fak reap: unknown subcommand %q\n", sub)
		printReapUsage(stderr)
		return 2
	}
}

func printReapUsage(w io.Writer) {
	fmt.Fprintln(w, "usage: fak reap <subcommand> [flags] [targets...]")
	fmt.Fprintln(w, "")
	fmt.Fprintln(w, "subcommands:")
	fmt.Fprintln(w, "  census    scan repo for R0/R1 reap candidates and run anti-trap checks")
	fmt.Fprintln(w, "  check     run anti-trap safety oracle on explicit target paths")
	fmt.Fprintln(w, "  plan      preview deletion plan, SHA-256 hashes, and companion sites")
	fmt.Fprintln(w, "  apply     delete verified targets with snapshot rollback and witness")
	fmt.Fprintln(w, "  archive   move targets into .archive with MANIFEST.json (--list to list)")
	fmt.Fprintln(w, "  restore   restore an archived bundle by ID with SHA-256 verification")
	fmt.Fprintln(w, "  sunset    register or list sunsetting targets (--list for registry)")
	fmt.Fprintln(w, "  tombstone record or search durable tombstones (--list / --query)")
	fmt.Fprintln(w, "  help      show this help")
}

func resolveReapRoot(root string) string {
	if strings.TrimSpace(root) != "" {
		return root
	}
	return findRepoRoot(".")
}

func writeReapJSON(stdout, stderr io.Writer, prefix string, v any) int {
	enc := json.NewEncoder(stdout)
	enc.SetIndent("", "  ")
	if err := enc.Encode(v); err != nil {
		fmt.Fprintf(stderr, "%s: encode json: %v\n", prefix, err)
		return 1
	}
	return 0
}

func parseReapFlags(fs *flag.FlagSet, stderr io.Writer, args []string) int {
	fs.SetOutput(stderr)
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return -1
		}
		return 2
	}
	return 0
}

func runReapCensus(stdout, stderr io.Writer, args []string) int {
	fs := flag.NewFlagSet("reap census", flag.ContinueOnError)
	root := fs.String("root", "", "repository root")
	peerRoot := fs.String("peer-root", "", "optional peer repository root")
	sunsetReg := fs.String("sunset-registry", "", "optional sunset registry path")
	asJSON := fs.Bool("json", false, "emit JSON")
	if rc := parseReapFlags(fs, stderr, args); rc != 0 {
		if rc < 0 {
			return 0
		}
		return rc
	}
	rep, err := reap.RunCensus(reap.CensusOptions{
		Root:           resolveReapRoot(*root),
		PeerRoot:       *peerRoot,
		SunsetRegistry: *sunsetReg,
	})
	if err != nil {
		fmt.Fprintf(stderr, "fak reap census: %v\n", err)
		return 1
	}
	if *asJSON {
		return writeReapJSON(stdout, stderr, "fak reap census", rep)
	}
	fmt.Fprintf(stdout, "reap-census: verdict=%s total=%d allow_r0=%d allow_r1=%d held=%d blocked=%d\n",
		rep.Verdict, rep.Counts.Total, rep.Counts.AllowR0, rep.Counts.AllowR1, rep.Counts.Held, rep.Counts.Blocked)
	for _, c := range rep.Candidates {
		fmt.Fprintf(stdout, "  [%s/%s] %s (%s)\n", c.Tier, c.Verdict, c.Target, c.Reason)
	}
	for _, h := range rep.Held {
		fmt.Fprintf(stdout, "  [HELD %s] %s (%s)\n", h.Verdict, h.Target, h.Reason)
	}
	return 0
}

func runReapCheck(stdout, stderr io.Writer, args []string) int {
	fs := flag.NewFlagSet("reap check", flag.ContinueOnError)
	root := fs.String("root", "", "repository root")
	peerRoot := fs.String("peer-root", "", "optional peer repository root")
	asJSON := fs.Bool("json", false, "emit JSON")
	if rc := parseReapFlags(fs, stderr, args); rc != 0 {
		if rc < 0 {
			return 0
		}
		return rc
	}
	targets := fs.Args()
	if len(targets) == 0 {
		fmt.Fprintln(stderr, "fak reap check: at least one target path is required")
		return 2
	}
	results, err := reap.CheckTargets(reap.CheckOptions{
		Root:     resolveReapRoot(*root),
		PeerRoot: *peerRoot,
	}, targets)
	if err != nil {
		fmt.Fprintf(stderr, "fak reap check: %v\n", err)
		return 1
	}
	if *asJSON {
		return writeReapJSON(stdout, stderr, "fak reap check", results)
	}
	for _, r := range results {
		fmt.Fprintf(stdout, "%s [%s/%s] traps=%d refs=%d companions=%d (%s)\n",
			r.Target, r.Tier, r.Verdict, len(r.Traps), len(r.Refs), len(r.Companions), r.Reason)
	}
	return 0
}

func runReapPlan(stdout, stderr io.Writer, args []string) int {
	fs := flag.NewFlagSet("reap plan", flag.ContinueOnError)
	root := fs.String("root", "", "repository root")
	peerRoot := fs.String("peer-root", "", "optional peer repository root")
	asJSON := fs.Bool("json", false, "emit JSON")
	if rc := parseReapFlags(fs, stderr, args); rc != 0 {
		if rc < 0 {
			return 0
		}
		return rc
	}
	targets := fs.Args()
	if len(targets) == 0 {
		fmt.Fprintln(stderr, "fak reap plan: at least one target path is required")
		return 2
	}
	plan, err := reap.PlanDelete(reap.DeleteOptions{
		Root:     resolveReapRoot(*root),
		PeerRoot: *peerRoot,
	}, targets)
	if err != nil {
		fmt.Fprintf(stderr, "fak reap plan: %v\n", err)
		return 1
	}
	if *asJSON {
		return writeReapJSON(stdout, stderr, "fak reap plan", plan)
	}
	fmt.Fprintf(stdout, "reap-plan: verdict=%s blocked=%v files=%d companions=%d\n",
		plan.Verdict, plan.Blocked, len(plan.ContentHashes), len(plan.Companions))
	for _, r := range plan.Results {
		fmt.Fprintf(stdout, "  %s [%s] %s\n", r.Target, r.Verdict, r.Reason)
	}
	return 0
}

type reapRefsFlag []string

func (s *reapRefsFlag) String() string {
	return strings.Join(*s, ",")
}

func (s *reapRefsFlag) Set(val string) error {
	for _, part := range strings.Split(val, ",") {
		trimmed := strings.TrimSpace(part)
		if trimmed != "" {
			*s = append(*s, trimmed)
		}
	}
	return nil
}

func runReapApply(stdout, stderr io.Writer, args []string) int {
	fs := flag.NewFlagSet("reap apply", flag.ContinueOnError)
	root := fs.String("root", "", "repository root")
	peerRoot := fs.String("peer-root", "", "optional peer repository root")
	allowFrozenABI := fs.Bool("allow-frozen-abi", false, "override frozen ABI block")
	forceReason := fs.String("force-reason", "", "override HOLD verdict with explicit reason")
	dryRun := fs.Bool("dry-run", false, "preview without mutating disk")
	cleanupArchitest := fs.Bool("cleanup-architest", false, "remove deleted internal package tier entries")
	verify := fs.Bool("verify", false, "run go build/vet verification")
	rollbackOnFail := fs.Bool("rollback-on-fail", true, "restore files if verification fails")
	witnessOut := fs.String("witness-out", "", "write JSON ApplyReceipt to path")
	recordTombstone := fs.Bool("tombstone", false, "record durable tombstone entry in docs/reap-tombstones.json and docs/REAP-TOMBSTONES.md")
	tombstoneReason := fs.String("reason", "", "why the target was reaped (also enables --tombstone)")
	tombstoneSummary := fs.String("summary", "", "short summary of what the reaped target did")
	tombstoneRepl := fs.String("replacement", "", "canonical replacement path or symbol")
	tombstoneValue := fs.String("reusable-value", "", "reusable value or resurrection trigger")
	var tombstoneRefs reapRefsFlag
	fs.Var(&tombstoneRefs, "ref", "surviving reference path or doc (repeatable or comma-separated)")
	asJSON := fs.Bool("json", false, "emit JSON")
	if rc := parseReapFlags(fs, stderr, args); rc != 0 {
		if rc < 0 {
			return 0
		}
		return rc
	}
	targets := fs.Args()
	if len(targets) == 0 {
		fmt.Fprintln(stderr, "fak reap apply: at least one target path is required")
		return 2
	}
	receipt, err := reap.ApplyDelete(reap.DeleteOptions{
		Root:             resolveReapRoot(*root),
		PeerRoot:         *peerRoot,
		AllowFrozenABI:   *allowFrozenABI,
		ForceReason:      *forceReason,
		DryRun:           *dryRun,
		CleanupArchitest: *cleanupArchitest,
		Verify:           *verify,
		RollbackOnFail:   *rollbackOnFail,
		WitnessOut:       *witnessOut,
		RecordTombstone:  *recordTombstone,
		Reason:           *tombstoneReason,
		Summary:          *tombstoneSummary,
		Replacement:      *tombstoneRepl,
		ReusableValue:    *tombstoneValue,
		References:       []string(tombstoneRefs),
	}, targets)
	if err != nil {
		fmt.Fprintf(stderr, "fak reap apply: %v\n", err)
		return 1
	}
	if *asJSON {
		return writeReapJSON(stdout, stderr, "fak reap apply", receipt)
	}
	fmt.Fprintf(stdout, "reap-apply: dry_run=%v removed=%d companion_edits=%d build_vet=%s\n",
		receipt.DryRun, len(receipt.RemovedFiles), len(receipt.CompanionEdits), receipt.BuildVet)
	for _, f := range receipt.RemovedFiles {
		fmt.Fprintf(stdout, "  removed %s\n", f)
	}
	return 0
}

func runReapArchive(stdout, stderr io.Writer, args []string) int {
	fs := flag.NewFlagSet("reap archive", flag.ContinueOnError)
	root := fs.String("root", "", "repository root")
	peerRoot := fs.String("peer-root", "", "optional peer repository root")
	archiveDir := fs.String("archive-dir", "", "archive directory (default .archive)")
	reason := fs.String("reason", "", "reason for archiving")
	forceReason := fs.String("force-reason", "", "override live importer refusal")
	leaveTombstone := fs.Bool("leave-tombstone", false, "leave pointer stub on archived .md files")
	id := fs.String("id", "", "optional archive bundle ID")
	list := fs.Bool("list", false, "list archive index entries")
	asJSON := fs.Bool("json", false, "emit JSON")
	if rc := parseReapFlags(fs, stderr, args); rc != 0 {
		if rc < 0 {
			return 0
		}
		return rc
	}
	resolvedRoot := resolveReapRoot(*root)
	if *list {
		idx, err := reap.ListArchives(resolvedRoot, *archiveDir)
		if err != nil {
			fmt.Fprintf(stderr, "fak reap archive: %v\n", err)
			return 1
		}
		if *asJSON {
			return writeReapJSON(stdout, stderr, "fak reap archive", idx)
		}
		fmt.Fprintf(stdout, "reap-archive: entries=%d\n", len(idx.Entries))
		for _, e := range idx.Entries {
			fmt.Fprintf(stdout, "  %s files=%d restored=%v (%s)\n", e.ID, e.FileCount, e.Restored, e.Reason)
		}
		return 0
	}
	targets := fs.Args()
	if len(targets) == 0 {
		fmt.Fprintln(stderr, "fak reap archive: at least one target path is required (or --list)")
		return 2
	}
	manifest, err := reap.ArchiveTargets(reap.ArchiveOptions{
		Root:           resolvedRoot,
		PeerRoot:       *peerRoot,
		ArchiveDir:     *archiveDir,
		Reason:         *reason,
		ForceReason:    *forceReason,
		LeaveTombstone: *leaveTombstone,
		ID:             *id,
	}, targets)
	if err != nil {
		fmt.Fprintf(stderr, "fak reap archive: %v\n", err)
		return 1
	}
	if *asJSON {
		return writeReapJSON(stdout, stderr, "fak reap archive", manifest)
	}
	fmt.Fprintf(stdout, "reap-archive: id=%s files=%d reason=%s\n", manifest.ID, len(manifest.Files), manifest.Reason)
	return 0
}

func runReapRestore(stdout, stderr io.Writer, args []string) int {
	fs := flag.NewFlagSet("reap restore", flag.ContinueOnError)
	root := fs.String("root", "", "repository root")
	archiveDir := fs.String("archive-dir", "", "archive directory (default .archive)")
	overwrite := fs.Bool("overwrite", false, "overwrite existing destination files")
	asJSON := fs.Bool("json", false, "emit JSON")
	if rc := parseReapFlags(fs, stderr, args); rc != 0 {
		if rc < 0 {
			return 0
		}
		return rc
	}
	if fs.NArg() != 1 {
		fmt.Fprintln(stderr, "fak reap restore: archive ID is required")
		return 2
	}
	res, err := reap.RestoreArchive(reap.RestoreOptions{
		Root:       resolveReapRoot(*root),
		ArchiveDir: *archiveDir,
		Overwrite:  *overwrite,
	}, fs.Arg(0))
	if err != nil {
		fmt.Fprintf(stderr, "fak reap restore: %v\n", err)
		return 1
	}
	if *asJSON {
		return writeReapJSON(stdout, stderr, "fak reap restore", res)
	}
	fmt.Fprintf(stdout, "reap-restore: id=%s restored=%d\n", res.ID, len(res.RestoredFiles))
	return 0
}

func runReapSunset(stdout, stderr io.Writer, args []string) int {
	fs := flag.NewFlagSet("reap sunset", flag.ContinueOnError)
	root := fs.String("root", "", "repository root")
	registry := fs.String("registry", "", "sunset registry path (default .fak/sunsets.json)")
	target := fs.String("target", "", "target path")
	owner := fs.String("owner", "", "owner handle")
	until := fs.String("until", "", "sunset date (YYYY-MM-DD)")
	replacement := fs.String("replacement", "", "replacement path or symbol")
	reason := fs.String("reason", "", "sunset reason")
	stamp := fs.Bool("stamp", false, "stamp sunset header onto target file")
	list := fs.Bool("list", false, "list sunset entries")
	expiredOnly := fs.Bool("expired-only", false, "with --list, show only expired entries")
	asJSON := fs.Bool("json", false, "emit JSON")
	if rc := parseReapFlags(fs, stderr, args); rc != 0 {
		if rc < 0 {
			return 0
		}
		return rc
	}
	resolvedRoot := resolveReapRoot(*root)
	if *list {
		entries, err := reap.ListSunsets(resolvedRoot, *registry, time.Now().UTC(), *expiredOnly)
		if err != nil {
			fmt.Fprintf(stderr, "fak reap sunset: %v\n", err)
			return 1
		}
		if *asJSON {
			return writeReapJSON(stdout, stderr, "fak reap sunset", entries)
		}
		fmt.Fprintf(stdout, "reap-sunset: entries=%d\n", len(entries))
		for _, e := range entries {
			fmt.Fprintf(stdout, "  %s owner=%s until=%s stamped=%v\n", e.Target, e.Owner, e.Until, e.Stamped)
		}
		return 0
	}
	tgt := strings.TrimSpace(*target)
	if tgt == "" && fs.NArg() > 0 {
		tgt = fs.Arg(0)
	}
	entry, err := reap.SunsetTarget(reap.SunsetOptions{
		Root:        resolvedRoot,
		Registry:    *registry,
		Target:      tgt,
		Owner:       *owner,
		Until:       *until,
		Replacement: *replacement,
		Reason:      *reason,
		Stamp:       *stamp,
	})
	if err != nil {
		fmt.Fprintf(stderr, "fak reap sunset: %v\n", err)
		return 1
	}
	if *asJSON {
		return writeReapJSON(stdout, stderr, "fak reap sunset", entry)
	}
	fmt.Fprintf(stdout, "reap-sunset: target=%s owner=%s until=%s stamped=%v\n",
		entry.Target, entry.Owner, entry.Until, entry.Stamped)
	return 0
}

func runReapTombstone(stdout, stderr io.Writer, args []string) int {
	fs := flag.NewFlagSet("reap tombstone", flag.ContinueOnError)
	root := fs.String("root", "", "repository root")
	registry := fs.String("registry", "", "tombstone registry path (default docs/reap-tombstones.json)")
	markdownOut := fs.String("markdown-out", "", "markdown output path (default docs/REAP-TOMBSTONES.md)")
	noMarkdown := fs.Bool("no-markdown", false, "skip rendering docs/REAP-TOMBSTONES.md")
	id := fs.String("id", "", "optional tombstone ID")
	target := fs.String("target", "", "reaped target path")
	kind := fs.String("kind", "", "target kind (cmd, package, doc, file)")
	date := fs.String("date", "", "reap date (YYYY-MM-DD)")
	commit := fs.String("commit", "", "commit SHA that reaped the target")
	parentCommit := fs.String("parent-commit", "", "parent commit SHA containing the target")
	summary := fs.String("summary", "", "short summary of what the reaped target did")
	reason := fs.String("reason", "", "why the target was reaped")
	replacement := fs.String("replacement", "", "canonical replacement path or symbol")
	reusableValue := fs.String("reusable-value", "", "reusable value or resurrection trigger")
	var refs reapRefsFlag
	fs.Var(&refs, "ref", "surviving reference path or doc (repeatable or comma-separated)")
	restoreCmd := fs.String("restore-cmd", "", "override git restore command")
	filesCount := fs.Int("files", 0, "number of files removed")
	linesRemoved := fs.Int("lines", 0, "number of lines removed")
	list := fs.Bool("list", false, "list tombstone entries")
	query := fs.String("query", "", "with --list, filter entries by substring")
	asJSON := fs.Bool("json", false, "emit JSON")
	if rc := parseReapFlags(fs, stderr, args); rc != 0 {
		if rc < 0 {
			return 0
		}
		return rc
	}
	resolvedRoot := resolveReapRoot(*root)
	if *list {
		entries, err := reap.ListTombstones(resolvedRoot, *registry, *query)
		if err != nil {
			fmt.Fprintf(stderr, "fak reap tombstone: %v\n", err)
			return 1
		}
		if *asJSON {
			return writeReapJSON(stdout, stderr, "fak reap tombstone", entries)
		}
		fmt.Fprintf(stdout, "reap-tombstone: entries=%d\n", len(entries))
		for _, e := range entries {
			fmt.Fprintf(stdout, "  [%s] %s (%s) — %s | restore: %s\n", e.Date, e.Target, e.Kind, e.Reason, e.RestoreCmd)
		}
		return 0
	}
	tgt := strings.TrimSpace(*target)
	if tgt == "" && fs.NArg() > 0 {
		tgt = fs.Arg(0)
	}
	entry, err := reap.RecordTombstone(reap.TombstoneOptions{
		Root:             resolvedRoot,
		Registry:         *registry,
		MarkdownOut:      *markdownOut,
		NoRenderMarkdown: *noMarkdown,
		ID:               *id,
		Target:           tgt,
		Kind:             *kind,
		Date:             *date,
		Commit:           *commit,
		ParentCommit:     *parentCommit,
		Summary:          *summary,
		Reason:           *reason,
		Replacement:      *replacement,
		ReusableValue:    *reusableValue,
		References:       []string(refs),
		RestoreCmd:       *restoreCmd,
		FilesCount:       *filesCount,
		LinesRemoved:     *linesRemoved,
	})
	if err != nil {
		fmt.Fprintf(stderr, "fak reap tombstone: %v\n", err)
		return 1
	}
	if *asJSON {
		return writeReapJSON(stdout, stderr, "fak reap tombstone", entry)
	}
	fmt.Fprintf(stdout, "reap-tombstone: id=%s target=%s date=%s restore=%q\n",
		entry.ID, entry.Target, entry.Date, entry.RestoreCmd)
	return 0
}
