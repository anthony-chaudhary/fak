package main

import (
	"bytes"
	"fmt"
	"io"
	"os"
	"runtime/debug"

	"github.com/anthony-chaudhary/fak/internal/amdgpu"
	"github.com/anthony-chaudhary/fak/internal/appversion"
	"github.com/anthony-chaudhary/fak/internal/devcmd"
)

var runStrixKnownHostsBrokerChild = amdgpu.RunStrixKnownHostsBrokerChild

func main() {
	code := run(os.Stdout, os.Stderr, os.Args[1:])
	recordFakDevUsage(os.Args[1:], code)
	os.Exit(code)
}

func run(stdout, stderr io.Writer, argv []string) int {
	if len(argv) > 0 && argv[0] == amdgpu.StrixKnownHostsOperand {
		return runStrixKnownHostsBroker(stdout, stderr, argv[1:])
	}
	if len(argv) == 0 || argv[0] == "help" || argv[0] == "-h" || argv[0] == "--help" {
		writeHelp(stdout)
		return 0
	}
	switch argv[0] {
	case "version", "--version":
		return runVersion(stdout, argv[1:])
	case "index", "devindex":
		return devcmd.RunIndex(stdout, stderr, argv[1:])
	case "wiki":
		return devcmd.RunWiki(stdout, stderr, argv[1:])
	case "orient":
		return devcmd.RunOrient(stdout, stderr, argv[1:])
	case "backend":
		return devcmd.RunBackend(stdout, stderr, argv[1:])
	case "boundary":
		return devcmd.RunBoundary(stdout, stderr, argv[1:])
	case "gocache-trim":
		return devcmd.RunGoCacheTrim(stdout, stderr, argv[1:])
	case "ci-preflight":
		return devcmd.RunCIPreflight(stdout, stderr, argv[1:])
	case "extend-preflight":
		return devcmd.RunExtendPreflight(stdout, stderr, argv[1:])
	case "checkpoint":
		return devcmd.RunCheckpoint(stdout, stderr, argv[1:])
	case "build":
		return devcmd.RunBuild(stdout, stderr, argv[1:])
	case "build-matrix":
		return devcmd.RunBuildMatrix(stdout, stderr, argv[1:])
	case "buildcheck":
		return devcmd.RunBuildCheck(stdout, stderr, argv[1:])
	case "runtime-mem":
		return runRuntimeMem(stdout, stderr, argv[1:])
	case "allocation-check":
		return runAllocationCheck(stdout, stderr, argv[1:])
	case "build-vulkan", "vulkan-build":
		return devcmd.RunBuildVulkan(stdout, stderr, argv[1:])
	case "build-cuda", "cuda-build":
		return devcmd.RunBuildCUDA(stdout, stderr, argv[1:])
	case "sass-audit":
		return devcmd.RunSASSAudit(stdout, stderr, argv[1:])
	case "msl-audit":
		return devcmd.RunMSLAudit(stdout, stderr, argv[1:])
	case "agx-occupancy":
		return devcmd.RunAGXOccupancy(stdout, stderr, argv[1:])
	case "sass-gen-tables":
		return devcmd.RunSASSGenTables(stdout, stderr, argv[1:])
	case "sass-probe":
		return devcmd.RunSASSProbe(stdout, stderr, argv[1:])
	case "goal-launch":
		return devcmd.RunGoalLaunch(stdout, stderr, argv[1:])
	case "goal-fleet":
		return devcmd.RunGoalFleet(stdout, stderr, argv[1:])
	case "blast":
		return devcmd.RunBlast(stdout, stderr, argv[1:])
	case "amd-gpu-facts":
		return devcmd.RunAMDGPUFacts(stdout, stderr, argv[1:])
	case "amd-setup":
		return devcmd.RunAMDSetup(stdout, stderr, argv[1:])
	case "amd-gotchas":
		return devcmd.RunAMDGotchas(stdout, stderr, argv[1:])
	case "amd-sim":
		return devcmd.RunAMDStrixSim(stdout, stderr, argv[1:])
	case "amd-strix-package":
		return devcmd.RunAMDStrixPackage(stdout, stderr, argv[1:])
	case "amd-strix-validate", "strix-validate":
		return devcmd.RunAMDStrixValidate(stdout, stderr, argv[1:])
	case "amd-strix-probe", "strix-probe":
		return devcmd.RunAMDStrixProbe(stdout, stderr, argv[1:])
	case "amd-gpudirect":
		return devcmd.RunAMDGPUDirect(stdout, stderr, argv[1:])
	case "cuda-gpudirect":
		return devcmd.RunCUDAGPUDirect(stdout, stderr, argv[1:])
	case "commit-subject-coverage":
		return devcmd.RunCommitSubjectCoverage(stdout, stderr, argv[1:])
	case "readme-visual-audit":
		return devcmd.RunReadmeVisualAudit(stdout, stderr, argv[1:])
	case "plan-audit":
		return devcmd.RunPlanAudit(stdout, stderr, argv[1:])
	case "codex-memory":
		return devcmd.RunCodexMemory(stdout, stderr, argv[1:])
	case "sessiondiag":
		return devcmd.RunSessionDiag(stdout, stderr, argv[1:], nil)
	case "codex-tool-errors":
		return devcmd.RunCodexToolErrors(stdout, stderr, argv[1:])
	case "codex-hook-census":
		return devcmd.RunCodexHookCensus(stdout, stderr, argv[1:])
	case "codex-plugin-sync":
		return devcmd.RunCodexPluginSync(stdout, stderr, argv[1:])
	case "codex-hook-profile":
		return devcmd.RunCodexHookProfile(stdout, stderr, argv[1:])
	case "codex-stop-acceptance":
		return devcmd.RunCodexStopAcceptance(stdout, stderr, argv[1:])
	case "codex-hook-gate":
		return devcmd.RunCodexHookRecurrence(stdout, stderr, argv[1:])
	case "refactor-verify":
		return devcmd.RunRefactorVerify(stdout, stderr, argv[1:])
	case "workflow-audit":
		return devcmd.RunWorkflowAudit(stdout, stderr, argv[1:])
	case "fleetcap":
		return devcmd.RunFleetcap(stdout, stderr, argv[1:])
	case "catchup":
		return devcmd.RunCatchUpScore(stdout, stderr, argv[1:])
	case "whats-changed":
		return devcmd.RunWhatsChanged(stdout, stderr, argv[1:])
	case "windows-setup":
		return runWindowsSetup(stdout, stderr, argv[1:])
	case "feature":
		return devcmd.RunFeature(stdout, stderr, argv[1:])
	case "capabilities":
		return devcmd.RunCapabilities(stdout, stderr, argv[1:])
	case "issue":
		if len(argv) > 1 && argv[1] == "inventory" {
			return devcmd.RunIssueInventory(stdout, stderr, argv[2:])
		}
		return devcmd.RunIssue(stdout, stderr, argv[1:])
	case "issue-contract-repair":
		return devcmd.RunIssueContractRepair(stdout, stderr, argv[1:])
	case "project":
		if len(argv) > 1 && argv[1] == "completion" {
			return devcmd.RunProjectCompletion(stdout, stderr, argv[2:])
		}
		fmt.Fprintln(stderr, "usage: fak-dev project completion [flags]")
		return 2
	case "study-monitor":
		return devcmd.RunStudyMonitor(stdout, stderr, argv[1:])
	case "study-inventory":
		return devcmd.RunStudyInventory(stdout, stderr, argv[1:])
	case "study-forge":
		return devcmd.RunStudyForge(stdout, stderr, argv[1:])
	case "study-classify":
		return devcmd.RunStudyClassify(stdout, stderr, argv[1:])
	case "study-link":
		return devcmd.RunStudyLink(stdout, stderr, argv[1:])
	case "study-priority":
		return devcmd.RunStudyPriority(stdout, stderr, argv[1:])
	case "study-tickets":
		return devcmd.RunStudyTickets(stdout, stderr, argv[1:])
	case "study-adjacency":
		return devcmd.RunStudyAdjacency(stdout, stderr, argv[1:])
	case "idea-scout":
		return devcmd.RunIdeaScout(stdout, stderr, argv[1:])
	case "papers":
		return devcmd.RunPapers(stdout, stderr, argv[1:])
	case "borrow-provenance":
		return devcmd.RunBorrowProvenance(stdout, stderr, argv[1:])
	case "perfscout":
		return devcmd.RunPerfScout(stdout, stderr, argv[1:])
	case "customization-index":
		return devcmd.RunCustomizationIndex(stdout, stderr, argv[1:])
	case "factory-migrate", "factorymigrate":
		return devcmd.RunFactoryMigrate(stdout, stderr, argv[1:])
	case "bench-subagent-fanout", "subagent-fanout-bench":
		return runBenchSubagentFanout(stdout, stderr, argv[1:])
	case "gate":
		return devcmd.RunCompanionGate(stdout, stderr, argv[1:])
	case "provenance":
		return devcmd.RunCompanionProvenance(stdout, stderr, argv[1:])
	case "audit-leak", "auditleak", "leak-audit":
		return devcmd.RunCompanionAuditLeak(stdout, stderr, argv[1:])
	case "ticket", "tickets":
		return devcmd.RunCompanionTicket(stdout, stderr, argv[1:])
	case "strix":
		return devcmd.RunCompanionStrix(stdout, stderr, argv[1:])
	case "kernel-oracle":
		return runKernelOracle(stdout, stderr, argv[1:])
	case "layoutcontract":
		return runLayoutContract(stdout, stderr, argv[1:])
	case "packing-matrix":
		return runPackingMatrix(stdout, stderr, argv[1:])
	case "sass-corpus":
		return runSassCorpus(stdout, stderr, argv[1:])
	case "inference-topology":
		return devcmd.RunInferenceTopology(stdout, stderr, argv[1:])
	case "regime":
		return runRegime(stdout, stderr, argv[1:])
	case "hostshare":
		return runHostShare(stdout, stderr, argv[1:])
	case "hostregress":
		return runHostRegress(stdout, stderr, argv[1:])
	case "decode-anatomy":
		return devcmd.RunDecodeAnatomy(stdout, stderr, argv[1:])
	case "glue-census":
		return devcmd.RunGlueCensus(stdout, stderr, argv[1:])
	case "graph-audit":
		return devcmd.RunGraphAudit(stdout, stderr, argv[1:])
	case "h2d-inventory":
		return devcmd.RunH2DInventory(stdout, stderr, argv[1:])
	case "hostsetup-bench":
		return devcmd.RunHostSetupBench(stdout, stderr, argv[1:])
	case "launch-census":
		return devcmd.RunLaunchCensus(stdout, stderr, argv[1:])
	case "remote-launch":
		return runRemoteLaunch(stdout, stderr, argv[1:])
	case "comment-check":
		return runCommentCheck(stdout, stderr, argv[1:])
	case "hotpath-check":
		return runHotpathCheck(stdout, stderr, argv[1:])
	default:
		fmt.Fprintf(stderr, "fak-dev: unknown command %q\n", argv[0])
		fmt.Fprintln(stderr, "run 'fak-dev help' for repository-development commands")
		return 2
	}
}

func runStrixKnownHostsBroker(stdout, stderr io.Writer, argv []string) int {
	if len(argv) != 2 || argv[0] == "" || argv[1] == "" {
		fmt.Fprintln(stderr, "STRIX_HOST_TRUST_REFUSED")
		return 2
	}
	var entry bytes.Buffer
	if err := runStrixKnownHostsBrokerChild(argv[0], argv[1], &entry); err != nil {
		fmt.Fprintln(stderr, "STRIX_HOST_TRUST_REFUSED")
		return 1
	}
	if _, err := io.Copy(stdout, &entry); err != nil {
		fmt.Fprintln(stderr, "STRIX_HOST_TRUST_REFUSED")
		return 1
	}
	return 0
}

func writeHelp(w io.Writer) {
	fmt.Fprintln(w, "fak-dev — repository-development tooling for fak maintainers")
	fmt.Fprintln(w, "usage: fak-dev <command> [args...]")
	fmt.Fprintln(w)
	fmt.Fprintln(w, "commands:")
	fmt.Fprintln(w, "  index [docs] <query> [--json]         search the curated documentation map (docs is the default)")
	fmt.Fprintln(w, "  index ownership [--json|--write-manifest] [--root PATH]  audit or generate runtime/dev ownership")
	fmt.Fprintln(w, "  index policy [--json] [--root PATH]     enforce dev ownership at the repository boundary")
	fmt.Fprintln(w, "  wiki <structure|verify|fresh|score>    audit the repository documentation wiki")
	fmt.Fprintln(w, "  orient [env] --paths GLOB             show repository conventions and live ownership")
	fmt.Fprintln(w, "  backend scaffold NAME --lane LANE     generate a repository compute backend")
	fmt.Fprintln(w, "  boundary [--json] [--workspace DIR]   lint repository demo/package boundaries")
	fmt.Fprintln(w, "  gocache-trim <cache-dir> <ceiling-bytes> bound a Go build cache by removing least-recently-used files")
	fmt.Fprintln(w, "  ci-preflight [--ref R] [flags]        check committed repository tip in isolation")
	fmt.Fprintln(w, "  checkpoint [flags]                    append a developer progress milestone")
	fmt.Fprintln(w, "  build [--profile P] [--out F] [--receipt F] [--json]  build fak and record phase timings; 'build batch setup|plan|status' manages an optional source-bound data record (advisory, no execution)")
	fmt.Fprintln(w, "  build-matrix [flags]                  validate compile matrix across build variants and targets")
	fmt.Fprintln(w, "  buildcheck [--vet] [packages...]       compile-check while masking peer WIP")
	fmt.Fprintln(w, "  runtime-mem [--url U] [--samples N]   scrape a serve /debug/vars go_runtime receipt; compact RSS/GC table + delta")
	fmt.Fprintln(w, "  allocation-check GGUF --sidecar F     audit a GGUF tensor inventory against its RCO allocation sidecar")
	fmt.Fprintln(w, "  build-vulkan [subcommand] [flags]     orchestrate Vulkan compute build (shaders|lib|build|binary|test|verify)")
	fmt.Fprintln(w, "  build-cuda [subcommand] [flags]       orchestrate CUDA compute build (check|build|test|bench|binary)")
	fmt.Fprintln(w, "  sass-audit [flags]                    audit SASS disassembly and ptxas resource logs")
	fmt.Fprintln(w, "  msl-audit [flags]                     audit Metal Shading Language kernels for AGX hazards")
	fmt.Fprintln(w, "  agx-occupancy [flags]                 compute Apple AGX GPU occupancy and launch limits")
	fmt.Fprintln(w, "  sass-gen-tables [flags]               generate SM ISA template tables from ptxas/nvdisasm")
	fmt.Fprintln(w, "  sass-probe [flags]                    probe CUDA microarch latency and pipe ceilings")
	fmt.Fprintln(w, "  goal-launch [flags]                   launch a detached goal worker")
	fmt.Fprintln(w, "  goal-fleet [flags]                    run serialized goal fleet")
	fmt.Fprintln(w, "  blast estimate PATH [flags]           estimate dependency blast radius")
	fmt.Fprintln(w, "  amd-gpu-facts [flags]                 inspect AMD GPU development-host counters")
	fmt.Fprintln(w, "  amd-setup [--apply] [--json] [flags]  diagnose/configure AMD GPU governor and TTM limits")
	fmt.Fprintln(w, "  amd-gotchas [--fix-plan] [--json]     audit host for AMD Strix Halo top 20 gotchas & mitigations")
	fmt.Fprintln(w, "  amd-sim [--json] [flags]              simulate & verify multi-agent workloads on AMD Strix Halo")
	fmt.Fprintln(w, "  amd-strix-package [--apply] [--json] [flags] generate AMD Strix Halo installer package with LAN config")
	fmt.Fprintln(w, "  amd-strix-validate [--host HOST] [--json] [flags] validate sub-kernel functions and ablations on Strix Halo")
	fmt.Fprintln(w, "  amd-strix-probe [--host HOST] [--json] inspect Strix Halo appliance facts")
	fmt.Fprintln(w, "  amd-gpudirect [inspect|audit|bench]   AMD GPU Direct topology, ReBAR/ACS audit, & zero-copy bench")
	fmt.Fprintln(w, "  cuda-gpudirect [inspect|audit|binding|bench|qwen38] CUDA GPU Direct topology, GPU binding doctor, BaM P2PDMA bench, & Qwen 3.8 receipt")
	fmt.Fprintln(w, "  commit-subject-coverage [flags]       audit repository commit subject grammar")
	fmt.Fprintln(w, "  readme-visual-audit [flags]           audit repository README visual health")
	fmt.Fprintln(w, "  plan-audit [flags]                   audit repository plan-document drift")
	fmt.Fprintln(w, "  codex-memory doctor [flags]          inspect Codex memory posture")
	fmt.Fprintln(w, "  codex-hook-profile [flags]           inspect effective Codex hook topology and readiness")
	fmt.Fprintln(w, "  sessiondiag [flags]                  diagnose abrupt Codex/fak sessions")
	fmt.Fprintln(w, "  refactor-verify [flags]              verify declaration-preserving code motion")
	fmt.Fprintln(w, "  workflow-audit [flags]               audit repository workflow refs and docs")
	fmt.Fprintln(w, "  fleetcap [flags]                      plan fleet capacity (Little's law, no live worker)")
	fmt.Fprintln(w, "  catchup [flags]                       measure repository development catch-up debt")
	fmt.Fprintln(w, "  whats-changed --paths P [flags]       report peer commits under repository paths")
	fmt.Fprintln(w, "  windows-setup [--apply] [--json]      allow native tests + fleet spine; suppress firewall prompts (one UAC prompt)")
	fmt.Fprintln(w, "  feature query <intent> [flags]        query repository and live capability cards")
	fmt.Fprintln(w, "  capabilities [intent] [flags]         query product + repository capabilities by outcome")
	fmt.Fprintln(w, "  issue <subcommand> [flags]             manage repository issue contracts and filing")
	fmt.Fprintln(w, "  issue-contract-repair [flags]          repair issue candidates into contract shape")
	fmt.Fprintln(w, "  project completion [flags]             audit project completion from issue evidence")
	fmt.Fprintln(w, "  study-monitor [flags]                  inspect the recurring study source registry")
	fmt.Fprintln(w, "  study-inventory [flags]                map local checkouts for deep study passes")
	fmt.Fprintln(w, "  study-forge <capture|validate> [flags] capture forge-history evidence")
	fmt.Fprintln(w, "  study-classify <command> [flags]       classify and validate study mechanisms")
	fmt.Fprintln(w, "  study-link <build|validate> [flags]    join study evidence to witnessed fak work")
	fmt.Fprintln(w, "  study-priority <build|validate> [flags] prioritize uncovered study joins")
	fmt.Fprintln(w, "  study-tickets <build|validate> [flags] construct audited study ticket closure")
	fmt.Fprintln(w, "  study-adjacency <validate|render> [flags] audit related-runtime adjacency")
	fmt.Fprintln(w, "  idea-scout [flags]                     plan deduplicated research issues")
	fmt.Fprintln(w, "  papers <fetch|search|latest|show>      fetch arXiv/HF papers into a local BM25 index")
	fmt.Fprintln(w, "  perfscout [flags]                      search and inventory Qwen 3.8 & GLM 5.3 Flash repos")
	fmt.Fprintln(w, "  borrow-provenance <pin|verify> [flags] bind borrowed code to upstream evidence")
	fmt.Fprintln(w, "  customization-index [flags]            inspect agent customization research")
	fmt.Fprintln(w, "  factory-migrate [status|list|next|audit-boundary|scaffold] [flags] audit and track autonomous dev factory Python to Go migration")
	fmt.Fprintln(w, "  bench-subagent-fanout [flags]          apples-to-apples subagent fanout benchmark harness (SGLang/vLLM/FAK)")
	fmt.Fprintln(w, "  kernel-oracle <shapes|rank> [flags]    rank fak Vulkan kernels against ggml test-backend-ops per op and shape")
	fmt.Fprintln(w, "  layoutcontract <families|show|check|orphans> [flags] query the tensor-layout contract registry (read-only)")
	fmt.Fprintln(w, "  packing-matrix show [--root PATH] [--json] [--fail-on MODE] read the loader packing coverage matrix: native ratio, runtime-repack defect cells, known gaps")
	fmt.Fprintln(w, "  sass-corpus <summary|query|show|check> [flags] query/validate the structured SASS, cubin, lowering, and cross-vendor ISA datasets")
	fmt.Fprintln(w, "  inference-topology <validate|analyze|inventory|render> [flags] model per-rank decode resource and collective constraints")
	fmt.Fprintln(w, "  regime [PATH...] [--latest N] [--fail-on R] classify decode-step overhead regime (launch/compute/mem/unknown) from receipt signals")
	fmt.Fprintln(w, "  hostshare [--receipts DIR] [--latest N]   read host_share from receipts/profile notes; gate launch-bound decode at --threshold")
	fmt.Fprintln(w, "  hostregress [--receipts DIR] [--latest N] [--baseline-file F]  cross-receipt host-overhead regression trend gate (+50% relative delta or regime flip fails)")
	fmt.Fprintln(w, "  decode-anatomy [--receipts DIR] [--root DIR] [--json] [--fail-on SIG[,SIG...]] [--snapshot PATH] runtime launch-hygiene gate over decode-window receipts (launches/syncs/barriers per token, missing-µs-witness claim rows, capture-eligibility drift, host_share)")
	fmt.Fprintln(w, "  glue-census [--preset NAME | --model-shape JSON] [--check REF] verified sync round-trips/token census for the GLM-DSA decode path")
	fmt.Fprintln(w, "  graph-audit [--json] [--fail-on uncovered] [--snapshot PATH] presence-vs-invokability audit of CUDA/Vulkan graph capture/replay on decode paths")
	fmt.Fprintln(w, "  h2d-inventory [--preset NAME | --model-shape JSON] [--no-discover] [--snapshot PATH] per-token host->device copy inventory on decode state paths (sampler/mask/KV-append metadata)")
	fmt.Fprintln(w, "  hostsetup-bench [--preset NAME | --layers N --out D --in D --block B] [--backend auto|NAME] [--warmup W] [--iters K] [--threshold F] [--gate] per-layer host-setup vs kernel microbench at batch 1; gates LAUNCH_SETUP_DOMINANT")
	fmt.Fprintln(w, "  launch-census [--preset NAME | --model-shape JSON] [--check [REF]] launches/token census of decode-path kernel-launch/parFor sites (looped vs batched expert dispatch)")
	fmt.Fprintln(w, "  remote-launch [inspect|start] --host H [--session NAME] [--command CMD] [--save PATH] ssh-inspect a benchmark host: list/resolve its screen sessions, tail the log, print the reattach banner, and save the launch receipt")
	fmt.Fprintln(w, "  comment-check --staged [--root DIR] [--json] check staged Go diffs for excess prose comments")
	fmt.Fprintln(w, "  hotpath-check [--root PATH] [--json] [--run-tests] check CUDA/Go hot-reload hot-path invariants")
	fmt.Fprintln(w, "  version                               print fak-dev build identity")
	fmt.Fprintln(w)
	fmt.Fprintln(w, "companion tooling (when fak-private is present):")
	fmt.Fprintln(w, "  gate [check|query|explain] [flags]    run 5-gate import encapsulation and placement verification")
	fmt.Fprintln(w, "  provenance [audit|mint|status] [flags] cryptographic context separation & dual-context provenance")
	fmt.Fprintln(w, "  audit-leak [--staged|--all]           scan repository additions/tree for secrets and private tokens")
	fmt.Fprintln(w, "  ticket [list|show|next] [flags]       discover, inspect, and read tickets from companion fak-private")
	fmt.Fprintln(w, "  strix [key|status|perf|bench] [flags] control and query AMD Strix Halo appliance (proxied to companion cmd/fak-strix)")
	fmt.Fprintln(w)
	fmt.Fprintln(w, "The serving/guard product surface is the separately buildable 'fak' artifact.")
}

func runVersion(w io.Writer, argv []string) int {
	if len(argv) != 0 {
		return 2
	}
	version := "(devel)"
	revision := "unknown"
	if info, ok := debug.ReadBuildInfo(); ok {
		if info.Main.Version != "" {
			version = info.Main.Version
		}
		for _, setting := range info.Settings {
			if setting.Key == "vcs.revision" && setting.Value != "" {
				revision = setting.Value
			}
		}
	}
	if appversion.BuildCommit != "" {
		revision = appversion.BuildCommit
	}
	fmt.Fprintf(w, "fak-dev %s (%s)\n", version, revision)
	fmt.Fprintf(w, "build: %s\n", revision)
	return 0
}
