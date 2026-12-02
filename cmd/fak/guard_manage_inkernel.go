package main

import (
	"context"
	"fmt"
	"io"
	"os"
	"os/signal"
	"time"

	"github.com/anthony-chaudhary/fak/internal/compute"
	"github.com/anthony-chaudhary/fak/internal/gateway"
	"github.com/anthony-chaudhary/fak/internal/gpulease"
	"github.com/anthony-chaudhary/fak/internal/hfhub"
	fakmodel "github.com/anthony-chaudhary/fak/internal/model"
	"github.com/anthony-chaudhary/fak/internal/modelreg"
	"github.com/anthony-chaudhary/fak/internal/tokenizer"
)

// guardManageInKernel is the result of the --gguf stage: the in-kernel model, tokenizer,
// decode backend and load profile the gateway serves from, plus the residency release the
// caller must defer (nil when no residency lease was taken).
type guardManageInKernel struct {
	model            *fakmodel.Model
	tok              *tokenizer.Tokenizer
	q4k              bool
	chatBackend      compute.Backend
	useMetal         bool
	speculative      string
	loadProfile      *gateway.ModelLoadProfile
	loadPhase        gateway.StartupPhase
	tokenizerLoadDur time.Duration
	release          func()
}

// loadGuardManageInKernel is the --gguf stage of cmdManageCommand: resolve the alias or
// hf:// URI, pick the decode backend, and load the weights and tokenizer through the same
// serve loaders `fak serve --gguf` uses. It runs before the gateway binds so a load failure
// is a clean fail-loud. Returns the zero value when localModel is false.
func loadGuardManageInKernel(localModel, localAlongside bool, localAlias string, contextBudgetLimit int, guardNativeConfig nativeControlConfig, ggufPath, tokPath, gpuBackend *string, metalFlag, quiet *bool, speculativeMode, bannerFlag *string) guardManageInKernel {
	var release func()
	var tokenizerLoadDur time.Duration
	var (
		inKernelModel       *fakmodel.Model
		inKernelTok         *tokenizer.Tokenizer
		inKernelQ4K         bool
		chatBackend         compute.Backend
		useMetal            bool
		resolvedSpeculative = *speculativeMode
		loadProfile         *gateway.ModelLoadProfile
		loadPhase           gateway.StartupPhase
	)
	if localModel {
		// Alias (`qwen2.5:7b`) → target ref, then an hf:// URI → a locally cached file.
		if resolved, expanded := modelreg.Resolve(*ggufPath); expanded {
			fmt.Fprintf(os.Stderr, "fak guard: --gguf %s → %s\n", *ggufPath, resolved)
			*ggufPath = resolved
		}
		if hfhub.IsURI(*ggufPath) {
			fctx, fstop := signal.NotifyContext(context.Background(), os.Interrupt)
			resolved, ferr := hfhub.FetchURI(fctx, *ggufPath, os.Stderr)
			fstop()
			if ferr != nil {
				fmt.Fprintf(os.Stderr, "fak guard: --gguf %v\n", ferr)
				os.Exit(1)
			}
			*ggufPath = resolved
		}
		// Resolve the compute backend first (absent/auto => nil CPU fallback), keeping
		// --backend behavior byte-for-byte when no Metal session forward is selected.
		var berr error
		chatBackend, berr = resolveServeChatBackend(*gpuBackend)
		if berr != nil {
			fmt.Fprintln(os.Stderr, "fak guard:", berr)
			os.Exit(2)
		}
		// Resolve the Apple-Silicon Metal GPU session forward — the SAME seam `fak serve
		// --metal` uses (CPU session, s.Metal=true), NOT a compute HAL backend. Auto-selects
		// on an Apple-Silicon+cgo binary with a usable device when no --backend is given;
		// --metal/FAK_METAL=1 keeps the fail-loud posture when unavailable; mutually
		// exclusive with an explicit --backend (resolveServeMetal enforces it).
		var merr error
		useMetal, merr = resolveGuardMetal(*metalFlag, os.Getenv("FAK_METAL") != "", *gpuBackend)
		if merr != nil {
			fmt.Fprintln(os.Stderr, "fak guard:", merr)
			os.Exit(2)
		}
		if useMetal {
			chatBackend = nil
			fmt.Fprintln(os.Stderr, "fak guard: in-kernel decode → Apple-Silicon Metal GPU (session forward)")
		} else if chatBackend != nil {
			fmt.Fprintf(os.Stderr, "fak guard: in-kernel decode → device backend %q\n", chatBackend.Name())
		}
		if err := applyNativeControls(chatBackend, guardNativeConfig); err != nil {
			fmt.Fprintln(os.Stderr, "fak guard:", err)
			os.Exit(2)
		}
		var serr error
		resolvedSpeculative, _, serr = configureGuardSpeculativeMTP(*speculativeMode, useMetal, chatBackend, *ggufPath, os.Getenv, os.Stderr)
		if serr != nil {
			fmt.Fprintln(os.Stderr, "fak guard:", serr)
			os.Exit(2)
		}
		load := func() {
			inKernelModel, inKernelQ4K, loadProfile, loadPhase = loadServeInKernelModel(*ggufPath, chatBackend, false, contextBudgetLimit, nil, 1, nil)
		}
		var residencyRelease func()
		if useMetal {
			// Mirror `fak serve`: the Metal session forward takes the GPU residency lease
			// and memory reservation (admitLocalMetalModel) before loading weights.
			// Receipt lines stay off the agent's terminal unless the full banner is on.
			var receiptOut io.Writer = io.Discard
			if !*quiet && *bannerFlag == guardBannerFull {
				receiptOut = os.Stderr
			}
			var leaseErr error
			residencyRelease, leaseErr = admitLocalMetalModel(true, *ggufPath, gpulease.Options{}, metalAdmissionSpec{
				Load:       func() bool { load(); return inKernelModel != nil },
				Teardown:   func() error { return closeAdmittedModelWeights(inKernelModel) },
				ReceiptOut: receiptOut,
			})
			if leaseErr != nil {
				fmt.Fprintln(os.Stderr, "fak guard: Metal model residency:", leaseErr)
				os.Exit(1)
			}
			release = residencyRelease
		} else if chatBackend != nil && chatBackend.Name() == "vulkan" {
			var leaseErr error
			residencyRelease, leaseErr = loadLocalLauncherModelWithVulkanLease(true, *ggufPath, gpulease.Options{}, load)
			if leaseErr != nil {
				fmt.Fprintln(os.Stderr, "fak guard: Vulkan model residency:", leaseErr)
				os.Exit(1)
			}
			release = residencyRelease
		} else {
			load()
		}
		if inKernelModel == nil {
			if residencyRelease != nil {
				residencyRelease()
			}
			fmt.Fprintf(os.Stderr, "fak guard: failed to load %q into the in-kernel engine\n", *ggufPath)
			os.Exit(1)
		}
		tTok := time.Now()
		var tokOK bool
		inKernelTok, tokOK = resolveServeTokenizer(*tokPath, *ggufPath)
		tokenizerLoadDur = time.Since(tTok)
		if !tokOK || inKernelTok == nil {
			if residencyRelease != nil {
				residencyRelease()
			}
			fmt.Fprintf(os.Stderr, "fak guard: %q has no usable tokenizer; pass --tokenizer or use a GGUF with an embedded tokenizer\n", *ggufPath)
			os.Exit(1)
		}
		if localAlongside && !*quiet {
			fmt.Fprintf(os.Stderr, "fak guard: ALONGSIDE mode — model id %q (or \"local\") decodes in-kernel on this box; every other model id proxies to the API upstream as usual\n", localAlias)
		}
	}
	return guardManageInKernel{
		model: inKernelModel, tok: inKernelTok, q4k: inKernelQ4K,
		chatBackend: chatBackend, useMetal: useMetal, speculative: resolvedSpeculative,
		loadProfile: loadProfile, loadPhase: loadPhase,
		tokenizerLoadDur: tokenizerLoadDur, release: release,
	}
}
