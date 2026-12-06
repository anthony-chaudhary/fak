package enginekit

import (
	"bufio"
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"sort"
	"strings"
	"sync"
	"time"
)

type KernelRequest struct {
	Prompt    string            `json:"prompt"`
	MaxTokens int               `json:"max_tokens"`
	Config    map[string]string `json:"config,omitempty"`
	BatchSize int               `json:"batch_size,omitempty"`
	KVTier    string            `json:"kv_tier,omitempty"`
}

type KernelResponse struct {
	Text        string  `json:"text"`
	Tokens      int     `json:"tokens"`
	TauMsPerTok float64 `json:"tau_ms_per_tok"`
	TTFTMs      float64 `json:"ttft_ms"`
	KVPressure  float64 `json:"kv_pressure"`
	LatencyMs   float64 `json:"latency_ms,omitempty"`
	Checksum    string  `json:"checksum,omitempty"`
}

type SourceKernelOptions struct {
	CacheDir                string
	GoBin                   string
	Toolchain               string
	BuildCmd                []string
	Timeout                 time.Duration
	PersistentWorker        bool
	DisablePersistentWorker bool
}

func resolveToolchain(explicit, sourcePath string) string {
	tc := strings.ToLower(strings.TrimSpace(explicit))
	if tc != "" {
		return tc
	}
	switch strings.ToLower(filepath.Ext(sourcePath)) {
	case ".c":
		return "c-cc"
	case ".cu", ".ptx":
		return "nvcc-ptx"
	default:
		return "go"
	}
}

func buildCmdProducesPTX(cmd []string) bool {
	for _, arg := range cmd {
		a := strings.TrimSpace(arg)
		if a == "-ptx" || a == "--ptx" {
			return true
		}
	}
	return false
}

func ResolveToolchainBuildCmd(toolchain string) ([]string, error) {
	switch strings.ToLower(strings.TrimSpace(toolchain)) {
	case "", "go":
		return nil, nil
	case "c-cc":
		cc := strings.TrimSpace(os.Getenv("CC"))
		if cc == "" {
			cc = "cc"
		}
		return []string{cc, "-O3", "{source}", "-o", "{output}"}, nil
	case "nvcc-ptx":
		return []string{"nvcc", "-ptx", "{source}", "-o", "{output}"}, nil
	default:
		return nil, &Error{
			Code: CodeUnsupported,
			Op:   "kernel.toolchain",
			Err:  fmt.Errorf("unsupported toolchain %q", toolchain),
		}
	}
}

type buildFlight struct {
	done   chan struct{}
	bin    string
	digest string
	err    error
}

type SourceKernelReloader struct {
	opts     SourceKernelOptions
	mu       sync.Mutex
	inFlight map[string]*buildFlight
}

func NewSourceKernelReloader(opts SourceKernelOptions) *SourceKernelReloader {
	if opts.CacheDir == "" {
		opts.CacheDir = filepath.Join(os.TempDir(), "fak-enginekit-kernels")
	}
	if opts.GoBin == "" {
		opts.GoBin = "go"
	}
	if opts.Timeout <= 0 {
		opts.Timeout = 10 * time.Second
	}
	opts.PersistentWorker = !opts.DisablePersistentWorker
	return &SourceKernelReloader{opts: opts}
}

func (s *SourceKernelReloader) Precompile(ctx context.Context, req HotReloadRequest) (string, string, error) {
	if err := ctx.Err(); err != nil {
		return "", "", err
	}
	switch {
	case strings.TrimSpace(req.ArtifactPath) != "":
		return s.loadArtifact(req.ArtifactPath)
	case strings.TrimSpace(req.SourcePath) != "":
		return s.buildFromSource(ctx, req)
	default:
		return "", "", &Error{
			Code: CodeInvalid,
			Op:   "kernel.precompile",
			Err:  errors.New("either source_path or artifact_path is required"),
		}
	}
}

func (s *SourceKernelReloader) Load(ctx context.Context, req HotReloadRequest, current EngineSpec) (LoadedComponent, error) {
	if err := ctx.Err(); err != nil {
		return LoadedComponent{}, err
	}

	var (
		binPath        string
		artifactDigest string
		err            error
	)

	explicitTC := strings.TrimSpace(req.Toolchain)
	if explicitTC == "" {
		explicitTC = strings.TrimSpace(s.opts.Toolchain)
	}
	toolchain := ""
	switch {
	case strings.TrimSpace(req.ArtifactPath) != "":
		binPath, artifactDigest, err = s.loadArtifact(req.ArtifactPath)
		toolchain = resolveToolchain(explicitTC, req.ArtifactPath)
	case strings.TrimSpace(req.SourcePath) != "":
		binPath, artifactDigest, err = s.buildFromSource(ctx, req)
		toolchain = resolveToolchain(explicitTC, req.SourcePath)
	default:
		return LoadedComponent{}, &Error{
			Code: CodeInvalid,
			Op:   "kernel.load",
			Err:  errors.New("either source_path or artifact_path is required"),
		}
	}
	if err != nil {
		return LoadedComponent{}, err
	}

	comp := Component{
		ID:         req.ComponentID,
		Plane:      req.Plane,
		Config:     maps.Clone(req.Config),
		Provenance: req.Provenance,
	}
	for _, existing := range current.Components {
		if existing.Plane == req.Plane && existing.ID == req.ComponentID {
			comp.Compatibility = existing.Compatibility
			comp.Requires = existing.Requires
			comp.Provides = existing.Provides
			break
		}
	}
	if comp.Provenance.Source == "" {
		if req.SourcePath != "" {
			comp.Provenance.Source = req.SourcePath
		} else {
			comp.Provenance.Source = req.ArtifactPath
		}
	}
	if comp.Provenance.Version == "" {
		comp.Provenance.Version = "hotreload"
	}
	comp.Provenance.Digest = artifactDigest

	customBuildCmd := req.BuildCmd
	if len(customBuildCmd) == 0 {
		customBuildCmd = s.opts.BuildCmd
	}
	isCustomExecutableBuild := explicitTC == "" && len(customBuildCmd) > 0 && !buildCmdProducesPTX(customBuildCmd)
	if (toolchain == "nvcc-ptx" && !isCustomExecutableBuild) || strings.TrimSpace(comp.Config[ConfigKernelSlot]) != "" {
		if comp.Config == nil {
			comp.Config = make(map[string]string, 2)
		}
		comp.Config["ptx_path"] = binPath
		comp.Config["toolchain"] = toolchain
		if strings.TrimSpace(comp.Config[ConfigKernelSlot]) != "" {
			return stageKernelSlot(ctx, comp, binPath, artifactDigest)
		}
		return LoadedComponent{
			Component:      comp,
			ArtifactDigest: artifactDigest,
		}, nil
	}

	cfg := maps.Clone(comp.Config)
	timeout := s.opts.Timeout

	var (
		pw      *persistentWorker
		closeFn func() error
	)
	if !s.opts.DisablePersistentWorker {
		pw = &persistentWorker{binPath: binPath}
		closeFn = pw.close
	}

	decodeHook := func(stepCtx context.Context, _ EngineSpec, turn TurnRequest, sched ScheduleDecision, state ControlState) (DecodeResult, error) {
		runCtx, cancel := context.WithTimeout(stepCtx, timeout)
		defer cancel()

		kreq := KernelRequest{
			Prompt:    turn.Prompt,
			MaxTokens: turn.MaxTokens,
			Config:    cfg,
			BatchSize: sched.BatchSize,
			KVTier:    state.KVTier,
		}
		payload, err := json.Marshal(kreq)
		if err != nil {
			return DecodeResult{}, fmt.Errorf("marshal kernel request: %w", err)
		}

		var rawResp []byte
		if pw != nil {
			rawResp, err = pw.eval(runCtx, payload)
		} else {
			rawResp, err = runOneShotKernel(runCtx, binPath, payload)
		}
		if err != nil {
			return DecodeResult{}, err
		}

		var kresp KernelResponse
		if err := json.Unmarshal(bytes.TrimSpace(rawResp), &kresp); err != nil {
			return DecodeResult{}, fmt.Errorf("decode kernel response: %w", err)
		}

		tokens := kresp.Tokens
		if tokens <= 0 {
			tokens = turn.MaxTokens
			if tokens <= 0 {
				tokens = 1
			}
		}
		return DecodeResult{
			Tokens:      tokens,
			Text:        kresp.Text,
			TauMsPerTok: kresp.TauMsPerTok,
			TTFTMs:      kresp.TTFTMs,
			KVPressure:  kresp.KVPressure,
		}, nil
	}

	return LoadedComponent{
		Component:      comp,
		Hooks:          &Hooks{DecodeStep: decodeHook},
		ArtifactDigest: artifactDigest,
		Close:          closeFn,
	}, nil
}

func runOneShotKernel(ctx context.Context, binPath string, payload []byte) ([]byte, error) {
	cmd := exec.CommandContext(ctx, binPath)
	cmd.Stdin = bytes.NewReader(payload)
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr

	if err := cmd.Run(); err != nil {
		errMsg := strings.TrimSpace(stderr.String())
		if errMsg != "" {
			return nil, fmt.Errorf("kernel exec %s: %w: %s", binPath, err, errMsg)
		}
		return nil, fmt.Errorf("kernel exec %s: %w", binPath, err)
	}
	return stdout.Bytes(), nil
}

const (
	maxWorkerStderrBytes        = 64 << 10
	maxPersistentWorkerRestarts = 2
)

type cappedBuffer struct {
	buf []byte
	max int
}

func (c *cappedBuffer) Write(p []byte) (int, error) {
	limit := c.max
	if limit <= 0 {
		limit = maxWorkerStderrBytes
	}
	if len(c.buf) < limit {
		rem := limit - len(c.buf)
		if len(p) > rem {
			c.buf = append(c.buf, p[:rem]...)
		} else {
			c.buf = append(c.buf, p...)
		}
	}
	return len(p), nil
}

func (c *cappedBuffer) Reset() {
	c.buf = c.buf[:0]
}

func (c *cappedBuffer) String() string {
	return string(c.buf)
}

type persistentWorker struct {
	mu           sync.Mutex
	binPath      string
	cmd          *exec.Cmd
	stdin        io.WriteCloser
	stdoutPipe   io.ReadCloser
	stdout       *bufio.Reader
	stderr       cappedBuffer
	turns        int
	restarts     int
	fallbackOnly bool
	closed       bool
}

func (w *persistentWorker) startLocked() error {
	cmd := exec.Command(w.binPath)
	stdin, err := cmd.StdinPipe()
	if err != nil {
		return fmt.Errorf("kernel stdin pipe %s: %w", w.binPath, err)
	}
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		_ = stdin.Close()
		return fmt.Errorf("kernel stdout pipe %s: %w", w.binPath, err)
	}
	w.stderr.max = maxWorkerStderrBytes
	w.stderr.Reset()
	cmd.Stderr = &w.stderr
	if err := cmd.Start(); err != nil {
		_ = stdin.Close()
		_ = stdout.Close()
		return fmt.Errorf("kernel start %s: %w", w.binPath, err)
	}
	w.cmd = cmd
	w.stdin = stdin
	w.stdoutPipe = stdout
	w.stdout = bufio.NewReader(stdout)
	return nil
}

func (w *persistentWorker) resetLocked() {
	if w.stdin != nil {
		_ = w.stdin.Close()
		w.stdin = nil
	}
	if w.stdoutPipe != nil {
		_ = w.stdoutPipe.Close()
		w.stdoutPipe = nil
	}
	if w.cmd != nil {
		if w.cmd.Process != nil {
			_ = w.cmd.Process.Kill()
		}
		_ = w.cmd.Wait()
		w.cmd = nil
	}
	w.stdout = nil
}

func (w *persistentWorker) close() error {
	w.mu.Lock()
	defer w.mu.Unlock()
	w.closed = true
	w.resetLocked()
	return nil
}

func (w *persistentWorker) eval(ctx context.Context, payload []byte) ([]byte, error) {
	line := make([]byte, len(payload)+1)
	copy(line, payload)
	line[len(payload)] = '\n'

	for attempt := 0; attempt < 2; attempt++ {
		w.mu.Lock()
		if w.closed {
			w.mu.Unlock()
			return nil, fmt.Errorf("kernel worker %s is closed", w.binPath)
		}
		if w.fallbackOnly {
			binPath := w.binPath
			w.mu.Unlock()
			return runOneShotKernel(ctx, binPath, payload)
		}
		if w.cmd == nil {
			if err := w.startLocked(); err != nil {
				w.mu.Unlock()
				return nil, err
			}
		}

		if _, err := w.stdin.Write(line); err != nil {
			turns := w.turns
			binPath := w.binPath
			w.resetLocked()
			if turns >= 1 {
				if w.restarts < maxPersistentWorkerRestarts && attempt == 0 {
					w.restarts++
					w.turns = 0
					w.mu.Unlock()
					continue
				}
				w.fallbackOnly = true
				w.mu.Unlock()
				return runOneShotKernel(ctx, binPath, payload)
			}
			errMsg := strings.TrimSpace(w.stderr.String())
			w.mu.Unlock()
			if errMsg != "" {
				return nil, fmt.Errorf("kernel write %s: %w: %s", binPath, err, errMsg)
			}
			return nil, fmt.Errorf("kernel write %s: %w", binPath, err)
		}

		type readResult struct {
			data []byte
			err  error
		}
		ch := make(chan readResult, 1)
		reader := w.stdout
		go func() {
			b, err := reader.ReadBytes('\n')
			ch <- readResult{data: b, err: err}
		}()

		select {
		case <-ctx.Done():
			w.resetLocked()
			w.mu.Unlock()
			select {
			case <-ch:
			case <-time.After(250 * time.Millisecond):
			}
			return nil, ctx.Err()
		case res := <-ch:
			if res.err != nil {
				if len(bytes.TrimSpace(res.data)) > 0 && errors.Is(res.err, io.EOF) {
					w.turns++
					w.mu.Unlock()
					return res.data, nil
				}
				turns := w.turns
				binPath := w.binPath
				w.resetLocked()
				errMsg := strings.TrimSpace(w.stderr.String())
				if turns >= 1 {
					if w.restarts < maxPersistentWorkerRestarts && attempt == 0 {
						w.restarts++
						w.turns = 0
						w.mu.Unlock()
						continue
					}
					w.fallbackOnly = true
					w.mu.Unlock()
					return runOneShotKernel(ctx, binPath, payload)
				}
				w.mu.Unlock()
				if errMsg != "" {
					return nil, fmt.Errorf("kernel read %s: %w: %s", binPath, res.err, errMsg)
				}
				return nil, fmt.Errorf("kernel read %s: %w", binPath, res.err)
			}
			w.turns++
			w.mu.Unlock()
			return res.data, nil
		}
	}
	return runOneShotKernel(ctx, w.binPath, payload)
}

func (s *SourceKernelReloader) loadArtifact(artifactPath string) (string, string, error) {
	absPath, err := filepath.Abs(artifactPath)
	if err != nil {
		return "", "", &Error{Code: CodeInvalid, Op: "kernel.artifact", Err: err}
	}
	info, err := os.Stat(absPath)
	if err != nil {
		return "", "", &Error{Code: CodeInvalid, Op: "kernel.artifact", Err: err}
	}
	if info.IsDir() {
		return "", "", &Error{Code: CodeInvalid, Op: "kernel.artifact", Err: errors.New("artifact_path must be an executable file, not a directory")}
	}
	digest, err := hashFileSHA256(absPath)
	if err != nil {
		return "", "", &Error{Code: CodeInvalid, Op: "kernel.artifact", Err: err}
	}
	return absPath, digest, nil
}

func (s *SourceKernelReloader) buildFromSource(ctx context.Context, req HotReloadRequest) (string, string, error) {
	absSource, err := filepath.Abs(req.SourcePath)
	if err != nil {
		return "", "", &Error{Code: CodeInvalid, Op: "kernel.build", Err: err}
	}
	info, err := os.Stat(absSource)
	if err != nil {
		return "", "", &Error{Code: CodeInvalid, Op: "kernel.build", Err: err}
	}

	var srcHash string
	if info.IsDir() {
		srcHash, err = hashDirSHA256(absSource)
	} else {
		srcHash, err = hashFileSHA256(absSource)
	}
	if err != nil {
		return "", "", &Error{Code: CodeInvalid, Op: "kernel.hash", Err: err}
	}

	absCache, err := filepath.Abs(s.opts.CacheDir)
	if err != nil {
		return "", "", &Error{Code: CodeInvalid, Op: "kernel.cache", Err: err}
	}
	if err := os.MkdirAll(absCache, 0o755); err != nil {
		return "", "", &Error{Code: CodeInvalid, Op: "kernel.cache", Err: err}
	}

	explicitTC := strings.TrimSpace(req.Toolchain)
	if explicitTC == "" {
		explicitTC = strings.TrimSpace(s.opts.Toolchain)
	}
	tc := resolveToolchain(explicitTC, absSource)
	keyHash := sha256.Sum256([]byte(srcHash + "|" + tc + "|" + strings.Join(req.BuildCmd, "\x00")))
	hexPart := hex.EncodeToString(keyHash[:])[:16]
	ext := ""
	if tc == "nvcc-ptx" {
		ext = ".ptx"
	} else if runtime.GOOS == "windows" {
		ext = ".exe"
	}
	binPath := filepath.Join(absCache, hexPart+ext)

	if _, statErr := os.Stat(binPath); statErr != nil {
		s.mu.Lock()
		if s.inFlight == nil {
			s.inFlight = make(map[string]*buildFlight)
		}
		if flight, ok := s.inFlight[binPath]; ok {
			s.mu.Unlock()
			select {
			case <-flight.done:
				return flight.bin, flight.digest, flight.err
			case <-ctx.Done():
				return "", "", ctx.Err()
			}
		}
		flight := &buildFlight{done: make(chan struct{})}
		s.inFlight[binPath] = flight
		s.mu.Unlock()

		builtBin, builtDigest, buildErr := s.compileBinary(ctx, req, absSource, binPath, info.IsDir())

		s.mu.Lock()
		delete(s.inFlight, binPath)
		s.mu.Unlock()

		flight.bin = builtBin
		flight.digest = builtDigest
		flight.err = buildErr
		close(flight.done)
		return builtBin, builtDigest, buildErr
	}

	if _, err := os.Stat(binPath); err != nil {
		return "", "", &Error{Code: CodeInvalid, Op: "kernel.build", Err: fmt.Errorf("built binary missing at %s: %w", binPath, err)}
	}

	binDigest, err := hashFileSHA256(binPath)
	if err != nil {
		return "", "", &Error{Code: CodeInvalid, Op: "kernel.hash", Err: err}
	}
	return binPath, binDigest, nil
}

func (s *SourceKernelReloader) compileBinary(ctx context.Context, req HotReloadRequest, absSource, binPath string, isDir bool) (string, string, error) {
	if _, statErr := os.Stat(binPath); statErr != nil {
		tmpFile, tmpErr := os.CreateTemp(filepath.Dir(binPath), filepath.Base(binPath)+".tmp-*"+filepath.Ext(binPath))
		if tmpErr != nil {
			return "", "", &Error{Code: CodeInvalid, Op: "kernel.build", Err: fmt.Errorf("create temp binary: %w", tmpErr)}
		}
		tmpPath := tmpFile.Name()
		_ = tmpFile.Close()
		defer func() {
			_ = os.Remove(tmpPath)
		}()

		args, workDir, cmdErr := s.resolveBuildCommand(req, absSource, tmpPath, isDir)
		if cmdErr != nil {
			return "", "", cmdErr
		}
		cmd := exec.CommandContext(ctx, args[0], args[1:]...)
		if workDir != "" {
			cmd.Dir = workDir
		}

		var stderr bytes.Buffer
		cmd.Stderr = &stderr
		if err := cmd.Run(); err != nil {
			errMsg := strings.TrimSpace(stderr.String())
			if errMsg != "" {
				return "", "", &Error{Code: CodeInvalid, Op: "kernel.build", Err: fmt.Errorf("%w: %s", err, errMsg)}
			}
			return "", "", &Error{Code: CodeInvalid, Op: "kernel.build", Err: err}
		}
		if err := os.Rename(tmpPath, binPath); err != nil {
			return "", "", &Error{Code: CodeInvalid, Op: "kernel.build", Err: fmt.Errorf("rename built binary: %w", err)}
		}
	}

	if _, err := os.Stat(binPath); err != nil {
		return "", "", &Error{Code: CodeInvalid, Op: "kernel.build", Err: fmt.Errorf("built binary missing at %s: %w", binPath, err)}
	}

	binDigest, err := hashFileSHA256(binPath)
	if err != nil {
		return "", "", &Error{Code: CodeInvalid, Op: "kernel.hash", Err: err}
	}
	return binPath, binDigest, nil
}

func (s *SourceKernelReloader) resolveBuildCommand(req HotReloadRequest, absSource, binPath string, isDir bool) ([]string, string, error) {
	replacer := strings.NewReplacer("{source}", absSource, "{src}", absSource, "{output}", binPath, "{out}", binPath)
	if len(req.BuildCmd) > 0 {
		args := make([]string, len(req.BuildCmd))
		for i, a := range req.BuildCmd {
			args[i] = replacer.Replace(a)
		}
		return args, "", nil
	}
	if len(s.opts.BuildCmd) > 0 {
		args := make([]string, len(s.opts.BuildCmd))
		for i, a := range s.opts.BuildCmd {
			args[i] = replacer.Replace(a)
		}
		return args, "", nil
	}
	explicitTC := strings.TrimSpace(req.Toolchain)
	if explicitTC == "" {
		explicitTC = strings.TrimSpace(s.opts.Toolchain)
	}
	tc := resolveToolchain(explicitTC, absSource)
	switch tc {
	case "go":
		if isDir {
			return []string{s.opts.GoBin, "build", "-o", binPath, "."}, absSource, nil
		}
		return []string{s.opts.GoBin, "build", "-o", binPath, absSource}, "", nil
	case "c-cc":
		return []string{"cc", "-O2", absSource, "-o", binPath}, "", nil
	case "nvcc-ptx":
		return []string{"nvcc", "-ptx", "-O3", absSource, "-o", binPath}, "", nil
	default:
		return nil, "", &Error{Code: CodeInvalid, Op: "kernel.build", Err: fmt.Errorf("unsupported toolchain %q (use go, c-cc, nvcc-ptx, or build_cmd)", req.Toolchain)}
	}
}

func hashFileSHA256(path string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", err
	}
	return "sha256:" + hex.EncodeToString(h.Sum(nil)), nil
}

func hashDirSHA256(dir string) (string, error) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return "", err
	}
	var files []string
	for _, e := range entries {
		if e.IsDir() {
			continue
		}
		name := e.Name()
		if strings.HasSuffix(name, ".go") || name == "go.mod" {
			files = append(files, name)
		}
	}
	sort.Strings(files)
	if len(files) == 0 {
		return "", fmt.Errorf("no .go files found in %s", dir)
	}
	h := sha256.New()
	for _, name := range files {
		h.Write([]byte(name))
		h.Write([]byte{0})
		data, err := os.ReadFile(filepath.Join(dir, name))
		if err != nil {
			return "", err
		}
		h.Write(data)
		h.Write([]byte{0})
	}
	return "sha256:" + hex.EncodeToString(h.Sum(nil)), nil
}
