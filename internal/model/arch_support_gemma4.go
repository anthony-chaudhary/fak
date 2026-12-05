package model

type ResidentQuantUnsupportedError struct {
	// Arch is the checkpoint's architecture family key (cfg.archFamilyKey(), e.g. "gemma4").
	Arch   string
	Format string
	Mode   string
}

func (e *ResidentQuantUnsupportedError) Error() string {
	arch := e.Arch
	if arch == "" {
		arch = "<unknown>"
	}
	format := e.Format
	if format == "" {
		format = "resident-quant"
	}
	msg := "model: unsupported " + format + " forward for architecture " + arch +
		": this checkpoint uses a per-layer attention head_dim (e.g. gemma4's local/global " +
		"layers) that the generic uniform-geometry qk-norm band assumes is the scalar " +
		"cfg.HeadDim (issue #4274)."
	if e.Mode != "" {
		return msg + " The dedicated gemma4 forward IS wired on the host resident path " +
			"(issue #5495), but not for this session's " + e.Mode + " mode; drop that mode and " +
			"serve on a CPU resident session."
	}
	return msg + " No dedicated forward is wired for this geometry on the resident-quant " +
		"path (gemma4 has one since issue #5495; this architecture does not). Serve this " +
		"architecture on the f32 (non-quant) forward."
}

func (c Config) heterogeneousHeadDim() bool {
	for _, hd := range c.HeadDimPerLayer {
		if hd > 0 && hd != c.HeadDim {
			return true
		}
	}
	return false
}

func (s *Session) residentQuantForwardFormat() string {
	switch {
	case s.Q4K:
		return "Q4_K"
	case s.Q4:
		return "Q4"
	case s.GPTQ:
		return "GPTQ"
	case s.Quant:
		return "Q8_0"
	default:
		return ""
	}
}

func (s *Session) residentQuantForwardUnsupported() error {
	format := s.residentQuantForwardFormat()
	if format == "" {
		return nil // not a resident-quant CPU forward — nothing to refuse here
	}
	if s.M.Cfg.heterogeneousHeadDim() {
		return &ResidentQuantUnsupportedError{Arch: s.M.Cfg.archFamilyKey(), Format: format}
	}
	return nil
}

func (s *Session) requireResidentQuantForwardSupported() {
	if err := s.residentQuantForwardUnsupported(); err != nil {
		panic(err)
	}
}
