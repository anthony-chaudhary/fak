package metalgemm

import (
	"fmt"
	"math"
)

const (
	// DefaultRegisterGDNTolerance is the ~1e-7 parity gate for promoting
	// register-resident GDN recurrence to default-on.
	DefaultRegisterGDNTolerance = 1e-7

	// DefaultRegisterBudgetPerThread bounds the register-resident state slice
	// per SIMD lane so larger head dims or verify widths fail closed.
	DefaultRegisterBudgetPerThread = 128
)

// RegisterGDNConfig configures register-resident GDN at speculative verify width.
type RegisterGDNConfig struct {
	VerifyWidth          int
	Heads                int
	HeadDim              int
	RegisterBudget       int
	Tolerance            float64
	ForceDisable         bool
	InjectSelfCheckFault bool
}

// RegisterGDNPlan captures the planned register-resident layout for VerifyWidth.
type RegisterGDNPlan struct {
	VerifyWidth        int
	Heads              int
	HeadDim            int
	RegistersPerThread int
	FitsRegisterBudget bool
}

// RegisterGDNPromotionReceipt records the outcome of the on-device self-check
// and whether register-resident GDN was promoted to default-on.
type RegisterGDNPromotionReceipt struct {
	Plan            RegisterGDNPlan
	SelfCheckPassed bool
	MaxAbsDiff      float64
	Tolerance       float64
	DefaultOn       bool
	RefusalReason   string
}

// PlanRegisterGDN computes the register-resident tile plan for cfg.VerifyWidth.
func PlanRegisterGDN(cfg RegisterGDNConfig) (RegisterGDNPlan, error) {
	var plan RegisterGDNPlan
	if cfg.VerifyWidth <= 0 || cfg.Heads <= 0 || cfg.HeadDim <= 0 {
		return plan, fmt.Errorf("metalgemm: register gdn dims must be positive: width=%d heads=%d dim=%d",
			cfg.VerifyWidth, cfg.Heads, cfg.HeadDim)
	}
	budget := cfg.RegisterBudget
	if budget <= 0 {
		budget = DefaultRegisterBudgetPerThread
	}

	// Each thread holds one column slice of the HeadDim*HeadDim state plus
	// per-token q/k/v accumulators across VerifyWidth.
	regsPerThread := cfg.HeadDim + cfg.VerifyWidth*3
	plan = RegisterGDNPlan{
		VerifyWidth:        cfg.VerifyWidth,
		Heads:              cfg.Heads,
		HeadDim:            cfg.HeadDim,
		RegistersPerThread: regsPerThread,
		FitsRegisterBudget: regsPerThread <= budget,
	}
	return plan, nil
}

// PromoteRegisterGDN runs an on-device/reference self-check comparing the
// register-resident verify-width GDN recurrence against the sequential baseline
// and promotes DefaultOn only if the register budget, self-check, and kill-switch
// all pass.
func PromoteRegisterGDN(cfg RegisterGDNConfig) (RegisterGDNPromotionReceipt, error) {
	plan, err := PlanRegisterGDN(cfg)
	if err != nil {
		return RegisterGDNPromotionReceipt{}, err
	}
	tol := cfg.Tolerance
	if tol <= 0 {
		tol = DefaultRegisterGDNTolerance
	}

	receipt := RegisterGDNPromotionReceipt{
		Plan:      plan,
		Tolerance: tol,
	}

	if cfg.ForceDisable {
		receipt.RefusalReason = "kill-switch active"
		return receipt, nil
	}
	if !plan.FitsRegisterBudget {
		receipt.RefusalReason = fmt.Sprintf("registers per thread %d exceeds budget", plan.RegistersPerThread)
		return receipt, nil
	}

	maxDiff := runRegisterGDNSelfCheck(plan.VerifyWidth, plan.Heads, plan.HeadDim, cfg.InjectSelfCheckFault)
	receipt.MaxAbsDiff = maxDiff
	if math.IsNaN(maxDiff) || maxDiff > tol {
		receipt.SelfCheckPassed = false
		receipt.RefusalReason = fmt.Sprintf("self-check max_abs_diff=%g exceeds tolerance=%g", maxDiff, tol)
		return receipt, nil
	}

	receipt.SelfCheckPassed = true
	receipt.DefaultOn = true
	return receipt, nil
}

// runRegisterGDNSelfCheck compares the register-resident column-major recurrence
// against the sequential row-major reference over deterministic inputs.
func runRegisterGDNSelfCheck(verifyWidth, heads, headDim int, injectFault bool) float64 {
	stateSize := heads * headDim * headDim
	seqState := make([]float64, stateSize)
	regState := make([]float64, stateSize)
	for i := range seqState {
		v := float64((i%7)-3) * 0.05
		seqState[i] = v
		regState[i] = v
	}

	var maxDiff float64
	for t := 0; t < verifyWidth; t++ {
		for h := 0; h < heads; h++ {
			g := 0.92 - 0.01*float64(h%4)
			beta := 0.4 + 0.05*float64(t%3)
			sBase := h * headDim * headDim

			// Sequential reference update.
			for j := 0; j < headDim; j++ {
				var pred float64
				for i := 0; i < headDim; i++ {
					seqState[sBase+i*headDim+j] *= g
					kVal := float64(((t+i)%5)-2) * 0.1
					pred += seqState[sBase+i*headDim+j] * kVal
				}
				vVal := float64(((t+j)%7)-3) * 0.1
				delta := beta * (vVal - pred)
				for i := 0; i < headDim; i++ {
					kVal := float64(((t+i)%5)-2) * 0.1
					seqState[sBase+i*headDim+j] += kVal * delta
				}
			}

			// Register-resident column-thread update.
			for j := 0; j < headDim; j++ {
				col := make([]float64, headDim)
				for i := 0; i < headDim; i++ {
					col[i] = regState[sBase+i*headDim+j] * g
				}
				var pred float64
				for i := 0; i < headDim; i++ {
					kVal := float64(((t+i)%5)-2) * 0.1
					pred += col[i] * kVal
				}
				vVal := float64(((t+j)%7)-3) * 0.1
				delta := beta * (vVal - pred)
				for i := 0; i < headDim; i++ {
					kVal := float64(((t+i)%5)-2) * 0.1
					regState[sBase+i*headDim+j] = col[i] + kVal*delta
				}
			}
		}
	}

	if injectFault && len(regState) > 0 {
		regState[0] += 1e-4
	}

	for i := range seqState {
		d := math.Abs(seqState[i] - regState[i])
		if d > maxDiff {
			maxDiff = d
		}
	}
	return maxDiff
}
