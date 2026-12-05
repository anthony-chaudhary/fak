package model

import "fmt"

type KimiK31LatentMoEConfig struct {
	Hidden             int
	Latent             int
	ExpertIntermediate int
	LatentUseNorm      bool
	RMSNormEps         float32
}

type KimiK31LatentMoEWeights struct {
	DownProj   []float32
	UpProj     []float32
	LatentNorm []float32
}

var ErrKimiK31LatentMoEShape = fmt.Errorf("model: kimi-k31 latent-moe shape mismatch")

func ValidateKimiK31LatentMoE(cfg KimiK31LatentMoEConfig, w KimiK31LatentMoEWeights) error {
	if cfg.Hidden <= 0 || cfg.Latent <= 0 || cfg.ExpertIntermediate <= 0 {
		return fmt.Errorf("%w: bad geometry hidden=%d latent=%d inter=%d",
			ErrKimiK31LatentMoEShape, cfg.Hidden, cfg.Latent, cfg.ExpertIntermediate)
	}
	if len(w.DownProj) != cfg.Latent*cfg.Hidden {
		return fmt.Errorf("%w: DownProj len %d != latent*hidden %d", ErrKimiK31LatentMoEShape, len(w.DownProj), cfg.Latent*cfg.Hidden)
	}
	if len(w.UpProj) != cfg.Hidden*cfg.Latent {
		return fmt.Errorf("%w: UpProj len %d != hidden*latent %d", ErrKimiK31LatentMoEShape, len(w.UpProj), cfg.Hidden*cfg.Latent)
	}
	if cfg.LatentUseNorm {
		if cfg.RMSNormEps <= 0 {
			return fmt.Errorf("%w: RMSNormEps %v must be > 0", ErrKimiK31LatentMoEShape, cfg.RMSNormEps)
		}
		if len(w.LatentNorm) != cfg.Latent {
			return fmt.Errorf("%w: LatentNorm len %d != latent %d", ErrKimiK31LatentMoEShape, len(w.LatentNorm), cfg.Latent)
		}
	}
	return nil
}

func KimiK31LatentRoutedInput(cfg KimiK31LatentMoEConfig, w KimiK31LatentMoEWeights, x []float32) []float32 {
	if len(x) != cfg.Hidden {
		panic(fmt.Sprintf("model: kimi-k31 latent-moe: input length %d != Hidden %d", len(x), cfg.Hidden))
	}
	return kdaMatVecMul(w.DownProj, x, cfg.Latent, cfg.Hidden)
}

func KimiK31LatentNorm(cfg KimiK31LatentMoEConfig, w KimiK31LatentMoEWeights, latent []float32) []float32 {
	if len(latent) != cfg.Latent {
		panic(fmt.Sprintf("model: kimi-k31 latent-moe: latent length %d != Latent %d", len(latent), cfg.Latent))
	}
	if !cfg.LatentUseNorm {
		return latent
	}
	out := make([]float32, cfg.Latent)
	rmsnormInto(out, latent, w.LatentNorm, cfg.RMSNormEps)
	return out
}

func KimiK31LatentTail(cfg KimiK31LatentMoEConfig, w KimiK31LatentMoEWeights, latent []float32) []float32 {
	if len(latent) != cfg.Latent {
		panic(fmt.Sprintf("model: kimi-k31 latent-moe: latent length %d != Latent %d", len(latent), cfg.Latent))
	}
	return kdaMatVecMul(w.UpProj, latent, cfg.Hidden, cfg.Latent)
}
