package gateway

import "github.com/anthony-chaudhary/fak/internal/compute"

func computeFusionsHealth() map[string]any {
	if compute.FusedCounts() == nil {
		return nil
	}
	missing := []map[string]string{}
	for _, w := range compute.FusedShaderWarnings() {
		missing = append(missing, map[string]string{"op": w.Op, "shader": w.Shader})
	}
	return map[string]any{
		"default_off":    compute.DefaultOffFusions(),
		"missing_shader": missing,
	}
}
