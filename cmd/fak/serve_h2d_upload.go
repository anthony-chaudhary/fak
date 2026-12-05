package main

import "fmt"

type ServeH2DUploadSummary struct {
	ModelFamily string
	DirectBytes uint64
	TotalBytes  uint64
}

func (s ServeH2DUploadSummary) Format() string {
	base := FormatServeH2DUpload(s.DirectBytes, s.TotalBytes)
	if s.ModelFamily == "" {
		return base
	}
	return fmt.Sprintf("model_family=%s %s", s.ModelFamily, base)
}

func FormatServeH2DUpload(direct, total uint64) string {
	staged := "unknown"
	if direct <= total {
		staged = fmt.Sprint(total - direct)
	}
	return fmt.Sprintf("h2d_direct=%d h2d_total=%d h2d_staged=%s scope=process-cumulative", direct, total, staged)
}

func formatServeH2DUpload(direct, total uint64) string {
	return FormatServeH2DUpload(direct, total)
}
