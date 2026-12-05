package model

import (
	"strings"
)

func EstimateGLM5NextImageTokenBudget(imgW, imgH int) int {
	if imgW <= 0 || imgH <= 0 {
		return 0
	}
	const tileSize = 448
	tilesW := (imgW + tileSize - 1) / tileSize
	tilesH := (imgH + tileSize - 1) / tileSize
	totalTiles := tilesW * tilesH
	if totalTiles == 0 {
		totalTiles = 1
	}
	return totalTiles*256 + 2
}

func SpliceGLM5NextImageTokens(prompt, placeholder string, numTiles int) string {
	if numTiles <= 0 {
		numTiles = 1
	}
	var sb strings.Builder
	sb.WriteString(GLM5NextTokenBeginImage)
	padCount := numTiles * 256
	for i := 0; i < padCount; i++ {
		sb.WriteString(GLM5NextTokenImagePad)
	}
	sb.WriteString(GLM5NextTokenEndImage)
	replacement := sb.String()

	if placeholder == "" {
		placeholder = "<image>"
	}
	return strings.ReplaceAll(prompt, placeholder, replacement)
}
