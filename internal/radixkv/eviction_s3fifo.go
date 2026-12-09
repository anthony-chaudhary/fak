package radixkv

import "github.com/anthony-chaudhary/fak/internal/eviction"

type (
	S3FIFOPolicy = eviction.S3FIFOPolicy
	S3FIFOConfig = eviction.S3FIFOConfig
	S3FIFOQueue  = eviction.S3FIFOQueue
)

const (
	S3FIFONotResident = eviction.S3FIFONotResident
	S3FIFOWindow      = eviction.S3FIFOWindow
	S3FIFOProbation   = eviction.S3FIFOProbation
	S3FIFOProtected   = eviction.S3FIFOProtected
)

var ErrS3FIFOZeroCapacity = eviction.ErrS3FIFOZeroCapacity

func NewS3FIFOPolicy(cfg S3FIFOConfig) (*S3FIFOPolicy, error) {
	return eviction.NewS3FIFOPolicy(cfg)
}
