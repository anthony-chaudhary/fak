//go:build !linux

package model

import "os"

func adviseEngramFile(*os.File, int64, int64) {}
