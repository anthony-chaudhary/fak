//go:build !windows

package workerworktree

func detectVolumeFilesystem(path string) string {
	return ""
}
