//go:build !(cuda && cgo)

package compute

type Ink2CertifiedQ5Prepared struct{}

func (p *Ink2CertifiedQ5Prepared) WorkspaceWords() (activation, fixup int) { return 0, 0 }
