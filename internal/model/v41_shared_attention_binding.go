package model

import "github.com/anthony-chaudhary/fak/internal/compute"

type v41SharedAttentionBinding struct {
	ordinary v41SharedAttentionFunc
	native   v41BoundSharedAttention
}

type v41BoundSharedAttention struct {
	core    *v41SharedAttentionCore
	owner   *Session
	model   *Model
	backend compute.Backend
}

func newV41SharedAttentionBinding(attend v41SharedAttentionFunc) *v41SharedAttentionBinding {
	if attend == nil {
		return nil
	}
	return &v41SharedAttentionBinding{ordinary: attend}
}

func (b *v41SharedAttentionBinding) attentionFunc() v41SharedAttentionFunc {
	if b == nil {
		return nil
	}
	return b.ordinary
}

func (st *v41ForwardState) sharedAttentionFunc() v41SharedAttentionFunc {
	if st == nil {
		return nil
	}
	return st.sharedAttentionBinding.attentionFunc()
}

func (scratch *v41ProjScratch) sharedAttentionFunc() v41SharedAttentionFunc {
	if scratch == nil {
		return nil
	}
	return scratch.sharedAttentionBinding.attentionFunc()
}

func (st *v41ForwardState) setSharedAttention(attend v41SharedAttentionFunc) {
	st.sharedAttentionBinding = newV41SharedAttentionBinding(attend)
}

func (st *v41ForwardState) bindCanonicalSharedAttention(binding *v41SharedAttentionBinding) {
	st.sharedAttentionBinding = binding
}

func (st *v41ForwardState) copySharedAttentionFrom(from *v41ForwardState) {
	if from == nil {
		st.sharedAttentionBinding = nil
		return
	}
	st.sharedAttentionBinding = from.sharedAttentionBinding
}

func (scratch *v41ProjScratch) copySharedAttentionFrom(from *v41ForwardState) {
	if from == nil {
		scratch.sharedAttentionBinding = nil
		return
	}
	scratch.sharedAttentionBinding = from.sharedAttentionBinding
}

func (scratch *v41ProjScratch) clearSharedAttention() {
	scratch.sharedAttentionBinding = nil
}
