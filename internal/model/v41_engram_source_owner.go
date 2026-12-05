package model

type v41EngramSourceReadOwner interface {
	V41EngramHoldSourceReads() (release func(), closing <-chan struct{}, ok bool)
}

func v41EngramForwardSourceHold(source any) (func(), <-chan struct{}, bool) {
	owner, ok := source.(v41EngramSourceReadOwner)
	if !ok {
		return nil, nil, false
	}
	return owner.V41EngramHoldSourceReads()
}

func (s *v41PackedEngramRowSource) V41EngramHoldSourceReads() (func(), <-chan struct{}, bool) {
	if s == nil {
		return nil, nil, false
	}
	return v41EngramForwardSourceHold(s.reader)
}

func (s *v41VerifiedEngramRowSource) V41EngramHoldSourceReads() (func(), <-chan struct{}, bool) {
	if s == nil {
		return nil, nil, false
	}
	return v41EngramForwardSourceHold(s.inner)
}

func (s *v41EngramQ2KRowSource) V41EngramHoldSourceReads() (func(), <-chan struct{}, bool) {
	if s == nil {
		return nil, nil, false
	}
	return v41EngramForwardSourceHold(s.enc)
}
