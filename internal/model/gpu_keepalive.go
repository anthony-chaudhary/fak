package model

var beginSessionGPUKeepAlive = func(*Session) func() { return func() {} }

func (s *Session) BeginGPUKeepAlive() func() { return beginSessionGPUKeepAlive(s) }
