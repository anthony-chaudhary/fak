package modelengine

func (c *NativePDCluster) IsEOS(token int) bool {
	return c != nil && c.m != nil && c.m.Cfg.IsEOS(token)
}
