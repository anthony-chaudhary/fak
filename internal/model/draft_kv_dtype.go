package model

func ResolveDraftKVDtype(target KVPrecision, override *KVPrecision, usesKV bool) KVPrecision {
	if !usesKV {
		return ""
	}
	if override != nil {
		return *override
	}
	return target
}
