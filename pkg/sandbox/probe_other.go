//go:build !linux

package sandbox

func probeUserNS() UserNSProbe {
	return UserNSProbe{Available: false, Reason: "not-linux"}
}

func probeLandlock() LandlockProbe {
	return LandlockProbe{Available: false, Reason: "not-linux"}
}

func probeKVM() KVMProbe {
	return KVMProbe{Available: false, Reason: "not-linux"}
}

func probeBwrap() BwrapProbe {
	return BwrapProbe{Available: false, Reason: "not-linux"}
}
