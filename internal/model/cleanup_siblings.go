package model

func runBackendSiblingCleanup(actions ...func()) {
	var first backendCleanupPanic
	finished := 0
	defer func() {
		if finished == len(actions) && first.present {
			panic(first.value)
		}
	}()
	for i := len(actions) - 1; i >= 0; i-- {
		action := actions[i]
		defer func() {
			func() {
				complete := false
				defer func() {
					if !complete {
						value := recover()
						if !first.present {
							first.value, first.present = value, true
						}
					}
				}()
				action()
				complete = true
			}()
			finished++
		}()
	}
}

func suppressBackendCleanupPanic(action func()) {
	defer func() { _ = recover() }()
	action()
}
