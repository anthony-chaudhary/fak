package model

func v41GroupedPanelChunks(rows int, supports func(int) bool) []int {
	var out []int
	var checked, admitted [7]bool
	for rows > 0 {
		if rows > 8 && rows < 64 && rows&(rows-1) != 0 && supports(rows) {
			out = append(out, rows)
			break
		}
		n := 64
		for power := 6; ; power-- {
			if n <= rows {
				if n <= 8 {
					break
				}
				if !checked[power] {
					checked[power], admitted[power] = true, supports(n)
				}
				if admitted[power] {
					break
				}
			}
			n /= 2
		}
		out = append(out, n)
		rows -= n
	}
	return out
}
