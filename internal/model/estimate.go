package model

import (
	"encoding/json"
	"fmt"
	"math"
)

func EstimateSafetensorsLoadBytes(path string) (int64, error) {
	sf, err := openSafetensorsFile(path)
	if err != nil {
		return 0, err
	}
	defer sf.Close()
	var total int64
	for _, name := range safetensorsTensorNames(sf.hdr) {
		var e stEntry
		if err := json.Unmarshal(sf.hdr[name], &e); err != nil {
			return 0, fmt.Errorf("safetensors: estimate %s: %w", name, err)
		}
		switch e.Dtype {
		case "F32", "BF16", "F16":
			elems, ok := checkedShapeProduct(e.Shape...)
			if !ok {
				return 0, fmt.Errorf("safetensors: estimate %s shape %v overflows element count", name, e.Shape)
			}
			n := int64(elems) * 4
			if n/4 != int64(elems) || total > math.MaxInt64-n {
				return 0, fmt.Errorf("safetensors: estimate %s f32 byte size overflows int64", name)
			}
			total += n
		default:
			if len(e.DataOffsets) != 2 || int64(e.DataOffsets[1]) < int64(e.DataOffsets[0]) {
				return 0, fmt.Errorf("safetensors: estimate %s malformed data_offsets", name)
			}
			span := int64(e.DataOffsets[1]) - int64(e.DataOffsets[0])
			if total > math.MaxInt64-span {
				return 0, fmt.Errorf("safetensors: estimate %s byte size overflows int64", name)
			}
			total += span
		}
	}
	return total, nil
}
