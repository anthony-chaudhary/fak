package modelengine

import (
	"strconv"

	"github.com/anthony-chaudhary/fak/internal/abi"
	"github.com/anthony-chaudhary/fak/internal/model"
)

type nativeRestoreReads struct {
	windows                                             int64
	ownedBytes, untouchedBlocks, unreadBytes, readBytes int64
}

func (w *nativeRestoreReads) add(r model.PagedReadWindow) {
	w.windows++
	size := int64(len(r.OwnedBlockIDs)) * r.BytesPerBlock
	w.ownedBytes += size
	w.untouchedBlocks += int64(len(r.OwnedBlockIDs) - len(r.ReadBlockIDs))
	w.unreadBytes += size - r.UniqueBytesRead
	w.readBytes += r.PayloadBytesRead
}

func (w nativeRestoreReads) writeResult(r *abi.Result) {
	if w.windows == 0 || r == nil || r.Status != abi.StatusOK {
		return
	}
	if r.Meta == nil {
		r.Meta = make(map[string]string, 5)
	}
	r.Meta["kv_restore_windows"] = strconv.FormatInt(w.windows, 10)
	r.Meta["kv_restore_owned_bytes_sum"] = strconv.FormatInt(w.ownedBytes, 10)
	r.Meta["kv_restore_untouched_blocks_sum"] = strconv.FormatInt(w.untouchedBlocks, 10)
	r.Meta["kv_restore_unread_bytes_sum"] = strconv.FormatInt(w.unreadBytes, 10)
	r.Meta["kv_restore_payload_bytes_read"] = strconv.FormatInt(w.readBytes, 10)
}
