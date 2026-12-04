package compute

import "fmt"

const metalCascade2DShaderSource = `
#include <metal_stdlib>
using namespace metal;

inline float decode_fp8_e4m3fn(uchar b) {
    uint sign = (uint(b & 0x80u)) << 24;
    uint e = (b >> 3) & 0xFu;
    uint m = b & 0x7u;
    if (e == 0u) {
        float v = float(m) * (1.0f / 512.0f);
        return sign ? -v : v;
    }
    return as_type<float>(sign | ((e + 120u) << 23) | (m << 20));
}

inline float decode_q8_0_elem(device const uchar* blk, uint d) {
    uint bIdx = d >> 5;
    uint i = d & 31u;
    device const uchar* bp = blk + bIdx * 34u;
    ushort hbits = ushort(bp[0]) | (ushort(bp[1]) << 8);
    half sc = as_type<half>(hbits);
    char q = char(bp[2 + i]);
    return float(sc) * float(q);
}

kernel void cascade_2d_attend_f32_fp8(
    device const float* Q [[buffer(0)]],
    device const float* prefK [[buffer(1)]],
    device const float* prefV [[buffer(2)]],
    device const uchar* sufK [[buffer(3)]],
    device const uchar* sufV [[buffer(4)]],
    device const float* sufScaleK [[buffer(5)]],
    device const float* sufScaleV [[buffer(6)]],
    device float* Out [[buffer(7)]],
    constant int& C [[buffer(8)]],
    constant int& P [[buffer(9)]],
    constant int& S [[buffer(10)]],
    constant int& H [[buffer(11)]],
    constant int& KVH [[buffer(12)]],
    constant int& D [[buffer(13)]],
    constant int& BM [[buffer(14)]],
    constant float& scale [[buffer(15)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    int h = int(gid.x);
    int qBase = int(gid.y) * BM;
    if (h >= H || qBase >= C) return;

    int grp = H / KVH;
    int kvh = h / grp;
    int kvStride = KVH * D;
    int warp = int(tid >> 5);
    int lane = int(tid & 31u);
    int nWarps = int(tg_size >> 5);

    threadgroup float sK[16 * 128];
    threadgroup float sV[16 * 128];

    for (int qiOff = warp; qiOff < BM; qiOff += nWarps) {
        int agent = qBase + qiOff;
        bool act = agent < C;
        float qReg[4];
        float acc[4];
        for (int u = 0; u < 4; ++u) {
            int d = lane + 32 * u;
            qReg[u] = (act && d < D) ? Q[(agent * H + h) * D + d] : 0.0f;
            acc[u] = 0.0f;
        }
        float m = -1e30f;
        float l = 0.0f;

        for (int p0 = 0; p0 < P; p0 += 16) {
            int nTile = min(16, P - p0);
            for (int idx = int(tid); idx < nTile * D; idx += int(tg_size)) {
                int tk = idx / D;
                int td = idx % D;
                int pOff = (p0 + tk) * kvStride + kvh * D + td;
                sK[tk * D + td] = prefK[pOff];
                sV[tk * D + td] = prefV[pOff];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (act) {
                for (int k = 0; k < nTile; ++k) {
                    float dot = 0.0f;
                    for (int u = 0; u < 4; ++u) {
                        int d = lane + 32 * u;
                        if (d < D) dot += qReg[u] * sK[k * D + d];
                    }
                    dot = simd_sum(dot);
                    float sc = dot * scale;
                    float mn = max(m, sc);
                    float a = exp(m - mn);
                    float b = exp(sc - mn);
                    l = l * a + b;
                    m = mn;
                    for (int u = 0; u < 4; ++u) {
                        int d = lane + 32 * u;
                        if (d < D) acc[u] = acc[u] * a + b * sV[k * D + d];
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (act && S > 0) {
            for (int s = 0; s < S; ++s) {
                int rIdx = (agent * S + s) * KVH + kvh;
                float scK = sufScaleK[rIdx];
                float scV = sufScaleV[rIdx];
                float dot = 0.0f;
                for (int u = 0; u < 4; ++u) {
                    int d = lane + 32 * u;
                    if (d < D) {
                        dot += qReg[u] * (decode_fp8_e4m3fn(sufK[rIdx * D + d]) * scK);
                    }
                }
                dot = simd_sum(dot);
                float sc = dot * scale;
                float mn = max(m, sc);
                float a = exp(m - mn);
                float b = exp(sc - mn);
                l = l * a + b;
                m = mn;
                for (int u = 0; u < 4; ++u) {
                    int d = lane + 32 * u;
                    if (d < D) {
                        float vv = decode_fp8_e4m3fn(sufV[rIdx * D + d]) * scV;
                        acc[u] = acc[u] * a + b * vv;
                    }
                }
            }
            float invL = 1.0f / l;
            for (int u = 0; u < 4; ++u) {
                int d = lane + 32 * u;
                if (d < D) Out[(agent * H + h) * D + d] = acc[u] * invL;
            }
        } else if (act) {
            float invL = 1.0f / l;
            for (int u = 0; u < 4; ++u) {
                int d = lane + 32 * u;
                if (d < D) Out[(agent * H + h) * D + d] = acc[u] * invL;
            }
        }
    }
}
`

type MetalCascade2DConfig struct {
	Cascade2DConfig
	ThreadsPerGroup int
}

type MetalCascade2DPlan struct {
	Schedule        Cascade2DTileSchedule
	KernelName      string
	GridX           int
	GridY           int
	ThreadsPerGroup int
	ThreadgroupMemB int
}

func PlanMetalCascade2D(cfg MetalCascade2DConfig) (MetalCascade2DPlan, error) {
	sched, err := PlanCascade2D(cfg.Cascade2DConfig)
	if err != nil {
		return MetalCascade2DPlan{}, err
	}
	tpg := cfg.ThreadsPerGroup
	if tpg <= 0 {
		tpg = 256
	}
	if tpg%32 != 0 {
		return MetalCascade2DPlan{}, fmt.Errorf("metal cascade 2d: ThreadsPerGroup=%d must be multiple of 32", tpg)
	}
	kname := "cascade_2d_attend_f32_fp8"
	if cfg.SuffixFormat == CascadeSuffixQ8_0 {
		kname = "cascade_2d_attend_f32_q8_0"
	}
	tgBytes := 2 * sched.PrefixTileP * cfg.HeadDim * 4
	return MetalCascade2DPlan{
		Schedule:        sched,
		KernelName:      kname,
		GridX:           cfg.NumHeads,
		GridY:           sched.NumQueryTiles,
		ThreadsPerGroup: tpg,
		ThreadgroupMemB: tgBytes,
	}, nil
}

type MetalCascade2DBridge struct {
	cfg  MetalCascade2DConfig
	plan MetalCascade2DPlan
}

func NewMetalCascade2DBridge(cfg MetalCascade2DConfig) (*MetalCascade2DBridge, error) {
	plan, err := PlanMetalCascade2D(cfg)
	if err != nil {
		return nil, err
	}
	return &MetalCascade2DBridge{cfg: cfg, plan: plan}, nil
}

func (b *MetalCascade2DBridge) ShaderSource() string {
	return metalCascade2DShaderSource
}

func (b *MetalCascade2DBridge) Plan() MetalCascade2DPlan {
	return b.plan
}

func (b *MetalCascade2DBridge) AttendFallbackCPU(
	q, prefK, prefV []float32,
	suf *Cascade2DQuantizedSuffix,
	scale float32,
) ([]float32, error) {
	return Cascade2DAttendCPU(
		q, prefK, prefV, suf,
		b.cfg.ConcurrentAgents,
		b.cfg.PrefixTokens,
		b.cfg.SuffixTokens,
		b.cfg.NumHeads,
		b.cfg.NumKVHeads,
		b.cfg.HeadDim,
		b.plan.Schedule.QueryTileBM,
		scale,
	)
}
