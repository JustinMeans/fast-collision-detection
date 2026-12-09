#include <metal_stdlib>
using namespace metal;

constant uint INVALID_ID = 0xffffffffu;
constant uint CAND_STRIDE = 4u;
constant uint CAND_K = 4u;
constant uint HASH_SLOTS_VT = 8u;
constant uint HASH_SLOTS_EE = 8u;
constant float LOCAL_CREASE_R2 = 0.0024f * 0.0024f;

struct StMetalParams {
    uint vertexCount;
    uint faceCount;
    uint edgeCount;
    uint maxVtPairs;
    uint maxEePairs;
    uint hashBuckets;
    uint hashMask;
    uint detectCount;
    float queryRadius;
    float localRestRadius;
    float invCellSize;
    float edgeParallelEps;
    uint facePatchCount;
    uint enablePatchCull;
    float invCellSizeE;
    uint doHash;            // 1 = rebuild lossy direct-slot hash + sample, 0 = 100% hash-free ST-Prop
};

// Per-step packed edge record: one 32 B gather per candidate edge instead of edges[] + 2 position gathers.
struct EdgeData {
    float4 p0_u0; // xyz = p0, w = as_float(u0)
    float4 p1_u1; // xyz = p1, w = as_float(u1)
};

// Per-step packed triangle record: one 48 B gather per candidate face instead of faces[] + 3 position gathers.
struct TriData {
    float4 a_la; // xyz = a, w = as_float(la)
    float4 b_lb;
    float4 c_lc;
};

struct PatchWorldData {
    float4 loMinCos;
    float4 hiUnused;
    float4 nBar;
};

inline float3 readV3(device const float* arr, uint idx) {
    uint o = idx * 3u;
    return float3(arr[o], arr[o + 1u], arr[o + 2u]);
}

inline uint hashCell3(int3 c, uint mask) {
    uint h = (uint(c.x) * 73856093u) + (uint(c.y) * 19349663u) + (uint(c.z) * 83492791u);
    return h & mask;
}

inline float triangleDistSq(float3 a, float3 b, float3 c, float3 p) {
    float3 ab = b - a;
    float3 ac = c - a;
    float3 ap = p - a;
    float d1 = dot(ab, ap), d2 = dot(ac, ap);
    if (d1 <= 0.0f && d2 <= 0.0f) return dot(ap, ap);

    float3 bp = p - b;
    float d3 = dot(ab, bp), d4 = dot(ac, bp);
    if (d3 >= 0.0f && d4 <= d3) return dot(bp, bp);

    float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
        float3 diff = ap - (d1 / (d1 - d3)) * ab;
        return dot(diff, diff);
    }

    float3 cp = p - c;
    float d5 = dot(ab, cp), d6 = dot(ac, cp);
    if (d6 >= 0.0f && d5 <= d6) return dot(cp, cp);

    float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
        float3 diff = ap - (d2 / (d2 - d6)) * ac;
        return dot(diff, diff);
    }

    float va = d3 * d6 - d5 * d4;
    if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
        float w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        float3 diff = bp - w * (c - b);
        return dot(diff, diff);
    }

    float denom = 1.0f / (va + vb + vc);
    float v = vb * denom;
    float w = vc * denom;
    float3 diff = ap - ab * v - ac * w;
    return dot(diff, diff);
}

inline float closestEdgeEdgeDistSqFast(float3 p1, float3 d1, float a, float invA,
                                       float3 p2, float3 d2, float e, float invE) {
    float3 r = p1 - p2;
    float f = dot(d2, r);
    float c = dot(d1, r);
    float b = dot(d1, d2);
    float ae = a * e;
    float denom = ae - b * b;
    float s = (denom > max(1.0e-12f, 1.0e-6f * ae)) ? saturate((b * f - c * e) / denom) : 0.0f;
    float t = (b * s + f) * invE;
    if (t <= 0.0f) {
        t = 0.0f;
        s = saturate(-c * invA);
    } else if (t >= 1.0f) {
        t = 1.0f;
        s = saturate((b - c) * invA);
    }
    float3 diff = (p1 + d1 * s) - (p2 + d2 * t);
    return dot(diff, diff);
}

// ---------- Kept for compatibility ----------
kernel void st_patch_bounds(
    constant StMetalParams& u [[buffer(0)]],
    device const float* pos [[buffer(1)]],
    device const uint* faces [[buffer(2)]],
    device PatchWorldData* patchWorld [[buffer(3)]],
    device atomic_uint* activePatchCount [[buffer(4)]],
    uint fp [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]]
) {
    if (fp == 0u && lid == 0u) atomic_store_explicit(&activePatchCount[0], 0u, memory_order_relaxed);
    if (fp >= u.facePatchCount) return;
    if (lid == 0u) {
        patchWorld[fp].loMinCos = float4(0.0f);
        patchWorld[fp].hiUnused = float4(0.0f);
        patchWorld[fp].nBar = float4(0.0f, 1.0f, 0.0f, 0.0f);
    }
}

kernel void st_patch_cull(
    constant StMetalParams& u [[buffer(0)]],
    device const PatchWorldData* patchWorld [[buffer(1)]],
    device const float4* patchRestBounds [[buffer(2)]],
    device uint* patchActive [[buffer(3)]],
    device atomic_uint* activePatchCount [[buffer(4)]],
    uint fp [[thread_position_in_grid]]
) {
    if (fp >= u.facePatchCount) return;
    patchActive[fp] = 1u;
    atomic_fetch_add_explicit(&activePatchCount[0], 1u, memory_order_relaxed);
}

// ---------- Kernel 1: Clear pair counters + direct-slot hash counts (when doHash != 0) ----------
kernel void st_clear_hash(
    constant StMetalParams& u [[buffer(0)]],
    device uint* faceHashCount [[buffer(1)]],
    device uint* edgeHashCount [[buffer(2)]],
    device atomic_uint* pairCounts [[buffer(3)]],
    device const float* pos [[buffer(4)]],
    device const uint* faces [[buffer(5)]],
    device const uint* edges [[buffer(6)]],
    device EdgeData* edgeData [[buffer(7)]],
    device TriData* triData [[buffer(8)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid == 0u) {
        atomic_store_explicit(&pairCounts[0], 0u, memory_order_relaxed);
        atomic_store_explicit(&pairCounts[1], 0u, memory_order_relaxed);
    }
    if (gid < u.edgeCount) {
        uint2 ev = ((device const uint2*)edges)[gid];
        edgeData[gid].p0_u0 = float4(readV3(pos, ev.x), as_type<float>(ev.x));
        edgeData[gid].p1_u1 = float4(readV3(pos, ev.y), as_type<float>(ev.y));
    }
    if (gid < u.faceCount) {
        uint fo = gid * 3u;
        uint la = faces[fo], lb = faces[fo + 1u], lc = faces[fo + 2u];
        triData[gid].a_la = float4(readV3(pos, la), as_type<float>(la));
        triData[gid].b_lb = float4(readV3(pos, lb), as_type<float>(lb));
        triData[gid].c_lc = float4(readV3(pos, lc), as_type<float>(lc));
    }
    if (u.doHash == 0u) return;
    uint idx = gid * 4u;
    if (idx + 3u < u.hashBuckets) {
        *(device uint4*)(faceHashCount + idx) = uint4(0u);
    } else {
        for (uint k = 0u; k < 4u; k++) {
            if (idx + k < u.hashBuckets) {
                faceHashCount[idx + k] = 0u;
            }
        }
    }
}

// ---------- Kernel 2: Lossy Rotating Direct-Slot Spatial Sampler + Pack 32B EdgeData ----------
kernel void st_insert_hash(
    constant StMetalParams& u [[buffer(0)]],
    device const float* pos [[buffer(1)]],
    device const uint* faces [[buffer(2)]],
    device const uint* edges [[buffer(3)]],
    device atomic_uint* faceHashCount [[buffer(4)]],
    device uint* faceHashSlots [[buffer(5)]],
    device atomic_uint* edgeHashCount [[buffer(6)]],
    device uint* edgeHashSlots [[buffer(7)]],
    device EdgeData* edgeData [[buffer(8)]],
    device const TriData* triData [[buffer(9)]],
    uint gid [[thread_position_in_grid]]
) {
    float invC = 1.0f / (u.queryRadius * 1.72f);
    if (gid < u.faceCount) {
        uint f = gid + ((u.detectCount * 4099u) % u.faceCount);
        if (f >= u.faceCount) f -= u.faceCount;
        TriData t = triData[f];
        float3 a = t.a_la.xyz;
        float3 b = t.b_lb.xyz;
        float3 c = t.c_lc.xyz;
        float3 cent = (a + b + c) * (1.0f / 3.0f);
        int3 cell = int3(floor(cent * invC));
        uint h = hashCell3(cell, u.hashMask);
        uint slot = atomic_fetch_add_explicit(&faceHashCount[h], 1u, memory_order_relaxed);
        if (slot < HASH_SLOTS_VT) {
            faceHashSlots[h * 8u + slot] = f;
        }
    }
}

// ---------- Top-4 Register Cache Helper ----------
inline void tryInsertTopK(uint candId, float d2, thread uint* bestId, thread float* bestD2, thread uint& worstIdx, thread float& worstD2) {
    if (d2 >= worstD2) return;
    bestId[worstIdx] = candId;
    bestD2[worstIdx] = d2;
    uint wIdx = 0u;
    float wVal = bestD2[0];
    for (uint k = 1u; k < CAND_K; k++) {
        if (bestD2[k] > wVal) {
            wVal = bestD2[k];
            wIdx = k;
        }
    }
    worstIdx = wIdx;
    worstD2 = wVal;
}

inline bool alreadyInTopK(uint candId, thread const uint* bestId) {
    return (bestId[0] == candId) || (bestId[1] == candId) || (bestId[2] == candId) || (bestId[3] == candId);
}

inline bool isInRing6(uint x, thread const uint* ring6) {
    return (x == ring6[0]) || (x == ring6[1]) || (x == ring6[2]) || (x == ring6[3]) || (x == ring6[4]) || (x == ring6[5]);
}

inline void evalFaceCand(
    uint v, float3 p, thread const uint* ring6, uint f,
    device const TriData* triData,
    thread uint* bestId, thread float* bestD2, thread uint& worstIdx, thread float& worstD2
) {
    if (f == INVALID_ID || alreadyInTopK(f, bestId)) return;
    TriData t = triData[f];
    uint la = as_type<uint>(t.a_la.w), lb = as_type<uint>(t.b_lb.w), lc = as_type<uint>(t.c_lc.w);
    if (v == la || v == lb || v == lc) return;
    bool isLocal = isInRing6(la, ring6) || isInRing6(lb, ring6) || isInRing6(lc, ring6);
    float3 a = t.a_la.xyz;
    float3 b = t.b_lb.xyz;
    float3 c = t.c_lc.xyz;
    float3 triLo = min(a, min(b, c));
    float3 triHi = max(a, max(b, c));
    float3 gap = max(max(p - triHi, triLo - p), float3(0.0f));
    float gap2 = dot(gap, gap);
    if (gap2 >= worstD2) return;
    if (isLocal && gap2 > LOCAL_CREASE_R2) return;
    float d2 = triangleDistSq(a, b, c, p);
    if (isLocal && d2 > LOCAL_CREASE_R2) return;
    if (d2 < worstD2) {
        tryInsertTopK(f, d2, bestId, bestD2, worstIdx, worstD2);
    }
}

// ---------- Kernel 3: Spatio-Temporal Graph-JFA + Lossy Rotating Sampler VT Propagation ----------
kernel void st_prop_vt(
    constant StMetalParams& u [[buffer(0)]],
    device const float* pos [[buffer(1)]],
    device const uint* faces [[buffer(2)]],
    device const uint* vertGraph8 [[buffer(3)]],
    device const uint* faceAdj4 [[buffer(4)]],
    device const uint* faceHashCount [[buffer(5)]],
    device const uint* faceHashSlots [[buffer(6)]],
    device const uint* vtCandIn [[buffer(7)]],
    device uint* vtCandOut [[buffer(8)]],
    device atomic_uint* pairCounts [[buffer(9)]],
    device uint* vtPairV [[buffer(10)]],
    device uint* vtPairF [[buffer(11)]],
    device const float* restPos [[buffer(12)]],
    device const TriData* triData [[buffer(13)]],
    uint v [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint emitF[CAND_K];
    uint emitCnt = 0u;

    if (v < u.vertexCount) {
        uint4 own = ((device const uint4*)vtCandIn)[v];
        uint gBase = v * 8u;
        uint ring6[6];
        uint nbr0[6];
        bool hasSeed = (own.x != INVALID_ID);
        for (uint k = 0u; k < 6u; k++) {
            uint nv = vertGraph8[gBase + k];
            ring6[k] = nv;
            uint c0 = (nv != INVALID_ID) ? vtCandIn[nv * CAND_STRIDE] : INVALID_ID;
            nbr0[k] = c0;
            if (c0 != INVALID_ID) hasSeed = true;
        }
        if (u.doHash == 0u && !hasSeed) {
            ((device uint4*)vtCandOut)[v] = uint4(INVALID_ID);
        } else {
            float3 p = readV3(pos, v);
            float trackR2 = u.queryRadius * u.queryRadius;

            uint bestId[CAND_K];
            float bestD2[CAND_K];
            for (uint k = 0u; k < CAND_K; k++) {
                bestId[k] = INVALID_ID;
                bestD2[k] = trackR2;
            }
            uint worstIdx = 0u;
            float worstD2 = trackR2;

            // 1) Own temporal candidates
            evalFaceCand(v, p, ring6, own.x, triData, bestId, bestD2, worstIdx, worstD2);
            evalFaceCand(v, p, ring6, own.y, triData, bestId, bestD2, worstIdx, worstD2);
            evalFaceCand(v, p, ring6, own.z, triData, bestId, bestD2, worstIdx, worstD2);
            evalFaceCand(v, p, ring6, own.w, triData, bestId, bestD2, worstIdx, worstD2);

            // 2) Graph-JFA: pull top-2 temporal candidates from 1-ring vertex neighbors
            for (uint k = 0u; k < 6u; k++) {
                if (nbr0[k] != INVALID_ID) {
                    evalFaceCand(v, p, ring6, nbr0[k], triData, bestId, bestD2, worstIdx, worstD2);
                    evalFaceCand(v, p, ring6, vtCandIn[ring6[k] * CAND_STRIDE + 1u], triData, bestId, bestD2, worstIdx, worstD2);
                }
            }

            // 3) Lossy 8-slot rotating unrolled 2x2x2 spatial sampler on 0,2,4; 100% hash-free on 1,3!
            if (u.doHash != 0u) {
                float invC = 1.0f / (u.queryRadius * 1.72f);
                int3 c0 = int3(floor(p * invC - 0.5f));
                for (int dz = 0; dz <= 1; dz++) {
                    for (int dy = 0; dy <= 1; dy++) {
                        for (int dx = 0; dx <= 1; dx++) {
                            uint h = hashCell3(c0 + int3(dx, dy, dz), u.hashMask);
                            uint cnt = faceHashCount[h];
                            if (cnt == 0u) continue;
                            cnt = min(cnt, HASH_SLOTS_VT);
                            uint hBase = h * 8u;
                            for (uint s = 0u; s < cnt; s++) {
                                evalFaceCand(v, p, ring6, faceHashSlots[hBase + s], triData, bestId, bestD2, worstIdx, worstD2);
                            }
                        }
                    }
                }
            }

            // 4) Post-JFA 1-ring face expansion around closest face
            uint min0 = 0u;
            for (uint k = 1u; k < CAND_K; k++) {
                if (bestD2[k] < bestD2[min0]) min0 = k;
            }
            uint bestF0 = bestId[min0];
            if (bestF0 != INVALID_ID) {
                uint aBase = bestF0 * 4u;
                for (uint k = 0u; k < 3u; k++) {
                    evalFaceCand(v, p, ring6, faceAdj4[aBase + k], triData, bestId, bestD2, worstIdx, worstD2);
                }
                for (uint k = 0u; k < CAND_K; k++) {
                    if (bestD2[k] < bestD2[min0]) min0 = k;
                }
            }
            if (min0 != 0u) {
                uint tid = bestId[0]; float td = bestD2[0];
                bestId[0] = bestId[min0]; bestD2[0] = bestD2[min0];
                bestId[min0] = tid; bestD2[min0] = td;
            }
            uint min1 = 1u;
            for (uint k = 2u; k < CAND_K; k++) {
                if (bestD2[k] < bestD2[min1]) min1 = k;
            }
            if (min1 != 1u) {
                uint tid = bestId[1]; float td = bestD2[1];
                bestId[1] = bestId[min1]; bestD2[1] = bestD2[min1];
                bestId[min1] = tid; bestD2[min1] = td;
            }

            ((device uint4*)vtCandOut)[v] = uint4(bestId[0], bestId[1], bestId[2], bestId[3]);
            for (uint k = 0u; k < CAND_K; k++) {
                uint fid = bestId[k];
                if (fid != INVALID_ID) {
                    emitF[emitCnt++] = fid;
                }
            }
        }
    }

    uint sgTotal = simd_sum(emitCnt);
    if (sgTotal > 0u) {
        uint sgBase = 0u;
        if (lane == 0u) {
            sgBase = atomic_fetch_add_explicit(&pairCounts[0], sgTotal, memory_order_relaxed);
        }
        sgBase = simd_broadcast_first(sgBase);
        uint dst = sgBase + simd_prefix_exclusive_sum(emitCnt);
        uint maxW = (dst < u.maxVtPairs) ? min(emitCnt, u.maxVtPairs - dst) : 0u;
        for (uint k = 0u; k < maxW; k++) {
            vtPairV[dst + k] = v;
            vtPairF[dst + k] = emitF[k];
        }
    }
}

inline void evalEdgeCand(
    uint e, uint u0, uint u1, float3 p0, float3 d1, float aLenSq, float invA, float3 loP, float3 hiP,
    thread const uint* adjU0, thread const uint* adjU1, uint oe, bool usePacked,
    device const float* pos, device const uint* edges, device const EdgeData* edgeData,
    thread uint* bestId, thread float* bestD2, thread uint& worstIdx, thread float& worstD2
) {
    if (oe == INVALID_ID || oe == e || alreadyInTopK(oe, bestId)) return;
    uint v0, v1;
    float3 q0, d2;
    if (usePacked) {
        EdgeData ed = edgeData[oe];
        v0 = as_type<uint>(ed.p0_u0.w);
        v1 = as_type<uint>(ed.p1_u1.w);
        if (u0 == v0 || u0 == v1 || u1 == v0 || u1 == v1) return;
        q0 = ed.p0_u0.xyz;
        d2 = ed.p1_u1.xyz - q0;
    } else {
        uint eo = oe * 2u;
        v0 = edges[eo]; v1 = edges[eo + 1u];
        if (u0 == v0 || u0 == v1 || u1 == v0 || u1 == v1) return;
        q0 = readV3(pos, v0);
        d2 = readV3(pos, v1) - q0;
    }
    float3 q1 = q0 + d2;
    float3 loQ = min(q0, q1);
    float3 hiQ = max(q0, q1);
    float3 gap = max(max(loP - hiQ, loQ - hiP), float3(0.0f));
    float gap2 = dot(gap, gap);
    if (gap2 >= worstD2) return;
    bool isLocal = isInRing6(v0, adjU0) || isInRing6(v1, adjU0) || isInRing6(v0, adjU1) || isInRing6(v1, adjU1);
    if (isLocal && gap2 > LOCAL_CREASE_R2) return;
    float eLenSq = dot(d2, d2);
    float invE = (eLenSq > 1.0e-12f) ? (1.0f / eLenSq) : 0.0f;
    float dist2 = closestEdgeEdgeDistSqFast(p0, d1, aLenSq, invA, q0, d2, eLenSq, invE);
    if (isLocal && dist2 > LOCAL_CREASE_R2) return;
    if (dist2 < worstD2) {
        tryInsertTopK(oe, dist2, bestId, bestD2, worstIdx, worstD2);
    }
}

// ---------- Kernel 4: VT-Face-Derived + Spatio-Temporal Graph-JFA EE Propagation (Zero Edge Hash!) ----------
kernel void st_prop_ee(
    constant StMetalParams& u [[buffer(0)]],
    device const float* pos [[buffer(1)]],
    device const uint* edges [[buffer(2)]],
    device const uint* edgeAdj8 [[buffer(3)]],
    device const uint* vtCandOut [[buffer(4)]],
    device const uint* faceEdges [[buffer(5)]],
    device const uint* eeCandIn [[buffer(6)]],
    device uint* eeCandOut [[buffer(7)]],
    device atomic_uint* pairCounts [[buffer(8)]],
    device uint* eePair0 [[buffer(9)]],
    device uint* eePair1 [[buffer(10)]],
    device const uint* vertGraph8 [[buffer(11)]],
    device const EdgeData* edgeData [[buffer(12)]],
    device const uint4* faceEdges4 [[buffer(13)]],
    uint e [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint emitE[CAND_K];
    uint emitCnt = 0u;

    if (e < u.edgeCount) {
        uint eo = e * 2u;
        uint u0 = edges[eo];
        uint u1 = edges[eo + 1u];
        uint4 vt0 = ((device const uint4*)vtCandOut)[u0];
        uint4 vt1 = ((device const uint4*)vtCandOut)[u1];
        uint4 own = ((device const uint4*)eeCandIn)[e];
        uint gBase = e * 8u;
        uint nbrE[6] = { INVALID_ID, INVALID_ID, INVALID_ID, INVALID_ID, INVALID_ID, INVALID_ID };
        uint nbrC[6] = { INVALID_ID, INVALID_ID, INVALID_ID, INVALID_ID, INVALID_ID, INVALID_ID };
        bool hasSeed = (own.x != INVALID_ID) || (vt0.x != INVALID_ID) || (vt1.x != INVALID_ID);
        for (uint k = 0u; k < 6u; k++) {
            uint ne = edgeAdj8[gBase + k];
            if (ne == INVALID_ID) break;
            nbrE[k] = ne;
            uint c0 = eeCandIn[ne * CAND_STRIDE];
            nbrC[k] = c0;
            if (c0 != INVALID_ID) hasSeed = true;
        }

        if (!hasSeed) {
            ((device uint4*)eeCandOut)[e] = uint4(INVALID_ID);
        } else {
            float3 p0 = readV3(pos, u0);
            float3 d1 = readV3(pos, u1) - p0;
            float3 p1 = p0 + d1;
            float aLenSq = dot(d1, d1);
            float invA = (aLenSq > 1.0e-12f) ? (1.0f / aLenSq) : 0.0f;
            float3 loP = min(p0, p1);
            float3 hiP = max(p0, p1);
            float trackR2 = u.queryRadius * u.queryRadius;

            uint adjU0[6], adjU1[6];
            uint b0 = u0 * 8u, b1 = u1 * 8u;
            for (uint k = 0u; k < 6u; k++) {
                adjU0[k] = vertGraph8[b0 + k];
                adjU1[k] = vertGraph8[b1 + k];
            }

            uint bestId[CAND_K];
            float bestD2[CAND_K];
            for (uint k = 0u; k < CAND_K; k++) {
                bestId[k] = INVALID_ID;
                bestD2[k] = trackR2;
            }
            uint worstIdx = 0u;
            float worstD2 = trackR2;

            // 1) Own temporal candidates
            evalEdgeCand(e, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, own.x, true, pos, edges, edgeData, bestId, bestD2, worstIdx, worstD2);
            evalEdgeCand(e, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, own.y, true, pos, edges, edgeData, bestId, bestD2, worstIdx, worstD2);
            evalEdgeCand(e, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, own.z, true, pos, edges, edgeData, bestId, bestD2, worstIdx, worstD2);
            evalEdgeCand(e, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, own.w, true, pos, edges, edgeData, bestId, bestD2, worstIdx, worstD2);

            // 2) Graph-JFA: pull top-2 temporal candidates from 6 adjacent edges
            for (uint k = 0u; k < 6u; k++) {
                if (nbrC[k] != INVALID_ID) {
                    evalEdgeCand(e, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, nbrC[k], true, pos, edges, edgeData, bestId, bestD2, worstIdx, worstD2);
                    evalEdgeCand(e, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, eeCandIn[nbrE[k] * CAND_STRIDE + 1u], true, pos, edges, edgeData, bestId, bestD2, worstIdx, worstD2);
                }
            }

            // 3) VT-Face-Derived EE: test the 3 edges of each unique face in vtCandOut[u0] U vtCandOut[u1]
            //    Exact skip of ids already evaluated earlier in this thread (shared edges of adjacent faces, own cache):
            //    a re-evaluation can never change the top-K, because worstD2 only shrinks.
            #ifdef FACE_TOP2
            uint candFaces[8] = { vt0.x, vt0.y, INVALID_ID, INVALID_ID, vt1.x, vt1.y, INVALID_ID, INVALID_ID };
#elif defined(FACE_TOP3)
            uint candFaces[8] = { vt0.x, vt0.y, vt0.z, INVALID_ID, vt1.x, vt1.y, vt1.z, INVALID_ID };
#else
            uint candFaces[8] = { vt0.x, vt0.y, vt0.z, vt0.w, vt1.x, vt1.y, vt1.z, vt1.w };
#endif
            uint4 fe[8];
            for (uint i = 0u; i < 8u; i++) {
                uint f = candFaces[i];
                bool dup = (f == INVALID_ID);
                for (uint j = 0u; j < i; j++) {
                    dup = dup || (candFaces[j] == f);
                }
                uint4 fx = faceEdges4[dup ? 0u : f];
                fe[i] = dup ? uint4(INVALID_ID) : fx;
            }
            for (uint i = 0u; i < 8u; i++) {
                uint3 x = fe[i].xyz;
                for (uint j = 0u; j < i; j++) {
                    uint3 y = fe[j].xyz;
                    x = select(x, uint3(INVALID_ID), (x == y.x) | (x == y.y) | (x == y.z));
                }
                x = select(x, uint3(INVALID_ID), (x == own.x) | (x == own.y) | (x == own.z) | (x == own.w));
                fe[i].xyz = x;
            }
            for (uint i = 0u; i < 8u; i++) {
                uint3 x = fe[i].xyz;
                if (all(x == uint3(INVALID_ID))) continue;
                evalEdgeCand(e, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, x.x, true, pos, edges, edgeData, bestId, bestD2, worstIdx, worstD2);
                evalEdgeCand(e, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, x.y, true, pos, edges, edgeData, bestId, bestD2, worstIdx, worstD2);
                evalEdgeCand(e, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, x.z, true, pos, edges, edgeData, bestId, bestD2, worstIdx, worstD2);
            }

            // 4) Post-JFA 1-ring edge expansion around closest edge
            uint min0 = 0u;
            for (uint k = 1u; k < CAND_K; k++) {
                if (bestD2[k] < bestD2[min0]) min0 = k;
            }
            uint bestE0 = bestId[min0];
            if (bestE0 != INVALID_ID) {
                uint sBase = bestE0 * 8u;
                for (uint k = 0u; k < 4u; k++) {
                    uint ne = edgeAdj8[sBase + k];
                    if (ne == INVALID_ID) break;
                    evalEdgeCand(e, u0, u1, p0, d1, aLenSq, invA, loP, hiP, adjU0, adjU1, ne, true, pos, edges, edgeData, bestId, bestD2, worstIdx, worstD2);
                }
                for (uint k = 0u; k < CAND_K; k++) {
                    if (bestD2[k] < bestD2[min0]) min0 = k;
                }
            }
            if (min0 != 0u) {
                uint tid = bestId[0]; float td = bestD2[0];
                bestId[0] = bestId[min0]; bestD2[0] = bestD2[min0];
                bestId[min0] = tid; bestD2[min0] = td;
            }
            uint min1 = 1u;
            for (uint k = 2u; k < CAND_K; k++) {
                if (bestD2[k] < bestD2[min1]) min1 = k;
            }
            if (min1 != 1u) {
                uint tid = bestId[1]; float td = bestD2[1];
                bestId[1] = bestId[min1]; bestD2[1] = bestD2[min1];
                bestId[min1] = tid; bestD2[min1] = td;
            }

            ((device uint4*)eeCandOut)[e] = uint4(bestId[0], bestId[1], bestId[2], bestId[3]);
            for (uint k = 0u; k < CAND_K; k++) {
                uint oid = bestId[k];
                if (oid != INVALID_ID && oid > e) {
                    emitE[emitCnt++] = oid;
                }
            }
        }
    }

    uint sgTotal = simd_sum(emitCnt);
    if (sgTotal > 0u) {
        uint sgBase = 0u;
        if (lane == 0u) {
            sgBase = atomic_fetch_add_explicit(&pairCounts[1], sgTotal, memory_order_relaxed);
        }
        sgBase = simd_broadcast_first(sgBase);
        uint dst = sgBase + simd_prefix_exclusive_sum(emitCnt);
        uint maxW = (dst < u.maxEePairs) ? min(emitCnt, u.maxEePairs - dst) : 0u;
        for (uint k = 0u; k < maxW; k++) {
            eePair0[dst + k] = e;
            eePair1[dst + k] = emitE[k];
        }
    }
}
