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

struct EdgeData {
    float4 p0_u0; // xyz = p0, w = as_float(u0)
    float4 d_u1;  // xyz = p1 - p0, w = as_float(u1)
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

// ---------- Kernel 1: Clear pair counters + direct-slot hash counts (when doHash != 0) + pack float4 positions ----------
kernel void st_clear_hash(
    constant StMetalParams& u [[buffer(0)]],
    device uint* faceHashCount [[buffer(1)]],
    device uint* edgeHashCount [[buffer(2)]],
    device atomic_uint* pairCounts [[buffer(3)]],
    device const float* pos [[buffer(4)]],
    device float4* pos4 [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid == 0u) {
        atomic_store_explicit(&pairCounts[0], 0u, memory_order_relaxed);
        atomic_store_explicit(&pairCounts[1], 0u, memory_order_relaxed);
    }
    if (gid < u.vertexCount) {
        pos4[gid] = float4(readV3(pos, gid), 0.0f);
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

// ---------- Kernel 2: Lossy Rotating Direct-Slot Spatial Sampler ----------
kernel void st_insert_hash(
    constant StMetalParams& u [[buffer(0)]],
    device atomic_uint* faceHashCount [[buffer(4)]],
    device uint* faceHashSlots [[buffer(5)]],
    device const float4* pos4 [[buffer(9)]],
    device const uint4* faces4 [[buffer(10)]],
    uint gid [[thread_position_in_grid]]
) {
    float invC = 1.0f / (u.queryRadius * 1.72f);
    if (gid < u.faceCount) {
        uint f = gid + ((u.detectCount * 4099u) % u.faceCount);
        if (f >= u.faceCount) f -= u.faceCount;
        uint4 fv = faces4[f];
        float3 a = pos4[fv.x].xyz;
        float3 b = pos4[fv.y].xyz;
        float3 c = pos4[fv.z].xyz;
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

// Evaluates one face candidate whose topology and positions were already loaded.
// Same predicate sequence as the original per-candidate evaluation.
inline void evalFaceLoaded(
    uint v, float3 p, thread const uint* ring6, uint f, uint4 fv, float3 a, float3 b, float3 c,
    thread uint* bestId, thread float* bestD2, thread uint& worstIdx, thread float& worstD2
) {
    if (f == INVALID_ID || alreadyInTopK(f, bestId)) return;
    uint la = fv.x, lb = fv.y, lc = fv.z;
    if (v == la || v == lb || v == lc) return;
    bool isLocal = isInRing6(la, ring6) || isInRing6(lb, ring6) || isInRing6(lc, ring6);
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

// Batched evaluation: issue all topology loads, then all position loads, then evaluate in order.
// Converts N serial load chains into 2 overlapped rounds; results identical to sequential evaluation.
template <uint N>
inline void evalFaceBatch(
    uint v, float3 p, thread const uint* ring6, thread const uint* cand,
    device const float4* pos4, device const uint4* faces4,
    thread uint* bestId, thread float* bestD2, thread uint& worstIdx, thread float& worstD2
) {
    for (uint i = 0u; i < N; i++) {
        uint f = cand[i];
        if (f == INVALID_ID || alreadyInTopK(f, bestId)) continue;
        uint4 fv = faces4[f];
        if (v == fv.x || v == fv.y || v == fv.z) continue;
        evalFaceLoaded(v, p, ring6, f, fv, pos4[fv.x].xyz, pos4[fv.y].xyz, pos4[fv.z].xyz, bestId, bestD2, worstIdx, worstD2);
    }
}

// ---------- Kernel 3: Spatio-Temporal Graph-JFA + Lossy Rotating Sampler VT Propagation ----------
kernel void st_prop_vt(
    constant StMetalParams& u [[buffer(0)]],
    device const uint* vertGraph8 [[buffer(3)]],
    device const uint* faceAdj4 [[buffer(4)]],
    device const uint* faceHashCount [[buffer(5)]],
    device const uint* faceHashSlots [[buffer(6)]],
    device const uint* vtCandIn [[buffer(7)]],
    device uint* vtCandOut [[buffer(8)]],
    device atomic_uint* pairCounts [[buffer(9)]],
    device uint* vtPairV [[buffer(10)]],
    device uint* vtPairF [[buffer(11)]],
    device const float4* pos4 [[buffer(13)]],
    device const uint4* faces4 [[buffer(14)]],
    uint v [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint emitF[CAND_K];
    uint emitCnt = 0u;

    if (v < u.vertexCount) {
        uint4 own = ((device const uint4*)vtCandIn)[v];
        uint4 g0 = ((device const uint4*)vertGraph8)[v * 2u];
        uint4 g1 = ((device const uint4*)vertGraph8)[v * 2u + 1u];
        uint ring6[6] = { g0.x, g0.y, g0.z, g0.w, g1.x, g1.y };
        uint2 nbr[6];
        bool hasSeed = (own.x != INVALID_ID);
        for (uint k = 0u; k < 6u; k++) {
            uint nv = ring6[k];
            nbr[k] = (nv != INVALID_ID) ? ((device const uint2*)vtCandIn)[nv * 2u] : uint2(INVALID_ID);
        }
        for (uint k = 0u; k < 6u; k++) {
            if (nbr[k].x != INVALID_ID) hasSeed = true;
        }
        if (u.doHash == 0u && !hasSeed) {
            ((device uint4*)vtCandOut)[v] = uint4(INVALID_ID);
        } else {
            float3 p = pos4[v].xyz;
            float trackR2 = u.queryRadius * u.queryRadius;

            uint bestId[CAND_K];
            float bestD2[CAND_K];
            for (uint k = 0u; k < CAND_K; k++) {
                bestId[k] = INVALID_ID;
                bestD2[k] = trackR2;
            }
            uint worstIdx = 0u;
            float worstD2 = trackR2;

            // 1) Own temporal candidates + 2) Graph-JFA top-2 of 1-ring neighbours (same order as before)
            uint cand[16];
            cand[0] = own.x; cand[1] = own.y; cand[2] = own.z; cand[3] = own.w;
            for (uint k = 0u; k < 6u; k++) {
                bool ok = (nbr[k].x != INVALID_ID);
                cand[4u + 2u * k] = ok ? nbr[k].x : INVALID_ID;
                cand[5u + 2u * k] = ok ? nbr[k].y : INVALID_ID;
            }
            evalFaceBatch<8>(v, p, ring6, cand, pos4, faces4, bestId, bestD2, worstIdx, worstD2);
            evalFaceBatch<8>(v, p, ring6, cand + 8, pos4, faces4, bestId, bestD2, worstIdx, worstD2);

            // 3) Lossy 8-slot 2x2x2 spatial sampler (hash steps only)
            if (u.doHash != 0u) {
                float invC = 1.0f / (u.queryRadius * 1.72f);
                int3 c0 = int3(floor(p * invC - 0.5f));
                uint hh[8], cnt[8];
                for (uint c = 0u; c < 8u; c++) {
                    int3 d = int3(int(c & 1u), int((c >> 1u) & 1u), int(c >> 2u));
                    hh[c] = hashCell3(c0 + d, u.hashMask);
                    cnt[c] = faceHashCount[hh[c]];
                }
                for (uint c = 0u; c < 8u; c++) {
                    uint n = min(cnt[c], HASH_SLOTS_VT);
                    if (n == 0u) continue;
                    device const uint4* sl = (device const uint4*)(faceHashSlots + hh[c] * 8u);
                    uint4 s0 = sl[0];
                    uint4 s1 = sl[1];
                    uint hc[8] = { s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w };
                    for (uint s = 0u; s < 8u; s++) {
                        if (s >= n) hc[s] = INVALID_ID;
                    }
                    evalFaceBatch<8>(v, p, ring6, hc, pos4, faces4, bestId, bestD2, worstIdx, worstD2);
                }
            }

            // 4) Post-JFA 1-ring face expansion around closest face
            uint min0 = 0u;
            for (uint k = 1u; k < CAND_K; k++) {
                if (bestD2[k] < bestD2[min0]) min0 = k;
            }
            uint bestF0 = bestId[min0];
            if (bestF0 != INVALID_ID) {
                uint4 fa = ((device const uint4*)faceAdj4)[bestF0];
                uint ex[4] = { fa.x, fa.y, fa.z, INVALID_ID };
                evalFaceBatch<4>(v, p, ring6, ex, pos4, faces4, bestId, bestD2, worstIdx, worstD2);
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

struct EdgeQuery {
    uint e, u0, u1;
    float3 p0, d1, loP, hiP;
    float aLenSq, invA;
};

inline void evalEdgeLoaded(
    thread const EdgeQuery& q, thread const uint* adjU0, thread const uint* adjU1,
    uint oe, uint2 ov, float3 q0, float3 q1In,
    thread uint* bestId, thread float* bestD2, thread uint& worstIdx, thread float& worstD2
) {
    if (oe == INVALID_ID || oe == q.e || alreadyInTopK(oe, bestId)) return;
    uint v0 = ov.x, v1 = ov.y;
    if (q.u0 == v0 || q.u0 == v1 || q.u1 == v0 || q.u1 == v1) return;
    float3 d2 = q1In - q0;
    float3 q1 = q0 + d2;
    float3 loQ = min(q0, q1);
    float3 hiQ = max(q0, q1);
    float3 gap = max(max(q.loP - hiQ, loQ - q.hiP), float3(0.0f));
    float gap2 = dot(gap, gap);
    if (gap2 >= worstD2) return;
    bool isLocal = isInRing6(v0, adjU0) || isInRing6(v1, adjU0) || isInRing6(v0, adjU1) || isInRing6(v1, adjU1);
    if (isLocal && gap2 > LOCAL_CREASE_R2) return;
    float eLenSq = dot(d2, d2);
    float invE = (eLenSq > 1.0e-12f) ? (1.0f / eLenSq) : 0.0f;
    float dist2 = closestEdgeEdgeDistSqFast(q.p0, q.d1, q.aLenSq, q.invA, q0, d2, eLenSq, invE);
    if (isLocal && dist2 > LOCAL_CREASE_R2) return;
    if (dist2 < worstD2) {
        tryInsertTopK(oe, dist2, bestId, bestD2, worstIdx, worstD2);
    }
}

template <uint N>
inline void evalEdgeBatch(
    thread const EdgeQuery& q, thread const uint* adjU0, thread const uint* adjU1, thread const uint* cand,
    device const float4* pos4, device const uint2* edges2,
    thread uint* bestId, thread float* bestD2, thread uint& worstIdx, thread float& worstD2
) {
    for (uint i = 0u; i < N; i++) {
        uint c = cand[i];
        if (c == INVALID_ID || c == q.e || alreadyInTopK(c, bestId)) continue;
        uint2 ov = edges2[c];
        if (q.u0 == ov.x || q.u0 == ov.y || q.u1 == ov.x || q.u1 == ov.y) continue;
        evalEdgeLoaded(q, adjU0, adjU1, c, ov, pos4[ov.x].xyz, pos4[ov.y].xyz, bestId, bestD2, worstIdx, worstD2);
    }
}

// ---------- Kernel 4: VT-Face-Derived + Spatio-Temporal Graph-JFA EE Propagation (Zero Edge Hash!) ----------
kernel void st_prop_ee(
    constant StMetalParams& u [[buffer(0)]],
    device const uint* edges [[buffer(2)]],
    device const uint* edgeAdj8 [[buffer(3)]],
    device const uint* vtCandOut [[buffer(4)]],
    device const uint* eeCandIn [[buffer(6)]],
    device uint* eeCandOut [[buffer(7)]],
    device atomic_uint* pairCounts [[buffer(8)]],
    device uint* eePair0 [[buffer(9)]],
    device uint* eePair1 [[buffer(10)]],
    device const uint* vertGraph8 [[buffer(11)]],
    device const float4* pos4 [[buffer(13)]],
    device const uint4* faceEdges4 [[buffer(14)]],
    uint e [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint emitE[CAND_K];
    uint emitCnt = 0u;
    device const uint2* edges2 = (device const uint2*)edges;

    if (e < u.edgeCount) {
        uint2 ev = edges2[e];
        uint u0 = ev.x;
        uint u1 = ev.y;
        uint4 vt0 = ((device const uint4*)vtCandOut)[u0];
        uint4 vt1 = ((device const uint4*)vtCandOut)[u1];
        uint4 own = ((device const uint4*)eeCandIn)[e];
        uint4 a0 = ((device const uint4*)edgeAdj8)[e * 2u];
        uint4 a1 = ((device const uint4*)edgeAdj8)[e * 2u + 1u];
        uint adjE[6] = { a0.x, a0.y, a0.z, a0.w, a1.x, a1.y };
        // Original stops at the first INVALID adjacency entry.
        bool stop = false;
        uint nbrE[6];
        for (uint k = 0u; k < 6u; k++) {
            if (adjE[k] == INVALID_ID) stop = true;
            nbrE[k] = stop ? INVALID_ID : adjE[k];
        }
        uint2 nbrC[6];
        for (uint k = 0u; k < 6u; k++) {
            nbrC[k] = (nbrE[k] != INVALID_ID) ? ((device const uint2*)eeCandIn)[nbrE[k] * 2u] : uint2(INVALID_ID);
        }
        bool hasSeed = (own.x != INVALID_ID) || (vt0.x != INVALID_ID) || (vt1.x != INVALID_ID);
        for (uint k = 0u; k < 6u; k++) {
            if (nbrC[k].x != INVALID_ID) hasSeed = true;
        }

        if (!hasSeed) {
            ((device uint4*)eeCandOut)[e] = uint4(INVALID_ID);
        } else {
            EdgeQuery q;
            q.e = e; q.u0 = u0; q.u1 = u1;
            q.p0 = pos4[u0].xyz;
            q.d1 = pos4[u1].xyz - q.p0;
            float3 p1 = q.p0 + q.d1;
            q.aLenSq = dot(q.d1, q.d1);
            q.invA = (q.aLenSq > 1.0e-12f) ? (1.0f / q.aLenSq) : 0.0f;
            q.loP = min(q.p0, p1);
            q.hiP = max(q.p0, p1);
            float trackR2 = u.queryRadius * u.queryRadius;

            uint4 b00 = ((device const uint4*)vertGraph8)[u0 * 2u];
            uint4 b01 = ((device const uint4*)vertGraph8)[u0 * 2u + 1u];
            uint4 b10 = ((device const uint4*)vertGraph8)[u1 * 2u];
            uint4 b11 = ((device const uint4*)vertGraph8)[u1 * 2u + 1u];
            uint adjU0[6] = { b00.x, b00.y, b00.z, b00.w, b01.x, b01.y };
            uint adjU1[6] = { b10.x, b10.y, b10.z, b10.w, b11.x, b11.y };

            uint bestId[CAND_K];
            float bestD2[CAND_K];
            for (uint k = 0u; k < CAND_K; k++) {
                bestId[k] = INVALID_ID;
                bestD2[k] = trackR2;
            }
            uint worstIdx = 0u;
            float worstD2 = trackR2;

            // 1) Own temporal candidates + 2) Graph-JFA top-2 of adjacent edges (same order as before)
            uint cand[16];
            cand[0] = own.x; cand[1] = own.y; cand[2] = own.z; cand[3] = own.w;
            for (uint k = 0u; k < 6u; k++) {
                bool ok = (nbrC[k].x != INVALID_ID);
                cand[4u + 2u * k] = ok ? nbrC[k].x : INVALID_ID;
                cand[5u + 2u * k] = ok ? nbrC[k].y : INVALID_ID;
            }
            evalEdgeBatch<8>(q, adjU0, adjU1, cand, pos4, edges2, bestId, bestD2, worstIdx, worstD2);
            evalEdgeBatch<8>(q, adjU0, adjU1, cand + 8, pos4, edges2, bestId, bestD2, worstIdx, worstD2);

            // 3) VT-Face-Derived EE: the 3 edges of each unique face in vtCandOut[u0] U vtCandOut[u1]
            uint candFaces[8] = { vt0.x, vt0.y, vt0.z, vt0.w, vt1.x, vt1.y, vt1.z, vt1.w };
            for (uint i = 1u; i < 8u; i++) {
                for (uint j = 0u; j < i; j++) {
                    if (candFaces[j] == candFaces[i]) { candFaces[i] = INVALID_ID; break; }
                }
            }
            uint4 fe[8];
            for (uint i = 0u; i < 8u; i++) {
                uint f = candFaces[i];
                fe[i] = (f != INVALID_ID) ? faceEdges4[f] : uint4(INVALID_ID);
            }
            for (uint h = 0u; h < 2u; h++) {
                uint fc[12];
                for (uint i = 0u; i < 4u; i++) {
                    uint4 x = fe[h * 4u + i];
                    fc[i * 3u + 0u] = x.x; fc[i * 3u + 1u] = x.y; fc[i * 3u + 2u] = x.z;
                }
                evalEdgeBatch<12>(q, adjU0, adjU1, fc, pos4, edges2, bestId, bestD2, worstIdx, worstD2);
            }

            // 4) Post-JFA 1-ring edge expansion around closest edge
            uint min0 = 0u;
            for (uint k = 1u; k < CAND_K; k++) {
                if (bestD2[k] < bestD2[min0]) min0 = k;
            }
            uint bestE0 = bestId[min0];
            if (bestE0 != INVALID_ID) {
                uint4 s = ((device const uint4*)edgeAdj8)[bestE0 * 2u];
                uint ex[4] = { s.x, s.y, s.z, s.w };
                bool st = false;
                for (uint k = 0u; k < 4u; k++) {
                    if (ex[k] == INVALID_ID) st = true;
                    if (st) ex[k] = INVALID_ID;
                }
                evalEdgeBatch<4>(q, adjU0, adjU1, ex, pos4, edges2, bestId, bestD2, worstIdx, worstD2);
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
