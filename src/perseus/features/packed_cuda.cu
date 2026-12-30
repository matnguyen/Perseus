#include <cuda_runtime.h>
#include <cstdint>
using I = std::int64_t;
using Byte = std::uint8_t;
using Rank = std::int8_t;

// One thread owns a complete candidate-bin row. Only its first bin writes labels.
__device__ inline void compute_row(
    I row, I m, const I* ptr, const I* seq, const I* sb, const I* bp,
    const I* obs, const float* weights, const I* candidates, const I* leaves,
    const I* truth, const I* taxids, const I* ancestors, const Rank* rank,
    float* out, Byte* labels) {
    constexpr int R = 7;
    I c = 0, hi = m;
    while (hi - c > 1) {
        I mid = c + (hi - c) / 2;
        if (ptr[mid] <= row) c = mid;
        else hi = mid;
    }
    I s = seq[c], b = sb[s] + (row - ptr[c]);
    const I* pred = ancestors + candidates[c] * R;
    float total = 0, leaf = 0, inside[R] = {}, support[R] = {};
    for (I j = bp[b]; j < bp[b+1]; ++j) {
        I t = obs[j];
        float w = weights[j];
        total += w;
        if (taxids[t] == leaves[c]) leaf += w;
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            if (pred[r] == -1 || ancestors[t*R+r] != pred[r]) continue;
            support[r] += w;
            if (taxids[t] == pred[r] || rank[t] == r) inside[r] += w;
        }
    }
    float* y = out + row * (1 + 3*R);
    y[0] = leaf / total;
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        y[1+3*r] = inside[r] / total;
        y[2+3*r] = (total - support[r]) / total;
        y[3+3*r] = (support[r] - inside[r]) / total;
        if (row == ptr[c])
            labels[c*R+r] = pred[r] != -1 && pred[r] == truth[s*R+r];
    }
}

__global__ void perseus_packed_rows(
    I rows, I m, const I* ptr, const I* seq, const I* sb, const I* bp,
    const I* obs, const float* weights, const I* candidates, const I* leaves,
    const I* truth, const I* taxids, const I* ancestors, const Rank* rank,
    float* out, Byte* labels) {
    I row = I(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row < rows)
        compute_row(row, m, ptr, seq, sb, bp, obs, weights, candidates, leaves,
                    truth, taxids, ancestors, rank, out, labels);
}

extern "C" int perseus_packed_cuda(
    I rows, I m, cudaStream_t stream, const I* ptr, const I* seq,
    const I* sb, const I* bp, const I* obs, const float* weights,
    const I* candidates, const I* leaves, const I* truth, const I* taxids,
    const I* ancestors, const Rank* rank, float* out, Byte* labels) {
    perseus_packed_rows<<<(rows+127)/128, 128, 0, stream>>>(
        rows, m, ptr, seq, sb, bp, obs, weights, candidates, leaves,
        truth, taxids, ancestors, rank, out, labels);
    return int(cudaGetLastError());
}
