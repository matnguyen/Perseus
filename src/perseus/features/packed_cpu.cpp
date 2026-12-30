#include <cstdint>

using I = std::int64_t;


// ============================================================
// Packed Perseus feature extraction
// ============================================================

extern "C" void perseus_packed_cpu(
    I n,
    I R,

    const I* sb,
    const I* sc,
    const I* bp,

    const I* obs,
    const float* weights,

    const I* candidates,
    const I* leaves,
    const I* truth,

    const I* taxids,
    const I* ancestors,
    const std::int8_t* rank,

    float* out,
    I* ptr,
    std::uint8_t* labels
) {

    I row = 0;

    ptr[0] = 0;

    // ========================================================
    // Iterate over sequences.
    // ========================================================

    for (I s = 0; s < n; ++s) {

        // ====================================================
        // Iterate over candidates for this sequence.
        // ====================================================

        for (
            I c = sc[s];
            c < sc[s + 1];
            ++c
        ) {

            // Canonical ancestor array of this candidate.

            const I* pred = (
                ancestors
                + candidates[c] * R
            );

            // ------------------------------------------------
            // Construct training labels.
            // ------------------------------------------------

            for (I r = 0; r < R; ++r) {

                labels[c * R + r] = (
                    pred[r] != -1
                    &&
                    pred[r] == truth[s * R + r]
                );
            }

            // ================================================
            // Iterate over spatial bins.
            // ================================================

            for (
                I b = sb[s];
                b < sb[s + 1];
                ++b, ++row
            ) {

                float* y = (
                    out
                    + row * (1 + 3 * R)
                );

                float total = 0.0f;

                // ============================================
                // Iterate only over nonzero observations.
                // ============================================

                for (
                    I j = bp[b];
                    j < bp[b + 1];
                    ++j
                ) {

                    const I t = obs[j];

                    const float w = weights[j];

                    total += w;

                    // ----------------------------------------
                    // Leaf evidence.
                    // ----------------------------------------

                    if (taxids[t] == leaves[c]) {

                        y[0] += w;
                    }

                    // ----------------------------------------
                    // Lineage-aware evidence.
                    // ----------------------------------------

                    for (I r = 0; r < R; ++r) {

                        if (
                            pred[r] == -1
                            ||
                            ancestors[t * R + r] != pred[r]
                        ) {

                            continue;
                        }

                        // Temporarily store total support
                        // in the out-of-lineage channel.

                        y[2 + 3 * r] += w;

                        // In-lineage contribution.

                        if (
                            taxids[t] == pred[r]
                            ||
                            rank[t] == r
                        ) {

                            y[1 + 3 * r] += w;
                        }
                    }
                }

                // ============================================
                // Normalize leaf evidence.
                // ============================================

                y[0] /= total;

                // ============================================
                // Normalize canonical rank features.
                // ============================================

                for (I r = 0; r < R; ++r) {

                    const float inside = (
                        y[1 + 3 * r]
                    );

                    const float support = (
                        y[2 + 3 * r]
                    );

                    // In lineage.

                    y[1 + 3 * r] = (
                        inside / total
                    );

                    // Out of lineage.

                    y[2 + 3 * r] = (
                        (total - support) / total
                    );

                    // Descendant.

                    y[3 + 3 * r] = (
                        (support - inside) / total
                    );
                }
            }

            // ------------------------------------------------
            // Record output boundary for this candidate.
            // ------------------------------------------------

            ptr[c + 1] = row;
        }
    }
}