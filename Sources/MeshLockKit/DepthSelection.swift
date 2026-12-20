/// Exact order statistics for finite LiDAR samples and their back-projections.
/// Indices are supplied by the caller because the detector and foreground
/// segmenter use different percentile conventions.
enum DepthSelection {
    /// Partition around the requested rank, leaving smaller ranks in its
    /// prefix. Ties advance both boundaries, even on a flat depth map.
    static func sample(_ values: inout [Float], at k: Int, prefix: Int? = nil) -> Float {
        let n = prefix ?? values.count
        precondition(0 <= k && k < n && n <= values.count)
        var lo = 0, hi = n - 1
        // Bound repeated scans on adversarial inputs. A fallback only
        // needs to sort the remaining subrange.
        var budget = n * 6
        while lo < hi {
            let span = hi - lo + 1
            if span > budget {
                values[lo...hi].sort()
                break
            }
            budget -= span
            let pivot = values[k]
            var i = lo, j = hi
            while i <= j {
                while values[i] < pivot { i += 1 }
                while values[j] > pivot { j -= 1 }
                if i <= j {
                    values.swapAt(i, j)
                    i += 1
                    j -= 1
                }
            }
            if k <= j { hi = j }
            else if k >= i { lo = i }
            else { break }
        }
        return values[k]
    }

    static func span(_ values: inout [Float], low: Int, high: Int) -> Float {
        precondition(low < high)
        let upper = sample(&values, at: high)
        return upper - sample(&values, at: low, prefix: high)
    }
}
