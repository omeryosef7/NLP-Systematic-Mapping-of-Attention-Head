# Matrix A Cluster Validation: Average Ratio Comparison Across Different K Values

## Summary by K Value

| K Value | Overall Avg Ratio | Range | Best Method | Worst Method |
|---------|------------------|-------|-------------|--------------|
| k=50    | 53.97           | 25.03 - 69.06 | threshold__overlap_false__thr_0.35 (69.06) | threshold__overlap_true__thr_0.25 (25.03) |
| k=100   | 33.39           | 27.93 - 39.54 | threshold__overlap_false__thr_0.50 (39.54) | threshold__overlap_true__thr_0.25 (27.93) |
| k=200   | 26.60           | 19.64 - 40.94 | threshold__overlap_false__thr_0.50 (40.94) | threshold__overlap_false__thr_0.35 (19.64) |
| k=500   | 18.97           | 10.44 - 33.05 | threshold__overlap_true__thr_0.50 (33.05) | threshold__overlap_false__thr_0.35 (10.44) |
| k=1000  | 15.12           | 10.44 - 24.27 | threshold__overlap_true__thr_0.50 (24.27) | threshold__overlap_false__thr_0.35 (10.44) |

## Detailed Breakdown by Method

### threshold__overlap_false__thr_0.50
- k=50: 66.33x
- k=100: 39.54x
- k=200: 40.94x
- k=500: 17.45x
- k=1000: 13.73x
**Trend**: High performance at low k, significant decline at high k

### threshold__overlap_false__thr_0.35
- k=50: 69.06x
- k=100: 32.19x
- k=200: 19.64x
- k=500: 13.12x
- k=1000: 10.44x
**Trend**: Best at k=50, consistent decline as k increases

### threshold__overlap_true__thr_0.35
- k=50: 66.33x
- k=100: 32.72x
- k=200: 20.00x
- k=500: 12.73x
- k=1000: 12.35x
**Trend**: Strong performance at low k, steady decline

### threshold__overlap_true__thr_0.50
- k=50: 38.15x
- k=100: 30.34x
- k=200: 30.69x
- k=500: 33.05x
- k=1000: 24.27x
**Trend**: Most stable across k values, peak at k=500

### threshold__overlap_false__thr_0.25
- k=50: 67.00x
- k=100: 38.38x
- k=200: 24.82x
- k=500: 16.38x
- k=1000: 13.80x
**Trend**: Very high at k=50, consistent decline

### threshold__overlap_true__thr_0.25
- k=50: 25.03x
- k=100: 27.93x
- k=200: 24.34x
- k=500: 22.00x
- k=1000: 15.24x
**Trend**: Most consistent performer, gradual decline

## Key Insights

1. **Overall Trend**: Strong inverse relationship between k values and average ratios
   - k=50: 53.97x average
   - k=1000: 15.12x average
   - ~72% decrease from k=50 to k=1000

2. **Method Performance**:
   - **Best performers at low k**: overlap_false methods (especially thr_0.35 and thr_0.50)
   - **Most stable**: threshold__overlap_true__thr_0.50 and threshold__overlap_true__thr_0.25
   - **Highest variability**: overlap_false methods show dramatic performance drops

3. **Optimal K Range**: k=50-100 shows highest ratios but with high variability
   - k=50 achieves highest absolute ratios but with extreme method differences
   - k=100-200 provides good balance of performance and stability
   - k=500+ shows more consistent but lower ratios

4. **Stability Analysis**:
   - overlap_true methods show more consistent performance across k values
   - overlap_false methods are more sensitive to k parameter changes
   - Lower thresholds (0.25) tend to be more stable but with lower peak performance

5. **Range Analysis**: Method differentiation decreases as k increases
   - k=50: Range of 44.03 (69.06 - 25.03)
   - k=1000: Range of 13.83 (24.27 - 10.44)
   - Better method selection becomes less critical at higher k values

## Recommendation

Based on this analysis:
- **For highest ratios**: Use k=50-100 with overlap_false methods (thr_0.35 or thr_0.50)
- **For stability**: Use k=100-200 with overlap_true methods (especially thr_0.25 or thr_0.50)
- **For computational efficiency**: k=500+ provides reasonable ratios with less method sensitivity

The choice depends on whether maximizing cluster validation ratios or ensuring consistent performance across different parameter settings is prioritized.