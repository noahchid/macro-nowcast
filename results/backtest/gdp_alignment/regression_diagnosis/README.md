# Final integrated regression diagnosis

Saved-frame screen only; no refits or tuning. The input is the final integrated replay after fit-retry numerical repairs; the initial candidate remains archived separately. Both original and candidate headline values reproduce under the actual engine combination branches to floating-point precision.

On 128 prerelease dates since 2023, bridge and factor points are exactly unchanged. Kalman MAE rises from 1.110 to 1.559; its average weight falls from 52.6% to 39.9%. Headline MAE changes from 1.134 (old points/old weights) to 1.375 (new points/old weights), then 1.378 (new points/new weights). Thus the recent change mostly tracks the Kalman point revisions, rather than the small incremental effect of its updated weights. These are sequential counterfactual screens; interactions mean they are not causal attributions.

Since 2025 the same pattern holds: Kalman MAE 1.317 to 1.721, headline MAE 1.071 to 1.287 with old weights and 1.278 with new weights. Before 2023 (excluding COVID), changing weights helps the integrated ensemble enough to improve headline MAE 1.721 to 1.591.

The utility preserves existing missing-model semantics: missing Kalman invokes two-model combine; finite Kalman invokes the three-model branch with availability renormalization. This distinction is necessary to reproduce saved forecasts. Full paired values, signed biases, RMSE, model availability, weight averages and input hashes are retained in CSV/JSON. Reused development data does not support an untouched-holdout or promotion claim.
