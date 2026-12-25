Repeatability check for the cost ratio of Table 4 / Section 5.4.

Both sides of the ratio were re-measured three times on a SECOND machine of the same shape as
the one the paper's timings come from (4-core Intel Xeon, 2.10 GHz vs 2.30 GHz, 15 GB, 4
threads), same OpenFHE build (1.6.1), same ring 2^15, same 7 levels, same P = 21 key shares,
same packed joint decryption. The encrypted runs are 3 steps rather than 100 because the
per-step phase costs are what the whole-run figure is extrapolated from; the plaintext script
already averages 200 reps per site internally and was run whole.

  e2e_P21_s3_packed_rep{1,2,3}.json  threshold-CKKS protocol, 3 steps, two heads
  secagg_cost_rep{1,2,3}.json        secure aggregation + DDP reference design

Commands:
  python3 -I code/he_threshold_e2e.py results/warfarin_clean.npz <out> 21 3 0 0 1 7
  python3 -I code/exp_secagg_cost_warf.py results/warfarin_clean.npz <out>
