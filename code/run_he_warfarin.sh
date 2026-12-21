#!/bin/bash
# Encrypted runs for the warfarin branch, sequential (4 cores).
#   z=0,  T=100 : matches the joint_clear plaintext arm
#   z=16, T=50  : matches the differentially private arm
set -u
cd "$(dirname "$0")/.."
R=results/he
mkdir -p $R
python3 -I code/he_warfarin.py enc results/warfarin_clean.npz $R/enc_seed0_z0.json  0 100 0  > $R/enc_seed0_z0.log  2>&1
python3 -I code/he_warfarin.py enc results/warfarin_clean.npz $R/enc_seed0_z16.json 0 50 16  > $R/enc_seed0_z16.log 2>&1
python3 -I code/he_warfarin.py enc results/warfarin_clean.npz $R/enc_seed2_z0.json  2 100 0  > $R/enc_seed2_z0.log  2>&1
echo done > $R/ALL_DONE
