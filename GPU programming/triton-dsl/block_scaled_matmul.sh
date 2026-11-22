#!/bin/bash
# FP4
python block_scaled_matmul.py --format nvfp4
python block_scaled_matmul.py --format mxfp4 --K_range 512 8192 --bench

# FP8
python block_scaled_matmul.py --format mxfp8 --K_range 8192 16384 --K_step 2048 --bench

# FP4 with Cluster Launch Control
python block_scaled_matmul.py --format nvfp4 --clc
