#!/usr/bin/env bash
# A89 disk keeper (rn05): removes the rendered frames of an evaluation population once its DINOv2-S features exist
# (17-69 GB each; produced by cwm_stepA/stepC; only features are used afterwards), and prints free space. Exits when told (touch $B/tmp/stop_disk).
B=/var/tmp/cfrisk/cwm; while [ ! -f $B/tmp/stop_disk ]; do
  for p in $B/outputs/data/*/population; do [ -f $p/frames.npy ] && [ -f $p/features/dinov2s_cls.pt ] && [ -f $p/results.json ] && rm $p/frames.npy && echo "$(date +%T) removed frames of $p"; done
  f=$(df --output=avail -BG /var/tmp | tail -1 | tr -dc 0-9); [ "$f" -lt 60 ] && echo "$(date +%T) LOW DISK ${f}G"; sleep 20; done
