#!/bin/sh
export RAYON_NUM_THREADS="${OMP_NUM_THREADS:-4}"
skydiff-alerts measure "$1.json" "$1.pack" --images images
status=$?
rm -rf images
exit $status
