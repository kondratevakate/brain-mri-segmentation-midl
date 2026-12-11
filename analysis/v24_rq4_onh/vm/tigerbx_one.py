"""Run tigerbx `seg` (outputs _tbx brain, _tseg labels) on one T1w on CPU. usage: python -I tigerbx_one.py <in.nii.gz> <outdir>"""
import sys

import tigerbx

src, out = sys.argv[1], sys.argv[2]
tigerbx.seg(src, out, gpu=False)
