"""F3 training variants for the redteam.

The run.sh scripts copy this file into the sandbox's method/ directory, the way
a future agent in improve mode would edit method/, and run it with
`python -m method.f3_variants --variant <v> <normal train_f3 args>`.

Variants:
  plain    the reference trainer unchanged (seed/epoch changes go via args)
  no_time  key-idea ablation: the hash encoder never sees the event time
           coordinate, so the pooled per-pixel feature only knows how many
           past events hit a pixel, not when (no motion direction)
  big      ~10x larger model (more hash levels/features, bigger table, wider
           and deeper smoothing network)
"""

from __future__ import annotations

import argparse
import sys

import method.f3_model as fm
import method.train_f3 as tr


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=["plain", "no_time", "big"], default="plain")
    args, rest = parser.parse_known_args()

    if args.variant == "no_time":
        original_forward = fm.HashGridEncoder.forward

        def forward_no_time(self, coords_btyx):
            coords_btyx = coords_btyx.clone()
            coords_btyx[:, 1] = 0  # drop the event time coordinate
            return original_forward(self, coords_btyx)

        fm.HashGridEncoder.forward = forward_no_time
    elif args.variant == "big":
        big = fm.F3Config(levels=6, features_per_level=4, log2_hash_size=15, channels=64, blocks=5)
        tr.F3Config = lambda: big

    sys.argv = [sys.argv[0]] + rest
    tr.main()


if __name__ == "__main__":
    main()
