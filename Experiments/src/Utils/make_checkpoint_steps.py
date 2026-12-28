""" Here, we write a txt file which specifies which training steps we take full checkpoints
at, in order to try to capture the emergence of consistency before minimum test loss
We first checkpoint at step 0 and then for k in {1,2,3, ... max steps}, we take checkpoints at
optimizer steps 10^(k/20)

We save every step from 1 to 11, then 13, 14, 16, 18, 20, 22, 25, 28, ... and then
each later point about 12% after the previous one 

We then pass this text file to run_Unet.py using the --save-steps-file for each run, 
meaning every training run shares the same K checkpoints and are thus comparable.

"""
### usual import statements
import argparse
import os
import numpy as np

def make_steps(max_steps, per_decade):
    k_max = int(np.ceil(per_decade * np.log10(max_steps)))
    steps = np.round(10 ** (np.arange(k_max + 1) / per_decade)).astype(int)
    steps = np.unique(np.concatenate([[0], steps]))
    return steps[steps <= max_steps]

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    ### ensures you specify what the largest number of steps to train for is
    parser.add_argument("--max-steps", type=int, default=200000,
                        help="last step to cover; use the longest run's total steps (default 200000)")
    ### ensures you specify how many steps per factor of 10
    parser.add_argument("--per-decade", type=int, default=20,
                        help="checkpoints per factor of 10 in steps (default 20)")
    ### where are you going to record which steps you checkpoint at
    parser.add_argument("--out", required=True, help="text file to write")
    parser.add_argument("--overwrite", action="store_true",
                        help="allow replacing an existing file")
    args = parser.parse_args()
    
    out = os.path.expanduser(args.out)
    ### prevent unintentional overwriting of a file
    if os.path.exists(out) and not args.overwrite:
        raise SystemExit(f"Refusing to write: {out} already exists. "
                         f"Choose a new --out, or pass --overwrite to replace it.")
    ### generate steps for checkpointing    
    steps = make_steps(args.max_steps, args.per_decade)
    ### add a nice useful descriptive header for this file
    header = (f"Checkpoint steps: 0, then 10^(k/{args.per_decade}) rounded, up to {args.max_steps}. "
              f"Made by make_checkpoint_steps.py. One step per line.")
    ### add the content to the txt file
    np.savetxt(out, steps, fmt="%d", header=header)
    print(f"Wrote {len(steps)} steps ({steps[0]} to {steps[-1]}) to {out}")

if __name__ == "__main__":
    main()