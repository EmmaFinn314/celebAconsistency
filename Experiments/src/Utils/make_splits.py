"""The goal is to make random disjoint splits A and B of size 
n in {100, 288, 832, 2402, 6930, 20,000}, roughly geometrically spaced between 100 and 20k

We take as input CelebA32.pt, which is a tensor of shape
[N, 1, 32, 32] preprocessed so that we have black and white images
which are center cropped and resized to 32x32 (as done in preprocess_celeba.py)
Note that each row of this tensor corresponds to one image in order
eg. (000001.jpg, 000002.jpg, ...)

We also take as input list_eval_partition.txt (0 = train, 1 = val, 2 = test), so 
we make sure to only partition the training images.

We do this by shuffling the entire train set of CelebA (roughly 163k images)
reproducibly with a shared seed and then split into halves A and B
Then, split A of size n is the first n images of half A and the first n images of half B.

This is good because halves A and B never share an image (not for any value of n)
And, because the sets are nested (n = 100 is a subset of n = 288, etc)

We keep the same test setup as the Biased Generalization in 
Diffusion Models by J. Garnier-Brun, L. Biggio, D. Beltrame, M. Mézard, and L. Saglietti
fork of the original repo for Why Diffusion Models Don't Memorize: The Role of Implicit 
Dynamical Regularization in Training by T. Bonnaire, R. Urfin, G. Biroli and M. Mézard.

In particular, the test set is last n images of the CelebA test set.

This code will output 
    A_<n>.pt, B_<n>.pt              image tensors, for run_Unet.py --data-file
    A_<n>_idx.npy, B_<n>_idx.npy    0-based row indices into CelebA32.pt
    test.pt, test_idx.npy           for run_Unet.py --data-test-file
    manifest.json                   seed, sizes, pool sizes and each split's pixel mean
"""

### Import statements
import argparse
import json
import os
import numpy as np

DEFAULT_SIZES = "100,288,832,2402,6930,20000"

def read_partition(path):
    ## gives the index 0,1,2 corresponding to train, validation, and test
    names, labels = [], []
    with open(path) as f:
        for line in f:
            fields = line.split()
            if len(fields) != 2:
                continue
            names.append(fields[0])
            labels.append(int(fields[1]))
    expected = [f"{i:06d}.jpg" for i in range(1, len(names) + 1)]
    if names != expected:
        raise ValueError("list_eval_partition.txt is not in 000001.jpg, 000002.jpg, ... order, "
                         "so its lines cannot be matched to the rows of CelebA32.pt")
    return np.array(labels)

def make_index_splits(labels, sizes, seed, n_test):
    #### The function which actually creates the splits needed for our experiments
    #### Returns ({('A', n): idx, ('B', n): idx}, test_idx, pool_size)
    n_total = len(labels)
    train = np.flatnonzero(labels == 0)
    test = np.arrange(n_total - n_test, n_total)
    if not np.all(labels[test] == 2):
        raise ValueError("the last n_test images are not all in the official test partition")
    rng = np.random.default_rng(seed)
    perm = rng.permutation(train)
    half = len(perm) // 2
    pool_a, pool_b = perm[:half], perm[half:2 * half]
    if max(sizes) > half:
        raise ValueError(f"largest n ({max(sizes)}) exceeds the pool size ({half})")
    splits = {}
    for n in sizes:
        splits[("A", n)] = np.sort(pool_a[:n])
        splits[("B", n)] = np.sort(pool_b[:n])
    #### Check to make sure the splits are disjoint
    biggest = max(sizes)
    assert np.intersect1d(splits[("A", biggest)], splits[("B", biggest)]).size == 0
    #### Check also that all images are from the training set
    assert np.all(labels[splits[("A", biggest)]] == 0) and np.all(labels[splits[("B", biggest)]] == 0)
    #### Check that the splits are actually nested
    ordered = sorted(sizes)
    for small, large in zip(ordered, ordered[1:]):
        for pool in ("A", "B"):
            assert np.isin(splits[(pool, small)], splits[(pool, large)]).all()
    return splits, test, half

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    ### must include a path to CelebA dataset 
    parser.add_argument("--data", required=True, help="path to CelebA32.pt")
    ### must explain which part of Celeb A is train vs validation vs test data
    parser.add_argument("--partition", required=True, help="path to list_eval_partition.txt")
    ### must explain where the output should be sent
    parser.add_argument("--out", required=True, help="output folder")
    ### must specify which dataset sizes we want to test or default to default
    parser.add_argument("--sizes", default=DEFAULT_SIZES, help=f"comma-separated n (default {DEFAULT_SIZES})")
    ### must include a random seed or default to 0
    parser.add_argument("--seed", type=int, default=0, help="seed for the shuffle (default 0)")
    ### must include test set -- we treat the default size as 2048 for held out test loss
    ### but also can use A_n and B_n reciprocally as each other's test sets for nearest neighbor matching
    ### to test memorization in a more fair way
    parser.add_argument("--n-test", type=int, default=2048, help="test images (default 2048)")
    args = parser.parse_args()
    ### import torch after parsing the options, so --help and option errors appear instantly
    import torch 
    
    ### identify sizes specified
    sizes = [int(s) for s in args.sizes.split(",")]
    labels = read_partition(os.path.expanduser(args.partition))
    images = torch.load(os.path.expanduser(args.data), weights_only=True)
    ### make sure that every image has a corresponding test vs train lable
    if images.shape[0] != len(labels):
        raise ValueError(f"CelebA32.pt has {images.shape[0]} images but the partition file "
                         f"lists {len(labels)}")

    ### actually make the splits!
    splits, test, pool_size = make_index_splits(labels, sizes, args.seed, args.n_test)
    ### figure out where the output should live
    out = os.path.expanduser(args.out)
    os.makedirs(out, exist_ok=True)
    
    ### record of how we build the splits and our specified sizes
    ### split records number of images per split and mean pixel value of each split
    manifest = {"data": os.path.abspath(os.path.expanduser(args.data)),
                "seed": args.seed, "sizes": sizes, "pool_size": int(pool_size),
                "n_test": args.n_test, "splits": {}}
    ### looks thorugh each split size by size
    ### every key is a pair (A, 300) or (B, 20000)
    for (pool, n), idx in sorted(splits.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        x = images[torch.from_numpy(idx)]
        torch.save(x, os.path.join(out, f"{pool}_{n}.pt"))
        np.save(os.path.join(out, f"{pool}_{n}_idx.npy"), idx)
        manifest["splits"][f"{pool}_{n}"] = {"n": int(n), "pixel_mean": float(x.mean())}
        print(f"{pool}_{n}: {tuple(x.shape)}, pixel mean {float(x.mean()):.4f}")
        
    torch.save(images[torch.from_numpy(test)], os.path.join(out, "test.pt"))
    np.save(os.path.join(out, "test_idx.npy"), test)
    
    ### builds file's path from output folder + name we want to give it  
    with open(os.path.join(out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"Wrote {2 * len(sizes)} training splits, test.pt and manifest.json to {out}")
    

if __name__ == "__main__":
    main()