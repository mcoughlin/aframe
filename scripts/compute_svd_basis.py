#!/usr/bin/env python
"""
Compute per-branch frequency-domain SVD bases from training waveforms.

For each decimation branch, this script:
1. Loads training waveforms (cross + plus polarizations)
2. Extracts the time segment corresponding to that branch
3. Downsamples to the branch's sample rate
4. FFTs to frequency domain
5. Optionally whitens using a measured ASD
6. Computes truncated SVD on the complex frequency-domain data
7. Saves the V matrix for initializing the network's projection layer

The SVD is computed in frequency domain because:
- BNS time-domain signals have rapidly varying phase, requiring
  many SVD components to capture the signal manifold
- In frequency domain, the amplitude envelope varies smoothly with
  mass, so far fewer components are needed
- This approach is well suited for compact binary signals

Usage:
    python scripts/compute_svd_basis.py \
        --waveforms /fred/oz480/mcoughli/data/bns/train_waveforms.h5 \
        --output /fred/oz480/mcoughli/data/bns/svd_bases_whitened.h5 \
        --schedule "[[0,32,128],[32,56,256],[56,60,512],[60,64,2048]]" \
        --n-svd 200 \
        --kernel-length 64 \
        --sample-rate 2048 \
        --asd-file /fred/oz480/mcoughli/data/bns/asd_o3.txt \
        --whiten
"""

import argparse
import ast
import glob
import os

import h5py
import numpy as np
from sklearn.utils.extmath import randomized_svd


def load_asd(asd_file):
    """Load ASD from text file produced by compute_asd.py.

    Returns:
        freqs: Frequency array.
        asd_dict: Dict mapping IFO name to ASD array.
    """
    data = np.loadtxt(asd_file)
    freqs = data[:, 0]
    # Read header to get IFO names
    with open(asd_file) as f:
        header = f.readline().strip().lstrip("# ")
    col_names = header.split()
    asd_dict = {}
    for i, name in enumerate(col_names[1:], start=1):
        # Strip 'asd_' prefix if present
        ifo = name.replace("asd_", "")
        asd_dict[ifo] = data[:, i]
    return freqs, asd_dict


def interpolate_asd_to_branch(asd_freqs, asd_values, branch_freqs):
    """Interpolate ASD to the frequency bins of a branch.

    Args:
        asd_freqs: Frequency array from ASD file.
        asd_values: ASD values corresponding to asd_freqs.
        branch_freqs: Target frequency array for this branch.

    Returns:
        Interpolated ASD at branch frequencies.
    """
    asd_interp = np.interp(branch_freqs, asd_freqs, asd_values)
    # Avoid division by zero: set very small ASD values to a floor
    floor = np.max(asd_interp) * 1e-10
    asd_interp = np.maximum(asd_interp, floor)
    return asd_interp


def get_waveform_files(path):
    """Get sorted list of waveform HDF5 files from a path.

    Args:
        path: Single HDF5 file or directory of HDF5 files.

    Returns:
        files: Sorted list of file paths.
    """
    if os.path.isdir(path):
        patterns = ["*.h5", "*.hdf5"]
        files = []
        for pattern in patterns:
            files.extend(glob.glob(os.path.join(path, pattern)))
        files = sorted(set(files))
        if not files:
            raise FileNotFoundError(f"No HDF5 files found in {path}")
        return files
    else:
        return [path]


def get_native_sr(files):
    """Read native sample rate from the first waveform file."""
    with h5py.File(files[0], "r") as f:
        return int(f.attrs["sample_rate"])


def load_all_branch_segments(files, native_sr, branch_specs,
                             max_waveforms=0):
    """Load decimated time segments for ALL branches in a single pass.

    Reads each waveform file once and extracts segments for every branch,
    avoiding redundant I/O (one pass over 150 GB instead of N passes).

    Args:
        files: List of HDF5 file paths.
        native_sr: Native sample rate.
        branch_specs: List of (abs_start, abs_end, target_sr) tuples.
        max_waveforms: Maximum waveforms per branch (0 = all).

    Returns:
        Dict mapping branch_idx -> array of shape
        (n_waveforms, n_decimated_samples), dtype float32.
    """
    # Pre-compute slice indices for each branch
    branch_slices = []
    for abs_start, abs_end, target_sr in branch_specs:
        start_idx = int(abs_start * native_sr)
        end_idx = int(abs_end * native_sr)
        factor = native_sr // target_sr
        branch_slices.append((start_idx, end_idx, factor))

    # Accumulate segments per branch
    per_branch = {i: [] for i in range(len(branch_specs))}
    total_waveforms = 0

    for fi, filepath in enumerate(files):
        print(f"    Reading {os.path.basename(filepath)} "
              f"({fi+1}/{len(files)})...")
        with h5py.File(filepath, "r") as f:
            for pol in ["cross", "plus"]:
                n_in_file = f["waveforms"][pol].shape[0]
                # Only read as many rows as needed
                if max_waveforms > 0:
                    remaining = max_waveforms - total_waveforms
                    n_read = min(n_in_file, remaining)
                else:
                    n_read = n_in_file
                total_waveforms += n_read

                # Read each branch's column range directly from HDF5
                # with stride, avoiding loading the full waveform array
                for bi, (si, ei, factor) in enumerate(branch_slices):
                    seg = f["waveforms"][pol][:n_read, si:ei:factor]
                    per_branch[bi].append(seg.astype(np.float32))

                if max_waveforms > 0 and total_waveforms >= max_waveforms:
                    break

        if max_waveforms > 0 and total_waveforms >= max_waveforms:
            break

    # Concatenate per-branch
    result = {}
    for bi in range(len(branch_specs)):
        arr = np.concatenate(per_branch[bi], axis=0)
        if max_waveforms > 0:
            arr = arr[:max_waveforms]
        result[bi] = arr
        del per_branch[bi]

    return result


def compute_branch_svd(time_data, target_sr, n_svd,
                       asd_freqs=None, asd_values=None, whiten=False,
                       fmin=20.0, fmax=None):
    """Compute frequency-domain SVD basis for one decimation branch.

    Args:
        time_data: Array of shape (n_waveforms, n_samples), already
                   extracted and decimated for this branch.
        target_sr: Sample rate of time_data.
        n_svd: Number of SVD components to keep.
        asd_freqs: Frequency array for ASD (if whitening).
        asd_values: ASD values (if whitening).
        whiten: Whether to whiten frequency data using ASD.
        fmin: Minimum frequency for SVD (Hz). Bins below zeroed.
        fmax: Maximum frequency for SVD (Hz). Bins above zeroed.

    Returns:
        V: Right singular vectors, shape (2 * n_freq, n_svd).
        s: Singular values, shape (n_svd,).
        n_freq: Number of frequency bins.
        branch_asd: ASD interpolated to branch frequencies (or None).
        freq_mask: Boolean mask of active frequency bins.
    """
    n_samples = time_data.shape[1]
    print(f"    Time-domain: {time_data.shape} "
          f"(n_waveforms={time_data.shape[0]}, n_samples={n_samples})")

    # FFT to frequency domain (float32 -> complex64 for speed)
    freq_data = np.fft.rfft(time_data.astype(np.float32), axis=1)
    n_freq = freq_data.shape[1]
    branch_freqs = np.fft.rfftfreq(n_samples, d=1.0 / target_sr)
    print(f"    Freq-domain: {freq_data.shape} "
          f"(n_freq={n_freq}, complex64)")

    del time_data

    # Whiten if requested
    branch_asd = None
    if whiten and asd_freqs is not None and asd_values is not None:
        branch_asd = interpolate_asd_to_branch(
            asd_freqs, asd_values, branch_freqs
        )
        freq_data /= branch_asd[np.newaxis, :].astype(np.float32)
        print(f"    Whitened with ASD "
              f"(ASD range [{branch_asd.min():.2e}, {branch_asd.max():.2e}])")

    # Frequency truncation: zero out bins outside [fmin, fmax]
    freq_mask = np.ones(n_freq, dtype=bool)
    if fmin is not None:
        freq_mask &= branch_freqs >= fmin
    if fmax is not None:
        freq_mask &= branch_freqs <= fmax
    n_active = int(np.sum(freq_mask))
    n_zeroed = n_freq - n_active
    if n_zeroed > 0:
        freq_data[:, ~freq_mask] = 0.0
        print(f"    Frequency truncation: [{fmin}-"
              f"{fmax if fmax else branch_freqs[-1]:.0f}] Hz, "
              f"{n_active}/{n_freq} active bins "
              f"({n_zeroed} zeroed)")

    # Stack real and imaginary parts for real-valued SVD
    data_real = np.concatenate(
        [freq_data.real, freq_data.imag], axis=1
    ).astype(np.float32)
    del freq_data
    print(f"    SVD input (real+imag): {data_real.shape}")

    # Total energy via Frobenius norm (avoids extra SVD)
    total_energy = float(np.linalg.norm(data_real, "fro") ** 2)

    # Randomized SVD: much faster than scipy.sparse.linalg.svds
    n = min(n_svd, min(data_real.shape) - 1)
    U, s, Vh = randomized_svd(
        data_real, n_components=n, n_oversamples=20, random_state=42
    )
    V = Vh.T  # shape: (2 * n_freq, n_svd), already sorted descending

    for k in [10, 25, 50, n]:
        if k <= n:
            energy = np.sum(s[:k]**2) / total_energy
            print(f"    Top-{k} components capture {energy:.4f} "
                  f"of total variance")

    return V, s, n_freq, branch_asd, freq_mask


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--waveforms", type=str, required=True,
        help="Path to waveform HDF5 file or directory of HDF5 files"
    )
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--schedule", type=str, required=True,
                        help="Decimation schedule as Python list literal")
    parser.add_argument("--n-svd", type=str, default="100",
                        help="SVD components per branch. Single int (same "
                             "for all branches) or comma-separated per-branch "
                             "values, e.g. '400,400,200,350'")
    parser.add_argument("--kernel-length", type=float, default=64.0)
    parser.add_argument("--sample-rate", type=int, default=2048)
    parser.add_argument("--max-waveforms", type=int, default=0,
                        help="Max waveforms to use (0 = all)")
    parser.add_argument(
        "--asd-file", type=str, default=None,
        help="Path to ASD text file from compute_asd.py"
    )
    parser.add_argument(
        "--whiten", action="store_true", default=False,
        help="Whiten frequency data using measured ASD before SVD"
    )
    parser.add_argument(
        "--whiten-ifo", type=str, default="H1",
        help="IFO whose ASD to use for whitening (default: H1). "
             "Uses a single representative ASD since SVD captures "
             "signal morphology, not detector-specific noise."
    )
    parser.add_argument(
        "--fmin", type=float, default=20.0,
        help="Minimum frequency (Hz) for SVD. Bins below this are "
             "zeroed before SVD to avoid wasting components on "
             "noise-dominated low frequencies."
    )
    parser.add_argument(
        "--fmax", type=float, default=None,
        help="Maximum frequency (Hz) for SVD. Bins above this are "
             "zeroed. Default: use all bins up to Nyquist."
    )
    args = parser.parse_args()

    schedule = ast.literal_eval(args.schedule)
    print(f"Decimation schedule: {schedule}")

    # Parse per-branch n_svd
    if "," in args.n_svd:
        n_svd_per_branch = [int(x) for x in args.n_svd.split(",")]
        if len(n_svd_per_branch) != len(schedule):
            raise ValueError(
                f"--n-svd has {len(n_svd_per_branch)} values but schedule "
                f"has {len(schedule)} branches"
            )
    else:
        n_svd_per_branch = [int(args.n_svd)] * len(schedule)
    print(f"SVD components per branch: {n_svd_per_branch}")

    # Get waveform files and sample rate
    files = get_waveform_files(args.waveforms)
    native_sr = get_native_sr(files)
    print(f"Found {len(files)} waveform file(s), "
          f"native sample rate: {native_sr} Hz")

    # Determine total duration from first file
    with h5py.File(files[0], "r") as f:
        total_samples = f["waveforms"]["cross"].shape[1]
    total_duration = total_samples / native_sr
    kernel_offset = total_duration - args.kernel_length
    print(f"Waveform duration: {total_duration}s, "
          f"kernel offset: {kernel_offset}s")

    # Load ASD if whitening
    asd_freqs = None
    asd_values = None
    if args.whiten:
        if args.asd_file is None:
            raise ValueError("--asd-file required when --whiten is set")
        asd_freqs, asd_dict = load_asd(args.asd_file)
        if args.whiten_ifo not in asd_dict:
            available = list(asd_dict.keys())
            raise ValueError(
                f"IFO '{args.whiten_ifo}' not in ASD file. "
                f"Available: {available}"
            )
        asd_values = asd_dict[args.whiten_ifo]
        print(f"Whitening enabled using {args.whiten_ifo} ASD "
              f"({len(asd_freqs)} freq bins)")

    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    # Pre-compute absolute time ranges for all branches
    branch_specs = []
    for seg_start, seg_end, target_sr in schedule:
        abs_start = kernel_offset + seg_start
        abs_end = kernel_offset + seg_end
        branch_specs.append((abs_start, abs_end, target_sr))

    # Single pass over all waveform files to extract all branches
    print(f"\nLoading segments for all {len(schedule)} branches "
          f"in single pass...")
    branch_data = load_all_branch_segments(
        files, native_sr, branch_specs, args.max_waveforms,
    )

    with h5py.File(args.output, "w") as f:
        f.attrs["schedule"] = str(schedule)
        f.attrs["n_svd"] = str(n_svd_per_branch)
        f.attrs["kernel_length"] = args.kernel_length
        f.attrs["sample_rate"] = native_sr
        f.attrs["num_branches"] = len(schedule)
        f.attrs["domain"] = "frequency"
        f.attrs["whitened"] = args.whiten
        f.attrs["fmin"] = args.fmin if args.fmin else 0.0
        f.attrs["fmax"] = args.fmax if args.fmax else 0.0
        if args.whiten:
            f.attrs["whiten_ifo"] = args.whiten_ifo
            f.attrs["asd_file"] = args.asd_file

        for branch_idx, (seg_start, seg_end, target_sr) in enumerate(
            schedule
        ):
            print(f"\nBranch {branch_idx}: "
                  f"t=[{seg_start}, {seg_end}]s @ {target_sr} Hz")

            seg_samples = int((seg_end - seg_start) * target_sr)
            n_freq = seg_samples // 2 + 1
            n_svd = min(n_svd_per_branch[branch_idx], 2 * n_freq - 1)
            print(f"  Time samples: {seg_samples}, "
                  f"freq bins: {n_freq}, "
                  f"SVD components: {n_svd}")

            time_data = branch_data.pop(branch_idx)

            V, s, n_freq_actual, branch_asd, freq_mask = compute_branch_svd(
                time_data, target_sr, n_svd,
                asd_freqs=asd_freqs,
                asd_values=asd_values,
                whiten=args.whiten,
                fmin=args.fmin,
                fmax=args.fmax,
            )
            del time_data

            grp = f.create_group(f"branch_{branch_idx}")
            grp.create_dataset("V", data=V)
            grp.create_dataset("s", data=s)
            grp.attrs["seg_start"] = seg_start
            grp.attrs["seg_end"] = seg_end
            grp.attrs["target_sr"] = target_sr
            grp.attrs["n_svd"] = V.shape[1]
            grp.attrs["n_freq"] = n_freq_actual
            grp.attrs["seg_samples"] = seg_samples
            grp.attrs["whitened"] = args.whiten

            if branch_asd is not None:
                grp.create_dataset("asd", data=branch_asd)
            grp.create_dataset("freq_mask", data=freq_mask)
            grp.attrs["fmin"] = args.fmin if args.fmin else 0.0
            grp.attrs["fmax"] = args.fmax if args.fmax else target_sr / 2.0

            print(f"  V matrix: {V.shape} "
                  f"(2*n_freq={2*n_freq_actual}, n_svd={V.shape[1]})")

    size_mb = os.path.getsize(args.output) / (1024 * 1024)
    print(f"\nSVD bases saved to {args.output} ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
