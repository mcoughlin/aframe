#!/usr/bin/env python
"""
Compute ASD from background data for SVD whitening.

Loads background HDF5 files, computes Welch PSD per IFO using
ml4gw's SpectralDensity transform (median averaging), averages
across segments, and saves as a text file with columns:
frequency, asd_H1, asd_L1.

Usage:
    python scripts/compute_asd.py \
        --background-dir /fred/oz480/mcoughli/GWDataset/data/background_data \
        --output /fred/oz480/mcoughli/data/bns/asd_o3.txt \
        --sample-rate 2048 \
        --fftlength 2
"""

import argparse
import glob
import os

import h5py
import numpy as np
import torch
from ml4gw.transforms import SpectralDensity


def main():
    parser = argparse.ArgumentParser(
        description="Compute ASD from background HDF5 files"
    )
    parser.add_argument(
        "--background-dir", type=str, required=True,
        help="Directory containing background HDF5 files"
    )
    parser.add_argument(
        "--output", type=str, required=True,
        help="Output text file path"
    )
    parser.add_argument(
        "--sample-rate", type=int, default=2048,
        help="Sample rate in Hz"
    )
    parser.add_argument(
        "--fftlength", type=float, default=2.0,
        help="FFT length in seconds for Welch PSD"
    )
    parser.add_argument(
        "--ifos", nargs="+", default=["H1", "L1"],
        help="IFO names to process"
    )
    args = parser.parse_args()

    # Find all HDF5 files
    patterns = ["*.hdf5", "*.h5"]
    files = []
    for pattern in patterns:
        files.extend(
            glob.glob(os.path.join(args.background_dir, pattern))
        )
    files = sorted(set(files))

    if not files:
        raise FileNotFoundError(
            f"No HDF5 files found in {args.background_dir}"
        )

    print(f"Found {len(files)} background files")
    print(f"IFOs: {args.ifos}")
    print(f"FFT length: {args.fftlength}s, sample rate: {args.sample_rate} Hz")

    # Initialize ml4gw SpectralDensity transform
    psd_transform = SpectralDensity(
        sample_rate=args.sample_rate,
        fftlength=args.fftlength,
        overlap=args.fftlength / 2,
        average="median",
    )

    # Accumulate PSDs per IFO
    psd_accum = {ifo: [] for ifo in args.ifos}

    for filepath in files:
        print(f"  Processing {os.path.basename(filepath)}...")
        with h5py.File(filepath, "r") as f:
            for ifo in args.ifos:
                if ifo not in f:
                    print(f"    Warning: {ifo} not found, skipping")
                    continue

                data = f[ifo][:]
                # ml4gw expects shape (channels, time) or (batch, channels, time)
                x = torch.from_numpy(data).float().unsqueeze(0)
                psd = psd_transform(x)  # shape: (1, n_freq)
                psd_accum[ifo].append(psd.squeeze(0).numpy())

    # Compute frequency array
    nperseg = int(args.fftlength * args.sample_rate)
    freqs = np.fft.rfftfreq(nperseg, d=1.0 / args.sample_rate)

    # Average PSDs across segments, then take sqrt for ASD
    asd = {}
    for ifo in args.ifos:
        if not psd_accum[ifo]:
            raise ValueError(f"No PSD data collected for {ifo}")
        avg_psd = np.mean(psd_accum[ifo], axis=0)
        asd[ifo] = np.sqrt(avg_psd)
        print(f"  {ifo}: averaged {len(psd_accum[ifo])} segments, "
              f"ASD range [{asd[ifo].min():.2e}, {asd[ifo].max():.2e}]")

    # Save as text file
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    header = "frequency " + " ".join(f"asd_{ifo}" for ifo in args.ifos)
    columns = [freqs] + [asd[ifo] for ifo in args.ifos]
    data_out = np.column_stack(columns)
    np.savetxt(args.output, data_out, header=header, fmt="%.10e")
    print(f"\nASD saved to {args.output}")
    print(f"  {len(freqs)} frequency bins, "
          f"df={freqs[1] - freqs[0]:.4f} Hz, "
          f"fmax={freqs[-1]:.1f} Hz")


if __name__ == "__main__":
    main()
