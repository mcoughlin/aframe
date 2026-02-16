#!/usr/bin/env python
"""
Generate BNS validation waveforms using TaylorF2 on GPU.

Produces a set of validation waveforms with parameters drawn from
the BNS prior, using ml4gw's TaylorF2 approximant.

Usage:
    python scripts/generate_val_waveforms.py \
        --output /fred/oz480/mcoughli/data/bns/val_waveforms.h5 \
        --num-waveforms 500 \
        --sample-rate 2048 \
        --duration 90
"""

import argparse

import h5py
import numpy as np
import torch


def generate_waveforms(
    num_waveforms,
    sample_rate,
    duration,
    f_min,
    f_ref,
    device,
    batch_size=50,
):
    """Generate BNS waveforms using TaylorF2."""
    from ml4gw.waveforms import TaylorF2
    from ml4gw.waveforms.conversion import (
        chirp_mass_and_mass_ratio_to_components,
    )
    from ml4gw.waveforms.generator import TimeDomainCBCWaveformGenerator

    approximant = TaylorF2()
    generator = TimeDomainCBCWaveformGenerator(
        approximant,
        sample_rate,
        duration,
        f_min,
        f_ref,
        right_pad=0.05,
    )
    generator = generator.to(device)

    all_cross = []
    all_plus = []
    all_params = {
        "chirp_mass": [],
        "mass_ratio": [],
        "distance": [],
        "inclination": [],
        "phic": [],
        "chi1": [],
        "chi2": [],
    }

    remaining = num_waveforms
    while remaining > 0:
        n = min(batch_size, remaining)

        # Sample from BNS prior
        chirp_mass = 1.0 + 1.5 * torch.rand(n, device=device)
        mass_ratio = 0.5 + 0.5 * torch.rand(n, device=device)
        # redshift 0-0.15 -> rough luminosity distance conversion
        redshift = 0.15 * torch.rand(n, device=device)
        distance = redshift * 4285.7  # Mpc, approximate d_L(z)
        distance = torch.clamp(distance, min=10.0)
        inclination = torch.acos(1 - 2 * torch.rand(n, device=device))
        phic = 2 * np.pi * torch.rand(n, device=device)
        chi1 = 0.4 * torch.rand(n, device=device)
        chi2 = 0.4 * torch.rand(n, device=device)

        mass_1, mass_2 = chirp_mass_and_mass_ratio_to_components(
            chirp_mass, mass_ratio
        )

        try:
            hc, hp = generator(
                mass_1=mass_1,
                mass_2=mass_2,
                distance=distance,
                inclination=inclination,
                phic=phic,
                s1x=torch.zeros(n, device=device),
                s1y=torch.zeros(n, device=device),
                s1z=chi1,
                s2x=torch.zeros(n, device=device),
                s2y=torch.zeros(n, device=device),
                s2z=chi2,
            )
        except Exception as e:
            print(f"Warning: batch failed ({e}), skipping")
            continue

        all_cross.append(hc.cpu())
        all_plus.append(hp.cpu())
        for key, val in zip(
            all_params.keys(),
            [chirp_mass, mass_ratio, distance, inclination,
             phic, chi1, chi2],
        ):
            all_params[key].append(val.cpu())

        remaining -= n
        print(f"Generated {num_waveforms - remaining}/{num_waveforms}")

    cross = torch.cat(all_cross, dim=0)
    plus = torch.cat(all_plus, dim=0)
    params = {k: torch.cat(v, dim=0) for k, v in all_params.items()}

    return cross, plus, params


def main():
    parser = argparse.ArgumentParser(
        description="Generate BNS validation waveforms with TaylorF2"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="/fred/oz480/mcoughli/data/bns/val_waveforms.h5",
        help="Output HDF5 file path",
    )
    parser.add_argument(
        "--num-waveforms",
        type=int,
        default=500,
        help="Number of validation waveforms to generate",
    )
    parser.add_argument(
        "--sample-rate",
        type=int,
        default=2048,
        help="Sample rate (Hz)",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=90.0,
        help="Waveform duration (seconds)",
    )
    parser.add_argument(
        "--f-min",
        type=float,
        default=20.0,
        help="Minimum frequency (Hz)",
    )
    parser.add_argument(
        "--f-ref",
        type=float,
        default=40.0,
        help="Reference frequency (Hz)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to use for generation",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=50,
        help="Batch size for generation",
    )
    args = parser.parse_args()

    print(f"Generating {args.num_waveforms} BNS waveforms on {args.device}")
    print(f"Duration: {args.duration}s, Sample rate: {args.sample_rate} Hz")

    cross, plus, params = generate_waveforms(
        args.num_waveforms,
        args.sample_rate,
        args.duration,
        args.f_min,
        args.f_ref,
        args.device,
        args.batch_size,
    )

    # Stack cross and plus as [N, 2, T] for compatibility with aframe
    waveforms = torch.stack([cross, plus], dim=1)

    print(f"Saving to {args.output}")
    import os
    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    with h5py.File(args.output, "w") as f:
        f.create_dataset("waveforms", data=waveforms.numpy())
        f.attrs["sample_rate"] = args.sample_rate
        f.attrs["duration"] = args.duration
        f.attrs["f_min"] = args.f_min
        f.attrs["f_ref"] = args.f_ref
        f.attrs["right_pad"] = 0.05
        # Save parameters
        grp = f.create_group("parameters")
        for key, val in params.items():
            grp.create_dataset(key, data=val.numpy())

    print(f"Done. Waveform shape: {waveforms.shape}")


if __name__ == "__main__":
    main()
