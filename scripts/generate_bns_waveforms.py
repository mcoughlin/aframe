#!/usr/bin/env python
"""
Generate BNS waveforms using ml4gw TaylorF2 on GPU.
Outputs in the Ledger HDF5 format expected by aframe.

Supports two prior modes:
  - Default: broad chirp mass / mass ratio prior with small BNS spins
  - config_BNS priors (--use-bns-config-priors): mass_1 Triangular[1.0, 2.5],
    mass_2 Uniform[1.0, m1], zero spin, matching
    GWDatasetGeneration/configs/config_BNS.yaml

Also supports --fixed-distance for generating waveforms at a fixed
reference distance (e.g. 100 Mpc) for SVD basis computation.

Usage:
    python scripts/generate_bns_waveforms.py \
        --output /fred/oz480/mcoughli/data/bns/train_waveforms.h5 \
        --num-waveforms 50000 \
        --use-bns-config-priors \
        --fixed-distance 100
"""

import argparse
import os
import time

import h5py
import numpy as np
import torch


def sample_triangular(n, low, mode, high, device):
    """Sample from a triangular distribution on the given device."""
    u = torch.rand(n, device=device)
    fc = (mode - low) / (high - low)
    mask = u < fc
    samples = torch.empty(n, device=device)
    samples[mask] = low + torch.sqrt(
        u[mask] * (high - low) * (mode - low)
    )
    samples[~mask] = high - torch.sqrt(
        (1 - u[~mask]) * (high - low) * (high - mode)
    )
    return samples


def sample_power_law(n, minimum, maximum, index, device):
    """Sample from a power-law distribution p(x) ~ x^index."""
    u = torch.rand(n, device=device)
    if abs(index + 1) < 1e-10:
        # index == -1: log-uniform
        return minimum * (maximum / minimum) ** u
    alpha = index + 1
    return (
        minimum**alpha + u * (maximum**alpha - minimum**alpha)
    ) ** (1.0 / alpha)


def sample_bns_parameters(n, device, fixed_distance=None,
                          use_bns_config_priors=False,
                          stratify_chirp_mass=False,
                          n_strata=20):
    """Sample BNS parameters from priors.

    Args:
        n: Number of samples.
        device: Torch device.
        fixed_distance: If set, all waveforms use this distance (Mpc).
        use_bns_config_priors: If True, use priors from
            GWDatasetGeneration/configs/config_BNS.yaml:
            mass_1 ~ Triangular[1.0, 2.5] (mode at 1.35)
            mass_2 ~ Uniform[1.0, m1]
            zero spin
            distance ~ PowerLaw[100, 1000] (index=2)
        stratify_chirp_mass: If True, divide the chirp mass range into
            equal bins and sample uniformly across bins. This ensures
            the SVD basis covers the full parameter space, not just
            the prior's mode.
        n_strata: Number of chirp mass bins for stratification.
    """
    from ml4gw.waveforms.conversion import (
        chirp_mass_and_mass_ratio_to_components,
    )

    if use_bns_config_priors:
        if stratify_chirp_mass:
            # Stratified sampling: uniform coverage in chirp mass
            # BNS chirp mass range for m1 in [1.0, 2.5], m2 in [1.0, m1]
            # min chirp mass: m1=m2=1.0 -> Mc = 1.0^(3/5)/2^(1/5) = 0.871
            # max chirp mass: m1=m2=2.5 -> Mc = 2.5^(3/5)/2^(1/5) = 2.176
            mc_min, mc_max = 0.87, 2.18
            bin_edges = torch.linspace(mc_min, mc_max, n_strata + 1,
                                       device=device)
            per_bin = n // n_strata
            remainder = n - per_bin * n_strata

            mass_1_list = []
            mass_2_list = []
            for i in range(n_strata):
                count = per_bin + (1 if i < remainder else 0)
                if count == 0:
                    continue
                lo, hi = float(bin_edges[i]), float(bin_edges[i + 1])
                # Rejection sample: draw from prior, keep if Mc in bin
                accepted_m1 = []
                accepted_m2 = []
                max_attempts = count * 200
                attempts = 0
                while len(accepted_m1) < count and attempts < max_attempts:
                    batch = count * 10
                    m1 = sample_triangular(batch, 1.0, 1.35, 2.5, device)
                    u = torch.rand(batch, device=device)
                    m2 = 1.0 + u * (m1 - 1.0)
                    mc = (m1 * m2) ** (3.0 / 5.0) / (m1 + m2) ** (1.0 / 5.0)
                    mask = (mc >= lo) & (mc < hi)
                    if mask.any():
                        accepted_m1.append(m1[mask])
                        accepted_m2.append(m2[mask])
                    attempts += batch
                if accepted_m1:
                    m1_cat = torch.cat(accepted_m1)[:count]
                    m2_cat = torch.cat(accepted_m2)[:count]
                    mass_1_list.append(m1_cat)
                    mass_2_list.append(m2_cat)
            mass_1 = torch.cat(mass_1_list)[:n]
            mass_2 = torch.cat(mass_2_list)[:n]
            # Shuffle to avoid ordering by chirp mass
            perm = torch.randperm(mass_1.shape[0], device=device)
            mass_1 = mass_1[perm]
            mass_2 = mass_2[perm]
        else:
            # Priors from GWDatasetGeneration/configs/config_BNS.yaml
            # mass_1: Triangular(1.0, 1.35, 2.5)
            mass_1 = sample_triangular(n, 1.0, 1.35, 2.5, device)
            # mass_2: Uniform(1.0, mass_1) — conditional
            u = torch.rand(n, device=device)
            mass_2 = 1.0 + u * (mass_1 - 1.0)
        # Zero spin
        chi1z = torch.zeros(n, device=device)
        chi2z = torch.zeros(n, device=device)
        a_1 = torch.zeros(n, device=device)
        a_2 = torch.zeros(n, device=device)
        tilt_1 = torch.zeros(n, device=device)
        tilt_2 = torch.zeros(n, device=device)

        # Compute chirp mass and mass ratio from components
        total_mass = mass_1 + mass_2
        mass_ratio = mass_2 / mass_1  # q = m2/m1, q <= 1
        chirp_mass = (mass_1 * mass_2) ** (3.0 / 5.0) / total_mass ** (
            1.0 / 5.0
        )

        # Distance
        if fixed_distance is not None:
            distance = torch.full(
                (n,), fixed_distance, device=device, dtype=torch.float32
            )
        else:
            # PowerLaw[100, 1000] with index=2 (uniform in volume)
            distance = sample_power_law(n, 100.0, 1000.0, 2, device)
    else:
        # Original broad prior
        chirp_mass = 1.0 + 1.0 * torch.rand(n, device=device)
        mass_ratio = 0.5 + 0.5 * torch.rand(n, device=device)
        mass_1, mass_2 = chirp_mass_and_mass_ratio_to_components(
            chirp_mass, mass_ratio
        )
        # BNS spins are small
        a_1 = 0.05 * torch.rand(n, device=device)
        a_2 = 0.05 * torch.rand(n, device=device)
        tilt_1 = torch.acos(1 - 2 * torch.rand(n, device=device))
        tilt_2 = torch.acos(1 - 2 * torch.rand(n, device=device))
        chi1z = a_1 * torch.cos(tilt_1)
        chi2z = a_2 * torch.cos(tilt_2)

        if fixed_distance is not None:
            distance = torch.full(
                (n,), fixed_distance, device=device, dtype=torch.float32
            )
        else:
            redshift = 0.15 * torch.rand(n, device=device) + 0.001
            distance = redshift * 4285.7
            distance = torch.clamp(distance, min=10.0)

    # Extrinsic parameters (same for both modes)
    phi_12 = 2 * np.pi * torch.rand(n, device=device)
    phi_jl = 2 * np.pi * torch.rand(n, device=device)
    ra = 2 * np.pi * torch.rand(n, device=device)
    dec = torch.asin(2 * torch.rand(n, device=device) - 1)
    psi = np.pi * torch.rand(n, device=device)
    theta_jn = torch.acos(1 - 2 * torch.rand(n, device=device))
    phase = 2 * np.pi * torch.rand(n, device=device)

    # Approximate redshift from distance for metadata
    redshift = distance / 4285.7

    params = dict(
        chirp_mass=chirp_mass,
        mass_ratio=mass_ratio,
        mass_1=mass_1,
        mass_2=mass_2,
        a_1=a_1,
        a_2=a_2,
        tilt_1=tilt_1,
        tilt_2=tilt_2,
        phi_12=phi_12,
        phi_jl=phi_jl,
        ra=ra,
        dec=dec,
        redshift=redshift,
        distance=distance,
        psi=psi,
        theta_jn=theta_jn,
        phase=phase,
        chi1z=chi1z,
        chi2z=chi2z,
    )
    return params


def presample_all_parameters(num_waveforms, device, fixed_distance=None,
                             use_bns_config_priors=False,
                             stratify_chirp_mass=False, n_strata=20):
    """Pre-sample all parameters for a file.

    When stratify_chirp_mass is True, this generates all parameters
    upfront with proper stratification. This avoids the problem of
    trying to stratify tiny batches (e.g. 50 waveforms across 20
    bins) where rejection sampling fails for rare bins.
    """
    if not stratify_chirp_mass:
        return None  # Will sample per-batch instead

    print(f"  Pre-sampling {num_waveforms} stratified parameters "
          f"({n_strata} chirp mass bins)...")
    params = sample_bns_parameters(
        num_waveforms, device,
        fixed_distance=fixed_distance,
        use_bns_config_priors=use_bns_config_priors,
        stratify_chirp_mass=True,
        n_strata=n_strata,
    )
    # Verify we got enough
    actual = params["mass_1"].shape[0]
    if actual < num_waveforms:
        print(f"  Warning: stratified sampling produced {actual}/{num_waveforms}, "
              f"padding with unstratified samples")
        extra = sample_bns_parameters(
            num_waveforms - actual, device,
            fixed_distance=fixed_distance,
            use_bns_config_priors=use_bns_config_priors,
            stratify_chirp_mass=False,
        )
        for key in params:
            params[key] = torch.cat([params[key], extra[key]])
    print(f"  Pre-sampled {params['mass_1'].shape[0]} parameters")
    return params


def generate_and_write(
    output_path, num_waveforms, sample_rate, duration,
    f_min, f_ref, right_pad, device, batch_size=50,
    fixed_distance=None, use_bns_config_priors=False,
    stratify_chirp_mass=False, n_strata=20,
    ifos=("H1", "L1"),
):
    """Generate BNS waveforms and stream directly to HDF5.

    Writes each batch to pre-allocated HDF5 datasets to avoid
    accumulating all waveforms in memory (50K * 184K samples
    would exceed ~34GB).
    """
    from ml4gw.waveforms import TaylorF2
    from ml4gw.waveforms.generator import TimeDomainCBCWaveformGenerator

    approximant = TaylorF2()
    generator = TimeDomainCBCWaveformGenerator(
        approximant, sample_rate, duration, f_min, f_ref,
        right_pad=right_pad,
    )
    generator = generator.to(device)

    # Pre-sample stratified parameters if requested
    all_params = presample_all_parameters(
        num_waveforms, device,
        fixed_distance=fixed_distance,
        use_bns_config_priors=use_bns_config_priors,
        stratify_chirp_mass=stratify_chirp_mass,
        n_strata=n_strata,
    )

    # Probe actual waveform length from a test batch
    test_params = sample_bns_parameters(
        1, device,
        fixed_distance=fixed_distance,
        use_bns_config_priors=use_bns_config_priors,
    )
    hc_test, _ = generator(
        chirp_mass=test_params["chirp_mass"],
        mass_ratio=test_params["mass_ratio"],
        chi1=test_params["chi1z"],
        chi2=test_params["chi2z"],
        distance=test_params["distance"],
        phic=test_params["phase"],
        inclination=test_params["theta_jn"],
        mass_1=test_params["mass_1"],
        mass_2=test_params["mass_2"],
        s1z=test_params["chi1z"],
        s2z=test_params["chi2z"],
    )
    num_samples = hc_test.shape[1]
    del hc_test, test_params
    torch.cuda.empty_cache()
    print(f"  Waveform length: {num_samples} samples")

    ledger_keys = [
        "mass_1", "mass_2", "a_1", "a_2", "tilt_1", "tilt_2",
        "phi_12", "phi_jl", "ra", "dec", "redshift", "psi",
        "theta_jn", "phase",
    ]

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    chunk_cols = min(num_samples, 32768)
    waveform_chunks = (1, chunk_cols)

    with h5py.File(output_path, "w") as f:
        # Set attributes
        f.attrs["length"] = num_waveforms
        f.attrs["duration"] = duration
        f.attrs["sample_rate"] = float(sample_rate)
        f.attrs["right_pad"] = right_pad
        f.attrs["num_injections"] = num_waveforms
        f.attrs["ifos"] = list(ifos)

        # Pre-allocate resizable datasets
        wg = f.create_group("waveforms")
        ds_cross = wg.create_dataset(
            "cross", shape=(num_waveforms, num_samples),
            dtype="float32", chunks=waveform_chunks,
        )
        ds_plus = wg.create_dataset(
            "plus", shape=(num_waveforms, num_samples),
            dtype="float32", chunks=waveform_chunks,
        )
        ds_ifo = {}
        for ifo in ifos:
            ds_ifo[ifo] = wg.create_dataset(
                ifo.lower(), shape=(num_waveforms, num_samples),
                dtype="float32", chunks=waveform_chunks,
            )

        pg = f.create_group("parameters")
        ds_params = {}
        for key in ledger_keys:
            ds_params[key] = pg.create_dataset(
                key, shape=(num_waveforms,), dtype="float32",
            )

        # Generate and write in batches
        write_idx = 0
        generated = 0
        while write_idx < num_waveforms:
            n = min(batch_size, num_waveforms - write_idx)
            if all_params is not None:
                # Use pre-sampled stratified parameters
                params = {
                    key: all_params[key][write_idx:write_idx + n]
                    for key in all_params
                }
            else:
                params = sample_bns_parameters(
                    n, device,
                    fixed_distance=fixed_distance,
                    use_bns_config_priors=use_bns_config_priors,
                )

            try:
                hc, hp = generator(
                    chirp_mass=params["chirp_mass"],
                    mass_ratio=params["mass_ratio"],
                    chi1=params["chi1z"],
                    chi2=params["chi2z"],
                    distance=params["distance"],
                    phic=params["phase"],
                    inclination=params["theta_jn"],
                    mass_1=params["mass_1"],
                    mass_2=params["mass_2"],
                    s1z=params["chi1z"],
                    s2z=params["chi2z"],
                )
            except Exception as e:
                print(f"  Warning: batch failed ({e}), skipping")
                continue

            if torch.isnan(hc).any() or torch.isnan(hp).any():
                print("  Warning: NaN in waveforms, skipping batch")
                continue
            if torch.isinf(hc).any() or torch.isinf(hp).any():
                print("  Warning: Inf in waveforms, skipping batch")
                continue

            # Write batch directly to HDF5
            hc_np = hc.cpu().numpy()
            hp_np = hp.cpu().numpy()
            end_idx = write_idx + n
            ds_cross[write_idx:end_idx] = hc_np
            ds_plus[write_idx:end_idx] = hp_np
            for ifo in ifos:
                ds_ifo[ifo][write_idx:end_idx] = hp_np

            for key in ledger_keys:
                ds_params[key][write_idx:end_idx] = (
                    params[key].cpu().numpy()
                )

            write_idx = end_idx
            generated += n
            if generated % 1000 == 0 or write_idx >= num_waveforms:
                print(
                    f"  Generated {generated}/{num_waveforms}",
                    flush=True,
                )

        # Add placeholder SNR values
        rng = np.random.default_rng(seed=42)
        snr_vals = rng.uniform(5.0, 100.0, size=num_waveforms)
        pg.create_dataset("snr", data=snr_vals)
        ifo_snrs = np.column_stack([
            snr_vals * rng.uniform(0.4, 0.7, size=num_waveforms),
            snr_vals * rng.uniform(0.4, 0.7, size=num_waveforms),
        ])
        pg.create_dataset("ifo_snrs", data=ifo_snrs)

    size_mb = os.path.getsize(output_path) / (1024 * 1024)
    print(f"  Written: {output_path} ({num_waveforms} waveforms, "
          f"{size_mb:.0f} MB)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--num-waveforms", type=int, required=True)
    parser.add_argument("--sample-rate", type=int, default=2048)
    parser.add_argument("--duration", type=float, default=90.0)
    parser.add_argument("--f-min", type=float, default=20.0)
    parser.add_argument("--f-ref", type=float, default=40.0)
    parser.add_argument("--right-pad", type=float, default=0.05)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument(
        "--fixed-distance", type=float, default=None,
        help="Fixed distance in Mpc for all waveforms (e.g. 100)"
    )
    parser.add_argument(
        "--use-bns-config-priors", action="store_true", default=False,
        help="Use BNS priors from GWDatasetGeneration config_BNS.yaml: "
             "mass_1 Triangular[1.0, 2.5], mass_2 Uniform[1.0, m1], "
             "zero spin"
    )
    parser.add_argument(
        "--stratify-chirp-mass", action="store_true", default=False,
        help="Stratify sampling by chirp mass: divide the chirp mass "
             "range into equal bins and generate equal waveforms per bin. "
             "Ensures uniform parameter space coverage for SVD basis."
    )
    parser.add_argument(
        "--n-strata", type=int, default=20,
        help="Number of chirp mass bins for stratification (default: 20)"
    )
    args = parser.parse_args()

    if args.device is None:
        args.device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Generating {args.num_waveforms} BNS waveforms on {args.device}")
    print(f"Duration: {args.duration}s, Sample rate: {args.sample_rate} Hz")
    if args.fixed_distance is not None:
        print(f"Fixed distance: {args.fixed_distance} Mpc")
    if args.use_bns_config_priors:
        print("Using BNS config priors (config_BNS.yaml)")
    if args.stratify_chirp_mass:
        print(f"Stratifying by chirp mass ({args.n_strata} bins)")

    t0 = time.time()
    generate_and_write(
        args.output, args.num_waveforms, args.sample_rate,
        args.duration, args.f_min, args.f_ref, args.right_pad,
        args.device, args.batch_size,
        fixed_distance=args.fixed_distance,
        use_bns_config_priors=args.use_bns_config_priors,
        stratify_chirp_mass=args.stratify_chirp_mass,
        n_strata=args.n_strata,
    )
    print(f"Total time: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
