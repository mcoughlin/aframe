#!/usr/bin/env python
"""
Fetch LIGO background strain from GWOSC for BNS training.

Queries GWOSC for available data file URLs, downloads them directly,
and converts to the HDF5 format expected by aframe.

Usage:
    python scripts/fetch_background.py \
        --output-dir /fred/oz480/mcoughli/data/bns \
        --num-segments 16 \
        --sample-rate 2048
"""

import argparse
import os
import re
import tempfile

import h5py
import numpy as np


def find_gwosc_files(ifo, gps_start, gps_end):
    """Query GWOSC for available data file URLs in a time range.

    Returns list of (gps_start, duration, url) tuples sorted by GPS time.
    """
    from gwosc.locate import get_urls

    urls = get_urls(ifo, gps_start, gps_end)
    files = []
    for url in urls:
        m = re.search(r"-(\d+)-(\d+)\.hdf5", url)
        if m:
            files.append((int(m.group(1)), int(m.group(2)), url))
    files.sort()
    return files


def find_contiguous_files(files, num_needed):
    """Find the longest contiguous run of files and return up to num_needed."""
    if not files:
        return []

    best_run = []
    current_run = [files[0]]

    for i in range(1, len(files)):
        prev_end = files[i - 1][0] + files[i - 1][1]
        if files[i][0] == prev_end:
            current_run.append(files[i])
        else:
            if len(current_run) > len(best_run):
                best_run = current_run
            current_run = [files[i]]
    if len(current_run) > len(best_run):
        best_run = current_run

    return best_run[:num_needed]


def download_and_extract_strain(url, ifo, sample_rate):
    """Download a GWOSC HDF5 file and extract strain data."""
    import urllib.request

    with tempfile.NamedTemporaryFile(suffix=".hdf5", delete=False) as tmp:
        tmp_path = tmp.name

    try:
        urllib.request.urlretrieve(url, tmp_path)
        with h5py.File(tmp_path, "r") as f:
            # GWOSC HDF5 format: strain/Strain dataset
            strain = f["strain"]["Strain"][:]
            native_sr = int(1.0 / f["strain"]["Strain"].attrs["Xspacing"])

            if native_sr != sample_rate:
                # Resample by decimation (native is 4096Hz, target 2048Hz)
                factor = native_sr // sample_rate
                if factor > 1:
                    strain = strain[::factor]
                else:
                    raise ValueError(
                        f"Cannot resample from {native_sr} to {sample_rate}"
                    )
        return strain.astype(np.float32)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def main():
    parser = argparse.ArgumentParser(
        description="Fetch LIGO background strain from GWOSC"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="/fred/oz480/mcoughli/data/bns",
    )
    parser.add_argument(
        "--sample-rate",
        type=int,
        default=2048,
    )
    parser.add_argument(
        "--ifos",
        nargs="+",
        default=["H1", "L1"],
    )
    parser.add_argument(
        "--gps-start",
        type=int,
        default=1377000000,
        help="GPS start for searching available data (O4a Oct 2023)",
    )
    parser.add_argument(
        "--gps-end",
        type=int,
        default=1377200000,
        help="GPS end for searching available data",
    )
    parser.add_argument(
        "--num-segments",
        type=int,
        default=16,
        help="Number of 4096s segments to fetch",
    )
    args = parser.parse_args()

    bg_dir = os.path.join(args.output_dir, "background")
    os.makedirs(bg_dir, exist_ok=True)

    # Find available files for each IFO
    ifo_files = {}
    for ifo in args.ifos:
        print(f"Querying GWOSC for {ifo} data files "
              f"in [{args.gps_start}, {args.gps_end}]...")
        ifo_files[ifo] = find_gwosc_files(ifo, args.gps_start, args.gps_end)
        print(f"  Found {len(ifo_files[ifo])} files for {ifo}")

    # Find GPS starts common to all IFOs
    all_starts = None
    for ifo in args.ifos:
        starts = {f[0] for f in ifo_files[ifo]}
        all_starts = starts if all_starts is None else all_starts & starts

    # Filter reference IFO files to only those with all IFOs present
    ref_ifo = args.ifos[0]
    common_files = [f for f in ifo_files[ref_ifo] if f[0] in all_starts]
    print(f"\nFiles with data for all IFOs: {len(common_files)}")

    # Select contiguous segments from common files
    selected = find_contiguous_files(common_files, args.num_segments)
    print(f"\nSelected {len(selected)} contiguous 4096s segments")
    if selected:
        print(f"  GPS range: {selected[0][0]} - "
              f"{selected[-1][0] + selected[-1][1]}")
        total_s = sum(f[1] for f in selected)
        print(f"  Total duration: {total_s}s ({total_s / 3600:.1f}h)")

    # Build lookup of (gps_start -> url) for each IFO
    ifo_url_map = {}
    for ifo in args.ifos:
        ifo_url_map[ifo] = {f[0]: f[2] for f in ifo_files[ifo]}

    fetched = 0
    for idx, (gps_start, duration, ref_url) in enumerate(selected):
        gps_end = gps_start + duration
        fname = os.path.join(
            bg_dir, f"background-{gps_start}-{duration}.hdf5"
        )

        if os.path.exists(fname):
            print(f"Skipping {fname} (already exists)")
            fetched += 1
            continue

        print(f"\nFetching segment {idx + 1}/{len(selected)}: "
              f"GPS {gps_start}-{gps_end} ({duration}s)")

        try:
            with h5py.File(fname, "w") as f:
                for ifo in args.ifos:
                    url = ifo_url_map[ifo].get(gps_start)
                    if url is None:
                        # Try to find the URL for this IFO at this GPS time
                        ifo_seg_files = find_gwosc_files(
                            ifo, gps_start, gps_end
                        )
                        if ifo_seg_files:
                            url = ifo_seg_files[0][2]
                        else:
                            raise ValueError(
                                f"No data for {ifo} at GPS {gps_start}"
                            )

                    print(f"  Downloading {ifo}...")
                    strain = download_and_extract_strain(
                        url, ifo, args.sample_rate
                    )
                    dset = f.create_dataset(ifo, data=strain)
                    dset.attrs["dx"] = 1.0 / args.sample_rate
                    dset.attrs["x0"] = float(gps_start)

            size_mb = os.path.getsize(fname) / (1024 * 1024)
            print(f"  Saved {fname} ({size_mb:.0f} MB)")
            fetched += 1
        except Exception as e:
            print(f"  ERROR: {e}")
            import traceback
            traceback.print_exc()
            if os.path.exists(fname):
                os.remove(fname)
            continue

    total_s = fetched * 4096
    print(f"\nDone: {fetched}/{len(selected)} segments fetched")
    print(f"Total: {total_s}s ({total_s / 3600:.1f}h) per IFO")
    print(f"Background dir: {bg_dir}")


if __name__ == "__main__":
    main()
