#!/usr/bin/env python3
"""
AACR GENIE -> OncoKB full genomic-coordinate annotation pipeline
================================================================

This script reproduces the complete workflow used for the AACR GENIE cohort:

1. Read raw GENIE mutation data:
      data_mutations_extended.txt

2. Read raw GENIE clinical sample data:
      data_clinical_sample.txt

3. Create the OncoKB clinical mapping:
      SAMPLE_ID / Sample Identifier -> SAMPLE_ID
      ONCOTREE_CODE / Oncotree Code  -> ONCOTREE_CODE

4. QC:
   - confirm required mutation columns exist
   - confirm required genomic-coordinate fields are complete
   - confirm NCBI_Build is GRCh37
   - confirm each sample has one OncoTree code
   - confirm every mutation sample has an OncoTree code

5. Deduplicate the full mutation dataset to unique:
      genomic variant + ONCOTREE_CODE

   Exact deduplication key:
      NCBI_Build
      Chromosome
      Start_Position
      End_Position
      Reference_Allele
      Tumor_Seq_Allele1
      Tumor_Seq_Allele2
      ONCOTREE_CODE

6. Split the deduplicated dataset into chunks.

7. Run the official OncoKB MafAnnotator.py using:
      -q Genomic_Change

   Features:
   - parallel chunk processing
   - retries failed chunks
   - .done markers
   - resumable runs
   - completed chunks are skipped on rerun

8. Combine all annotated chunk outputs.

9. Merge only the OncoKB-added columns back onto the ORIGINAL
   full GENIE mutation dataset.

10. Save:
      GENIE_full_mutations_OncoKB.txt

11. Build and save a sample-level summary:
      GENIE_sample_level_OncoKB_summary.txt

The workflow uses genomic coordinates throughout. It does NOT split variants
according to HGVSp or HGVSp_Short.

----------------------------------------------------------------
REQUIREMENTS
----------------------------------------------------------------
Python packages:
    pandas

Official OncoKB annotator repository:
    https://github.com/oncokb/oncokb-annotator

Before running, set the OncoKB token in the shell:
    export ONCOKB_TOKEN="YOUR_TOKEN"

Example run from the Full Cohort directory:
    python3 run_genie_oncokb_full_pipeline.py

Resume after interruption:
    Run the exact same command again.
    Completed chunks are detected by .done files and skipped.

----------------------------------------------------------------
DEFAULT DIRECTORY LAYOUT
----------------------------------------------------------------

Full Cohort/
├── data_mutations_extended.txt
├── data_clinical_sample.txt
├── run_genie_oncokb_full_pipeline.py
└── oncokb-annotator/
    └── MafAnnotator.py

The script creates:
    GENIE_OncoKB_clinical.txt
    GENIE_unique_variant_oncotree_input.txt
    oncokb_chunks/
    oncokb_chunk_outputs/
    oncokb_chunk_logs/
    GENIE_unique_variant_oncotree_OncoKB_ALL.txt
    GENIE_full_mutations_OncoKB.txt
    GENIE_sample_level_OncoKB_summary.txt
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd


# ============================================================
# CONSTANTS
# ============================================================

GENOMIC_KEY = [
    "NCBI_Build",
    "Chromosome",
    "Start_Position",
    "End_Position",
    "Reference_Allele",
    "Tumor_Seq_Allele1",
    "Tumor_Seq_Allele2",
]

TUMOR_SPECIFIC_KEY = GENOMIC_KEY + ["ONCOTREE_CODE"]

REQUIRED_MUTATION_COLUMNS = [
    "Hugo_Symbol",
    "NCBI_Build",
    "Chromosome",
    "Start_Position",
    "End_Position",
    "Reference_Allele",
    "Tumor_Seq_Allele1",
    "Tumor_Seq_Allele2",
    "Tumor_Sample_Barcode",
    "Mutation_Status",
]

REQUIRED_GENOMIC_FIELDS = [
    "Chromosome",
    "Start_Position",
    "End_Position",
    "Reference_Allele",
    "Tumor_Seq_Allele2",
]

SENSITIVE_RANK = {
    "LEVEL_1": 1,
    "LEVEL_2": 2,
    "LEVEL_3A": 3,
    "LEVEL_3B": 4,
    "LEVEL_4": 5,
}

RESISTANCE_RANK = {
    "LEVEL_R1": 1,
    "LEVEL_R2": 2,
}


# ============================================================
# COMMAND-LINE ARGUMENTS
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Run AACR GENIE genomic-coordinate OncoKB annotation."
    )

    parser.add_argument(
        "--project-dir",
        default=".",
        help="Full Cohort directory. Default: current directory",
    )

    parser.add_argument(
        "--mutation-file",
        default="data_mutations_extended.txt",
        help="Raw GENIE mutation file name.",
    )

    parser.add_argument(
        "--clinical-file",
        default="data_clinical_sample.txt",
        help="Raw GENIE clinical sample file name.",
    )

    parser.add_argument(
        "--annotator-dir",
        default="oncokb-annotator",
        help="Directory containing MafAnnotator.py.",
    )

    parser.add_argument(
        "--chunk-size",
        type=int,
        default=5000,
        help="Rows per OncoKB chunk. Default: 5000",
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=6,
        help="Parallel OncoKB chunk jobs. Default: 6",
    )

    parser.add_argument(
        "--retries",
        type=int,
        default=5,
        help="Maximum attempts per failed chunk. Default: 5",
    )

    parser.add_argument(
        "--skip-annotation",
        action="store_true",
        help=(
            "Do not launch OncoKB jobs. Useful if all chunks were "
            "already annotated and you only want combine/merge/summary."
        ),
    )

    return parser.parse_args()


# ============================================================
# GENERAL HELPERS
# ============================================================

def require_file(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")


def get_token() -> str:
    token = os.environ.get("ONCOKB_TOKEN", "").strip()

    if not token:
        raise RuntimeError(
            "\nONCOKB_TOKEN is not set.\n\n"
            'Set it in your terminal first:\n'
            '    export ONCOKB_TOKEN="YOUR_TOKEN"\n'
        )

    return token


def is_blank(series: pd.Series) -> pd.Series:
    result = series.isna()

    if (
        pd.api.types.is_object_dtype(series.dtype)
        or pd.api.types.is_string_dtype(series.dtype)
    ):
        result = result | series.astype("string").str.strip().eq("")

    return result


def read_header(path: Path) -> list[str]:
    return pd.read_csv(
        path,
        sep="\t",
        nrows=0,
        comment="#",
    ).columns.tolist()


# ============================================================
# STEP 1: CREATE ONCOKB CLINICAL FILE
# ============================================================

def create_clinical_oncokb(
    raw_clinical_file: Path,
    clinical_oncokb_file: Path,
) -> pd.DataFrame:

    print("\n" + "=" * 70)
    print("STEP 1: Prepare clinical OncoTree file")
    print("=" * 70)

    require_file(raw_clinical_file)

    clinical = pd.read_csv(
        raw_clinical_file,
        sep="\t",
        comment="#",
        dtype=str,
        low_memory=False,
    )

    # Support both common GENIE clinical formats.
    # Standard cBioPortal/GENIE releases usually use SAMPLE_ID / ONCOTREE_CODE,
    # while some exported/processed tables use human-readable column names.
    standard_cols = {"SAMPLE_ID", "ONCOTREE_CODE"}
    readable_cols = {"Sample Identifier", "Oncotree Code"}

    if standard_cols.issubset(clinical.columns):
        print("Detected standard GENIE clinical columns: SAMPLE_ID / ONCOTREE_CODE")
        clinical_oncokb = clinical[["SAMPLE_ID", "ONCOTREE_CODE"]].copy()

    elif readable_cols.issubset(clinical.columns):
        print("Detected human-readable clinical columns: Sample Identifier / Oncotree Code")
        clinical_oncokb = (
            clinical[["Sample Identifier", "Oncotree Code"]]
            .rename(
                columns={
                    "Sample Identifier": "SAMPLE_ID",
                    "Oncotree Code": "ONCOTREE_CODE",
                }
            )
            .copy()
        )

    else:
        raise ValueError(
            "Could not identify sample/OncoTree columns. Expected either "
            "SAMPLE_ID + ONCOTREE_CODE or Sample Identifier + Oncotree Code. "
            f"Available columns: {clinical.columns.tolist()}"
        )

    clinical_oncokb["SAMPLE_ID"] = (
        clinical_oncokb["SAMPLE_ID"]
        .astype("string")
        .str.strip()
    )

    clinical_oncokb["ONCOTREE_CODE"] = (
        clinical_oncokb["ONCOTREE_CODE"]
        .astype("string")
        .str.strip()
    )

    n_missing_sample = int(
        is_blank(clinical_oncokb["SAMPLE_ID"]).sum()
    )

    n_missing_oncotree = int(
        is_blank(clinical_oncokb["ONCOTREE_CODE"]).sum()
    )

    print(f"Missing SAMPLE_ID: {n_missing_sample:,}")
    print(f"Missing ONCOTREE_CODE: {n_missing_oncotree:,}")

    if n_missing_sample > 0:
        raise ValueError("Clinical file contains missing SAMPLE_ID values.")

    # UNKNOWN is a valid literal category and is retained.
    if n_missing_oncotree > 0:
        raise ValueError(
            "Clinical file contains truly blank/missing ONCOTREE_CODE values."
        )

    clinical_oncokb = clinical_oncokb.drop_duplicates()

    conflicts = (
        clinical_oncokb
        .groupby("SAMPLE_ID", dropna=False)["ONCOTREE_CODE"]
        .nunique(dropna=False)
    )

    n_conflicts = int((conflicts > 1).sum())

    print(
        "Samples with conflicting OncoTree codes: "
        f"{n_conflicts:,}"
    )

    if n_conflicts > 0:
        examples = conflicts[conflicts > 1].index.tolist()[:20]
        raise ValueError(
            "Some samples have more than one ONCOTREE_CODE. "
            f"Examples: {examples}"
        )

    clinical_oncokb = (
        clinical_oncokb
        .drop_duplicates("SAMPLE_ID")
        .reset_index(drop=True)
    )

    clinical_oncokb.to_csv(
        clinical_oncokb_file,
        sep="\t",
        index=False,
    )

    print(
        f"Unique clinical samples: "
        f"{clinical_oncokb['SAMPLE_ID'].nunique():,}"
    )

    print(f"Saved: {clinical_oncokb_file}")

    return clinical_oncokb


# ============================================================
# STEP 2: MUTATION QC + DEDUPLICATED ONCOKB INPUT
# ============================================================

def prepare_unique_oncokb_input(
    mutation_file: Path,
    clinical_oncokb: pd.DataFrame,
    unique_input_file: Path,
) -> pd.DataFrame:

    print("\n" + "=" * 70)
    print("STEP 2: Mutation QC and deduplication")
    print("=" * 70)

    require_file(mutation_file)

    header = read_header(mutation_file)

    missing_cols = (
        set(REQUIRED_MUTATION_COLUMNS) - set(header)
    )

    if missing_cols:
        raise ValueError(
            "Mutation file is missing required columns: "
            + ", ".join(sorted(missing_cols))
        )

    mut = pd.read_csv(
        mutation_file,
        sep="\t",
        usecols=REQUIRED_MUTATION_COLUMNS,
        low_memory=False,
        dtype={
            "NCBI_Build": "string",
            "Chromosome": "string",
            "Start_Position": "string",
            "End_Position": "string",
            "Reference_Allele": "string",
            "Tumor_Seq_Allele1": "string",
            "Tumor_Seq_Allele2": "string",
            "Tumor_Sample_Barcode": "string",
        },
    )

    print(f"Total mutation rows: {len(mut):,}")

    # --------------------------------------------------------
    # Genome build
    # --------------------------------------------------------

    print("\nGenome build:")
    print(mut["NCBI_Build"].value_counts(dropna=False))

    builds = set(
        mut["NCBI_Build"]
        .dropna()
        .astype(str)
        .str.strip()
        .unique()
    )

    if builds != {"GRCh37"}:
        raise ValueError(
            f"Expected only GRCh37. Found: {sorted(builds)}"
        )

    # --------------------------------------------------------
    # Genomic coordinate completeness
    # --------------------------------------------------------

    print("\nMissing required genomic fields:")

    bad = False

    for col in REQUIRED_GENOMIC_FIELDS:
        n_missing = int(is_blank(mut[col]).sum())
        print(f"  {col}: {n_missing:,}")

        if n_missing > 0:
            bad = True

    if bad:
        raise ValueError(
            "One or more genomic fields required for "
            "Genomic_Change contain missing values."
        )

    # --------------------------------------------------------
    # Add OncoTree code
    # --------------------------------------------------------

    mut = mut.merge(
        clinical_oncokb,
        left_on="Tumor_Sample_Barcode",
        right_on="SAMPLE_ID",
        how="left",
        validate="many_to_one",
    )

    n_missing_oncotree = int(
        is_blank(mut["ONCOTREE_CODE"]).sum()
    )

    print(
        "\nMutation rows without an OncoTree code: "
        f"{n_missing_oncotree:,}"
    )

    if n_missing_oncotree > 0:
        raise ValueError(
            "Some mutation rows did not match a clinical OncoTree code."
        )

    mut = mut.drop(columns=["SAMPLE_ID"])

    # --------------------------------------------------------
    # Deduplicate
    # --------------------------------------------------------

    n_unique_genomic = (
        mut
        .drop_duplicates(subset=GENOMIC_KEY)
        .shape[0]
    )

    unique_oncokb = (
        mut
        .drop_duplicates(subset=TUMOR_SPECIFIC_KEY)
        .copy()
        .reset_index(drop=True)
    )

    print(
        f"Unique genomic variants: "
        f"{n_unique_genomic:,}"
    )

    print(
        "Unique genomic variant + OncoTree combinations: "
        f"{len(unique_oncokb):,}"
    )

    unique_oncokb.to_csv(
        unique_input_file,
        sep="\t",
        index=False,
    )

    print(f"Saved: {unique_input_file}")

    return unique_oncokb


# ============================================================
# STEP 3: CREATE CHUNKS
# ============================================================

def create_chunks(
    unique_df: pd.DataFrame,
    chunk_dir: Path,
    chunk_size: int,
) -> list[Path]:

    print("\n" + "=" * 70)
    print("STEP 3: Create chunks")
    print("=" * 70)

    chunk_dir.mkdir(parents=True, exist_ok=True)

    n = len(unique_df)
    n_chunks = (n + chunk_size - 1) // chunk_size

    print(f"Rows to annotate: {n:,}")
    print(f"Chunk size: {chunk_size:,}")
    print(f"Expected chunks: {n_chunks:,}")

    chunk_files = []

    for i, start in enumerate(
        range(0, n, chunk_size),
        start=1,
    ):
        end = min(start + chunk_size, n)

        path = chunk_dir / f"chunk_{i:04d}.txt"

        # If a valid chunk already exists, reuse it.
        if not path.exists() or path.stat().st_size == 0:
            unique_df.iloc[start:end].to_csv(
                path,
                sep="\t",
                index=False,
            )

        chunk_files.append(path)

    print(f"Chunks ready: {len(chunk_files):,}")
    print(f"Directory: {chunk_dir}")

    return chunk_files


# ============================================================
# STEP 4: RUN ONE ONCOKB CHUNK
# ============================================================

def annotate_one_chunk(
    chunk_path: Path,
    maf_annotator: Path,
    annotator_dir: Path,
    output_dir: Path,
    log_dir: Path,
    token: str,
    retries: int,
) -> tuple[str, bool, str]:

    base = chunk_path.stem

    output_path = (
        output_dir /
        f"{base}_OncoKB.txt"
    )

    done_path = (
        output_dir /
        f"{base}.done"
    )

    log_path = (
        log_dir /
        f"{base}.log"
    )

    # Resume support
    if (
        done_path.exists()
        and output_path.exists()
        and output_path.stat().st_size > 0
    ):
        return base, True, "already completed"

    for attempt in range(1, retries + 1):

        if output_path.exists():
            output_path.unlink()

        cmd = [
            sys.executable or "python3",
            str(maf_annotator),
            "-i",
            str(chunk_path),
            "-o",
            str(output_path),
            "-b",
            token,
            "-q",
            "Genomic_Change",
        ]

        with open(
            log_path,
            "w",
            encoding="utf-8",
        ) as log:

            log.write(
                f"{base} - attempt {attempt}\n"
            )
            log.flush()

            proc = subprocess.run(
                cmd,
                cwd=annotator_dir,
                stdout=log,
                stderr=subprocess.STDOUT,
                text=True,
            )

        success = (
            proc.returncode == 0
            and output_path.exists()
            and output_path.stat().st_size > 0
        )

        if success:
            done_path.touch()

            return (
                base,
                True,
                f"completed on attempt {attempt}",
            )

        if output_path.exists():
            output_path.unlink()

        if attempt < retries:
            # Same retry strategy used in the successful run.
            wait_seconds = attempt * 20
            time.sleep(wait_seconds)

    return (
        base,
        False,
        f"failed after {retries} attempts",
    )


# ============================================================
# STEP 5: PARALLEL ONCOKB ANNOTATION
# ============================================================

def annotate_all_chunks(
    chunk_files: list[Path],
    annotator_dir: Path,
    output_dir: Path,
    log_dir: Path,
    workers: int,
    retries: int,
):

    print("\n" + "=" * 70)
    print("STEP 4: Run OncoKB Genomic_Change annotation")
    print("=" * 70)

    maf_annotator = (
        annotator_dir /
        "MafAnnotator.py"
    )

    require_file(maf_annotator)

    token = get_token()

    output_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    print(f"Parallel workers: {workers}")
    print(f"Retries per failed chunk: {retries}")
    print("Query type: Genomic_Change")

    already_done = sum(
        1
        for _ in output_dir.glob("chunk_*.done")
    )

    print(
        f"Already completed: "
        f"{already_done:,}/{len(chunk_files):,}"
    )

    failures = []

    with ThreadPoolExecutor(
        max_workers=workers
    ) as executor:

        futures = {
            executor.submit(
                annotate_one_chunk,
                chunk,
                maf_annotator,
                annotator_dir,
                output_dir,
                log_dir,
                token,
                retries,
            ): chunk
            for chunk in chunk_files
        }

        for future in as_completed(futures):

            chunk = futures[future]

            try:
                base, ok, message = future.result()
            except Exception as exc:
                base = chunk.stem
                ok = False
                message = f"unexpected error: {exc}"

            if ok:
                print(f"[OK]   {base}: {message}")
            else:
                print(f"[FAIL] {base}: {message}")
                failures.append(base)

            n_done = sum(
                1
                for _ in output_dir.glob("chunk_*.done")
            )

            print(
                f"Progress: "
                f"{n_done:,}/{len(chunk_files):,}"
            )

    n_done = sum(
        1
        for _ in output_dir.glob("chunk_*.done")
    )

    print(
        f"\nCompleted chunks: "
        f"{n_done:,}/{len(chunk_files):,}"
    )

    if failures:
        print(
            "\nSome chunks are still incomplete. "
            "Run this same script again to retry them."
        )

        for x in failures:
            print(f"  {x}")

        raise RuntimeError(
            "OncoKB annotation is incomplete."
        )


# ============================================================
# STEP 6: COMBINE CHUNK OUTPUTS
# ============================================================

def combine_chunk_outputs(
    output_dir: Path,
    expected_chunks: int,
    combined_file: Path,
):

    print("\n" + "=" * 70)
    print("STEP 5: Combine OncoKB chunk outputs")
    print("=" * 70)

    files = sorted(
        output_dir.glob(
            "chunk_*_OncoKB.txt"
        )
    )

    done_files = sorted(
        output_dir.glob(
            "chunk_*.done"
        )
    )

    print(
        f"Annotated output files: "
        f"{len(files):,}"
    )

    print(
        f"Done markers: "
        f"{len(done_files):,}"
    )

    if len(files) != expected_chunks:
        raise RuntimeError(
            f"Expected {expected_chunks} annotated files, "
            f"found {len(files)}."
        )

    if len(done_files) != expected_chunks:
        raise RuntimeError(
            f"Expected {expected_chunks} done markers, "
            f"found {len(done_files)}."
        )

    with open(
        combined_file,
        "wb",
    ) as fout:

        for i, file in enumerate(files):

            with open(
                file,
                "rb",
            ) as fin:

                if i == 0:
                    # First file: retain header.
                    shutil.copyfileobj(
                        fin,
                        fout,
                    )

                else:
                    # Remaining files: skip header.
                    fin.readline()

                    shutil.copyfileobj(
                        fin,
                        fout,
                    )

    # Fast line-count check using Python.
    with open(
        combined_file,
        "rb",
    ) as f:
        n_lines = sum(1 for _ in f)

    expected_lines = None

    # Each output chunk contains its own header before combination.
    # After combination we expect annotation rows + one header.
    print(
        f"Combined file lines "
        f"(including header): "
        f"{n_lines:,}"
    )

    print(f"Saved: {combined_file}")


# ============================================================
# STEP 7: MERGE ONCOKB BACK TO FULL GENIE
# ============================================================

def merge_back_to_full_genie(
    mutation_file: Path,
    clinical_oncokb_file: Path,
    unique_input_file: Path,
    combined_annotated_file: Path,
    final_file: Path,
):

    print("\n" + "=" * 70)
    print("STEP 6: Merge OncoKB annotations back to full GENIE MAF")
    print("=" * 70)

    # --------------------------------------------------------
    # Read full original mutation file.
    # Force merge-key fields to strings so the original and
    # OncoKB files use identical key types.
    # --------------------------------------------------------

    print("Reading original GENIE mutation file...")

    mut = pd.read_csv(
        mutation_file,
        sep="\t",
        low_memory=False,
        dtype={
            "NCBI_Build": "string",
            "Chromosome": "string",
            "Start_Position": "string",
            "End_Position": "string",
            "Reference_Allele": "string",
            "Tumor_Seq_Allele1": "string",
            "Tumor_Seq_Allele2": "string",
            "Tumor_Sample_Barcode": "string",
        },
    )

    original_n = len(mut)

    print(
        f"Original mutation rows: "
        f"{original_n:,}"
    )

    # --------------------------------------------------------
    # Add OncoTree code to all original mutation rows.
    # --------------------------------------------------------

    clinical = pd.read_csv(
        clinical_oncokb_file,
        sep="\t",
        dtype="string",
        low_memory=False,
    )

    clinical = (
        clinical[
            ["SAMPLE_ID", "ONCOTREE_CODE"]
        ]
        .drop_duplicates()
    )

    conflicts = (
        clinical
        .groupby("SAMPLE_ID")["ONCOTREE_CODE"]
        .nunique(dropna=False)
    )

    n_conflicts = int(
        (conflicts > 1).sum()
    )

    if n_conflicts > 0:
        raise ValueError(
            "Clinical mapping contains conflicting OncoTree codes."
        )

    clinical = (
        clinical
        .drop_duplicates("SAMPLE_ID")
    )

    mut = mut.merge(
        clinical,
        left_on="Tumor_Sample_Barcode",
        right_on="SAMPLE_ID",
        how="left",
        validate="many_to_one",
    )

    mut = mut.drop(
        columns=["SAMPLE_ID"]
    )

    n_missing_oncotree = int(
        is_blank(mut["ONCOTREE_CODE"]).sum()
    )

    print(
        "Mutation rows missing ONCOTREE_CODE: "
        f"{n_missing_oncotree:,}"
    )

    if n_missing_oncotree > 0:
        raise ValueError(
            "Some original mutations have no OncoTree code."
        )

    # --------------------------------------------------------
    # Identify ONLY the columns added by OncoKB.
    # --------------------------------------------------------

    unique_header = read_header(
        unique_input_file
    )

    annotated_header = read_header(
        combined_annotated_file
    )

    oncokb_columns = [
        col
        for col in annotated_header
        if col not in unique_header
    ]

    print(
        f"OncoKB-added columns: "
        f"{len(oncokb_columns):,}"
    )

    for col in oncokb_columns:
        print(f"  {col}")

    # --------------------------------------------------------
    # Read annotation lookup table.
    # --------------------------------------------------------

    annotations = pd.read_csv(
        combined_annotated_file,
        sep="\t",
        usecols=TUMOR_SPECIFIC_KEY + oncokb_columns,
        low_memory=False,
        dtype={
            x: "string"
            for x in TUMOR_SPECIFIC_KEY
        },
    )

    print(
        "Annotated variant + OncoTree rows: "
        f"{len(annotations):,}"
    )

    duplicate_keys = int(
        annotations
        .duplicated(
            subset=TUMOR_SPECIFIC_KEY
        )
        .sum()
    )

    print(
        f"Duplicate annotation keys: "
        f"{duplicate_keys:,}"
    )

    if duplicate_keys > 0:
        raise ValueError(
            "Combined OncoKB output contains duplicate "
            "genomic variant + OncoTree keys."
        )

    # --------------------------------------------------------
    # Final many-to-one merge.
    # --------------------------------------------------------

    print(
        "Merging OncoKB annotations onto full GENIE data..."
    )

    final = mut.merge(
        annotations,
        on=TUMOR_SPECIFIC_KEY,
        how="left",
        validate="many_to_one",
    )

    print("\n" + "=" * 35)
    print("FINAL QC")
    print("=" * 35)

    print(
        f"Original rows: "
        f"{original_n:,}"
    )

    print(
        f"Final rows:    "
        f"{len(final):,}"
    )

    if len(final) != original_n:
        raise ValueError(
            "Row count changed during the final merge."
        )

    for check_col in [
        "GENE_IN_ONCOKB",
        "VARIANT_IN_ONCOKB",
        "ONCOGENIC",
        "ONCOKB_HUGO_SYMBOL",
        "ONCOKB_PROTEIN_CHANGE",
    ]:
        if check_col in final.columns:
            n_nonmissing = int(
                final[check_col]
                .notna()
                .sum()
            )

            print(
                f"{check_col} non-missing: "
                f"{n_nonmissing:,}"
            )

    final.to_csv(
        final_file,
        sep="\t",
        index=False,
    )

    print(
        f"\nFinal file saved: "
        f"{final_file}"
    )

    print(
        f"Final rows: "
        f"{len(final):,}"
    )

    print(
        f"Final columns: "
        f"{len(final.columns):,}"
    )

    return final


# ============================================================
# STEP 8: SAMPLE-LEVEL ONCOKB SUMMARY
# ============================================================

# ============================================================
# STEP 8: MUTATION-LEVEL ONCOKB SUMMARY
# ============================================================

def create_annotation_summary(final_file: Path, summary_file: Path):
    print("\n" + "=" * 70)
    print("STEP 7: Mutation-level OncoKB annotation summary")
    print("=" * 70)

    wanted = [
        "GENE_IN_ONCOKB",
        "VARIANT_IN_ONCOKB",
        "ONCOGENIC",
        "MUTATION_EFFECT",
        "HIGHEST_LEVEL",
        "HIGHEST_SENSITIVE_LEVEL",
        "HIGHEST_RESISTANCE_LEVEL",
    ]

    header = read_header(final_file)
    cols = [c for c in wanted if c in header]

    df = pd.read_csv(
        final_file,
        sep="\t",
        usecols=cols,
        low_memory=False,
    )

    lines = [f"Mutation rows: {len(df):,}"]

    for col in cols:
        lines.append("")
        lines.append("=" * 60)
        lines.append(col)
        lines.append("=" * 60)
        counts = df[col].value_counts(dropna=False)
        for value, count in counts.items():
            lines.append(f"{value}\t{count}")

    summary_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved: {summary_file}")


# ============================================================
# STEP 9: SAMPLE-LEVEL ONCOKB SUMMARY
# ============================================================

def best_sensitive(series):
    values = [
        v
        for v in series.dropna()
        if v in SENSITIVE_RANK
    ]

    if not values:
        return pd.NA

    return min(
        values,
        key=lambda x: SENSITIVE_RANK[x],
    )


def best_resistance(series):
    values = [
        v
        for v in series.dropna()
        if v in RESISTANCE_RANK
    ]

    if not values:
        return pd.NA

    return min(
        values,
        key=lambda x: RESISTANCE_RANK[x],
    )


def create_sample_summary(
    final_file: Path,
    sample_summary_file: Path,
):

    print("\n" + "=" * 70)
    print("STEP 7: Create sample-level OncoKB summary")
    print("=" * 70)

    cols = [
        "Tumor_Sample_Barcode",
        "Hugo_Symbol",
        "HGVSp_Short",
        "ONCOTREE_CODE",
        "ONCOGENIC",
        "HIGHEST_LEVEL",
        "HIGHEST_SENSITIVE_LEVEL",
        "HIGHEST_RESISTANCE_LEVEL",
    ]

    header = read_header(
        final_file
    )

    usecols = [
        col
        for col in cols
        if col in header
    ]

    required = {
        "Tumor_Sample_Barcode",
        "Hugo_Symbol",
        "ONCOTREE_CODE",
        "ONCOGENIC",
        "HIGHEST_SENSITIVE_LEVEL",
        "HIGHEST_RESISTANCE_LEVEL",
    }

    missing = required - set(usecols)

    if missing:
        raise ValueError(
            "Final file is missing columns needed for "
            "sample summary: "
            + ", ".join(sorted(missing))
        )

    print("Reading annotated GENIE data...")

    df = pd.read_csv(
        final_file,
        sep="\t",
        usecols=usecols,
        low_memory=False,
    )

    print(
        f"Mutation rows: "
        f"{len(df):,}"
    )

    print(
        f"Unique samples: "
        f"{df['Tumor_Sample_Barcode'].nunique():,}"
    )

    # Oncogenic definition used in the completed analysis.
    df["IS_ONCOGENIC"] = (
        df["ONCOGENIC"]
        .isin(
            [
                "Oncogenic",
                "Likely Oncogenic",
            ]
        )
    )

    # Broad therapeutic annotation definition:
    # any non-missing sensitive/resistance evidence level.
    df["HAS_SENSITIVE_LEVEL"] = (
        df["HIGHEST_SENSITIVE_LEVEL"]
        .notna()
    )

    df["HAS_RESISTANCE_LEVEL"] = (
        df["HIGHEST_RESISTANCE_LEVEL"]
        .notna()
    )

    sample_summary = (
        df
        .groupby(
            "Tumor_Sample_Barcode",
            as_index=False,
        )
        .agg(
            ONCOTREE_CODE=(
                "ONCOTREE_CODE",
                "first",
            ),

            N_MUTATIONS=(
                "Hugo_Symbol",
                "size",
            ),

            N_ONCOGENIC=(
                "IS_ONCOGENIC",
                "sum",
            ),

            ANY_ONCOGENIC=(
                "IS_ONCOGENIC",
                "any",
            ),

            ANY_SENSITIVE=(
                "HAS_SENSITIVE_LEVEL",
                "any",
            ),

            ANY_RESISTANCE=(
                "HAS_RESISTANCE_LEVEL",
                "any",
            ),

            HIGHEST_SENSITIVE_LEVEL=(
                "HIGHEST_SENSITIVE_LEVEL",
                best_sensitive,
            ),

            HIGHEST_RESISTANCE_LEVEL=(
                "HIGHEST_RESISTANCE_LEVEL",
                best_resistance,
            ),
        )
    )

    sample_summary.to_csv(
        sample_summary_file,
        sep="\t",
        index=False,
    )

    print(
        f"\nSample-level file saved: "
        f"{sample_summary_file}"
    )

    print(
        f"Rows: "
        f"{len(sample_summary):,}"
    )

    print("\nSAMPLE-LEVEL RESULTS")

    print("\nAny oncogenic alteration:")
    print(
        sample_summary[
            "ANY_ONCOGENIC"
        ].value_counts(
            dropna=False
        )
    )

    print(
        "\nAny sensitive therapeutic alteration:"
    )
    print(
        sample_summary[
            "ANY_SENSITIVE"
        ].value_counts(
            dropna=False
        )
    )

    print("\nHighest sensitive level:")
    print(
        sample_summary[
            "HIGHEST_SENSITIVE_LEVEL"
        ].value_counts(
            dropna=False
        )
    )

    print("\nAny resistance alteration:")
    print(
        sample_summary[
            "ANY_RESISTANCE"
        ].value_counts(
            dropna=False
        )
    )

    print("\nHighest resistance level:")
    print(
        sample_summary[
            "HIGHEST_RESISTANCE_LEVEL"
        ].value_counts(
            dropna=False
        )
    )




# ============================================================
# FINAL STEP: RETAIN ONCOGENIC / LIKELY ONCOGENIC VARIANTS
# ============================================================

def filter_oncogenic_variants(final_file: Path, filtered_file: Path):
    """
    Retain only variants classified by OncoKB as:
      - Oncogenic
      - Likely Oncogenic

    The complete annotated mutation file is left unchanged.
    """
    print("\n" + "=" * 70)
    print("FINAL STEP: Filter OncoKB oncogenic variants")
    print("=" * 70)

    df = pd.read_csv(
        final_file,
        sep="\t",
        low_memory=False,
    )

    if "ONCOGENIC" not in df.columns:
        raise ValueError(
            "The annotated mutation file does not contain an ONCOGENIC column."
        )

    keep = df["ONCOGENIC"].isin(
        ["Oncogenic", "Likely Oncogenic"]
    )

    filtered = df.loc[keep].copy()

    print(f"Annotated mutation rows: {len(df):,}")
    print(f"Oncogenic/Likely Oncogenic rows: {len(filtered):,}")

    if "Tumor_Sample_Barcode" in filtered.columns:
        print(
            "Samples with >=1 retained mutation: "
            f"{filtered['Tumor_Sample_Barcode'].nunique():,}"
        )

    filtered.to_csv(
        filtered_file,
        sep="\t",
        index=False,
    )

    print(f"Saved: {filtered_file}")


# ============================================================
# MAIN
# ============================================================

def main():

    args = parse_args()

    project_dir = (
        Path(args.project_dir)
        .expanduser()
        .resolve()
    )

    mutation_file = (
        project_dir /
        args.mutation_file
    )

    raw_clinical_file = (
        project_dir /
        args.clinical_file
    )

    annotator_dir = Path(
        args.annotator_dir
    )

    if not annotator_dir.is_absolute():
        annotator_dir = (
            project_dir /
            annotator_dir
        )

    annotator_dir = annotator_dir.resolve()

    # Output paths
    clinical_oncokb_file = (
        project_dir /
        "GENIE_OncoKB_clinical.txt"
    )

    unique_input_file = (
        project_dir /
        "GENIE_unique_variant_oncotree_input.txt"
    )

    chunk_dir = (
        project_dir /
        "oncokb_chunks"
    )

    chunk_output_dir = (
        project_dir /
        "oncokb_chunk_outputs"
    )

    chunk_log_dir = (
        project_dir /
        "oncokb_chunk_logs"
    )

    combined_file = (
        project_dir /
        "GENIE_unique_variant_oncotree_OncoKB_ALL.txt"
    )

    final_file = (
        project_dir /
        "GENIE_full_mutations_OncoKB.txt"
    )

    filtered_oncogenic_file = (
        project_dir /
        "GENIE_full_mutations_OncoKB_oncogenic_only.txt"
    )

    annotation_summary_file = (
        project_dir /
        "GENIE_OncoKB_annotation_summary.txt"
    )

    sample_summary_file = (
        project_dir /
        "GENIE_sample_level_OncoKB_summary.txt"
    )

    print("\nAACR GENIE -> OncoKB full pipeline")
    print(f"Project directory: {project_dir}")
    print(f"Mutation file: {mutation_file}")
    print(f"Clinical file: {raw_clinical_file}")
    print(f"OncoKB annotator: {annotator_dir}")
    print(f"Chunk size: {args.chunk_size:,}")
    print(f"Parallel workers: {args.workers}")
    print(f"Retries: {args.retries}")

    # 1. Clinical mapping
    clinical_oncokb = (
        create_clinical_oncokb(
            raw_clinical_file,
            clinical_oncokb_file,
        )
    )

    # 2. Mutation QC + deduplicated input
    unique_df = (
        prepare_unique_oncokb_input(
            mutation_file,
            clinical_oncokb,
            unique_input_file,
        )
    )

    # 3. Chunks
    chunk_files = (
        create_chunks(
            unique_df,
            chunk_dir,
            args.chunk_size,
        )
    )

    # 4. OncoKB annotation
    if not args.skip_annotation:
        annotate_all_chunks(
            chunk_files,
            annotator_dir,
            chunk_output_dir,
            chunk_log_dir,
            args.workers,
            args.retries,
        )
    else:
        print(
            "\nSkipping annotation because "
            "--skip-annotation was specified."
        )

    # 5. Combine outputs
    combine_chunk_outputs(
        chunk_output_dir,
        len(chunk_files),
        combined_file,
    )

    # 6. Merge back to full GENIE
    merge_back_to_full_genie(
        mutation_file,
        clinical_oncokb_file,
        unique_input_file,
        combined_file,
        final_file,
    )

    # 7. Retain Oncogenic / Likely Oncogenic variants
    filter_oncogenic_variants(
        final_file,
        filtered_oncogenic_file,
    )

    # 8. Mutation-level annotation summary
    create_annotation_summary(
        final_file,
        annotation_summary_file,
    )

    # 8. Sample-level summary
    create_sample_summary(
        final_file,
        sample_summary_file,
    )

    print("\n" + "=" * 70)
    print("ALL STEPS COMPLETE")
    print("=" * 70)

    print("\nMain saved outputs:")
    print(f"1. {clinical_oncokb_file}")
    print(f"2. {unique_input_file}")
    print(f"3. {combined_file}")
    print(f"4. {final_file}")
    print(f"5. {annotation_summary_file}")
    print(f"6. {sample_summary_file}")
    print(f"7. {filtered_oncogenic_file}")


if __name__ == "__main__":
    main()
