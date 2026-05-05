#!/usr/bin/env python3

import argparse
import shlex
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import jarque_bera, kurtosis, skew


TRAITS = [
    {
        "trait": "Body fat",
        "raw_col": "TOTAL_PERCENT_FAT",
        "irnt_col": "TOTAL_PERCENT_FAT_IRNT",
        "raw_file": "results/body_fat_pct_association/pheno_raw.tsv",
        "irnt_file": "results/body_fat_pct_association/pheno_irnt.tsv",
    },
    {
        "trait": "Blood TAG",
        "raw_col": "milli.labs_triglyceride_recent",
        "irnt_col": "milli.labs_triglyceride_recent",
        "raw_file": "results/chr3_193617202_G_A_grade1_20251015_163253/zygosity_raw/prepared/phenotypes_raw.tsv",
        "irnt_file": "results/chr3_193617202_G_A_grade1_20251015_163253/prepared/phenotypes.tsv",
    },
    {
        "trait": "Blood cholesterol",
        "raw_col": "milli.labs_cholesterol_totl_recent",
        "irnt_col": "milli.labs_cholesterol_totl_recent",
        "raw_file": "results/chr3_193617202_G_A_grade1_20251015_163253/zygosity_raw/prepared/phenotypes_raw.tsv",
        "irnt_file": "results/chr3_193617202_G_A_grade1_20251015_163253/prepared/phenotypes.tsv",
    },
    {
        "trait": "LDL",
        "raw_col": "milli.labs_ldl_cholesterol_recent",
        "irnt_col": "milli.labs_ldl_cholesterol_recent",
        "raw_file": "results/chr3_193617202_G_A_grade1_20251015_163253/zygosity_raw/prepared/phenotypes_raw.tsv",
        "irnt_file": "results/chr3_193617202_G_A_grade1_20251015_163253/prepared/phenotypes.tsv",
    },
    {
        "trait": "HDL",
        "raw_col": "milli.labs_hdl_cholesterol_recent",
        "irnt_col": "milli.labs_hdl_cholesterol_recent",
        "raw_file": "results/chr3_193617202_G_A_grade1_20251015_163253/zygosity_raw/prepared/phenotypes_raw.tsv",
        "irnt_file": "results/chr3_193617202_G_A_grade1_20251015_163253/prepared/phenotypes.tsv",
    },
]

MODEL_SPECS = [
    ("additive", ""),
    ("dominant", "dominant"),
    ("recessive", "recessive"),
    ("genotypic", "genotypic"),
]

MODEL_ORDER = ["additive", "dominant", "recessive", "2df"]
TRAIT_ORDER = ["Body fat", "Blood TAG", "Blood cholesterol", "LDL", "HDL"]
SKEW_THRESHOLD = 0.5
KURT_THRESHOLD = 1.0


def run_shell(cmd, cwd):
    shell_cmd = "module load plink2/012122 && " + " ".join(shlex.quote(x) for x in cmd)
    subprocess.run(
        ["/usr/bin/bash", "-lc", shell_cmd],
        check=True,
        cwd=cwd,
        capture_output=True,
        text=True,
    )


def bh_fdr(pvals):
    valid = pvals.notna()
    out = pd.Series(np.nan, index=pvals.index, dtype=float)
    if valid.sum() == 0:
        return out
    values = pvals.loc[valid].to_numpy(float)
    order = np.argsort(values)
    ranked = values[order]
    n_tests = len(ranked)
    adjusted = np.empty(n_tests, dtype=float)
    adjusted[-1] = ranked[-1]
    for i in range(n_tests - 2, -1, -1):
        adjusted[i] = min(adjusted[i + 1], ranked[i] * n_tests / (i + 1))
    restored = np.empty(n_tests, dtype=float)
    restored[order] = adjusted
    out.loc[valid] = restored
    return out


def project_paths(project_root, result_tag, covariate_adjusted_dir_name, unadjusted_dir_name):
    result_dir = project_root / "results" / result_tag
    adjusted_dir = result_dir / covariate_adjusted_dir_name
    crude_dir = result_dir / unadjusted_dir_name
    return {
        "project_root": project_root,
        "result_dir": result_dir,
        "pfile": result_dir / "prepared" / "variant",
        "covar_file": result_dir / "prepared" / "covariates.tsv",
        "adjusted_dir": adjusted_dir,
        "adjusted_plink_dir": adjusted_dir / "plink_runs",
        "crude_dir": crude_dir,
        "crude_plink_dir": crude_dir / "plink_runs",
        "genotype_prefix": adjusted_dir / "plink_runs" / "genotype_export",
    }


def load_covariates(covar_file):
    cov = pd.read_csv(covar_file, sep="\t")
    cov["IID"] = cov["IID"].astype(str)
    return cov


def covariate_names(covar_file):
    cols = pd.read_csv(covar_file, sep="\t", nrows=1).columns.tolist()
    return [col for col in cols if col != "IID"]


def load_trait_table(path, column):
    df = pd.read_csv(path, sep="\t")
    if "#IID" in df.columns:
        df = df.rename(columns={"#IID": "IID"})
    df["IID"] = df["IID"].astype(str)
    df[column] = pd.to_numeric(df[column], errors="coerce")
    df = df[df[column].notna()].copy()
    df = df[df[column] != -9].copy()
    return df[["IID", column]]


def residual_diagnostics(pheno_df, column, cov_df):
    merged = pheno_df.merge(cov_df, on="IID", how="inner")
    y = merged[column].to_numpy(float)
    x = merged.drop(columns=["IID", column]).to_numpy(float)
    x = np.column_stack([np.ones(len(x)), x])
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    resid = y - x @ beta
    return {
        "n": len(resid),
        "resid_skew": float(skew(resid, bias=False)),
        "resid_excess_kurtosis": float(kurtosis(resid, fisher=True, bias=False)),
        "jarque_bera_p": float(jarque_bera(resid).pvalue),
    }


def choose_scale(raw_diag):
    raw_ok = (
        abs(raw_diag["resid_skew"]) <= SKEW_THRESHOLD
        and abs(raw_diag["resid_excess_kurtosis"]) <= KURT_THRESHOLD
    )
    return "raw" if raw_ok else "irnt"


def build_decision_table(project_root, paths):
    cov = load_covariates(paths["covar_file"])
    rows = []
    for trait in TRAITS:
        raw_file = project_root / trait["raw_file"]
        irnt_file = project_root / trait["irnt_file"]
        raw_pheno = load_trait_table(raw_file, trait["raw_col"])
        irnt_pheno = load_trait_table(irnt_file, trait["irnt_col"])
        raw_diag = residual_diagnostics(raw_pheno, trait["raw_col"], cov)
        irnt_diag = residual_diagnostics(irnt_pheno, trait["irnt_col"], cov)
        selected_scale = choose_scale(raw_diag)
        rows.append(
            {
                "trait": trait["trait"],
                "raw_column": trait["raw_col"],
                "irnt_column": trait["irnt_col"],
                "raw_n": raw_diag["n"],
                "raw_resid_skew": raw_diag["resid_skew"],
                "raw_resid_excess_kurtosis": raw_diag["resid_excess_kurtosis"],
                "raw_jarque_bera_p": raw_diag["jarque_bera_p"],
                "irnt_n": irnt_diag["n"],
                "irnt_resid_skew": irnt_diag["resid_skew"],
                "irnt_resid_excess_kurtosis": irnt_diag["resid_excess_kurtosis"],
                "irnt_jarque_bera_p": irnt_diag["jarque_bera_p"],
                "selection_rule": "raw only if |residual skew|<=0.5 and |residual excess kurtosis|<=1.0",
                "selected_scale": selected_scale,
                "selected_column": trait["raw_col"] if selected_scale == "raw" else trait["irnt_col"],
                "selected_file": str(raw_file if selected_scale == "raw" else irnt_file),
            }
        )
    return pd.DataFrame(rows)


def run_plink_model(project_root, pfile, pheno_file, pheno_name, out_prefix, glm_mode, covar_file=None):
    glm_args = ["hide-covar"]
    if glm_mode:
        glm_args.append(glm_mode)
    cmd = [
        "plink2",
        "--pfile",
        str(pfile),
        "--pheno",
        str(pheno_file),
        "--pheno-name",
        pheno_name,
    ]
    if covar_file is None:
        cmd.extend(["--glm", *glm_args, "--out", str(out_prefix)])
    else:
        cmd.extend(
            [
                "--covar",
                str(covar_file),
                "--covar-name",
                *covariate_names(covar_file),
                "--covar-variance-standardize",
                "--glm",
                *glm_args,
                "--out",
                str(out_prefix),
            ]
        )
    run_shell(cmd, project_root)


def run_all_models(project_root, paths, decisions, adjusted, force_rerun):
    out_dir = paths["adjusted_dir"] if adjusted else paths["crude_dir"]
    plink_dir = paths["adjusted_plink_dir"] if adjusted else paths["crude_plink_dir"]
    covar_file = paths["covar_file"] if adjusted else None
    out_dir.mkdir(parents=True, exist_ok=True)
    plink_dir.mkdir(parents=True, exist_ok=True)
    for record in decisions.to_dict("records"):
        trait_slug = record["trait"].lower().replace(" ", "_")
        pheno_file = Path(record["selected_file"])
        pheno_name = record["selected_column"]
        for model_name, glm_mode in MODEL_SPECS:
            prefix = plink_dir / f"{trait_slug}_{record['selected_scale']}_{model_name}"
            glm_file = prefix.with_name(f"{prefix.name}.{pheno_name}.glm.linear")
            if glm_file.exists() and not force_rerun:
                continue
            run_plink_model(
                project_root=project_root,
                pfile=paths["pfile"],
                pheno_file=pheno_file,
                pheno_name=pheno_name,
                out_prefix=prefix,
                glm_mode=glm_mode,
                covar_file=covar_file,
            )


def collect_results(paths, decisions, adjusted):
    plink_dir = paths["adjusted_plink_dir"] if adjusted else paths["crude_plink_dir"]
    rows = []
    for record in decisions.to_dict("records"):
        trait_slug = record["trait"].lower().replace(" ", "_")
        column = record["selected_column"]
        add_df = pd.read_csv(plink_dir / f"{trait_slug}_{record['selected_scale']}_additive.{column}.glm.linear", sep=r"\s+")
        dom_df = pd.read_csv(plink_dir / f"{trait_slug}_{record['selected_scale']}_dominant.{column}.glm.linear", sep=r"\s+")
        rec_df = pd.read_csv(plink_dir / f"{trait_slug}_{record['selected_scale']}_recessive.{column}.glm.linear", sep=r"\s+")
        gen_df = pd.read_csv(plink_dir / f"{trait_slug}_{record['selected_scale']}_genotypic.{column}.glm.linear", sep=r"\s+")
        model_rows = {
            "additive": add_df.iloc[0],
            "dominant": dom_df.iloc[0],
            "recessive": rec_df.iloc[0],
            "2df": gen_df.loc[gen_df["TEST"] == "GENO_2DF"].iloc[0],
        }
        for model in MODEL_ORDER:
            row = model_rows[model]
            rows.append(
                {
                    "analysis": "adjusted" if adjusted else "crude",
                    "trait": record["trait"],
                    "scale_label": record["selected_scale"].upper(),
                    "selected_scale": record["selected_scale"],
                    "selected_column": column,
                    "model": model,
                    "effect": float(row["BETA"]) if "BETA" in row and pd.notna(row["BETA"]) else np.nan,
                    "se": float(row["SE"]) if "SE" in row and pd.notna(row["SE"]) else np.nan,
                    "p_value": float(row["P"]),
                    "obs_ct": int(row["OBS_CT"]),
                    "source_file": str(
                        plink_dir / f"{trait_slug}_{record['selected_scale']}_{'genotypic' if model == '2df' else model}.{column}.glm.linear"
                    ),
                }
            )
    results = pd.DataFrame(rows)
    results["bh_fdr_primary_set"] = bh_fdr(results["p_value"])
    return results


def export_genotypes(project_root, paths, force_rerun):
    raw_file = paths["genotype_prefix"].with_suffix(".raw")
    if raw_file.exists() and not force_rerun:
        return raw_file
    paths["adjusted_plink_dir"].mkdir(parents=True, exist_ok=True)
    cmd = [
        "plink2",
        "--pfile",
        str(paths["pfile"]),
        "--export",
        "A",
        "--out",
        str(paths["genotype_prefix"]),
    ]
    run_shell(cmd, project_root)
    return raw_file


def load_genotypes(raw_file):
    geno = pd.read_csv(raw_file, sep=r"\s+")
    variant_col = [c for c in geno.columns if "193617202" in c][0]
    parts = variant_col.split(":")
    ref = parts[2] if len(parts) == 4 else parts[3]
    alt = parts[3].split("_")[0] if len(parts) == 4 else parts[4].split("_")[0]
    counted = variant_col.split("_")[-1]
    out = geno[["IID", variant_col]].copy()
    out.columns = ["IID", "counted_dose"]
    out["IID"] = out["IID"].astype(str)
    out["counted_dose"] = pd.to_numeric(out["counted_dose"], errors="coerce")
    out["genotype_dose"] = out["counted_dose"] if counted == alt else 2 - out["counted_dose"]
    out["group"] = out["genotype_dose"].map({0: "GG", 1: "GA", 2: "AA"})
    out["genotype_label"] = out["group"].map({"GG": "G/G", "GA": "G/A", "AA": "A/A"})
    out["ref"] = ref
    out["alt"] = alt
    return out


def build_genotype_summary_tables(paths, decisions, raw_file):
    geno = load_genotypes(raw_file)
    covar = load_covariates(paths["covar_file"])
    covar_ids = set(covar["IID"])
    long_rows = []
    for record in decisions.to_dict("records"):
        ph = pd.read_csv(Path(record["selected_file"]), sep="\t")
        if "#IID" in ph.columns:
            ph = ph.rename(columns={"#IID": "IID"})
        ph["IID"] = ph["IID"].astype(str)
        column = record["selected_column"]
        ph[column] = pd.to_numeric(ph[column], errors="coerce")
        ph = ph[ph["IID"].isin(covar_ids)].copy()
        ph = ph[ph[column].notna()].copy()
        ph = ph[ph[column] != -9].copy()
        merged = ph[["IID", column]].merge(geno, on="IID", how="inner")
        ref = merged["ref"].iloc[0]
        alt = merged["alt"].iloc[0]
        for group in ["GG", "GA", "AA"]:
            values = merged.loc[merged["group"] == group, column]
            long_rows.append(
                {
                    "trait": record["trait"],
                    "selected_scale": record["selected_scale"].upper(),
                    "phenotype_column": column,
                    "ref": ref,
                    "alt": alt,
                    "group": group,
                    "genotype_label": {"GG": "G/G", "GA": "G/A", "AA": "A/A"}[group],
                    "count": int(values.count()),
                    "mean_value": float(values.mean()),
                    "sem": float(values.sem()),
                }
            )
    long_df = pd.DataFrame(long_rows)
    long_df["trait_order"] = long_df["trait"].map({trait: i for i, trait in enumerate(TRAIT_ORDER, start=1)})
    long_df["group_order"] = long_df["group"].map({"GG": 1, "GA": 2, "AA": 3})
    long_df = long_df.sort_values(["trait_order", "group_order"]).drop(columns=["trait_order", "group_order"])

    wide_rows = []
    for (trait, scale, pheno, ref, alt), sub in long_df.groupby(
        ["trait", "selected_scale", "phenotype_column", "ref", "alt"], sort=False
    ):
        row = {
            "trait": trait,
            "selected_scale": scale,
            "phenotype_column": pheno,
            "ref": ref,
            "alt": alt,
        }
        for group in ["GG", "GA", "AA"]:
            s = sub[sub["group"] == group].iloc[0]
            row[f"{group}_label"] = s["genotype_label"]
            row[f"{group}_count"] = int(s["count"])
            row[f"{group}_mean"] = float(s["mean_value"])
            row[f"{group}_sem"] = float(s["sem"])
        wide_rows.append(row)
    wide_df = pd.DataFrame(wide_rows)
    wide_df["trait_order"] = wide_df["trait"].map({trait: i for i, trait in enumerate(TRAIT_ORDER, start=1)})
    wide_df = wide_df.sort_values("trait_order").drop(columns=["trait_order"])
    return long_df, wide_df


def main():
    parser = argparse.ArgumentParser(
        description="Run end-to-end five-trait association testing across additive, dominant, recessive, and genotypic models."
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path.cwd(),
        help="Project root containing the results directory. Default: current working directory.",
    )
    parser.add_argument(
        "--result-tag",
        default="chr3_193617202_G_A_grade1_20251015_163253",
        help="Result subdirectory name under results/.",
    )
    parser.add_argument(
        "--covariate-adjusted-dir-name",
        default="five_trait_selected_scale_20260423",
        help="Directory name for covariate-adjusted results under the result directory.",
    )
    parser.add_argument(
        "--unadjusted-dir-name",
        default="five_trait_selected_scale_crude_20260423",
        help="Directory name for unadjusted results under the result directory.",
    )
    parser.add_argument(
        "--force-rerun",
        action="store_true",
        help="Rerun PLINK even if output files already exist.",
    )
    parser.add_argument(
        "--skip-plink",
        action="store_true",
        help="Skip PLINK and rebuild downstream summary tables from existing PLINK output files.",
    )
    args = parser.parse_args()

    project_root = args.project_root.resolve()
    paths = project_paths(
        project_root,
        args.result_tag,
        args.covariate_adjusted_dir_name,
        args.unadjusted_dir_name,
    )
    decisions = build_decision_table(project_root, paths)

    if not args.skip_plink:
        print("Running adjusted models...")
        run_all_models(project_root, paths, decisions, adjusted=True, force_rerun=args.force_rerun)
        print("Running crude models...")
        run_all_models(project_root, paths, decisions, adjusted=False, force_rerun=args.force_rerun)

    print("Collecting adjusted results...")
    adjusted_results = collect_results(paths, decisions, adjusted=True)
    print("Collecting crude results...")
    crude_results = collect_results(paths, decisions, adjusted=False)

    print("Exporting genotype dosages...")
    genotype_raw = export_genotypes(project_root, paths, force_rerun=args.force_rerun)
    print("Building genotype mean/SEM tables...")
    long_df, wide_df = build_genotype_summary_tables(paths, decisions, genotype_raw)

    paths["adjusted_dir"].mkdir(parents=True, exist_ok=True)
    paths["crude_dir"].mkdir(parents=True, exist_ok=True)
    decisions.to_csv(paths["adjusted_dir"] / "five_trait_scale_selection_diagnostics.csv", index=False)
    adjusted_results.to_csv(paths["adjusted_dir"] / "five_trait_selected_scale_model_results.csv", index=False)
    crude_results.to_csv(paths["crude_dir"] / "five_trait_selected_scale_crude_model_results.csv", index=False)
    long_df.to_csv(paths["adjusted_dir"] / "five_trait_selected_scale_genotype_means_sem.csv", index=False)
    wide_df.to_csv(paths["adjusted_dir"] / "five_trait_selected_scale_genotype_means_sem_wide.csv", index=False)

    print(paths["adjusted_dir"] / "five_trait_scale_selection_diagnostics.csv")
    print(paths["adjusted_dir"] / "five_trait_selected_scale_model_results.csv")
    print(paths["crude_dir"] / "five_trait_selected_scale_crude_model_results.csv")
    print(paths["adjusted_dir"] / "five_trait_selected_scale_genotype_means_sem.csv")
    print(paths["adjusted_dir"] / "five_trait_selected_scale_genotype_means_sem_wide.csv")


if __name__ == "__main__":
    main()
