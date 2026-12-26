"""Small, deterministic CSV inputs shared by CLI regression tests."""
from pathlib import Path


def write_case(directory: Path, case: str) -> list[str]:
    """Write fresh user and reference files and return the build arguments."""
    shared = ["CASSAAAAAAAAF,GILGFVFTL,A*02:01,1",
              "CASSCCCCCCCCF,GILGFVFTL,A*02:01,1"]
    # These 10-mer records have valid receptors but can only supply donors.
    donors = [f"CAT{aa * 8}QF,KLGGALQAKK,,1" for aa in "ACDEFGHIKLMNPQRSTVWY"]
    second_peptide = "SLYNTVATL"
    if case == "many":
        # Three positives for one shared peptide, then 15 singleton peptides.
        rows = shared + ["CASSDDDDDDDDF,GILGFVFTL,A*01:01,1"]
        rows.extend(f"CASS{aa * 8}F,{aa * 9},A*02:01,1" for aa in "EFGHIKLMNPQRSTV")
        rows.extend(donors)
    elif case in ("two", "blocked"):
        # One pair per split. The second reference can block the only
        # possible external epitope with one substitution.
        rows = shared + ["CASSYYYYYYYYF,NLVPMVATV,A*01:01,1"] + donors[:4]
        if case == "blocked":
            second_peptide = "NLVPMVATA"
    elif case == "zero":
        rows = ["XXX,GILGFVFTL,A*02:01,1", "CASSYYYYYYYYF,NLVPMVATV,A*01:01,0", donors[0]]
    else:
        raise ValueError(case)

    user = directory / "user.csv"
    first, second = (directory / folder / "train.csv" for folder in ("a", "b"))
    first.parent.mkdir(parents=True)
    second.parent.mkdir()
    user.write_text("cdr3b,peptide,mhc,label\n" + "\n".join(rows) + "\n", encoding="utf-8")
    first.write_text("CDR3_beta,MT_pep\nCASSAAAAAAAAF,GILGFVFTL\n", encoding="utf-8")
    second.write_text(f"TRB_CDR3,Epitope,binding\nCASSLGEQYF,{second_peptide},0\n",
                      encoding="utf-8")
    return ["build", str(user), "--cdr3b", "cdr3b", "--epitope", "peptide",
            "--hla", "mhc", "--label", "label",
            "--ref", str(first), "--cdr3b", "CDR3_beta", "--epitope", "MT_pep",
            "--ref", str(second), "--cdr3b", "TRB_CDR3", "--epitope", "Epitope",
            "--label", "binding"]
