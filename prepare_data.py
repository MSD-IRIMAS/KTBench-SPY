import json
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold


RAW_DATA_DIR = "data"
PROCESSED_DIR = "processed_data"

TRAIN_FILE = os.path.join(RAW_DATA_DIR, "train.csv")
TEST_FILE = os.path.join(RAW_DATA_DIR, "test.csv")
SPY_QMATRIX_FILE = os.path.join(RAW_DATA_DIR, "ExportSPY.xlsx")
PIAF_QMATRIX_FILE = os.path.join(RAW_DATA_DIR, "ExportPIAF.xlsx")

# Cross-validation: fixed seed so the folds are identical across all executions
N_FOLDS = 5
CV_SEED = 42


BEHAVIOR_COLUMNS = [
    "Insertion",
    "Suppression",
    "Execution",
    "Modification",
    "Renommage",
    "duration",
]


# Sessions removed from both splits before anything else (question mapping, folds, test):
# - scenarios that look like tests of the application, not learners' play;
# - the mission "els", played only in "testfromurl" (test period), absent from both Q-matrices.
# Teacher-made scenarios (cours maltt, evaluation10e, eval_10em2, ...) are real use and are kept.
EXCLUDED_SCENARIOS = ["testfromscenarioeditor", "testfromurl", "person wadea 1"]
EXCLUDED_LEVELS = ["levels/els/els.xml"]


DATASETS = {
    "success": "target_success",
    "first_attempt": "target_first_attempt",
    "three_stars": "target_three_stars",
    "expert": "target_expert",
}


def normalize_level(level):
    if pd.isna(level):
        return level

    level = str(level).strip()
    level = level.replace("\\", "/")
    level = level.lower()

    return level


def load_split(file_path):
    df = pd.read_csv(file_path)

    df["level"] = df["level"].apply(normalize_level)
    df["Timestamp"] = pd.to_datetime(df["Timestamp"], format="ISO8601")

    df = df.sort_values(["ID", "Timestamp"]).reset_index(drop=True)

    return df


def remove_excluded(df, split_name):
    """Drop the attempts of EXCLUDED_SCENARIOS and EXCLUDED_LEVELS (see their definition)."""
    excluded = df["scenario"].isin(EXCLUDED_SCENARIOS) | df["level"].isin(EXCLUDED_LEVELS)
    kept = df[~excluded].reset_index(drop=True)
    lost_learners = df["ID"].nunique() - kept["ID"].nunique()
    print(f"  {split_name}: removed {excluded.sum()} attempts "
          f"({lost_learners} learners left with no attempt)")
    return kept


def create_question_mapping(train_df, test_df):
    all_levels = pd.concat(
        [train_df["level"], test_df["level"]],
        ignore_index=True
    )

    levels = sorted(all_levels.dropna().unique())

    mapping = pd.DataFrame({
        "question_id": range(len(levels)),
        "level": levels,
    })

    return mapping


def apply_question_mapping(df, mapping):
    level_to_id = dict(zip(mapping["level"], mapping["question_id"]))

    df = df.copy()
    df["question_id"] = df["level"].map(level_to_id)

    missing = df[df["question_id"].isna()]["level"].unique()
    if len(missing) > 0:
        raise ValueError(f"Some levels have no question_id: {missing}")

    df["question_id"] = df["question_id"].astype(int)

    return df


def prepare_targets(df):
    df = df.copy()

    df["target_success"] = df["Success"].astype(int)
    df["target_first_attempt"] = (df["Success"].astype(bool) & df["First_Attempt"].astype(bool)).astype(int)
    df["target_three_stars"] = (df["Nb_etoile"] == 3).astype(int)

    df["target_expert"] = (df["Success"].astype(bool) & df["First_Attempt"].astype(bool) & (df["Nb_etoile"] == 3)).astype(int)

    return df


def write_ktbench_sequence_file(df, target_column, output_file):
    """
    KTBench sequential format:

    sequence_length
    question_id_1,question_id_2,...
    correctness_1,correctness_2,...

    Returns one array (seq_len, len(BEHAVIOR_COLUMNS)) per written student:
    row j holds the raw behavior of interaction j (same order as the file).
    """
    behaviors = []

    with open(output_file, "w", encoding="utf-8") as f:
        for _, user_df in df.groupby("ID"):
            user_df = user_df.sort_values("Timestamp")

            question_ids = user_df["question_id"].astype(int).tolist()
            correctness = user_df[target_column].astype(int).tolist()

            seq_len = len(question_ids)

            if seq_len == 0:
                continue

            f.write(f"{seq_len}\n")
            f.write(",".join(map(str, question_ids)) + ",\n")
            f.write(",".join(map(str, correctness)) + ",\n")

            behaviors.append(user_df[BEHAVIOR_COLUMNS].to_numpy(dtype=np.float32))

    return behaviors


def write_dataset_files(train_df, test_df, dataset_name, target_column):
    dataset_dir = os.path.join(PROCESSED_DIR, dataset_name)
    os.makedirs(dataset_dir, exist_ok=True)

    train_behaviors = write_ktbench_sequence_file(
        train_df,
        target_column,
        os.path.join(dataset_dir, "train.csv")
    )

    test_behaviors = write_ktbench_sequence_file(
        test_df,
        target_column,
        os.path.join(dataset_dir, "test.csv")
    )

    return train_behaviors, test_behaviors


def save_behavior_arrays(train_behaviors, test_behaviors, output_dir, val_behaviors=None):
    """
    Dynamic behavior: one vector per interaction, aligned with the sequence files.

    behavior_{train,val,test}.npy : (n_students, max_len, n_feats), zero padded.
    Normalization: log1p then z-score, statistics computed on the train interactions only
    (for a fold: the fold's training students, never the validation or test students).
    """
    train_log = np.log1p(np.concatenate(train_behaviors, axis=0))
    mean = train_log.mean(axis=0)
    std = train_log.std(axis=0)

    splits = [("train", train_behaviors), ("test", test_behaviors)]
    if val_behaviors is not None:
        splits.append(("val", val_behaviors))

    max_len = max(len(b) for _, behaviors in splits for b in behaviors)

    for name, behaviors in splits:
        arr = np.zeros((len(behaviors), max_len, len(BEHAVIOR_COLUMNS)), dtype=np.float32)
        for i, b in enumerate(behaviors):
            arr[i, :len(b)] = (np.log1p(b) - mean) / (std + 1e-8)
        np.save(os.path.join(output_dir, f"behavior_{name}.npy"), arr)

    with open(os.path.join(output_dir, "behavior_stats.json"), "w") as f:
        json.dump({"features": BEHAVIOR_COLUMNS, "log1p_mean": mean.tolist(), "log1p_std": std.tolist()}, f, indent=4)


def assign_folds(train_df):
    """
    Assign each TRAIN student (ID) to one of N_FOLDS folds.
    The test students are never part of the cross-validation.
    Deterministic: depends only on the sorted IDs and CV_SEED.
    """
    ids = sorted(train_df["ID"].unique())
    folds = pd.DataFrame({"ID": ids, "fold": -1})

    kfold = KFold(n_splits=N_FOLDS, shuffle=True, random_state=CV_SEED)
    for k, (_, val_idx) in enumerate(kfold.split(ids)):
        folds.loc[val_idx, "fold"] = k

    return folds


def write_fold_files(train_df, test_df, folds, dataset_name, target_column):
    """
    Cross-validation on the train set only; the test set is kept apart and shared by all folds.

    processed_data/<dataset>/fold<k>/train.csv : train students not in fold k
    processed_data/<dataset>/fold<k>/val.csv   : train students in fold k
    processed_data/<dataset>/fold<k>/test.csv  : the whole test set (identical for every fold)
    + behavior_{train,val,test}.npy aligned step by step with these files
    """
    train_df = train_df.merge(folds, on="ID", how="inner")

    for k in range(N_FOLDS):
        fold_name = os.path.join(dataset_name, f"fold{k}")
        fold_dir = os.path.join(PROCESSED_DIR, fold_name)

        train_behaviors, test_behaviors = write_dataset_files(
            train_df=train_df[train_df["fold"] != k],
            test_df=test_df,
            dataset_name=fold_name,
            target_column=target_column,
        )
        val_behaviors = write_ktbench_sequence_file(
            train_df[train_df["fold"] == k],
            target_column,
            os.path.join(fold_dir, "val.csv"),
        )
        save_behavior_arrays(train_behaviors, test_behaviors, fold_dir, val_behaviors=val_behaviors)


def create_behavior_file(df):
    available_cols = [col for col in BEHAVIOR_COLUMNS if col in df.columns]

    behavior = df[["ID", "question_id", "Timestamp"] + available_cols].copy()

    behavior = behavior.rename(columns={
        "ID": "user_id",
        "Timestamp": "timestamp",
        "Insertion": "insertion",
        "Suppression": "suppression",
        "Execution": "execution",
        "Modification": "modification",
        "Renommage": "renommage",
    })

    return behavior


def detect_qmatrix_item_column(qmatrix):
    possible_names = [
        "Mission",
        "Missions",
        "level",
        "Level",
        "item_id",
        "Item",
    ]

    for col in possible_names:
        if col in qmatrix.columns:
            return col

    return qmatrix.columns[0]


def process_qmatrix(qmatrix_file, mapping, output_file):
    qmatrix = pd.read_excel(qmatrix_file)

    item_col = detect_qmatrix_item_column(qmatrix)

    qmatrix = qmatrix.rename(columns={item_col: "level"})
    qmatrix["level"] = qmatrix["level"].apply(normalize_level)

    qmatrix = qmatrix.merge(mapping, on="level", how="inner")

    skill_cols = [
        col for col in qmatrix.columns
        if col not in ["level", "question_id"]
    ]

    qmatrix = qmatrix[["question_id"] + skill_cols]
    qmatrix = qmatrix.sort_values("question_id").reset_index(drop=True)

    qmatrix.to_csv(output_file, index=False, encoding="utf-8")


def keep_first_attempt_only(df):
    """
    Keep only the first attempt for each (student, question).
    Used for first_attempt and expert datasets.
    """
    df = df.sort_values(["ID", "question_id", "Timestamp"]).copy()

    first_attempt_df = (
        df.groupby(["ID", "question_id"], as_index=False)
        .first()
    )

    return first_attempt_df


def main():
    os.makedirs(PROCESSED_DIR, exist_ok=True)

    print("Loading train data...")
    train_df = load_split(TRAIN_FILE)

    print("Loading test data...")
    test_df = load_split(TEST_FILE)

    print(f"Removing excluded scenarios {EXCLUDED_SCENARIOS} and missions {EXCLUDED_LEVELS}...")
    train_df = remove_excluded(train_df, "train")
    test_df = remove_excluded(test_df, "test")

    print("Creating question mapping...")
    mapping = create_question_mapping(train_df, test_df)

    mapping.to_csv(
        os.path.join(PROCESSED_DIR, "question_mapping.csv"),
        index=False,
        encoding="utf-8"
    )

    print("Applying question mapping...")
    train_df = apply_question_mapping(train_df, mapping)
    test_df = apply_question_mapping(test_df, mapping)

    print("Preparing targets...")
    train_df = prepare_targets(train_df)
    test_df = prepare_targets(test_df)

    print("Writing dataset train/test files...")

    # Full interaction-level datasets
    write_dataset_files(
        train_df=train_df,
        test_df=test_df,
        dataset_name="success",
        target_column="target_success",
    )

    write_dataset_files(
        train_df=train_df,
        test_df=test_df,
        dataset_name="three_stars",
        target_column="target_three_stars",
    )

    # First-attempt-only datasets
    train_first_attempt_df = keep_first_attempt_only(train_df)
    test_first_attempt_df = keep_first_attempt_only(test_df)

    write_dataset_files(
        train_df=train_first_attempt_df,
        test_df=test_first_attempt_df,
        dataset_name="first_attempt",
        target_column="target_first_attempt",
    )

    write_dataset_files(
        train_df=train_first_attempt_df,
        test_df=test_first_attempt_df,
        dataset_name="expert",
        target_column="target_expert",
    )

    print(f"Creating {N_FOLDS} cross-validation folds on the train set only (seed={CV_SEED})...")
    folds = assign_folds(train_df)
    folds.to_csv(os.path.join(PROCESSED_DIR, "folds.csv"), index=False, encoding="utf-8")

    write_fold_files(train_df, test_df, folds, "success", "target_success")
    write_fold_files(train_df, test_df, folds, "three_stars", "target_three_stars")
    write_fold_files(train_first_attempt_df, test_first_attempt_df, folds, "first_attempt", "target_first_attempt")
    write_fold_files(train_first_attempt_df, test_first_attempt_df, folds, "expert", "target_expert")

    print("Creating shared behavior.csv...")
    train_behavior = create_behavior_file(train_df)
    train_behavior["split"] = "train"

    test_behavior = create_behavior_file(test_df)
    test_behavior["split"] = "test"

    behavior = pd.concat([train_behavior, test_behavior], ignore_index=True)
    behavior = behavior.merge(folds.rename(columns={"ID": "user_id"}), on="user_id", how="left")
    behavior["fold"] = behavior["fold"].fillna(-1).astype(int)  # -1 = test student (no fold)

    behavior.to_csv(
        os.path.join(PROCESSED_DIR, "behavior.csv"),
        index=False,
        encoding="utf-8"
    )

    print("Processing SPY Q-matrix...")
    process_qmatrix(
        SPY_QMATRIX_FILE,
        mapping,
        os.path.join(PROCESSED_DIR, "q_matrix_spy.csv")
    )

    print("Processing PIAF Q-matrix...")
    process_qmatrix(
        PIAF_QMATRIX_FILE,
        mapping,
        os.path.join(PROCESSED_DIR, "q_matrix_piaf.csv")
    )

    print("Done. Files saved in processed_data/")


    print(pd.crosstab(train_df["Success"], train_df["First_Attempt"]))


if __name__ == "__main__":
    main()