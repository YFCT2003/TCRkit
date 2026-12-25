"""Fixed rules and preferences for the V1 CSV command."""

SPLITS = ("train", "internal_test", "external_test")
TARGET_RATIOS = {"train": 0.8, "internal_test": 0.1, "external_test": 0.1}
SEED = 42
MIN_POSITIVES_PER_SPLIT = 1
WARN_BELOW_TEST_POSITIVES = 100
WARN_SHARE_DIFFERENCE = 0.05

CDR3_LENGTH_RANGE = (10, 20)
EPITOPE_LENGTH = 9
MIN_CDR3_DISTANCE = 2
MIN_EPITOPE_DISTANCE = 2
