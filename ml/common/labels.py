import pandas as pd

COLS = ["engine_id", "cycle", "setting_1", "setting_2", "setting_3"] + [f"s{i}" for i in range(1, 22)]

USEFUL_SENSORS = [
    "s2", "s3", "s4", "s7", "s8", "s9", "s11",
    "s12", "s13", "s14", "s15", "s17", "s20", "s21"
]

def load_fd001_train(data_dir: str = "data", rul_cap: int = 125):
    """Load training trajectories with both uncapped and training RUL labels."""
    train = pd.read_csv(f"{data_dir}/train_FD001.txt", sep=r"\s+", header=None, names=COLS)
    max_cycle = train.groupby("engine_id")["cycle"].transform("max")
    train["RUL_uncapped"] = max_cycle - train["cycle"]
    train["RUL"] = train["RUL_uncapped"].clip(upper=rul_cap)
    return train


def load_fd001(data_dir: str = "data", rul_cap: int = 125):
    """Load NASA C-MAPSS FD001 train, test, and ground-truth test RUL."""
    train = load_fd001_train(data_dir, rul_cap)
    test = pd.read_csv(f"{data_dir}/test_FD001.txt", sep=r"\s+", header=None, names=COLS)
    rul = pd.read_csv(f"{data_dir}/RUL_FD001.txt", header=None, names=["RUL"])
    return train, test, rul
