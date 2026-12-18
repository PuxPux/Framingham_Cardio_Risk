import logging 
import pandas as pd 
from sklearn.model_selection import train_test_split

logging.basicConfig(level=logging.INFO)

def load_and_split_data(file_path: str): 
    try: 
        df = pd.read_csv(file_path)
        logging.info(f"Loaded {file_path} with shape {df.shape}")
    except FileNotFoundError:
        logging.error(f"File not found {file_path}")
        exit()

    print(f"Missing values per column:\n {df.isnull().sum()}")
    print("\n Target proportions:\n", df["TenYearCHD"].value_counts(normalize=True))

    X = df.drop("TenYearCHD", axis=1)
    y = df["TenYearCHD"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    return X_train, X_test, y_train, y_test

if __name__ == "__main__":
    X_train, X_test, y_train, y_test = load_and_split_data("data/framingham.csv")
    print(X_train.shape, X_test.shape)