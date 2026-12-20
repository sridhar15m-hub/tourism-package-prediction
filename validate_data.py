"""Register and validate the raw Tourism Package Prediction dataset."""
from pathlib import Path
import csv

DATA_PATH = Path(__file__).resolve().parent / "data" / "tourism.csv"
EXPECTED_COLUMNS = [
    "CustomerID", "ProdTaken", "Age", "TypeofContact", "CityTier",
    "DurationOfPitch", "Occupation", "Gender", "NumberOfPersonVisiting",
    "NumberOfFollowups", "ProductPitched", "PreferredPropertyStar",
    "MaritalStatus", "NumberOfTrips", "Passport", "PitchSatisfactionScore",
    "OwnCar", "NumberOfChildrenVisiting", "Designation", "MonthlyIncome"
]

def main():
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    with DATA_PATH.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        actual_columns = reader.fieldnames or []
        missing_columns = sorted(set(EXPECTED_COLUMNS) - set(actual_columns))
        extra_columns = [col for col in actual_columns if col not in EXPECTED_COLUMNS]
        if missing_columns:
            raise ValueError(f"Validation FAILED: Missing expected columns: {missing_columns}")

        rows = 0
        blank_values = {col: 0 for col in EXPECTED_COLUMNS}
        target_counts = {"0": 0, "1": 0}
        for row in reader:
            rows += 1
            for col in EXPECTED_COLUMNS:
                if row[col] is None or row[col].strip() == "":
                    blank_values[col] += 1
            target = (row["ProdTaken"] or "").strip()
            if target not in target_counts:
                raise ValueError(f"Invalid ProdTaken at data row {rows}: {target!r}")
            target_counts[target] += 1

    if rows == 0:
        raise ValueError("Validation FAILED: Dataset contains no data rows")
    print("Dataset registration: PASSED")
    print(f"File: {DATA_PATH.name}")
    print(f"Rows: {rows}")
    print(f"Expected columns found: {len(EXPECTED_COLUMNS)}/{len(EXPECTED_COLUMNS)}")
    print(f"Extra columns (not required): {extra_columns}")
    print(f"Target ProdTaken counts: {target_counts}")
    print("Missing values by column:")
    for col, count in blank_values.items():
        print(f"  {col}: {count}")
    print("Note: Data cleaning and preprocessing are handled in the next stage.")

if __name__ == "__main__":
    main()
