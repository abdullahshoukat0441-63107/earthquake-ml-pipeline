# main.py
# Run this one file and the whole project goes:
# extract -> transform -> load -> EDA -> machine learning.

from eda import run_eda
from export_model import export_model
from extract import extract
from load import load
from ml import run_ml
from transform import transform


def main():
    print("== Step 1: extract ==")
    extract()

    print("\n== Step 2: transform ==")
    clean_df = transform()

    print("\n== Step 3: load ==")
    load(clean_df)

    print("\n== Step 4: EDA ==")
    run_eda()

    print("\n== Step 5: machine learning ==")
    run_ml()

    print("\n== Step 6: export the model for the web app ==")
    export_model()

    print("\nDone. Open web/index.html through a local server to see the dashboard and the prediction panel.")


if __name__ == "__main__":
    main()
