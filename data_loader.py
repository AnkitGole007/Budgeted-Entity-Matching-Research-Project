import pandas as pd
from typing import List
from zipfile import ZipFile

def load_csv_from_zip(filepath: str) -> pd.DataFrame: 
    dataframes = {}

    zip_file_path = filepath
    with ZipFile(zip_file_path, 'r') as zip_ref:

        file_list = zip_ref.namelist()
        csv_files = [f for f in file_list if f.endswith('.csv')]
        print(f"CSV files in the zip: {csv_files}")

        for csv_file in csv_files:
            print(f"Reading {csv_file} from the zip file.")
            df_name = csv_file.split('/')[-1].replace('.csv', '')
            print(f"Loading {df_name}...")
            dataframes[df_name] = pd.read_csv(zip_ref.open(csv_file))

    return dataframes
                
def load_dataframes(dataframes: dict):
    for name, df in dataframes.items():
        print(f"DataFrame: {name}, Shape: {df.shape}")

    df_tableA = dataframes.get("tableA")
    df_tableB = dataframes.get("tableB")
    df_train = dataframes.get("train")
    df_test = dataframes.get("test")
    df_valid = dataframes.get("valid")

    # Merge tableA and tableB on ltable_id and rtable_id on train, test, valid
    df_train_merged = pd.merge(df_tableA, df_train, left_on='id', right_on='ltable_id')
    beer_train = pd.merge(df_train_merged, df_tableB, left_on='rtable_id', right_on='id', suffixes=('_l', '_r'))
    
    df_test_merged = pd.merge(df_tableA, df_test, left_on='id', right_on='ltable_id')
    beer_test = pd.merge(df_test_merged, df_tableB, left_on='rtable_id', right_on='id', suffixes=('_l', '_r'))

    df_valid_merged = pd.merge(df_tableA, df_valid, left_on='id', right_on='ltable_id')
    beer_valid = pd.merge(df_valid_merged, df_tableB, left_on='rtable_id', right_on='id', suffixes=('_l', '_r'))

    return beer_train, beer_test, beer_valid



    