import pandas as pd
import numpy as np

from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer


def autoclean(input_dataframe, drop_nans=False, copy=False,
              encoder=None, encoder_kwargs=None):
    """
    Automatically cleans a Pandas DataFrame for machine learning.

    Steps:
    - Detects column types
    - Handles missing values
    - Encodes categorical variables
    - Converts booleans to integers

    Parameters:
    - input_dataframe : pandas.DataFrame
    - drop_nans : bool (default False)
    - copy : bool (default False)
    - encoder : optional custom categorical encoder
    - encoder_kwargs : dict for encoder parameters

    Returns:
    - Cleaned pandas.DataFrame
    """

    if not isinstance(input_dataframe, pd.DataFrame):
        raise ValueError("Input must be a pandas DataFrame")

    # Always work on a copy to avoid modifying original data unexpectedly
    df = input_dataframe.copy()

    # -------------------------------
    # 1. Drop rows with NaNs if needed
    # -------------------------------
    if drop_nans:
        df = df.dropna()
        return df

    # -------------------------------
    # 2. Separate column types
    # -------------------------------
    numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    boolean_cols = df.select_dtypes(include=["bool"]).columns.tolist()
    datetime_cols = df.select_dtypes(include=["datetime64", "datetime64[ns]"]).columns.tolist()

    # -------------------------------
    # 3. Handle Numerical Missing Values (Median Imputation)
    # -------------------------------
    if len(numerical_cols) > 0:
        num_imputer = SimpleImputer(strategy="median")
        num_values = num_imputer.fit_transform(df[numerical_cols])
        df[numerical_cols] = pd.DataFrame(num_values, columns=numerical_cols, index=df.index)

    # -------------------------------
    # 4. Handle Categorical Missing Values (Mode Imputation)
    # -------------------------------
    if len(categorical_cols) > 0:
        cat_imputer = SimpleImputer(strategy="most_frequent")
        cat_values = cat_imputer.fit_transform(df[categorical_cols])
        df[categorical_cols] = pd.DataFrame(cat_values, columns=categorical_cols, index=df.index)

    # -------------------------------
    # 5. Encode Categorical Columns
    # -------------------------------
    if len(categorical_cols) > 0:
        if encoder is None:
            # Default: Label Encoding
            for col in categorical_cols:
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))
        else:
            # Custom encoder (e.g., from category_encoders)
            if encoder_kwargs is None:
                encoder_kwargs = {}

            enc = encoder(**encoder_kwargs)
            encoded = enc.fit_transform(df[categorical_cols])

            # Drop original categorical columns and concatenate encoded ones
            df = df.drop(columns=categorical_cols)
            df = pd.concat([df, encoded], axis=1)

    # -------------------------------
    # 6. Convert Boolean to 0/1
    # -------------------------------
    if len(boolean_cols) > 0:
        for col in boolean_cols:
            df[col] = df[col].astype(int)

    # -------------------------------
    # 7. Handle Datetime Columns
    # -------------------------------
    if len(datetime_cols) > 0:
        for col in datetime_cols:
            df[col] = pd.to_datetime(df[col], errors="coerce")

            df[col + "_year"] = df[col].dt.year
            df[col + "_month"] = df[col].dt.month
            df[col + "_day"] = df[col].dt.day

            df = df.drop(columns=[col])

    return df


def autoclean_cv(training_dataframe, testing_dataframe,
                 drop_nans=False, copy=False,
                 encoder=None, encoder_kwargs=None):
    """
    Automatically cleans training and testing DataFrames consistently
    for machine learning cross-validation.

    - Learns imputation and encoding only from training data
    - Applies the same transformations to testing data
    - Prevents data leakage
    """

    if not isinstance(training_dataframe, pd.DataFrame):
        raise ValueError("Training data must be a pandas DataFrame")

    if not isinstance(testing_dataframe, pd.DataFrame):
        raise ValueError("Testing data must be a pandas DataFrame")

    # Always work on copies
    train_df = training_dataframe.copy()
    test_df = testing_dataframe.copy()

    # -------------------------------
    # 1. Drop rows with NaNs if needed
    # -------------------------------
    if drop_nans:
        train_df = train_df.dropna()
        test_df = test_df.dropna()
        return train_df, test_df

    # -------------------------------
    # 2. Separate column types (based on training data)
    # -------------------------------
    numerical_cols = train_df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = train_df.select_dtypes(include=["object", "category"]).columns.tolist()
    boolean_cols = train_df.select_dtypes(include=["bool"]).columns.tolist()
    datetime_cols = train_df.select_dtypes(include=["datetime64", "datetime64[ns]"]).columns.tolist()

    # -------------------------------
    # 3. Handle Numerical Missing Values (fit on train, apply to both)
    # -------------------------------
    if len(numerical_cols) > 0:
        num_imputer = SimpleImputer(strategy="median")
        train_num_values = num_imputer.fit_transform(train_df[numerical_cols])
        test_num_values = num_imputer.transform(test_df[numerical_cols])

        train_df[numerical_cols] = pd.DataFrame(train_num_values, columns=numerical_cols, index=train_df.index)
        test_df[numerical_cols] = pd.DataFrame(test_num_values, columns=numerical_cols, index=test_df.index)

    # -------------------------------
    # 4. Handle Categorical Missing Values (fit on train, apply to both)
    # -------------------------------
    if len(categorical_cols) > 0:
        cat_imputer = SimpleImputer(strategy="most_frequent")
        train_cat_values = cat_imputer.fit_transform(train_df[categorical_cols])
        test_cat_values = cat_imputer.transform(test_df[categorical_cols])

        train_df[categorical_cols] = pd.DataFrame(train_cat_values, columns=categorical_cols, index=train_df.index)
        test_df[categorical_cols] = pd.DataFrame(test_cat_values, columns=categorical_cols, index=test_df.index)

    # -------------------------------
    # 5. Encode Categorical Columns (fit on train, apply to test)
    # -------------------------------
    if len(categorical_cols) > 0:
        if encoder is None:
            for col in categorical_cols:
                le = LabelEncoder()
                train_df[col] = le.fit_transform(train_df[col].astype(str))
                test_df[col] = le.transform(test_df[col].astype(str))
        else:
            if encoder_kwargs is None:
                encoder_kwargs = {}

            enc = encoder(**encoder_kwargs)
            train_encoded = enc.fit_transform(train_df[categorical_cols])
            test_encoded = enc.transform(test_df[categorical_cols])

            train_df = train_df.drop(columns=categorical_cols)
            test_df = test_df.drop(columns=categorical_cols)

            train_df = pd.concat([train_df, train_encoded], axis=1)
            test_df = pd.concat([test_df, test_encoded], axis=1)

    # -------------------------------
    # 6. Convert Boolean to 0/1
    # -------------------------------
    if len(boolean_cols) > 0:
        for col in boolean_cols:
            train_df[col] = train_df[col].astype(int)
            test_df[col] = test_df[col].astype(int)

    # -------------------------------
    # 7. Handle Datetime Columns
    # -------------------------------
    if len(datetime_cols) > 0:
        for col in datetime_cols:
            train_df[col] = pd.to_datetime(train_df[col], errors="coerce")
            test_df[col] = pd.to_datetime(test_df[col], errors="coerce")

            train_df[col + "_year"] = train_df[col].dt.year
            train_df[col + "_month"] = train_df[col].dt.month
            train_df[col + "_day"] = train_df[col].dt.day

            test_df[col + "_year"] = test_df[col].dt.year
            test_df[col + "_month"] = test_df[col].dt.month
            test_df[col + "_day"] = test_df[col].dt.day

            train_df = train_df.drop(columns=[col])
            test_df = test_df.drop(columns=[col])

    return train_df, test_df
