import pandas as pd
from datacleaner import autoclean
import numpy as np
    # 4. Handle Categorical Missing Values and Encoding

# Sample dataset
# data = {
#     "Age": [25, 30, np.nan, 40],
#     "Gender": ["Male", "Female", "Female", np.nan],
#     "Salary": [50000, 60000, 55000, np.nan],
#     "Married": [True, False, True, False]
# }

# df = pd.DataFrame(data)

#csv files 
df = pd.read_csv('./social_media.csv')

print("Original DataFrame:")
print(df)

clean_df = autoclean(df)
clean_df.to_csv("cleaneddataset.csv", index=False)


print("\nCleaned DataFrame:")
print(clean_df)
