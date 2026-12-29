import os
import pandas as pd

file_path = os.path.join(os.getcwd(), 'v2p1.csv')

data_df = pd.read_csv(file_path)
data_df['YEAR'] = data_df['SCENE_ID'].str.slice(12, 16)
data_df['DATE'] = data_df['SCENE_ID'].str.slice(12, 20)
data_df['TILE'] = data_df['SCENE_ID'].str.slice(5, 11)
print(data_df.head())

for year in range(1984, 2030):
    year_df = data_df[data_df['YEAR'] == str(year)]
    year_df = year_df.sort_values(['DATE', 'TILE'])
    year_df = year_df[['SCENE_ID', 'REASON']]
    if len(year_df) == 0:
        continue
    print(year)
    year_df.to_csv(f'../{year}.csv', index=False)
