import pandas as pd
import json

df = pd.read_csv('chennai_house_prices.csv')

locations = sorted(list(df['Location'].unique()))

data = {
    'columns': list(df.columns),
    'num_locations': len(locations),
    'sample_locations': locations[:100] # save a bunch of them to check
}

with open('summary.json', 'w') as f:
    json.dump(data, f, indent=4)
