import pandas as pd

# Load Excel file
df = pd.read_excel("BEE_DATA.xlsx")

# Keep only the useful columns
df = df[["Name", "sex", "About", "skills", "favorites", "six_things", "Friday", "message_me_if"]]

# Fill blanks with empty strings
df = df.fillna("")

print(df.head())
print("Profiles loaded:", len(df))
