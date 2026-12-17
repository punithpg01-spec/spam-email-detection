
import pandas as pd

# Read the downloaded dataset
df = pd.read_csv(
    "SMSSpamCollection",
    sep="\t",
    header=None,
    names=["Category", "Message"],
    encoding="utf-8"
)

# Save as CSV
df.to_csv("emails.csv", index=False)

print("Dataset converted successfully!")
print("Total messages:", len(df))
print("\nCategory distribution:")
print(df["Category"].value_counts())
